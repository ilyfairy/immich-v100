#include <algorithm>
#include <cfloat>

#include "kernels2.cuh"

namespace k2 {
namespace {

constexpr int kThreads = 256;
inline unsigned blocks(int64_t n, int64_t cap = 65535LL * 8) {
  int64_t b = (n + kThreads - 1) / kThreads;
  return static_cast<unsigned>(b < cap ? b : cap);
}

__device__ __forceinline__ float ld(const void* p, bool half, int64_t i) {
  return half ? __half2float(static_cast<const __half*>(p)[i]) : static_cast<const float*>(p)[i];
}
template <class T> __device__ __forceinline__ float tf(T v);
template <> __device__ __forceinline__ float tf<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float tf<float>(float v) { return v; }
template <class T> __device__ __forceinline__ T ft(float v);
template <> __device__ __forceinline__ __half ft<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ float ft<float>(float v) { return v; }

__device__ __forceinline__ void st(void* p, bool half, int64_t i, float v) {
  if (half) static_cast<__half*>(p)[i] = __float2half_rn(v);
  else static_cast<float*>(p)[i] = v;
}

__device__ __forceinline__ float run_prog(const Pointwise& p, const int64_t* off) {
  float r[kMaxReg];
#pragma unroll 1
  for (int j = 0; j < p.ninstr; ++j) {
    const Instr& x = p.ins[j];
    float a = r[x.a & (kMaxReg - 1)], b = r[x.b & (kMaxReg - 1)], v;
    switch (x.op) {
      case LOAD: v = ld(p.in[x.a], p.in_half[x.a], off[x.a]); break;
      case CONST: v = x.c0; break;
      case ADD: v = a + b; break;
      case SUB: v = a - b; break;
      case MUL: v = a * b; break;
      case DIV: v = a / b; break;
      case POW: v = (b == 2.f) ? a * a : powf(a, b); break;
      case RELU: v = fmaxf(a, 0.f); break;
      case SIGMOID: v = 1.f / (1.f + __expf(-a)); break;
      case ERF: v = erff(a); break;
      case SQRT: v = sqrtf(a); break;
      default: v = fminf(fmaxf(x.c0 * a + x.c1, 0.f), 1.f); break;  // HSIG
    }
    r[x.dst] = v;
  }
  return r[p.result];
}

__global__ void pointwise_k(Pointwise p, int64_t n) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t rem = i, off[kMaxIn] = {}, oo = 0;
    for (int d = p.ndims - 1; d >= 0; --d) {
      int64_t c = rem % p.shape[d];
      rem /= p.shape[d];
      oo += c * p.ostride[d];
      for (int k = 0; k < p.nin; ++k) off[k] += c * p.istride[k][d];
    }
    st(p.out, p.out_half, oo, run_prog(p, off));
  }
}

template <class T>
__global__ void copy_k(const T* __restrict__ src, T* __restrict__ dst, Copy c, int64_t n, int64_t os, int64_t od) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t rem = i, a = 0, b = 0;
    for (int d = c.ndims - 1; d >= 0; --d) {
      int64_t q = rem % c.shape[d];
      rem /= c.shape[d];
      a += q * c.ss[d];
      b += q * c.ds[d];
    }
    dst[od + b] = src[os + a];
  }
}

template <class T>
__global__ void nchw_to_nhwc_k(const float* __restrict__ x, T* __restrict__ y, int C, int HW, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    int c = i % C, p = (i / C) % HW, nn = i / (C * HW);
    y[i] = ft<T>(x[(static_cast<int64_t>(nn) * C + c) * HW + p]);
  }
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}
__device__ float block_sum(float v) {
  __shared__ float sh[32];
  v = warp_sum(v);
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  v = threadIdx.x < (blockDim.x >> 5) ? sh[lane] : 0.f;
  v = warp_sum(v);
  return v;  // every thread of warp 0 has it; broadcast below where needed
}
__device__ float block_max(float v) {
  __shared__ float sh[32];
  v = warp_max(v);
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  v = threadIdx.x < (blockDim.x >> 5) ? sh[lane] : -FLT_MAX;
  v = warp_max(v);
  return v;
}

// one warp per row (LayerNorm cols are small: 192)
__global__ void layernorm_k(const void* x, void* y, bool half, int64_t rows, int cols, float eps, const float* g, const float* b) {
  int64_t row = blockIdx.x * static_cast<int64_t>(blockDim.y) + threadIdx.y;
  if (row >= rows) return;
  int64_t base = row * cols;
  float s = 0.f;
  for (int i = threadIdx.x; i < cols; i += 32) s += ld(x, half, base + i);
  float mean = warp_sum(s) / cols;
  float v = 0.f;
  for (int i = threadIdx.x; i < cols; i += 32) {
    float d = ld(x, half, base + i) - mean;
    v += d * d;
  }
  float var = warp_sum(v) / cols;
  float inv = 1.f / sqrtf(var + eps);
  for (int i = threadIdx.x; i < cols; i += 32) st(y, half, base + i, (ld(x, half, base + i) - mean) * inv * g[i] + b[i]);
}

// One warp per SigLIP token. Hold all 1152 values in registers across both reductions
// so the variance and affine transform never re-read the activation from global memory.
__global__ void layernorm_packed_1152_k(const float4* x, __half2* out, int64_t rows, float eps, const float4* g, const float4* b, int* flag) {
  const int64_t row = blockIdx.x * static_cast<int64_t>(blockDim.y) + threadIdx.y;
  if (row >= rows) return;
  constexpr int cols = 1152;
  float4 v[9];
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const float4 q = x[row * (cols / 4) + threadIdx.x + j * 32];
    v[j] = q;
    s += (q.x + q.y) + (q.z + q.w);
  }
  const float m = warp_sum(s) / cols;
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    float4& q = v[j];
    q.x -= m; q.y -= m; q.z -= m; q.w -= m;
    ss += (q.x * q.x + q.y * q.y) + (q.z * q.z + q.w * q.w);
  }
  const float inv = 1.f / sqrtf(warp_sum(ss) / cols + eps);
  float peak = 0.f;
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int i = threadIdx.x + j * 32;
    const float4 a = g[i], c = b[i], q = v[j];
    const float x0 = q.x * inv * a.x + c.x, x1 = q.y * inv * a.y + c.y;
    const float x2 = q.z * inv * a.z + c.z, x3 = q.w * inv * a.w + c.w;
    peak = fmaxf(peak, fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
    const int64_t k = row * (cols / 2) + i * 2;
    out[k] = __floats2half2_rn(x0, x1);
    out[k + 1] = __floats2half2_rn(x2, x3);
  }
  if (peak > 65000.f && flag) *flag = 1;
}

// layernorm_k (fp32, same sums and per-element expression) writing each group of 4 columns as a tc2 [hi4 | lo4]
// fp16 unit, or contiguous FP16 for a packed GEMM. Both check the input range before conversion.
template <bool Packed>
__global__ void layernorm_split_k(const float* x, uint4* y, int64_t rows, int cols, float eps, const float* g, const float* b, int* flag) {
  int64_t row = blockIdx.x * static_cast<int64_t>(blockDim.y) + threadIdx.y;
  if (row >= rows) return;
  const float* xr = x + row * cols;
  float s = 0.f;
  for (int i = threadIdx.x; i < cols; i += 32) s += xr[i];
  float mean = warp_sum(s) / cols;
  float v = 0.f;
  for (int i = threadIdx.x; i < cols; i += 32) {
    float d = xr[i] - mean;
    v += d * d;
  }
  float var = warp_sum(v) / cols;
  float inv = 1.f / sqrtf(var + eps);
  float amax = 0.f;
  for (int u = threadIdx.x; u < cols / 4; u += 32) {
    float o[4];
    __half hh[4], ll[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = u * 4 + e;
      o[e] = (xr[i] - mean) * inv * g[i] + b[i];
      amax = fmaxf(amax, fabsf(o[e]));
      hh[e] = __float2half_rn(o[e]);
      ll[e] = __float2half_rn(o[e] - __half2float(hh[e]));
    }
    auto p2 = [](__half a, __half c) { return static_cast<unsigned>(__half_as_ushort(a)) | (static_cast<unsigned>(__half_as_ushort(c)) << 16); };
    if constexpr (Packed)
      reinterpret_cast<uint2*>(y)[row * (cols / 4) + u] = make_uint2(p2(hh[0], hh[1]), p2(hh[2], hh[3]));
    else
      y[row * (cols / 4) + u] = make_uint4(p2(hh[0], hh[1]), p2(hh[2], hh[3]), p2(ll[0], ll[1]), p2(ll[2], ll[3]));
  }
  if (amax > 65000.f && flag) *flag = 1;
}

__global__ void softmax_k(const void* x, void* y, bool half, int64_t cols) {
  int64_t base = blockIdx.x * cols;
  __shared__ float smax, ssum;
  float m = -FLT_MAX;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, ld(x, half, base + i));
  m = block_max(m);
  if (threadIdx.x == 0) smax = m;
  __syncthreads();
  float s = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) s += __expf(ld(x, half, base + i) - smax);
  s = block_sum(s);
  if (threadIdx.x == 0) ssum = s;
  __syncthreads();
  float inv = 1.f / ssum;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) st(y, half, base + i, __expf(ld(x, half, base + i) - smax) * inv);
}

__global__ void softmax_argmax_k(const void* x, bool half, int64_t cols, int* __restrict__ idx, float* __restrict__ prob) {
  int64_t base = blockIdx.x * cols;
  float best = -FLT_MAX;
  int bi = 0x7fffffff;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
    float v = ld(x, half, base + i);
    if (v > best) { best = v; bi = static_cast<int>(i); }
  }
  __shared__ float sv[512];
  __shared__ int si[512];
  sv[threadIdx.x] = best;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      float ov = sv[threadIdx.x + s];
      int oi = si[threadIdx.x + s];
      if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) { sv[threadIdx.x] = ov; si[threadIdx.x] = oi; }
    }
    __syncthreads();
  }
  float m = sv[0];
  float s = 0.f;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) s += expf(ld(x, half, base + i) - m);
  s = block_sum(s);
  if (threadIdx.x == 0) {
    idx[blockIdx.x] = si[0];
    prob[blockIdx.x] = 1.f / s;  // exp(m - m) / sum
  }
}

__global__ void reduce_mean_k(const void* x, void* y, bool half, int64_t inner) {
  int64_t base = blockIdx.x * inner;
  float s = 0.f;
  for (int64_t i = threadIdx.x; i < inner; i += blockDim.x) s += ld(x, half, base + i);
  s = block_sum(s);
  if (threadIdx.x == 0) st(y, half, blockIdx.x, s / static_cast<float>(inner));
}

// grid (ceil(C/32), N, chunks), block (32, 8): partial channel sums over a chunk of HW rows into part[n][chunk][c];
// the finishing kernel adds the chunks in order, so the result is deterministic (no float atomics)
template <class T>
__global__ void reduce_hw_k(const T* __restrict__ x, float* __restrict__ part, int64_t HW, int C, int64_t rows_per_chunk) {
  int c = blockIdx.x * 32 + threadIdx.x;
  int n = blockIdx.y;
  int64_t r0 = blockIdx.z * rows_per_chunk, r1 = min(HW, r0 + rows_per_chunk);
  float s = 0.f;
  if (c < C) {
    const T* p = x + static_cast<int64_t>(n) * HW * C + c;
    for (int64_t r = r0 + threadIdx.y; r < r1; r += 8) s += tf<T>(p[r * C]);
  }
  __shared__ float sh[8][33];
  sh[threadIdx.y][threadIdx.x] = s;
  __syncthreads();
  if (threadIdx.y == 0 && c < C) {
    float t = 0.f;
    for (int k = 0; k < 8; ++k) t += sh[k][threadIdx.x];
    part[(static_cast<int64_t>(n) * gridDim.z + blockIdx.z) * C + c] = t;
  }
}
template <class T>
__global__ void reduce_hw_fin_k(const float* __restrict__ part, T* __restrict__ y, int n, int C, int chunks, float inv) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int b = i / C, c = i % C;
  const float* p = part + static_cast<int64_t>(b) * chunks * C + c;
  float s = 0.f;
  for (int k = 0; k < chunks; ++k) s += p[static_cast<int64_t>(k) * C];
  y[i] = ft<T>(s * inv);
}

template <class T>
__global__ void pad_nhwc_k(const T* __restrict__ x, T* __restrict__ y, int C, int H, int W, int pt, int pl, int OH, int OW, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    int c = i % C, ox = (i / C) % OW, oy = (i / (C * OW)) % OH;
    int64_t nn = i / (C * OW * OH);
    int iy = oy - pt, ix = ox - pl;
    y[i] = (iy >= 0 && iy < H && ix >= 0 && ix < W) ? x[((nn * H + iy) * W + ix) * C + c] : ft<T>(0.f);
  }
}

template <class T>
__global__ void concat_ch_k(const T* __restrict__ x, T* __restrict__ y, int64_t n, int cin, int cout, int c0) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t r = i / cin;
    int c = static_cast<int>(i - r * cin);
    y[r * cout + c0 + c] = x[i];
  }
}

template <class T>
__global__ void pool_nhwc_k(bool is_max, const T* __restrict__ x, T* __restrict__ y, int C, int H, int W, int OH,
                            int OW, int kh, int kw, int sh, int sw, int ph, int pw, bool count_pad, int n, int ldo) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    int c = i % C;
    int ow = (i / C) % OW, oh = (i / (C * OW)) % OH;
    int64_t nn = i / (C * OW * OH);
    float acc = is_max ? -FLT_MAX : 0.f;
    int cnt = 0;
    for (int a = 0; a < kh; ++a)
      for (int b = 0; b < kw; ++b) {
        int hh = oh * sh - ph + a, ww = ow * sw - pw + b;
        if (hh < 0 || hh >= H || ww < 0 || ww >= W) continue;
        float v = tf<T>(x[((nn * H + hh) * W + ww) * C + c]);
        acc = is_max ? fmaxf(acc, v) : acc + v;
        ++cnt;
      }
    y[static_cast<int64_t>(i / C) * ldo + c] = ft<T>(is_max ? acc : acc / static_cast<float>(count_pad ? kh * kw : (cnt ? cnt : 1)));
  }
}

// float4 over channels: the same per-element operations in the same order as pool_nhwc_k
__global__ void pool_nhwc_v4_k(bool is_max, const float4* __restrict__ x, float* __restrict__ y, int C4, int H, int W, int OH,
                               int OW, int kh, int kw, int sh, int sw, int ph, int pw, bool count_pad, int n, int ldo) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    int c4 = i % C4, pix = i / C4;
    int ow = pix % OW, oh = (pix / OW) % OH;
    int64_t nn = pix / (OW * OH);
    float4 acc = is_max ? make_float4(-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX) : make_float4(0.f, 0.f, 0.f, 0.f);
    int cnt = 0;
    for (int a = 0; a < kh; ++a)
      for (int b = 0; b < kw; ++b) {
        int hh = oh * sh - ph + a, ww = ow * sw - pw + b;
        if (hh < 0 || hh >= H || ww < 0 || ww >= W) continue;
        float4 v = __ldg(x + ((nn * H + hh) * W + ww) * C4 + c4);
        if (is_max) {
          acc.x = fmaxf(acc.x, v.x); acc.y = fmaxf(acc.y, v.y); acc.z = fmaxf(acc.z, v.z); acc.w = fmaxf(acc.w, v.w);
        } else {
          acc.x = acc.x + v.x; acc.y = acc.y + v.y; acc.z = acc.z + v.z; acc.w = acc.w + v.w;
        }
        ++cnt;
      }
    if (!is_max) {
      float d = static_cast<float>(count_pad ? kh * kw : (cnt ? cnt : 1));
      acc.x = acc.x / d; acc.y = acc.y / d; acc.z = acc.z / d; acc.w = acc.w / d;
    }
    *reinterpret_cast<float4*>(y + static_cast<int64_t>(pix) * ldo + c4 * 4) = acc;
  }
}

template <class T>
__global__ void resize_nhwc_k(const T* __restrict__ x, T* __restrict__ y, int C, int H, int W, int OH, int OW,
                              float sh, float sw, int n, int ldo) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    int c = i % C;
    int ow = (i / C) % OW, oh = (i / (C * OW)) % OH;
    int64_t nn = i / (C * OW * OH);
    int hh = min(static_cast<int>(floorf(oh / sh)), H - 1), ww = min(static_cast<int>(floorf(ow / sw)), W - 1);
    y[static_cast<int64_t>(i / C) * ldo + c] = x[((nn * H + hh) * W + ww) * C + c];
  }
}

__global__ void resize_nhwc_v4_k(const float4* __restrict__ x, float* __restrict__ y, int C4, int H, int W, int OH, int OW,
                                 float sh, float sw, int n, int ldo) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    int c4 = i % C4, pix = i / C4;
    int ow = pix % OW, oh = (pix / OW) % OH;
    int64_t nn = pix / (OW * OH);
    int hh = min(static_cast<int>(floorf(oh / sh)), H - 1), ww = min(static_cast<int>(floorf(ow / sw)), W - 1);
    *reinterpret_cast<float4*>(y + static_cast<int64_t>(pix) * ldo + c4 * 4) = __ldg(x + ((nn * H + hh) * W + ww) * C4 + c4);
  }
}

// DB head, one block per kHeadTP input pixels: thread (q = 2a + b, co) keeps convT1's 64 weights of its output
// channel / sub-position in registers; the relu'd 2x values go to shared memory, then each convT2 output
// (pixel, q, k = 2a' + b') is a 64-term dot product. Accumulation: fmaf over input channels in order.
constexpr int kHeadTP = 32;
__global__ void __launch_bounds__(256, 2) db_head_k(const float* __restrict__ x, const float* __restrict__ w0, const float* __restrict__ b0,
                                                    const float* __restrict__ w2, float b2, float* __restrict__ y,
                                                    int npix, int H, int W) {
  __shared__ __align__(16) float xs[kHeadTP][64];
  __shared__ float ys[kHeadTP * 4][65];
  __shared__ float w2s[256];
  const int t = threadIdx.x, q = t >> 6, co = t & 63;
  float w[64];
#pragma unroll
  for (int ci = 0; ci < 64; ++ci) w[ci] = __ldg(w0 + (ci * 4 + q) * 64 + co);
  const float bias = __ldg(b0 + co);
  w2s[t] = __ldg(w2 + t);  // [ci][a'][b'] = ci * 4 + k
  const int p0 = blockIdx.x * kHeadTP;
  for (int i = t; i < kHeadTP * 16; i += 256) {
    int p = i >> 4, c4 = i & 15;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (p0 + p < npix) v = __ldg(reinterpret_cast<const float4*>(x + static_cast<int64_t>(p0 + p) * 64) + c4);
    reinterpret_cast<float4*>(xs[p])[c4] = v;
  }
  __syncthreads();
  for (int p = 0; p < kHeadTP; ++p) {
    float acc = 0.f;
#pragma unroll
    for (int c4 = 0; c4 < 16; ++c4) {
      float4 v = reinterpret_cast<const float4*>(xs[p])[c4];
      acc = fmaf(v.x, w[c4 * 4 + 0], acc);
      acc = fmaf(v.y, w[c4 * 4 + 1], acc);
      acc = fmaf(v.z, w[c4 * 4 + 2], acc);
      acc = fmaf(v.w, w[c4 * 4 + 3], acc);
    }
    ys[p * 4 + q][co] = fmaxf(acc + bias, 0.f);
  }
  __syncthreads();
  const float bb = b2;
  const int k = t & 3;
  for (int r = t >> 2; r < kHeadTP * 4; r += 64) {
    const int p = r >> 2, qq = r & 3, pix = p0 + p;
    if (pix >= npix) continue;
    float acc = 0.f;
#pragma unroll 16
    for (int c = 0; c < 64; ++c) acc = fmaf(ys[r][c], w2s[c * 4 + k], acc);
    const float v = acc + bb;
    const int img = pix / (H * W), rem = pix - img * H * W, i = rem / W, j = rem - i * W;
    const int oy = 4 * i + 2 * (qq >> 1) + (k >> 1), ox = 4 * j + 2 * (qq & 1) + (k & 1);
    y[(static_cast<int64_t>(img) * 4 * H + oy) * (4 * W) + ox] = 1.f / (1.f + __expf(-v));
  }
}

// Depthwise NHWC: block = (16 channel pairs, 8 rows); tile of TW outputs per row; input tile in shared memory.
constexpr int kDwTW = 16, kDwTH = 8;  // outputs per row, rows per block
template <class T> struct Vec2;
template <> struct Vec2<__half> { using V = __half2; static __device__ float2 f(V v) { return __half22float2(v); } static __device__ V t(float2 v) { return __float22half2_rn(v); } };
template <> struct Vec2<float> { using V = float2; static __device__ float2 f(V v) { return v; } static __device__ V t(float2 v) { return v; } };
template <class T, int kDwCP>
__global__ void depthwise_k(const typename Vec2<T>::V* __restrict__ x, const T* __restrict__ w, typename Vec2<T>::V* __restrict__ y, int C2, int H, int W,
                            int OH, int OW, int kh, int kw, int sh, int sw, int ph, int pw, int in_rows, int in_cols) {
  using V = typename Vec2<T>::V;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  V* tile = reinterpret_cast<V*>(smem_raw);  // [in_rows][in_cols][kDwCP]
  int cp = blockIdx.z % ((C2 + kDwCP - 1) / kDwCP) * kDwCP;
  int n = blockIdx.z / ((C2 + kDwCP - 1) / kDwCP);
  int ox0 = blockIdx.x * kDwTW, oy0 = blockIdx.y * kDwTH;
  int ix0 = ox0 * sw - pw, iy0 = oy0 * sh - ph;
  const V* xn = x + static_cast<int64_t>(n) * H * W * C2;
  // cooperative load
  for (int t = threadIdx.y * kDwCP + threadIdx.x; t < in_rows * in_cols * kDwCP; t += kDwCP * kDwTH) {
    int c = t % kDwCP, col = (t / kDwCP) % in_cols, row = t / (kDwCP * in_cols);
    int iy = iy0 + row, ix = ix0 + col, cc = cp + c;
    V v = Vec2<T>::t(make_float2(0.f, 0.f));
    if (iy >= 0 && iy < H && ix >= 0 && ix < W && cc < C2) v = xn[(static_cast<int64_t>(iy) * W + ix) * C2 + cc];
    tile[(row * in_cols + col) * kDwCP + c] = v;
  }
  __syncthreads();
  int cc = cp + threadIdx.x, oy = oy0 + threadIdx.y;
  if (cc >= C2 || oy >= OH) return;
  float2 acc[kDwTW];
#pragma unroll
  for (int j = 0; j < kDwTW; ++j) acc[j] = make_float2(0.f, 0.f);
  const T* w0 = w + static_cast<int64_t>(2 * cc) * kh * kw;  // weights [C][kh][kw] (KRSC with C=1)
  const T* w1 = w0 + kh * kw;
  for (int a = 0; a < kh; ++a) {
    int row = threadIdx.y * sh + a;
    for (int b = 0; b < kw; ++b) {
      float2 wv = make_float2(tf<T>(w0[a * kw + b]), tf<T>(w1[a * kw + b]));
#pragma unroll
      for (int j = 0; j < kDwTW; ++j) {
        float2 v = Vec2<T>::f(tile[(row * in_cols + j * sw + b) * kDwCP + threadIdx.x]);
        acc[j].x += v.x * wv.x;
        acc[j].y += v.y * wv.y;
      }
    }
  }
  V* yrow = y + ((static_cast<int64_t>(n) * OH + oy) * OW) * C2 + cc;
#pragma unroll
  for (int j = 0; j < kDwTW; ++j) {
    int ox = ox0 + j;
    if (ox < OW) yrow[static_cast<int64_t>(ox) * C2] = Vec2<T>::t(acc[j]);
  }
}

}  // namespace

template <class T, int CP>
bool depthwise_launch(const void* x, const void* w, void* y, int N, int C, int H, int W, int OH, int OW, int kh, int kw,
                      int sh, int sw, int ph, int pw, cudaStream_t s) {
  using V = typename Vec2<T>::V;
  int in_rows = (kDwTH - 1) * sh + kh, in_cols = (kDwTW - 1) * sw + kw;
  size_t smem = static_cast<size_t>(in_rows) * in_cols * CP * sizeof(V);
  if (smem > 48 * 1024) return false;
  int C2 = C / 2;
  dim3 grid((OW + kDwTW - 1) / kDwTW, (OH + kDwTH - 1) / kDwTH, N * ((C2 + CP - 1) / CP));
  depthwise_k<T, CP><<<grid, dim3(CP, kDwTH), smem, s>>>(static_cast<const V*>(x), static_cast<const T*>(w), static_cast<V*>(y), C2, H, W, OH, OW,
                                                        kh, kw, sh, sw, ph, pw, in_rows, in_cols);
  return true;
}

bool depthwise_nhwc(const void* x, const void* w, void* y, bool half, int N, int C, int H, int W, int OH, int OW, int kh, int kw,
                    int sh, int sw, int ph, int pw, cudaStream_t s) {
  if (C % 2) return false;
  if (half) return depthwise_launch<__half, 16>(x, w, y, N, C, H, W, OH, OW, kh, kw, sh, sw, ph, pw, s);
  return depthwise_launch<float, 8>(x, w, y, N, C, H, W, OH, OW, kh, kw, sh, sw, ph, pw, s);
}

void pointwise(const Pointwise& p, cudaStream_t s) {
  int64_t n = 1;
  for (int d = 0; d < p.ndims; ++d) n *= p.shape[d];
  if (!n) return;
  pointwise_k<<<blocks(n), kThreads, 0, s>>>(p, n);
}

void concat_channels(const void* x, void* y, int64_t rows, int cin, int cout, int c0, bool half, cudaStream_t s) {
  int64_t n = rows * cin;
  if (!n) return;
  if (half) concat_ch_k<__half><<<blocks(n), kThreads, 0, s>>>(static_cast<const __half*>(x), static_cast<__half*>(y), n, cin, cout, c0);
  else concat_ch_k<float><<<blocks(n), kThreads, 0, s>>>(static_cast<const float*>(x), static_cast<float*>(y), n, cin, cout, c0);
}

void strided_copy(const void* src, void* dst, const Copy& c, int64_t os, int64_t od, bool half, cudaStream_t s) {
  int64_t n = 1;
  for (int d = 0; d < c.ndims; ++d) n *= c.shape[d];
  if (!n) return;
  if (half) copy_k<__half><<<blocks(n), kThreads, 0, s>>>(static_cast<const __half*>(src), static_cast<__half*>(dst), c, n, os, od);
  else copy_k<float><<<blocks(n), kThreads, 0, s>>>(static_cast<const float*>(src), static_cast<float*>(dst), c, n, os, od);
}

void nchw_f32_to_nhwc(const float* x, void* y, bool half, int N, int C, int H, int W, cudaStream_t s) {
  int n = N * C * H * W;
  if (!n) return;
  if (half) nchw_to_nhwc_k<__half><<<blocks(n), kThreads, 0, s>>>(x, static_cast<__half*>(y), C, H * W, n);
  else nchw_to_nhwc_k<float><<<blocks(n), kThreads, 0, s>>>(x, static_cast<float*>(y), C, H * W, n);
}

void pad_nhwc(const void* x, void* y, bool half, int N, int C, int H, int W, int pt, int pl, int OH, int OW, cudaStream_t s) {
  int n = N * C * OH * OW;
  if (!n) return;
  if (half) pad_nhwc_k<__half><<<blocks(n), kThreads, 0, s>>>(static_cast<const __half*>(x), static_cast<__half*>(y), C, H, W, pt, pl, OH, OW, n);
  else pad_nhwc_k<float><<<blocks(n), kThreads, 0, s>>>(static_cast<const float*>(x), static_cast<float*>(y), C, H, W, pt, pl, OH, OW, n);
}

void layernorm(const void* x, void* y, bool half, int64_t rows, int cols, float eps, const float* g, const float* b, cudaStream_t s) {
  dim3 blk(32, 8);
  if (rows) layernorm_k<<<static_cast<unsigned>((rows + 7) / 8), blk, 0, s>>>(x, y, half, rows, cols, eps, g, b);
}

void layernorm_split(const float* x, void* y, int64_t rows, int cols, float eps, const float* g, const float* b, int* flag, cudaStream_t s, bool packed) {
  if (!rows) return;
  dim3 blk(32, 8);
  const unsigned grid = static_cast<unsigned>((rows + 7) / 8);
  if (packed && cols == 1152) {
    layernorm_packed_1152_k<<<static_cast<unsigned>((rows + 3) / 4), dim3(32, 4), 0, s>>>(reinterpret_cast<const float4*>(x),
        static_cast<__half2*>(y), rows, eps, reinterpret_cast<const float4*>(g), reinterpret_cast<const float4*>(b), flag);
  } else if (packed) layernorm_split_k<true><<<grid, blk, 0, s>>>(x, static_cast<uint4*>(y), rows, cols, eps, g, b, flag);
  else layernorm_split_k<false><<<grid, blk, 0, s>>>(x, static_cast<uint4*>(y), rows, cols, eps, g, b, flag);
}

__device__ __forceinline__ unsigned pk2(__half a, __half c) {
  return static_cast<unsigned>(__half_as_ushort(a)) | (static_cast<unsigned>(__half_as_ushort(c)) << 16);
}
__device__ __forceinline__ uint4 split4f(float a, float b, float c, float d) {
  const __half h0 = __float2half_rn(a), h1 = __float2half_rn(b), h2 = __float2half_rn(c), h3 = __float2half_rn(d);
  return make_uint4(pk2(h0, h1), pk2(h2, h3), pk2(__float2half_rn(a - __half2float(h0)), __float2half_rn(b - __half2float(h1))),
                    pk2(__float2half_rn(c - __half2float(h2)), __float2half_rn(d - __half2float(h3))));
}
__global__ void attn_split_k_k(const float* qkv, uint4* ks, int T, int H, int D, int kp, float scale, int* flag) {
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;  // [h][key][g]
  const int G = kp / 4;
  if (i >= static_cast<int64_t>(H) * T * G) return;
  const int g = static_cast<int>(i % G), key = static_cast<int>((i / G) % T), h = static_cast<int>(i / (static_cast<int64_t>(G) * T));
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  if (g * 4 < D) {
    const float* row = qkv + static_cast<int64_t>(key) * 3 * H * D + h * D + g * 4;
    const float4 x = *reinterpret_cast<const float4*>(row + H * D);
    v[0] = x.x * scale; v[1] = x.y * scale; v[2] = x.z * scale; v[3] = x.w * scale;
    if (flag) {  // q of the same position too: the attention kernels split it without a check of their own
      const float4 q = *reinterpret_cast<const float4*>(row);
      const float m = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                            fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)), fmaxf(fabsf(q.z), fabsf(q.w))));
      if (!(m <= 65000.f)) *flag = 1;
    }
  }
  ks[i] = split4f(v[0], v[1], v[2], v[3]);
}
__global__ void attn_split_vt_k(const float* qkv, uint4* vt, int T, int H, int D, int tp, int* flag) {
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;  // [h][g][d]: d fastest (coalesced)
  const int G = tp / 4;
  if (i >= static_cast<int64_t>(H) * G * D) return;
  const int d = static_cast<int>(i % D), g = static_cast<int>((i / D) % G), h = static_cast<int>(i / (static_cast<int64_t>(D) * G));
  float v[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int key = g * 4 + c;
    v[c] = key < T ? qkv[static_cast<int64_t>(key) * 3 * H * D + 2 * H * D + h * D + d] : 0.f;
  }
  if (flag && !(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))) <= 65000.f)) *flag = 1;
  vt[(static_cast<int64_t>(h) * D + d) * G + g] = split4f(v[0], v[1], v[2], v[3]);
}
__global__ void softmax_split_k(float* x, int T, int ld) {
  float* r = x + static_cast<int64_t>(blockIdx.x) * ld;
  __shared__ float smax, ssum;
  float m = -FLT_MAX;
  for (int i = threadIdx.x; i < T; i += blockDim.x) m = fmaxf(m, r[i]);
  m = block_max(m);
  if (threadIdx.x == 0) smax = m;
  __syncthreads();
  float s = 0.f;
  for (int i = threadIdx.x; i < T; i += blockDim.x) s += expf(r[i] - smax);
  s = block_sum(s);
  if (threadIdx.x == 0) ssum = s;
  __syncthreads();
  const float inv = 1.f / ssum;
  for (int u = threadIdx.x; u < ld / 4; u += blockDim.x) {  // each thread reads its own 4 values, then overwrites them
    float v[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int i = u * 4 + c;
      v[c] = i < T ? expf(r[i] - smax) * inv : 0.f;
    }
    reinterpret_cast<uint4*>(r)[u] = split4f(v[0], v[1], v[2], v[3]);
  }
}
void attn_split_k(const float* qkv, void* ks, int T, int H, int D, int kp, float scale, int* flag, cudaStream_t s) {
  const int64_t n = static_cast<int64_t>(H) * T * (kp / 4);
  attn_split_k_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(qkv, static_cast<uint4*>(ks), T, H, D, kp, scale, flag);
}
void attn_split_vt(const float* qkv, void* vt, int T, int H, int D, int tp, int* flag, cudaStream_t s) {
  const int64_t n = static_cast<int64_t>(H) * (tp / 4) * D;
  attn_split_vt_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(qkv, static_cast<uint4*>(vt), T, H, D, tp, flag);
}
void softmax_split(float* s_rows, int64_t rows, int T, int ld, cudaStream_t s) {
  if (rows) softmax_split_k<<<static_cast<unsigned>(rows), 256, 0, s>>>(s_rows, T, ld);
}

void softmax_last(const void* x, void* y, bool half, int64_t rows, int64_t cols, cudaStream_t s) {
  int t = cols >= 1024 ? 512 : cols >= 256 ? 256 : cols >= 64 ? 64 : 32;
  if (rows) softmax_k<<<static_cast<unsigned>(rows), t, 0, s>>>(x, y, half, cols);
}

__global__ void argmax_merge_k(const float* __restrict__ pmax, const float* __restrict__ psum, const int* __restrict__ pidx, int rows,
                               int parts, int* __restrict__ idx, float* __restrict__ prob) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float m = -FLT_MAX;
  int bi = 0x7fffffff;
  for (int q = 0; q < parts; ++q) {
    float v = pmax[static_cast<int64_t>(q) * rows + r];
    if (v > m) { m = v; bi = pidx[static_cast<int64_t>(q) * rows + r]; }
  }
  float s = 0.f;
  for (int q = 0; q < parts; ++q) s += psum[static_cast<int64_t>(q) * rows + r] * expf(pmax[static_cast<int64_t>(q) * rows + r] - m);
  idx[r] = bi;
  prob[r] = 1.f / s;
}

void argmax_merge(const float* pmax, const float* psum, const int* pidx, int rows, int parts, int* idx, float* prob, cudaStream_t s) {
  if (rows) argmax_merge_k<<<(rows + 127) / 128, 128, 0, s>>>(pmax, psum, pidx, rows, parts, idx, prob);
}

void softmax_argmax(const void* x, bool half, int64_t rows, int64_t cols, int* idx, float* prob, cudaStream_t s) {
  if (rows) softmax_argmax_k<<<static_cast<unsigned>(rows), 512, 0, s>>>(x, half, cols, idx, prob);
}

void reduce_mean_trailing(const void* x, void* y, bool half, int64_t outer, int64_t inner, cudaStream_t s) {
  if (outer) reduce_mean_k<<<static_cast<unsigned>(outer), kThreads, 0, s>>>(x, y, half, inner);
}

constexpr int64_t kReduceRows = 256;  // rows of HW per block
size_t reduce_hw_scratch_floats(int N, int64_t HW, int C) {
  return static_cast<size_t>(N) * C * static_cast<size_t>((HW + kReduceRows - 1) / kReduceRows);
}

void reduce_mean_hw_nhwc(const void* x, void* y, bool half, float* scratch, int N, int64_t HW, int C, cudaStream_t s) {
  if (!N || !C || !HW) return;
  int chunks = static_cast<int>((HW + kReduceRows - 1) / kReduceRows);
  int n = N * C;
  dim3 grid((C + 31) / 32, N, chunks);
  float inv = 1.f / static_cast<float>(HW);
  if (half) {
    reduce_hw_k<__half><<<grid, dim3(32, 8), 0, s>>>(static_cast<const __half*>(x), scratch, HW, C, kReduceRows);
    reduce_hw_fin_k<__half><<<(n + 255) / 256, 256, 0, s>>>(scratch, static_cast<__half*>(y), n, C, chunks, inv);
  } else {
    reduce_hw_k<float><<<grid, dim3(32, 8), 0, s>>>(static_cast<const float*>(x), scratch, HW, C, kReduceRows);
    reduce_hw_fin_k<float><<<(n + 255) / 256, 256, 0, s>>>(scratch, static_cast<float*>(y), n, C, chunks, inv);
  }
}

// virtual column x of a padding-skipped tensor -> narrowed column (see kernels2.cuh)
__device__ __forceinline__ int skip_col(int x, int s, int d) { return x < s ? x : max(s, x - d); }

__global__ void reduce_hw_map_k(const float* __restrict__ x, float* __restrict__ part, int H, int wc, int C, int st, const int* __restrict__ prm,
                                int max_chunks) {
  const int n = blockIdx.y;
  const int wv = prm[2 * n + 1] / st, sc = prm[2 * n] / st, d = wv - wc;
  const int64_t HW = static_cast<int64_t>(H) * wv;
  if (static_cast<int64_t>(blockIdx.z) * kReduceRows >= HW) return;  // past this image's chunks (uniform per block)
  const int c = blockIdx.x * 32 + threadIdx.x;
  const int64_t r0 = blockIdx.z * kReduceRows, r1 = min(HW, r0 + kReduceRows);
  float s = 0.f;
  if (c < C) {
    const float* p = x + static_cast<int64_t>(n) * H * wc * C + c;
    for (int64_t r = r0 + threadIdx.y; r < r1; r += 8) {
      const int h = static_cast<int>(r / wv), w = static_cast<int>(r - static_cast<int64_t>(h) * wv);
      s += p[(static_cast<int64_t>(h) * wc + skip_col(w, sc, d)) * C];
    }
  }
  __shared__ float sh[8][33];
  sh[threadIdx.y][threadIdx.x] = s;
  __syncthreads();
  if (threadIdx.y == 0 && c < C) {
    float t = 0.f;
    for (int k = 0; k < 8; ++k) t += sh[k][threadIdx.x];
    part[(static_cast<int64_t>(n) * max_chunks + blockIdx.z) * C + c] = t;
  }
}
__global__ void reduce_hw_map_fin_k(const float* __restrict__ part, float* __restrict__ y, int n, int C, int H, int st, const int* __restrict__ prm,
                                    int max_chunks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int b = i / C, c = i % C;
  const int64_t HW = static_cast<int64_t>(H) * (prm[2 * b + 1] / st);
  const int chunks = static_cast<int>((HW + kReduceRows - 1) / kReduceRows);
  const float* p = part + static_cast<int64_t>(b) * max_chunks * C + c;
  float s = 0.f;
  for (int k = 0; k < chunks; ++k) s += p[static_cast<int64_t>(k) * C];
  y[i] = s * __fdiv_rn(1.f, static_cast<float>(HW));  // = the host's 1.f / HW of reduce_mean_hw_nhwc
}
void reduce_mean_hw_nhwc_map(const float* x, float* y, float* scratch, int N, int H, int wc, int C, int st, const int* prm, int max_chunks,
                             cudaStream_t s) {
  if (!N || !C) return;
  dim3 grid((C + 31) / 32, N, max_chunks);
  reduce_hw_map_k<<<grid, dim3(32, 8), 0, s>>>(x, scratch, H, wc, C, st, prm, max_chunks);
  const int n = N * C;
  reduce_hw_map_fin_k<<<(n + 255) / 256, 256, 0, s>>>(scratch, y, n, C, H, st, prm, max_chunks);
}


void pool2d_nhwc(bool is_max, const void* x, void* y, bool half, int N, int C, int H, int W, int OH, int OW, int kh, int kw,
                 int sh, int sw, int ph, int pw, bool count_pad, cudaStream_t s, int ldo) {
  int n = N * C * OH * OW;
  if (!n) return;
  if (!ldo) ldo = C;
  if (!half && C % 4 == 0 && ldo % 4 == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0) {
    int n4 = n / 4;
    pool_nhwc_v4_k<<<blocks(n4), kThreads, 0, s>>>(is_max, static_cast<const float4*>(x), static_cast<float*>(y), C / 4, H, W, OH, OW, kh, kw, sh, sw, ph, pw, count_pad, n4, ldo);
  } else if (half) {
    pool_nhwc_k<__half><<<blocks(n), kThreads, 0, s>>>(is_max, static_cast<const __half*>(x), static_cast<__half*>(y), C, H, W, OH, OW, kh, kw, sh, sw, ph, pw, count_pad, n, ldo);
  } else {
    pool_nhwc_k<float><<<blocks(n), kThreads, 0, s>>>(is_max, static_cast<const float*>(x), static_cast<float*>(y), C, H, W, OH, OW, kh, kw, sh, sw, ph, pw, count_pad, n, ldo);
  }
}

void resize_nearest_nhwc(const void* x, void* y, bool half, int N, int C, int H, int W, int OH, int OW, float sh, float sw,
                         cudaStream_t s, int ldo) {
  int n = N * C * OH * OW;
  if (!n) return;
  if (!ldo) ldo = C;
  if (!half && C % 4 == 0 && ldo % 4 == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0) {
    int n4 = n / 4;
    resize_nhwc_v4_k<<<blocks(n4), kThreads, 0, s>>>(static_cast<const float4*>(x), static_cast<float*>(y), C / 4, H, W, OH, OW, sh, sw, n4, ldo);
  } else if (half) {
    resize_nhwc_k<__half><<<blocks(n), kThreads, 0, s>>>(static_cast<const __half*>(x), static_cast<__half*>(y), C, H, W, OH, OW, sh, sw, n, ldo);
  } else {
    resize_nhwc_k<float><<<blocks(n), kThreads, 0, s>>>(static_cast<const float*>(x), static_cast<float*>(y), C, H, W, OH, OW, sh, sw, n, ldo);
  }
}

void db_head(const float* x, const float* w0, const float* b0, const float* w2, float b2, float* y, int N, int H, int W,
             cudaStream_t s) {
  int npix = N * H * W;
  if (!npix) return;
  db_head_k<<<(npix + kHeadTP - 1) / kHeadTP, 256, 0, s>>>(x, w0, b0, w2, b2, y, npix, H, W);
}

}  // namespace k2
