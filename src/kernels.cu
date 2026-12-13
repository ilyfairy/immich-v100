#include <cfloat>

#include "kernels.cuh"

namespace k {
namespace {

constexpr int kThreads = 256;
inline unsigned blocks(int64_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

__device__ inline void unravel(int64_t i, const Dims& d, int64_t& oa, int64_t& ob) {
  oa = 0;
  ob = 0;
  for (int k = d.n - 1; k >= 0; --k) {
    int64_t c = i % d.shape[k];
    i /= d.shape[k];
    oa += c * d.sa[k];
    ob += c * d.sb[k];
  }
}

__global__ void strided_copy_k(const float* __restrict__ src, float* __restrict__ dst, Dims d, int64_t n,
                               int64_t off_src, int64_t off_dst) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  int64_t a, b;
  unravel(i, d, a, b);
  dst[off_dst + b] = src[off_src + a];
}

__global__ void binary_k(Binary op, const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ out,
                         Dims d, int64_t n) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  int64_t a, b;
  unravel(i, d, a, b);
  float x = A[a], y = B[b], r;
  switch (op) {
    case Binary::Add: r = x + y; break;
    case Binary::Sub: r = x - y; break;
    case Binary::Mul: r = x * y; break;
    case Binary::Div: r = x / y; break;
    default: r = (y == 2.f) ? x * x : powf(x, y); break;
  }
  out[i] = r;
}

__global__ void unary_k(Unary op, const float* __restrict__ x, float* __restrict__ y, int64_t n) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  float v = x[i], r;
  switch (op) {
    case Unary::Relu: r = fmaxf(v, 0.f); break;
    case Unary::Sigmoid: r = 1.f / (1.f + expf(-v)); break;
    case Unary::Erf: r = erff(v); break;
    default: r = sqrtf(v); break;  // Sqrt
  }
  y[i] = r;
}

__global__ void hard_sigmoid_k(const float* __restrict__ x, float* __restrict__ y, int64_t n, float a, float b) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i < n) y[i] = fminf(fmaxf(a * x[i] + b, 0.f), 1.f);
}

__device__ inline float block_sum(float v) {
  __shared__ float sh[32];
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  v = threadIdx.x < (blockDim.x >> 5) ? sh[lane] : 0.f;
  if (wid == 0)
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
  return v;  // valid in thread 0
}

__device__ inline float block_max(float v) {
  __shared__ float sh[32];
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  v = threadIdx.x < (blockDim.x >> 5) ? sh[lane] : -FLT_MAX;
  if (wid == 0)
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
  return v;
}

__global__ void reduce_mean_k(const float* __restrict__ x, float* __restrict__ y, int64_t inner) {
  const float* row = x + blockIdx.x * inner;
  float s = 0.f;
  for (int64_t i = threadIdx.x; i < inner; i += blockDim.x) s += row[i];
  s = block_sum(s);
  if (threadIdx.x == 0) y[blockIdx.x] = s / static_cast<float>(inner);
}

__global__ void softmax_k(const float* __restrict__ x, float* __restrict__ y, int64_t inner) {
  const float* row = x + blockIdx.x * inner;
  float* out = y + blockIdx.x * inner;
  __shared__ float smax, ssum;
  float m = -FLT_MAX;
  for (int64_t i = threadIdx.x; i < inner; i += blockDim.x) m = fmaxf(m, row[i]);
  m = block_max(m);
  if (threadIdx.x == 0) smax = m;
  __syncthreads();
  float s = 0.f;
  for (int64_t i = threadIdx.x; i < inner; i += blockDim.x) s += expf(row[i] - smax);
  s = block_sum(s);
  if (threadIdx.x == 0) ssum = s;
  __syncthreads();
  for (int64_t i = threadIdx.x; i < inner; i += blockDim.x) out[i] = expf(row[i] - smax) / ssum;
}

__global__ void pool2d_k(bool is_max, const float* __restrict__ x, float* __restrict__ y, int C, int H, int W, int OH,
                         int OW, int kh, int kw, int sh, int sw, int ph, int pw, bool count_pad, int64_t n) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  int ow = i % OW, oh = (i / OW) % OH;
  int64_t nc = i / (static_cast<int64_t>(OW) * OH);
  const float* p = x + nc * H * W;
  float acc = is_max ? -FLT_MAX : 0.f;
  int cnt = 0;
  for (int a = 0; a < kh; ++a)
    for (int b = 0; b < kw; ++b) {
      int hh = oh * sh - ph + a, ww = ow * sw - pw + b;
      if (hh < 0 || hh >= H || ww < 0 || ww >= W) continue;
      float v = p[hh * W + ww];
      acc = is_max ? fmaxf(acc, v) : acc + v;
      ++cnt;
    }
  y[i] = is_max ? acc : acc / static_cast<float>(count_pad ? kh * kw : (cnt ? cnt : 1));
}

__global__ void resize_nearest_k(const float* __restrict__ x, float* __restrict__ y, int H, int W, int OH, int OW,
                                 float sh, float sw, int64_t n) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  int ow = i % OW, oh = (i / OW) % OH;
  int64_t nc = i / (static_cast<int64_t>(OW) * OH);
  int hh = min(static_cast<int>(floorf(oh / sh)), H - 1);
  int ww = min(static_cast<int>(floorf(ow / sw)), W - 1);
  y[i] = x[nc * H * W + static_cast<int64_t>(hh) * W + ww];
}

__global__ void add_bias_k(float* __restrict__ y, const float* __restrict__ bias, int C, int64_t HW, int64_t n) {
  int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i < n) y[i] += bias[(i / HW) % C];
}

__global__ void argmax_k(const float* __restrict__ x, int64_t cols, int* __restrict__ idx, float* __restrict__ val) {
  const float* row = x + blockIdx.x * cols;
  float best = -FLT_MAX;
  int bi = 0x7fffffff;
  for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) {
    float v = row[i];
    if (v > best) { best = v; bi = static_cast<int>(i); }  // strided scan keeps the first max per thread
  }
  __shared__ float sv[kThreads];
  __shared__ int si[kThreads];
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
  if (threadIdx.x == 0) { idx[blockIdx.x] = si[0]; val[blockIdx.x] = sv[0]; }
}

}  // namespace

void argmax_rows(const float* x, int64_t rows, int64_t cols, int* idx, float* val, cudaStream_t s) {
  if (rows) argmax_k<<<static_cast<unsigned>(rows), kThreads, 0, s>>>(x, cols, idx, val);
}

void strided_copy(const float* src, float* dst, const Dims& d, int64_t off_src, int64_t off_dst, cudaStream_t s) {
  int64_t n = 1;
  for (int i = 0; i < d.n; ++i) n *= d.shape[i];
  if (n) strided_copy_k<<<blocks(n), kThreads, 0, s>>>(src, dst, d, n, off_src, off_dst);
}
void binary(Binary op, const float* a, const float* b, float* out, const Dims& d, cudaStream_t s) {
  int64_t n = 1;
  for (int i = 0; i < d.n; ++i) n *= d.shape[i];
  if (n) binary_k<<<blocks(n), kThreads, 0, s>>>(op, a, b, out, d, n);
}
void unary(Unary op, const float* x, float* y, int64_t n, cudaStream_t s) {
  if (n) unary_k<<<blocks(n), kThreads, 0, s>>>(op, x, y, n);
}
void hard_sigmoid(const float* x, float* y, int64_t n, float a, float b, cudaStream_t s) {
  if (n) hard_sigmoid_k<<<blocks(n), kThreads, 0, s>>>(x, y, n, a, b);
}
void reduce_mean_trailing(const float* x, float* y, int64_t outer, int64_t inner, cudaStream_t s) {
  if (outer) reduce_mean_k<<<static_cast<unsigned>(outer), kThreads, 0, s>>>(x, y, inner);
}
void softmax_last(const float* x, float* y, int64_t outer, int64_t inner, cudaStream_t s) {
  if (outer) softmax_k<<<static_cast<unsigned>(outer), kThreads, 0, s>>>(x, y, inner);
}
void pool2d(bool is_max, const float* x, float* y, int N, int C, int H, int W, int OH, int OW, int kh, int kw, int sh,
            int sw, int ph, int pw, bool count_pad, cudaStream_t s) {
  int64_t n = static_cast<int64_t>(N) * C * OH * OW;
  if (n) pool2d_k<<<blocks(n), kThreads, 0, s>>>(is_max, x, y, C, H, W, OH, OW, kh, kw, sh, sw, ph, pw, count_pad, n);
}
void resize_nearest(const float* x, float* y, int NC, int H, int W, int OH, int OW, float sh, float sw, cudaStream_t s) {
  int64_t n = static_cast<int64_t>(NC) * OH * OW;
  if (n) resize_nearest_k<<<blocks(n), kThreads, 0, s>>>(x, y, H, W, OH, OW, sh, sw, n);
}
void add_bias_nchw(float* y, const float* bias, int N, int C, int64_t HW, cudaStream_t s) {
  int64_t n = static_cast<int64_t>(N) * C * HW;
  if (n) add_bias_k<<<blocks(n), kThreads, 0, s>>>(y, bias, C, HW, n);
}

}  // namespace k
