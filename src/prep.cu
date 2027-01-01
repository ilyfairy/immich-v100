#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cmath>

#include "prep.cuh"

namespace prep {
namespace {

constexpr int kPrec = 22;
__device__ __forceinline__ uint8_t clip8(int v) {
  v >>= kPrec;
  return static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
}

__global__ void lanczos_h_k(const uint8_t* __restrict__ in, int in_w, uint8_t* __restrict__ out, int out_w, int rows, int row_offset,
                            int ksize, const int* __restrict__ bounds, const int32_t* __restrict__ kk) {
  int xx = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (xx >= out_w || y >= rows) return;
  const uint8_t* line = in + static_cast<int64_t>(y + row_offset) * in_w * 3;
  int xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1];
  const int32_t* k = kk + static_cast<int64_t>(xx) * ksize;
  int s0 = 1 << (kPrec - 1), s1 = s0, s2 = s0;
  for (int x = 0; x < xmax; ++x) {
    const uint8_t* p = line + (x + xmin) * 3;
    int w = k[x];
    s0 += p[0] * w;
    s1 += p[1] * w;
    s2 += p[2] * w;
  }
  uint8_t* o = out + (static_cast<int64_t>(y) * out_w + xx) * 3;
  o[0] = clip8(s0);
  o[1] = clip8(s1);
  o[2] = clip8(s2);
}

__global__ void lanczos_v_k(const uint8_t* __restrict__ in, int w, uint8_t* __restrict__ out, int out_h, int ksize,
                            const int* __restrict__ bounds, const int32_t* __restrict__ kk) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, yy = blockIdx.y;
  if (x >= w || yy >= out_h) return;
  int ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1];
  const int32_t* k = kk + static_cast<int64_t>(yy) * ksize;
  int s0 = 1 << (kPrec - 1), s1 = s0, s2 = s0;
  for (int y = 0; y < ymax; ++y) {
    const uint8_t* p = in + (static_cast<int64_t>(y + ymin) * w + x) * 3;
    int wt = k[y];
    s0 += p[0] * wt;
    s1 += p[1] * wt;
    s2 += p[2] * wt;
  }
  uint8_t* o = out + (static_cast<int64_t>(yy) * w + x) * 3;
  o[0] = clip8(s0);
  o[1] = clip8(s1);
  o[2] = clip8(s2);
}

template <class T>
__global__ void det_canvas_k(const uint8_t* __restrict__ rgb, int ch, int cw, T* __restrict__ canvas, int H, int W) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (x >= W || y >= H) return;
  const float scale = static_cast<float>(1.0 / 127.5);
  float v[3] = {-1.f, -1.f, -1.f};
  if (y < ch && x < cw) {
    const uint8_t* p = rgb + (static_cast<int64_t>(y) * cw + x) * 3;
    for (int k = 0; k < 3; ++k) {  // NHWC channel k = plane k = BGR: RGB channel 2-k
      float t = __fmul_rn(static_cast<float>(p[2 - k]), scale);
      v[k] = __fsub_rn(t, 1.0f);
    }
  }
  T* o = canvas + (static_cast<int64_t>(y) * W + x) * 3;
  for (int k = 0; k < 3; ++k) {
    if constexpr (sizeof(T) == 2) o[k] = __float2half_rn(v[k]);
    else o[k] = v[k];
  }
}

}  // namespace

void lanczos_h(const uint8_t* in, int in_w, uint8_t* out, int out_w, int rows, int row_offset, int ksize, const int* bounds,
               const int32_t* kk, cudaStream_t s) {
  dim3 grid((out_w + 127) / 128, rows);
  if (rows > 0 && out_w > 0) lanczos_h_k<<<grid, 128, 0, s>>>(in, in_w, out, out_w, rows, row_offset, ksize, bounds, kk);
}
void lanczos_v(const uint8_t* in, int w, uint8_t* out, int out_h, int ksize, const int* bounds, const int32_t* kk, cudaStream_t s) {
  dim3 grid((w + 127) / 128, out_h);
  if (out_h > 0 && w > 0) lanczos_v_k<<<grid, 128, 0, s>>>(in, w, out, out_h, ksize, bounds, kk);
}
void det_canvas(const uint8_t* rgb, int ch, int cw, void* canvas, bool half, int H, int W, cudaStream_t s) {
  dim3 grid((W + 127) / 128, H);
  if (half) det_canvas_k<__half><<<grid, 128, 0, s>>>(rgb, ch, cw, static_cast<__half*>(canvas), H, W);
  else det_canvas_k<float><<<grid, 128, 0, s>>>(rgb, ch, cw, static_cast<float*>(canvas), H, W);
}

namespace {

__device__ __forceinline__ int box_of(const CropBox* b, int n, long long idx, bool out) {
  int lo = 0, hi = n - 1;  // last box whose prefix <= idx
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if ((out ? b[mid].opix0 : b[mid].pix0) <= idx) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// Pillow's BICUBIC macro, double precision, no FMA contraction (PIL is compiled without contraction).
__device__ __forceinline__ double bicubic(double v1, double v2, double v3, double v4, double d) {
  double p1 = v2;
  double p2 = __dadd_rn(-v1, v3);
  double p3 = __dsub_rn(__dadd_rn(__dmul_rn(2.0, __dsub_rn(v1, v2)), v3), v4);
  double p4 = __dadd_rn(__dsub_rn(__dadd_rn(-v1, v2), v3), v4);
  return __dadd_rn(p1, __dmul_rn(d, __dadd_rn(p2, __dmul_rn(d, __dadd_rn(p3, __dmul_rn(d, p4))))));
}

__global__ void perspective_k(const uint8_t* __restrict__ src, int w, int h, const CropBox* __restrict__ boxes, int n, long long total,
                              uint8_t* __restrict__ crops) {
  long long idx = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (idx >= total) return;
  const CropBox& B = boxes[box_of(boxes, n, idx, false)];
  int local = static_cast<int>(idx - B.pix0), ox = local % B.cw, oy = local / B.cw;
  uint8_t* out = crops + B.crop_off + static_cast<long long>(local) * 3;
  const double* a = B.a;
  double xin0 = ox + 0.5, yin0 = oy + 0.5;
  double den = __dadd_rn(__dadd_rn(__dmul_rn(a[6], xin0), __dmul_rn(a[7], yin0)), 1.0);
  double xin = __ddiv_rn(__dadd_rn(__dadd_rn(__dmul_rn(a[0], xin0), __dmul_rn(a[1], yin0)), a[2]), den);
  double yin = __ddiv_rn(__dadd_rn(__dadd_rn(__dmul_rn(a[3], xin0), __dmul_rn(a[4], yin0)), a[5]), den);
  if (xin < 0.0 || xin >= w || yin < 0.0 || yin >= h) { out[0] = out[1] = out[2] = 0; return; }
  xin = __dsub_rn(xin, 0.5);
  yin = __dsub_rn(yin, 0.5);
  int x = xin < 0.0 ? static_cast<int>(floor(xin)) : static_cast<int>(xin);
  int y = yin < 0.0 ? static_cast<int>(floor(yin)) : static_cast<int>(yin);
  double dx = __dsub_rn(xin, static_cast<double>(x)), dy = __dsub_rn(yin, static_cast<double>(y));
  --x;
  --y;
  auto xc = [w](int v) { return v < 0 ? 0 : v < w ? v : w - 1; };
  int x0 = xc(x) * 3, x1 = xc(x + 1) * 3, x2 = xc(x + 2) * 3, x3 = xc(x + 3) * 3;
  int y0 = y < 0 ? 0 : y < h ? y : h - 1;
  for (int b = 0; b < 3; ++b) {
    const uint8_t* in = src + static_cast<long long>(y0) * w * 3 + b;
    double v1 = bicubic(in[x0], in[x1], in[x2], in[x3], dx), v2, v3, v4;
    if (y + 1 >= 0 && y + 1 < h) { in = src + static_cast<long long>(y + 1) * w * 3 + b; v2 = bicubic(in[x0], in[x1], in[x2], in[x3], dx); }
    else v2 = v1;
    if (y + 2 >= 0 && y + 2 < h) { in = src + static_cast<long long>(y + 2) * w * 3 + b; v3 = bicubic(in[x0], in[x1], in[x2], in[x3], dx); }
    else v3 = v2;
    if (y + 3 >= 0 && y + 3 < h) { in = src + static_cast<long long>(y + 3) * w * 3 + b; v4 = bicubic(in[x0], in[x1], in[x2], in[x3], dx); }
    else v4 = v3;
    double v = bicubic(v1, v2, v3, v4, dy);
    out[b] = v <= 0.0 ? 0 : v >= 255.0 ? 255 : static_cast<uint8_t>(v);
  }
}

__global__ void resize_k(const uint8_t* __restrict__ crops, const CropBox* __restrict__ boxes, const int* __restrict__ tabs, int n,
                         long long total, float* __restrict__ out) {
  long long idx = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (idx >= total) return;
  const CropBox& B = boxes[box_of(boxes, n, idx, true)];
  int local = static_cast<int>(idx - B.opix0), dx = local % B.rw, dy = local / B.rw;
  const uint8_t* crop = crops + B.crop_off;
  // source image of the resize: the crop, or the crop rotated 90 degrees counter-clockwise
  int sh = B.upright ? B.cw : B.ch;
  auto px = [&](int x, int y) -> const uint8_t* {
    return B.upright ? crop + (static_cast<long long>(x) * B.cw + (B.cw - 1 - y)) * 3 : crop + (static_cast<long long>(y) * B.cw + x) * 3;
  };
  int v[3];
  if (B.area2) {  // (a + b + c + d + 2) >> 2
    const uint8_t *p0 = px(2 * dx, 2 * dy), *p1 = px(2 * dx + 1, 2 * dy), *p2 = px(2 * dx, 2 * dy + 1), *p3 = px(2 * dx + 1, 2 * dy + 1);
    for (int c = 0; c < 3; ++c) v[c] = (p0[c] + p1[c] + p2[c] + p3[c] + 2) >> 2;
  } else {
    const int* t = tabs + B.tab;
    int sx = t[dx], a0 = t[B.rw + dx], a1 = t[2 * B.rw + dx];
    int sy = t[3 * B.rw + dy], b0 = t[3 * B.rw + 48 + dy], b1 = t[3 * B.rw + 96 + dy];
    int r0 = sy < 0 ? 0 : sy < sh ? sy : sh - 1, r1 = sy + 1 < 0 ? 0 : sy + 1 < sh ? sy + 1 : sh - 1;
    for (int c = 0; c < 3; ++c) {
      int s0 = px(sx, r0)[c] * a0, s1 = px(sx, r1)[c] * a0;
      if (a1) { s0 += px(sx + 1, r0)[c] * a1; s1 += px(sx + 1, r1)[c] * a1; }  // a1 != 0 only where sx + 1 < width
      int r = (((b0 * (s0 >> 4)) >> 16) + ((b1 * (s1 >> 4)) >> 16) + 2) >> 2;
      v[c] = r > 255 ? 255 : r;
    }
  }
  const float scale = 1.0f / 127.5f;  // == np.float32(1.0 / 127.5)
  float* o = out + B.out_off + static_cast<long long>(dy) * B.bw + dx;
  for (int ci = 0; ci < 3; ++ci)  // BGR planes
    o[static_cast<long long>(ci) * 48 * B.bw] = __fsub_rn(__fmul_rn(static_cast<float>(v[2 - ci]), scale), 1.0f);
}

}  // namespace

void resize_tables(int src_w, int src_h, int dst_w, int dst_h, int* area2, int* tab) {
  double inv_sx = static_cast<double>(dst_w) / src_w, inv_sy = static_cast<double>(dst_h) / src_h;
  double scale_x = 1. / inv_sx, scale_y = 1. / inv_sy;
  int iscale_x = static_cast<int>(std::lrint(scale_x)), iscale_y = static_cast<int>(std::lrint(scale_y));
  bool area_fast = std::abs(scale_x - iscale_x) < DBL_EPSILON && std::abs(scale_y - iscale_y) < DBL_EPSILON;
  *area2 = area_fast && iscale_x == 2 && iscale_y == 2;
  auto sat16 = [](float v) { long r = std::lrintf(v); return static_cast<int>(r < -32768 ? -32768 : r > 32767 ? 32767 : r); };
  for (int dx = 0; dx < dst_w; ++dx) {
    float fx = static_cast<float>((dx + 0.5) * scale_x - 0.5);
    int sx = static_cast<int>(std::floor(fx));
    fx -= sx;
    if (sx < 0) { fx = 0.f; sx = 0; }
    if (sx + 1 >= src_w && sx >= src_w - 1) { fx = 0.f; sx = src_w - 1; }
    tab[dx] = sx;
    tab[dst_w + dx] = sat16((1.f - fx) * 2048);
    tab[2 * dst_w + dx] = sat16(fx * 2048);
  }
  int* ty = tab + 3 * dst_w;
  for (int dy = 0; dy < dst_h; ++dy) {
    float fy = static_cast<float>((dy + 0.5) * scale_y - 0.5);
    int sy = static_cast<int>(std::floor(fy));
    fy -= sy;
    ty[dy] = sy;
    ty[dst_h + dy] = sat16((1.f - fy) * 2048);
    ty[2 * dst_h + dy] = sat16(fy * 2048);
  }
}

void perspective_crops(const uint8_t* rgb, int w, int h, const CropBox* boxes, int n, long long total_pix, uint8_t* crops, cudaStream_t s) {
  if (!n || !total_pix) return;
  perspective_k<<<static_cast<unsigned>((total_pix + 255) / 256), 256, 0, s>>>(rgb, w, h, boxes, n, total_pix, crops);
}

__global__ void fill_canvas_k(float* dst, size_t count, float value) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = value;
}

void fill_canvas(float* dst, size_t count, float value, cudaStream_t s) {
  if (value == 0.f) cudaMemsetAsync(dst, 0, count * sizeof(float), s);
  else if (count) fill_canvas_k<<<static_cast<unsigned>((count + 255) / 256), 256, 0, s>>>(dst, count, value);
}

void resize_crops(const uint8_t* crops, const CropBox* boxes, const int* tabs, int n, long long total_opix, float* out, cudaStream_t s) {
  if (!n || !total_opix) return;
  resize_k<<<static_cast<unsigned>((total_opix + 255) / 256), 256, 0, s>>>(crops, boxes, tabs, n, total_opix, out);
}

__global__ void db_mask_k(const float* __restrict__ p, int ldp, int cw, int ch, float th, uint8_t* __restrict__ m) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (x >= cw || y >= ch) return;
  const float* r = p + static_cast<long long>(y) * ldp;
  bool v = r[x] > th || (x > 0 && r[x - 1] > th);
  if (y > 0) v = v || r[x - ldp] > th || (x > 0 && r[x - 1 - ldp] > th);
  m[static_cast<long long>(y) * cw + x] = v ? 1 : 0;
}

void db_mask(const float* p, int ldp, int cw, int ch, float th, uint8_t* m, cudaStream_t s) {
  if (cw <= 0 || ch <= 0) return;
  db_mask_k<<<dim3((cw + 255) / 256, ch), 256, 0, s>>>(p, ldp, cw, ch, th, m);
}

// JPEG 4:2:0 uses centered chroma. Sample a 3:1 triangle on each axis, with edge
// replication and alternating rounding bias to match libjpeg's fancy upsampler.
__device__ __forceinline__ int chroma420(const uint8_t* plane, int pitch, int x, int y, int w, int h) {
  const int u = x / 2, v = y / 2;
  const int nx = min((w - 1) / 2, max(0, u + ((x & 1) ? 1 : -1)));
  const int ny = min((h - 1) / 2, max(0, v + ((y & 1) ? 1 : -1)));
  const uint8_t* a = plane + (v / 8) * 24 * pitch + (v % 8) * (pitch / 2);
  const uint8_t* b = plane + (ny / 8) * 24 * pitch + (ny % 8) * (pitch / 2);
  return ((9 * a[u] + 3 * (a[nx] + b[u]) + b[nx] + 8 - (x & 1)) >> 4) - 128;
}

__global__ void jpeg420_rgb_k(const uint8_t* __restrict__ src, uint8_t* __restrict__ rgb, int w, int h, int pitch) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const int luma = src[(y / 16 * 24 + y % 16) * pitch + x];
  const int cb = chroma420(src + 16 * pitch, pitch, x, y, w, h);
  const int cr = chroma420(src + 20 * pitch, pitch, x, y, w, h);
  const int r = luma + ((91881 * cr + 32768) >> 16);
  const int g = luma + ((32768 - 22554 * cb - 46802 * cr) >> 16);
  const int b = luma + ((116130 * cb + 32768) >> 16);
  uint8_t* dst = rgb + (y * w + x) * 3;
  dst[0] = min(255, max(0, r));
  dst[1] = min(255, max(0, g));
  dst[2] = min(255, max(0, b));
}

void jpeg420_rgb(const uint8_t* src, uint8_t* rgb, int w, int h, int pitch, cudaStream_t stream) {
  jpeg420_rgb_k<<<dim3((w + 31) / 32, (h + 7) / 8), dim3(32, 8), 0, stream>>>(src, rgb, w, h, pitch);
}

__global__ void clip_normalize_k(const uint8_t* rgb, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = __fdiv_rn(static_cast<float>(rgb[i]), 255.f);  // np.asarray(img, float32) / 255.0
  v = __fmul_rn(v, 2.f);                                    // img *= 1.0 / std
  out[i] = __fsub_rn(v, 1.f);                               // img -= mean / std
}

void clip_normalize(const uint8_t* rgb, float* out, int n, cudaStream_t s) {
  if (n > 0) clip_normalize_k<<<(n + 255) / 256, 256, 0, s>>>(rgb, out, n);
}

__device__ __forceinline__ int skip_col(int x, int s, int d) { return x < s ? x : max(s, x - d); }

__global__ void gather_rows_k(const float* __restrict__ base, const long long* __restrict__ src_off, const int* __restrict__ src_w, int C, int H,
                              int Wc, float* __restrict__ y, int64_t n) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int c = static_cast<int>(i % C);
    int64_t q = i / C;
    const int w = static_cast<int>(q % Wc);
    q /= Wc;
    const int h = static_cast<int>(q % H);
    const int b = static_cast<int>(q / H);
    y[i] = base[src_off[b] + (static_cast<int64_t>(c) * H + h) * src_w[b] + w];
  }
}
void gather_nchw_rows_nhwc(const float* base, const long long* src_off, const int* src_w, int B, int C, int H, int Wc, float* y, cudaStream_t s) {
  const int64_t n = static_cast<int64_t>(B) * C * H * Wc;
  if (n) gather_rows_k<<<static_cast<unsigned>(std::min<int64_t>((n + 255) / 256, 65535)), 256, 0, s>>>(base, src_off, src_w, C, H, Wc, y, n);
}

__global__ void expand_cols_k(const float4* __restrict__ x, int H, int wc, int C4, int st, const int* __restrict__ prm, int max_wv, float* __restrict__ dst,
                              const long long* __restrict__ dst_off) {
  const int b = blockIdx.y;
  const int wv = prm[2 * b + 1] / st, sc = prm[2 * b] / st, d = wv - wc;
  const int64_t n = static_cast<int64_t>(H) * wv * C4;
  float4* o = reinterpret_cast<float4*>(dst + dst_off[b]);
  const float4* xb = x + static_cast<int64_t>(b) * H * wc * C4;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int c = static_cast<int>(i % C4);
    const int64_t q = i / C4;
    const int w = static_cast<int>(q % wv), h = static_cast<int>(q / wv);
    o[i] = xb[(static_cast<int64_t>(h) * wc + skip_col(w, sc, d)) * C4 + c];
  }
  (void)max_wv;
}
void expand_cols_nhwc(const float* x, int B, int H, int wc, int C, int st, const int* prm, int max_wv, float* dst, const long long* dst_off,
                      cudaStream_t s) {
  if (!B) return;
  const int64_t per = static_cast<int64_t>(H) * (max_wv / st) * (C / 4);
  dim3 grid(static_cast<unsigned>(std::min<int64_t>((per + 255) / 256, 4096)), B);
  expand_cols_k<<<grid, 256, 0, s>>>(reinterpret_cast<const float4*>(x), H, wc, C / 4, st, prm, max_wv, dst, dst_off);
}

// the per-pixel arithmetic of resize_k (OpenCV's 8U INTER_LINEAR fixed point / the exact 2x INTER_AREA case), any size
__global__ void face_letterbox_k(const uint8_t* __restrict__ src, int w, int h, int nw, int nh, const int* __restrict__ tab, int area2, int size,
                                 float* __restrict__ out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size * size) return;
  const int dx = idx % size, dy = idx / size;
  int v[3] = {0, 0, 0};
  if (dx < nw && dy < nh) {
    auto px = [&](int x, int y) { return src + (static_cast<long long>(y) * w + x) * 3; };
    if (area2) {
      const uint8_t *p0 = px(2 * dx, 2 * dy), *p1 = px(2 * dx + 1, 2 * dy), *p2 = px(2 * dx, 2 * dy + 1), *p3 = px(2 * dx + 1, 2 * dy + 1);
      for (int c = 0; c < 3; ++c) v[c] = (p0[c] + p1[c] + p2[c] + p3[c] + 2) >> 2;
    } else {
      const int sx = tab[dx], a0 = tab[nw + dx], a1 = tab[2 * nw + dx];
      const int* ty = tab + 3 * nw;
      const int sy = ty[dy], b0 = ty[nh + dy], b1 = ty[2 * nh + dy];
      const int r0 = sy < 0 ? 0 : sy < h ? sy : h - 1, r1 = sy + 1 < 0 ? 0 : sy + 1 < h ? sy + 1 : h - 1;
      for (int c = 0; c < 3; ++c) {
        int s0 = px(sx, r0)[c] * a0, s1 = px(sx, r1)[c] * a0;
        if (a1) { s0 += px(sx + 1, r0)[c] * a1; s1 += px(sx + 1, r1)[c] * a1; }
        const int r = (((b0 * (s0 >> 4)) >> 16) + ((b1 * (s1 >> 4)) >> 16) + 2) >> 2;
        v[c] = r > 255 ? 255 : r;
      }
    }
  }
  float* o = out + static_cast<long long>(idx) * 3;
  for (int c = 0; c < 3; ++c) o[c] = __fsub_rn(__fmul_rn(static_cast<float>(v[c]), 0.0078125f), 0.99609375f);
}
__global__ void face_candidates_k(const float* __restrict__ h8, const float* __restrict__ h16, const float* __restrict__ h32, int f8, int f16, int f32,
                                  float lth, float* __restrict__ out, int cap) {
  const int n8 = f8 * f8 * 2, n16 = f16 * f16 * 2, n32 = f32 * f32 * 2;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= n8 + n16 + n32) return;
  const int l = id < n8 ? 0 : id < n8 + n16 ? 1 : 2, i = id - (l == 0 ? 0 : l == 1 ? n8 : n8 + n16);
  const float* T = (l == 0 ? h8 : l == 1 ? h16 : h32) + static_cast<long long>(i >> 1) * 32;
  const int a = i & 1;
  const float logit = T[a];
  if (!(logit >= lth)) return;
  const int slot = atomicAdd(reinterpret_cast<int*>(out), 1);
  if (slot >= cap) return;
  float* r = out + 1 + 16 * static_cast<long long>(slot);
  r[0] = __int_as_float(id);
  r[1] = logit;
  for (int j = 0; j < 4; ++j) r[2 + j] = T[2 + a * 4 + j];
  for (int k = 0; k < 10; ++k) r[6 + k] = T[10 + a * 10 + k];
}
void face_candidates(const float* head8, const float* head16, const float* head32, int size, float lth, float* out, int cap, cudaStream_t s) {
  const int f8 = size / 8, f16 = size / 16, f32 = size / 32, n = (f8 * f8 + f16 * f16 + f32 * f32) * 2;
  face_candidates_k<<<(n + 255) / 256, 256, 0, s>>>(head8, head16, head32, f8, f16, f32, lth, out, cap);
}

void face_letterbox(const uint8_t* rgb, int w, int h, int nw, int nh, const int* tab, int area2, int size, float* out, cudaStream_t s) {
  const int n = size * size;
  face_letterbox_k<<<(n + 255) / 256, 256, 0, s>>>(rgb, w, h, nw, nh, tab, area2, size, out);
}

}  // namespace prep
