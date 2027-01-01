#include "pil.h"

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <climits>
#include <cstring>
#include <exception>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "jpeglib.h"
#include "jerror.h"

namespace pil {
namespace {

constexpr double kPi = 3.14159265358979323846;  // M_PI
constexpr int kPrecisionBits = 32 - 8 - 2;

double sinc_filter(double x) {
  if (x == 0.0) return 1.0;
  x = x * kPi;
  return std::sin(x) / x;
}
double lanczos_filter(double x) {
  if (-3.0 <= x && x < 3.0) return sinc_filter(x) * sinc_filter(x / 3);
  return 0.0;
}
constexpr double kLanczosSupport = 3.0;
// bicubic_filter (a = -0.5), support 2
double bicubic_filter(double x) {
  constexpr double a = -0.5;
  if (x < 0.0) x = -x;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}
constexpr double kBicubicSupport = 2.0;
struct Filter { double (*fn)(double); double support; };
constexpr Filter kLanczos{lanczos_filter, kLanczosSupport}, kBicubic{bicubic_filter, kBicubicSupport};

inline uint8_t clip8(int in) {
  int v = in >> kPrecisionBits;  // arithmetic shift, as in Pillow's lookup table index
  return static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
}

// precompute_coeffs + normalize_coeffs_8bpc
int precompute(int in_size, float in0, float in1, int out_size, std::vector<int>& bounds, std::vector<int32_t>& kk,
               const Filter& filter = kLanczos) {
  double filterscale, scale;
  filterscale = scale = static_cast<double>(in1 - in0) / out_size;
  if (filterscale < 1.0) filterscale = 1.0;
  double support = filter.support * filterscale;
  int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  std::vector<double> pre(static_cast<size_t>(out_size) * ksize);
  bounds.assign(static_cast<size_t>(out_size) * 2, 0);
  double inv_filterscale = 1.0 / filterscale;
  for (int xx = 0; xx < out_size; ++xx) {
    double center = in0 + (xx + 0.5) * scale;
    double ww = 0.0;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double* k = &pre[static_cast<size_t>(xx) * ksize];
    int x = 0;
    for (; x < xmax; ++x) {
      double w = filter.fn((x + xmin - center + 0.5) * inv_filterscale);
      k[x] = w;
      ww += w;
    }
    if (ww != 0.0)
      for (x = 0; x < xmax; ++x) k[x] /= ww;
    for (; x < ksize; ++x) k[x] = 0;
    bounds[xx * 2 + 0] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  kk.resize(pre.size());
  for (size_t i = 0; i < pre.size(); ++i)
    kk[i] = pre[i] < 0 ? static_cast<int32_t>(-0.5 + pre[i] * (1 << kPrecisionBits))
                       : static_cast<int32_t>(0.5 + pre[i] * (1 << kPrecisionBits));
  return ksize;
}

void horizontal(const uint8_t* in, int in_w, int out_w, int rows, int row_offset, int ksize, const std::vector<int>& bounds,
                const std::vector<int32_t>& kk, std::vector<uint8_t>& out) {
  out.resize(static_cast<size_t>(out_w) * rows * 3);
#pragma omp parallel for schedule(static)
  for (int yy = 0; yy < rows; ++yy) {
    const uint8_t* line = in + static_cast<size_t>(yy + row_offset) * in_w * 3;
    uint8_t* o = out.data() + static_cast<size_t>(yy) * out_w * 3;
    for (int xx = 0; xx < out_w; ++xx) {
      int xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1];
      const int32_t* k = &kk[static_cast<size_t>(xx) * ksize];
      int s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
      for (int x = 0; x < xmax; ++x) {
        const uint8_t* p = line + (x + xmin) * 3;
        s0 += p[0] * k[x];
        s1 += p[1] * k[x];
        s2 += p[2] * k[x];
      }
      o[xx * 3 + 0] = clip8(s0);
      o[xx * 3 + 1] = clip8(s1);
      o[xx * 3 + 2] = clip8(s2);
    }
  }
}

void vertical(const uint8_t* in, int w, int out_h, int ksize, const std::vector<int>& bounds, const std::vector<int32_t>& kk,
              std::vector<uint8_t>& out) {
  out.resize(static_cast<size_t>(w) * out_h * 3);
#pragma omp parallel for schedule(static)
  for (int yy = 0; yy < out_h; ++yy) {
    const int32_t* k = &kk[static_cast<size_t>(yy) * ksize];
    int ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1];
    uint8_t* o = out.data() + static_cast<size_t>(yy) * w * 3;
    for (int xx = 0; xx < w; ++xx) {
      int s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
      for (int y = 0; y < ymax; ++y) {
        const uint8_t* p = in + (static_cast<size_t>(y + ymin) * w + xx) * 3;
        s0 += p[0] * k[y];
        s1 += p[1] * k[y];
        s2 += p[2] * k[y];
      }
      o[xx * 3 + 0] = clip8(s0);
      o[xx * 3 + 1] = clip8(s1);
      o[xx * 3 + 2] = clip8(s2);
    }
  }
}

}  // namespace

namespace {
ResamplePlan plan(int w, int h, int ow, int oh, const Filter& f) {
  ResamplePlan p;
  float box[4] = {0.f, 0.f, static_cast<float>(w), static_cast<float>(h)};
  p.need_h = ow != w || box[0] != 0.f || box[2] != ow;
  p.need_v = oh != h || box[1] != 0.f || box[3] != oh;
  p.horizontal_first = !((h - oh) > 0 && (h - oh) > (w - ow) * 2);
  p.ybox_first = 0;
  p.ybox_last = h;
  if ((p.need_h && p.horizontal_first) || p.need_v) p.ksize_v = precompute(h, box[1], box[3], oh, p.bounds_v, p.kk_v, f);
  if (p.need_h) {
    if (p.horizontal_first) {
      p.ybox_first = p.bounds_v[0];
      p.ybox_last = p.bounds_v[oh * 2 - 2] + p.bounds_v[oh * 2 - 1];
      if (p.ybox_first != 0)
        for (int i = 0; i < oh; ++i) p.bounds_v[i * 2] -= p.ybox_first;
    }
    p.ksize_h = precompute(w, box[0], box[2], ow, p.bounds_h, p.kk_h, f);
  }
  return p;
}
}  // namespace

ResamplePlan plan_lanczos(int w, int h, int ow, int oh) { return plan(w, h, ow, oh, kLanczos); }
ResamplePlan plan_bicubic(int w, int h, int ow, int oh) { return plan(w, h, ow, oh, kBicubic); }

void resize_lanczos(const uint8_t* src, int w, int h, int ow, int oh, std::vector<uint8_t>& dst) {
  float box[4] = {0.f, 0.f, static_cast<float>(w), static_cast<float>(h)};
  bool need_h = ow != w || box[0] != 0.f || box[2] != ow;
  bool need_v = oh != h || box[1] != 0.f || box[3] != oh;
  bool horizontal_first = !((h - oh) > 0 && (h - oh) > (w - ow) * 2);
  std::vector<int> bh, bv;
  std::vector<int32_t> kh, kv;
  int ksv = 0, ksh = 0, ybox_first = 0, ybox_last = h;
  if ((need_h && horizontal_first) || need_v) ksv = precompute(h, box[1], box[3], oh, bv, kv);
  if (need_h) {
    if (horizontal_first) {
      ybox_first = bv[0];
      ybox_last = bv[oh * 2 - 2] + bv[oh * 2 - 1];
      if (ybox_first != 0)
        for (int i = 0; i < oh; ++i) bv[i * 2] -= ybox_first;
    }
    ksh = precompute(w, box[0], box[2], ow, bh, kh);
  }
  std::vector<uint8_t> tmp;
  const uint8_t* cur = src;
  int cw = w;
  bool have = false;
  if (horizontal_first) {
    if (need_h) {
      horizontal(cur, cw, ow, ybox_last - ybox_first, ybox_first, ksh, bh, kh, tmp);
      cur = tmp.data();
      cw = ow;
      have = true;
    }
    if (need_v) {
      vertical(cur, cw, oh, ksv, bv, kv, dst);
      return;
    }
  } else {
    if (need_v) {
      vertical(cur, cw, oh, ksv, bv, kv, tmp);
      cur = tmp.data();
      have = true;
    }
    if (need_h) {
      horizontal(cur, cw, ow, oh, 0, ksh, bh, kh, dst);
      return;
    }
  }
  if (have) dst = std::move(tmp);
  else dst.assign(src, src + static_cast<size_t>(w) * h * 3);
}

void perspective_bicubic(const uint8_t* src, int w, int h, int ow, int oh, const double a[8], std::vector<uint8_t>& dst) {
  dst.assign(static_cast<size_t>(ow) * oh * 3, 0);
  auto xclip = [w](int x) { return x < 0 ? 0 : x < w ? x : w - 1; };
  auto yclip = [h](int y) { return y < 0 ? 0 : y < h ? y : h - 1; };
  auto floor_i = [](double v) { return v < 0.0 ? static_cast<int>(std::floor(v)) : static_cast<int>(v); };
  auto cubic = [](double v1, double v2, double v3, double v4, double d) {
    double p1 = v2, p2 = -v1 + v3, p3 = 2 * (v1 - v2) + v3 - v4, p4 = -v1 + v2 - v3 + v4;
    return p1 + d * (p2 + d * (p3 + d * p4));
  };
  for (int oy = 0; oy < oh; ++oy) {
    for (int ox = 0; ox < ow; ++ox) {
      double xin0 = ox + 0.5, yin0 = oy + 0.5;
      double den = a[6] * xin0 + a[7] * yin0 + 1;
      double xin = (a[0] * xin0 + a[1] * yin0 + a[2]) / den;
      double yin = (a[3] * xin0 + a[4] * yin0 + a[5]) / den;
      if (xin < 0.0 || xin >= w || yin < 0.0 || yin >= h) continue;  // fill: stays 0
      xin -= 0.5;
      yin -= 0.5;
      int x = floor_i(xin), y = floor_i(yin);
      double dx = xin - x, dy = yin - y;
      --x;
      --y;
      int x0 = xclip(x) * 3, x1 = xclip(x + 1) * 3, x2 = xclip(x + 2) * 3, x3 = xclip(x + 3) * 3;
      uint8_t* out = &dst[(static_cast<size_t>(oy) * ow + ox) * 3];
      for (int b = 0; b < 3; ++b) {
        const uint8_t* in = src + static_cast<size_t>(yclip(y)) * w * 3 + b;
        double v1 = cubic(in[x0], in[x1], in[x2], in[x3], dx), v2, v3, v4;
        if (y + 1 >= 0 && y + 1 < h) { in = src + static_cast<size_t>(y + 1) * w * 3 + b; v2 = cubic(in[x0], in[x1], in[x2], in[x3], dx); }
        else v2 = v1;
        if (y + 2 >= 0 && y + 2 < h) { in = src + static_cast<size_t>(y + 2) * w * 3 + b; v3 = cubic(in[x0], in[x1], in[x2], in[x3], dx); }
        else v3 = v2;
        if (y + 3 >= 0 && y + 3 < h) { in = src + static_cast<size_t>(y + 3) * w * 3 + b; v4 = cubic(in[x0], in[x1], in[x2], in[x3], dx); }
        else v4 = v3;
        double v = cubic(v1, v2, v3, v4, dy);
        out[b] = v <= 0.0 ? 0 : v >= 255.0 ? 255 : static_cast<uint8_t>(v);
      }
    }
  }
}

void rotate90(const uint8_t* src, int w, int h, std::vector<uint8_t>& dst) {
  // numpy.rot90 / PIL ROTATE_90: out[r][c] = in[c][w-1-r], out is (w rows) x (h cols)
  dst.resize(static_cast<size_t>(w) * h * 3);
  for (int r = 0; r < w; ++r)
    for (int c = 0; c < h; ++c)
      for (int b = 0; b < 3; ++b) dst[(static_cast<size_t>(r) * h + c) * 3 + b] = src[(static_cast<size_t>(c) * w + (w - 1 - r)) * 3 + b];
}

namespace {
// Image.open raises DecompressionBombError above twice Image.MAX_IMAGE_PIXELS
constexpr uint64_t kMaxPixels = 2ull * 89478485;

struct JpegErr {
  jpeg_error_mgr pub;
  std::jmp_buf jb;
  bool eof;  // the data ended while the decoder still needed input (JWRN_JPEG_EOF)
};
void jpeg_error_exit(j_common_ptr c) { std::longjmp(reinterpret_cast<JpegErr*>(c->err)->jb, 1); }
void jpeg_quiet(j_common_ptr) {}
void jpeg_emit(j_common_ptr c, int level) {  // warnings are ignored as in Pillow, except for the one noted
  if (level >= 0) return;
  ++c->err->num_warnings;
  if (c->err->msg_code == JWRN_JPEG_EOF) reinterpret_cast<JpegErr*>(c->err)->eof = true;
}

// The libjpeg part. Fatal errors leave through longjmp: nothing with a destructor lives in this frame and no C++
// exception crosses it (alloc returns null and rows_done false instead of throwing).
template <class Alloc, class Rows>
bool decode(const uint8_t* data, size_t size, Alloc& alloc, Rows& rows_done, int& w, int& h, int* pitch420) {
  jpeg_decompress_struct ci;
  JpegErr err;
  ci.err = jpeg_std_error(&err.pub);
  err.pub.error_exit = jpeg_error_exit;
  err.pub.output_message = jpeg_quiet;
  err.pub.emit_message = jpeg_emit;
  err.eof = false;
  if (setjmp(err.jb)) {
    jpeg_destroy_decompress(&ci);
    return false;
  }
  jpeg_create_decompress(&ci);
  jpeg_mem_src(&ci, data, static_cast<unsigned long>(size));
  jpeg_read_header(&ci, TRUE);
  if ((ci.jpeg_color_space != JCS_YCbCr && ci.jpeg_color_space != JCS_GRAYSCALE && ci.jpeg_color_space != JCS_RGB) ||
      static_cast<uint64_t>(ci.image_width) * ci.image_height > kMaxPixels) {
    jpeg_destroy_decompress(&ci);
    return false;
  }
  // IDCT stays in libjpeg. Only hand the common 2x2:1x1:1x1 layout to the CUDA upsampler.
  const bool raw = pitch420 && ci.jpeg_color_space == JCS_YCbCr && ci.num_components == 3 &&
                   ci.image_width >= 16 && ci.image_height >= 16 && ci.data_precision == 8 &&
                   ci.comp_info[0].h_samp_factor == 2 && ci.comp_info[0].v_samp_factor == 2 &&
                   ci.comp_info[1].h_samp_factor == 1 && ci.comp_info[1].v_samp_factor == 1 &&
                   ci.comp_info[2].h_samp_factor == 1 && ci.comp_info[2].v_samp_factor == 1;
  if (raw) ci.raw_data_out = TRUE;
  else ci.out_color_space = JCS_RGB;
  jpeg_start_decompress(&ci);
  w = static_cast<int>(ci.output_width);
  h = static_cast<int>(ci.output_height);
  if (raw) {
    const int pitch = (w + 15) & ~15;
    *pitch420 = pitch;
    const size_t strip = static_cast<size_t>(pitch) * 24;
    uint8_t* hp = err.eof ? nullptr : alloc(strip * ((h + 15) / 16));
    bool ok = hp != nullptr;
    while (ok && ci.output_scanline < ci.output_height) {
      uint8_t* base = hp + (ci.output_scanline / 16) * strip;
      JSAMPROW y[16], cb[8], cr[8];
      JSAMPARRAY planes[] = {y, cb, cr};
      for (int i = 0; i < 16; ++i) y[i] = base + i * pitch;
      for (int i = 0; i < 8; ++i) {
        cb[i] = base + 16 * pitch + i * (pitch / 2);
        cr[i] = base + 20 * pitch + i * (pitch / 2);
      }
      ok = jpeg_read_raw_data(&ci, planes, 16) == 16 && !err.eof &&
           rows_done(std::min(h, static_cast<int>(ci.output_scanline)));
    }
    if (ok) jpeg_finish_decompress(&ci);
    jpeg_destroy_decompress(&ci);
    return ok;
  }
  const size_t row = static_cast<size_t>(w) * 3;
  uint8_t* hp = err.eof ? nullptr : alloc(row * h);
  bool ok = hp != nullptr;
  while (ok && ci.output_scanline < ci.output_height) {
    JSAMPROW rows[16];
    unsigned n = std::min<unsigned>(16, ci.output_height - ci.output_scanline);
    for (unsigned i = 0; i < n; ++i) rows[i] = hp + (ci.output_scanline + i) * row;
    jpeg_read_scanlines(&ci, rows, n);
    // Pillow feeds the decoder through a suspending source and fails with "image file is truncated" when the data
    // runs out before the last row is complete (in practice also when only the end marker is missing: the bit
    // reader asks for more input); here the memory source then substitutes an end marker with a warning and the
    // rest decodes as grey
    ok = !err.eof && rows_done(static_cast<int>(ci.output_scanline));
  }
  if (ok) jpeg_finish_decompress(&ci);
  jpeg_destroy_decompress(&ci);
  return ok;
}
}  // namespace

bool decode_jpeg(const uint8_t* data, size_t size, const std::function<uint8_t*(size_t)>& alloc, int& w, int& h,
                 const std::function<void(int)>& rows_done, int* pitch420) {
  if (pitch420) *pitch420 = 0;
  if (size < 4 || data[0] != 0xFF || data[1] != 0xD8) return false;
  std::exception_ptr thrown;  // an exception of a callback: kept until libjpeg is cleaned up
  auto safe_alloc = [&](size_t n) noexcept -> uint8_t* {
    try {
      return alloc(n);
    } catch (...) {
      thrown = std::current_exception();
      return nullptr;
    }
  };
  auto safe_rows = [&](int n) noexcept {
    try {
      if (rows_done) rows_done(n);
      return true;
    } catch (...) {
      thrown = std::current_exception();
      return false;
    }
  };
  const bool ok = decode(data, size, safe_alloc, safe_rows, w, h, pitch420);
  if (thrown) std::rethrow_exception(thrown);
  return ok;
}

namespace {
uint32_t be32(const uint8_t* p) { return uint32_t{p[0]} << 24 | uint32_t{p[1]} << 16 | uint32_t{p[2]} << 8 | p[3]; }
}  // namespace

bool is_png(const uint8_t* data, size_t size) {
  static const uint8_t kSignature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  return size >= 8 && std::memcmp(data, kSignature, 8) == 0;
}

bool decode_png(const uint8_t* data, size_t size, const std::function<uint8_t*(size_t)>& alloc, int& w, int& h) {
  // IHDR comes first: length 13, "IHDR", width, height, bit depth, colour type, ...
  if (!is_png(data, size) || size < 33 || size > INT_MAX || be32(data + 8) != 13 || std::memcmp(data + 12, "IHDR", 4) != 0) return false;
  const uint64_t iw = be32(data + 16), ih = be32(data + 20);
  const int depth = data[24], colour = data[25];
  if (iw == 0 || ih == 0 || iw * ih > kMaxPixels || (depth == 16 && colour == 0)) return false;
  // the chunks before the image data: an acTL there makes it an animated PNG
  for (size_t p = 8; p + 8 <= size;) {
    if (std::memcmp(data + p + 4, "IDAT", 4) == 0) break;
    if (std::memcmp(data + p + 4, "acTL", 4) == 0) return false;
    const size_t len = be32(data + p);
    if (len > size - p - 8 || size - p - 8 - len < 4) return false;  // chunk (and its CRC) runs past the end
    p += 12 + len;
  }
  cv::Mat buf(1, static_cast<int>(size), CV_8U, const_cast<uint8_t*>(data));
  cv::Mat bgr = cv::imdecode(buf, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);  // PIL ignores EXIF too
  if (bgr.empty() || bgr.type() != CV_8UC3 || static_cast<uint64_t>(bgr.cols) != iw || static_cast<uint64_t>(bgr.rows) != ih) return false;
  w = bgr.cols;
  h = bgr.rows;
  uint8_t* out = alloc(static_cast<size_t>(w) * h * 3);
  if (!out) return false;
  cv::Mat rgb(h, w, CV_8UC3, out);
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  return true;
}

}  // namespace pil
