// Bit-exact ports of the Pillow 13.0 operations Immich's OCR and CLIP use on RGB images (packed 3 bytes/pixel here).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace pil {

// Image.resize((ow, oh), Image.Resampling.LANCZOS) - src/libImaging/Resample.c (8bpc fixed-point path).
void resize_lanczos(const uint8_t* src, int w, int h, int ow, int oh, std::vector<uint8_t>& dst);

// The pass structure and fixed-point coefficients Pillow uses for one LANCZOS resize (for the GPU path).
struct ResamplePlan {
  bool need_h = false, need_v = false, horizontal_first = true;
  int ksize_h = 0, ksize_v = 0, ybox_first = 0, ybox_last = 0;
  std::vector<int> bounds_h, bounds_v;
  std::vector<int32_t> kk_h, kk_v;
};
ResamplePlan plan_lanczos(int w, int h, int ow, int oh);
// Same for Image.resize((ow, oh), Image.Resampling.BICUBIC) (CLIP preprocessing): bicubic_filter, support 2.
ResamplePlan plan_bicubic(int w, int h, int ow, int oh);

// Image.transform((ow, oh), Image.Transform.PERSPECTIVE, a[8], Image.Resampling.BICUBIC) with fill -
// src/libImaging/Geometry.c (perspective_transform + bicubic_filter32RGB); outside pixels become 0.
void perspective_bicubic(const uint8_t* src, int w, int h, int ow, int oh, const double a[8], std::vector<uint8_t>& dst);

// Image.rotate(90, expand=True) == Image.Transpose.ROTATE_90 (counter-clockwise): out is h x w (width x height swapped).
void rotate90(const uint8_t* src, int w, int h, std::vector<uint8_t>& dst);

// Image.open(jpeg) + load() + convert("RGB") for YCbCr / grayscale / RGB JPEGs: libjpeg-turbo with Pillow's decoder
// settings (ISLOW IDCT, fancy upsampling, warnings ignored), packed RGB rows written to alloc(w * h * 3). false for
// anything Pillow converts differently or refuses (other colour spaces such as CMYK, more pixels than its
// decompression bomb limit, corrupt or truncated data): callers leave those images to Immich ML. rows_done(n), if
// given, is called whenever the first n rows are complete (e.g. to upload them while the rest decodes). Exceptions
// thrown by alloc or rows_done are passed on.
// Optional pitch420 requests raw 4:2:0 strips where supported. A nonzero pitch is set before alloc;
// each strip contains 16 Y rows (pitch bytes each), then 8 Cb and 8 Cr rows (pitch/2). The last
// strip is padded; rows_done still counts visible rows. Zero means ordinary RGB output.
bool decode_jpeg(const uint8_t* data, size_t size, const std::function<uint8_t*(size_t)>& alloc, int& w, int& h,
                 const std::function<void(int)>& rows_done = nullptr, int* pitch420 = nullptr);

// True if the data starts with the PNG signature.
bool is_png(const uint8_t* data, size_t size);

// Image.open(png) + load() + convert("RGB") for the PNGs on which Pillow and OpenCV give the same pixels: every
// colour type up to 8 bits per sample, 16-bit RGB, RGBA and grayscale + alpha (Pillow keeps the high byte of each
// sample, as OpenCV does), interlaced or not. Decoded with OpenCV, packed RGB rows written to alloc(w * h * 3).
// false for 16-bit grayscale (Pillow clips the samples to 255, a nearly white image), animated PNGs (the frame Pillow
// shows first is not always the one OpenCV decodes), more pixels than Pillow's decompression bomb limit, and data
// that is not a PNG or that OpenCV cannot decode: callers leave those images to Immich ML.
bool decode_png(const uint8_t* data, size_t size, const std::function<uint8_t*(size_t)>& alloc, int& w, int& h);

}  // namespace pil
