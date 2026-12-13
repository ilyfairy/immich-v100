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
bool decode_jpeg(const uint8_t* data, size_t size, const std::function<uint8_t*(size_t)>& alloc, int& w, int& h,
                 const std::function<void(int)>& rows_done = nullptr);

}  // namespace pil
