// CLIP visual encoder for Immich smart search (nllb-clip-large-siglip__v1, SigLIP ViT-SO400M/14 @384): JPEG / PNG bytes
// -> L2-normalised 1152-d embedding, with Immich's preprocessing reproduced on the GPU (Pillow decode, BICUBIC
// squash resize to 384x384, x / 255 * 2 - 1).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace iv100 {

class Engine2;

struct ClipTimes { double decode = 0, pre = 0, model = 0; };

class Clip {
 public:
  explicit Clip(const std::string& models_dir, bool parallel = false);  // models/clipv.{json,bin} (tools/export_clip.py)
  ~Clip();
  Clip(const Clip&) = delete;
  Clip& operator=(const Clip&) = delete;
  static constexpr int kDim = 1152, kSize = 384;
  // IV100_GEMM_PREC: 4 = packed FP16 linear layers and attention, FP32 accumulation.
  // 3 keeps split activations and high-precision attention; 0 also restores the FP32-accurate GEMM.
  static constexpr int kGemmPrec = 4;
  // JPEG (YCbCr / grayscale / RGB) or PNG -> out[kDim]. Returns false for inputs whose decoding the GPU path does not
  // reproduce bit for bit (other formats / colour spaces): the caller should let Immich ML handle them.
  // *w / *h: the decoded image size (Immich's imageWidth / imageHeight).
  bool run_encoded(const uint8_t* data, size_t size, float* out, ClipTimes* t = nullptr, int* w = nullptr, int* h = nullptr);
  // Packed RGB [h][w][3] (as Pillow's image after convert("RGB")) -> out[kDim].
  void run_rgb(const uint8_t* rgb, int w, int h, float* out, ClipTimes* t = nullptr);
  // The preprocessed model input of the last run (NHWC [384][384][3] float), for checks.
  void last_input(float* host) const;
  bool tc_fallback() const { return fallback_used_; }

 private:
  struct Buf { void* p = nullptr; size_t cap = 0; bool pinned = false; };
  void* ensure(Buf& b, size_t bytes, bool pinned);
  void run_device_rgb(const uint8_t* rgb, int w, int h, float* out, ClipTimes* t);
  void forward(Engine2& e, float* out);
  std::string models_;
  std::unique_ptr<Engine2> eng_, fp32_;  // tensor-core engine; pure FP32 one created on an fp16 range overflow
  cudaStream_t s_ = nullptr;
  Buf h_rgb_, d_rgb_, d_tmp_, d_res_, h_coef_, d_coef_, h_out_, d_in_;
  bool gpu_chroma_ = false;
  bool fallback_used_ = false;
};

}  // namespace iv100
