#include "clip.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "engine2.h"
#include "pil.h"
#include "prep.cuh"

namespace iv100 {
namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("clip: ") + what + ": " + cudaGetErrorString(e));
}

std::unique_ptr<Engine2> make_engine(const std::string& models, bool tc, bool parallel = false) {
  auto e = std::make_unique<Engine2>(models + "/clipv.json", models + "/clipv.bin", false);
  e->set_tc(tc);
  e->set_gemm_tc(tc, parallel);
  const char* prec = std::getenv("IV100_GEMM_PREC");  // 0..4, see Clip::kGemmPrec
  e->set_gemm_prec(prec ? std::atoi(prec) : Clip::kGemmPrec);
  e->prepare({1, 3, Clip::kSize, Clip::kSize});
  if (tc) e->release_split_weights();  // GEMMs keep their own packed or split weights
  return e;
}
}  // namespace

Clip::Clip(const std::string& models_dir, bool parallel) : models_(models_dir), gpu_chroma_(!parallel) {
  eng_ = make_engine(models_, true, parallel);
  s_ = eng_->stream();
}

Clip::~Clip() {
  if (s_) cudaStreamSynchronize(s_);
  for (Buf* b : {&h_rgb_, &d_rgb_, &d_tmp_, &d_res_, &h_coef_, &d_coef_, &h_out_, &d_in_})
    if (b->p) { if (b->pinned) cudaFreeHost(b->p); else cudaFree(b->p); }
}

void* Clip::ensure(Buf& b, size_t bytes, bool pinned) {
  if (b.cap >= bytes) return b.p;
  if (b.p) { if (b.pinned) cudaFreeHost(b.p); else cudaFree(b.p); }
  b.p = nullptr;  // empty until the new allocation succeeds: a failure must not leave the freed pointer behind
  b.cap = 0;
  size_t cap = bytes + bytes / 2;
  void* p = nullptr;
  ck(pinned ? cudaHostAlloc(&p, cap, cudaHostAllocDefault) : cudaMalloc(&p, cap), "buffer allocation");
  b.p = p;
  b.cap = cap;
  b.pinned = pinned;
  return b.p;
}

bool Clip::run_encoded(const uint8_t* data, size_t size, float* out, ClipTimes* t, int* ow, int* oh) {
  auto t0 = clk::now();
  int w = 0, h = 0, sent = 0, pitch420 = 0;
  uint8_t *hp = nullptr, *dp = nullptr;
  auto alloc = [&](size_t n) {
    ck(cudaStreamSynchronize(s_), "previous image");  // its uploads may still read the pinned buffer
    hp = static_cast<uint8_t*>(ensure(h_rgb_, n, true));
    dp = static_cast<uint8_t*>(ensure(pitch420 ? d_tmp_ : d_rgb_, n, false));
    return hp;
  };
  auto rows = [&](int done) {  // upload complete rows while the rest decodes (in steps of >= 64 rows)
    if (!h || (done - sent < 64 && done < h)) return;
    auto offset = [&](int lines) -> size_t {
      return pitch420 ? static_cast<size_t>((lines + 15) / 16) * 24 * pitch420 : static_cast<size_t>(lines) * w * 3;
    };
    const size_t start = offset(sent);
    ck(cudaMemcpyAsync(dp + start, hp + start, offset(done) - start, cudaMemcpyHostToDevice, s_), "upload");
#ifdef _WIN32
    cudaStreamQuery(s_);  // submit WDDM batches now to overlap copies with decoding
#endif
    sent = done;
  };
  // alloc synchronized the previous request, including its pinned coefficient upload.
  // Keep the rest of this request on the same stream; the CPU can enqueue inference
  // while the GPU is still converting the last strips.
  if (pil::is_png(data, size)) {
    if (!pil::decode_png(data, size, alloc, w, h)) return false;
    ck(cudaMemcpyAsync(dp, hp, static_cast<size_t>(w) * h * 3, cudaMemcpyHostToDevice, s_), "upload PNG");
  } else {
    // Let libjpeg finish RGB on parallel handles, overlapping its work with earlier GPU
    // requests. On the latency plan, offload chroma upsampling and halve the upload.
    if (!pil::decode_jpeg(data, size, alloc, w, h, rows, gpu_chroma_ ? &pitch420 : nullptr) || sent != h) return false;
    if (pitch420) {
      auto* rgb = static_cast<uint8_t*>(ensure(d_rgb_, static_cast<size_t>(w) * h * 3, false));
      prep::jpeg420_rgb(dp, rgb, w, h, pitch420, s_);
      dp = rgb;
    }
  }
  if (t) t->decode = ms_since(t0);
  if (ow) *ow = w;
  if (oh) *oh = h;
  run_device_rgb(dp, w, h, out, t);
  return true;
}

void Clip::run_rgb(const uint8_t* rgb, int w, int h, float* out, ClipTimes* t) {
  ck(cudaStreamSynchronize(s_), "previous image");
  const size_t bytes = static_cast<size_t>(w) * h * 3;
  auto* dr = static_cast<uint8_t*>(ensure(d_rgb_, bytes, false));
  ck(cudaMemcpyAsync(dr, rgb, bytes, cudaMemcpyHostToDevice, s_), "upload");
  run_device_rgb(dr, w, h, out, t);
}

void Clip::run_device_rgb(const uint8_t* dr, int w, int h, float* out, ClipTimes* t) {
  auto t0 = clk::now();
  // Image.resize((384, 384), BICUBIC): Pillow's two fixed-point passes
  pil::ResamplePlan rp = pil::plan_bicubic(w, h, kSize, kSize);
  const size_t nbh = rp.bounds_h.size(), nbv = rp.bounds_v.size(), nkh = rp.kk_h.size(), nkv = rp.kk_v.size();
  const size_t coef_bytes = std::max<size_t>((nbh + nbv + nkh + nkv) * 4, 4);
  auto* hc = static_cast<int32_t*>(ensure(h_coef_, coef_bytes, true));
  std::memcpy(hc, rp.bounds_h.data(), nbh * 4);
  std::memcpy(hc + nbh, rp.bounds_v.data(), nbv * 4);
  std::memcpy(hc + nbh + nbv, rp.kk_h.data(), nkh * 4);
  std::memcpy(hc + nbh + nbv + nkh, rp.kk_v.data(), nkv * 4);
  auto* dc = static_cast<int32_t*>(ensure(d_coef_, coef_bytes, false));
  ck(cudaMemcpyAsync(dc, hc, coef_bytes, cudaMemcpyHostToDevice, s_), "coef upload");
  const int *bh = dc, *bv = dc + nbh;
  const int32_t *kh = dc + nbh + nbv, *kv = dc + nbh + nbv + nkh;
  const size_t tmp_bytes = std::max<size_t>(static_cast<size_t>(kSize) * h, static_cast<size_t>(w) * kSize) * 3;
  auto* dt = static_cast<uint8_t*>(ensure(d_tmp_, tmp_bytes, false));
  auto* dres = static_cast<uint8_t*>(ensure(d_res_, static_cast<size_t>(kSize) * kSize * 3, false));
  const uint8_t* cur = dr;
  if (rp.horizontal_first) {
    if (rp.need_h) {
      prep::lanczos_h(cur, w, dt, kSize, rp.ybox_last - rp.ybox_first, rp.ybox_first, rp.ksize_h, bh, kh, s_);
      cur = dt;
    }
    if (rp.need_v) {
      prep::lanczos_v(cur, kSize, dres, kSize, rp.ksize_v, bv, kv, s_);
      cur = dres;
    }
  } else {
    if (rp.need_v) {
      prep::lanczos_v(cur, w, dt, kSize, rp.ksize_v, bv, kv, s_);
      cur = dt;
    }
    if (rp.need_h) {
      prep::lanczos_h(cur, w, dres, kSize, kSize, 0, rp.ksize_h, bh, kh, s_);
      cur = dres;
    }
  }
  // keep the normalised input (fallback reruns, checks), then the engine's NHWC input
  auto* din = static_cast<float*>(ensure(d_in_, static_cast<size_t>(kSize) * kSize * 3 * sizeof(float), false));
  prep::clip_normalize(cur, din, kSize * kSize * 3, s_);
  if (t) {
    ck(cudaStreamSynchronize(s_), "pre");
    t->pre = ms_since(t0);
  }
  auto t1 = clk::now();
  fallback_used_ = false;
  forward(*eng_, out);
  if (eng_->take_overflow() || std::getenv("IV100_FORCE_FALLBACK")) {  // an activation outside the fp16 range: recompute without tensor cores
    if (!fp32_) fp32_ = make_engine(models_, false);
    forward(*fp32_, out);
    fallback_used_ = true;
  }
  if (t) t->model = ms_since(t1);
}

void Clip::forward(Engine2& e, float* out) {
  cudaStream_t s = e.stream();
  if (s != s_) {  // the fallback engine has its own stream
    ck(cudaStreamSynchronize(s_), "sync");
  }
  ck(cudaMemcpyAsync(e.input_ptr(), d_in_.p, static_cast<size_t>(kSize) * kSize * 3 * sizeof(float), cudaMemcpyDeviceToDevice, s), "input");
  e.run_device(false);
  bool half = false, nhwc = false;
  const void* po = e.raw("pooled", &half, &nhwc);
  auto* ho = static_cast<float*>(ensure(h_out_, kDim * sizeof(float), true));
  ck(cudaMemcpyAsync(ho, po, kDim * sizeof(float), cudaMemcpyDeviceToHost, s), "download");
  ck(cudaStreamSynchronize(s), "run");
  // x / max(||x||_2, 1e-12) (ReduceL2 + Clip + Div of the original graph), in float32
  float ss = 0.f;
  for (int i = 0; i < kDim; ++i) ss += ho[i] * ho[i];
  float nrm = std::sqrt(ss);
  if (!(nrm >= 1e-12f)) nrm = 1e-12f;
  for (int i = 0; i < kDim; ++i) out[i] = ho[i] / nrm;
}

void Clip::last_input(float* host) const {
  if (d_in_.p) cudaMemcpy(host, d_in_.p, static_cast<size_t>(kSize) * kSize * 3 * sizeof(float), cudaMemcpyDeviceToHost);
}

}  // namespace iv100
