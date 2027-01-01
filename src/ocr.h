// End-to-end OCR pipeline reproducing Immich's TextDetector + TextRecognizer (PP-OCRv6, legacy FP32 graphs).
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine.h"

namespace iv100 {

class DeviceArena;

using Quad = std::array<float, 8>;  // x0,y0,x1,y1,x2,y2,x3,y3 (tl, tr, br, bl) in source-image pixels

struct OcrResult {
  int width = 0, height = 0;
  std::vector<Quad> det_boxes;      // every detected box, reading order (before the recognition score filter)
  std::vector<float> det_scores;
  std::vector<Quad> boxes;          // kept lines (text score > rec_min_score)
  std::vector<float> box_scores;
  std::vector<std::string> texts;   // UTF-8
  std::vector<float> text_scores;
  bool tc_fallback = false;         // a tensor-core kernel saw an input outside the fp16 range: recomputed without them
  // stage timings in ms
  double t_decode = 0, t_det_pre = 0, t_det = 0, t_det_post = 0, t_rec_pre = 0, t_rec = 0, t_rec_post = 0;
};

struct OcrOptions {
  int max_resolution = 736;      // Immich machineLearning.ocr.maxResolution
  float det_min_score = 0.5f;    // TextDetectionOptions.min_score
  float rec_min_score = 0.9f;    // TextRecognitionOptions.min_score
  int max_batch = 6;             // MACHINE_LEARNING_MAX_BATCH_SIZE__OCR
  int engine = 2;                // 1 = FP32 reference engine, 2 = optimized engine
  bool fp16_det = false;         // engine 2: FP16 detection (small numeric differences) instead of exact FP32
  bool fp16_rec = false;         // engine 2: FP16 recognition
  // engine 2, FP32 models: FP32-accurate tensor-core GEMMs (3xFP16 on mma.sync, weights scaled per channel so the
  // lo parts stay normal: error at FP32 SGEMM level). IV100_TC=0 / 1 / det / rec overrides.
  bool tc_det = true;
  bool tc_rec = true;
  bool tc_env = true;   // honour IV100_TC (off for the FP32 fallback instance)
  // engine 2 with GPU crops: consecutive recognition chunks of the same padded width run as one batch of up to
  // merge_max lines and merge_cols (lines x padded width; plan memory grows with it) - 0 = Immich's chunks one by
  // one. IV100_MERGE=<lines> overrides merge_max. Texts unchanged; a few layers (cuBLAS / tuned choices) are not
  // batch-invariant, so scores move at the 1e-6 level.
  int merge_max = 24;
  int merge_cols = 16384;
  // engine 2 with GPU crops and the shared stream: recognition padding skip - the backbone of each run is computed on
  // the narrowed width only (see narrow_width in ocr.cpp; results bit-identical). IV100_PADSKIP=0 turns it off.
  bool pad_skip = true;
};

// An image left to Immich ML: Pillow would decode it differently or not at all (see pil::decode_jpeg / decode_png).
struct NotHandled : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Ocr {
 public:
  Ocr(const std::string& models_dir, OcrOptions opt = {});
  ~Ocr();
  // Per-request options (Immich sends maxResolution / minScore with every request); defaults from OcrOptions.
  struct Request { int max_resolution; float det_min_score; float rec_min_score; };
  Request defaults() const { return {opt_.max_resolution, opt_.det_min_score, opt_.rec_min_score}; }
  OcrResult run_encoded(const std::vector<uint8_t>& bytes) { return run_encoded(bytes.data(), bytes.size(), defaults()); }
  OcrResult run_encoded(const uint8_t* data, size_t size, const Request& req);  // JPEG/PNG/... bytes
  OcrResult run_rgb(const uint8_t* rgb, int width, int height) { return run_rgb(rgb, width, height, defaults()); }
  OcrResult run_rgb(const uint8_t* rgb, int width, int height, const Request& req);  // packed RGB (with FP32 fallback)

 private:
  OcrResult run_rgb_impl(const uint8_t* rgb, int width, int height, const Request& req);
  // JPEG decoded straight into h_rgb_ and uploaded to d_rgb_ on stream_ strip by strip while decoding
  bool decode_jpeg(const uint8_t* data, size_t size, int& w, int& h);
  bool rgb_on_device_ = false;
  cudaEvent_t ev_mask_ = nullptr, ev_probs_ = nullptr;
  std::unique_ptr<Ocr> fallback_; // FP32-only instance, created on the first overflow
  IEngine& det_engine(int h, int w);
  IEngine& rec_engine(int batch, int width);
  // padding skip: backbone (input .. kRecCut) on `wc` columns (tune_w > 0: kernel choices of the tune_w-wide engine)
  // and head (kRecCut .. output) on the full width
  IEngine& rec_bb_engine(int batch, int wc, int tune_w);
  IEngine& rec_head_engine(int batch, int width, const std::vector<int64_t>& cut_shape);
  std::unique_ptr<IEngine> make(const std::string& name);
  std::string models_;
  OcrOptions opt_;
  float rec_pad_ = 0.f;  // normalized RGB padding for the recognition canvas
  std::vector<std::string> charset_;  // index 0 = blank, last = space
  // engine 2: the per-shape engines (one per canvas / batch shape) run on one stream and keep their plans in one
  // arena, so memory is the largest plan rather than the sum of ~50 (IV100_NO_ARENA=1 turns this off). Engines,
  // arena, stream and overflow flag are shared by every instance of the process with the same options (e.g. the
  // service's pool of handles): each GPU phase (detection: engine creation, canvas, run, downloads; recognition:
  // crops, engines, runs, argmax copies) is queued under the group's lock, so phases of different instances run
  // back to back on the stream while their host work (decoding, contours, CTC) overlaps.
  // IV100_PRIVATE_ENGINES=1: one group per instance (the previous behaviour, memory x handles).
  struct Engines;
  static std::shared_ptr<Engines> engines_for(const std::string& key, bool shared, bool arena);
  std::shared_ptr<Engines> eng_;
  cudaStream_t stream_ = nullptr;     // the group's stream (nullptr without the arena: engines own their streams)
  cudaStream_t up_ = nullptr;         // this instance's upload stream (JPEG strips while decoding)
  cudaEvent_t ev_up_ = nullptr;       // end of the strip uploads
  cudaEvent_t ev_phase_ = nullptr;    // end of this instance's latest phase
  int* h_flags_ = nullptr;            // pinned [2]: overflow flag taken at the end of the detection / recognition phase
  class ArenaPhase;
  friend class ArenaPhase;
  const std::vector<std::pair<int, int>>& canvases(int max_resolution);
  std::map<int, std::vector<std::pair<int, int>>> canvases_;  // per max resolution: (height, width), Immich order
  int *d_idx_ = nullptr;
  float* d_val_ = nullptr;
  size_t argmax_cap_ = 0;
  // GPU pre-processing buffers (engine 2): pinned host staging and device scratch, grown on demand
  struct Buf { void* p = nullptr; size_t cap = 0; };
  void* ensure(Buf& b, size_t bytes, bool pinned);
  Buf h_rgb_, h_coef_, h_probs_, h_rec_, d_rgb_, d_tmp_, d_res_, d_coef_;
  Buf h_boxes_, d_boxes_, d_crops_, d_recin_;  // GPU recognition crops: descriptors + tables, crops, batch tensors
  Buf h_skip_, d_skip_, d_stage_;  // padding skip: per-line parameters, expanded backbone outputs
  Buf h_mask_, d_mask_;  // DB mask (dilated threshold map) of the detection canvas
};

// Solver used for the crop perspective coefficients (numpy's OpenBLAS DLL path, or "built-in LU").
const std::string& lapack_solver();

}  // namespace iv100
