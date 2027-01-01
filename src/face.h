// Immich facial recognition (antelopev2) on the GPU: SCRFD-10G face detection on Immich's 640 x 640 letterbox and
// IResNet-100 ArcFace embeddings of the aligned 112 x 112 crops. The host steps reproduce
// immich_ml.models.facial_recognition: letterbox (cv2.resize), decode_scrfd, cv2.dnn.NMSBoxes, Umeyama alignment and
// cv2.warpAffine, with numpy's float32 / float64 arithmetic.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace iv100 {

class Engine2;
class DeviceArena;

struct FaceResult {
  float box[4];                  // x1, y1, x2, y2 in image pixels, rounded (np.round) as Immich returns them
  float score;
  float landmarks[10];           // 5 points (x, y) in image pixels
  std::vector<float> embedding;  // kDim floats (the recognition model's output), empty without recognition
};

struct FaceTimes { double decode = 0, pre = 0, det = 0, post = 0, rec = 0; };

class Face {
 public:
  explicit Face(const std::string& models_dir);  // models/facedet.*, models/facerec.* (tools/export_face.py)
  ~Face();
  Face(const Face&) = delete;
  Face& operator=(const Face&) = delete;
  static constexpr int kDetSize = 640, kAligned = 112, kDim = 512;
  static constexpr int kMaxBatch = 8;  // faces per recognition run (one engine per batch size up to this)
  // JPEG bytes -> faces with detection score >= min_score after NMS, in Immich's order; embeddings when `recognize`.
  // false: not a YCbCr / grayscale / RGB JPEG (let Immich ML handle it). *w / *h: the decoded image size.
  bool run_encoded(const uint8_t* data, size_t size, float min_score, bool recognize, std::vector<FaceResult>& faces, int* w = nullptr,
                   int* h = nullptr, FaceTimes* t = nullptr);
  // Packed RGB [h][w][3] (Pillow's RGB image) -> faces.
  void run_rgb(const uint8_t* rgb, int w, int h, float min_score, bool recognize, std::vector<FaceResult>& faces, FaceTimes* t = nullptr);
  // _ops.umeyama(kps, ARCFACE_DST): the 2 x 3 similarity as float32, with numpy's roundings (its own OpenBLAS for the
  // matrix product and the SVD when available, see npcompat.h)
  static void umeyama(const float kps[10], float M[6]);
  // _ops.align_face: cv2.warpAffine(rgb, umeyama(kps), (112, 112)) -> crop [112][112][3]
  static void align(const uint8_t* rgb, int w, int h, const float kps[10], uint8_t* crop);
  bool tc_fallback() const { return fallback_used_; }

 private:
  struct Buf { void* p = nullptr; size_t cap = 0; bool pinned = false; };
  void* ensure(Buf& b, size_t bytes, bool pinned);
  std::unique_ptr<Engine2> make(const char* name, bool tc, const std::vector<int64_t>& shape);
  Engine2& rec_engine(int batch, bool tc);
  // detector on the device image; candidate anchors (logit >= lth) as records [id, logit, box 4, landmarks 10],
  // sorted by anchor id
  void run_det(Engine2& e, float lth, std::vector<float>& cand);
  void run_rec(Engine2& e, int batch, const float* nchw, float* out);
  std::string models_;
  // every engine runs on one stream and keeps its plan in one arena (memory = the largest plan), with shared
  // cuDNN / cuBLAS handles
  std::shared_ptr<DeviceArena> arena_;
  cudaStream_t stream_ = nullptr;
  void* dnn_ = nullptr;
  void* blas_ = nullptr;
  std::unique_ptr<Engine2> det_, det32_;                // tensor-core engine; FP32 one created on an fp16 overflow
  std::map<int, std::unique_ptr<Engine2>> rec_, rec32_;  // per batch size
  void letterbox(Engine2& e);  // the device image -> e's input (scale and size of the current image)
  Buf h_rgb_, d_rgb_, h_tab_, d_tab_, h_cand_, d_cand_, h_crop_, d_crop_, h_emb_;
  bool rgb_on_device_ = false;  // run_encoded uploaded the image while decoding
  int img_w_ = 0, img_h_ = 0, lb_w_ = 0, lb_h_ = 0, lb_area2_ = 0;
  float embedding_norm_floor_ = 0.f;  // v2 ArcFace includes L2 normalization
  bool fallback_used_ = false;
  float head_scale_[3] = {1.f, 1.f, 1.f};  // box scale per stride (facedet.json "head_scales")
};

}  // namespace iv100
