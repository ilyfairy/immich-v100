#include "face.h"

#include <cublas_v2.h>
#include <cudnn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include <fstream>
#include <limits>

#include "engine2.h"
#include "nlohmann/json.hpp"
#include "npcompat.h"
#include "pil.h"
#include "prep.cuh"

namespace iv100 {
namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("face: ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kStrides[3] = {8, 16, 32};  // _ops.DET_STRIDES; 2 anchors per cell (anchor id = cell * 2 + anchor)
// _ops.ARCFACE_DST: the canonical 5-point template of a 112 x 112 crop
constexpr float kArcface[10] = {38.2946f, 51.6963f, 73.5318f, 51.5014f, 56.0252f, 71.7366f, 41.5493f, 92.3655f, 70.7299f, 92.2041f};

// numpy's own OpenBLAS (CBLAS / LAPACK, ILP64)
using cblas_sgemm_t = void (*)(int order, int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha, const float* a, int64_t lda, const float* b,
                               int64_t ldb, float beta, float* c, int64_t ldc);
using cblas_dgemv_t = void (*)(int order, int ta, int64_t m, int64_t n, double alpha, const double* a, int64_t lda, const double* x, int64_t incx,
                               double beta, double* y, int64_t incy);
using dgesdd_t = void (*)(const char* jobz, const int64_t* m, const int64_t* n, double* a, const int64_t* lda, double* s, double* u,
                          const int64_t* ldu, double* vt, const int64_t* ldvt, double* work, const int64_t* lwork, int64_t* iwork, int64_t* info,
                          size_t jobz_len);
constexpr int kRowMajor = 101, kNoTrans = 111, kTrans = 112;

// 2 x 2 SVD in double (one-sided Jacobi), for when numpy's LAPACK is not available: the same decomposition up to
// roundings and the signs of paired singular vectors (which the Umeyama rotation does not depend on)
void svd2(const double a[2][2], double u[2][2], double s[2], double vt[2][2]) {
  double v[2][2] = {{1, 0}, {0, 1}}, b[2][2] = {{a[0][0], a[0][1]}, {a[1][0], a[1][1]}};
  for (int it = 0; it < 8; ++it) {  // rotate the columns of b orthogonal
    const double al = b[0][0] * b[0][0] + b[1][0] * b[1][0], be = b[0][1] * b[0][1] + b[1][1] * b[1][1];
    const double ga = b[0][0] * b[0][1] + b[1][0] * b[1][1];
    if (std::fabs(ga) <= 1e-300) break;
    const double z = (be - al) / (2 * ga), t = (z >= 0 ? 1 : -1) / (std::fabs(z) + std::sqrt(1 + z * z));
    const double c = 1 / std::sqrt(1 + t * t), sn = c * t;
    for (int r = 0; r < 2; ++r) {
      const double x = b[r][0], y = b[r][1];
      b[r][0] = c * x - sn * y;
      b[r][1] = sn * x + c * y;
      const double p = v[r][0], q = v[r][1];
      v[r][0] = c * p - sn * q;
      v[r][1] = sn * p + c * q;
    }
  }
  double n[2];
  for (int k = 0; k < 2; ++k) n[k] = std::sqrt(b[0][k] * b[0][k] + b[1][k] * b[1][k]);
  const int i0 = n[0] >= n[1] ? 0 : 1, i1 = 1 - i0;
  s[0] = n[i0];
  s[1] = n[i1];
  for (int r = 0; r < 2; ++r) {
    u[r][0] = s[0] > 0 ? b[r][i0] / s[0] : (r == 0);
    vt[0][r] = v[r][i0];
    vt[1][r] = v[r][i1];
  }
  if (s[1] > 0) {
    for (int r = 0; r < 2; ++r) u[r][1] = b[r][i1] / s[1];
  } else {
    u[0][1] = -u[1][0];
    u[1][1] = u[0][0];
  }
}
}  // namespace

Face::Face(const std::string& models_dir) : models_(models_dir) {
  if (DeviceArena::supported()) {
    arena_ = std::make_shared<DeviceArena>();
    ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream");
    cudnnHandle_t dnn = nullptr;
    cublasHandle_t blas = nullptr;
    if (cudnnCreate(&dnn) != CUDNN_STATUS_SUCCESS || cudnnSetStream(dnn, stream_) != CUDNN_STATUS_SUCCESS) throw std::runtime_error("face: cudnnCreate");
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, stream_) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("face: cublasCreate");
    dnn_ = dnn;
    blas_ = blas;
  }
  {  // the detector's merged heads (tools/export_face.py): box scale per stride
    std::ifstream f(models_ + "/facedet.json");
    const auto j = nlohmann::json::parse(f);
    const auto& hs = j.at("head_scales");
    for (int l = 0; l < 3; ++l) head_scale_[l] = hs.at(l).get<float>();
  }
  {
    std::ifstream f(models_ + "/facerec.json");
    embedding_norm_floor_ = nlohmann::json::parse(f).value("embedding_norm_floor", 0.f);
  }
  det_ = make("facedet", true, {1, 3, kDetSize, kDetSize});
  // every batch size up front (cached tuning: well under a second each), then the fp32 copies of the weights the
  // tensor-core kernels only read through their fp16 split are freed (an FP32 fallback engine reads them back)
  for (int b = 1; b <= kMaxBatch; ++b) rec_engine(b, true);
  det_->release_split_weights();
  for (auto& [b, e] : rec_) e->release_split_weights();
}

Face::~Face() {
  if (stream_) cudaStreamSynchronize(stream_);
  det_.reset();  // engines first: they run on the stream and live in the arena
  det32_.reset();
  rec_.clear();
  rec32_.clear();
  arena_.reset();
  if (blas_) cublasDestroy(static_cast<cublasHandle_t>(blas_));
  if (dnn_) cudnnDestroy(static_cast<cudnnHandle_t>(dnn_));
  if (stream_) cudaStreamDestroy(stream_);
  for (Buf* b : {&h_rgb_, &d_rgb_, &h_tab_, &d_tab_, &h_cand_, &d_cand_, &h_crop_, &d_crop_, &h_emb_})
    if (b->p) { if (b->pinned) cudaFreeHost(b->p); else cudaFree(b->p); }
}

std::unique_ptr<Engine2> Face::make(const char* name, bool tc, const std::vector<int64_t>& shape) {
  auto e = std::make_unique<Engine2>(models_ + "/" + name + ".json", models_ + "/" + name + ".bin", false);
  if (arena_) e->share(arena_, stream_, dnn_, blas_);
  e->set_tc(tc);
  e->set_gemm_tc(tc);  // the embedding layer too (per element independent of the batch)
  e->set_split_k(tc);  // batch 1 and 7 x 7 / 14 x 14 maps: too few output tiles to fill the GPU otherwise
  e->prepare(shape);
  return e;
}

Engine2& Face::rec_engine(int batch, bool tc) {
  auto& e = (tc ? rec_ : rec32_)[batch];
  if (!e) e = make("facerec", tc, {batch, 3, kAligned, kAligned});
  return *e;
}

void* Face::ensure(Buf& b, size_t bytes, bool pinned) {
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

bool Face::run_encoded(const uint8_t* data, size_t size, float min_score, bool recognize, std::vector<FaceResult>& faces, int* ow, int* oh,
                       FaceTimes* t) {
  auto t0 = clk::now();
  int w = 0, h = 0, sent = 0;
  cudaStream_t s = det_->stream();
  uint8_t *hp = nullptr, *dp = nullptr;
  auto alloc = [&](size_t n) {
    ck(cudaStreamSynchronize(s), "previous image");  // its uploads may still read the pinned buffer
    hp = static_cast<uint8_t*>(ensure(h_rgb_, n, true));
    dp = static_cast<uint8_t*>(ensure(d_rgb_, n, false));
    return hp;
  };
  auto rows = [&](int done) {  // upload complete rows while the rest decodes (in steps of >= 64 rows)
    if (done - sent < 64 && done < h) return;
    const size_t row = static_cast<size_t>(w) * 3;
    ck(cudaMemcpyAsync(dp + sent * row, hp + sent * row, (done - sent) * row, cudaMemcpyHostToDevice, s), "upload");
    cudaStreamQuery(s);  // WDDM batches commands: submit this copy now, so it overlaps the decoding
    sent = done;
  };
  rgb_on_device_ = false;
  if (pil::is_png(data, size)) {
    if (!pil::decode_png(data, size, alloc, w, h)) return false;  // run_rgb uploads it
  } else {
    if (!pil::decode_jpeg(data, size, alloc, w, h, [&](int done) { if (!h) return; rows(done); })) return false;
    rgb_on_device_ = sent == h;
  }
  if (t) t->decode = ms_since(t0);
  if (ow) *ow = w;
  if (oh) *oh = h;
  run_rgb(static_cast<const uint8_t*>(h_rgb_.p), w, h, min_score, recognize, faces, t);
  return true;
}

void Face::letterbox(Engine2& e) {
  prep::face_letterbox(static_cast<const uint8_t*>(d_rgb_.p), img_w_, img_h_, lb_w_, lb_h_, static_cast<const int*>(d_tab_.p), lb_area2_, kDetSize,
                       static_cast<float*>(e.input_ptr()), e.stream());
}

// letterbox (on the device image) -> engine input (x / 128 - 127.5 / 128 in float32, RGB, NHWC) -> the 3 merged heads
// ([H][W][32] per stride: score logits (2 anchors), box distances (2 x 4, before the scale), landmarks (2 x 10)) ->
// candidate records gathered on the device, so only a few kB come back
void Face::run_det(Engine2& e, float lth, std::vector<float>& cand) {
  constexpr int kFirst = 256;  // records fetched with the count; more need a second copy
  int anchors = 0;
  for (int l = 0; l < 3; ++l) anchors += (kDetSize / kStrides[l]) * (kDetSize / kStrides[l]) * 2;
  cudaStream_t s = e.stream();
  letterbox(e);
  e.run_device(false);
  const auto& names = e.outputs();  // head8, head16, head32
  if (names.size() != 3) throw std::runtime_error("face detector: 3 merged heads expected (tools/export_face.py)");
  const float* hd[3];
  for (int l = 0; l < 3; ++l) {
    bool half = false, nhwc = false;
    hd[l] = static_cast<const float*>(e.raw(names[l], &half, &nhwc));
    if (half || !nhwc) throw std::runtime_error("face detector: unexpected head layout");
  }
  auto* dc = static_cast<float*>(ensure(d_cand_, (1 + 16 * static_cast<size_t>(anchors)) * sizeof(float), false));
  auto* hc = static_cast<float*>(ensure(h_cand_, (1 + 16 * static_cast<size_t>(anchors)) * sizeof(float), true));
  ck(cudaMemsetAsync(dc, 0, sizeof(float), s), "count");
  prep::face_candidates(hd[0], hd[1], hd[2], kDetSize, lth, dc, anchors, s);
  ck(cudaMemcpyAsync(hc, dc, (1 + 16 * kFirst) * sizeof(float), cudaMemcpyDeviceToHost, s), "download");
  ck(cudaStreamSynchronize(s), "detection");
  int n;
  std::memcpy(&n, hc, sizeof(int));
  if (n > kFirst) {
    ck(cudaMemcpyAsync(hc + 1 + 16 * kFirst, dc + 1 + 16 * kFirst, 16 * static_cast<size_t>(n - kFirst) * sizeof(float), cudaMemcpyDeviceToHost, s),
       "download");
    ck(cudaStreamSynchronize(s), "detection");
  }
  // anchor order (the order decode_scrfd concatenates them in)
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  auto id = [&](int r) { int v; std::memcpy(&v, hc + 1 + 16 * static_cast<size_t>(r), sizeof(int)); return v; };
  std::sort(order.begin(), order.end(), [&](int x, int y) { return id(x) < id(y); });
  cand.resize(16 * static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) std::memcpy(&cand[16 * static_cast<size_t>(i)], hc + 1 + 16 * static_cast<size_t>(order[i]), 16 * sizeof(float));
}

void Face::run_rec(Engine2& e, int batch, const float* nchw, float* out) {
  cudaStream_t s = e.stream();
  const size_t n = static_cast<size_t>(batch) * 3 * kAligned * kAligned;
  auto* d = static_cast<float*>(ensure(d_crop_, n * sizeof(float), false));
  ck(cudaMemcpyAsync(d, nchw, n * sizeof(float), cudaMemcpyHostToDevice, s), "upload");
  e.run_device_input(d, false);
  ck(cudaMemcpyAsync(out, e.device(e.outputs()[0]), static_cast<size_t>(batch) * kDim * sizeof(float), cudaMemcpyDeviceToHost, s), "download");
  ck(cudaStreamSynchronize(s), "recognition");
}

void Face::run_rgb(const uint8_t* rgb, int w, int h, float min_score, bool recognize, std::vector<FaceResult>& faces, FaceTimes* t) {
  faces.clear();
  fallback_used_ = false;
  auto t0 = clk::now();
  // transforms.letterbox: cv2.resize into the top-left of a zero 640 x 640 canvas; scale = new_height / height
  int nh, nw;
  if (h > w) { nh = kDetSize; nw = static_cast<int>(static_cast<double>(kDetSize * w) / h); }
  else { nw = kDetSize; nh = static_cast<int>(static_cast<double>(kDetSize * h) / w); }
  const double scale = static_cast<double>(nh) / h;
  // cv2.resize(image, (nw, nh)) on the GPU: OpenCV's INTER_LINEAR tables, the image itself uploaded while decoding
  cudaStream_t s = det_->stream();
  const size_t ntab = 3 * static_cast<size_t>(nw) + 3 * static_cast<size_t>(nh);
  auto* ht = static_cast<int*>(ensure(h_tab_, ntab * sizeof(int), true));
  if (!rgb_on_device_) ck(cudaStreamSynchronize(s), "previous image");  // h_tab_ / d_rgb_ may still be in use
  prep::resize_tables(w, h, nw, nh, &lb_area2_, ht);
  ck(cudaMemcpyAsync(ensure(d_tab_, ntab * sizeof(int), false), ht, ntab * sizeof(int), cudaMemcpyHostToDevice, s), "upload");
  if (!rgb_on_device_) {
    const size_t bytes = static_cast<size_t>(w) * h * 3;
    ck(cudaMemcpyAsync(ensure(d_rgb_, bytes, false), rgb, bytes, cudaMemcpyHostToDevice, s), "upload");
  }
  rgb_on_device_ = false;
  img_w_ = w; img_h_ = h; lb_w_ = nw; lb_h_ = nh;
  if (t) t->pre = ms_since(t0);
  auto t1 = clk::now();
  const float th = min_score;  // scores >= options.min_score: numpy compares in float32
  // sigmoid(x) >= th needs x >= log(th / (1 - th)); the margin covers the roundings of both sides
  const float lth = th > 0.f && th < 1.f ? std::log(th / (1.f - th)) - 1e-3f : -std::numeric_limits<float>::infinity();
  std::vector<float> cand;
  run_det(*det_, lth, cand);
  if (det_->take_overflow() || std::getenv("IV100_FORCE_FALLBACK")) {  // an activation outside the fp16 range
    if (!det32_) det32_ = make("facedet", false, {1, 3, kDetSize, kDetSize});
    run_det(*det32_, lth, cand);
    fallback_used_ = true;
  }
  if (t) t->det = ms_since(t1);
  auto t2 = clk::now();

  // _ops.decode_scrfd + the score filter of FaceDetector._predict, in float32 like numpy (the graph's sigmoid and
  // box scale are applied here, on the merged heads' candidates, in anchor order)
  const float sc = static_cast<float>(scale);  // boxes / scale: float32 array / Python float -> float32
  std::vector<float> cs, cb, ck10;  // candidates: score, box (x1 y1 x2 y2), landmarks
  int lbase[4] = {0, 0, 0, 0};
  for (int l = 0; l < 3; ++l) lbase[l + 1] = lbase[l] + (kDetSize / kStrides[l]) * (kDetSize / kStrides[l]) * 2;
  for (size_t r = 0; r < cand.size(); r += 16) {
    const float* R = &cand[r];
    int id;
    std::memcpy(&id, R, sizeof(int));
    const int l = id < lbase[1] ? 0 : id < lbase[2] ? 1 : 2, i = id - lbase[l];
    const int s = kStrides[l], fs = kDetSize / s, cell = i >> 1;
    const float fstr = static_cast<float>(s), hsc = head_scale_[l];
    const float score = 1.f / (1.f + std::exp(-R[1]));
    if (!(score >= th)) continue;
    const float cx = static_cast<float>((cell % fs) * s), cy = static_cast<float>((cell / fs) * s);
    cs.push_back(score);
    float d[4];
    for (int j = 0; j < 4; ++j) d[j] = R[2 + j] * hsc;  // the graph's Mul by bbox_head.scales
    const float box[4] = {cx - d[0] * fstr, cy - d[1] * fstr, cx + d[2] * fstr, cy + d[3] * fstr};
    for (float v : box) cb.push_back(v / sc);
    for (int k = 0; k < 10; ++k) ck10.push_back((((k & 1) ? cy : cx) + R[6 + k] * fstr) / sc);  // tile(centers) + offsets
  }
  // _ops.nms: cv2.dnn.NMSBoxes on [x, y, w, h] (float32 differences, as doubles), threshold 0.4
  std::vector<cv::Rect2d> wh(cs.size());
  for (size_t i = 0; i < cs.size(); ++i) {
    const float* b = &cb[i * 4];
    wh[i] = cv::Rect2d(b[0], b[1], b[2] - b[0], b[3] - b[1]);
  }
  std::vector<int> keep;
  if (!cs.empty()) cv::dnn::NMSBoxes(wh, cs, 0.0f, 0.4f, keep);
  for (int i : keep) {
    FaceResult f;
    for (int k = 0; k < 4; ++k) f.box[k] = std::nearbyint(cb[static_cast<size_t>(i) * 4 + k]);  // np.round: half to even
    f.score = cs[i];
    std::memcpy(f.landmarks, &ck10[static_cast<size_t>(i) * 10], sizeof(f.landmarks));
    faces.push_back(std::move(f));
  }
  if (t) t->post = ms_since(t2);
  if (!recognize || faces.empty()) return;

  // FaceRecognizer._predict: align every face, (x / 127.5 - 1) in float32, NCHW; the faces of the image in runs of up to
  // kMaxBatch (Immich runs them one by one: same arithmetic per face, only the tuned kernel choices differ by batch)
  auto t3 = clk::now();
  const size_t plane = static_cast<size_t>(kAligned) * kAligned, nf = faces.size();
  auto* crop = static_cast<uint8_t*>(ensure(h_crop_, plane * 3 + nf * plane * 3 * sizeof(float), true));
  float* x = reinterpret_cast<float*>(crop + plane * 3);
  auto* emb = static_cast<float*>(ensure(h_emb_, nf * kDim * sizeof(float), true));
  const float inv = static_cast<float>(1.0 / 127.5);  // img *= 1.0 / std (a Python float, cast to float32)
  for (size_t i = 0; i < nf; ++i) {
    align(rgb, w, h, faces[i].landmarks, crop);
    float* xi = x + i * 3 * plane;
    for (int c = 0; c < 3; ++c)
      for (size_t p = 0; p < plane; ++p) {
        float v = static_cast<float>(crop[p * 3 + c]) * inv;
        v = v - 1.0f;  // img -= mean / std
        xi[c * plane + p] = v;
      }
  }
  for (size_t s = 0; s < nf; s += kMaxBatch) {
    const int b = static_cast<int>(std::min<size_t>(kMaxBatch, nf - s));
    Engine2& e = rec_engine(b, true);
    run_rec(e, b, x + s * 3 * plane, emb + s * kDim);
    if (e.take_overflow() || std::getenv("IV100_FORCE_FALLBACK")) {
      run_rec(rec_engine(b, false), b, x + s * 3 * plane, emb + s * kDim);
      fallback_used_ = true;
    }
  }
  // Do this once, after any full-precision rerun. Legacy ArcFace returns raw embeddings.
  for (size_t i = 0; i < nf; ++i) {
    auto& vec = faces[i].embedding;
    vec.assign(emb + i * kDim, emb + (i + 1) * kDim);
    if (embedding_norm_floor_ > 0.f) {
      float sum = 0.f;
      for (float v : vec) sum += v * v;
      const float norm = std::max(std::sqrt(sum), embedding_norm_floor_);
      for (float& v : vec) v /= norm;
    }
  }
  if (t) t->rec = ms_since(t3);
}

void Face::umeyama(const float kps[10], float M[6]) {
  static const auto sgemm = reinterpret_cast<cblas_sgemm_t>(numpy_blas_symbol("scipy_cblas_sgemm64_"));
  static const auto dgemv = reinterpret_cast<cblas_dgemv_t>(numpy_blas_symbol("scipy_cblas_dgemv64_"));
  static const auto dgesdd = reinterpret_cast<dgesdd_t>(numpy_blas_symbol("scipy_dgesdd64_"));
  // src.mean(0), dst.mean(0): float32, sequential over the 5 rows, then / 5 in float32
  float sm[2], dm[2];
  for (int c = 0; c < 2; ++c) {
    float a = kps[c], b = kArcface[c];
    for (int i = 1; i < 5; ++i) { a += kps[i * 2 + c]; b += kArcface[i * 2 + c]; }
    sm[c] = a / 5.0f;
    dm[c] = b / 5.0f;
  }
  float scn[10], dcn[10];
  for (int i = 0; i < 5; ++i)
    for (int c = 0; c < 2; ++c) {
      scn[i * 2 + c] = kps[i * 2 + c] - sm[c];
      dcn[i * 2 + c] = kArcface[i * 2 + c] - dm[c];
    }
  // cov = dst_c.T @ src_c / len(src): numpy's matmul calls sgemm(RowMajor, Trans, NoTrans) on the transposed view
  float cov[4];
  if (sgemm) {
    sgemm(kRowMajor, kTrans, kNoTrans, 2, 2, 5, 1.0f, dcn, 2, scn, 2, 0.0f, cov, 2);
  } else {
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 2; ++c) {
        float acc = 0.f;
        for (int i = 0; i < 5; ++i) acc = std::fmaf(dcn[i * 2 + r], scn[i * 2 + c], acc);
        cov[r * 2 + c] = acc;
      }
  }
  for (float& v : cov) v = v / 5.0f;
  // np.linalg.svd computes in float64 (LAPACK dgesdd, jobz 'A', on the Fortran-ordered copy) and returns float32
  double u[2][2], s[2], vt[2][2];
  bool done = false;
  if (dgesdd) {
    double a[4] = {cov[0], cov[2], cov[1], cov[3]}, uf[4], vf[4], wq = 0;
    const int64_t m = 2, lda = 2;
    int64_t iwork[16], info = 0, lwork = -1;
    dgesdd("A", &m, &m, a, &lda, s, uf, &lda, vf, &lda, &wq, &lwork, iwork, &info, 1);
    lwork = std::max<int64_t>(static_cast<int64_t>(wq), 1);
    std::vector<double> work(static_cast<size_t>(lwork));
    double a2[4] = {cov[0], cov[2], cov[1], cov[3]};
    dgesdd("A", &m, &m, a2, &lda, s, uf, &lda, vf, &lda, work.data(), &lwork, iwork, &info, 1);
    if (info == 0) {
      for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) {
          u[r][c] = uf[c * 2 + r];
          vt[r][c] = vf[c * 2 + r];
        }
      done = true;
    }
  }
  if (!done) {
    const double a[2][2] = {{cov[0], cov[1]}, {cov[2], cov[3]}};
    svd2(a, u, s, vt);
  }
  float uf32[2][2], vf32[2][2], sf32[2];
  for (int r = 0; r < 2; ++r) {
    sf32[r] = static_cast<float>(s[r]);
    for (int c = 0; c < 2; ++c) {
      uf32[r][c] = static_cast<float>(u[r][c]);
      vf32[r][c] = static_cast<float>(vt[r][c]);
    }
  }
  // d = np.sign(np.linalg.det(u @ vt)): +-1 for orthogonal factors
  double uv[2][2];
  for (int r = 0; r < 2; ++r)
    for (int c = 0; c < 2; ++c) uv[r][c] = static_cast<double>(uf32[r][0]) * vf32[0][c] + static_cast<double>(uf32[r][1]) * vf32[1][c];
  const double det = uv[0][0] * uv[1][1] - uv[0][1] * uv[1][0];
  const double d = det > 0 ? 1.0 : det < 0 ? -1.0 : 0.0;
  // rotation = u @ diag([1, d]) @ vt in float64: each element the rounded sum of two exact products
  double R[2][2];
  for (int r = 0; r < 2; ++r)
    for (int c = 0; c < 2; ++c) R[r][c] = static_cast<double>(uf32[r][0]) * vf32[0][c] + d * uf32[r][1] * vf32[1][c];
  // scale = trace(diag(s) @ diag) / (src_c ** 2).sum() * len(src)
  float sq[10];
  for (int i = 0; i < 10; ++i) sq[i] = scn[i] * scn[i];
  const double scale = (static_cast<double>(sf32[0]) + d * sf32[1]) / static_cast<double>(numpy_sum(sq, 10)) * 5.0;
  // translation = dst_mean - scale * rotation @ src_mean (float64; numpy's matmul calls dgemv)
  double SR[4] = {scale * R[0][0], scale * R[0][1], scale * R[1][0], scale * R[1][1]};
  const double smd[2] = {sm[0], sm[1]};
  double v[2];
  if (dgemv) dgemv(kRowMajor, kNoTrans, 2, 2, 1.0, SR, 2, smd, 1, 0.0, v, 1);
  else for (int r = 0; r < 2; ++r) v[r] = std::fma(SR[r * 2 + 1], smd[1], SR[r * 2] * smd[0]);
  M[0] = static_cast<float>(SR[0]);
  M[1] = static_cast<float>(SR[1]);
  M[2] = static_cast<float>(static_cast<double>(dm[0]) - v[0]);
  M[3] = static_cast<float>(SR[2]);
  M[4] = static_cast<float>(SR[3]);
  M[5] = static_cast<float>(static_cast<double>(dm[1]) - v[1]);
}

void Face::align(const uint8_t* rgb, int w, int h, const float kps[10], uint8_t* crop) {
  float M[6];
  umeyama(kps, M);
  const cv::Mat src(h, w, CV_8UC3, const_cast<uint8_t*>(rgb));
  cv::Mat dst(kAligned, kAligned, CV_8UC3, crop);
  const cv::Mat m(2, 3, CV_32F, M);
  cv::warpAffine(src, dst, m, cv::Size(kAligned, kAligned));  // INTER_LINEAR, constant 0 border, in place
}

}  // namespace iv100
