// Port of immich_ml/models/ocr/{detection,postprocess,recognition,ctc}.py (Immich v3.4.2).
// Comments "py:" quote the line being reproduced where numpy's dtype rules matter (numpy 2, NEP 50).
#include "ocr.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "engine2.h"
#include "kernels.cuh"
#include "npcompat.h"
#include "npy.h"
#include "nlohmann/json.hpp"
#include "pil.h"
#include "prep.cuh"

namespace iv100 {
namespace {

using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

constexpr int kRecHeight = 48;
constexpr int kRecWidths[] = {224, 320, 448, 640, 1280, 2048};  // immich_model OCR_RECOGNITION_WIDTHS

// ---- recognition padding skip
// A batch row is constant beyond its line's content width rw. Up to kRecCut (the input of AveragePool.0) the network is
// horizontally local except for the SE means, and a column there depends on input columns within kRecReach pixels
// on either side (receptive field from the graph, at horizontal stride kRecCutStride). So with S = rw_max + kRecReach
// rounded up to the stride and Wc >= S + kRecReach + kRecCutStride (Wc a multiple of 32 like the padded width W):
// narrowed columns below S equal the full-width ones, those from S on equal the full-width columns W - Wc further
// right, and every full-width column in between equals column S (no content and no border in reach). The SE means
// are taken over the virtual full width in the full-width order (Engine2::set_padding_skip), and the head (the
// transformer over the whole sequence) runs on the expanded full-width tensor.
constexpr char kRecCut[] = "Add.167";
constexpr int kRecReach = 63, kRecCutStride = 4;
constexpr int kNarrowWidths[] = {96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1152, 1280, 1536, 1792};
// Narrowed width for a padded width W and content width rw (W itself when narrowing gains nothing); *S as above.
int narrow_width(int W, int rw, int* S) {
  const int s = (rw + kRecReach + kRecCutStride - 1) / kRecCutStride * kRecCutStride;
  for (int c : kNarrowWidths)
    if (c >= s + kRecReach + kRecCutStride && c < W && (W - c) % 32 == 0) {
      *S = s;
      return c;
    }
  *S = W;
  return W;
}
constexpr double kDetRatios[] = {1.0, 1.3333333333333333, 1.5, 2.0};  // OCR_DETECTION_RATIOS
const float kScale = static_cast<float>(1.0 / 127.5);             // np.float32(1.0 / 127.5)

int round32(double v) { return static_cast<int>(std::nearbyint(v / 32.0) * 32.0); }  // py: int(round(v / 32) * 32)

// ---- detection post-processing (postprocess.py DBPostProcess, thresh 0.3, unclip 1.6, dilation, "fast" score) ----
struct DetBoxes {
  std::vector<std::array<cv::Point2f, 4>> boxes;
  std::vector<float> scores;
};

std::pair<int, int> span(float lo_v, float hi_v, int limit) {
  int lo = static_cast<int>(std::floor(lo_v)), hi = static_cast<int>(std::ceil(hi_v));
  return {std::min(std::max(lo, 0), limit - 1), std::min(std::max(hi, 0), limit - 1)};
}

// premask: the dilated 0/1 mask computed elsewhere (prep::db_mask); wait_probs: called before probs is first read
DetBoxes db_postprocess(const cv::Mat& probs, int dest_w, int dest_h, float box_thresh, const cv::Mat* premask = nullptr,
                        const std::function<void()>& wait_probs = {}) {
  const float thresh = 0.3f;
  const double unclip_ratio = 1.6;
  const int min_size = 3, max_candidates = 1000;
  cv::Mat mask;
  if (premask) {
    mask = *premask;
  } else {
    cv::compare(probs, thresh, mask, cv::CMP_GT);  // 255 where > thresh
    mask /= 255;                                   // py: (probs > thresh).view(np.uint8) -> 0/1
    cv::dilate(mask, mask, cv::Mat::ones(2, 2, CV_8U));
  }
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(mask, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
  if (wait_probs) wait_probs();
  int height = probs.rows, width = probs.cols;

  std::vector<std::array<cv::Point2f, 4>> boxes;
  std::vector<double> scores;
  for (size_t ci = 0; ci < contours.size() && ci < static_cast<size_t>(max_candidates); ++ci) {
    cv::RotatedRect rect = cv::minAreaRect(contours[ci]);
    if (std::min(rect.size.width, rect.size.height) < min_size) continue;
    // box_score "fast": mean prob inside the integer-truncated min-area rect
    cv::Point2f p[4];
    rect.points(p);
    float xmn = p[0].x, xmx = p[0].x, ymn = p[0].y, ymx = p[0].y;
    for (int k = 1; k < 4; ++k) {
      xmn = std::min(xmn, p[k].x); xmx = std::max(xmx, p[k].x);
      ymn = std::min(ymn, p[k].y); ymx = std::max(ymx, p[k].y);
    }
    auto [xmin, xmax] = span(xmn, xmx, width);
    auto [ymin, ymax] = span(ymn, ymx, height);
    cv::Mat m = cv::Mat::zeros(ymax - ymin + 1, xmax - xmin + 1, CV_8U);
    std::vector<std::vector<cv::Point>> poly(1);
    for (int k = 0; k < 4; ++k) poly[0].emplace_back(static_cast<int>(p[k].x), static_cast<int>(p[k].y));  // astype(int32)
    cv::fillPoly(m, poly, cv::Scalar(1), cv::LINE_8, 0, cv::Point(-xmin, -ymin));
    double score = cv::mean(probs(cv::Rect(xmin, ymin, xmax - xmin + 1, ymax - ymin + 1)), m)[0];
    if (box_thresh > score) continue;
    // unclip: grow the rect directly
    double w = rect.size.width, h = rect.size.height;
    double grow = w * h * unclip_ratio / (w + h);
    cv::RotatedRect big(rect.center, cv::Size2f(static_cast<float>(w + grow), static_cast<float>(h + grow)), rect.angle);
    double sside = std::min(w, h) + grow;
    if (sside < min_size + 2) continue;
    std::array<cv::Point2f, 4> q;
    big.points(q.data());
    boxes.push_back(q);
    scores.push_back(score);
  }
  DetBoxes out;
  // py: scaled *= [dest_width / width, dest_height / height] (float64 math, stored float32); round (half-even); clip
  double sx = static_cast<double>(dest_w) / width, sy = static_cast<double>(dest_h) / height;
  for (size_t i = 0; i < boxes.size(); ++i) {
    std::array<cv::Point2f, 4> b = boxes[i];
    for (auto& pt : b) {
      float x = static_cast<float>(static_cast<double>(pt.x) * sx), y = static_cast<float>(static_cast<double>(pt.y) * sy);
      x = std::nearbyint(x);
      y = std::nearbyint(y);
      pt.x = std::min(std::max(x, 0.f), static_cast<float>(dest_w));
      pt.y = std::min(std::max(y, 0.f), static_cast<float>(dest_h));
    }
    // filter_det_res: order_points_clockwise
    std::array<cv::Point2f, 4> s = b;
    std::stable_sort(s.begin(), s.end(), [](const cv::Point2f& a, const cv::Point2f& c) { return a.x < c.x; });
    cv::Point2f lt = s[0], lb = s[1], rt = s[2], rb = s[3];
    if (s[0].y > s[1].y) std::swap(lt, lb);
    if (s[2].y > s[3].y) std::swap(rt, rb);
    std::array<cv::Point2f, 4> o = {lt, rt, rb, lb};
    for (auto& pt : o) {
      pt.x = std::min(std::max(pt.x, 0.f), static_cast<float>(dest_w - 1));
      pt.y = std::min(std::max(pt.y, 0.f), static_cast<float>(dest_h - 1));
    }
    auto sq = [](cv::Point2f d) { return d.x * d.x + d.y * d.y; };
    float top = sq(o[1] - o[0]), left = sq(o[3] - o[0]);
    if (std::min(top, left) < 16.f) continue;
    out.boxes.push_back(o);
    out.scores.push_back(static_cast<float>(scores[i]));
  }
  return out;
}

std::vector<int> reading_order(const std::vector<std::array<cv::Point2f, 4>>& boxes) {
  size_t n = boxes.size();
  std::vector<int> y_order(n);
  std::iota(y_order.begin(), y_order.end(), 0);
  std::stable_sort(y_order.begin(), y_order.end(), [&](int a, int b) { return boxes[a][0].y < boxes[b][0].y; });
  std::vector<double> key(n);
  int line = 0;
  for (size_t i = 0; i < n; ++i) {
    if (i > 0 && (boxes[y_order[i]][0].y - boxes[y_order[i - 1]][0].y) >= 10.f) ++line;
    key[i] = static_cast<double>(line) * 1e6 + static_cast<double>(boxes[y_order[i]][0].x);
  }
  std::vector<int> k(n);
  std::iota(k.begin(), k.end(), 0);
  std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return key[a] < key[b]; });
  std::vector<int> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = y_order[k[i]];
  return order;
}

// np.linalg.solve on float32 inputs computes in float64 (numpy upcasts single to double: LAPACK dgesv, LU with partial
// pivoting) and casts the result back to float32. numpy wheels ship OpenBLAS, whose DYNAMIC_ARCH kernels decide the
// rounding of the near-zero terms (e.g. 1e-15 instead of 0 for an axis-aligned box).
// PIL's BICUBIC truncates to uint8, so those terms can flip crop pixels. For bit-exact crops we call the very same
// library: libscipy_openblas64_ from numpy.libs, selected by IV100_LAPACK_DLL or deployed next to the Windows
// module. Without it the hand-written LU below is used (rarely differs, never in text
// or boxes, only in a few text scores).
using dgesv_t = void (*)(const int64_t* n, const int64_t* nrhs, double* a, const int64_t* lda, int64_t* ipiv, double* b,
                         const int64_t* ldb, int64_t* info);
std::string g_lapack_name = "built-in LU";

#ifdef _WIN32
HMODULE load_openblas_in(const std::string& dir) {
  WIN32_FIND_DATAA fd;
  HANDLE h = FindFirstFileA((dir + "\\libscipy_openblas64_*.dll").c_str(), &fd);
  if (h == INVALID_HANDLE_VALUE) return nullptr;
  FindClose(h);
  std::string path = dir + "\\" + fd.cFileName;
  HMODULE m = LoadLibraryExA(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (m) g_lapack_name = path;
  return m;
}

HMODULE numpy_openblas() {
  static HMODULE mod = [] () -> HMODULE {
    HMODULE m = nullptr;
    if (const char* e = std::getenv("IV100_LAPACK_DLL")) {
      DWORD attr = GetFileAttributesA(e);
      if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) m = load_openblas_in(e);
      else if ((m = LoadLibraryExA(e, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH))) g_lapack_name = e;
    }
    if (!m) {  // next to the module holding this code (immich_v100.dll / ocr.exe)
      HMODULE self = nullptr;
      char buf[MAX_PATH];
      if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                             reinterpret_cast<LPCSTR>(&load_openblas_in), &self) &&
          GetModuleFileNameA(self, buf, MAX_PATH)) {
        std::string dir(buf);
        dir = dir.substr(0, dir.find_last_of("\\/"));
        m = load_openblas_in(dir);
      }
    }
    return m;
  }();
  return mod;
}
#else
void* numpy_openblas() {
  static void* mod = []() -> void* {
    const char* path = std::getenv("IV100_LAPACK_DLL");
    if (!path || !*path) return nullptr;
    void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle) g_lapack_name = path;
    return handle;
  }();
  return mod;
}
#endif

dgesv_t lapack_dgesv() {
  static dgesv_t f = [] () -> dgesv_t {
    if (!numpy_openblas()) return nullptr;
    auto p = reinterpret_cast<dgesv_t>(numpy_blas_symbol("scipy_dgesv64_"));
    if (!p) g_lapack_name = "built-in LU (no scipy_dgesv64_ in " + g_lapack_name + ")";
    return p;
  }();
  return f;
}

void solve8(const float Af[8][8], const float bf[8], float x[8]) {
  if (dgesv_t dgesv = lapack_dgesv()) {  // exactly numpy: float32 -> float64, column-major, one right-hand side
    double a[64], b[8];
    for (int i = 0; i < 8; ++i) {
      b[i] = bf[i];
      for (int j = 0; j < 8; ++j) a[j * 8 + i] = Af[i][j];
    }
    const int64_t n = 8, nrhs = 1;
    int64_t ipiv[8], info = 0;
    dgesv(&n, &nrhs, a, &n, ipiv, b, &n, &info);
    if (info == 0) {
      for (int i = 0; i < 8; ++i) x[i] = static_cast<float>(b[i]);  // .astype(float32)
      return;
    }
  }
  double A[8][8], b[8];
  for (int i = 0; i < 8; ++i) {
    b[i] = bf[i];
    for (int j = 0; j < 8; ++j) A[i][j] = Af[i][j];
  }
  int piv[8];
  for (int k = 0; k < 8; ++k) {
    int p = k;
    double best = std::fabs(A[k][k]);
    for (int i = k + 1; i < 8; ++i)
      if (std::fabs(A[i][k]) > best) { best = std::fabs(A[i][k]); p = i; }
    piv[k] = p;
    if (p != k)
      for (int j = 0; j < 8; ++j) std::swap(A[k][j], A[p][j]);
    double r = 1.0 / A[k][k];
    for (int i = k + 1; i < 8; ++i) A[i][k] *= r;
    for (int i = k + 1; i < 8; ++i)
      for (int j = k + 1; j < 8; ++j) A[i][j] -= A[i][k] * A[k][j];
  }
  for (int k = 0; k < 8; ++k)
    if (piv[k] != k) std::swap(b[k], b[piv[k]]);
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < i; ++j) b[i] -= A[i][j] * b[j];
  for (int i = 7; i >= 0; --i) {
    for (int j = i + 1; j < 8; ++j) b[i] -= A[i][j] * b[j];
    b[i] /= A[i][i];
  }
  for (int i = 0; i < 8; ++i) x[i] = static_cast<float>(b[i]);
}

std::string utf8_from_json(const nlohmann::json& j) { return j.get<std::string>(); }


}  // namespace

const std::string& lapack_solver() {
  lapack_dgesv();
  return g_lapack_name;
}

void* numpy_blas_symbol(const char* name) {
  auto m = numpy_openblas();
  if (!m) return nullptr;
#ifdef _WIN32
  return reinterpret_cast<void*>(GetProcAddress(m, name));
#else
  // Linux wheels mangle Fortran ILP64 names with an extra underscore. CBLAS names are unchanged.
  if (void* p = dlsym(m, name)) return p;
  std::string symbol(name);
  if (!symbol.ends_with("64_")) return nullptr;
  symbol.insert(symbol.size() - 3, "_");
  return dlsym(m, symbol.c_str());
#endif
}

struct Ocr::Engines {
  std::mutex m;  // held while a phase is queued (and while engines are created)
  std::shared_ptr<DeviceArena> arena;
  cudaStream_t stream = nullptr;
  int* d_ovf = nullptr;  // overflow flag of the tensor-core engines (captured in their graphs)
  cudnnHandle_t dnn = nullptr;  // shared by the engines (all on `stream`)
  cublasHandle_t blas = nullptr;
  std::map<std::pair<int, int>, std::unique_ptr<IEngine>> det, rec, rec_head;
  std::map<std::tuple<int, int, int>, std::unique_ptr<IEngine>> rec_bb;
  ~Engines() {
    if (stream) cudaStreamSynchronize(stream);
    det.clear();  // engines first: they run on the stream and live in the arena
    rec.clear();
    rec_head.clear();
    rec_bb.clear();
    arena.reset();
    if (blas) cublasDestroy(blas);
    if (dnn) cudnnDestroy(dnn);
    if (stream) cudaStreamDestroy(stream);
    if (d_ovf) cudaFree(d_ovf);
  }
};

std::shared_ptr<Ocr::Engines> Ocr::engines_for(const std::string& key, bool shared, bool arena) {
  static std::mutex reg_m;
  static std::map<std::string, std::weak_ptr<Engines>> reg;
  std::lock_guard<std::mutex> lk(reg_m);
  if (shared)
    if (auto e = reg[key].lock()) return e;
  auto e = std::make_shared<Engines>();
  if (arena) {
    e->arena = std::make_shared<DeviceArena>();
    if (cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking) != cudaSuccess) throw std::runtime_error("cudaStreamCreate");
    if (cudnnCreate(&e->dnn) != CUDNN_STATUS_SUCCESS || cudnnSetStream(e->dnn, e->stream) != CUDNN_STATUS_SUCCESS)
      throw std::runtime_error("cudnnCreate");
    if (cublasCreate(&e->blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(e->blas, e->stream) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("cublasCreate");
  }
  if (shared) reg[key] = e;
  return e;
}

// One GPU phase of this instance on the group's stream, queued under the group's lock (begin() .. end()). Plans of
// all engines overlap in the arena, so device data a phase leaves there must be consumed by work queued in the same
// phase (e.g. the probability map download). end() also takes the overflow flag for this instance.
class Ocr::ArenaPhase {
 public:
  explicit ArenaPhase(Ocr& o) : o_(o) {}
  ~ArenaPhase() { end(); }
  void begin() {
    if (!o_.stream_ || held_) return;
    lock_ = std::unique_lock<std::mutex>(o_.eng_->m);
    held_ = true;
  }
  void end() {
    if (!held_) return;
    if (int* d = o_.eng_->d_ovf) {
      cudaMemcpyAsync(o_.h_flags_ + std::min(n_, 1), d, sizeof(int), cudaMemcpyDeviceToHost, o_.stream_);
      cudaMemsetAsync(d, 0, sizeof(int), o_.stream_);
    }
    ++n_;
    cudaEventRecord(o_.ev_phase_, o_.stream_);
    held_ = false;
    lock_.unlock();
  }

 private:
  Ocr& o_;
  bool held_ = false;
  int n_ = 0;
  std::unique_lock<std::mutex> lock_;
};

Ocr::Ocr(const std::string& models_dir, OcrOptions opt) : models_(models_dir), opt_(opt) {
  std::ifstream f(models_ + "/rec_charset.json");
  if (!f) throw std::runtime_error("missing rec_charset.json");
  auto j = nlohmann::json::parse(f);
  std::ifstream rec_graph(models_ + "/rec.json");
  rec_pad_ = nlohmann::json::parse(rec_graph).value("rec_pad", 0.f);
  charset_.push_back("");
  for (auto& c : j) charset_.push_back(utf8_from_json(c));
  charset_.push_back(" ");
  if (const char* m = std::getenv("IV100_MERGE")) opt_.merge_max = std::atoi(m);
  if (const char* m = std::getenv("IV100_PADSKIP")) opt_.pad_skip = std::atoi(m) != 0;
  const bool arena = opt_.engine == 2 && !std::getenv("IV100_NO_ARENA") && DeviceArena::supported();
  const char* tcv = opt_.tc_env ? std::getenv("IV100_TC") : nullptr;
  std::string key = models_ + "|" + std::to_string(opt_.engine) + std::to_string(opt_.fp16_det) + std::to_string(opt_.fp16_rec) +
                    std::to_string(opt_.tc_det) + std::to_string(opt_.tc_rec) + "|" + (tcv ? tcv : "-");
  eng_ = engines_for(key, arena && !std::getenv("IV100_PRIVATE_ENGINES"), arena);
  if (eng_->stream) {
    stream_ = eng_->stream;
    if (cudaStreamCreateWithFlags(&up_, cudaStreamNonBlocking) != cudaSuccess) throw std::runtime_error("cudaStreamCreate");
    if (cudaEventCreateWithFlags(&ev_up_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_phase_, cudaEventDisableTiming) != cudaSuccess)
      throw std::runtime_error("cudaEventCreate");
    if (cudaHostAlloc(&h_flags_, 2 * sizeof(int), cudaHostAllocDefault) != cudaSuccess) throw std::runtime_error("cudaHostAlloc");
    h_flags_[0] = h_flags_[1] = 0;
  }
}

const std::vector<std::pair<int, int>>& Ocr::canvases(int max_resolution) {
  auto& list = canvases_[max_resolution];
  if (list.empty()) {
    int size = (max_resolution + 31) / 32 * 32;  // TextDetector._canvas_size
    for (double r : kDetRatios) {
      int v = static_cast<int>(std::ceil(r * size / 32) * 32);
      for (auto c : {std::make_pair(v, size), std::make_pair(size, v)})
        if (std::find(list.begin(), list.end(), c) == list.end()) list.push_back(c);
    }
  }
  return list;
}

Ocr::~Ocr() {
  if (ev_phase_) cudaEventSynchronize(ev_phase_);  // this instance's queued work (others may still be queuing)
  if (up_) cudaStreamSynchronize(up_);
  eng_.reset();  // the last instance of the group frees engines, arena and stream
  if (ev_phase_) cudaEventDestroy(ev_phase_);
  if (ev_up_) cudaEventDestroy(ev_up_);
  if (up_) cudaStreamDestroy(up_);
  if (h_flags_) cudaFreeHost(h_flags_);
  if (d_idx_) cudaFree(d_idx_);
  if (d_val_) cudaFree(d_val_);
  if (ev_mask_) cudaEventDestroy(ev_mask_);
  if (ev_probs_) cudaEventDestroy(ev_probs_);
  for (Buf* b : {&h_rgb_, &h_coef_, &h_probs_, &h_rec_, &h_boxes_, &h_mask_, &h_skip_})
    if (b->p) cudaFreeHost(b->p);
  for (Buf* b : {&d_rgb_, &d_tmp_, &d_res_, &d_coef_, &d_boxes_, &d_crops_, &d_recin_, &d_mask_, &d_skip_, &d_stage_})
    if (b->p) cudaFree(b->p);
}

void* Ocr::ensure(Buf& b, size_t bytes, bool pinned) {
  if (b.cap >= bytes) return b.p;
  if (b.p) { if (pinned) cudaFreeHost(b.p); else cudaFree(b.p); }
  b.p = nullptr;  // empty until the new allocation succeeds: a failure must not leave the freed pointer behind
  b.cap = 0;
  size_t cap = bytes + bytes / 2;
  void* p = nullptr;
  cudaError_t e = pinned ? cudaHostAlloc(&p, cap, cudaHostAllocDefault) : cudaMalloc(&p, cap);
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("buffer allocation failed (") + std::to_string(cap) + (pinned ? " bytes pinned): " : " bytes): ") + cudaGetErrorString(e));
  b.p = p;
  b.cap = cap;
  return b.p;
}

std::unique_ptr<IEngine> Ocr::make(const std::string& name) {
  if (opt_.engine == 1) return std::make_unique<Engine>(models_ + "/" + name + ".json", models_ + "/" + name + ".bin");
  auto e = std::make_unique<Engine2>(models_ + "/" + name + ".json", models_ + "/" + name + ".bin", name == "det" ? opt_.fp16_det : opt_.fp16_rec);
  if (eng_->arena) e->share(eng_->arena, eng_->stream, eng_->dnn, eng_->blas);
  bool tc = name == "det" ? opt_.tc_det : opt_.tc_rec;
  if (const char* v = opt_.tc_env ? std::getenv("IV100_TC") : nullptr) {
    std::string t = v;
    tc = t == "1" || t == name;
  }
  e->set_tc(tc);
  if (tc) {
    if (!eng_->d_ovf) {
      if (cudaMalloc(&eng_->d_ovf, sizeof(int)) != cudaSuccess) throw std::runtime_error("cudaMalloc overflow flag");
      cudaMemset(eng_->d_ovf, 0, sizeof(int));
    }
    e->set_overflow_flag(eng_->d_ovf);
  }
  return e;
}

// The engine caches below keep an engine only once its plan is complete: when prepare() throws (out of memory for a
// large canvas, ...) the request fails and the next one with that shape starts over.
IEngine& Ocr::det_engine(int h, int w) {
  auto& slot = eng_->det[{h, w}];
  if (!slot) {
    size_t f0 = 0, f1 = 0, tot = 0;
    if (std::getenv("IV100_TRACE_MEM")) { cudaDeviceSynchronize(); cudaMemGetInfo(&f0, &tot); }
    auto t0 = clk::now();
    auto e = make("det");
    auto t1 = clk::now();
    e->prepare({1, 3, h, w});
    if (std::getenv("IV100_TRACE_MEM")) { cudaDeviceSynchronize(); cudaMemGetInfo(&f1, &tot); std::fprintf(stderr, "mem det %dx%d: +%.1f MB (used %.0f MB)\n", h, w, (double(f0) - double(f1)) / 1048576.0, double(tot - f1) / 1048576.0); }
    if (std::getenv("IV100_TRACE")) std::fprintf(stderr, "det %dx%d: load %.0f ms, prepare %.0f ms, %s\n", h, w, ms(t0, t1), ms(t1, clk::now()),
                                                opt_.engine == 2 ? static_cast<Engine2*>(e.get())->mem_summary().c_str() : "");
    slot = std::move(e);
  }
  return *slot;
}

IEngine& Ocr::rec_engine(int batch, int width) {
  auto& slot = eng_->rec[{batch, width}];
  if (!slot) {
    size_t f0 = 0, f1 = 0, tot = 0;
    if (std::getenv("IV100_TRACE_MEM")) { cudaDeviceSynchronize(); cudaMemGetInfo(&f0, &tot); }
    auto t0 = clk::now();
    auto e = make("rec");
    auto t1 = clk::now();
    if (opt_.engine == 2) static_cast<Engine2*>(e.get())->set_fused_argmax(true);
    e->prepare({batch, 3, kRecHeight, width});
    if (std::getenv("IV100_TRACE_MEM")) { cudaDeviceSynchronize(); cudaMemGetInfo(&f1, &tot); std::fprintf(stderr, "mem rec %dx%d: +%.1f MB (used %.0f MB)\n", batch, width, (double(f0) - double(f1)) / 1048576.0, double(tot - f1) / 1048576.0); }
    if (std::getenv("IV100_TRACE")) std::fprintf(stderr, "rec %dx%d: load %.0f ms, prepare %.0f ms, %s\n", batch, width, ms(t0, t1), ms(t1, clk::now()),
                                                opt_.engine == 2 ? static_cast<Engine2*>(e.get())->mem_summary().c_str() : "");
    slot = std::move(e);
  }
  return *slot;
}

IEngine& Ocr::rec_bb_engine(int batch, int wc, int tune_w) {
  auto& slot = eng_->rec_bb[{batch, wc, tune_w}];
  if (!slot) {
    auto t0 = clk::now();
    auto e = make("rec");
    auto* e2 = static_cast<Engine2*>(e.get());
    e2->set_subgraph("", kRecCut);
    e2->set_padding_skip(kRecWidths[5]);
    if (tune_w > 0) e2->set_tune_width(tune_w);
    e->prepare({batch, 3, kRecHeight, wc});
    if (std::getenv("IV100_TRACE")) std::fprintf(stderr, "rec backbone %dx%d (tune %d): %.0f ms, %s\n", batch, wc, tune_w, ms(t0, clk::now()), e2->mem_summary().c_str());
    slot = std::move(e);
  }
  return *slot;
}

IEngine& Ocr::rec_head_engine(int batch, int width, const std::vector<int64_t>& cut_shape) {
  auto& slot = eng_->rec_head[{batch, width}];
  if (!slot) {
    auto t0 = clk::now();
    auto e = make("rec");
    auto* e2 = static_cast<Engine2*>(e.get());
    e2->set_fused_argmax(true);
    e2->set_subgraph(kRecCut, "");
    e->prepare({batch, cut_shape[1], cut_shape[2], width / kRecCutStride});
    if (std::getenv("IV100_TRACE")) std::fprintf(stderr, "rec head %dx%d: %.0f ms, %s\n", batch, width, ms(t0, clk::now()), e2->mem_summary().c_str());
    slot = std::move(e);
  }
  return *slot;
}

// JPEG through pil::decode_jpeg (libjpeg-turbo 3.1.2 with SIMD - the OpenCV prebuilt's copy is built without - and
// Pillow's decoder settings, so the same pixels) straight into the pinned upload buffer. With the shared engine
// stream, every finished strip of rows is copied to d_rgb_ while the next one decodes (on a narrow PCIe link the
// upload costs as much as a third of the decode). false: an image left to Immich ML (see pil::decode_jpeg).
bool Ocr::decode_jpeg(const uint8_t* data, size_t size, int& w, int& h) {
  uint8_t *hp = nullptr, *dp = nullptr;
  int sent = 0;
  auto alloc = [&](size_t n) {
    hp = static_cast<uint8_t*>(ensure(h_rgb_, n, true));
    dp = stream_ ? static_cast<uint8_t*>(ensure(d_rgb_, n, false)) : nullptr;
    return hp;
  };
  auto rows = [&](int done) {  // upload complete rows in strips of 64 or more
    if (!dp || (done - sent < 64 && done < h)) return;
    const size_t row = static_cast<size_t>(w) * 3;
    cudaMemcpyAsync(dp + sent * row, hp + sent * row, (done - sent) * row, cudaMemcpyHostToDevice, up_);
    cudaStreamQuery(up_);  // WDDM batches commands: submit this copy now, so it overlaps the decoding
    sent = done;
  };
  rgb_on_device_ = false;
  if (!pil::decode_jpeg(data, size, alloc, w, h, rows)) return false;
  if (dp) cudaEventRecord(ev_up_, up_);
  rgb_on_device_ = dp != nullptr;
  return true;
}

OcrResult Ocr::run_encoded(const uint8_t* data, size_t size, const Request& req) {
  auto t0 = clk::now();
  if (opt_.engine == 2 && size > 3 && data[0] == 0xFF && data[1] == 0xD8 && !std::getenv("IV100_CV_DECODE")) {
    int w = 0, ht = 0;
    // a JPEG Pillow would decode differently or not at all (CMYK, truncated, ...) is not decoded another way here
    if (!decode_jpeg(data, size, w, ht)) throw NotHandled("JPEG not handled (colour space, size or damaged data): left to Immich ML");
    double td = ms_since(t0);
    OcrResult r = run_rgb(static_cast<const uint8_t*>(h_rgb_.p), w, ht, req);
    r.t_decode = td;
    return r;
  }
  if (pil::is_png(data, size)) {  // the same decoding as CLIP and faces (see pil::decode_png)
    std::vector<uint8_t> rgb;
    int w = 0, ht = 0;
    if (!pil::decode_png(data, size, [&](size_t n) { rgb.resize(n); return rgb.data(); }, w, ht))
      throw NotHandled("PNG not handled (16-bit grayscale, animated, size or damaged data): left to Immich ML");
    double td = ms_since(t0);
    OcrResult r = run_rgb(rgb.data(), w, ht, req);
    r.t_decode = td;
    return r;
  }
  cv::Mat buf(1, static_cast<int>(size), CV_8U, const_cast<uint8_t*>(data));
  cv::Mat bgr = cv::imdecode(buf, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);  // PIL ignores EXIF too
  if (bgr.empty()) throw std::runtime_error("cannot decode image");
  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  double td = ms_since(t0);
  OcrResult r = run_rgb(rgb.data, rgb.cols, rgb.rows, req);
  r.t_decode = td;
  return r;
}

OcrResult Ocr::run_rgb(const uint8_t* rgb, int width, int height, const Request& req) {
  if (h_flags_) h_flags_[0] = h_flags_[1] = 0;
  OcrResult r = run_rgb_impl(rgb, width, height, req);
  int flag = 0;
  if (stream_) {  // taken at the end of each phase (every phase of this image is queued; wait for the last one)
    cudaEventSynchronize(ev_phase_);
    flag = h_flags_[0] | h_flags_[1];
  } else if (eng_->d_ovf) {  // every stream this image used has been synchronized by now
    cudaMemcpy(&flag, eng_->d_ovf, sizeof(int), cudaMemcpyDeviceToHost);
    if (flag) cudaMemset(eng_->d_ovf, 0, sizeof(int));
  }
  // an instance without tensor cores (the fallback itself) never falls back: with IV100_FORCE_FALLBACK it used to
  // create fallbacks of fallbacks until memory ran out
  bool any_tc = opt_.tc_det || opt_.tc_rec;
  if (const char* v = opt_.tc_env ? std::getenv("IV100_TC") : nullptr) any_tc = std::string(v) != "0";
  if (!any_tc || (!flag && !std::getenv("IV100_FORCE_FALLBACK"))) return r;
  if (!fallback_) {
    OcrOptions o = opt_;
    o.tc_det = o.tc_rec = false;
    o.tc_env = false;
    fallback_ = std::make_unique<Ocr>(models_, o);
  }
  std::fprintf(stderr, "immich-v100: fp16 range exceeded in a tensor-core kernel, image recomputed in FP32\n");
  OcrResult f = fallback_->run_rgb(rgb, width, height, req);
  f.tc_fallback = true;
  return f;
}

OcrResult Ocr::run_rgb_impl(const uint8_t* rgb, int width, int height, const Request& req) {
  OcrResult res;
  res.width = width;
  res.height = height;
  if (width < 32 || height < 32) return res;  // TextDetector._predict

  // ---------------- detection pre-processing (TextDetector._transform) ----------------
  auto t = clk::now();
  const auto& cands = canvases(req.max_resolution);
  double ratio = std::min(static_cast<double>(req.max_resolution) / std::min(height, width), 1.0);
  int ch = std::max(round32(height * ratio), 32), cw = std::max(round32(width * ratio), 32);
  auto key = [&](const std::pair<int, int>& c) {
    double s = std::min({static_cast<double>(c.first) / ch, static_cast<double>(c.second) / cw, 1.0});
    return std::make_pair(-s, static_cast<double>(c.first) * c.second);
  };
  std::pair<int, int> canvas = cands[0];
  for (auto& c : cands)
    if (key(c) < key(canvas)) canvas = c;
  double scale = std::min({static_cast<double>(canvas.first) / ch, static_cast<double>(canvas.second) / cw, 1.0});
  ch = std::min(std::max(round32(ch * scale), 32), canvas.first);
  cw = std::min(std::max(round32(cw * scale), 32), canvas.second);
  int H = canvas.first, W = canvas.second;
  std::vector<float> probs;
  DetBoxes db;
  bool db_done = false;
  ArenaPhase phase(*this);
  if (opt_.engine == 2) {
    // ---- GPU path: upload RGB once, Pillow-exact LANCZOS passes, canvas written straight into the engine input ----
    phase.begin();  // detection: engine creation, canvas, run, mask / probability downloads
    Engine2& det = static_cast<Engine2&>(det_engine(H, W));
    cudaStream_t s = det.stream();
    size_t rgb_bytes = static_cast<size_t>(width) * height * 3;
    auto* hr = static_cast<uint8_t*>(ensure(h_rgb_, rgb_bytes, true));
    auto* dr = static_cast<uint8_t*>(ensure(d_rgb_, rgb_bytes, false));
    if (rgb_on_device_ && hr == rgb && s == stream_) {
      cudaStreamWaitEvent(s, ev_up_, 0);  // decode_jpeg queued the strip uploads on up_
    } else {
      if (hr != rgb) std::memcpy(hr, rgb, rgb_bytes);
      cudaMemcpyAsync(dr, hr, rgb_bytes, cudaMemcpyHostToDevice, s);
    }
    rgb_on_device_ = false;
    pil::ResamplePlan rp = pil::plan_lanczos(width, height, cw, ch);
    size_t nbh = rp.bounds_h.size(), nbv = rp.bounds_v.size(), nkh = rp.kk_h.size(), nkv = rp.kk_v.size();
    size_t coef_bytes = (nbh + nbv + nkh + nkv) * 4;
    auto* hc = static_cast<int32_t*>(ensure(h_coef_, std::max<size_t>(coef_bytes, 4), true));
    std::memcpy(hc, rp.bounds_h.data(), nbh * 4);
    std::memcpy(hc + nbh, rp.bounds_v.data(), nbv * 4);
    std::memcpy(hc + nbh + nbv, rp.kk_h.data(), nkh * 4);
    std::memcpy(hc + nbh + nbv + nkh, rp.kk_v.data(), nkv * 4);
    auto* dc = static_cast<int32_t*>(ensure(d_coef_, std::max<size_t>(coef_bytes, 4), false));
    cudaMemcpyAsync(dc, hc, coef_bytes, cudaMemcpyHostToDevice, s);
    const int *bh = dc, *bv = dc + nbh;
    const int32_t *kh = dc + nbh + nbv, *kv = dc + nbh + nbv + nkh;
    const uint8_t* cur = dr;
    size_t tmp_bytes = std::max<size_t>(static_cast<size_t>(cw) * height, static_cast<size_t>(width) * ch) * 3;
    auto* dt = static_cast<uint8_t*>(ensure(d_tmp_, tmp_bytes, false));
    auto* dres = static_cast<uint8_t*>(ensure(d_res_, static_cast<size_t>(cw) * ch * 3, false));
    if (rp.horizontal_first) {
      if (rp.need_h) {
        prep::lanczos_h(cur, width, dt, cw, rp.ybox_last - rp.ybox_first, rp.ybox_first, rp.ksize_h, bh, kh, s);
        cur = dt;
      }
      if (rp.need_v) {
        prep::lanczos_v(cur, cw, dres, ch, rp.ksize_v, bv, kv, s);
        cur = dres;
      }
    } else {
      if (rp.need_v) {
        prep::lanczos_v(cur, width, dt, ch, rp.ksize_v, bv, kv, s);
        cur = dt;
      }
      if (rp.need_h) {
        prep::lanczos_h(cur, width, dres, cw, ch, 0, rp.ksize_h, bh, kh, s);
        cur = dres;
      }
    }
    prep::det_canvas(cur, ch, cw, det.input_ptr(), det.input_half(), H, W, s);
    res.t_det_pre = ms_since(t);
    t = clk::now();
    det.run_device(false);
    bool half = false, nhwc = false;
    const void* pd = det.raw(det.outputs()[0], &half, &nhwc);  // [1, 1, H, W]: NHWC == NCHW for one channel
    size_t pbytes = static_cast<size_t>(H) * W * (half ? 2 : 4);
    void* hp = ensure(h_probs_, pbytes, true);
    if (!half && !std::getenv("IV100_CPU_MASK")) {
      // the 1-byte dilated mask first (contours start on it), the probability map (box scores) behind it
      auto* dm = static_cast<uint8_t*>(ensure(d_mask_, static_cast<size_t>(cw) * ch, false));
      auto* hm = static_cast<uint8_t*>(ensure(h_mask_, static_cast<size_t>(cw) * ch, true));
      if (!ev_mask_) {
        cudaEventCreateWithFlags(&ev_mask_, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_probs_, cudaEventDisableTiming);
      }
      prep::db_mask(static_cast<const float*>(pd), W, cw, ch, 0.3f, dm, s);
      cudaMemcpyAsync(hm, dm, static_cast<size_t>(cw) * ch, cudaMemcpyDeviceToHost, s);
      cudaEventRecord(ev_mask_, s);
      cudaMemcpyAsync(hp, pd, pbytes, cudaMemcpyDeviceToHost, s);
      cudaEventRecord(ev_probs_, s);
      phase.end();
      cudaEventSynchronize(ev_mask_);
      res.t_det = ms_since(t);
      t = clk::now();
      cv::Mat pm(H, W, CV_32F, hp), mask(ch, cw, CV_8U, hm);
      db = db_postprocess(pm(cv::Rect(0, 0, cw, ch)), width, height, req.det_min_score, &mask, [&] { cudaEventSynchronize(ev_probs_); });
      db_done = true;
    } else {
      cudaMemcpyAsync(hp, pd, pbytes, cudaMemcpyDeviceToHost, s);
      cudaStreamSynchronize(s);
      phase.end();
      probs.resize(static_cast<size_t>(H) * W);
      if (half) {
        const __half* hh = static_cast<const __half*>(hp);
        for (size_t i = 0; i < probs.size(); ++i) probs[i] = __half2float(hh[i]);
      } else {
        std::memcpy(probs.data(), hp, pbytes);
      }
      res.t_det = ms_since(t);
    }
  } else {
    std::vector<uint8_t> resized;
    pil::resize_lanczos(rgb, width, height, cw, ch, resized);
    std::vector<float> in(static_cast<size_t>(3) * H * W, -1.0f);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < ch; ++y) {
      for (int c = 0; c < 3; ++c) {
        float* plane = in.data() + static_cast<size_t>(2 - c) * H * W;  // reverse plane order = BGR
        for (int x = 0; x < cw; ++x) {
          float v = static_cast<float>(resized[(static_cast<size_t>(y) * cw + x) * 3 + c]) * kScale;
          plane[static_cast<size_t>(y) * W + x] = v - 1.0f;
        }
      }
    }
    res.t_det_pre = ms_since(t);
    t = clk::now();
    IEngine& det = det_engine(H, W);
    det.run(in.data());
    det.fetch(det.outputs()[0], probs);
    res.t_det = ms_since(t);
  }

  if (!db_done) {
    t = clk::now();
    cv::Mat pm(H, W, CV_32F, probs.data());
    db = db_postprocess(pm(cv::Rect(0, 0, cw, ch)), width, height, req.det_min_score);
  }
  std::vector<int> order = reading_order(db.boxes);
  std::vector<std::array<cv::Point2f, 4>> boxes;
  std::vector<float> box_scores;
  for (int i : order) {
    boxes.push_back(db.boxes[i]);
    box_scores.push_back(db.scores[i]);
    Quad q;
    for (int k = 0; k < 4; ++k) { q[k * 2] = db.boxes[i][k].x; q[k * 2 + 1] = db.boxes[i][k].y; }
    res.det_boxes.push_back(q);
    res.det_scores.push_back(db.scores[i]);
  }
  res.t_det_post = ms_since(t);
  if (boxes.empty()) return res;

  // ---------------- recognition (TextRecognizer._predict) ----------------
  t = clk::now();
  size_t n = boxes.size();
  std::vector<int> widths(n), heights(n);
  std::vector<std::array<double, 8>> coeffs(n);
  std::vector<bool> upright(n);
  std::vector<double> ratios(n);
  auto norm = [](cv::Point2f d) { return std::sqrt(d.x * d.x + d.y * d.y); };  // float32 like np.linalg.norm
  for (size_t i = 0; i < n; ++i) {
    auto& b = boxes[i];
    widths[i] = static_cast<int>(std::max(norm(b[1] - b[0]), norm(b[2] - b[3])));
    heights[i] = static_cast<int>(std::max(norm(b[0] - b[3]), norm(b[1] - b[2])));
    float src[4][2] = {{0, 0}, {static_cast<float>(widths[i]), 0}, {static_cast<float>(widths[i]), static_cast<float>(heights[i])}, {0, static_cast<float>(heights[i])}};
    float A[8][8] = {}, bb[8], x[8];
    for (int k = 0; k < 4; ++k) {
      float xs = src[k][0], ys = src[k][1], u = b[k].x, v = b[k].y;
      float* e = A[2 * k];
      e[0] = xs; e[1] = ys; e[2] = 1; e[6] = -u * xs; e[7] = -u * ys;
      bb[2 * k] = u;
      float* o = A[2 * k + 1];
      o[3] = xs; o[4] = ys; o[5] = 1; o[6] = -v * xs; o[7] = -v * ys;
      bb[2 * k + 1] = v;
    }
    solve8(A, bb, x);
    for (int k = 0; k < 8; ++k) coeffs[i][k] = x[k];
    upright[i] = heights[i] * 2 >= widths[i] * 3;
    ratios[i] = upright[i] ? static_cast<double>(heights[i]) / widths[i] : static_cast<double>(widths[i]) / heights[i];
  }
  std::vector<int> ord(n);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return ratios[a] < ratios[b]; });
  std::vector<int> sizes;  // policy.runs with batches (max_batch, 1)
  for (size_t left = n; left > 0;) {
    size_t s = left >= static_cast<size_t>(opt_.max_batch) ? opt_.max_batch : 1;
    sizes.push_back(static_cast<int>(s));
    left -= s;
  }
  auto pick_width = [](int w) {
    for (int c : kRecWidths)
      if (c >= w) return c;
    return kRecWidths[5];
  };
  std::vector<std::string> texts(n);
  std::vector<float> scores(n);
  // batches: chunk boundaries and padded widths first, then every crop in parallel, then all GPU runs back to back
  struct Chunk { std::vector<int> boxes; int width; float* input; size_t count; };
  std::vector<Chunk> chunks;
  std::vector<std::pair<int, int>> slot(n);  // box -> (chunk, position)
  size_t arena = 0;
  for (size_t s = 0, start = 0; s < sizes.size(); start += sizes[s], ++s) {
    Chunk c;
    c.boxes.assign(ord.begin() + start, ord.begin() + start + sizes[s]);
    c.width = pick_width(static_cast<int>(kRecHeight * ratios[c.boxes.back()]));
    c.count = static_cast<size_t>(sizes[s]) * 3 * kRecHeight * c.width;
    c.input = reinterpret_cast<float*>(arena);  // offset for now
    arena += c.count;
    for (int i = 0; i < sizes[s]; ++i) slot[c.boxes[i]] = {static_cast<int>(chunks.size()), i};
    chunks.push_back(std::move(c));
  }
  std::vector<size_t> chunk_off(chunks.size());
  for (size_t ci = 0; ci < chunks.size(); ++ci) chunk_off[ci] = reinterpret_cast<size_t>(chunks[ci].input);
  // GPU crops (default for engine 2): perspective crop + rotate + OpenCV-exact resize + normalization for every box
  // in two kernels, straight into device batch tensors. IV100_CPU_CROPS=1: CPU path; IV100_CHECK_CROPS=1: both,
  // compared bit for bit.
  const bool gpu_crops = opt_.engine == 2 && !std::getenv("IV100_CPU_CROPS");
  const bool check_crops = gpu_crops && std::getenv("IV100_CHECK_CROPS");
  float* d_in = nullptr;
  cudaStream_t cs = nullptr;
  phase.begin();  // recognition: crops, engine creation, runs, argmax copies
  if (gpu_crops) {
    cs = static_cast<Engine2&>(det_engine(H, W)).stream();
    std::vector<prep::CropBox> bx(n);
    std::vector<int> tabs;
    long long pix = 0, opix = 0, crop_bytes = 0;
    for (size_t k = 0; k < n; ++k) {
      prep::CropBox& b = bx[k];
      int ci = slot[k].first, i = slot[k].second;
      for (int q = 0; q < 8; ++q) b.a[q] = coeffs[k][q];
      b.cw = widths[k];
      b.ch = heights[k];
      b.upright = upright[k] ? 1 : 0;
      b.bw = chunks[ci].width;
      b.rw = std::max(1, std::min(b.bw, static_cast<int>(std::ceil(kRecHeight * ratios[k]))));
      int sw = b.upright ? b.ch : b.cw, sh = b.upright ? b.cw : b.ch;
      b.tab = static_cast<int>(tabs.size());
      tabs.resize(tabs.size() + 3 * b.rw + 3 * kRecHeight);
      prep::resize_tables(sw, sh, b.rw, kRecHeight, &b.area2, tabs.data() + b.tab);
      b.crop_off = crop_bytes;
      b.out_off = static_cast<long long>(chunk_off[ci] + static_cast<size_t>(i) * 3 * kRecHeight * b.bw);
      b.pix0 = pix;
      b.opix0 = opix;
      pix += static_cast<long long>(b.cw) * b.ch;
      opix += static_cast<long long>(b.rw) * kRecHeight;
      crop_bytes += static_cast<long long>(b.cw) * b.ch * 3;
    }
    size_t box_bytes = n * sizeof(prep::CropBox), tab_bytes = std::max<size_t>(tabs.size(), 1) * sizeof(int);
    auto* hb = static_cast<char*>(ensure(h_boxes_, box_bytes + tab_bytes, true));
    std::memcpy(hb, bx.data(), box_bytes);
    std::memcpy(hb + box_bytes, tabs.data(), tabs.size() * sizeof(int));
    auto* db = static_cast<char*>(ensure(d_boxes_, box_bytes + tab_bytes, false));
    cudaMemcpyAsync(db, hb, box_bytes + tab_bytes, cudaMemcpyHostToDevice, cs);
    auto* dcrop = static_cast<uint8_t*>(ensure(d_crops_, std::max<long long>(crop_bytes, 1), false));
    d_in = static_cast<float*>(ensure(d_recin_, arena * sizeof(float), false));
    prep::fill_canvas(d_in, arena, rec_pad_, cs);
    const auto* dbx = reinterpret_cast<const prep::CropBox*>(db);
    prep::perspective_crops(static_cast<const uint8_t*>(d_rgb_.p), width, height, dbx, static_cast<int>(n), pix, dcrop, cs);
    prep::resize_crops(dcrop, dbx, reinterpret_cast<const int*>(db + box_bytes), static_cast<int>(n), opix, d_in, cs);
    if (!stream_) cudaStreamSynchronize(cs);  // engines without a shared stream
  }
  float* base = nullptr;
  if (!gpu_crops || check_crops || std::getenv("IV100_DUMP")) {
    base = static_cast<float*>(ensure(h_rec_, arena * sizeof(float), true));  // pinned: async uploads
    for (size_t ci = 0; ci < chunks.size(); ++ci) chunks[ci].input = base + chunk_off[ci];
  }
  if (!gpu_crops || check_crops) {
  for (auto& c : chunks) std::fill_n(c.input, c.count, rec_pad_);
#pragma omp parallel for schedule(dynamic)
  for (int k = 0; k < static_cast<int>(n); ++k) {
    Chunk& c = chunks[slot[k].first];
    int i = slot[k].second, bw = c.width;
    std::vector<uint8_t> crop, rot;
    pil::perspective_bicubic(rgb, width, height, widths[k], heights[k], coeffs[k].data(), crop);
    int cw2 = widths[k], ch2 = heights[k];
    if (upright[k]) {
      pil::rotate90(crop.data(), cw2, ch2, rot);
      crop.swap(rot);
      std::swap(cw2, ch2);
    }
    int rw = std::max(1, std::min(bw, static_cast<int>(std::ceil(kRecHeight * ratios[k]))));
    cv::Mat cm(ch2, cw2, CV_8UC3, crop.data());
    cv::Mat rs;
    cv::resize(cm, rs, cv::Size(rw, kRecHeight));  // INTER_LINEAR
    for (int ci = 0; ci < 3; ++ci) {
      float* plane = c.input + (static_cast<size_t>(i) * 3 + ci) * kRecHeight * bw;
      for (int y = 0; y < kRecHeight; ++y) {
        const uint8_t* row = rs.ptr<uint8_t>(y);
        for (int x = 0; x < rw; ++x) {
          float v = static_cast<float>(row[x * 3 + (2 - ci)]) * kScale;  // [::-1]: RGB -> BGR
          plane[static_cast<size_t>(y) * bw + x] = v - 1.0f;
        }
      }
    }
  }
  }
  if (check_crops) {
    cudaStreamSynchronize(cs);
    std::vector<float> g(arena);
    cudaMemcpy(g.data(), d_in, arena * sizeof(float), cudaMemcpyDeviceToHost);
    size_t bad = 0, bad_lines = 0;
    for (size_t k = 0; k < n; ++k) {
      const Chunk& c = chunks[slot[k].first];
      size_t off = chunk_off[slot[k].first] + static_cast<size_t>(slot[k].second) * 3 * kRecHeight * c.width, cnt = 0;
      for (size_t q = 0; q < static_cast<size_t>(3) * kRecHeight * c.width; ++q) cnt += std::memcmp(&g[off + q], &base[off + q], 4) != 0;
      bad += cnt;
      bad_lines += cnt != 0;
    }
    std::fprintf(stderr, "crop check: %zu lines, %zu differ, %zu values differ\n", n, bad_lines, bad);
  } else if (gpu_crops && std::getenv("IV100_DUMP")) {
    cudaStreamSynchronize(cs);
    cudaMemcpy(base, d_in, arena * sizeof(float), cudaMemcpyDeviceToHost);
  }
  double t_pre = ms_since(t), t_inf = 0, t_post = 0;
  if (std::getenv("IV100_TRACE_CHUNKS")) {
    std::fprintf(stderr, "chunks:");
    for (auto& c : chunks) std::fprintf(stderr, " %zux%d", c.boxes.size(), c.width);
    std::fprintf(stderr, "\n");
  }
  if (const char* dump = std::getenv("IV100_DUMP")) {  // debug: recognition batch inputs, named by box indices
    npy::save(std::string(dump) + "/coeffs.npy", "<f8", {static_cast<int64_t>(n), 8}, coeffs.data(), n * 8 * sizeof(double));
    for (auto& c : chunks) {
      std::string name = std::string(dump) + "/rec";
      for (int k : c.boxes) name += "_" + std::to_string(k);
      npy::save(name + ".npy", "<f4", {static_cast<int64_t>(c.boxes.size()), 3, kRecHeight, c.width}, c.input, c.count * sizeof(float));
    }
  }
  auto ti = clk::now();
  // Runs: Immich's chunks, executed one engine run each - or, with merging, consecutive chunks of the same padded
  // width as one run (sorted by ratio, so equal widths are adjacent and their batch tensors contiguous in d_in;
  // every line keeps its own padded width, and the per-line computation of the batch-invariant kernels does not
  // depend on how many lines share a launch).
  struct Run { size_t c0, c1; int batch, width; };
  std::vector<Run> runs;
  const int merge_max = (opt_.engine == 2 && gpu_crops) ? opt_.merge_max : 0;
  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    int b = static_cast<int>(chunks[ci].boxes.size());
    if (merge_max > 0 && !runs.empty() && runs.back().width == chunks[ci].width && runs.back().batch + b <= merge_max &&
        static_cast<int64_t>(runs.back().batch + b) * chunks[ci].width <= opt_.merge_cols) {
      runs.back().c1 = ci + 1;
      runs.back().batch += b;
    } else {
      runs.push_back({ci, ci + 1, b, chunks[ci].width});
    }
  }
  // Padding skip (narrow_width): the runs above stay the head runs; each backbone runs on its narrowed width with the
  // kernel choices of the full-width engine (results bit-identical). Needs the shared stream (backbone, expansion and
  // head are ordered on it). Measured: rec -1.0 ms per image on a 300-photo test set. (Regrouping lines by narrowed width across
  // runs saved no more: the extra runs cost what the columns saved.)
  const bool pskip = opt_.engine == 2 && gpu_crops && stream_ && opt_.pad_skip;
  struct BbLine { int run; int pos; long long src_off; int W, S; };
  struct BbRun { size_t l0, l1; int wc, tune, max_wv; };
  std::vector<BbLine> bl;         // backbone lines, in backbone-run order
  std::vector<BbRun> bbr;
  std::vector<char> split(runs.size(), 0);
  if (pskip) {
    std::vector<BbLine> lines;
    std::vector<int> rmax(runs.size(), 0);
    for (size_t ri = 0; ri < runs.size(); ++ri) {
      const Run& r = runs[ri];
      int pos = 0;
      for (size_t ci = r.c0; ci < r.c1; ++ci)
        for (size_t i = 0; i < chunks[ci].boxes.size(); ++i, ++pos) {
          const int k = chunks[ci].boxes[i];
          const int rw = std::max(1, std::min(r.width, static_cast<int>(std::ceil(kRecHeight * ratios[k]))));
          lines.push_back({static_cast<int>(ri), pos, static_cast<long long>(chunk_off[ci] + i * 3 * kRecHeight * r.width), r.width, 0});
          rmax[ri] = std::max(rmax[ri], rw);
        }
    }
    for (size_t ri = 0, l = 0; ri < runs.size(); ++ri) {
      int S = 0;
      const int wc = narrow_width(runs[ri].width, rmax[ri], &S);
      const size_t l0 = l;
      while (l < lines.size() && lines[l].run == static_cast<int>(ri)) ++l;
      if (wc >= runs[ri].width) continue;
      // not with cuDNN convolutions in the backbone (e.g. the FP32 fallback instance): their kernels may differ by width
      if (!static_cast<Engine2&>(rec_bb_engine(runs[ri].batch, wc, runs[ri].width)).padskip_exact()) continue;
      split[ri] = 1;
      BbRun br{bl.size(), 0, wc, runs[ri].width, runs[ri].width};
      for (size_t q = l0; q < l; ++q) {
        bl.push_back(lines[q]);
        bl.back().S = S;
      }
      br.l1 = bl.size();
      bbr.push_back(br);
    }
    if (std::getenv("IV100_TRACE_CHUNKS")) {
      std::fprintf(stderr, "backbone runs:");
      for (auto& br : bbr) std::fprintf(stderr, " %zux%d", br.l1 - br.l0, br.wc);
      std::fprintf(stderr, "\n");
    }
  }
  // backbones first (their engines give the cut tensor's shape), then the head / full runs
  std::vector<int64_t> cut_shape;
  for (const BbRun& br : bbr) {
    Engine2& e = static_cast<Engine2&>(rec_bb_engine(static_cast<int>(br.l1 - br.l0), br.wc, br.tune));
    if (cut_shape.empty()) cut_shape = e.shape(kRecCut);
  }
  // staging of the expanded cut tensors: each split run's lines in run order
  std::vector<long long> stage_base(runs.size(), 0);
  long long stage_floats = 0;
  if (!bbr.empty())
    for (size_t ri = 0; ri < runs.size(); ++ri) {
      if (!split[ri]) continue;
      stage_base[ri] = stage_floats;
      stage_floats += static_cast<long long>(runs[ri].batch) * cut_shape[1] * cut_shape[2] * (runs[ri].width / kRecCutStride);
    }
  auto run_engine = [&](size_t ri) -> IEngine& {
    const Run& r = runs[ri];
    return split[ri] ? rec_head_engine(r.batch, r.width, cut_shape) : rec_engine(r.batch, r.width);
  };
  // output [batch, T, C]; T depends only on the width
  std::vector<int64_t> T_of(chunks.size());
  int64_t total_rows = 0;
  std::vector<int64_t> row0(chunks.size());
  for (size_t ri = 0; ri < runs.size(); ++ri) {
    const Run& r = runs[ri];
    IEngine& rec = run_engine(ri);
    int64_t T = 0;
    for (auto& vi : rec.node_outputs())
      if (vi.name == rec.outputs()[0]) T = vi.shape[1];
    for (size_t ci = r.c0; ci < r.c1; ++ci) {
      T_of[ci] = T;
      row0[ci] = total_rows;
      total_rows += static_cast<int64_t>(chunks[ci].boxes.size()) * T;
    }
  }
  if (static_cast<size_t>(total_rows) > argmax_cap_) {
    if (d_idx_) cudaFree(d_idx_);
    if (d_val_) cudaFree(d_val_);
    d_idx_ = nullptr;
    d_val_ = nullptr;
    argmax_cap_ = 0;
    if (cudaMalloc(&d_idx_, total_rows * sizeof(int)) != cudaSuccess || cudaMalloc(&d_val_, total_rows * sizeof(float)) != cudaSuccess)
      throw std::runtime_error("cudaMalloc: recognition argmax buffers");
    argmax_cap_ = total_rows;
  }
  if (!bbr.empty()) {  // per-line parameters (one upload), backbones, expansion into the staging buffer
    const size_t nl = bl.size();
    const size_t bytes = nl * (2 * sizeof(long long) + 3 * sizeof(int));
    auto* h = static_cast<char*>(ensure(h_skip_, bytes, true));
    auto* hsrc = reinterpret_cast<long long*>(h);
    auto* hdst = hsrc + nl;
    auto* hw = reinterpret_cast<int*>(hdst + nl);
    auto* hprm = hw + nl;
    const long long per_col = cut_shape[1] * cut_shape[2];  // floats per cut column of a line
    for (size_t l = 0; l < nl; ++l) {
      const BbLine& L = bl[l];
      hsrc[l] = L.src_off;
      hdst[l] = stage_base[L.run] + static_cast<long long>(L.pos) * per_col * (L.W / kRecCutStride);
      hw[l] = L.W;
      hprm[2 * l] = L.S;
      hprm[2 * l + 1] = L.W;
    }
    auto* d = static_cast<char*>(ensure(d_skip_, bytes, false));
    cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream_);
    const auto* dsrc = reinterpret_cast<const long long*>(d);
    const auto* ddst = dsrc + nl;
    const auto* dw = reinterpret_cast<const int*>(ddst + nl);
    const auto* dprm = dw + nl;
    auto* stage = static_cast<float*>(ensure(d_stage_, stage_floats * sizeof(float), false));
    for (const BbRun& br : bbr) {
      const int B = static_cast<int>(br.l1 - br.l0);
      Engine2& e = static_cast<Engine2&>(rec_bb_engine(B, br.wc, br.tune));
      cudaMemcpyAsync(e.padskip_params(), dprm + 2 * br.l0, 2 * B * sizeof(int), cudaMemcpyDeviceToDevice, stream_);
      prep::gather_nchw_rows_nhwc(d_in, dsrc + br.l0, dw + br.l0, B, 3, kRecHeight, br.wc, static_cast<float*>(e.input_ptr()), stream_);
      e.run_device(false);
      bool half = false, nhwc = false;
      const auto* cut = static_cast<const float*>(e.raw(kRecCut, &half, &nhwc));
      if (half || !nhwc) throw std::runtime_error("padding skip: unexpected cut tensor layout");
      prep::expand_cols_nhwc(cut, B, static_cast<int>(cut_shape[2]), br.wc / kRecCutStride, static_cast<int>(cut_shape[1]), kRecCutStride,
                           dprm + 2 * br.l0, br.max_wv, stage, ddst + br.l0, stream_);
    }
  }
  // Same-shape chunks share an engine and its stream, so their runs and argmaxes are ordered; different shapes run
  // concurrently on their own streams. One synchronization at the end.
  std::vector<cudaStream_t> streams;
  for (size_t ri = 0; ri < runs.size(); ++ri) {
    const Run& r = runs[ri];
    const size_t ci = r.c0;
    IEngine& rec = run_engine(ri);
    if (split[ri]) {
      Engine2& h2 = static_cast<Engine2&>(rec);
      const size_t n_in = static_cast<size_t>(r.batch) * cut_shape[1] * cut_shape[2] * (r.width / kRecCutStride);
      cudaMemcpyAsync(h2.input_ptr(), static_cast<float*>(d_stage_.p) + stage_base[ri], n_in * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
      h2.run_device(false);
    } else if (gpu_crops) {
      static_cast<Engine2&>(rec).run_device_input(d_in + chunk_off[ci], false);
    } else {
      rec.run(chunks[ci].input, false);
    }
    int64_t rows = static_cast<int64_t>(r.batch) * T_of[ci];
    if (opt_.engine == 2) {  // fused softmax-argmax inside the engine: copy its per-row results out (same stream)
      Engine2& r2 = static_cast<Engine2&>(rec);
      cudaMemcpyAsync(d_idx_ + row0[ci], r2.argmax_idx(), rows * sizeof(int), cudaMemcpyDeviceToDevice, rec.stream());
      cudaMemcpyAsync(d_val_ + row0[ci], r2.argmax_prob(), rows * sizeof(float), cudaMemcpyDeviceToDevice, rec.stream());
    } else {
      k::argmax_rows(rec.device(rec.outputs()[0]), rows, static_cast<int64_t>(charset_.size()), d_idx_ + row0[ci], d_val_ + row0[ci],
                     rec.stream());
    }
    if (std::find(streams.begin(), streams.end(), rec.stream()) == streams.end()) streams.push_back(rec.stream());
  }
  phase.end();
  if (stream_) cudaEventSynchronize(ev_phase_);  // not the stream: other instances may have queued work behind
  else for (auto s : streams) cudaStreamSynchronize(s);
  std::vector<int> idx(total_rows);
  std::vector<float> val(total_rows);
  cudaMemcpy(idx.data(), d_idx_, total_rows * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(val.data(), d_val_, total_rows * sizeof(float), cudaMemcpyDeviceToHost);
  t_inf = ms_since(ti);
  auto tq = clk::now();
  std::vector<float> kept_probs;
  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    int64_t T = T_of[ci];
    for (size_t i = 0; i < chunks[ci].boxes.size(); ++i) {
      const int* id = idx.data() + row0[ci] + i * T;
      const float* pv = val.data() + row0[ci] + i * T;
      std::string s;
      kept_probs.assign(static_cast<size_t>(T), 0.f);  // py: np.where(keep, probs, 0)
      int cnt = 0;
      for (int64_t tt = 0; tt < T; ++tt) {
        int c = id[tt];
        if (c == 0 || (tt > 0 && c == id[tt - 1])) continue;
        s += charset_.at(c);
        kept_probs[tt] = pv[tt];
        ++cnt;
      }
      float sum = numpy_sum(kept_probs.data(), static_cast<int64_t>(T));  // py: .sum(1)
      texts[chunks[ci].boxes[i]] = s;
      // py: scores /= np.maximum(keep.sum(1), 1)  (float32 / int64 -> float64, stored float32)
      scores[chunks[ci].boxes[i]] = static_cast<float>(static_cast<double>(sum) / std::max(cnt, 1));
    }
  }
  t_post = ms_since(tq);
  res.t_rec_pre = t_pre;
  res.t_rec = t_inf;
  res.t_rec_post = t_post;
  for (size_t i = 0; i < n; ++i) {
    if (!(scores[i] > req.rec_min_score)) continue;
    res.boxes.push_back(res.det_boxes[i]);
    res.box_scores.push_back(box_scores[i]);
    res.texts.push_back(texts[i]);
    res.text_scores.push_back(scores[i]);
  }
  return res;
}

}  // namespace iv100
