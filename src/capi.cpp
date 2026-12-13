#include "capi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "clip.h"
#include "face.h"
#include "ocr.h"

namespace {
char* dup(const std::string& s, size_t* len) {
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  std::memcpy(p, s.data(), s.size());
  p[s.size()] = 0;
  if (len) *len = s.size();
  return p;
}
}  // namespace

IV100_API void* iv100_create(const char* models_dir, int precision, char* err, int err_len) {
  try {
    iv100::OcrOptions opt;
    opt.engine = 2;
    opt.fp16_det = precision >= 2;
    opt.fp16_rec = precision >= 1;
    return new iv100::Ocr(models_dir, opt);
  } catch (const std::exception& e) {
    if (err && err_len > 0) std::snprintf(err, err_len, "%s", e.what());
    return nullptr;
  }
}

IV100_API int iv100_run(void* handle, const uint8_t* data, size_t size, int max_resolution, float det_min_score,
                        float rec_min_score, char** out_json, size_t* out_len) {
  try {
    auto* ocr = static_cast<iv100::Ocr*>(handle);
    iv100::OcrResult r = ocr->run_encoded(data, size, {max_resolution, det_min_score, rec_min_score});
    // py: boxes[:, :, 0] /= img.width; boxes[:, :, 1] /= img.height  (float32 / int -> float32)
    nlohmann::json box = nlohmann::json::array();
    for (auto& q : r.boxes)
      for (int k = 0; k < 8; ++k) box.push_back(q[k] / static_cast<float>(k % 2 == 0 ? r.width : r.height));
    nlohmann::json j;
    j["ocr"] = {{"box", box}, {"boxScore", r.box_scores}, {"text", r.texts}, {"textScore", r.text_scores}};
    j["imageHeight"] = r.height;
    j["imageWidth"] = r.width;
    *out_json = dup(j.dump(), out_len);
    return 0;
  } catch (const iv100::NotHandled& e) {
    *out_json = dup(e.what(), out_len);
    return 1;
  } catch (const std::exception& e) {
    *out_json = dup(e.what(), out_len);
    return 2;
  }
}

IV100_API void iv100_free(char* p) { std::free(p); }
IV100_API void iv100_destroy(void* handle) { delete static_cast<iv100::Ocr*>(handle); }
IV100_API const char* iv100_solver(void) { return iv100::lapack_solver().c_str(); }

IV100_API void* iv100_clip_create(const char* models_dir, char* err, int err_len) {
  try {
    return new iv100::Clip(models_dir);
  } catch (const std::exception& e) {
    if (err && err_len > 0) std::snprintf(err, err_len, "%s", e.what());
    return nullptr;
  }
}

IV100_API int iv100_clip_run(void* handle, const uint8_t* data, size_t size, float* out, int* width, int* height, char* err,
                             int err_len) {
  try {
    return static_cast<iv100::Clip*>(handle)->run_encoded(data, size, out, nullptr, width, height) ? 0 : 1;
  } catch (const std::exception& e) {
    if (err && err_len > 0) std::snprintf(err, err_len, "%s", e.what());
    return 2;
  }
}

IV100_API void iv100_clip_destroy(void* handle) { delete static_cast<iv100::Clip*>(handle); }

IV100_API void* iv100_face_create(const char* models_dir, char* err, int err_len) {
  try {
    return new iv100::Face(models_dir);
  } catch (const std::exception& e) {
    if (err && err_len > 0) std::snprintf(err, err_len, "%s", e.what());
    return nullptr;
  }
}

IV100_API int iv100_face_run(void* handle, const uint8_t* data, size_t size, float min_score, int recognize, float** out, int* n, int* width,
                             int* height, char* err, int err_len) {
  try {
    *out = nullptr;
    *n = 0;
    std::vector<iv100::FaceResult> faces;
    if (!static_cast<iv100::Face*>(handle)->run_encoded(data, size, min_score, recognize != 0, faces, width, height)) return 1;
    if (faces.empty()) return 0;
    float* r = static_cast<float*>(std::calloc(faces.size() * IV100_FACE_RECORD, sizeof(float)));
    if (!r) throw std::bad_alloc();
    for (size_t i = 0; i < faces.size(); ++i) {
      float* p = r + i * IV100_FACE_RECORD;
      std::memcpy(p, faces[i].box, 4 * sizeof(float));
      p[4] = faces[i].score;
      std::memcpy(p + 5, faces[i].landmarks, 10 * sizeof(float));
      if (!faces[i].embedding.empty()) std::memcpy(p + 15, faces[i].embedding.data(), iv100::Face::kDim * sizeof(float));
    }
    *out = r;
    *n = static_cast<int>(faces.size());
    return 0;
  } catch (const std::exception& e) {
    if (err && err_len > 0) std::snprintf(err, err_len, "%s", e.what());
    return 2;
  }
}

IV100_API void iv100_face_destroy(void* handle) { delete static_cast<iv100::Face*>(handle); }

IV100_API void iv100_face_align(const uint8_t* rgb, int w, int h, const float* landmarks, uint8_t* crop, float* M) {
  if (M) iv100::Face::umeyama(landmarks, M);
  if (crop) iv100::Face::align(rgb, w, h, landmarks, crop);
}
