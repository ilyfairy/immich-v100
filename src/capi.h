// C API of the immich_v100 shared library: Immich-compatible OCR (PP-OCRv6 medium), CLIP visual embeddings
// (nllb-clip-large-siglip__v1) and facial recognition (antelopev2) on the GPU.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define IV100_API extern "C" __declspec(dllexport)
#else
#define IV100_API extern "C"
#endif

// precision: 0 = exact (FP32 detection + FP32 recognition), 1 = balanced (FP32 detection + FP16 recognition),
//            2 = fast (FP16 both). Returns NULL on failure (message in err).
IV100_API void* iv100_create(const char* models_dir, int precision, char* err, int err_len);
// Runs OCR on encoded image bytes. Writes a malloc'ed UTF-8 JSON string in Immich ML's /predict format:
//   {"ocr": {"box": [...], "boxScore": [...], "text": [...], "textScore": [...]}, "imageHeight": h, "imageWidth": w}
// Returns 0 on success, 1 if the image is not handled here (a JPEG or PNG Pillow decodes differently or not at all:
// let Immich ML do it), 2 on error; for 1 and 2 *out_json holds the message. Free with iv100_free.
IV100_API int iv100_run(void* handle, const uint8_t* data, size_t size, int max_resolution, float det_min_score,
                        float rec_min_score, char** out_json, size_t* out_len);
// The *_rgb variants accept color-managed, interleaved RGB8 in sRGB, no row padding.
// size must equal width * height * 3. Same outputs and ownership as the encoded interfaces.
IV100_API int iv100_run_rgb(void* handle, const uint8_t* rgb, size_t size, int width, int height, int max_resolution,
                            float det_min_score, float rec_min_score, char** out_json, size_t* out_len);
IV100_API void iv100_free(char* p);
IV100_API void iv100_destroy(void* handle);
// Which solver computes the crop perspective coefficients: the path of numpy's OpenBLAS (bit-exact with Immich)
// or "built-in LU". Static string, valid for the process lifetime.
IV100_API const char* iv100_solver(void);

// ---- CLIP visual encoder (models/clipv.*, tools/export_clip.py) ----
IV100_API void* iv100_clip_create(const char* models_dir, char* err, int err_len);
// Same ABI for run/destroy; parallel selects the plan for concurrent GPU streams.
IV100_API void* iv100_clip_create_ex(const char* models_dir, int parallel, char* err, int err_len);
// Encoded image bytes -> out[1152] (L2-normalised, as Immich's clip visual embedding) and the image size.
// Returns 0 on success, 1 if the input is not handled here (neither a YCbCr / grayscale / RGB JPEG nor a PNG
// pil::decode_png takes: let Immich ML do it), 2 on error (message in err). One call at a time per handle.
IV100_API int iv100_clip_run(void* handle, const uint8_t* data, size_t size, float* out, int* width, int* height, char* err,
                             int err_len);
IV100_API int iv100_clip_run_rgb(void* handle, const uint8_t* rgb, size_t size, int width, int height, float* out, char* err, int err_len);
IV100_API void iv100_clip_destroy(void* handle);

// ---- facial recognition (antelopev2: models/facedet.*, models/facerec.*, tools/export_face.py) ----
#define IV100_FACE_RECORD 527  // floats per face: box x1 y1 x2 y2 (rounded as Immich), score, 5 x (x, y) landmarks, 512 embedding
IV100_API void* iv100_face_create(const char* models_dir, char* err, int err_len);
// Encoded image bytes -> *n faces (detection score >= min_score, after NMS, Immich's order) as a malloc'ed array of
// n * IV100_FACE_RECORD floats (free with iv100_free; NULL when n == 0); embeddings are zero when recognize == 0.
// Returns 0 on success, 1 if the input is not handled here (neither a YCbCr / grayscale / RGB JPEG nor a PNG
// pil::decode_png takes: let Immich ML do it), 2 on error (message in err). One call at a time per handle.
IV100_API int iv100_face_run(void* handle, const uint8_t* data, size_t size, float min_score, int recognize, float** out, int* n, int* width,
                             int* height, char* err, int err_len);
IV100_API int iv100_face_run_rgb(void* handle, const uint8_t* rgb, size_t size, int width, int height, float min_score, int recognize,
                                 float** out, int* n, char* err, int err_len);
IV100_API void iv100_face_destroy(void* handle);
// Immich's face alignment alone, for checks: packed RGB [h][w][3] and 5 landmarks -> crop [112][112][3] and the
// 2 x 3 similarity M (float32)
IV100_API void iv100_face_align(const uint8_t* rgb, int w, int h, const float* landmarks, uint8_t* crop, float* M);
