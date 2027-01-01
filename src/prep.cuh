// GPU pre- and post-processing for the OCR, CLIP and face pipelines (bit-exact with the Pillow / OpenCV code they
// replace).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace prep {

// Decode the padded Y, Cb, Cr strips from pil::decode_jpeg into packed RGB.
void jpeg420_rgb(const uint8_t* src, uint8_t* rgb, int w, int h, int pitch, cudaStream_t stream);

// One pass of Pillow's 8bpc LANCZOS resampling (fixed point, 22 fractional bits) on packed RGB.
// Horizontal: out[y][xx] from in[y + row_offset][...] for y < rows.  Vertical: out[yy][x] over all columns.
void lanczos_h(const uint8_t* in, int in_w, uint8_t* out, int out_w, int rows, int row_offset, int ksize, const int* bounds,
               const int32_t* kk, cudaStream_t s);
void lanczos_v(const uint8_t* in, int w, uint8_t* out, int out_h, int ksize, const int* bounds, const int32_t* kk, cudaStream_t s);
// Detection input: canvas [H][W][3] NHWC (BGR channel order), content [ch][cw] = rgb * float32(1/127.5) - 1, rest -1.
void det_canvas(const uint8_t* rgb, int ch, int cw, void* canvas, bool half, int H, int W, cudaStream_t s);

// ---- recognition crops (TextRecognizer: PIL perspective BICUBIC crop -> rotate 90 if upright -> cv2.resize
// INTER_LINEAR to (rw, 48) -> BGR, * float32(1/127.5) - 1 into the padded batch tensor) ----
struct CropBox {
  double a[8];           // PIL perspective coefficients (output pixel -> source position)
  int cw, ch;            // crop size (the perspective output)
  int upright;           // rotate the crop by 90 degrees (counter-clockwise) before resizing
  int rw;                // resized width (height 48)
  int area2;             // OpenCV's INTER_AREA fast path (exact 2x2 downscale)
  int tab;               // offset (ints) of this box's tables: xofs[rw], xa0[rw], xa1[rw], yofs[48], yb0[48], yb1[48]
  int bw;                // padded batch width
  long long crop_off;    // byte offset of the crop in the crop scratch
  long long out_off;     // float offset of this line's [3][48][bw] block in the batch tensors
  long long pix0, opix0; // prefix sums of crop pixels / resized pixels over the boxes before this one
};
// OpenCV 4.x resize (8U, INTER_LINEAR) coefficient tables and path for one crop (exact host replica).
void resize_tables(int src_w, int src_h, int dst_w, int dst_h, int* area2, int* tab);  // tab: 3*dst_w + 3*dst_h ints
// All boxes at once: crops[] <- perspective crops, then out[] <- resized + normalized lines (padding untouched).
void perspective_crops(const uint8_t* rgb, int w, int h, const CropBox* boxes, int n, long long total_pix, uint8_t* crops, cudaStream_t s);
void fill_canvas(float* dst, size_t count, float value, cudaStream_t s);
void resize_crops(const uint8_t* crops, const CropBox* boxes, const int* tabs, int n, long long total_opix, float* out, cudaStream_t s);

// CLIP input (OpenClipVisualEncoder.transform with mean = std = 0.5): out[i] = float32(rgb[i]) / 255 * 2 - 1, each
// step rounded in float32 like numpy; packed RGB [h][w][3] is already the engine's NHWC input layout.
void clip_normalize(const uint8_t* rgb, float* out, int n, cudaStream_t s);

// DB post-processing mask: m[y][x] = 1 if any of p[y-1..y][x-1..x] > th (in range), i.e. cv::dilate of (p > th)
// with a 2x2 kernel (anchor (1, 1), constant border), over the top-left cw x ch region of p (row stride ldp)
void db_mask(const float* p, int ldp, int cw, int ch, float th, uint8_t* m, cudaStream_t s);

// ---- recognition padding skip (see narrow_width in ocr.cpp)
// Narrowed batch input: line b of fp32 NCHW rows [3][H][src_w[b]] at base + src_off[b] (floats), its first Wc columns
// -> y [B, H, Wc, C] NHWC (the engine input layout)
void gather_nchw_rows_nhwc(const float* base, const long long* src_off, const int* src_w, int B, int C, int H, int Wc, float* y, cudaStream_t s);
// Narrowed fp32 NHWC x [B, H, wc, C] (stride st) -> every line's virtual full-width [H, wv_b, C] at dst + dst_off[b]
// (prm[2b] = S, prm[2b + 1] = Wv in input pixels; virtual column x <- narrowed column x < S / st ? x :
// max(S / st, x - (Wv - Wc) / st), as in k2::reduce_mean_hw_nhwc_map; C % 4 == 0)
void expand_cols_nhwc(const float* x, int B, int H, int wc, int C, int st, const int* prm, int max_wv, float* dst, const long long* dst_off,
                      cudaStream_t s);

// Face detector input: transforms.letterbox + FaceDetector._predict's normalize(canvas, 127.5, 128) in one pass: cv2.resize (INTER_LINEAR, tables from resize_tables(w, h, nw,
// nh)) of the packed RGB image into the top-left nw x nh of a zero size x size canvas, written as the normalized NHWC
// float detector input (x * (1 / 128) - 127.5 / 128, each step rounded in float32 like numpy).
void face_letterbox(const uint8_t* rgb, int w, int h, int nw, int nh, const int* tab, int area2, int size, float* out, cudaStream_t s);
// Detection candidates of the merged SCRFD heads (head[l]: [fs_l * fs_l][32] floats per stride 8 / 16 / 32, channels
// score logit x 2 anchors, box x 2 x 4, landmarks x 2 x 10): every anchor whose logit is >= lth gets a record of 16
// floats [anchor id (int bits), logit, box 4, landmarks 10] at out[1 + 16 * slot], slot from an atomic counter in
// out[0] (as int; zero it before). Anchor id = stride offset + cell * 2 + anchor. Record order is arbitrary.
void face_candidates(const float* head8, const float* head16, const float* head32, int size, float lth, float* out, int cap, cudaStream_t s);

}  // namespace prep
