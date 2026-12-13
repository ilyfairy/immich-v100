// Generic FP32 kernels for engine v1a (correctness baseline; NCHW, up to 6-D, numpy broadcasting).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace k {

constexpr int kMaxDims = 6;

struct Dims {
  int n = 0;
  int64_t shape[kMaxDims] = {};
  int64_t sa[kMaxDims] = {};  // strides of operand a (0 = broadcast)
  int64_t sb[kMaxDims] = {};  // strides of operand b / destination
};

enum class Unary : int { Relu, Sigmoid, Erf, Sqrt };
enum class Binary : int { Add, Sub, Mul, Div, Pow };

// out[i] = src[off_src + idx * d.sa] written to dst[off_dst + idx * d.sb], idx over d.shape
void strided_copy(const float* src, float* dst, const Dims& d, int64_t off_src, int64_t off_dst, cudaStream_t s);
// out (contiguous, shape d.shape) = a[idx * d.sa] op b[idx * d.sb]
void binary(Binary op, const float* a, const float* b, float* out, const Dims& d, cudaStream_t s);
void unary(Unary op, const float* x, float* y, int64_t n, cudaStream_t s);
void hard_sigmoid(const float* x, float* y, int64_t n, float alpha, float beta, cudaStream_t s);
// mean over the trailing `inner` elements of each of `outer` rows
void reduce_mean_trailing(const float* x, float* y, int64_t outer, int64_t inner, cudaStream_t s);
// softmax over the last dimension (rows of length `inner`)
void softmax_last(const float* x, float* y, int64_t outer, int64_t inner, cudaStream_t s);
// 2-D pooling on NCHW, explicit begin/end padding; max pads with -inf, avg excludes padding when !count_pad
void pool2d(bool is_max, const float* x, float* y, int N, int C, int H, int W, int OH, int OW, int kh, int kw, int sh,
            int sw, int ph, int pw, bool count_pad, cudaStream_t s);
// nearest resize, asymmetric coordinates, floor rounding (ONNX Resize mode=nearest)
void resize_nearest(const float* x, float* y, int NC, int H, int W, int OH, int OW, float scale_h, float scale_w,
                    cudaStream_t s);
// y[n,c,h,w] += bias[c]
void add_bias_nchw(float* y, const float* bias, int N, int C, int64_t HW, cudaStream_t s);

// per row of `cols`: index of the first maximum and its value (numpy argmax semantics)
void argmax_rows(const float* x, int64_t rows, int64_t cols, int* idx, float* val, cudaStream_t s);

}  // namespace k
