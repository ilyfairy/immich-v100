// Engine v2 kernels: FP16/FP32 storage, FP32 math, NHWC-aware.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace k2 {

constexpr int kMaxDims = 6;
constexpr int kMaxIn = 8;
constexpr int kMaxInstr = 24;
constexpr int kMaxReg = 16;

enum Op : uint8_t { LOAD, CONST, ADD, SUB, MUL, DIV, POW, RELU, SIGMOID, ERF, SQRT, HSIG };

struct Instr {
  uint8_t op, dst, a, b;  // registers (LOAD: a = input slot)
  float c0, c1;           // CONST value / HardSigmoid alpha, beta
};

// Fused pointwise program: iterates over `shape` (output physical order), every input has its own strides.
// Input access modes (decided at plan time) of fast programs, which are compiled per program (jit.h); the others run
// on the interpreting kernel below with per-dimension strides.
enum Access : uint8_t { FULL, CHAN, NC, SCALAR };

struct Pointwise {
  uint8_t mode[kMaxIn] = {};  // Access per input
  int inner = 1;               // innermost (channel) extent for CHAN / NC
  int64_t plane = 1;           // elements per sample (for NC)
  bool fast = false;           // every input FULL/CHAN/NC/SCALAR, output contiguous, n < 2^31
  int ndims = 0;
  int64_t shape[kMaxDims] = {};
  int64_t ostride[kMaxDims] = {};
  int nin = 0;
  const void* in[kMaxIn] = {};
  bool in_half[kMaxIn] = {};
  int64_t istride[kMaxIn][kMaxDims] = {};
  void* out = nullptr;
  bool out_half = true;
  int ninstr = 0;
  Instr ins[kMaxInstr] = {};
  uint8_t result = 0;
};

void pointwise(const Pointwise& p, cudaStream_t s);  // programs that are not `fast`

struct Copy {
  int ndims = 0;
  int64_t shape[kMaxDims] = {};
  int64_t ss[kMaxDims] = {}, ds[kMaxDims] = {};
};
// dst[off_d + idx * ds] = src[off_s + idx * ss] (element type by `half`)
void strided_copy(const void* src, void* dst, const Copy& c, int64_t off_s, int64_t off_d, bool half, cudaStream_t s);

// NHWC channel concat piece: copy x [rows, cin] into y [rows, cout] at channel offset c0
void concat_channels(const void* x, void* y, int64_t rows, int cin, int cout, int c0, bool half, cudaStream_t s);
// NHWC depthwise convolution (groups == C, multiplier 1; fp16 or fp32 by `half`), symmetric pads, fp32 accumulation,
// no bias. Returns false (nothing launched) if the input tile does not fit in shared memory; the engine checks the
// same limit before it picks this kernel over cuDNN.
bool depthwise_nhwc(const void* x, const void* w_krsc, void* y, bool half, int N, int C, int H, int W, int OH, int OW, int kh, int kw,
                    int sh, int sw, int ph, int pw, cudaStream_t s);
// host fp32 NCHW staging -> fp16 NHWC
void nchw_f32_to_nhwc(const float* x, void* y, bool half, int N, int C, int H, int W, cudaStream_t s);
// row-wise LayerNorm over the last dim (eps, gamma/beta fp32), storage half or float
void layernorm(const void* x, void* y, bool half, int64_t rows, int cols, float eps, const float* gamma, const float* beta, cudaStream_t s);
// fp32 layernorm writing [hi4 | lo4] fp16 units (cols % 4 == 0) for a cg::kGemmSplit consumer; *flag = 1 on fp16 overflow
void layernorm_split(const float* x, void* y, int64_t rows, int cols, float eps, const float* gamma, const float* beta, int* flag, cudaStream_t s, bool packed);
// per row: argmax (first max) of x and its softmax probability 1/sum(exp(x - max)); replaces softmax + argmax
void softmax_argmax(const void* x, bool half, int64_t rows, int64_t cols, int* idx, float* prob, cudaStream_t s);
// merge of per-slice partials [part][row] (max, sum of exp(v - max), first argmax) in column order: the same
// (first argmax, 1 / sum exp(v - max)) as softmax_argmax over the whole row
void argmax_merge(const float* pmax, const float* psum, const int* pidx, int rows, int parts, int* idx, float* prob, cudaStream_t s);
// softmax over the last dim
void softmax_last(const void* x, void* y, bool half, int64_t rows, int64_t cols, cudaStream_t s);
// ---- self-attention on the tc2 GEMM (qkv [T, 3 * H * D], q | k | v head-major) ----
// flag (device int, may be null): set to 1 when a value does not fit the fp16 split - q or k * scale (attn_split_k),
// v (attn_split_vt) - so the caller can recompute in FP32
// B operand of S = Q K^T: ks[h][key][kp / 4][hi4 | lo4] = split(k * scale), dims >= D zero (kp % 16 == 0)
void attn_split_k(const float* qkv, void* ks, int T, int H, int D, int kp, float scale, int* flag, cudaStream_t s);
// B operand of O = P V: vt[h][d][tp / 4][hi4 | lo4] = split(v[key][d]), keys >= T zero (tp % 16 == 0)
void attn_split_vt(const float* qkv, void* vt, int T, int H, int D, int tp, int* flag, cudaStream_t s);
// rows of S [rows][ld] (T valid columns) -> softmax written in place as [hi4 | lo4] units over ld columns (pad = 0)
void softmax_split(float* s_rows, int64_t rows, int T, int ld, cudaStream_t s);
// mean over trailing `inner` elements per row
void reduce_mean_trailing(const void* x, void* y, bool half, int64_t outer, int64_t inner, cudaStream_t s);
// NHWC spatial mean: x [N, HW, C] -> y [N, C]; deterministic (fixed summation order), scratch holds
// reduce_hw_scratch_floats(N, HW, C) floats
size_t reduce_hw_scratch_floats(int N, int64_t HW, int C);
void reduce_mean_hw_nhwc(const void* x, void* y, bool half, float* scratch, int N, int64_t HW, int C, cudaStream_t s);
// ---- recognition padding skip (rows are zero beyond their content; only the first Wc input columns are computed)
// Per image n, prm[2n] = S and prm[2n + 1] = Wv in input pixels: the virtual full-width tensor at a layer of
// horizontal stride st (input pixels per column) has wv = Wv / st columns, and its column x is the narrowed column
// x for x < S / st, else max(S / st, x - (wv - wc)) (constant columns in between). Spatial mean of fp32 x [N, H, wc, C]
// over the virtual [H, wv] in exactly the order of reduce_mean_hw_nhwc on the full-width tensor; scratch holds
// N * C * max_chunks floats, max_chunks = ceil(H * max_wv / 256).
void reduce_mean_hw_nhwc_map(const float* x, float* y, float* scratch, int N, int H, int wc, int C, int st, const int* prm, int max_chunks,
                             cudaStream_t s);
// NHWC pooling (explicit begin pads; max pads with -inf, avg excludes padding when !count_pad)
// ldo: output pixel stride in elements (0 = C; a channel slice of a wider NHWC tensor otherwise, y pointing at its
// first channel). fp32 with C, ldo multiples of 4 runs a float4 kernel (same per-element arithmetic).
void pool2d_nhwc(bool is_max, const void* x, void* y, bool half, int N, int C, int H, int W, int OH, int OW, int kh, int kw,
                 int sh, int sw, int ph, int pw, bool count_pad, cudaStream_t s, int ldo = 0);
// NHWC nearest resize (asymmetric, floor)
void resize_nearest_nhwc(const void* x, void* y, bool half, int N, int C, int H, int W, int OH, int OW, float sh, float sw,
                         cudaStream_t s, int ldo = 0);
// DB head: y = sigmoid(convT2(relu(convT1(x) + b0)) + b2) with convT1 64->64 and convT2 64->1, both kernel 2 stride 2
// (weights [Cin][2][2][Cout] fp32); x NHWC [N, H, W, 64], y [N, 4H, 4W]. The 64-channel 2x map stays on chip.
void db_head(const float* x, const float* w0, const float* b0, const float* w2, float b2, float* y, int N, int H, int W,
             cudaStream_t s);
// NHWC zero padding: y [N, H+pt+pb, W+pl+pr, C] from x [N, H, W, C]
void pad_nhwc(const void* x, void* y, bool half, int N, int C, int H, int W, int pt, int pl, int OH, int OW, cudaStream_t s);

}  // namespace k2
