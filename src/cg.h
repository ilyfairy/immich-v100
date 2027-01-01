// Fused FP32 convolution / GEMM kernels (NVRTC): implicit-GEMM NHWC convolution or row-major matmul with
//  - prologue: optional per (image, input channel) scale applied while loading the input (SE "x * s" fused in)
//  - epilogue: the pointwise program that consumed the raw result (bias, activation, residual adds, ...)
//  - output written at a row stride / channel offset (so a producer can write straight into a concat slice)
// Every output element is one thread's sequential FMA chain over k = 0..K-1, so results do not depend on the tile
// configuration or on how many images share a launch: auto-tuning cannot change numbers.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include <string>

#include "kernels2.cuh"

namespace cg {

constexpr int kMaxSlots = 8;

// Host mirror of the kernel's parameter struct (same layout as in the generated source).
struct Params {
  const float* x = nullptr;   // NHWC input [Nb, H, W, C]; for a matmul: row-major [M, K] (C = K, H = W = KH = KW = 1)
  const float* w = nullptr;   // weights [N][K], K ordered (r, s, c) (KRSC)
  float* y = nullptr;         // output [M] rows of ldo floats, columns start at coff
  const float* xs = nullptr;  // prologue scale [Nb, C]
  const float* in[kMaxSlots] = {};
  int ld[kMaxSlots] = {};
  float c0[k2::kMaxInstr] = {}, c1[k2::kMaxInstr] = {};
  int M = 0, N = 0, K = 0;
  int C = 0, H = 1, W = 1, OH = 1, OW = 1, KH = 1, KW = 1, sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1;
  int ldo = 0, coff = 0;
  // tensor-core kernels (tc2): pre-split fp16 weights [N][Kp] (tc2_split_weights) and an overflow flag set when an
  // input exceeds the fp16 range. The kernel loads whole k tiles of B: every row must hold ceil(K / bk) * bk values
  // (tc2_split_weights pads Kp to a multiple of 32 with zeros).
  const void* wh = nullptr;
  int* flag = nullptr;
  int Kp = 0;
  // tc2 weight scaling (exact powers of two, keeps lo = w - hi out of the fp16 subnormal range): results are
  // multiplied by wun[n] (= 1 / weight scale of channel n) before the epilogue
  const float* wun = nullptr;
  // tc2 argmax mode (classifier GEMM + bias + softmax-argmax): per row and per warp column slice of WN columns,
  // (max of logit + cbias[n], first column reaching it, sum of exp(v - max)) at [part][row]
  const float* cbias = nullptr;
  float* pmax = nullptr;
  float* psum = nullptr;
  int* pidx = nullptr;
  const float* in2[kMaxSlots] = {};  // FULLS scale per slot
  // tc2 only: A row stride in floats (0: K) and a batch of independent GEMMs along gridDim.z, element offsets per
  // batch index for x (floats), wh (halves) and y (floats)
  int lda = 0, batch = 1;
  long long bsx = 0, bsw = 0, bsy = 0;
  // tc2 split-K (Tc2Config::ks > 1): partial sums [ks][M][N] written by the main kernel, reduced by tc2r
  float* part = nullptr;
};

enum Loader : int {
  kGemm = 0,    // A[m][k] = x[m * K + k]: 1x1 / stride 1 / no padding convolution, or a matmul (K % 8 == 0)
  kConv = 1,    // general implicit GEMM, C % 8 == 0 (an 8-wide k step never crosses a filter tap)
  kScalar = 2,  // general implicit GEMM, any C (element loads; the 3-channel stem)
  kGemmSplit = 3,  // tc2 only: as kGemm, but x holds pre-split [hi4 | lo4] fp16 units written by a split_out producer
};

// Slot access in the epilogue (output element [m, n], image = m / (OH * OW)).
// FULLS: FULL value times in2[slot][image * N + n] (an SE product computed on the fly, same single rounding)
// UP2: nearest 2x upsample of a [img, OH / 2, OW / 2, ld] map, element (img, oh / 2, ow / 2, n) (cg and tc2 kernels)
enum Access : uint8_t { ACC = 0, FULL = 1, CHAN = 2, NC = 3, SCALAR = 4, FULLS = 5, UP2 = 6 };

struct Epilogue {
  int nslot = 1;
  uint8_t mode[kMaxSlots] = {ACC};
  int ninstr = 0;
  k2::Instr ins[k2::kMaxInstr] = {};  // LOAD a = slot; constants come from Params::c0/c1 at the instruction index
  uint8_t result = 0;
  static Epilogue identity() {
    Epilogue e;
    e.ninstr = 1;
    e.ins[0] = {k2::LOAD, 0, 0, 0, 0.f, 0.f};
    return e;
  }
};

struct Config { int bm, bn; };
constexpr Config kConfigs[] = {{128, 128}, {128, 64}, {64, 128}, {64, 64}, {128, 32}, {32, 64}, {64, 32}};
constexpr int kNumConfigs = sizeof(kConfigs) / sizeof(kConfigs[0]);

// bake: write the epilogue constants into the source as literals (one kernel per distinct program) instead of
// reading them from Params
std::string source(const Config& c, Loader l, bool prologue, const Epilogue& e, bool bake = false);
CUfunction kernel(const Config& c, Loader l, bool prologue, const Epilogue& e, bool bake = false);
// Copies instruction constants of `e` into p.c0 / p.c1.
void set_constants(Params& p, const Epilogue& e);
void launch(CUfunction f, const Config& c, const Params& p, cudaStream_t s);
// The row tiles of a launch lie along gridDim.y (at most 65535 blocks): whether M rows fit with row tile bm.
inline bool fits_grid(int M, int bm) { return (static_cast<long long>(M) + bm - 1) / bm <= 65535; }
// Which loader a convolution can use (-1: none, e.g. C % 4 != 0 with vector loads, N % 4 != 0).
int pick_loader(const Params& p);

// Depthwise convolution (groups == C, one filter per channel), NHWC FP32, C % 4 == 0, symmetric or begin pads
// (ph, pw = top/left; the bottom/right just fall outside), no dilation; epilogue as above with image = n.
struct DwParams {
  const float* x = nullptr;
  const float* w = nullptr;  // [kh][kw][C]
  float* y = nullptr;
  const float* in[kMaxSlots] = {};
  int ld[kMaxSlots] = {};
  float c0[k2::kMaxInstr] = {}, c1[k2::kMaxInstr] = {};
  int N = 0, C = 0, H = 0, W = 0, OH = 0, OW = 0, ph = 0, pw = 0, ldo = 0, coff = 0;
};
struct DwConfig { int kh, kw, sh, sw, tw, bx, by, cg; };
DwConfig dw_config(int C, int OH, int kh, int kw, int sh, int sw);
size_t dw_smem(const DwConfig& c);
std::string dw_source(const DwConfig& c, const Epilogue& e);
CUfunction dw_kernel(const DwConfig& c, const Epilogue& e);
void dw_launch(CUfunction f, const DwConfig& c, const DwParams& p, cudaStream_t s);
void dw_set_constants(DwParams& p, const Epilogue& e);

// ---- FP32-accurate GEMM on tensor cores ("3xFP16", tc2): x = hi + lo with hi = fp16(x), lo = fp16(x - hi);
// A.B ~ Ah.Bh + Ah.Bl + Al.Bh (Al.Bl dropped). Every k16 step is computed by the tensor cores into a zeroed
// accumulator and added to the FP32 accumulator with round-to-nearest (Volta tensor cores truncate when they
// accumulate). Same loaders / prologue / epilogue as cg; results do not depend on tile configuration or batch.
// Raw mma.sync.m8n8k4 (HMMA.884): warp tiles up to 64 x 64, interleaved [hi4 | lo4] shared layout (one 16-byte
// load = hi + lo fragments), weights pre-split interleaved: p.wh = [N][Kp / 4][hi4 | lo4].
// Tc2Config: block tile bm x bn, warp tile wm x wn, bk = k per stage, minb = min blocks per SM;
// wm % 32 == 0, wn % 8 == 0, bk % 16 == 0. late (bk 32): the next stage's global loads are all issued at the start
// of a stage and stored to shared memory at its end (twice the latency covered, more live registers); same results
// prec (precision tier, set by the caller, not part of the tables): bit 0 = W16: B is weights rounded to fp16 only
// (p.wh = [N][Kp / 8][hi8], built by tc2_split_weights(.., hi_only)): two products per k4 (Ah.Bh + Al.Bh) and half the
// B traffic; bit 1 = DIRECT: the tensor cores accumulate straight into the FP32 accumulator (no zeroed per-k16
// temporary, no FADD; Volta truncates while accumulating, so the element error grows ~13x). Both change results;
// prec 0 is the FP32-accurate scheme above. Bit 2 (A16) is used only together with W16 and DIRECT in CLIP:
// a single FP16 per activation; B stored in K=32 tiles [Kp/32][N][32].
// ks (split-K, set by the caller): ks > 1 splits the k tiles into ks contiguous ranges along gridDim.z (batch 1 only);
// each writes its raw sums to p.part [ks][M][N] and tc2r adds them in split order, then applies the weight unscale
// and the epilogue. Changes the summation order (results differ from ks = 1 at FP32 rounding level).
constexpr int kPackedGemm = 7;  // W16 | DIRECT | A16
struct Tc2Config { int bm, bn, wm, wn, bk, minb, late = 0, prec = 0, ks = 1; };
constexpr Tc2Config kTc2Configs[] = {
    {128, 64, 64, 32, 16, 1}, {64, 128, 32, 64, 16, 1}, {128, 128, 64, 32, 16, 1}, {256, 64, 64, 32, 16, 1},
    {64, 64, 32, 32, 16, 1},  {128, 32, 32, 32, 16, 1}, {64, 32, 32, 32, 16, 1},   {32, 64, 32, 32, 16, 1},
    {128, 64, 64, 32, 32, 1}, {64, 64, 64, 32, 16, 1},  {128, 128, 32, 64, 16, 1}, {64, 64, 32, 64, 16, 1},
    // k32 stages (half the barriers; the next stage is prefetched in two k16 phases), 3 blocks per SM
    {64, 64, 32, 32, 32, 3},  {64, 32, 32, 32, 32, 1},  {32, 64, 32, 32, 32, 1},   {128, 32, 32, 32, 32, 2},
    // the same k32 configurations with late stores
    {64, 64, 32, 32, 32, 3, 1}, {64, 64, 32, 32, 32, 2, 1}, {128, 64, 64, 32, 32, 1, 1}, {64, 32, 32, 32, 32, 1, 1},
    {32, 64, 32, 32, 32, 1, 1}, {128, 32, 32, 32, 32, 2, 1}};
constexpr int kNumTc2Configs = sizeof(kTc2Configs) / sizeof(kTc2Configs[0]);
// candidates for the reduced-precision tiers (prec != 0): fewer registers per product (DIRECT) and half the B shared
// memory (W16) make 64-row warp tiles and more blocks per SM possible
constexpr Tc2Config kTc2PConfigs[] = {
    {64, 64, 32, 32, 32, 3, 1},   {64, 64, 32, 32, 32, 4, 1},   {128, 64, 64, 32, 32, 2, 1},  {128, 64, 64, 32, 16, 3},
    {128, 64, 64, 32, 16, 2},     {128, 128, 64, 32, 32, 1, 1}, {128, 128, 64, 32, 16, 2},    {256, 64, 64, 32, 32, 1, 1},
    {64, 64, 64, 32, 32, 4, 1},   {64, 64, 64, 32, 16, 6},      {128, 64, 64, 64, 32, 2, 1},  {128, 128, 64, 64, 32, 1, 1},
    {64, 128, 32, 64, 32, 2, 1},  {128, 32, 64, 32, 32, 4, 1},  {64, 32, 32, 32, 32, 2, 1},   {32, 64, 32, 32, 32, 2, 1},
    {128, 32, 32, 32, 32, 2, 1},  {64, 64, 32, 32, 16, 3}, {64, 128, 64, 32, 32, 3, 1}};
constexpr int kNumTc2PConfigs = sizeof(kTc2PConfigs) / sizeof(kTc2PConfigs[0]);

// Packed SigLIP GEMMs with 729 patch tokens on Volta. A wide tile reuses more operands across
// concurrent streams. Smaller tiles leave fewer SMs idle at the end of a single image.
constexpr Tc2Config kClipWide{128, 128, 128, 32, 32, 1, 1};
constexpr Tc2Config kClipNarrow{128, 96, 128, 24, 32, 1, 1};
constexpr Tc2Config kClipQuery{192, 96, 96, 24, 32, 1, 1};
constexpr Tc2Config kClipParallel{96, 144, 96, 24, 32, 1, 1};
constexpr Tc2Config kClipExpand{96, 128, 96, 32, 32, 1, 1};
constexpr Tc2Config kClipReduce{64, 96, 64, 24, 32, 1, 1};
// Loader usable by the tc2 kernel (-1: none): C % 4 == 0 for the vector loaders.
int tc_pick_loader(const Params& p);
// split_out: the output is written as [hi4 | lo4] fp16 units (the A operand of a kGemmSplit consumer, same values
// and range check as that consumer's own split) instead of float4. In kPackedGemm both sides use contiguous FP16.
std::string tc2_source(const Tc2Config& c, Loader l, bool prologue, const Epilogue& e, bool argmax = false, bool split_out = false);
CUfunction tc2_kernel(const Tc2Config& c, Loader l, bool prologue, const Epilogue& e, bool argmax = false, bool split_out = false);
// parts of the argmax mode for n columns: ceil(n / bn) * (bn / wn)
inline int tc2_argmax_parts(const Tc2Config& c, int n) { return (n + c.bn - 1) / c.bn * (c.bn / c.wn); }
void tc2_launch(CUfunction f, const Tc2Config& c, const Params& p, cudaStream_t s);
size_t tc2_smem(const Tc2Config& c);
// split-K reduction + epilogue for a tc2 launch with ks > 1 (same epilogue / split_out as that launch)
CUfunction tc2r_kernel(int ks, const Epilogue& e, bool split_out);
void tc2r_launch(CUfunction f, const Params& p, cudaStream_t s);
// scale_exp >= 0: every output channel n is multiplied by 2^e_n so that its max |w| lands in [2^(scale_exp-1),
// 2^scale_exp); *unscale (device, [N]) receives 2^-e_n. scale_exp < 0: no scaling, *unscale untouched.
// kn: w_dev is [K][N] (matmul weights) instead of [N][K]
// hi_only: fp16(w) alone as [N][Kp / 8][hi8] (the B operand of the W16 tier) instead of [N][Kp / 4][hi4 | lo4]
// tiled: store hi_only weights in kPackedGemm order.
void tc2_split_weights(const float* w_dev, int N, int K, void** interleaved, int* Kp, int scale_exp = -1, float** unscale = nullptr, bool kn = false,
                       bool hi_only = false, bool tiled = false);

}  // namespace cg
