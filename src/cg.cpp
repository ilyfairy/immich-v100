#include "cg.h"

#include <cuda_fp16.h>

#include <vector>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

#include "jit.h"

namespace cg {
namespace {

#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); throw std::runtime_error(std::string("CUDA driver ") + #x + ": " + (m_ ? m_ : "?")); } } while (0)

// Kernel body; BM, BN, LOADER, PROLOGUE, EPI_PRE, EPI_ROW, EPI_ARGS(e) and epi() are defined in front of it.
// Thread tile 8x8 as 2x2 blocks of 4x4 (rows ty*4 + {0..3} and BM/2 + ty*4 + {0..3}, same for columns) so the
// shared-memory fragment reads are float4 broadcasts; k tile 8, double-buffered shared memory, global loads for
// tile k+1 issued before the FMAs of tile k.
const char* kBody = R"CG(
#define TX (BN / 8)
#define TY (BM / 8)
#define NT (TX * TY)
#define AS ((BM * 2) / NT)
#define BS ((BN * 2) / NT)
#define EA (512 / BN)
#define EB (512 / BM)

__device__ __forceinline__ float comp(const float4& v, int e) { return e == 0 ? v.x : e == 1 ? v.y : e == 2 ? v.z : v.w; }

extern "C" __global__ void __launch_bounds__(NT, NT >= 256 ? 2 : 1) cg(const Params p) {
  __shared__ __align__(16) float As[2][8][BM + 4];
  __shared__ __align__(16) float Bs[2][8][BN + 4];
  const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int nk = (p.K + 7) >> 3;
  const int OHW = p.OH * p.OW;

#if LOADER == 2
  float ea[EA], eb[EB];
  auto loadA = [&](int kt) {
#pragma unroll
    for (int i = 0; i < EA; ++i) {
      const int e = tid + i * NT, row = e % BM, kl = e / BM, m = m0 + row, kk = kt * 8 + kl;
      float v = 0.f;
      if (m < p.M && kk < p.K) {
        const int r = kk / (p.KW * p.C), rem = kk - r * p.KW * p.C, s = rem / p.C, c = rem - s * p.C;
        const int img = m / OHW, q = m - img * OHW, oh = q / p.OW, ow = q - oh * p.OW;
        const int ih = oh * p.sh - p.ph + r * p.dh, iw = ow * p.sw - p.pw + s * p.dw;
        if ((unsigned)ih < (unsigned)p.H && (unsigned)iw < (unsigned)p.W) {
          v = __ldg(p.x + (((long long)img * p.H + ih) * p.W + iw) * p.C + c);
#if PROLOGUE
          v *= __ldg(p.xs + (long long)img * p.C + c);
#endif
        }
      }
      ea[i] = v;
    }
  };
  auto loadB = [&](int kt) {
#pragma unroll
    for (int j = 0; j < EB; ++j) {
      const int e = tid + j * NT, nl = e >> 3, kl = e & 7, n = n0 + nl, kk = kt * 8 + kl;
      eb[j] = (n < p.N && kk < p.K) ? __ldg(p.w + (long long)n * p.K + kk) : 0.f;
    }
  };
  auto storeA = [&](int b) {
#pragma unroll
    for (int i = 0; i < EA; ++i) { const int e = tid + i * NT; As[b][e / BM][e % BM] = ea[i]; }
  };
  auto storeB = [&](int b) {
#pragma unroll
    for (int j = 0; j < EB; ++j) { const int e = tid + j * NT; Bs[b][e & 7][e >> 3] = eb[j]; }
  };
#else
  // Rows past M and columns past N are clamped to the last valid one: they load real data, and their results are
  // never stored. K % 8 == 0 for these loaders, so there is no k tail.
  float4 ra[AS], rb[BS];
  int a_st[AS], b_st[BS];  // shared-memory store offsets (k-half row, column)
#if PROLOGUE
  int a_img[AS];
#endif
#if LOADER == 0
  const float* a_ptr[AS];
#else
  int a_ih0[AS], a_iw0[AS];
  const float* a_ptr[AS];  // image base
  int kr = 0, ks = 0, kc = 0;  // filter tap and channel of the next k tile to load
#endif
#pragma unroll
  for (int i = 0; i < AS; ++i) {
    const int e = tid + i * NT;
    a_st[i] = (e & 1) * 4 * (BM + 4) + (e >> 1);
    const int m = min(m0 + (e >> 1), p.M - 1), img = m / OHW;
#if PROLOGUE
    a_img[i] = img;
#endif
#if LOADER == 0
    a_ptr[i] = p.x + (long long)m * p.K + (e & 1) * 4;
#else
    const int q = m - img * OHW, oh = q / p.OW, ow = q - oh * p.OW;
    a_ih0[i] = oh * p.sh - p.ph;
    a_iw0[i] = ow * p.sw - p.pw;
    a_ptr[i] = p.x + (long long)img * p.H * p.W * p.C + (e & 1) * 4;
#endif
  }
  const float* b_ptr[BS];
#pragma unroll
  for (int j = 0; j < BS; ++j) {
    const int e = tid + j * NT;
    b_st[j] = (e & 1) * 4 * (BN + 4) + (e >> 1);
    b_ptr[j] = p.w + (long long)min(n0 + (e >> 1), p.N - 1) * p.K + (e & 1) * 4;
  }
  auto loadA = [&](int kt) {
#pragma unroll
    for (int i = 0; i < AS; ++i) {
#if LOADER == 0
      float4 v = __ldg(reinterpret_cast<const float4*>(a_ptr[i] + kt * 8));
#if PROLOGUE
      const int c = kt * 8 + (((tid + i * NT) & 1) * 4);
#endif
      {
#else
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      const int ih = a_ih0[i] + kr * p.dh, iw = a_iw0[i] + ks * p.dw;
#if PROLOGUE
      const int c = kc + (((tid + i * NT) & 1) * 4);
#endif
      if ((unsigned)ih < (unsigned)p.H && (unsigned)iw < (unsigned)p.W) {
        v = __ldg(reinterpret_cast<const float4*>(a_ptr[i] + ((long long)ih * p.W + iw) * p.C + kc));
#endif
#if PROLOGUE
        const float4 sc = __ldg(reinterpret_cast<const float4*>(p.xs + (long long)a_img[i] * p.C + c));
        v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
#endif
      }
      ra[i] = v;
    }
#if LOADER == 1
    kc += 8;
    if (kc == p.C) { kc = 0; if (++ks == p.KW) { ks = 0; ++kr; } }
#endif
  };
  auto loadB = [&](int kt) {
#pragma unroll
    for (int j = 0; j < BS; ++j) rb[j] = __ldg(reinterpret_cast<const float4*>(b_ptr[j] + kt * 8));
  };
  auto storeA = [&](int b) {
#pragma unroll
    for (int i = 0; i < AS; ++i) {
      float* d = &As[b][0][0] + a_st[i];
      d[0] = ra[i].x; d[BM + 4] = ra[i].y; d[2 * (BM + 4)] = ra[i].z; d[3 * (BM + 4)] = ra[i].w;
    }
  };
  auto storeB = [&](int b) {
#pragma unroll
    for (int j = 0; j < BS; ++j) {
      float* d = &Bs[b][0][0] + b_st[j];
      d[0] = rb[j].x; d[BN + 4] = rb[j].y; d[2 * (BN + 4)] = rb[j].z; d[3 * (BN + 4)] = rb[j].w;
    }
  };
#endif

  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

  loadA(0);
  loadB(0);
  storeA(0);
  storeB(0);
  __syncthreads();
  // fragments double-buffered in registers: the fragment of step k+1 is read while step k's FMAs run; at the last
  // step the prefetched global tile is stored to the other buffer and the barrier sits before the FMAs of step 7,
  // which then hide the latency of the next tile's first fragment
  float4 fa[2][2], fb[2][2];
  fa[0][0] = *reinterpret_cast<const float4*>(&As[0][0][ty * 4]);
  fa[0][1] = *reinterpret_cast<const float4*>(&As[0][0][BM / 2 + ty * 4]);
  fb[0][0] = *reinterpret_cast<const float4*>(&Bs[0][0][tx * 4]);
  fb[0][1] = *reinterpret_cast<const float4*>(&Bs[0][0][BN / 2 + tx * 4]);
  for (int kt = 0; kt < nk; ++kt) {
    const int cur = kt & 1;
    const bool more = kt + 1 < nk;
    if (more) { loadA(kt + 1); loadB(kt + 1); }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int nb = (k + 1) & 1;
      if (k < 7) {
        fa[nb][0] = *reinterpret_cast<const float4*>(&As[cur][k + 1][ty * 4]);
        fa[nb][1] = *reinterpret_cast<const float4*>(&As[cur][k + 1][BM / 2 + ty * 4]);
        fb[nb][0] = *reinterpret_cast<const float4*>(&Bs[cur][k + 1][tx * 4]);
        fb[nb][1] = *reinterpret_cast<const float4*>(&Bs[cur][k + 1][BN / 2 + tx * 4]);
      } else if (more) {
        storeA(cur ^ 1);
        storeB(cur ^ 1);
        __syncthreads();
        fa[nb][0] = *reinterpret_cast<const float4*>(&As[cur ^ 1][0][ty * 4]);
        fa[nb][1] = *reinterpret_cast<const float4*>(&As[cur ^ 1][0][BM / 2 + ty * 4]);
        fb[nb][0] = *reinterpret_cast<const float4*>(&Bs[cur ^ 1][0][tx * 4]);
        fb[nb][1] = *reinterpret_cast<const float4*>(&Bs[cur ^ 1][0][BN / 2 + tx * 4]);
      }
      const float a[8] = {fa[k & 1][0].x, fa[k & 1][0].y, fa[k & 1][0].z, fa[k & 1][0].w,
                          fa[k & 1][1].x, fa[k & 1][1].y, fa[k & 1][1].z, fa[k & 1][1].w};
      const float b[8] = {fb[k & 1][0].x, fb[k & 1][0].y, fb[k & 1][0].z, fb[k & 1][0].w,
                          fb[k & 1][1].x, fb[k & 1][1].y, fb[k & 1][1].z, fb[k & 1][1].w};
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
  }

  // epilogue: per-channel inputs hoisted, per-row inputs of both column groups loaded before the row's stores;
  // restrict pointers let the compiler run the loads of later rows ahead of earlier stores
  float* __restrict__ yo = p.y;
  EPI_PRE
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int m = m0 + (i < 4 ? ty * 4 + i : BM / 2 + ty * 4 + i - 4);
    if (m >= p.M) continue;
    const int img = m / OHW;
    (void)img;
    EPI_ROW
#pragma unroll
    for (int jg = 0; jg < 2; ++jg) {
      const int n = n0 + (jg == 0 ? tx * 4 : BN / 2 + tx * 4);
      if (n >= p.N) continue;
      float o[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) o[e] = epi(EPI_ARGS(e), p);
      *reinterpret_cast<float4*>(yo + (long long)m * p.ldo + p.coff + n) = make_float4(o[0], o[1], o[2], o[3]);
    }
  }
}
)CG";


// ---------------- depthwise (groups == C, multiplier 1) NHWC FP32 with fused epilogue ----------------
// Block: BY output rows x (BX * TW) output columns x CG float4 channel groups; the input tile is staged in
// (dynamic) shared memory; each thread keeps one input row segment in registers per filter row and computes TW
// outputs for 4 channels. Per output the sum runs over (a, b) in filter order, like k2::depthwise_nhwc.
const char* kDwBody = R"CG(
#define NT (CG * BX * BY)
#define IN_H ((BY - 1) * SH + KH)
#define IN_W ((BX * TW - 1) * SW + KW)
#define RW ((TW - 1) * SW + KW)
__device__ __forceinline__ float comp(const float4& v, int e) { return e == 0 ? v.x : e == 1 ? v.y : e == 2 ? v.z : v.w; }
extern "C" __global__ void __launch_bounds__(NT) dw(const DwParams p) {
  extern __shared__ float4 tile[];  // [IN_H][IN_W][CG]
  const int g = threadIdx.x % CG, tx = (threadIdx.x / CG) % BX, ty = threadIdx.x / (CG * BX);
  const int C4 = p.C / 4, cblocks = (C4 + CG - 1) / CG;
  const int n = blockIdx.z / cblocks, c4b = (blockIdx.z % cblocks) * CG;
  const int ox0 = blockIdx.x * (BX * TW), oy0 = blockIdx.y * BY;
  const int ix0 = ox0 * SW - p.pw, iy0 = oy0 * SH - p.ph;
  const float4* __restrict__ x4 = reinterpret_cast<const float4*>(p.x) + (long long)n * p.H * p.W * C4;
  for (int t = threadIdx.x; t < IN_H * IN_W * CG; t += NT) {
    const int gg = t % CG, col = (t / CG) % IN_W, row = t / (CG * IN_W);
    const int iy = iy0 + row, ix = ix0 + col, c4 = c4b + gg;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if ((unsigned)iy < (unsigned)p.H && (unsigned)ix < (unsigned)p.W && c4 < C4) v = __ldg(x4 + ((long long)iy * p.W + ix) * C4 + c4);
    tile[t] = v;
  }
  __syncthreads();
  const int c4 = c4b + g, oy = oy0 + ty;
  if (c4 >= C4 || oy >= p.OH) return;
  const float4* __restrict__ w4 = reinterpret_cast<const float4*>(p.w);
  float4 acc[TW];
#pragma unroll
  for (int j = 0; j < TW; ++j) acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int a = 0; a < KH; ++a) {
    float4 r[RW];
    const float4* src = tile + ((ty * SH + a) * IN_W + tx * TW * SW) * CG + g;
#pragma unroll
    for (int q = 0; q < RW; ++q) r[q] = src[q * CG];
#pragma unroll
    for (int b = 0; b < KW; ++b) {
      const float4 wv = __ldg(w4 + (a * KW + b) * C4 + c4);
#pragma unroll
      for (int j = 0; j < TW; ++j) {
        const float4 v = r[j * SW + b];
        acc[j].x = fmaf(v.x, wv.x, acc[j].x); acc[j].y = fmaf(v.y, wv.y, acc[j].y);
        acc[j].z = fmaf(v.z, wv.z, acc[j].z); acc[j].w = fmaf(v.w, wv.w, acc[j].w);
      }
    }
  }
  const int nn = c4 * 4;
  float* __restrict__ yo = p.y;
  EPI_PRE
#pragma unroll
  for (int j = 0; j < TW; ++j) {
    const int ox = ox0 + tx * TW + j;
    if (ox >= p.OW) break;
    const long long m = ((long long)n * p.OH + oy) * p.OW + ox;
    const int img = n;
    (void)img;
    EPI_ROW
    float o[4];
    const float av[4] = {acc[j].x, acc[j].y, acc[j].z, acc[j].w};
#pragma unroll
    for (int e = 0; e < 4; ++e) o[e] = epi(EPI_ARGS(e), p);
    *reinterpret_cast<float4*>(yo + m * p.ldo + p.coff + nn) = make_float4(o[0], o[1], o[2], o[3]);
  }
}
)CG";

const char* kDwParams = R"CG(
struct DwParams {
  const float* x; const float* w; float* y;
  const float* in[8];
  int ld[8];
  float c0[24], c1[24];
  int N, C, H, W, OH, OW, ph, pw, ldo, coff;
};
)CG";

const char* kParams = R"CG(
struct Params {
  const float* x; const float* w; float* y; const float* xs;
  const float* in[8];
  int ld[8];
  float c0[24], c1[24];
  int M, N, K;
  int C, H, W, OH, OW, KH, KW, sh, sw, ph, pw, dh, dw;
  int ldo, coff;
  const void* wh; int* flag; int Kp;
  const float* wun;
  const float* cbias; float* pmax; float* psum; int* pidx;
  const float* in2[8];
  int lda, batch;
  long long bsx, bsw, bsy;
  float* part;
};
)CG";

// ---------------- tensor cores, raw mma.sync.m8n8k4 (HMMA.884) ----------------
// One instruction: the 4 quad-pairs of a warp each compute an 8x8x4 product; with A rows = lane (32 rows) and B
// shared ("mirrored") by the quad-pairs the warp computes D[32 x 8] += A[32 x 4] . B[4 x 8].
//   A: lane holds row `lane`, k 0..3 (2 regs);  B: lane holds column (lane >> 4) * 4 + (lane & 3), k 0..3;
//   D (f32): element l of lane is row (l & 2) + (lane & ~2), column (lane & 2) + (l & 5).
// Shared tiles store every row as k4 groups of [hi x4 | lo x4] halves, so one 16-byte load yields both the hi and
// the lo fragment; rows are 2 * BK halves with the 16-byte units XOR-swizzled by row, which keeps a quarter-warp's 8
// row loads on distinct banks without padding.
// Per k16 and 32 x 8 sub-tile: 12 MMAs (4 k4 x {Ah.Bh, Ah.Bl, Al.Bh}) into a temporary started from zero, then
// added to the FP32 accumulator (round to nearest: Volta tensor cores truncate when they accumulate).
const char* kTc2Body = R"CG(
#define WARPS_M (BM / WM)
#define WARPS_N (BN / WN)
#define NT (WARPS_M * WARPS_N * 32)
#define FM (WM / 32)                 // 32-row groups per warp
#define FN (WN / 8)                  // 8-column groups per warp
#if A16
#define KG (BK / 8)                  // one 16-byte unit holds eight FP16 activations
#define RB (2 * BK)
#if KG == 2
#define SWZ(r) (((r) >> 2) & 1)
#else
#define SWZ(r) (((r) >> 1) & 3)
#endif
#else
#define KG (BK / 4)                  // k4 groups per stage
#define ROW (2 * BK)                 // shared row stride in halves (no padding: XOR-swizzled 16-byte units)
#define RB (2 * ROW)                 // shared row stride in bytes (64 or 128)
#if KG == 4
#define SWZ(r) (((r) >> 1) & 3)
#else
#define SWZ(r) ((r) & 7)
#endif
#endif
#define UNIT(r, g) (((g) ^ SWZ(r)) * 8)   // half offset of k4 group g in row r
#if W16  // B rows hold fp16(w) only: 16-byte units of k8 (hi4 of groups 2u, 2u + 1)
#define KGB (BK / 8)                 // B units per row
#define RBB (2 * BK)                 // B shared row stride in bytes (32 / 64 / 128)
#if KGB == 2
#define SWZB(r) 0                    // a quarter-warp's 4 rows x 32 bytes are conflict-free as they are
#elif KGB == 4
#define SWZB(r) (((r) >> 1) & 3)
#else
#define SWZB(r) ((r) & 7)
#endif
#else
#define KGB KG
#define RBB RB
#define SWZB(r) SWZ(r)
#endif
#define ASTAGE (BM * RB)             // bytes per A stage
#define BSTAGE (BN * RBB)            // bytes per B stage
#define BOFF (2 * ASTAGE)            // B stages follow the two A stages
#define AS ((BM * KG) / NT)          // A float4 slots per thread and stage
#define BCH (BN * KGB)               // B 16-byte chunks per stage
#define BS ((BCH + NT - 1) / NT)
#define EA ((BM * BK) / NT)          // scalar loader: A elements per thread and stage
#define PF (BK / 16)                 // prefetch phases per stage: slot i of n is loaded / stored around k16 step i * PF / n
#define PH(i, n) (((i) * PF) / (n))
#if ARGMAX
#define LDW (WN + 1)                 // per-warp staging stride: lane = row reads are conflict-free
#else
#define LDW (WN + 4)                 // per-warp epilogue staging row stride (floats)
#endif

__device__ __forceinline__ float comp(const float4& v, int e) { return e == 0 ? v.x : e == 1 ? v.y : e == 2 ? v.z : v.w; }

__device__ __forceinline__ void mma0(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1, float z) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%12,%12,%12,%12,%12,%12,%12,%12};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(z));
}
__device__ __forceinline__ void mma1(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack2(__half a, __half b) {
  return (unsigned)__half_as_ushort(a) | ((unsigned)__half_as_ushort(b) << 16);
}

extern "C" __global__ void __launch_bounds__(NT, MINB) tc2(const Params p) {
  extern __shared__ __align__(16) unsigned char smem[];  // A stages [2][BM][RB], then B stages [2][BN][RB]
  static_assert((NT / KG) % 8 == 0, "rows a thread stores must share the swizzle");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WARPS_N, wn = warp % WARPS_N;
#if A16
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
#else
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
#endif
  const int nk = (p.K + BK - 1) / BK;
#if KSPLIT > 1  // this split's k tiles (the host keeps KSPLIT <= nk, so no range is empty)
  const int kt0 = static_cast<int>(static_cast<long long>(nk) * blockIdx.z / KSPLIT), kt1 = static_cast<int>(static_cast<long long>(nk) * (blockIdx.z + 1) / KSPLIT);
#else
  const int kt0 = 0, kt1 = nk;
#endif
  const float* __restrict__ X = p.x + blockIdx.z * p.bsx;  // batch (gridDim.z)
  const int LDA = p.lda ? p.lda : p.K;
  const int OHW = p.OH * p.OW;
  float amax = 0.f;  // largest |activation| seen (fp16 range check)
  // this thread's 16-byte store unit for the vector A loaders and B: row tid / KG (+ multiples of NT / KG, same
  // swizzle), k4 group tid % KG
  const int g = tid % KG, srow = tid / KG;
  const unsigned soff = srow * RB + ((g ^ SWZ(srow)) * 16);

  // ---- A loader (fp32 implicit im2col -> [hi4 | lo4]) ----
  auto split4 = [&](const float4& v) {
    const float f[4] = {v.x, v.y, v.z, v.w};
    __half h[4], l[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      amax = fmaxf(amax, fabsf(f[q]));
      h[q] = __float2half_rn(f[q]);
      l[q] = __float2half_rn(f[q] - __half2float(h[q]));
    }
    return make_uint4(pack2(h[0], h[1]), pack2(h[2], h[3]), pack2(l[0], l[1]), pack2(l[2], l[3]));
  };
#if LOADER == 2
  float ea[EA];
  auto advA = [&]() {};
  auto loadA = [&](int kt, int f) {
#pragma unroll
    for (int i = 0; i < EA; ++i) {
      if (PH(i, EA) != f) continue;
      const int e = tid + i * NT, row = e / BK, kl = e % BK, m = m0 + row, kk = kt * BK + kl;
      float v = 0.f;
      if (m < p.M && kk < p.K) {
        const int r = kk / (p.KW * p.C), rem = kk - r * p.KW * p.C, s = rem / p.C, c = rem - s * p.C;
        const int img = m / OHW, q = m - img * OHW, oh = q / p.OW, ow = q - oh * p.OW;
        const int ih = oh * p.sh - p.ph + r * p.dh, iw = ow * p.sw - p.pw + s * p.dw;
        if ((unsigned)ih < (unsigned)p.H && (unsigned)iw < (unsigned)p.W) {
          v = __ldg(X + (((long long)img * p.H + ih) * p.W + iw) * p.C + c);
#if PROLOGUE
          v *= __ldg(p.xs + (long long)img * p.C + c);
#endif
        }
      }
      ea[i] = v;
    }
  };
  auto storeA = [&](unsigned st, int f) {
#pragma unroll
    for (int i = 0; i < EA; ++i) {
      if (PH(i, EA) != f) continue;
      const int e = tid + i * NT, row = e / BK, kl = e % BK;
      const float v = ea[i];
      amax = fmaxf(amax, fabsf(v));
      const __half hi = __float2half_rn(v), lo = __float2half_rn(v - __half2float(hi));
      __half* d = reinterpret_cast<__half*>(smem + st) + row * ROW + UNIT(row, kl >> 2) + (kl & 3);
      d[0] = hi;
      d[4] = lo;
    }
  };
#else
#if LOADER == 3 || A16
  uint4 ra[AS];  // 16 bytes: eight FP16 values (A16), or four high/low pairs
#else
  float4 ra[AS];
#endif
#if PROLOGUE
  int a_img[AS];
#endif
#if LOADER == 0 || LOADER == 3
  const float* a_ptr[AS];
#else
  int a_ih0[AS], a_iw0[AS];
  const float* a_ptr[AS];
  int kr, ks, kc;
  {
    const int k0 = kt0 * BK + g * 4;  // this split's first k
    kr = k0 / (p.KW * p.C);
    const int rem = k0 - kr * p.KW * p.C;
    ks = rem / p.C;
    kc = rem - ks * p.C;
  }
#endif
#pragma unroll
  for (int i = 0; i < AS; ++i) {
    const int row = srow + i * (NT / KG);
    const int m = min(m0 + row, p.M - 1), img = m / OHW;
#if PROLOGUE
    a_img[i] = img;
#endif
#if LOADER == 0 || LOADER == 3
#if A16 && LOADER == 3
    a_ptr[i] = X + (long long)m * (LDA / 2) + g * 4;
#elif A16
    a_ptr[i] = X + (long long)m * LDA + g * 8;
#else
    a_ptr[i] = X + (long long)m * LDA + g * 4;
#endif
#else
    const int q = m - img * OHW, oh = q / p.OW, ow = q - oh * p.OW;
    a_ih0[i] = oh * p.sh - p.ph;
    a_iw0[i] = ow * p.sw - p.pw;
    a_ptr[i] = X + (long long)img * p.H * p.W * p.C;
#endif
  }
  auto loadA = [&](int kt, int f) {
#if LOADER == 0 || LOADER == 3
#if A16
    const int c = kt * BK + g * 8;
#else
    const int c = kt * BK + g * 4;
#endif
    const bool kin = c < p.K;
#else
    const int c = kc;
    const bool kin = kr < p.KH;
#endif
#pragma unroll
    for (int i = 0; i < AS; ++i) {
      if (PH(i, AS) != f) continue;
#if A16 && LOADER == 0
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (kin) {
        const float4* src = reinterpret_cast<const float4*>(a_ptr[i] + kt * BK);
        const uint4 lo = split4(__ldg(src));
        const uint4 hi = split4(__ldg(src + 1));
        v = make_uint4(lo.x, lo.y, hi.x, hi.y);
      }
      ra[i] = v;
#elif LOADER == 3
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
#if A16
      if (kin) v = __ldg(reinterpret_cast<const uint4*>(a_ptr[i] + kt * (BK / 2)));
#else
      if (kin) v = __ldg(reinterpret_cast<const uint4*>(a_ptr[i] + kt * BK));
#endif
      ra[i] = v;
#else
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#if LOADER == 0
      if (kin) {
        v = __ldg(reinterpret_cast<const float4*>(a_ptr[i] + kt * BK));
#else
      const int ih = a_ih0[i] + kr * p.dh, iw = a_iw0[i] + ks * p.dw;
      if (kin && (unsigned)ih < (unsigned)p.H && (unsigned)iw < (unsigned)p.W) {
        v = __ldg(reinterpret_cast<const float4*>(a_ptr[i] + ((long long)ih * p.W + iw) * p.C + c));
#endif
#if PROLOGUE
        const float4 sc = __ldg(reinterpret_cast<const float4*>(p.xs + (long long)a_img[i] * p.C + c));
        v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
#endif
      }
      ra[i] = v;
#endif
    }
  };
  auto advA = [&]() {  // to the next stage (after all its phases are loaded)
#if LOADER == 1
    kc += BK;
    while (kc >= p.C) { kc -= p.C; if (++ks == p.KW) { ks = 0; ++kr; } }
#endif
  };
  auto storeA = [&](unsigned st, int f) {
#pragma unroll
    for (int i = 0; i < AS; ++i)
#if LOADER == 3 || A16
      if (PH(i, AS) == f) *reinterpret_cast<uint4*>(smem + st + soff + i * (NT / KG) * RB) = ra[i];
#else
      if (PH(i, AS) == f) *reinterpret_cast<uint4*>(smem + st + soff + i * (NT / KG) * RB) = split4(ra[i]);
#endif
  };
#endif
)CG"
R"CG(  // ---- B loader: pre-split interleaved weights [N][Kp / 4][hi4 | lo4] (W16: [N][Kp / 8][hi8]) ----
  static_assert((NT / KGB) % 8 == 0, "B rows a thread stores must share the swizzle");
  const int gb = tid % KGB, srowb = tid / KGB;
  const unsigned soffb = srowb * RBB + ((gb ^ SWZB(srowb)) * 16);
  uint4 rb[BS];
  const __half* b_ptr[BS];
#pragma unroll
  for (int j = 0; j < BS; ++j) {
    const int row = srowb + j * (NT / KGB);
#if A16
    // [Kp/32][N][32] keeps each warp's neighboring weight rows contiguous.
    b_ptr[j] = reinterpret_cast<const __half*>(p.wh) + (long long)min(n0 + row, p.N - 1) * 32 + gb * 8;
#else
    b_ptr[j] = reinterpret_cast<const __half*>(p.wh) + blockIdx.z * p.bsw + ((long long)min(n0 + row, p.N - 1) * (p.Kp / (W16 ? 8 : 4)) + gb) * 8;
#endif
  }
  auto loadB = [&](int kt, int f) {
#pragma unroll
    for (int j = 0; j < BS; ++j) {
      if (PH(j, BS) != f || (BCH % NT && tid + j * NT >= BCH)) continue;
#if A16
      rb[j] = __ldg(reinterpret_cast<const uint4*>(b_ptr[j] + (long long)(kt * BK / 32) * p.N * 32 + kt * BK % 32));
#else
      rb[j] = __ldg(reinterpret_cast<const uint4*>(b_ptr[j] + kt * (KGB * 8)));
#endif
    }
  };
  auto storeB = [&](unsigned st, int f) {
#pragma unroll
    for (int j = 0; j < BS; ++j) {
      if (PH(j, BS) != f || (BCH % NT && tid + j * NT >= BCH)) continue;
      *reinterpret_cast<uint4*>(smem + BOFF + st + soffb + j * (NT / KGB) * RBB) = rb[j];
    }
  };

  float acc[FM][FN][8];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j)
#pragma unroll
      for (int t = 0; t < 8; ++t) acc[i][j][t] = 0.f;
  const float zero = 0.f;
  // byte offsets of this lane's A / B fragment rows; the k4 group's 16-byte unit is (offset ^ group * 16) because
  // the row base is a multiple of RB and the swizzle (identical for all 32-row / 8-row groups) only touches bits < RB
  const int ra0 = wm * WM + lane, rb0 = wn * WN + (lane >> 4) * 4 + (lane & 3);
  const unsigned xa = ra0 * RB + SWZ(ra0) * 16, xb = rb0 * RBB + SWZB(rb0) * 16;
  unsigned ca = 0, cb = 0;  // current stage offsets (0 or ASTAGE / BSTAGE)

#pragma unroll
  for (int f = 0; f < PF; ++f) { loadA(kt0, f); loadB(kt0, f); }
  advA();
#pragma unroll
  for (int f = 0; f < PF; ++f) { storeA(0u, f); storeB(0u, f); }
  __syncthreads();
  // register prefetch of the next stage in PF phases (one per k16 step: fewer live registers with BK = 32)
  for (int kt = kt0; kt < kt1; ++kt) {
    const bool more = kt + 1 < kt1;
    // A 96-row stage need not be a power of two; its base and row offsets can share bits.
    const unsigned xas = xa + ca, xbs = BOFF + xb + cb;
#pragma unroll
    for (int k16 = 0; k16 < BK / 16; ++k16) {
#if LATESTS  // all of the next stage's loads now, all stores at the end of the stage
      if (more && k16 == 0) {
#pragma unroll
        for (int f = 0; f < PF; ++f) { loadA(kt + 1, f); loadB(kt + 1, f); }
      }
#else
      if (more) { loadA(kt + 1, k16); loadB(kt + 1, k16); }
#endif
#if DIRECT
#define TACC acc  // the tensor cores accumulate straight into the FP32 accumulator
#else
      float t[FM][FN][8];
#define TACC t
#endif
#if W16
#if A16
      uint4 aw[FM];
#endif
      uint4 bw[FN];  // B unit of k4 groups (2u, 2u + 1): hi4 of group 2u in .x .y, of group 2u + 1 in .z .w
#endif
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const unsigned gq = (k16 * 4 + q) * 16;
#if A16
        if ((q & 1) == 0) {
          const unsigned char* pa = smem + (xas ^ ((k16 * 2 + (q >> 1)) * 16));
#pragma unroll
          for (int i = 0; i < FM; ++i) aw[i] = *reinterpret_cast<const uint4*>(pa + i * 32 * RB);
        }
        uint2 a[FM];
#pragma unroll
        for (int i = 0; i < FM; ++i)
          a[i] = (q & 1) ? make_uint2(aw[i].z, aw[i].w) : make_uint2(aw[i].x, aw[i].y);
#else
        const unsigned char* pa = smem + (xas ^ gq);
        uint4 a[FM];
#pragma unroll
        for (int i = 0; i < FM; ++i) a[i] = *reinterpret_cast<const uint4*>(pa + i * 32 * RB);
#endif
#if W16
        if ((q & 1) == 0) {
          const unsigned char* pb = smem + (xbs ^ ((k16 * 2 + (q >> 1)) * 16));
#pragma unroll
          for (int j = 0; j < FN; ++j) bw[j] = *reinterpret_cast<const uint4*>(pb + j * 8 * RBB);
        }
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const unsigned b0 = (q & 1) ? bw[j].z : bw[j].x, b1 = (q & 1) ? bw[j].w : bw[j].y;
            if (q == 0 && !DIRECT) mma0(TACC[i][j], a[i].x, a[i].y, b0, b1, zero);  // Ah.Bh
            else mma1(TACC[i][j], a[i].x, a[i].y, b0, b1);
          }
#if !A16
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const unsigned b0 = (q & 1) ? bw[j].z : bw[j].x, b1 = (q & 1) ? bw[j].w : bw[j].y;
            mma1(TACC[i][j], a[i].z, a[i].w, b0, b1);  // Al.Bh
          }
#endif
#else
        const unsigned char* pb = smem + (xbs ^ gq);
        uint4 bb[FN];
#pragma unroll
        for (int j = 0; j < FN; ++j) bb[j] = *reinterpret_cast<const uint4*>(pb + j * 8 * RB);
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            if (q == 0 && !DIRECT) mma0(TACC[i][j], a[i].x, a[i].y, bb[j].x, bb[j].y, zero);  // Ah.Bh
            else mma1(TACC[i][j], a[i].x, a[i].y, bb[j].x, bb[j].y);
          }
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int j = 0; j < FN; ++j) mma1(TACC[i][j], a[i].x, a[i].y, bb[j].z, bb[j].w);  // Ah.Bl
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int j = 0; j < FN; ++j) mma1(TACC[i][j], a[i].z, a[i].w, bb[j].x, bb[j].y);  // Al.Bh
#endif
      }
#undef TACC
#if !DIRECT
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[i][j][e] += t[i][j][e];
#endif
#if LATESTS
      if (more && k16 == BK / 16 - 1) {
#pragma unroll
        for (int f = 0; f < PF; ++f) { storeA(ca ^ ASTAGE, f); storeB(cb ^ BSTAGE, f); }
      }
#else
      if (more) { storeA(ca ^ ASTAGE, k16); storeB(cb ^ BSTAGE, k16); }
#endif
    }
    if (more) advA();
    ca ^= ASTAGE;
    cb ^= BSTAGE;
    __syncthreads();
  }
  if (amax > 65000.f && p.flag) *p.flag = 1;
  // ---- epilogue: each warp stages 32 x WN rows of its tile in its own shared slice, then float4 groups ----
  float* Cw = reinterpret_cast<float*>(smem) + warp * 32 * LDW;
#if KSPLIT > 1
#if ARGMAX || SPLITOUT
#error "split-K: plain epilogues only (the reduction kernel applies them)"
#endif
  // this split's raw sums -> p.part[split][m][n]; tc2r adds the splits in order and applies unscale + epilogue
#pragma unroll
  for (int i = 0; i < FM; ++i) {
#pragma unroll
    for (int j = 0; j < FN; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) Cw[((e & 2) + (lane & ~2)) * LDW + j * 8 + (lane & 2) + (e & 5)] = acc[i][j][e];
    __syncwarp();
    for (int q = lane; q < 32 * (WN / 4); q += 32) {
      const int row = q / (WN / 4), col = (q % (WN / 4)) * 4;
      const int m = m0 + wm * WM + i * 32 + row, n = n0 + wn * WN + col;
      if (m < p.M && n < p.N)
        *reinterpret_cast<float4*>(p.part + (static_cast<long long>(blockIdx.z) * p.M + m) * p.N + n) = *reinterpret_cast<const float4*>(Cw + row * LDW + col);
    }
    __syncwarp();
  }
  (void)OHW;
#elif ARGMAX
  // classifier: lane = row; max / first argmax / sum of exp over this warp's WN columns -> [part][row]
  const int nb = n0 + wn * WN, part = blockIdx.x * WARPS_N + wn;
#pragma unroll
  for (int i = 0; i < FM; ++i) {
#pragma unroll
    for (int j = 0; j < FN; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) Cw[((e & 2) + (lane & ~2)) * LDW + j * 8 + (lane & 2) + (e & 5)] = acc[i][j][e];
    __syncwarp();
    const int m = m0 + wm * WM + i * 32 + lane;
    if (m < p.M) {
      float best = -3.402823466e38f, s = 0.f;
      int bi = 0x7fffffff;
      for (int c = 0; c < WN && nb + c < p.N; ++c) {
        float v = Cw[lane * LDW + c];
        if (p.wun) v *= __ldg(p.wun + nb + c);
        v += __ldg(p.cbias + nb + c);
        Cw[lane * LDW + c] = v;
        if (v > best) { best = v; bi = nb + c; }
      }
      for (int c = 0; c < WN && nb + c < p.N; ++c) s += expf(Cw[lane * LDW + c] - best);
      const long long o = (long long)part * p.M + m;
      p.pmax[o] = best;
      p.psum[o] = s;
      p.pidx[o] = bi;
    }
    __syncwarp();
  }
#else
  float* __restrict__ yo = p.y + blockIdx.z * p.bsy;
  EPI_PRE
#pragma unroll
  for (int i = 0; i < FM; ++i) {
#pragma unroll
    for (int j = 0; j < FN; ++j)
#if A16
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int r = (e & 2) + (lane & ~2);
        // Exchange rows differing in bit 3 across banks when a half warp writes pairs.
        const int rr = r ^ ((r & 8) >> 2);
        *reinterpret_cast<float2*>(Cw + rr * LDW + j * 8 + (lane & 2) + (e & 4)) = make_float2(acc[i][j][e], acc[i][j][e + 1]);
      }
#else
#pragma unroll
      for (int e = 0; e < 8; ++e) Cw[((e & 2) + (lane & ~2)) * LDW + j * 8 + (lane & 2) + (e & 5)] = acc[i][j][e];
#endif
    __syncwarp();
    for (int q = lane; q < 32 * (WN / 4); q += 32) {
      const int row = q / (WN / 4), col = (q % (WN / 4)) * 4;
      const int m = m0 + wm * WM + i * 32 + row, n = n0 + wn * WN + col;
      if (m < p.M && n < p.N) {
        const int img = m / OHW;
        (void)img;
        const int rr = A16 ? (row ^ ((row & 8) >> 2)) : row;
        float4 a4 = *reinterpret_cast<const float4*>(Cw + rr * LDW + col);
        if (p.wun) {
          const float4 un = __ldg(reinterpret_cast<const float4*>(p.wun + n));
          a4.x *= un.x; a4.y *= un.y; a4.z *= un.z; a4.w *= un.w;
        }
        EPI_ROW
        float o[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) o[e] = epi(EPI_ARGS(e), p);
#if SPLITOUT
        {  // the consumer's A split done here once: [hi4 | lo4] fp16 units in place of the float4 (same bytes)
          __half h[4], l[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            amax = fmaxf(amax, fabsf(o[e]));
            h[e] = __float2half_rn(o[e]);
            l[e] = __float2half_rn(o[e] - __half2float(h[e]));
          }
#if A16
          reinterpret_cast<uint2*>(yo)[((long long)m * p.ldo + p.coff + n) / 4] =
              make_uint2(pack2(h[0], h[1]), pack2(h[2], h[3]));
#else
          *reinterpret_cast<uint4*>(yo + (long long)m * p.ldo + p.coff + n) =
              make_uint4(pack2(h[0], h[1]), pack2(h[2], h[3]), pack2(l[0], l[1]), pack2(l[2], l[3]));
#endif
        }
#else
        *reinterpret_cast<float4*>(yo + (long long)m * p.ldo + p.coff + n) = make_float4(o[0], o[1], o[2], o[3]);
#endif
      }
    }
    __syncwarp();
  }
#if SPLITOUT
  if (amax > 65000.f && p.flag) *p.flag = 1;
#endif
#endif
}
)CG";


// The pointwise program as a device function epi(x0, .., x{nslot-1}, p); constants from p.c0 / p.c1 (or literals).
std::string up2_row(const std::string& K) {  // UP2 slot: element offset of row m's source pixel
  return "(((long long)img * (p.OH >> 1) + (((m - img * OHW) / p.OW) >> 1)) * (p.OW >> 1) + (((m - img * OHW) % p.OW) >> 1)) * p.ld[" + K + "]";
}

std::string epi_function(const Epilogue& e, bool bake, const char* params) {
  // epilogue program: one argument per slot
  std::ostringstream s;
  s << "__device__ __forceinline__ float epi(";
  for (int k = 0; k < e.nslot; ++k) s << "float x" << k << ", ";
  s << "const " << params << "& p) {\n";
  for (int j = 0; j < e.ninstr; ++j) {
    const k2::Instr& x = e.ins[j];
    std::string a = "r" + std::to_string(x.a), b = "r" + std::to_string(x.b), d = "r" + std::to_string(x.dst);
    std::string c0 = "p.c0[" + std::to_string(j) + "]", c1 = "p.c1[" + std::to_string(j) + "]";
    if (bake) {  // literal constants (as the pointwise JIT writes them)
      char b0[32], b1[32];
      std::snprintf(b0, sizeof(b0), "%.9ef", x.c0);
      std::snprintf(b1, sizeof(b1), "%.9ef", x.c1);
      c0 = b0;
      c1 = b1;
    }
    std::string v;
    switch (x.op) {  // same expressions as the pointwise JIT (jit.cpp), so fused and unfused programs round alike
      case k2::LOAD: v = "x" + std::to_string(x.a); break;
      case k2::CONST: v = c0; break;
      case k2::ADD: v = a + " + " + b; break;
      case k2::SUB: v = a + " - " + b; break;
      case k2::MUL: v = a + " * " + b; break;
      case k2::DIV: v = a + " / " + b; break;
      case k2::POW: v = "(" + b + " == 2.f ? " + a + " * " + a + " : powf(" + a + ", " + b + "))"; break;
      case k2::RELU: v = "fmaxf(" + a + ", 0.f)"; break;
      case k2::SIGMOID: v = "1.f / (1.f + __expf(-" + a + "))"; break;
      case k2::ERF: v = "erff(" + a + ")"; break;
      case k2::SQRT: v = "sqrtf(" + a + ")"; break;
      default: v = "fminf(fmaxf(" + c0 + " * " + a + " + " + c1 + ", 0.f), 1.f)"; break;
    }
    s << "  float " << d << " = " << v << ";\n";
  }
  s << "  return r" << int(e.result) << ";\n}\n";
  return s.str();
}

}  // namespace

std::string source(const Config& c, Loader l, bool prologue, const Epilogue& e, bool bake) {
  static_assert(kMaxSlots == 8 && k2::kMaxInstr == 24, "kParams mirrors these sizes");
  std::ostringstream s;
  s << "#define BM " << c.bm << "\n#define BN " << c.bn << "\n#define LOADER " << static_cast<int>(l) << "\n#define PROLOGUE "
    << (prologue ? 1 : 0) << "\n";
  s << kParams;
  s << epi_function(e, bake, "Params");
  // per-slot loads: CHAN / SCALAR once per thread (EPI_PRE), FULL / NC per row (EPI_ROW), both column groups
  const char* colexpr = "(n0 + (jg == 0 ? tx * 4 : BN / 2 + tx * 4))";
  std::ostringstream pre, row;
  for (int k = 0; k < e.nslot; ++k) {
    std::string K = std::to_string(k), ptr = "in" + K;
    if (e.mode[k] == ACC) continue;
    pre << " const float* __restrict__ " << ptr << " = p.in[" << K << "];";
    std::string idx;
    switch (e.mode[k]) {
      case FULL: idx = "(long long)m * p.ld[" + K + "] + nn"; break;
      case CHAN: idx = "nn"; break;
      case NC: idx = "(long long)img * p.N + nn"; break;
      case UP2: idx = up2_row(K) + " + nn"; break;
      default: break;
    }
    std::ostringstream& o = (e.mode[k] == CHAN || e.mode[k] == SCALAR) ? pre : row;
    if (e.mode[k] == SCALAR) {
      o << " const float t" << K << " = __ldg(" << ptr << "); float4 v" << K << "[2]; v" << K << "[0] = v" << K << "[1] = make_float4(t" << K
        << ", t" << K << ", t" << K << ", t" << K << ");";
    } else if (e.mode[k] == FULLS) {
      o << " float4 v" << K << "[2]; _Pragma(\"unroll\") for (int jg = 0; jg < 2; ++jg) { const int nn = " << colexpr << "; float4 a = make_float4(0.f, 0.f, 0.f, 0.f); if (nn < p.N) { a = __ldg(reinterpret_cast<const float4*>("
        << ptr << " + (long long)m * p.ld[" << K << "] + nn)); const float4 sc = __ldg(reinterpret_cast<const float4*>(p.in2[" << K
        << "] + (long long)img * p.N + nn)); a.x = a.x * sc.x; a.y = a.y * sc.y; a.z = a.z * sc.z; a.w = a.w * sc.w; } v" << K << "[jg] = a; }";
    } else {
      o << " float4 v" << K << "[2]; _Pragma(\"unroll\") for (int jg = 0; jg < 2; ++jg) { const int nn = " << colexpr << "; v" << K
        << "[jg] = nn < p.N ? __ldg(reinterpret_cast<const float4*>(" << ptr << " + " << idx << ")) : make_float4(0.f, 0.f, 0.f, 0.f); }";
    }
  }
  s << "#define EPI_PRE" << pre.str() << "\n#define EPI_ROW" << row.str();
  s << "\n#define EPI_ARGS(e)";
  for (int k = 0; k < e.nslot; ++k) s << (k ? ", " : " ") << (e.mode[k] == ACC ? std::string("acc[i][jg * 4 + e]") : "comp(v" + std::to_string(k) + "[jg], e)");
  s << "\n" << kBody;
  return s.str();
}

CUfunction kernel(const Config& c, Loader l, bool prologue, const Epilogue& e, bool bake) {
  return jit::kernel(source(c, l, prologue, e, bake), "cg");
}

void set_constants(Params& p, const Epilogue& e) {
  for (int j = 0; j < e.ninstr; ++j) { p.c0[j] = e.ins[j].c0; p.c1[j] = e.ins[j].c1; }
}

void launch(CUfunction f, const Config& c, const Params& p, cudaStream_t s) {
  if (!p.M || !p.N) return;
  if (!fits_grid(p.M, c.bm)) throw std::runtime_error("cg::launch: more than 65535 row tiles");
  unsigned gx = static_cast<unsigned>((p.N + c.bn - 1) / c.bn), gy = static_cast<unsigned>((p.M + c.bm - 1) / c.bm);
  unsigned nt = static_cast<unsigned>(c.bm / 8 * (c.bn / 8));
  void* args[] = {const_cast<Params*>(&p)};
  CU(cuLaunchKernel(f, gx, gy, 1, nt, 1, 1, 0, s, args, nullptr));
}


DwConfig dw_config(int C, int OH, int kh, int kw, int sh, int sw) {
  DwConfig c{kh, kw, sh, sw, sw > 1 ? 4 : 8, 2, std::min(8, OH), std::min(8, C / 4)};
  auto smem = [&] { return static_cast<size_t>((c.by - 1) * sh + kh) * ((c.bx * c.tw - 1) * sw + kw) * c.cg * 16; };
  while (smem() > 96 * 1024 && c.tw > 1) c.tw /= 2;
  while (smem() > 96 * 1024 && c.by > 1) c.by /= 2;
  return c;
}

size_t dw_smem(const DwConfig& c) {
  return static_cast<size_t>((c.by - 1) * c.sh + c.kh) * ((c.bx * c.tw - 1) * c.sw + c.kw) * c.cg * 16;
}

std::string dw_source(const DwConfig& c, const Epilogue& e) {
  std::ostringstream s;
  s << "#define KH " << c.kh << "\n#define KW " << c.kw << "\n#define SH " << c.sh << "\n#define SW " << c.sw << "\n#define TW " << c.tw
    << "\n#define BX " << c.bx << "\n#define BY " << c.by << "\n#define CG " << c.cg << "\n";
  s << kDwParams << epi_function(e, false, "DwParams");
  std::ostringstream pre, row;
  for (int k = 0; k < e.nslot; ++k) {
    std::string K = std::to_string(k), ptr = "in" + K;
    if (e.mode[k] == ACC) continue;
    pre << " const float* __restrict__ " << ptr << " = p.in[" << K << "];";
    switch (e.mode[k]) {
      case FULL: row << " const float4 v" << K << " = __ldg(reinterpret_cast<const float4*>(" << ptr << " + m * p.ld[" << K << "] + nn));"; break;
      case CHAN: pre << " const float4 v" << K << " = __ldg(reinterpret_cast<const float4*>(" << ptr << " + nn));"; break;
      case NC: pre << " const float4 v" << K << " = __ldg(reinterpret_cast<const float4*>(" << ptr << " + (long long)n * p.C + nn));"; break;
      default: pre << " const float t" << K << " = __ldg(" << ptr << "); const float4 v" << K << " = make_float4(t" << K << ", t" << K << ", t" << K << ", t" << K << ");"; break;
    }
  }
  s << "#define EPI_PRE" << pre.str() << "\n#define EPI_ROW" << row.str() << "\n#define EPI_ARGS(e)";
  for (int k = 0; k < e.nslot; ++k) s << (k ? ", " : " ") << (e.mode[k] == ACC ? std::string("av[e]") : "comp(v" + std::to_string(k) + ", e)");
  s << "\n" << kDwBody;
  return s.str();
}

CUfunction dw_kernel(const DwConfig& c, const Epilogue& e) {
  CUfunction f = jit::kernel(dw_source(c, e), "dw");
  size_t smem = dw_smem(c);
  if (smem > 48 * 1024) CU(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(smem)));
  return f;
}

void dw_launch(CUfunction f, const DwConfig& c, const DwParams& p, cudaStream_t s) {
  int C4 = p.C / 4, cblocks = (C4 + c.cg - 1) / c.cg;
  unsigned gx = static_cast<unsigned>((p.OW + c.bx * c.tw - 1) / (c.bx * c.tw)), gy = static_cast<unsigned>((p.OH + c.by - 1) / c.by);
  unsigned gz = static_cast<unsigned>(p.N * cblocks);
  void* args[] = {const_cast<DwParams*>(&p)};
  CU(cuLaunchKernel(f, gx, gy, gz, static_cast<unsigned>(c.cg * c.bx * c.by), 1, 1, static_cast<unsigned>(dw_smem(c)), s, args, nullptr));
}

void dw_set_constants(DwParams& p, const Epilogue& e) {
  for (int j = 0; j < e.ninstr; ++j) { p.c0[j] = e.ins[j].c0; p.c1[j] = e.ins[j].c1; }
}

int tc_pick_loader(const Params& p) {
  if (p.N % 4 || p.ldo % 4 || p.coff % 4) return -1;
  bool pointwise = p.KH == 1 && p.KW == 1 && p.sh == 1 && p.sw == 1 && p.ph == 0 && p.pw == 0 && p.OH == p.H && p.OW == p.W;
  if (p.C % 4 == 0) return pointwise ? kGemm : kConv;
  return kScalar;
}


std::string tc2_source(const Tc2Config& c, Loader l, bool prologue, const Epilogue& e, bool argmax, bool split_out) {
  std::ostringstream s;
  s << "#include <cuda_fp16.h>\n#define BM " << c.bm << "\n#define BN " << c.bn << "\n#define WM " << c.wm << "\n#define WN " << c.wn
    << "\n#define BK " << c.bk << "\n#define MINB " << c.minb << "\n#define LOADER " << static_cast<int>(l) << "\n#define PROLOGUE "
    << (prologue ? 1 : 0) << "\n#define ARGMAX " << (argmax ? 1 : 0) << "\n#define SPLITOUT " << (split_out ? 1 : 0)
    << "\n#define LATESTS " << c.late << "\n#define W16 " << (c.prec & 1) << "\n#define DIRECT "
    << ((c.prec >> 1) & 1) << "\n#define KSPLIT " << c.ks << "\n";
  if (c.prec & 4) {
    if (c.prec != kPackedGemm || (l != kGemm && l != kGemmSplit) || prologue || argmax || (c.bk != 16 && c.bk != 32))
      throw std::invalid_argument("tc2: unsupported packed GEMM configuration");
  }
  s << "#define A16 " << (c.prec == kPackedGemm ? 1 : 0) << "\n";
  s << kParams << epi_function(e, c.prec == kPackedGemm, "Params");
  std::ostringstream pre, row;
  for (int k = 0; k < e.nslot; ++k) {
    std::string K = std::to_string(k), ptr = "in" + K;
    if (e.mode[k] == ACC) continue;
    pre << " const float* __restrict__ " << ptr << " = p.in[" << K << "];";
    switch (e.mode[k]) {
      case FULL: row << " const float4 v" << K << " = __ldg(reinterpret_cast<const float4*>(" << ptr << " + (long long)m * p.ld[" << K << "] + n));"; break;
      case FULLS: row << " float4 v" << K << " = __ldg(reinterpret_cast<const float4*>(" << ptr << " + (long long)m * p.ld[" << K << "] + n)); { const float4 sc = __ldg(reinterpret_cast<const float4*>(p.in2[" << K << "] + (long long)img * p.N + n)); v" << K << ".x = v" << K << ".x * sc.x; v" << K << ".y = v" << K << ".y * sc.y; v" << K << ".z = v" << K << ".z * sc.z; v" << K << ".w = v" << K << ".w * sc.w; }"; break;
      case CHAN: row << " const float4 v" << K << " = __ldg(reinterpret_cast<const float4*>(" << ptr << " + n));"; break;
      case NC: row << " const float4 v" << K << " = __ldg(reinterpret_cast<const float4*>(" << ptr << " + (long long)img * p.N + n));"; break;
      case UP2: row << " const float4 v" << K << " = __ldg(reinterpret_cast<const float4*>(" << ptr << " + " << up2_row(K) << " + n));"; break;
      default: pre << " const float t" << K << " = __ldg(" << ptr << "); const float4 v" << K << " = make_float4(t" << K << ", t" << K << ", t" << K << ", t" << K << ");"; break;
    }
  }
  s << "#define EPI_PRE" << pre.str() << "\n#define EPI_ROW" << row.str() << "\n#define EPI_ARGS(e)";
  for (int k = 0; k < e.nslot; ++k) s << (k ? ", " : " ") << (e.mode[k] == ACC ? std::string("comp(a4, e)") : "comp(v" + std::to_string(k) + ", e)");
  s << "\n" << kTc2Body;
  return s.str();
}

size_t tc2_smem(const Tc2Config& c) {
  // Two bytes per packed element, four for a high/low pair.
  size_t stages = static_cast<size_t>(2) * (c.bm * ((c.prec & 4) ? 2 : 4) * c.bk + c.bn * ((c.prec & 1) ? 2 : 4) * c.bk);
  size_t epi = static_cast<size_t>(c.bm / c.wm) * (c.bn / c.wn) * 32 * (c.wn + 4) * 4;
  return std::max(stages, epi);
}

CUfunction tc2_kernel(const Tc2Config& c, Loader l, bool prologue, const Epilogue& e, bool argmax, bool split_out) {
  CUfunction f = jit::kernel(tc2_source(c, l, prologue, e, argmax, split_out), "tc2");
  size_t smem = tc2_smem(c);
  if (smem > 48 * 1024) CU(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(smem)));
  return f;
}

void tc2_launch(CUfunction f, const Tc2Config& c, const Params& p, cudaStream_t s) {
  if (!p.M || !p.N) return;
  if (!fits_grid(p.M, c.bm)) throw std::runtime_error("cg::tc2_launch: more than 65535 row tiles");
  unsigned gx = static_cast<unsigned>((p.N + c.bn - 1) / c.bn), gy = static_cast<unsigned>((p.M + c.bm - 1) / c.bm);
  unsigned nt = static_cast<unsigned>(c.bm / c.wm * (c.bn / c.wn) * 32);
  void* args[] = {const_cast<Params*>(&p)};
  if (c.prec == kPackedGemm) {
    // Sweep query rows first so adjacent blocks reuse the same tile of weights.
    if (p.K % 8 || p.batch != 1 || gx > 65535) throw std::invalid_argument("tc2: unsupported packed GEMM shape");
    std::swap(gx, gy);
  }
  const unsigned gz = static_cast<unsigned>(c.ks > 1 ? c.ks : p.batch > 1 ? p.batch : 1);
  CU(cuLaunchKernel(f, gx, gy, gz, nt, 1, 1, static_cast<unsigned>(tc2_smem(c)), s, args, nullptr));
}

// split-K reduction: the KSPLIT partial sums of each output in split order, then unscale + epilogue exactly as the
// tc2 epilogue (float4 groups, split_out)
static const char* kTc2Reduce = R"CG(
__device__ __forceinline__ float comp(const float4& v, int e) { return e == 0 ? v.x : e == 1 ? v.y : e == 2 ? v.z : v.w; }
__device__ __forceinline__ unsigned pack2(__half a, __half b) {
  return (unsigned)__half_as_ushort(a) | ((unsigned)__half_as_ushort(b) << 16);
}
extern "C" __global__ void tc2r(const Params p) {
  float* __restrict__ yo = p.y;
  const int OHW = p.OH * p.OW;
  const long long groups = static_cast<long long>(p.M) * (p.N / 4), plane = static_cast<long long>(p.M) * p.N;
  float amax = 0.f;
  EPI_PRE
  for (long long q = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; q < groups; q += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int m = static_cast<int>(q / (p.N / 4)), n = static_cast<int>(q % (p.N / 4)) * 4;
    const int img = m / OHW;
    (void)img;
    const float* pp = p.part + static_cast<long long>(m) * p.N + n;
    float4 a4 = __ldg(reinterpret_cast<const float4*>(pp));
#pragma unroll
    for (int z = 1; z < KSPLIT; ++z) {
      const float4 b = __ldg(reinterpret_cast<const float4*>(pp + z * plane));
      a4.x += b.x; a4.y += b.y; a4.z += b.z; a4.w += b.w;
    }
    if (p.wun) {
      const float4 un = __ldg(reinterpret_cast<const float4*>(p.wun + n));
      a4.x *= un.x; a4.y *= un.y; a4.z *= un.z; a4.w *= un.w;
    }
    EPI_ROW
    float o[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) o[e] = epi(EPI_ARGS(e), p);
#if SPLITOUT
    __half h[4], l[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      amax = fmaxf(amax, fabsf(o[e]));
      h[e] = __float2half_rn(o[e]);
      l[e] = __float2half_rn(o[e] - __half2float(h[e]));
    }
    *reinterpret_cast<uint4*>(yo + (long long)m * p.ldo + p.coff + n) = make_uint4(pack2(h[0], h[1]), pack2(h[2], h[3]), pack2(l[0], l[1]), pack2(l[2], l[3]));
#else
    *reinterpret_cast<float4*>(yo + (long long)m * p.ldo + p.coff + n) = make_float4(o[0], o[1], o[2], o[3]);
#endif
  }
  if (amax > 65000.f && p.flag) *p.flag = 1;
}
)CG";

CUfunction tc2r_kernel(int ks, const Epilogue& e, bool split_out) {
  // the tc2 source's prefix (parameters, epilogue function and slot macros) with the reduction body
  Tc2Config c{64, 64, 32, 32, 16, 1};
  c.ks = ks;  // KSPLIT
  const std::string full = tc2_source(c, kGemm, false, e, false, split_out);
  return jit::kernel(full.substr(0, full.find("#define WARPS_M")) + kTc2Reduce, "tc2r");
}

void tc2r_launch(CUfunction f, const Params& p, cudaStream_t s) {
  const long long groups = static_cast<long long>(p.M) * (p.N / 4);
  if (!groups) return;
  const unsigned blocks = static_cast<unsigned>(std::min<long long>((groups + 255) / 256, 4096));
  void* args[] = {const_cast<Params*>(&p)};
  CU(cuLaunchKernel(f, blocks, 1, 1, 256, 1, 1, 0, s, args, nullptr));
}

void tc2_split_weights(const float* w_dev, int N, int K, void** il, int* Kp, int scale_exp, float** unscale, bool kn, bool hi_only, bool tiled) {
  if (tiled && !hi_only) throw std::invalid_argument("tc2: tiled weights require FP16");
  int kp = (K + 31) / 32 * 32;
  std::vector<float> w(static_cast<size_t>(N) * K);
  if (cudaMemcpy(w.data(), w_dev, w.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("tc2_split_weights: copy");
  if (kn) {  // [K][N] -> [N][K]
    std::vector<float> t(w.size());
#pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k) t[static_cast<size_t>(n) * K + k] = w[static_cast<size_t>(k) * N + n];
    w.swap(t);
  }
  std::vector<__half> h(static_cast<size_t>(N) * kp * (hi_only ? 1 : 2), __float2half_rn(0.f));
  std::vector<float> un(N, 1.f);
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; ++n) {
    if (scale_exp < 0) continue;
    float mx = 0.f;
    for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(w[static_cast<size_t>(n) * K + k]));
    if (mx == 0.f) continue;
    int e;
    std::frexp(mx, &e);  // mx in [2^(e-1), 2^e)
    int sh = scale_exp - e;
    for (int k = 0; k < K; ++k) w[static_cast<size_t>(n) * K + k] = std::ldexp(w[static_cast<size_t>(n) * K + k], sh);
    un[n] = std::ldexp(1.f, -sh);
  }
  if (scale_exp >= 0 && unscale) {
    if (cudaMalloc(unscale, N * sizeof(float)) != cudaSuccess) throw std::runtime_error("tc2_split_weights: alloc");
    cudaMemcpy(*unscale, un.data(), N * sizeof(float), cudaMemcpyHostToDevice);
  }
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      float v = w[static_cast<size_t>(n) * K + k];
      __half a = __float2half_rn(v);
      if (hi_only) {  // [N][Kp / 8][hi8]
        const size_t dst = tiled ? (static_cast<size_t>(k / 32) * N + n) * 32 + (k & 31) : static_cast<size_t>(n) * kp + k;
        h[dst] = a;
        continue;
      }
      size_t base = (static_cast<size_t>(n) * (kp / 4) + k / 4) * 8 + (k & 3);
      h[base] = a;
      h[base + 4] = __float2half_rn(v - __half2float(a));
    }
  if (cudaMalloc(il, h.size() * 2) != cudaSuccess) throw std::runtime_error("tc2_split_weights: alloc");
  cudaMemcpy(*il, h.data(), h.size() * 2, cudaMemcpyHostToDevice);
  *Kp = kp;
}

int pick_loader(const Params& p) {
  if (p.N % 4 || p.ldo % 4 || p.coff % 4) return -1;
  bool pointwise = p.KH == 1 && p.KW == 1 && p.sh == 1 && p.sw == 1 && p.ph == 0 && p.pw == 0 && p.OH == p.H && p.OW == p.W;
  if (p.C % 8 == 0) return pointwise ? kGemm : kConv;
  return kScalar;
}

}  // namespace cg
