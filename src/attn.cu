// Fused self-attention on tensor cores (flash-attention style) with FP32-accurate products: every product is
// computed as hi*hi + hi*lo + lo*hi of an fp16 split (3xFP16 on mma.sync.m8n8k4, as in the tc2 GEMM), each k16 step in
// a zeroed accumulator added to the FP32 sum with round-to-nearest. The [T, T] score matrix never leaves the chip.
//
// In packed mode the linear layers supply and consume contiguous FP16. QK and PV accumulate directly
// into FP32; PV uses the Volta row-major B layout so V never needs a separate transpose or buffer.
// One warp owns 32 query rows; a block of kWarps warps shares double-buffered K / V^T tiles in shared memory (the next
// tile is fetched into registers a share per inner iteration and stored behind the compute: one barrier per tile).
// Both A operands stay in registers: Q (split once; lane = query row = A-fragment row) and P, rebuilt from the S
// accumulators with two shuffles per k4 unit (the C fragments of lanes L and L ^ 2 hold exactly rows L and L ^ 2). The
// online softmax works on the C fragments (two rows per lane, each split over lanes L and L ^ 2) and rescales O only
// when a row max of the warp grows. The inner loop stays rolled: unrolled over a tile, the body (~56 KB of SASS) thrashes
// the instruction cache. With few query tiles (T = 729: 96 blocks for 80 SMs) the key range is also split over blocks,
// merged by attn_merge_k. K (scaled by qs * ks) and V^T come pre-split from attn_split_k / attn_split_vt.
// V100, CLIP SO400M (T = 729, H = 16, D = 72): ~245 us per layer vs ~390 us for tc2 GEMMs around an unfused softmax.
#include "attn.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <type_traits>
#include <stdexcept>
#include <string>

namespace k2 {
namespace {

// Five warps cover 160 queries. With 729 tokens and 16 heads the packed path
// launches 5 * 16 blocks, one per V100 SM without splitting the key range.
template <bool Fast> constexpr int kWarps = Fast ? 5 : 4;
constexpr int kKeys = 32;       // keys per tile
constexpr int kKU = kKeys / 4;  // k4 units per key tile (P / V^T operands)

__device__ __forceinline__ unsigned pack2(__half a, __half b) {
  return static_cast<unsigned>(__half_as_ushort(a)) | (static_cast<unsigned>(__half_as_ushort(b)) << 16);
}
// [hi4 | lo4] unit of four floats (the tc2 operand format)
__device__ __forceinline__ uint4 split4(float a, float b, float c, float d) {
  const __half h0 = __float2half_rn(a), h1 = __float2half_rn(b), h2 = __float2half_rn(c), h3 = __float2half_rn(d);
  const __half l0 = __float2half_rn(a - __half2float(h0)), l1 = __float2half_rn(b - __half2float(h1));
  const __half l2 = __float2half_rn(c - __half2float(h2)), l3 = __float2half_rn(d - __half2float(h3));
  return make_uint4(pack2(h0, h1), pack2(h2, h3), pack2(l0, l1), pack2(l2, l3));
}
__device__ __forceinline__ void mma0(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  const float z = 0.f;
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%12,%12,%12,%12,%12,%12,%12,%12};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(z));
}
__device__ __forceinline__ void mma1(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
// 3xFP16 product of one k4 unit into t: a = A fragment (this lane's row), b = B fragment
template <bool First>
__device__ __forceinline__ void mma3(float (&t)[8], const uint4& a, const uint4& b) {
  if (First) mma0(t, a.x, a.y, b.x, b.y);  // Ah.Bh
  else mma1(t, a.x, a.y, b.x, b.y);
  mma1(t, a.x, a.y, b.z, b.w);  // Ah.Bl
  mma1(t, a.z, a.w, b.x, b.y);  // Al.Bh
}

__device__ __forceinline__ void mma_row(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void check_range(float x, float y, float z, float w, int* flag) {
  const float peak = fmaxf(fmaxf(fabsf(x), fabsf(y)), fmaxf(fabsf(z), fabsf(w)));
  if (peak > 65000.f && flag) *flag = 1;
}

// C fragment of a 32 x 8 tile (tc2 epilogue mapping): element e is at row (e & 2) + (lane & ~2), column c_col
__device__ __forceinline__ int c_col(int lane, int e) { return (lane & 2) + (e & 5); }

template <int D, bool Fast>
__global__ void __launch_bounds__(32 * kWarps<Fast>) attn_tc_k(const float* __restrict__ qkv, const void* __restrict__ ksg,
                                                         const void* __restrict__ vtg, float* __restrict__ out, float2* __restrict__ ml,
                                                         int T, int H, int kpu, int tpu, int tiles_per_split, float scale, int* flag) {
  static_assert(D % 8 == 0, "head dim");
  static_assert(!Fast || D == 72, "packed tiles use 18 contiguous groups of four halves per row");
  constexpr int kGN = Fast ? 4 : 2;
  constexpr int kIt = kKeys / (8 * kGN);
  using Unit = std::conditional_t<Fast, uint2, uint4>;
  constexpr int bytes = sizeof(Unit);
  constexpr int DU = D / 4;                // k4 units along the head dim
  constexpr int DG = D / 8;                // 8-column groups of O
  constexpr int JC = DG % 3 == 0 ? 3 : 2;  // O groups per P V pass (accumulator registers)
  static_assert(DG % JC == 0, "O group chunks");
  constexpr int RK = DU * bytes + (DU % 8 == 0 ? bytes : 0);  // bytes per K row (not 0 mod 128: conflict-free fragment loads)
  constexpr int RV = (kKU + 1) * bytes;        // bytes per V^T row (padded to 16 mod 128)
  constexpr int KB = kKeys * RK, VB = Fast ? KB : D * RV;            // bytes per K / V^T tile
  constexpr int NK = kKeys * DU, NI = NK + D * kKU;      // units per tile (K, then V or V^T)
  constexpr int PF = (NI + 32 * kWarps<Fast> * kIt - 1) / (32 * kWarps<Fast> * kIt);  // items per thread per inner iteration
  __shared__ __align__(16) unsigned char sm[2 * (KB + VB)];  // double-buffered [key][DU] K and [dim][kKU] V^T tiles

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int h = blockIdx.y;
  const int ld = 3 * H * D;
  const int row0 = blockIdx.x * 32 * kWarps<Fast> + warp * 32;
  const int qrow = row0 + lane;                         // this lane's A row
  const int brow = (lane >> 4) * 4 + (lane & 3);        // B-fragment row within an 8-row group
  const bool hi_half = (lane & 2) != 0;                 // lane holds columns 2, 3 (else 0, 1) of each k4 unit

  // Q row, split (rows past T are zero); K carries qs * ks
  Unit q[DU];
  if constexpr (Fast) {
    const uint2* qg = reinterpret_cast<const uint2*>(qkv) + (static_cast<size_t>(qrow) * ld + h * D) / 4;
#pragma unroll
    for (int u = 0; u < DU; ++u) q[u] = qrow < T ? __ldg(qg + u) : make_uint2(0, 0);
  } else {
    const float4* qg = reinterpret_cast<const float4*>(qkv + static_cast<size_t>(qrow) * ld + h * D);
#pragma unroll
    for (int u = 0; u < DU; ++u) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (qrow < T) v = __ldg(qg + u);
      q[u] = split4(v.x, v.y, v.z, v.w);
    }
  }
  const Unit* kg = Fast ? nullptr : static_cast<const Unit*>(ksg) + static_cast<size_t>(h) * T * kpu;
  const Unit* vg = Fast ? nullptr : static_cast<const Unit*>(vtg) + static_cast<size_t>(h) * D * tpu;

  float o[DG][8];
#pragma unroll
  for (int j = 0; j < DG; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) o[j][e] = 0.f;
  float m_run[2] = {-CUDART_INF_F, -CUDART_INF_F};  // rows (lane & ~2) and (lane & ~2) + 2
  float l_run[2] = {0.f, 0.f};              // this lane's share of the row sums

  // key range of this split (blockIdx.z); with several splits `out` holds per-split O / l and ml the (max, sum) of
  // each row, combined by attn_merge_k
  const int kbeg = blockIdx.z * tiles_per_split * kKeys, kend = min(T, kbeg + tiles_per_split * kKeys);
  // Four elements of K followed by V (packed) or V^T (split); zero-fill tails.
  auto fetch = [&](int k0, int n) -> Unit {
    Unit v{};
    if constexpr (Fast) {
      const int token = k0 + (n % NK) / DU;
      const int offset = (1 + n / NK) * H * DU + h * DU + n % DU;
      if (n < NI && token < T) v = __ldg(reinterpret_cast<const uint2*>(qkv) + static_cast<size_t>(token) * (ld / 4) + offset);
    } else if (n < NK) {
      const int r = n / DU, key = k0 + r;
      if (key < T) v = __ldg(kg + static_cast<size_t>(key) * kpu + (n - r * DU));
    } else if (n < NI) {
      const int m = n - NK, d = m / kKU, g = k0 / 4 + m % kKU;
      if (g < tpu) v = __ldg(vg + static_cast<size_t>(d) * tpu + g);
    }
    return v;
  };
  auto place = [&](unsigned char* buf, int n, const Unit& v) {
    if constexpr (Fast) {
      if (n < NI) reinterpret_cast<Unit*>(buf)[n] = v;
    } else if (n < NK) {
      const int r = n / DU;
      *reinterpret_cast<Unit*>(buf + r * RK + (n - r * DU) * bytes) = v;
    } else if (n < NI) {
      const int m = n - NK;
      *reinterpret_cast<Unit*>(buf + KB + (m / kKU) * RV + (m % kKU) * bytes) = v;
    }
  };
  for (int n = tid; n < NI; n += 32 * kWarps<Fast>) place(sm, n, fetch(kbeg, n));
  __syncthreads();
  int buf = 0;
  for (int k0 = kbeg; k0 < kend; k0 += kKeys, buf ^= 1) {
    const unsigned char* Ks = sm + buf * (KB + VB);
    const unsigned char* Vt = Ks + KB;
    unsigned char* nxt = sm + (buf ^ 1) * (KB + VB);
    const bool more = k0 + kKeys < kend;  // the next tile is fetched into the other buffer, a share per group
    // ---- kGN * 8 keys per iteration (a rolled loop: the unrolled body stays small for the instruction cache) ----
    const int ng = min(kIt, (kend - k0 + 8 * kGN - 1) / (8 * kGN));
#pragma unroll 1
    for (int g = 0; g < ng; ++g) {
      const int kk = k0 + g * 8 * kGN;
      Unit pf[PF];
      if (more) {
#pragma unroll
        for (int c = 0; c < PF; ++c) pf[c] = fetch(k0 + kKeys, (g * PF + c) * 32 * kWarps<Fast> + tid);
      }
      // S = Q K^T for 32 rows x 8 kGN keys, k16 steps in zeroed accumulators
      float s[kGN][8];
#pragma unroll
      for (int jg = 0; jg < kGN; ++jg) {
        const unsigned char* kb = Ks + ((g * kGN + jg) * 8 + brow) * RK;
#pragma unroll
        for (int u0 = 0; u0 < DU; u0 += 4) {
          float t[8];
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            if (u0 + c >= DU) break;
            const Unit b = *reinterpret_cast<const Unit*>(kb + (u0 + c) * bytes);
            if constexpr (Fast) {
              if (u0 + c == 0) mma0(s[jg], q[0].x, q[0].y, b.x, b.y);
              else mma1(s[jg], q[u0 + c].x, q[u0 + c].y, b.x, b.y);
            } else if (c == 0) mma3<true>(t, q[u0], b);
            else mma3<false>(t, q[u0 + c], b);
          }
          if constexpr (!Fast) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s[jg][e] = u0 == 0 ? t[e] : s[jg][e] + t[e];
          }
        }
      }
      if constexpr (Fast) {
#pragma unroll
        for (int jg = 0; jg < kGN; ++jg)
#pragma unroll
          for (int e = 0; e < 8; ++e) s[jg][e] *= scale;
      }
      // online softmax on the C fragments (element e belongs to this lane's row (e >> 1) & 1)
      if (kk + 8 * kGN > T) {
#pragma unroll
        for (int jg = 0; jg < kGN; ++jg)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            if (kk + jg * 8 + c_col(lane, e) >= T) s[jg][e] = -CUDART_INF_F;
      }
      float mx[2] = {m_run[0], m_run[1]};
#pragma unroll
      for (int jg = 0; jg < kGN; ++jg)
#pragma unroll
        for (int e = 0; e < 8; ++e) mx[(e >> 1) & 1] = fmaxf(mx[(e >> 1) & 1], s[jg][e]);
#pragma unroll
      for (int r = 0; r < 2; ++r) mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      // rescale only when some row max of the warp grew (alpha = 0 on the first iteration: m_run = -inf)
      if (__any_sync(0xffffffffu, mx[0] > m_run[0] || mx[1] > m_run[1])) {
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          alpha[r] = expf(m_run[r] - mx[r]);
          l_run[r] *= alpha[r];
          m_run[r] = mx[r];
        }
#pragma unroll
        for (int j = 0; j < DG; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e) o[j][e] *= alpha[(e >> 1) & 1];
      }
#pragma unroll
      for (int jg = 0; jg < kGN; ++jg)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float z = s[jg][e] - m_run[(e >> 1) & 1];
          s[jg][e] = Fast ? __expf(z) : expf(z);
          l_run[(e >> 1) & 1] += s[jg][e];
        }
      // P as A fragments. k4 unit u = group u / 2, elements (u & 1) * 4 + 0..3: the column pair (lane & 2) + {0, 1} of
      // rows lane & ~2 (elements 0, 1) and (lane & ~2) + 2 (elements 2, 3). The lane keeps the pair of row `lane` and
      // swaps the other with lane ^ 2, which holds the other half of row `lane`.
      uint4 p[2 * kGN];
#pragma unroll
      for (int u = 0; u < 2 * kGN; ++u) {
        const float* sv = s[u >> 1] + (u & 1) * 4;
        const __half h0 = __float2half_rn(sv[0]), h1 = __float2half_rn(sv[1]), h2 = __float2half_rn(sv[2]), h3 = __float2half_rn(sv[3]);
        const unsigned hr0 = pack2(h0, h1), hr1 = pack2(h2, h3);
        const unsigned lr0 = pack2(__float2half_rn(sv[0] - __half2float(h0)), __float2half_rn(sv[1] - __half2float(h1)));
        const unsigned lr1 = pack2(__float2half_rn(sv[2] - __half2float(h2)), __float2half_rn(sv[3] - __half2float(h3)));
        const unsigned hk = hi_half ? hr1 : hr0, lk = hi_half ? lr1 : lr0;
        const unsigned hx = __shfl_xor_sync(0xffffffffu, hi_half ? hr0 : hr1, 2);
        const unsigned lx = __shfl_xor_sync(0xffffffffu, hi_half ? lr0 : lr1, 2);
        p[u] = hi_half ? make_uint4(hx, hk, lx, lk) : make_uint4(hk, hx, lk, lx);
      }
      // O += P V (k = 8 kGN in zeroed accumulators)
      const unsigned char* vb = Vt + brow * RV + g * 2 * bytes * kGN;
#pragma unroll
      for (int j0 = 0; j0 < DG; j0 += JC) {
        float t[JC][8];
#pragma unroll
        for (int c = 0; c < 2 * kGN; ++c)
#pragma unroll
          for (int jj = 0; jj < JC; ++jj) {
            if constexpr (Fast) {
              // m8n8k4 row.row B: lane % 4 selects a token; each half warp loads four channels.
              const int row = g * 8 * kGN + c * 4 + (lane & 3);
              const uint2 b = reinterpret_cast<const uint2*>(Vt)[row * DU + 2 * (j0 + jj) + (lane >> 4)];
              mma_row(o[j0 + jj], p[c].x, p[c].y, b.x, b.y);
            } else {
              const uint4 b = *reinterpret_cast<const uint4*>(vb + (j0 + jj) * 8 * RV + c * bytes);
              if (c == 0) mma3<true>(t[jj], p[0], b);
              else mma3<false>(t[jj], p[c], b);
            }
          }
        if constexpr (!Fast) {
#pragma unroll
          for (int jj = 0; jj < JC; ++jj)
#pragma unroll
            for (int e = 0; e < 8; ++e) o[j0 + jj][e] += t[jj][e];
        }
      }
      if (more) {
#pragma unroll
        for (int c = 0; c < PF; ++c) place(nxt, (g * PF + c) * 32 * kWarps<Fast> + tid, pf[c]);
      }
    }
    __syncthreads();  // next tile in place, this one free
  }

  // ---- out = O / l (row sum = this lane's share + lane ^ 2's) ----
  float inv[2], lsum[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    lsum[r] = l_run[r] + __shfl_xor_sync(0xffffffffu, l_run[r], 2);
    inv[r] = 1.f / lsum[r];
  }
  if (ml && (lane & 2) == 0)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = row0 + lane + 2 * r;
      if (row < T) ml[(static_cast<size_t>(blockIdx.z) * H + h) * T + row] = make_float2(m_run[r], lsum[r]);
    }
  out += static_cast<size_t>(blockIdx.z) * T * H * D;
  float* og = out + h * D + (lane & 2);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = row0 + (lane & ~2) + 2 * r;
    if (row >= T) continue;
    float* orow = og + static_cast<size_t>(row) * H * D;
#pragma unroll
    for (int j = 0; j < DG; ++j) {
      if (Fast && !ml) {
        const float x = o[j][2 * r] * inv[r], y = o[j][2 * r + 1] * inv[r];
        const float z = o[j][4 + 2 * r] * inv[r], w = o[j][5 + 2 * r] * inv[r];
        check_range(x, y, z, w, flag);
        auto dst = reinterpret_cast<__half2*>(out) + (orow - out) / 2 + j * 4;
        dst[0] = __floats2half2_rn(x, y);
        dst[2] = __floats2half2_rn(z, w);
        continue;
      }
      *reinterpret_cast<float2*>(orow + j * 8) = make_float2(o[j][2 * r] * inv[r], o[j][2 * r + 1] * inv[r]);
      *reinterpret_cast<float2*>(orow + j * 8 + 4) = make_float2(o[j][4 + 2 * r] * inv[r], o[j][5 + 2 * r] * inv[r]);
    }
  }
}

// out[row, :] = sum over splits of w_s O_s, w_s = l_s exp(m_s - M) / sum_s' l_s' exp(m_s' - M)
__global__ void attn_merge_k(const float4* __restrict__ part, const float2* __restrict__ ml, float4* __restrict__ out, int T, int H, int D4,
                             int splits, bool packed, int* flag) {
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;  // [row][h][d4]
  const int64_t n = static_cast<int64_t>(T) * H * D4;
  if (i >= n) return;
  const int h = static_cast<int>((i / D4) % H), row = static_cast<int>(i / (static_cast<int64_t>(D4) * H));
  float M = -CUDART_INF_F;
  for (int s = 0; s < splits; ++s) M = fmaxf(M, ml[(static_cast<size_t>(s) * H + h) * T + row].x);
  float wsum = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s = 0; s < splits; ++s) {
    const float2 v = ml[(static_cast<size_t>(s) * H + h) * T + row];
    const float w = v.y * expf(v.x - M);
    const float4 o = part[s * n + i];
    wsum += w;
    acc.x += w * o.x; acc.y += w * o.y; acc.z += w * o.z; acc.w += w * o.w;
  }
  const float inv = 1.f / wsum;
  if (packed) {
    const float x = acc.x * inv, y = acc.y * inv, z = acc.z * inv, w = acc.w * inv;
    check_range(x, y, z, w, flag);
    reinterpret_cast<__half2*>(out)[2 * i] = __floats2half2_rn(x, y);
    reinterpret_cast<__half2*>(out)[2 * i + 1] = __floats2half2_rn(z, w);
  } else out[i] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

// Key splits per query tile: fewest (waves x (tiles per split + fixed cost of a block)), the fixed cost being the
// Q load, the first tile, the output and the merge (about 3 tiles' worth, measured on CLIP T = 729)
template <int D, bool Fast>
int pick_splits(int T, int H) {
  static const int slots = [] {  // blocks the device runs at once
    int dev = 0, sms = 0, per = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, attn_tc_k<D, Fast>, 32 * kWarps<Fast>, 0);
    return std::max(1, sms * per);
  }();
  const int tiles = (T + kKeys - 1) / kKeys, qb = (T + 32 * kWarps<Fast> - 1) / (32 * kWarps<Fast>);
  int best = 1;
  long long best_cost = -1;
  for (int sp = 1; sp <= 8 && sp <= tiles; ++sp) {
    const int tps = (tiles + sp - 1) / sp, n = (tiles + tps - 1) / tps;
    const long long waves = (static_cast<long long>(qb) * H * n + slots - 1) / slots, cost = waves * (tps + 3);
    if (best_cost < 0 || cost < best_cost) { best_cost = cost; best = n; }
  }
  return best;
}

template <int D, bool Fast>
void launch(const float* qkv, const void* ks, const void* vt, float* out, void* ws, int splits, int T, int H, int kp, int tp, cudaStream_t s, float scale = 1.f, int* flag = nullptr) {
  if (splits <= 0) splits = pick_splits<D, Fast>(T, H);
  const int tiles = (T + kKeys - 1) / kKeys, tps = (tiles + splits - 1) / splits;
  splits = (tiles + tps - 1) / tps;
  dim3 grid((T + 32 * kWarps<Fast> - 1) / (32 * kWarps<Fast>), H, splits);
  float* part = splits > 1 ? static_cast<float*>(ws) : out;
  float2* ml = splits > 1 ? reinterpret_cast<float2*>(part + static_cast<size_t>(splits) * T * H * D) : nullptr;
  attn_tc_k<D, Fast><<<grid, 32 * kWarps<Fast>, 0, s>>>(qkv, ks, vt, part, ml, T, H, kp / 4, tp / 4, tps, scale, flag);
  if (splits > 1) {
    const int64_t n = static_cast<int64_t>(T) * H * D / 4;
    attn_merge_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(reinterpret_cast<const float4*>(part), ml, reinterpret_cast<float4*>(out), T, H,
                                                                       D / 4, splits, Fast, flag);
  }
}

}  // namespace

bool attention_tc_supported(int head_dim) { return head_dim == 72 || head_dim == 64; }

size_t attention_tc_workspace(int splits, int T, int H, int D) {
  if (splits <= 0) splits = 8;  // automatic: at most 8
  return splits > 1 ? static_cast<size_t>(splits) * T * H * (D * 4 + 8) : 0;
}

void attention_tc(const float* qkv, const void* ks, const void* vt, float* out, void* ws, int splits, int T, int H, int D, int kp, int tp,
                  cudaStream_t s) {
  switch (D) {
    case 72: launch<72, false>(qkv, ks, vt, out, ws, splits, T, H, kp, tp, s); break;
    case 64: launch<64, false>(qkv, ks, vt, out, ws, splits, T, H, kp, tp, s); break;
    default: throw std::runtime_error("attention_tc: head dim " + std::to_string(D));
  }
}

void attention_packed(const void* qkv, void* out, void* ws, int splits, int T, int H, float scale, int* flag, cudaStream_t s) {
  launch<72, true>(static_cast<const float*>(qkv), nullptr, nullptr, static_cast<float*>(out), ws, splits, T, H, 0, 0, s, scale, flag);
}

}  // namespace k2
