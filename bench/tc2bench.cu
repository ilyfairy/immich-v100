// tc2bench: the tc2 tensor-core kernel on det / rec layer shapes, every configuration (time, registers, spills).
// Outputs of all configurations must be bit-identical to the first one's (results do not depend on the tiling).
// TC2_CFGS="bm,bn,wm,wn,bk,minb[,late]];..." overrides the configuration list, CGBENCH_FILTER selects shapes by substring,
// TC2_LOADER forces a loader (3: the input is pre-split on the host). TC2_PREC=n: precision tier n (cg::Tc2Config::prec,
// candidates cg::kTc2PConfigs; 7 selects packed CLIP GEMMs).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "cg.h"
#include "jit.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

struct Case { const char* name; int N, C, H, W, K, R, S, sh, sw, pt, pl; bool pro; };

int main() {
  jit::set_cache_dir("build/jit_bench");
  const Case cases[] = {
      {"rec 1x1 512->1024 6x6x160", 6, 512, 6, 160, 1024, 1, 1, 1, 1, 0, 0, false},
      {"rec 1x1 1024->512 6x6x160", 6, 1024, 6, 160, 512, 1, 1, 1, 1, 0, 0, false},
      {"rec 1x1 768->1536 6x3x160", 6, 768, 3, 160, 1536, 1, 1, 1, 1, 0, 0, false},
      {"rec 1x1 1536->768 6x3x160", 6, 1536, 3, 160, 768, 1, 1, 1, 1, 0, 0, false},
      {"rec 1x1 1024->512 6x6x320", 6, 1024, 6, 320, 512, 1, 1, 1, 1, 0, 0, false},
      {"rec 1x1 1536->768 6x3x320", 6, 1536, 3, 320, 768, 1, 1, 1, 1, 0, 0, false},
      {"rec 1x1 256->512 6x12x160", 6, 256, 12, 160, 512, 1, 1, 1, 1, 0, 0, false},
      {"rec 3x3s2 128->64 6x24x320", 6, 128, 24, 320, 64, 3, 3, 2, 2, 1, 1, false},
      {"rec 3x3s2 3->64 6x48x640", 6, 3, 48, 640, 64, 3, 3, 2, 2, 1, 1, false},
      {"det 3x3 256->64 184x248", 1, 256, 184, 248, 64, 3, 3, 1, 1, 1, 1, false},
      {"det 7x7 32->32 184x248", 1, 32, 184, 248, 32, 7, 7, 1, 1, 3, 3, false},
      {"det 3x3s2 128->64 368x496", 1, 128, 368, 496, 64, 3, 3, 2, 2, 1, 1, false},
      {"det 1x1 128->256 184x248", 1, 128, 184, 248, 256, 1, 1, 1, 1, 0, 0, false},
      {"det 1x1 256->128 184x248 SE", 1, 256, 184, 248, 128, 1, 1, 1, 1, 0, 0, true},
      {"det 1x1 512->1024 46x62", 1, 512, 46, 62, 1024, 1, 1, 1, 1, 0, 0, false},
      // CLIP SO400M linear layers (T = 729 rows; TC2_LOADER=3 as in the model), and 8x the rows (enough blocks for
      // any tile size: the per-tile efficiency without wave quantization)
      {"clip qkv 1152->3456 729", 1, 1152, 1, 729, 3456, 1, 1, 1, 1, 0, 0, false},
      {"clip proj 1152->1152 729", 1, 1152, 1, 729, 1152, 1, 1, 1, 1, 0, 0, false},
      {"clip fc1 1152->4304 729", 1, 1152, 1, 729, 4304, 1, 1, 1, 1, 0, 0, false},
      {"clip fc2 4304->1152 729", 1, 4304, 1, 729, 1152, 1, 1, 1, 1, 0, 0, false},
      {"clip8 qkv 1152->3456 5832", 1, 1152, 1, 5832, 3456, 1, 1, 1, 1, 0, 0, false},
      {"clip8 fc2 4304->1152 5832", 1, 4304, 1, 5832, 1152, 1, 1, 1, 1, 0, 0, false},
  };
  const int prec = std::getenv("TC2_PREC") ? std::atoi(std::getenv("TC2_PREC")) : 0;
  std::vector<cg::Tc2Config> cfgs = prec ? std::vector<cg::Tc2Config>(cg::kTc2PConfigs, cg::kTc2PConfigs + cg::kNumTc2PConfigs)
                                         : std::vector<cg::Tc2Config>(cg::kTc2Configs, cg::kTc2Configs + cg::kNumTc2Configs);
  if (prec == cg::kPackedGemm)
    cfgs.insert(cfgs.end(), {cg::kClipWide, cg::kClipNarrow, cg::kClipQuery, cg::kClipExpand, cg::kClipReduce, cg::kClipParallel});
  if (const char* e = std::getenv("TC2_CFGS")) {
    cfgs.clear();
    std::string s = e;
    size_t pos = 0;
    while (pos < s.size()) {
      size_t q = s.find(';', pos);
      std::string it = s.substr(pos, q == std::string::npos ? std::string::npos : q - pos);
      cg::Tc2Config c{};
      if (std::sscanf(it.c_str(), "%d,%d,%d,%d,%d,%d,%d", &c.bm, &c.bn, &c.wm, &c.wn, &c.bk, &c.minb, &c.late) >= 6) cfgs.push_back(c);
      if (q == std::string::npos) break;
      pos = q + 1;
    }
  }
  for (auto& c : cfgs) c.prec = prec;
  const char* filt = std::getenv("CGBENCH_FILTER");
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> U(-1.f, 1.f);
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  auto timeit = [&](auto&& fn) {
    float best = 1e30f, t = 0.f;
    for (int r = 0; r < 7; ++r) {
      CK(cudaEventRecord(e0));
      for (int i = 0; i < 20; ++i) fn();
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      CK(cudaEventElapsedTime(&t, e0, e1));
      best = std::min(best, t);
    }
    return best / 20;
  };
  {  // warm-up: bring the clocks up from idle before the first measurement
    float* t;
    CK(cudaMalloc(&t, 64 << 20));
    cudaEventRecord(e0);
    for (int i = 0; i < 400; ++i) CK(cudaMemsetAsync(t, i, 64 << 20));
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaFree(t);
  }
  double tot = 0;
  int mism = 0;
  for (const Case& c : cases) {
    if (prec == cg::kPackedGemm && std::strncmp(c.name, "clip", 4)) continue;
    if (filt && !std::strstr(c.name, filt)) continue;
    const int OH = (c.H + 2 * c.pt - c.R) / c.sh + 1, OW = (c.W + 2 * c.pl - c.S) / c.sw + 1;
    const size_t nx = size_t(c.N) * c.H * c.W * c.C, nw = size_t(c.K) * c.R * c.S * c.C, ny = size_t(c.N) * OH * OW * c.K;
    std::vector<float> x(nx), w(nw), xs(size_t(c.N) * c.C);
    for (auto& v : x) v = U(rng) * 4.f;
    for (auto& v : w) v = U(rng) * 0.05f;
    for (auto& v : xs) v = 0.5f + 0.5f * U(rng);
    float *dx, *dw, *dy, *dxs;
    int* dflag;
    CK(cudaMalloc(&dx, nx * 4)); CK(cudaMalloc(&dw, nw * 4)); CK(cudaMalloc(&dy, ny * 4)); CK(cudaMalloc(&dxs, xs.size() * 4));
    CK(cudaMalloc(&dflag, 4)); CK(cudaMemset(dflag, 0, 4));
    CK(cudaMemcpy(dx, x.data(), nx * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, w.data(), nw * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dxs, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice));
    cg::Params p;
    p.x = dx; p.w = dw; p.y = dy; p.xs = c.pro ? dxs : nullptr;
    p.M = c.N * OH * OW; p.N = c.K; p.K = c.R * c.S * c.C;
    p.C = c.C; p.H = c.H; p.W = c.W; p.OH = OH; p.OW = OW; p.KH = c.R; p.KW = c.S; p.sh = c.sh; p.sw = c.sw;
    p.ph = c.pt; p.pw = c.pl; p.ldo = c.K; p.flag = dflag;
    void* il = nullptr;
    float* wun = nullptr;
    cg::tc2_split_weights(dw, c.K, p.K, &il, &p.Kp, 12, &wun, false, prec & 1, prec == cg::kPackedGemm);
    p.wh = il; p.wun = wun;
    const int tl = std::getenv("TC2_LOADER") ? std::atoi(std::getenv("TC2_LOADER")) : cg::tc_pick_loader(p);
    if (tl == cg::kGemmSplit) {  // the input as a split_out producer writes it: per 4 floats [hi4 | lo4] fp16
      std::vector<__half> hs(nx * 2);
      for (size_t u = 0; u < nx / 4; ++u)
        for (int e = 0; e < 4; ++e) {
          const float v = x[u * 4 + e];
          const __half h = __float2half_rn(v);
          if (prec == cg::kPackedGemm) {
            hs[u * 4 + e] = h;
          } else {
            hs[u * 8 + e] = h;
            hs[u * 8 + 4 + e] = __float2half_rn(v - __half2float(h));
          }
        }
      CK(cudaMemcpy(dx, hs.data(), nx * 4, cudaMemcpyHostToDevice));
    }
    const double gf = 2.0 * ny * c.R * c.S * c.C / 1e9;
    std::printf("%-30s %6.2f GF loader %d\n", c.name, gf, tl);
    std::vector<float> first(ny), no(ny);
    bool have_first = false;
    double best = 1e9;
    for (const cg::Tc2Config& cf : cfgs) {
      if (cf.bm % cf.wm || cf.bn % cf.wn) continue;
      CUfunction fn = cg::tc2_kernel(cf, static_cast<cg::Loader>(tl), c.pro, cg::Epilogue::identity());
      CK(cudaMemset(dy, 0xff, ny * 4));
      cg::tc2_launch(fn, cf, p, nullptr);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(no.data(), dy, ny * 4, cudaMemcpyDeviceToHost));
      const double tn = timeit([&] { cg::tc2_launch(fn, cf, p, nullptr); });
      int regs = 0, lmem = 0;
      cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
      cuFuncGetAttribute(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
      best = std::min(best, tn);
      if (!have_first) { first = no; have_first = true; }
      const bool same = std::memcmp(first.data(), no.data(), ny * 4) == 0;
      if (!same) ++mism;
      if (!same && std::getenv("TC2_DIFF")) {  // where outputs differ from the first configuration's
        size_t nd = 0, shown = 0;
        double md = 0.0;
        for (size_t i = 0; i < ny; ++i) {
          if (first[i] == no[i]) continue;
          ++nd;
          md = std::max(md, std::fabs(static_cast<double>(first[i]) - no[i]) / (std::fabs(first[i]) + 1e-2));
          if (shown++ < 12) std::printf("    diff m %zu n %zu: %.6g vs %.6g\n", i / c.K, i % c.K, first[i], no[i]);
        }
        std::printf("    %zu of %zu differ, max rel %.3e\n", nd, ny, md);
      }
      std::printf("  %3dx%-3d w%dx%d k%d%s b%d r%3d%s  %.3f ms (%5.1f TF)  %s\n", cf.bm, cf.bn, cf.wm, cf.wn, cf.bk, cf.late ? "L" : " ", cf.minb, regs,
                  lmem ? " SPILL" : "      ", tn, gf / tn, same ? "" : "MISMATCH");
    }
    std::printf("  best %.3f ms (%.1f TF)\n", best, gf / best);
    tot += best;
    int flag = 0;
    CK(cudaMemcpy(&flag, dflag, 4, cudaMemcpyDeviceToHost));
    if (flag) std::printf("  (overflow flag set)\n");
    cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaFree(dxs); cudaFree(dflag); cudaFree(il); cudaFree(wun);
  }
  std::printf("sum of best %.3f ms, %d configurations differing from the first\n", tot, mism);
  return 0;
}
