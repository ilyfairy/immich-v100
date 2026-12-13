// cgbench: fused-GEMM convolution kernels (src/cg.*) vs cuDNN FP32 NHWC on the layer shapes of det/rec.
#include <cudnn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "cg.h"
#include "jit.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)
#define CD(x) do { cudnnStatus_t e_ = (x); if (e_ != CUDNN_STATUS_SUCCESS) { std::printf("cuDNN %s: %s\n", #x, cudnnGetErrorString(e_)); std::exit(1); } } while (0)

struct Case { const char* name; int N, C, H, W, K, R, S, sh, sw, pt, pl, pb, pr; };

int main() {
  jit::set_cache_dir("build/jit_bench");
  const Case cases[] = {
      {"rec 1x1 512->1024 6x6x160", 6, 512, 6, 160, 1024, 1, 1, 1, 1, 0, 0, 0, 0},
      {"rec 1x1 1024->512 6x6x160", 6, 1024, 6, 160, 512, 1, 1, 1, 1, 0, 0, 0, 0},
      {"rec 1x1 768->1536 6x3x160", 6, 768, 3, 160, 1536, 1, 1, 1, 1, 0, 0, 0, 0},
      {"rec 1x1 1536->768 6x3x160", 6, 1536, 3, 160, 768, 1, 1, 1, 1, 0, 0, 0, 0},
      {"rec 1x1 256->512 6x12x160", 6, 256, 12, 160, 512, 1, 1, 1, 1, 0, 0, 0, 0},
      {"rec 1x1 128->256 6x12x160", 6, 128, 12, 160, 256, 1, 1, 1, 1, 0, 0, 0, 0},
      {"rec 1x1 512->1024 1x6x160", 1, 512, 6, 160, 1024, 1, 1, 1, 1, 0, 0, 0, 0},
      {"rec 3x3s2 128->64 6x24x320", 6, 128, 24, 320, 64, 3, 3, 2, 2, 1, 1, 1, 1},
      {"rec 2x2 64->32 6x24x320 SU", 6, 64, 24, 320, 32, 2, 2, 1, 1, 0, 0, 1, 1},
      {"rec 3x3s2 3->64 6x48x640", 6, 3, 48, 640, 64, 3, 3, 2, 2, 1, 1, 1, 1},
      {"det 3x3 256->64 184x248", 1, 256, 184, 248, 64, 3, 3, 1, 1, 1, 1, 1, 1},
      {"det 7x7 32->32 184x248", 1, 32, 184, 248, 32, 7, 7, 1, 1, 3, 3, 3, 3},
      {"det 5x5 32->32 184x248", 1, 32, 184, 248, 32, 5, 5, 1, 1, 2, 2, 2, 2},
      {"det 7x1 32->32 184x248", 1, 32, 184, 248, 32, 7, 1, 1, 1, 3, 0, 3, 0},
      {"det 2x2 64->32 368x496 SU", 1, 64, 368, 496, 32, 2, 2, 1, 1, 0, 0, 1, 1},
      {"det 3x3s2 128->64 368x496", 1, 128, 368, 496, 64, 3, 3, 2, 2, 1, 1, 1, 1},
      {"det 1x1 512->1024 46x62", 1, 512, 46, 62, 1024, 1, 1, 1, 1, 0, 0, 0, 0},
      {"det 1x1 128->256 184x248", 1, 128, 184, 248, 256, 1, 1, 1, 1, 0, 0, 0, 0},
      {"det 1x1 896->1792 23x31", 1, 896, 23, 31, 1792, 1, 1, 1, 1, 0, 0, 0, 0},
      {"det 1x1 32->64 184x248", 1, 32, 184, 248, 64, 1, 1, 1, 1, 0, 0, 0, 0},
  };
  cudnnHandle_t dnn;
  CD(cudnnCreate(&dnn));
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> U(-1.f, 1.f);
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  // best of 5 rounds of `iters` runs (other GPU users, e.g. desktop streaming, add noise)
  auto timeit = [&](auto&& fn) {
    float best = 1e30f, t = 0.f;
    for (int r = 0; r < 5; ++r) {
      CK(cudaEventRecord(e0));
      for (int i = 0; i < 30; ++i) fn();
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      CK(cudaEventElapsedTime(&t, e0, e1));
      best = std::min(best, t);
    }
    return best;
  };
  void* ws = nullptr;
  size_t ws_cap = 512u << 20;
  CK(cudaMalloc(&ws, ws_cap));
  const char* filt = std::getenv("CGBENCH_FILTER");
  const bool tc_only = std::getenv("CGBENCH_TC_ONLY") != nullptr;
  for (const Case& c : cases) {
    if (filt && !std::strstr(c.name, filt)) continue;
    int OH = (c.H + c.pt + c.pb - c.R) / c.sh + 1, OW = (c.W + c.pl + c.pr - c.S) / c.sw + 1;
    int HP = c.H + c.pt + c.pb, WP = c.W + c.pl + c.pr;
    size_t nx = size_t(c.N) * c.H * c.W * c.C, nxp = size_t(c.N) * HP * WP * c.C, nw = size_t(c.K) * c.R * c.S * c.C,
           ny = size_t(c.N) * OH * OW * c.K;
    std::vector<float> x(nx), xp(nxp, 0.f), w(nw);
    for (auto& v : x) v = U(rng);
    for (auto& v : w) v = U(rng) * 0.05f;
    for (int n = 0; n < c.N; ++n)
      for (int h = 0; h < c.H; ++h)
        for (int ww = 0; ww < c.W; ++ww)
          for (int ch = 0; ch < c.C; ++ch)
            xp[((size_t(n) * HP + h + c.pt) * WP + ww + c.pl) * c.C + ch] = x[((size_t(n) * c.H + h) * c.W + ww) * c.C + ch];
    float *dx, *dxp, *dw, *dy, *dr;
    CK(cudaMalloc(&dx, nx * 4)); CK(cudaMalloc(&dxp, nxp * 4)); CK(cudaMalloc(&dw, nw * 4));
    CK(cudaMalloc(&dy, ny * 4)); CK(cudaMalloc(&dr, ny * 4));
    CK(cudaMemcpy(dx, x.data(), nx * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dxp, xp.data(), nxp * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, w.data(), nw * 4, cudaMemcpyHostToDevice));
    // cuDNN on the explicitly padded input
    cudnnTensorDescriptor_t xd, yd;
    cudnnFilterDescriptor_t wd;
    cudnnConvolutionDescriptor_t cd;
    CD(cudnnCreateTensorDescriptor(&xd)); CD(cudnnCreateTensorDescriptor(&yd));
    CD(cudnnCreateFilterDescriptor(&wd)); CD(cudnnCreateConvolutionDescriptor(&cd));
    CD(cudnnSetTensor4dDescriptor(xd, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, c.N, c.C, HP, WP));
    CD(cudnnSetFilter4dDescriptor(wd, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC, c.K, c.C, c.R, c.S));
    CD(cudnnSetConvolution2dDescriptor(cd, 0, 0, c.sh, c.sw, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CD(cudnnSetTensor4dDescriptor(yd, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, c.N, c.K, OH, OW));
    int got = 0;
    cudnnConvolutionFwdAlgoPerf_t perf[16];
    CD(cudnnFindConvolutionForwardAlgorithmEx(dnn, xd, dxp, wd, dw, cd, yd, dr, 16, &got, perf, ws, ws_cap));
    int pick = -1;
    for (int q = 0; q < got && pick < 0; ++q)
      if (perf[q].status == CUDNN_STATUS_SUCCESS && perf[q].determinism == CUDNN_DETERMINISTIC) pick = q;
    float one = 1.f, zero = 0.f, ms = 0.f;
    const int iters = 30;
    auto conv = [&] { CD(cudnnConvolutionForward(dnn, &one, xd, dxp, wd, dw, cd, perf[pick].algo, ws, perf[pick].memory, &zero, yd, dr)); };
    conv();
    ms = timeit([&] { conv(); });
    double gf = 2.0 * ny * c.R * c.S * c.C / 1e9;
    double t_dnn = ms / iters;
    std::vector<float> ref(ny), out(ny);
    CK(cudaMemcpy(ref.data(), dr, ny * 4, cudaMemcpyDeviceToHost));
    double rmax = 0;
    for (float v : ref) rmax = std::max(rmax, double(std::fabs(v)));
    std::printf("%-30s %7.2f GF  cuDNN algo %d %.3f ms (%.1f TF)\n", c.name, gf, int(perf[pick].algo), t_dnn, gf / t_dnn);
    cg::Params p;
    p.x = dx; p.w = dw; p.y = dy;
    p.M = c.N * OH * OW; p.N = c.K; p.K = c.R * c.S * c.C;
    p.C = c.C; p.H = c.H; p.W = c.W; p.OH = OH; p.OW = OW; p.KH = c.R; p.KW = c.S; p.sh = c.sh; p.sw = c.sw;
    p.ph = c.pt; p.pw = c.pl; p.ldo = c.K;
    int ld = cg::pick_loader(p);
    cg::Epilogue epi = cg::Epilogue::identity();
    double best = 1e9;
    for (int ci = 0; ci < (tc_only ? 1 : cg::kNumConfigs); ++ci) {
      const cg::Config& cfg = cg::kConfigs[ci];
      CUfunction f = cg::kernel(cfg, static_cast<cg::Loader>(ld), false, epi);
      CK(cudaMemset(dy, 0, ny * 4));
      cg::launch(f, cfg, p, nullptr);
      ms = timeit([&] { cg::launch(f, cfg, p, nullptr); });
      CK(cudaMemcpy(out.data(), dy, ny * 4, cudaMemcpyDeviceToHost));
      double dmax = 0;
      for (size_t i = 0; i < ny; ++i) dmax = std::max(dmax, double(std::fabs(out[i] - ref[i])));
      double t = ms / iters;
      best = std::min(best, t);
      std::printf("    cg %3dx%-3d loader %d  %.3f ms (%.1f TF)  max|diff|/max|ref| %.2e\n", cfg.bm, cfg.bn, ld, t, gf / t, dmax / rmax);
    }
    std::printf("    best %.3f ms = %.2fx cuDNN\n", best, t_dnn / best);
    {  // tensor-core 3xFP16 kernels (tc2) + accuracy against an FP64 reference on sampled outputs
      int tl = cg::tc_pick_loader(p);
      int* dflag; CK(cudaMalloc(&dflag, 4)); CK(cudaMemset(dflag, 0, 4));
      std::vector<float> t2o(ny, 0.f);
      double t2best = 1e9;
      {
        void* il;
        cg::Params q2 = p;
        const char* wse = std::getenv("CG_TC2_SCALE");
        float* wun = nullptr;
        cg::tc2_split_weights(dw, c.K, p.K, &il, &q2.Kp, wse ? std::atoi(wse) : -1, &wun);
        q2.wh = il; q2.flag = dflag;
        q2.wun = wun;
        for (int ci = 0; ci < cg::kNumTc2Configs; ++ci) {
          const cg::Tc2Config& cfg = cg::kTc2Configs[ci];
          CUfunction f = cg::tc2_kernel(cfg, static_cast<cg::Loader>(tl), false, cg::Epilogue::identity());
          CK(cudaMemset(dy, 0, ny * 4));
          cg::tc2_launch(f, cfg, q2, nullptr);
          CK(cudaGetLastError());
          ms = timeit([&] { cg::tc2_launch(f, cfg, q2, nullptr); });
          double t = ms / iters;
          if (t < t2best) { t2best = t; CK(cudaMemcpy(t2o.data(), dy, ny * 4, cudaMemcpyDeviceToHost)); }
          std::printf("    tc2 %3dx%-3d w%dx%d k%d loader %d  %.3f ms (%.1f TF)\n", cfg.bm, cfg.bn, cfg.wm, cfg.wn, cfg.bk, tl, t, gf / t);
        }
        cudaFree(il);
        if (wun) cudaFree(wun);
      }
      // FP64 reference on sampled outputs: relative error (|out - ref64| / sum|terms|) for cuDNN, cg, tc2
      std::uniform_int_distribution<size_t> pick(0, ny - 1);
      double e_dnn = 0, e_cg = 0, m_dnn = 0, m_cg = 0, e_t2 = 0, m_t2 = 0;
      int ns = 3000;
      for (int sidx = 0; sidx < ns; ++sidx) {
        size_t o = pick(rng);
        int ko = static_cast<int>(o % c.K);
        size_t pix = o / c.K;
        int n = static_cast<int>(pix / (OH * OW)), rem = static_cast<int>(pix % (OH * OW)), oh = rem / OW, ow = rem % OW;
        double s = 0, sa = 0;
        for (int r = 0; r < c.R; ++r)
          for (int t2 = 0; t2 < c.S; ++t2) {
            int ih = oh * c.sh - c.pt + r, iw = ow * c.sw - c.pl + t2;
            if (ih < 0 || ih >= c.H || iw < 0 || iw >= c.W) continue;
            for (int ch = 0; ch < c.C; ++ch) {
              double v = double(x[((size_t(n) * c.H + ih) * c.W + iw) * c.C + ch]) * w[((size_t(ko) * c.R + r) * c.S + t2) * c.C + ch];
              s += v; sa += std::fabs(v);
            }
          }
        if (sa == 0) continue;
        double a = std::fabs(ref[o] - s) / sa, b = std::fabs(out[o] - s) / sa;
        double d2 = std::fabs(t2o[o] - s) / sa;
        e_t2 += d2 * d2; m_t2 = std::max(m_t2, d2);
        e_dnn += a * a; e_cg += b * b;
        m_dnn = std::max(m_dnn, a); m_cg = std::max(m_cg, b);
      }
      int flag = 0; CK(cudaMemcpy(&flag, dflag, 4, cudaMemcpyDeviceToHost));
      std::printf("    tc2 best %.3f ms = %.2fx cuDNN | err vs fp64 (rms/max of |d|/sum|terms|): cudnn %.1e/%.1e cg %.1e/%.1e tc2 %.1e/%.1e%s\n",
                  t2best, t_dnn / t2best, std::sqrt(e_dnn / ns), m_dnn, std::sqrt(e_cg / ns), m_cg, std::sqrt(e_t2 / ns), m_t2, flag ? " OVERFLOW" : "");
      cudaFree(dflag);
    }
    if (std::string(c.name).find("768->1536") != std::string::npos || std::string(c.name).find("1024->512 6x") != std::string::npos) {
      // epilogue cost: bias + GELU(erf) like rec, runtime constants vs baked literals
      cg::Epilogue g;
      g.nslot = 2; g.mode[0] = cg::ACC; g.mode[1] = cg::CHAN;
      k2::Instr I[] = {{k2::LOAD, 0, 0, 0, 0, 0}, {k2::LOAD, 1, 1, 0, 0, 0}, {k2::ADD, 2, 0, 1, 0, 0}, {k2::CONST, 3, 0, 0, 1.41421354f, 0},
                       {k2::DIV, 4, 2, 3, 0, 0}, {k2::ERF, 5, 4, 0, 0, 0}, {k2::CONST, 6, 0, 0, 1.f, 0}, {k2::ADD, 7, 5, 6, 0, 0},
                       {k2::MUL, 8, 2, 7, 0, 0}, {k2::CONST, 9, 0, 0, 0.5f, 0}, {k2::MUL, 10, 8, 9, 0, 0}};
      g.ninstr = 11; for (int j = 0; j < 11; ++j) g.ins[j] = I[j]; g.result = 10;
      float* bias; CK(cudaMalloc(&bias, c.K * 4)); CK(cudaMemset(bias, 0, c.K * 4));
      cg::Params q = p; q.in[1] = bias; cg::set_constants(q, g);
      for (int bake = 0; bake < 2; ++bake)
        for (int ci : {1, 2}) {
          const cg::Config& cfg = cg::kConfigs[ci];
          CUfunction f = cg::kernel(cfg, static_cast<cg::Loader>(ld), false, g, bake != 0);
          cg::launch(f, cfg, q, nullptr);
          ms = timeit([&] { cg::launch(f, cfg, q, nullptr); });
          std::printf("    gelu epilogue %s cfg %dx%d: %.3f ms\n", bake ? "baked  " : "runtime", cfg.bm, cfg.bn, ms / iters);
        }
      cudaFree(bias);
    }
    cudnnDestroyTensorDescriptor(xd); cudnnDestroyTensorDescriptor(yd); cudnnDestroyFilterDescriptor(wd); cudnnDestroyConvolutionDescriptor(cd);
    cudaFree(dx); cudaFree(dxp); cudaFree(dw); cudaFree(dy); cudaFree(dr);
  }
  return 0;
}
