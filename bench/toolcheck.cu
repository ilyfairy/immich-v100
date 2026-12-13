// Toolchain check + practical V100 ceilings: HGEMM tensor-core throughput, device memory bandwidth,
// and one cuDNN FP16 NHWC convolution from the detection backbone.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdio>
#include <cstdlib>

#define CK(x) do { auto e = (x); if (e != cudaSuccess) { std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)
#define CB(x) do { auto e = (x); if (e != CUBLAS_STATUS_SUCCESS) { std::printf("cuBLAS %s @%d: %d\n", #x, __LINE__, (int)e); std::exit(1); } } while (0)
#define CD(x) do { auto e = (x); if (e != CUDNN_STATUS_SUCCESS) { std::printf("cuDNN %s @%d: %s\n", #x, __LINE__, cudnnGetErrorString(e)); std::exit(1); } } while (0)

template <class F> float time_ms(F f, int iters) {
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  for (int i = 0; i < 3; ++i) f();
  CK(cudaEventRecord(a));
  for (int i = 0; i < iters; ++i) f();
  CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
  float ms; CK(cudaEventElapsedTime(&ms, a, b));
  return ms / iters;
}

int main() {
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  std::printf("GPU: %s  sm_%d%d  SMs=%d  clock=%.0f MHz  mem=%.1f GB  cuDNN %zu  cuBLAS ok\n", p.name, p.major, p.minor,
              p.multiProcessorCount, p.clockRate / 1e3, p.totalGlobalMem / 1e9, cudnnGetVersion());

  // 1) HGEMM on tensor cores (FP16 in/out, FP32 accumulate like most conv kernels)
  cublasHandle_t h; CB(cublasCreate(&h));
  CB(cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH));
  for (int n : {1024, 4096, 8192}) {
    __half *A, *B, *C; size_t sz = (size_t)n * n * sizeof(__half);
    CK(cudaMalloc(&A, sz)); CK(cudaMalloc(&B, sz)); CK(cudaMalloc(&C, sz));
    CK(cudaMemset(A, 0, sz)); CK(cudaMemset(B, 0, sz));
    float one = 1.f, zero = 0.f;
    float ms = time_ms([&] {
      CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, CUDA_R_16F, n, B, CUDA_R_16F, n, &zero, C, CUDA_R_16F, n,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }, n >= 8192 ? 10 : 50);
    std::printf("HGEMM %5d^3 (fp32 acc): %7.3f ms  %6.1f TFLOPS\n", n, ms, 2.0 * n * n * n / ms / 1e9);
    CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
  }

  // 2) device-to-device bandwidth (read + write)
  {
    size_t sz = 1ull << 30; void *a, *b; CK(cudaMalloc(&a, sz)); CK(cudaMalloc(&b, sz));
    float ms = time_ms([&] { CK(cudaMemcpyAsync(b, a, sz, cudaMemcpyDeviceToDevice)); }, 20);
    std::printf("D2D copy 1 GiB: %.2f ms  %.0f GB/s (read+write)\n", ms, 2.0 * sz / ms / 1e6);
    CK(cudaFree(a)); CK(cudaFree(b));
  }

  // 3) cuDNN FP16 NHWC 3x3 conv, a mid-sized detection-backbone shape: 1x184x184x128 -> 128
  {
    cudnnHandle_t d; CD(cudnnCreate(&d));
    int N = 1, H = 184, W = 184, C = 128, K = 128, R = 3, S = 3;
    cudnnTensorDescriptor_t x, y; cudnnFilterDescriptor_t w; cudnnConvolutionDescriptor_t cv;
    CD(cudnnCreateTensorDescriptor(&x)); CD(cudnnCreateTensorDescriptor(&y));
    CD(cudnnCreateFilterDescriptor(&w)); CD(cudnnCreateConvolutionDescriptor(&cv));
    CD(cudnnSetTensor4dDescriptor(x, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, N, C, H, W));
    CD(cudnnSetFilter4dDescriptor(w, CUDNN_DATA_HALF, CUDNN_TENSOR_NHWC, K, C, R, S));
    CD(cudnnSetConvolution2dDescriptor(cv, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CD(cudnnSetConvolutionMathType(cv, CUDNN_TENSOR_OP_MATH));
    CD(cudnnSetTensor4dDescriptor(y, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, N, K, H, W));
    __half *X, *Wt, *Y; CK(cudaMalloc(&X, (size_t)N * H * W * C * 2)); CK(cudaMalloc(&Wt, (size_t)K * C * R * S * 2));
    CK(cudaMalloc(&Y, (size_t)N * H * W * K * 2));
    CK(cudaMemset(X, 0, (size_t)N * H * W * C * 2)); CK(cudaMemset(Wt, 0, (size_t)K * C * R * S * 2));
    int got = 0; cudnnConvolutionFwdAlgoPerf_t perf[8];
    CD(cudnnFindConvolutionForwardAlgorithm(d, x, w, cv, y, 8, &got, perf));
    size_t ws = perf[0].memory; void* wsp = nullptr; if (ws) CK(cudaMalloc(&wsp, ws));
    float a1 = 1.f, b0 = 0.f;
    float ms = time_ms([&] { CD(cudnnConvolutionForward(d, &a1, x, X, w, Wt, cv, perf[0].algo, wsp, ws, &b0, y, Y)); }, 100);
    double fl = 2.0 * N * H * W * K * C * R * S;
    std::printf("cuDNN conv 1x%dx%dx%d k%d 3x3 NHWC fp16: algo %d  %.3f ms  %.1f TFLOPS\n", H, W, C, K, (int)perf[0].algo, ms, fl / ms / 1e9);
  }
  std::printf("toolcheck OK\n");
  return 0;
}
