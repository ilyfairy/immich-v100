// numpy-exact helpers shared by the pipelines (Immich's host code is numpy; results must round the same way).
#pragma once
#include <cstdint>

namespace iv100 {

// numpy's float32 add-reduce over a contiguous axis (pairwise_sum in loops_utils.h.src): sequential below 8
// elements, 8 interleaved partial sums up to 128, halves (rounded to a multiple of 8) above. Checked against
// numpy 2.5 on random rows.
inline float numpy_sum(const float* a, int64_t n) {
  if (n < 8) {
    float r = 0.f;
    for (int64_t i = 0; i < n; ++i) r += a[i];
    return r;
  }
  if (n <= 128) {
    float r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    int64_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  int64_t n2 = n / 2;
  n2 -= n2 % 8;
  return numpy_sum(a, n2) + numpy_sum(a + n2, n - n2);
}

// A function of numpy's own OpenBLAS (libscipy_openblas64_*.dll: ILP64, "scipy_" prefix and "64_" suffix, e.g.
// "scipy_dgesdd64_"), found via IV100_LAPACK_DLL (a file or a directory) or next to this module; nullptr when the
// library is not there (callers fall back to their own arithmetic). numpy's BLAS / LAPACK kernels decide roundings
// (DYNAMIC_ARCH), so calling the same library is what makes the results bit-exact.
void* numpy_blas_symbol(const char* name);

}  // namespace iv100
