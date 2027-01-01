#!/usr/bin/env bash
# Native Linux build for Volta. CUDA 12.9 supports host compilers up to GCC 14.
set -euo pipefail
cd "$(dirname "$0")"
cuda=${IV100_CUDA_PATH:-${CUDA_HOME:-}}
if [[ -z "$cuda" ]]; then
  nvcc=${CUDACXX:-$(command -v nvcc || true)}
  if [[ -n "$nvcc" ]]; then
    cuda=$(dirname "$(dirname "$(readlink -f "$nvcc")")")
  elif command -v update-alternatives >/dev/null; then
    cuda=$(update-alternatives --query cuda-12 2>/dev/null | awk '/^Value: / {print $2}' || true)
  fi
fi
if [[ -z "$cuda" || ! -x "$cuda/bin/nvcc" ]]; then
  echo "CUDA toolkit not found. Set IV100_CUDA_PATH to the CUDA 12.9 toolkit root." >&2
  exit 1
fi
cxx=${CXX:-g++-14}
flags=${CUDAFLAGS:-}

# glibc >= 2.41 declares six C23 math functions noexcept. CUDA 12.9 predates that
# change. Match the declarations only in the build tree, leaving the SDK intact.
if printf '#if __GLIBC_PREREQ(2,41)\nnew_math\n#endif\n' | "$cxx" -include features.h -x c++ -E -P - | grep -qx new_math; then
  inc="$PWD/build/cuda-include"
  mkdir -p "$inc"
  cp -au "$cuda/include/." "$inc/"
  if grep -Eq '^extern .* (sinpi|cospi|rsqrt)f?\((float|double) x\);$' "$inc/crt/math_functions.h"; then
    sed -Ei '/^extern .* (sinpi|cospi|rsqrt)f?\((float|double) x\);$/s/;$/ noexcept;/' "$inc/crt/math_functions.h"
  fi
  flags="-I\"$inc\" $flags"
fi

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_CUDA_HOST_COMPILER="$cxx" \
  -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCMAKE_CUDA_FLAGS="$flags"
cmake --build build --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-6}" "$@"
