#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
env_dir="${PHYNEO_ENV_PREFIX:-${CONDA_PREFIX:-}}"
if [[ -z "$env_dir" ]]; then
  echo 'Activate phyneo_env or set PHYNEO_ENV_PREFIX before building.' >&2
  exit 1
fi
cuda_compiler="${CUDACXX:-$(command -v nvcc)}"
cxx_compiler="${CXX:-$env_dir/bin/x86_64-conda-linux-gnu-g++}"
build_dir="${PHYNEO_BUILD_DIR:-$here/build}"
mkdir -p "$build_dir"
build_dir="$(cd "$build_dir" && pwd)"
export TMPDIR="$build_dir/tmp"
mkdir -p "$TMPDIR"
"$env_dir/bin/cmake" -S "$here" -B "$build_dir" \
  -DOPENMM_DIR="$env_dir" \
  -DPOCKETFFT_INCLUDE_DIR="$here/vendor" \
  -DCMAKE_CXX_COMPILER="$cxx_compiler" \
  -DCMAKE_CUDA_COMPILER="$cuda_compiler" \
  -DCMAKE_CUDA_HOST_COMPILER="$cxx_compiler" \
  -DCMAKE_CUDA_ARCHITECTURES="${PHYNEO_CUDA_ARCHITECTURES:-native}" \
  -DNATIVE_DISPERSION_ALL_PAIRS="${PHYNEO_ALL_PAIRS:-OFF}" \
  -DNATIVE_DISPERSION_COMPLEX_FFT="${PHYNEO_COMPLEX_FFT:-OFF}"
"$env_dir/bin/cmake" --build "$build_dir" -j2
