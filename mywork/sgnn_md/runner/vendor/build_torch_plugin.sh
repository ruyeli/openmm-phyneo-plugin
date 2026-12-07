#!/usr/bin/env bash
# Build OpenMM-Torch v1.5 against the exact OpenMM CUDA headers used by the slab.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "${1:?pass the OpenMM-Torch v1.5 source directory}")
scratch=$(mktemp -d /mnt/home/rli10/tmp/hex-torch-build.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TMP="$scratch" TEMP="$scratch"
cd "$scratch"
omm=/mnt/home/rli10/miniforge3/envs/phyneo_env
torch="$here/torch_runtime/torch"
dest="$here/torch_runtime/local_plugin"
mkdir -p "$dest"
cuda_src="$src/platforms/cuda/src"
common="$src/platforms/common/src"
"$omm/bin/cmake" -D CUDA_SOURCE_DIR="$cuda_src" -D CUDA_KERNELS_CPP="$PWD/CudaTorchKernelSources.cpp" -D CUDA_KERNELS_H="$PWD/CudaTorchKernelSources.h" -D CUDA_SOURCE_CLASS=CudaTorchKernelSources -P "$src/platforms/cuda/EncodeCUDAFiles.cmake"
"$omm/bin/cmake" -D KERNEL_SOURCE_DIR="$common" -D KERNELS_CPP="$PWD/CommonTorchKernelSources.cpp" -D KERNELS_H="$PWD/CommonTorchKernelSources.h" -D KERNEL_SOURCE_CLASS=CommonTorchKernelSources -P "$src/platforms/common/EncodeKernelFiles.cmake"
flags=(-std=c++17 -fPIC -O1 -g0 -I. -I"$omm/include" -I"$src/openmmapi/include" -I"$src/openmmapi/include/internal" -I"$src/serialization/include" -I"$src/platforms/cuda/include" -I"$cuda_src" -I"$common" -I"$torch/include" -I"$torch/include/torch/csrc/api/include" -I/usr/local/cuda/include)
links=(-L"$omm/lib" -L"$omm/lib/plugins" -L"$torch/lib" -lOpenMM -ltorch -ltorch_cpu -lc10)
for file in "$src"/openmmapi/src/*.cpp "$src"/serialization/src/*.cpp; do
    g++-13 "${flags[@]}" -c "$file"
done
g++-13 -shared -Wl,-soname,libOpenMMTorch.so *.o "${links[@]}" -o "$dest/libOpenMMTorch.so"
for file in "$cuda_src"/*.cpp "$common/CommonTorchKernels.cpp" ./*KernelSources.cpp; do
    g++-13 "${flags[@]}" -c "$file"
done
g++-13 -shared Cuda*.o Common*.o -L"$dest" -lOpenMMTorch "${links[@]}" -lOpenMMCUDA -ltorch_cuda -lc10_cuda -L/usr/local/cuda/lib64/stubs -lcuda -L"$here/torch_runtime/nvidia/cuda_runtime/lib" -l:libcudart.so.12 -o "$dest/libOpenMMTorchCUDA.so"
