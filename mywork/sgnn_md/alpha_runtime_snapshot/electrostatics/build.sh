#!/usr/bin/env bash
# Fresh source-only overlay; includes both prior CUDA fixes. Does not install.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
env_dir="${PHYNEO_ENV_PREFIX:-${CONDA_PREFIX:?Activate phyneo_env}}"
export TMPDIR="$here/tmp"
mkdir -p "$TMPDIR"
"$env_dir/bin/cmake" -S "$here" -B "$here/build" -DCMAKE_BUILD_TYPE=Release \
    -DOPENMM_DIR="$env_dir" -DCMAKE_CXX_COMPILER="${CXX:-$env_dir/bin/x86_64-conda-linux-gnu-g++}"
"$env_dir/bin/cmake" --build "$here/build" -j2
