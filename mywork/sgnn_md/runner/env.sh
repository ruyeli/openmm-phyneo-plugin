# Source me. Sets a task-owned scratch dir and the isolated torch runtime (Codex's, read-only).
# Every location below can be overridden by exporting the variable first (needed on another cluster).
TORCH_RT=${SGNN_TORCH_RUNTIME:-/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204/hex_slab_350K_sgnn/torch_runtime}
export OPENMM_TORCH_PLUGIN_DIR=${OPENMM_TORCH_PLUGIN_DIR:-$TORCH_RT/local_plugin}
SCRATCH_ROOT=${SGNN_SCRATCH_ROOT:-/mnt/home/rli10/tmp}
SGNN_SCRATCH=$(mktemp -d "$SCRATCH_ROOT/sgnn-md-${SLURM_JOB_ID:-nojob}.XXXXXXXX")
trap 'rm -rf -- "$SGNN_SCRATCH"' EXIT
export TMPDIR="$SGNN_SCRATCH" TMP="$SGNN_SCRATCH" TEMP="$SGNN_SCRATCH" MPLCONFIGDIR="$SGNN_SCRATCH/mpl"
export CUDA_CACHE_PATH="$SGNN_SCRATCH/cuda" OPENMM_CACHE_DIR="$SGNN_SCRATCH" PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} OPENBLAS_NUM_THREADS=1
DMFF_PY=${DMFF_PY:-/mnt/home/rli10/miniforge3/envs/dmff/bin/python}
OMM_PY=${OMM_PY:-/mnt/home/rli10/miniforge3/envs/phyneo_env/bin/python}
RUNNER_DIR=${SGNN_RUNNER_DIR:-/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runner}
# PHYNEO_RUNTIME (production runtime directory with continue_md.py) is read by run_sgnn_md.py.
torch_env() { PYTHONPATH="$TORCH_RT" LD_LIBRARY_PATH="$TORCH_RT/OpenMM.libs/lib:$TORCH_RT/torch/lib:${LD_LIBRARY_PATH:-}" "$@"; }
