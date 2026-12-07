#!/usr/bin/env bash
# Usage: prepare_model.sh CHECKPOINT.pickle PDB MODEL_DIR [STATE_XML]
# Exports the sGNN checkpoint (dmff, CPU JAX) and scripts the box model (torch). Run on a compute node.
set -euo pipefail
ulimit -c 0
source "$(dirname "$(realpath "$0")")/env.sh"
ckpt=$(realpath -e "$1"); pdb=$(realpath -e "$2"); model=$(realpath -m "$3")
state_args=(); if (( $# > 3 )); then state_args=(--state "$(realpath -e "$4")"); fi
JAX_PLATFORMS=cpu PYTHONPATH= "$DMFF_PY" -Bu "$RUNNER_DIR/export_sgnn.py" "$ckpt" "$pdb" "$model" "${state_args[@]}"
torch_env "$OMM_PY" -Bu "$RUNNER_DIR/script_sgnn.py" "$model"
