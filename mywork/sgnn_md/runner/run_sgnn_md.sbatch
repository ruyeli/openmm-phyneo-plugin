#!/usr/bin/env bash
#SBATCH --job-name=sgnn_md
#SBATCH --account=co_jyeo1_neural
#SBATCH --partition=alpha
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runs/slurm-%j.out
# Usage: sbatch run_sgnn_md.sbatch start --model DIR --pdb PDB --xml XML --state STATE --temperature T --length-ps L ...
#        sbatch run_sgnn_md.sbatch continue RUN_DIR --additional-ps L
# All arguments are passed to run_sgnn_md.py. SIGUSR1 90 s before the time limit stops cleanly.
#SBATCH --signal=B:USR1@90
set -euo pipefail
ulimit -c 0
# Slurm runs a spooled copy of this script, so locate env.sh through SGNN_RUNNER_DIR (default: alpha path).
source "${SGNN_RUNNER_DIR:-/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runner}/env.sh"
torch_env "$OMM_PY" -Bu "$RUNNER_DIR/run_sgnn_md.py" "$@" &
pid=$!
trap 'kill -USR1 $pid 2>/dev/null' USR1
wait $pid || wait $pid
