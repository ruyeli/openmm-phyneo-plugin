#!/usr/bin/env bash
# Run inside an allocated GPU job. Outputs are kept separate from earlier reports.
set -euo pipefail
ulimit -c 0
printf 'host %s, Slurm job %s\n' "$(hostname)" "${SLURM_JOB_ID:-none}"
if [[ -z ${SLURM_JOB_ID:-} && $(hostname) == alpha* ]]; then
    echo "Use a compute allocation on alpha." >&2
    exit 1
fi
mode=${1:-validate}
if [[ ! "$mode" =~ ^(validate|bench|integration|mixed|slab|neighbors|profile|features|dispersion|grids)$ ]]; then
    echo 'Usage: bash run_checks.sh [validate|bench|integration|mixed|slab|neighbors|profile|features|dispersion|grids]' >&2
    exit 2
fi
cd "$(dirname "$0")"
scratch_root="${ATM_SCRATCH_ROOT:-$HOME/tmp}"
mkdir -p "$scratch_root"
scratch=$(mktemp -d "$scratch_root/phyneo_atm.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TMP="$scratch" TEMP="$scratch"
export CUDA_CACHE_PATH="$scratch/cuda" OPENMM_CACHE_DIR="$scratch" XDG_CACHE_HOME="$scratch/cache"
export MPLCONFIGDIR="$scratch/mpl"
export PYTHONDONTWRITEBYTECODE=1
: "${CONDA_PREFIX:?Activate phyneo_env first}"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-10}" OPENBLAS_NUM_THREADS=1
export OPENMM_CPU_THREADS="$OMP_NUM_THREADS"
out=$(mktemp -d "${ATM_RESULTS_ROOT:-$PWD}/results_local.XXXXXXXX")
printf 'Results in %s\n' "$out"

extra=()
if [[ "$mode" =~ ^(profile|features|dispersion|grids)$ ]]; then
    : "${SLURM_JOB_ID:?Use a GPU allocation for profiling}"
    compiler=${CXX:-"$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"}
    cuda=${CUDA_HOME:-"$(dirname "$(dirname "$(command -v nvcc)")")"}
    "$compiler" -O2 -std=c++17 -fPIC -shared tests/ProfileKernels.cpp -o "$TMPDIR/profile.so" \
        -I"$cuda/include" -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcupti
    extra=(-DATM_NATIVE_DISPERSION= -DCMAKE_CXX_COMPILER="$compiler")
fi
if [[ "$mode" =~ ^(neighbors|dispersion|grids)$ ]]; then
    : "${SLURM_JOB_ID:?Use a GPU allocation for neighbor tests}"
    : "${RT:?Set RT to the archived all_mixed_realfft directory}"
    export RT
    compiler=${CXX:-"$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"}
    arch=${ATM_CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sed -n '1s/\.//p')}
    extra=(-DATM_NATIVE_DISPERSION="$RT/native_dispersion" -DCMAKE_CUDA_ARCHITECTURES="$arch"
           -DCMAKE_CXX_COMPILER="$compiler" -DCMAKE_CUDA_HOST_COMPILER="$compiler")
    if [[ "$mode" == dispersion || "$mode" == grids ]]; then
        extra+=(-DATM_DEVICE_DISPERSION=ON)
    else
        extra+=(-DATM_DEVICE_DISPERSION=OFF)
    fi
fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOPENMM_DIR="$CONDA_PREFIX" "${extra[@]}"
cmake --build build --parallel "$OMP_NUM_THREADS"
ctest --test-dir build --output-on-failure
if [[ "$mode" =~ ^(slab|neighbors|profile|features|dispersion|grids)$ ]]; then
    : "${SLURM_JOB_ID:?Use a GPU allocation for the slab checks}"
    : "${SLAB:?Set SLAB to the archived slab_nvt_scripts directory}"
    : "${SGROOT:?Set SGROOT to the sgnn_train directory}"
    export SLAB
    runner="$SGROOT/claude_sgnn_md/runner"
    ckpt="$SGROOT/train_1204/run_257913/checkpoints/params_sgnn_epoch_05987.pickle"
    dmff_py=${DMFF_PY:-"$(dirname "$CONDA_PREFIX")/dmff/bin/python"}
    TORCH_RT=${TORCH_RT:-"$SGROOT/train_1204/hex_slab_350K_sgnn/torch_runtime"}
    torch_ld="$TORCH_RT/OpenMM.libs/lib:$TORCH_RT/torch/lib:${LD_LIBRARY_PATH:-}"
    temperatures=(450)
    if [[ "$mode" == slab || "$mode" == grids ]]; then
        (cd "$SLAB/inputs" && sha256sum -c SHA256SUMS)
        temperatures+=(350 400)
    else
        echo "591a722292ae089ae6834207896d1d80d4e245fe36f3eac6b874de1232803820  $SLAB/inputs/hex_slab_450K_last_frame.pdb" | sha256sum -c -
    fi
    echo "1e84a9f0278bbd75bf165943bf29a2757b68bc972e982eba3d034cfc03f5afd9  $ckpt" | sha256sum -c -
    for t in "${temperatures[@]}"; do
        model="$TMPDIR/ep05987_hex${t}K"
        JAX_PLATFORMS=cpu PYTHONPATH= "$dmff_py" -Bu "$runner/export_sgnn.py" "$ckpt" \
            "$SLAB"/inputs/hex_slab_${t}K_*.pdb "$model"
        PYTHONPATH="$TORCH_RT" LD_LIBRARY_PATH="$torch_ld" python -Bu "$runner/script_sgnn.py" "$model" --precision mixed
    done
    if [[ "$mode" == grids ]]; then
        python -Bu tests/grid_binding.py
        python -Bu tests/grid_sweep.py --out "$out/sweep.json"
        python -Bu tests/plot_grid_rule.py "$out"
        python -Bu tests/adaptive_grid.py --out "$out/adaptive.json"
        for t in 350 400 450; do
            LD_LIBRARY_PATH="$torch_ld" PYTHONPATH="$PWD:$TORCH_RT:$runner" \
                python -Bu sgnn_features.py "$TMPDIR/ep05987_hex${t}K" map_edges_split
            policies=(auto default)
            if [[ "$t" == 400 ]]; then policies=(default auto); fi
            for policy in "${policies[@]}"; do
                options=()
                if [[ "$policy" == auto ]]; then options+=(--dispersion-grid auto); fi
                OPENMM_TORCH_PLUGIN_DIR="$TORCH_RT/local_plugin" LD_LIBRARY_PATH="$torch_ld" \
                PYTHONPATH="$PWD:$TORCH_RT:$runner" python -Bu tests/slab_nvt.py "$t" mixed \
                    --warm --pair-margin --profile --blocks 10 --features map_edges_split \
                    --kernel fused --device-dispersion "${options[@]}" --out "$out/${policy}_$t.json"
            done
        done
        python -Bu tests/slab_grids.py "$out"
        exit 0
    fi
    if [[ "$mode" == dispersion ]]; then
        python -Bu tests/dispersion_450.py --mode grid --out "$out/grid.json"
        python -Bu tests/dispersion_450.py --mode cpu --out "$out/cpu.json"
        python -Bu tests/grid_convergence.py --out "$out/convergence.json"
        python -Bu tests/dispersion_450.py --mode device --out "$out/device.json"
        python -Bu tests/screen_fusion.py --out "$out/fusion.json"
        run_dispersion_slab() {
            local tag=$1 kernel=$2
            shift 2
            OPENMM_TORCH_PLUGIN_DIR="$TORCH_RT/local_plugin" LD_LIBRARY_PATH="$torch_ld" \
            PYTHONPATH="$PWD:$TORCH_RT:$runner" python -Bu tests/slab_nvt.py 450 mixed \
                --warm --pair-margin --profile --blocks 10 --features map_edges_split \
                --kernel "$kernel" "$@" --out "$out/$tag.json"
        }
        LD_LIBRARY_PATH="$torch_ld" PYTHONPATH="$PWD:$TORCH_RT:$runner" \
            python -Bu sgnn_features.py "$model" map_edges_split
        run_dispersion_slab rows rows --save-frames
        run_dispersion_slab device_base rows --device-dispersion
        python -Bu tests/validate_rows.py --fused --out "$out/validation.json"
        run_dispersion_slab fused fused
        run_dispersion_slab combined fused --device-dispersion
        for grid in 600 640 720; do
            run_dispersion_slab "fine$grid" fused --device-dispersion --dispersion-grid "$grid"
        done
        for grid in 720 640 600; do
            run_dispersion_slab "fine${grid}_repeat" fused --device-dispersion --dispersion-grid "$grid" --groups
        done
        run_dispersion_slab combined_repeat fused --device-dispersion --groups
        run_dispersion_slab rows_repeat rows --groups
        python -Bu tests/check_device_dispersion.py "$out"
        run_dispersion_slab nve_640 fused --device-dispersion --dispersion-grid 640 --energy-check
        run_dispersion_slab nve_rows rows --energy-check
        python -B tests/compare_dispersion.py "$out"
        exit 0
    fi
    if [[ "$mode" == features ]]; then
        original_ld=${LD_LIBRARY_PATH:-}
        export OPENMM_TORCH_PLUGIN_DIR="$TORCH_RT/local_plugin"
        export LD_LIBRARY_PATH="$torch_ld" PYTHONPATH="$PWD:$TORCH_RT:$runner"
        common=(--warm --pair-margin --profile --blocks 10)
        variants=(cast split reuse reuse_split map map_split reuse_edges map_edges map_edges_split)
        run_slab_features() {
            local label=$1 features=$2
            shift 2
            local atm=(mixed --kernel rows)
            if [[ $label == off* ]]; then atm=(off); fi
            python -Bu tests/slab_nvt.py 450 "${atm[@]}" "${common[@]}" --features "$features" \
                --out "$out/$label.json" "$@"
        }
        run_slab_features baseline box
        JAX_PLATFORMS=cpu LD_LIBRARY_PATH="$original_ld" PYTHONPATH= "$dmff_py" -Bu tests/feature_reference.py
        python -Bu sgnn_features.py "$model" "${variants[@]}"
        python -Bu tests/check_feature_layout.py --out "$out/layout.json"
        python -Bu tests/check_features.py --out "$out/validation.json" "${variants[@]}"
        run_slab_features reuse reuse
        run_slab_features reuse_edges reuse_edges
        run_slab_features map_edges_split map_edges_split
        run_slab_features off box
        run_slab_features off_fast map_edges_split
        run_slab_features off_fast_repeat map_edges_split --groups
        run_slab_features off_repeat box --groups
        run_slab_features map_edges_split_repeat map_edges_split --groups
        run_slab_features reuse_edges_repeat reuse_edges --groups
        run_slab_features baseline_repeat box --groups
        run_slab_features nve_fast map_edges_split --energy-check
        run_slab_features nve_baseline box --energy-check
        python -B tests/compare_features.py "$out"
        exit 0
    fi
    if [[ "$mode" == profile ]]; then
        original_ld=${LD_LIBRARY_PATH:-}
        export OPENMM_TORCH_PLUGIN_DIR="$TORCH_RT/local_plugin"
        export LD_LIBRARY_PATH="$torch_ld" PYTHONPATH="$PWD:$TORCH_RT:$runner"
        common=(--warm --pair-margin --profile --blocks 10)
        python -Bu tests/slab_nvt.py 450 off "${common[@]}" --out "$out/off.json"
        python -Bu tests/slab_nvt.py 450 mixed "${common[@]}" --out "$out/original.json"
        python -Bu tests/slab_nvt.py 450 mixed "${common[@]}" --kernel rows --out "$out/rows.json"
        LD_LIBRARY_PATH="$original_ld" PYTHONPATH="$PWD" python -Bu tests/validate_rows.py --out "$out/validation.json"
        python -Bu tests/slab_nvt.py 450 mixed "${common[@]}" --kernel rows --groups --out "$out/rows_repeat.json"
        python -Bu tests/slab_nvt.py 450 mixed "${common[@]}" --groups --out "$out/original_repeat.json"
        python -Bu tests/slab_nvt.py 450 off "${common[@]}" --groups --out "$out/off_repeat.json"
        python -Bu tests/slab_nvt.py 450 off "${common[@]}" --energy-check --out "$out/nve_off.json"
        python -Bu tests/slab_nvt.py 450 mixed "${common[@]}" --energy-check --out "$out/nve_original.json"
        python -Bu tests/slab_nvt.py 450 mixed "${common[@]}" --energy-check --kernel rows --out "$out/nve_rows.json"
        python -B tests/compare_profile.py "$out"
        exit 0
    fi
    if [[ "$mode" == neighbors ]]; then
        python -Bu tests/neighbors_static.py --search scan cell shared split tiles --out "$out/static.json"
        python -Bu tests/neighbors_pair.py --search scan shared split tiles --out "$out/pair.json"
        python -Bu tests/neighbors_pair.py --profile --search scan cell shared split tiles --out "$out/profile.json"
        export OPENMM_TORCH_PLUGIN_DIR="$TORCH_RT/local_plugin"
        export LD_LIBRARY_PATH="$torch_ld" PYTHONPATH="$PWD:$TORCH_RT:$runner"
        python -Bu tests/check_slab_torch.py --out "$out/torch_refresh.json"
        for strategy in scan cell shared split tiles; do
            python -Bu tests/slab_nvt.py 450 mixed --warm --blocks 10 --neighbors "$strategy" --out "$out/nvt_${strategy}.json"
        done
        for strategy in split shared cell; do
            python -Bu tests/slab_nvt.py 450 mixed --warm --blocks 10 --neighbors "$strategy" --out "$out/repeat_${strategy}.json"
        done
        python -Bu tests/check_tile_cutoff.py --out "$out/tile_cutoff.json"
        python -Bu tests/slab_nvt.py 450 mixed --warm --blocks 10 --neighbors cell --pair-margin --out "$out/margin_cell.json"
        python -B tests/compare_neighbors.py "$out"
        exit 0
    fi
    python -Bu tests/slab_layers.py --out "$out/layers.json"
    python -Bu tests/slab_atm.py --out "$out/atm.json"
    python -Bu tests/slab_atm.py --empty --out "$out/empty.json"
    export OPENMM_TORCH_PLUGIN_DIR="$TORCH_RT/local_plugin"
    export LD_LIBRARY_PATH="$torch_ld" PYTHONPATH="$PWD:$TORCH_RT:$runner"
    python -Bu tests/slab_stretch.py --out "$out/stretch.json"
    python -Bu tests/slab_nvt.py 450 mixed --blocks 20 --out "$out/nvt_450_mixed.json"
    python -Bu tests/slab_nvt.py 450 off --out "$out/nvt_450_off.json"
    python -Bu tests/slab_nvt.py 450 double --blocks 6 --out "$out/nvt_450_double.json"
    for t in 350 400; do
        python -Bu tests/slab_nvt.py "$t" mixed --out "$out/nvt_${t}_mixed.json"
        python -Bu tests/slab_nvt.py "$t" off --blocks 6 --out "$out/nvt_${t}_off.json"
        python -Bu tests/slab_nvt.py "$t" mixed --warm --blocks 4 --out "$out/warm_${t}_mixed.json"
    done
    python -B tests/plot_slab.py "$out"
    exit 0
fi
validation=validation.json
if [[ "$mode" == mixed || "$mode" == integration ]]; then
    : "${VAP_B2:?Set VAP_B2 to the archived vap_b2 directory}"
    : "${TORCH_RT:?Set TORCH_RT to the matching torch_runtime directory}"
fi
if [[ "$mode" == mixed ]]; then
    validation=double_regression.json
    for arithmetic in mixed double; do
        python -u tests/bench.py native --precision mixed --arithmetic "$arithmetic" \
            --rc .8 .9 1 1.2 --repeats 20 | tee "$out/static_$arithmetic.jsonl"
    done
fi
python -u tests/validate.py --platforms Reference CPU CUDA --mixed-smoke --out "$out/$validation"

if [[ "$mode" == bench ]]; then
    python -u tests/bench.py custom | tee "$out/custom.jsonl"
    python -u tests/bench.py native --platform CPU --rc .8 .9 1 1.2 --repeats 3 | tee "$out/cpu.jsonl"
    python -u tests/bench.py native --rc .8 .9 1 1.2 --repeats 20 | tee "$out/cuda.jsonl"
fi
if [[ "$mode" == mixed ]]; then
    python -u tests/mixed.py --frames --out "$out/validation.json"
elif [[ "$mode" == integration ]]; then
    python -u tests/cutoff_scan.py > "$out/cutoffs.jsonl"
fi
if [[ "$mode" == integration || "$mode" == mixed ]]; then
    export OPENMM_TORCH_PLUGIN_DIR="$TORCH_RT/local_plugin"
    export PYTHONPATH="$PYTHONPATH:$TORCH_RT"
    export LD_LIBRARY_PATH="$TORCH_RT/OpenMM.libs/lib:$TORCH_RT/torch/lib:${LD_LIBRARY_PATH:-}"
fi
if [[ "$mode" == mixed ]]; then
    for variant in mixed_1.0 double_1.0 mixed_0.9 mixed_1.2 mixed_0.8 double_0; do
        python -u tests/system_bench.py npt "${variant#*_}" --arithmetic "${variant%_*}" \
            --out "$out/npt_$variant.json"
    done
    python -u tests/system_bench.py nve 1 --nve-ps 20 --arithmetic mixed --out "$out/nve_20ps_1.0.json"
    for rc in 0.8 0.9; do
        python -u tests/system_bench.py npt "$rc" --arithmetic mixed --out "$out/npt_repeat_$rc.json"
    done
    python tests/plot_mixed.py "$out"
elif [[ "$mode" == integration ]]; then
    for rc in 0 0.9 0.8 1.0 1.2; do
        python -u tests/system_bench.py npt "$rc" --out "$out/npt_bench_$rc.json"
    done
    for rc in 0 0.9 1.0; do
        python -u tests/system_bench.py nve "$rc" --out "$out/nve_$rc.json"
    done
    for rc in 0 1.0; do
        python -u tests/system_bench.py nve "$rc" --nve-ps 20 --out "$out/nve_20ps_$rc.json"
    done
    python tests/plot_review.py "$out"
fi
