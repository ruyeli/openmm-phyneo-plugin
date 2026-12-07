# sGNN MD runner (PhyNEO nonbonded + sGNN bonded, OpenMM-Torch)

All paths absolute. Run every step on a GPU compute node (never on the login node).

## 1. Prepare a model directory for one checkpoint and one start structure

```bash
/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runner/prepare_model.sh \
    CHECKPOINT.pickle  TOPOLOGY.pdb  MODEL_DIR  [START_STATE.xml]
```

- `export_sgnn.py` (dmff env, CPU JAX): checks every molecule is the same 20-atom C6H14 in the same order, makes molecules whole, writes `sgnn_graph.npz` (weights + graph), `dmff_reference.npz` (FP64 DMFF sGNN energies/forces of every molecule at the start structure) and `export.json` (hashes).
- `script_sgnn.py` (phyneo_env + the OpenMM-Torch `torch_runtime`): writes the TorchScript `sgnn_box.pt` (nm in, kJ/mol out).
  - **Defaults:** all molecules in one tiled block, and **mixed** precision (FP64 geometry, FP32 network, as in the trainer's mixed mode).
  - **Options:** `--per-block K`, `--precision double`, `--out NAME`.
  - **Modules:** `sgnn_ts_mixed.py` subclasses the unmodified `runner/vendor/sgnn_ts.py` (see `vendor/NOTICE.md`). It replaces `torch.linalg.inv` with an explicit 3×3 inverse, so CUDA graphs can capture it (`SGNNForceGraphSafe`), and adds the FP32 network (`SGNNForceMixed`).
- A model directory is tied to a topology (molecule count). The start structure only sets the parity-check reference.

## 2. Start a run

```bash
sbatch /mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runner/run_sgnn_md.sbatch start \
    --model MODEL_DIR --pdb TOPOLOGY.pdb --xml PLUGIN_XML --state START_STATE.xml \
    --temperature 350 --length-ps 1000 [--minimize-iterations N] [--new-velocities] [--seed S] \
    [--dt-fs 0.5] [--report-ps 1] [--precision mixed|double] [--output-root DIR] [--label NAME] \
    [--torchscript NAME.pt] [--no-torch-cuda-graphs] [--cutoff 0.7] [--exclusion-action stop|warn]
```

Before any step the runner checks:
- the OPLS bond, angle and torsion forces were found and removed, one each;
- OpenMM sees the expected number of whole molecules;
- the TorchForce energy and forces match the DMFF export at the start coordinates (|ΔE| ≤ 0.005 kJ/mol per molecule, force RMS ≤ 0.5 kJ/mol/nm).

Velocities come from the start state unless `--new-velocities` is given. Time and step restart at 0.

**Real-space cutoff: default 0.7 nm, not the production 0.6 nm.**
- **Why:** at 0.6 nm, pairs within 5 bonds that lie farther apart than the cutoff keep their reciprocal-space interaction, so the plugin no longer matches the gas-phase energy the sGNN labels assume. The error is up to ~20 kJ/mol per hexane (`/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/Phyneo_ML_CLAUDE_HANDOFF.md`, session 3). The longest such pair seen is 0.654–0.669 nm.
- **How it is set:** `--cutoff` overrides the production module's `CUTOFF_NM` in memory only. The runner confirms that the PhyNEOForce, CustomNonbonded and dispersion cutoffs all equal it (`actual_cutoffs_nm` in run.json).
- **Monitor:** at the start and at every report interval, the runner writes the longest within-5-bond distance to `exclusion_check.csv`.
- **If a pair reaches the cutoff:** with `--exclusion-action stop` (the default) the run ends with status `failed`; with `warn` it is counted in `exclusion_violations`.
- **Continuations** inherit the source run's cutoff. Runs made before this option count as 0.6 nm, with `warn`.

## 3. Continue a run

```bash
sbatch /mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runner/run_sgnn_md.sbatch continue RUN_DIR --additional-ps 1000
```

- **How it restarts:** it loads `RUN_DIR/restart.chk`, a binary checkpoint that restores positions, velocities, box, time, step count and the thermostat RNG.
- **What it refuses:** it stops if the TorchScript, XML, PDB or any loaded library hash differs from the source run.
- **Where output goes:** each segment writes a new sibling directory and records `source_run`.

## Speed (2026-12-07; 350 K slab, 20,440 atoms; RTX PRO 6000 Blackwell; 0.5 fs, CUDA mixed)

**Cutoff dependence** (`profile/omm_bench_cutoff.log`). A larger cutoff is faster because the PME grid shrinks:

| Cutoff | PME grid | OPLS + PhyNEO, ms/step | sGNN default, ms/step (ns/day) |
|---|---|---:|---:|
| 0.6 nm | 128×128×640 | 9.72 | 15.50 (2.79) |
| **0.7 nm (default)** | 112×112×560 | 8.45 | **14.09 (3.07)** |
| 0.8 nm | 96×96×480 | 7.78 | 13.24 (3.26) |

Development history at 0.6 nm:

| Setup | ms/step | ns/day |
|---|---:|---:|
| OPLS + PhyNEO (production baseline) | 9.7 | 4.45 |
| sGNN, 73 molecules/block, FP64 network (first version) | 133.7 | 0.32 |
| sGNN, one block, FP64 | 29.2 | 1.48 |
| sGNN, one block, mixed | 23.0 | 1.88 |
| **sGNN, one block, mixed, CUDA graphs (default)** | **15.0** | **2.88** |

Details are in `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/profile/`.

## Output per segment

`run.json` holds:
- status, settings and command;
- sha256 of TorchScript/XML/PDB/state, loaded libraries with hashes, versions, host and Slurm job;
- the parity check, removed OPLS term counts, PME grids, and the initial and final snapshot (energy, sGNN energy, KE, max force).

It also writes `thermodynamics.csv`, `trajectory.dcd`, `restart.chk` (rewritten every report interval), `initial_state.xml` and `final_state.xml`. The sbatch script sends SIGUSR1 90 s before the time limit, so the run stops cleanly after its current report interval.

## Hamiltonian

The production physical model, built by the read-only production runtime `/projects/co/jyeo1/neural/rli10/phyneo_openmm/openmm_hexane_neutral/all_mixed_realfft/continue_md.py`:
- polarizable multipole PME (real-space cutoff from `--cutoff`, default 0.7 nm; production 0.6 nm), mutual polarization to 1e-5, scales m=p=d=[1,0,0,0,0,0];
- the Slater/damped-dispersion CustomNonbondedForce, plus native dispersion PME (group 30).

The OPLS bonded forces are removed. The sGNN TorchForce is added in group 31, with a zero-energy CustomBondForce so OpenMM keeps the molecules whole.

**Label consistency:** the sGNN labels subtract the gas-phase nonbonded energy of one molecule (DMFF CutoffPeriodic, κ = 0, all pairs within 5 bonds excluded). The plugin reproduces it only when every within-5-bond pair is inside the real-space cutoff: true at ≥ 0.7 nm, not at 0.6 nm. See `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/Phyneo_ML_CLAUDE_HANDOFF.md`, session 3.
