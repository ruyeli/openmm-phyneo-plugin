# sGNN bonded model in PhyNEO-OpenMM MD: engineering milestone (2026-12-07)

**What this is.** n-hexane MD in which the OPLS bonded terms are replaced by the PhyNEO sGNN bonding model (DMFF `MolGNNForce`, run through OpenMM-Torch). It sits on top of the unchanged PhyNEO physical nonbonded model:
- polarizable multipole PME with mutual polarization;
- Slater short-range terms;
- damped dispersion plus the native C6/C8/C10 dispersion PME correction.

**Status:** an *engineering* milestone. The implementation and the runner are verified (below). The physics is **not** validated yet: every run used a placeholder checkpoint (epoch 100 of training job 257913).

## Layout

| Path | Content |
|---|---|
| `runner/` | `export_sgnn.py` (dmff env: checkpoint → graph/weights + FP64 DMFF reference), `script_sgnn.py` (TorchScript box model: one block, mixed precision by default), `sgnn_ts_mixed.py` (CUDA-graph-safe and mixed-precision subclasses), `run_sgnn_md.py` (start/continue NVT runner), `prepare_model.sh`, `run_sgnn_md.sbatch`, `env.sh`, `vendor/` (unmodified `sgnn_ts.py`, OpenMM-Torch rebuild script, NOTICE), `README.md` (usage) |
| `profile/` | Speed profiling scripts and logs |
| `alpha_runtime_snapshot/` | Text-only copy of the alpha production runtime that the runner imports (see its `SNAPSHOT.md`) |
| `model_ep1500/` | The plugin-format hexane XML used in every test, plus its DMFF source XMLs |
| `HANDOFF.md` | Full session log: decisions, corrections, numbers |
| `nb_parity/` | Nonbonded baseline tests: plugin vs the gas-phase energy used for the sGNN labels; `cutoff_scan/` holds the real-space cutoff scan |

## Verified

1. **TorchForce = DMFF sGNN.** On the 1022-hexane 350 K slab, the per-molecule energy matches to 1.3e-4 kJ/mol (mixed) or 1.7e-5 (FP64). Force RMS is 0.100 kJ/mol/nm, set by OpenMM-Torch's FP32 position input. The CUDA-graph and plain versions agree at new positions to about 1e-3.
2. **System build.** OPLS bond, angle and torsion forces are removed (checked by type and count). A zero-energy CustomBondForce keeps molecules whole (1022 OpenMM molecules). The cutoffs of all three nonbonded forces are checked.
3. **Nonbonded baseline = the labels' gas-phase energy.** The label energy is DMFF CutoffPeriodic: κ = 0, a direct sum over the isolated molecule with all pairs within 5 bonds excluded. At real-space cutoffs ≥ 0.7 nm, the plugin reproduces it to 0.0002 kJ/mol RMS for 1000 hexane and 1000 octane conformers.
   - **At the production 0.6 nm it does not.** Pairs within 5 bonds that lie beyond the cutoff keep their reciprocal-space interaction. Hexane: 4.0 kJ/mol RMS, up to 20 kJ/mol per molecule (`nb_parity/cutoff_scan/`).
   - **The runner therefore defaults to 0.7 nm** and monitors the longest within-5-bond distance. The longest seen is 0.654–0.669 nm.
4. **Runner mechanics.**
   - Hash- and library-checked start and continuation; binary checkpoints with the RNG restored.
   - A clean stop on SIGUSR1/SIGTERM.
   - A parity gate before the first step.
5. **Speed** (RTX PRO 6000 Blackwell, 20,440 atoms, 0.5 fs, mixed): 0.32 → **3.07 ns/day** at 0.7 nm, against 5.11 for OPLS + PhyNEO.
   - Gains came from one TorchScript block instead of 14, an FP32 network, and CUDA graphs (`torch.linalg.inv` replaced so the model can be captured).
   - A larger cutoff is faster here, because the PME grid shrinks.

## Not validated / open

- No trained checkpoint has been used yet. Octane → hexane transfer of the sGNN has not been checked.
- No NVE drift test and no long or stability runs (at most 3 ps). No observables.
- Linear hexane only (20 atoms per molecule), orthorhombic NVT, one GPU type.
- The plugin's 0.6 nm exclusion problem is avoided here, not fixed. Existing 0.6 nm OPLS + PhyNEO results are affected (not measured in MD).

## Portability

The absolute paths in the scripts and docs are those of the alpha cluster, where all of this was tested. On another cluster:
- set the environment variables listed below;
- rebuild the plugin, the native dispersion library and OpenMM-Torch;
- update the runtime's library pins;
- rebuild the model directory with `runner/prepare_model.sh`.

Models (`*.pt`), run outputs and the 6.3 GB `torch_runtime` are deliberately not in git.

## Dependencies

- `phyneo_env`: OpenMM 8.5.1 and the PhyNEO plugin.
- The production hexane runtime (`continue_md.py`, `run_hexane_md*.py` and pinned CUDA and native-dispersion libraries), located by `PHYNEO_RUNTIME`.
- `dmff` env: DMFF at commit 92234e930.
- PyTorch 2.8.0+cu128 and OpenMM-Torch v1.5 rebuilt locally (`runner/vendor/build_torch_plugin.sh`). Located by `SGNN_TORCH_RUNTIME` / `OPENMM_TORCH_PLUGIN_DIR`.

Every cluster path can be overridden by environment variables; see `runner/env.sh` and the top of `runner/run_sgnn_md.py`.
