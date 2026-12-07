# sGNN in PhyNEO-OpenMM MD — Claude session handoff

Separate from Codex's `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/Phyneo_ML_SESSION_HANDOFF.md` (user instruction, 2026-12-06). Background: `/mnt/home/rli10/openmm-phyneo-plugin/mywork/Phyneo_codex_SESSION_HANDOFF_120326.md` and `/mnt/home/rli10/PhyNEO_codex/mywork/converged_fits_20261120/HANDOFF_SR_CONVERGENCE.md`.

**Goal:** replace the OPLS bonded terms in the plugin MD with the sGNN (OpenMM-Torch TorchForce) on top of the neutral ep1500 PhyNEO nonbonded model.

**My workspace:** `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/`. Scratch: `/mnt/home/rli10/tmp/claude_sgnn_md_20261206/`. Nothing of Codex's or the production runtime was modified.

## Session 1 — 2026-12-06 (GPU alphagpu51, interactive job 259139)

### State found at start
- Training job **257913** (`/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204/run_257913/`, mixed precision, 10,000 epochs, seed 75820) is still running: about epoch 1927 at 23:36, held-out centered RMSE 2.5–2.9 kJ/mol, ~6 s/epoch.
- Codex's slab integration `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204/hex_slab_350K_sgnn/` completed: `slab_test.json` shows 1,022 OpenMM molecules, TorchForce vs DMFF energy −0.017 kJ/mol per slab, force RMS 0.10 kJ/mol/nm, nonbonded unchanged, 20 finite steps. **The checkpoint is a placeholder** (`run_257913/checkpoints/params_sgnn_epoch_00100.pickle`) used only to build the system; the user says the energetics are not to be judged from it. (The kinetic energy rose from 89,654 to 100,088 kJ/mol in 10 steps, which is expected from an untrained model on an OPLS-equilibrated state.)

### Nonbonded baseline parity: plugin vs the DMFF subtraction used for the sGNN labels (checkpoint-independent)
- **Question:** the sGNN learns E_MP2 − E_NB,DMFF. In MD it is added to E_NB,plugin. Do the two nonbonded energies agree across conformers?
- **OpenMM script:** `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/nb_parity/omm_octane_nb.py PRECISION [N_FORCE]` (phyneo_env, GPU). It imports the production runtime `/projects/co/jyeo1/neural/rli10/phyneo_openmm/openmm_hexane_neutral/all_mixed_realfft/continue_md.py` read-only, builds isolated octane (`train_1204/pe8.pdb`, 5 nm box) with the ep1500 plugin XML (sha `4da9fe34…`), PME 0.6 nm, mutual polarization, dispersion PME correction, and evaluates the non-OPLS groups on all 2,000 conformers of `train_1204/dataset_test_remove_nb.pickle`. Outputs `omm_nb_{double,mixed}.npz`.
- **DMFF script:** `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/nb_parity/dmff_octane_nb.py VARIANT [N]` (dmff env, CPU) with variants `label` (= remove_nonbonding.py), `cut_conv`, `pme24_s5`, `pme06_conv`. Outputs `dmff_nb_<variant>.npz` with per-generator energies.

| Comparison (octane test conformers) | Mean offset | Centered RMS | Max centered (kJ/mol) |
|---|---|---|---|
| plugin double − stored `ff` (2,000) | +1.449 | **2.328** | 6.018 |
| plugin mixed − stored `ff` (2,000) | +1.449 | 2.328 | 6.018 |
| DMFF `label` rerun − `ff` (200) | 0 | 0 | 0 |
| DMFF PME 2.4 nm, step_pol 5 − `ff` (200) | −0.0003 | 0.0002 | 0.0006 |

- std of `ff` itself is 1.29 kJ/mol; std of the plugin energy is 3.25 kJ/mol.
- **Attribution (first 200 conformers):** the difference correlates 0.977 with the plugin `PhyNEOForce` energy (multipoles + polarization); CustomNonbonded (Slater/damping) and the dispersion PME correction are minor.
- **Not the cause:** precision (mixed = double), and DMFF CutoffPeriodic vs PME.
- **Converged polarization is not the cause either:** DMFF `cut_conv` (CutoffPeriodic 2.4 nm, converged) − `ff` = centered RMS 0.0005 kJ/mol on 60 conformers.
- **The cause is the real-space cutoff (resolved after the paragraphs below were written):** DMFF with PME at **0.6 nm**, converged (`pme06_conv`, 60 conformers) − `ff` = mean +1.669, centered RMS **2.577**, max 6.196. That is the same mismatch the plugin shows. **Plugin − DMFF(PME 0.6 nm) = centered RMS 0.0005 kJ/mol** (max 0.0017), elec+pol alone 0.0005. **The plugin is correct; it matches DMFF at the same cutoff.** The labels were made at 2.4 nm; MD runs at 0.6 nm.
- **Probable mechanism (inferred, not proven):** intramolecular pairs excluded from electrostatics (1-2 … 1-6, scale 0) that are farther apart than the real-space cutoff (e.g. C1–C6 ≈ 0.63 nm, 1-6 H pairs up to ~0.75 nm in extended conformers) miss the PME exclusion correction, so part of their reciprocal-space Coulomb leaks back in, depending on conformation. At 2.4 nm all such pairs are inside the cutoff. This also affects the existing OPLS-bonded production slabs (same 0.6 nm setup) intramolecularly.
- **Implication for training:** to make sGNN + plugin = MP2, regenerate the labels with DMFF PME at 0.6 nm, converged polarization, i.e. the MD Hamiltonian, and retrain. The alternative is to fix the exclusion handling beyond the cutoff in the plugin, which would change the production Hamiltonian. Not decided; the user's call.
- **Term-by-term, plugin vs DMFF `label` (200 conformers, centered RMS of difference):**
  - multipole electrostatics + polarization (plugin `PhyNEOForce` vs DMFF `ADMPPmeForce`): **2.41 kJ/mol**; plugin std 3.17 vs DMFF 0.96, correlation 0.84;
  - short-range + all dispersion (plugin CustomNonbonded + dispersion PME correction vs DMFF Slater*/QqTt/SlaterDamping/ADMPDispPme): **0.026 kJ/mol**. These match; they must be compared summed, since the two codes split damped and bare dispersion differently.
- **Superseded conclusion:** an earlier version here blamed the plugin's 1-5/1-6 covalent-map/scale handling. That was wrong; see the cutoff result above.
- **Status:** paused at the user's request (2026-12-06): "We are not at the stage of validating energy." Resume when the sGNN is trained.
- **Why it matters:** a mismatch of this size (comparable to the sGNN test RMSE) would appear directly as an intramolecular energy error in MD, independent of how well the sGNN trains. If the cause is in the labels, they would need regenerating with an evaluator matching the plugin, i.e. retraining.

### sGNN MD runner (user request 2026-12-06: "sgnn md runner")
- **Location:** `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runner/`. Usage is in its `README.md`.
- **Files:**
  - `export_sgnn.py`: dmff env; checkpoint → graph/weights + DMFF reference at the start structure.
  - `script_sgnn.py`: torch; writes the batched TorchScript `sgnn_box.pt`.
  - `run_sgnn_md.py`: `start` / `continue` NVT segments.
  - `prepare_model.sh` runs the first two steps; `run_sgnn_md.sbatch` is the Slurm wrapper; `env.sh` sets scratch and the torch runtime.
- **What it reuses (read-only):**
  - the production runtime `/projects/co/jyeo1/neural/rli10/phyneo_openmm/openmm_hexane_neutral/all_mixed_realfft/continue_md.py` (system build, pinned libraries);
  - Codex's `sgnn_ts.py`;
  - Codex's rebuilt OpenMM-Torch in `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204/hex_slab_350K_sgnn/torch_runtime/`.
- **Differences from Codex's `test_slab.py`:**
  - a general CLI (any checkpoint, PDB, XML, state, T, length);
  - molecules are unwrapped bond by bond before export, not only translated by centre of mass;
  - a parity gate before stepping;
  - a run.json manifest with all hashes and libraries;
  - DCD, CSV and per-interval binary checkpoints;
  - a checked continuation, which refuses if any hash or library changed;
  - optional minimization and new velocities;
  - clean stop on SIGUSR1/SIGTERM.
- **Model used for the smoke test:** `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/models/ep00100_hex350K/` (epoch-100 placeholder checkpoint, 350 K ep1500 final state). Export took 33 s. The DMFF sum is 598249.25646 kJ/mol, identical to Codex's.
- **Smoke test on alphagpu51, job 259139:** `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runs/smoke/smoke.sh`.
  - Start: 2 ps at 350 K, 0.5 fs, mixed, seed 12345 → `runs/smoke/smoke_350K_20261207T045913Z_a93c37c3/`, status complete. Parity: ΔE −0.0169 kJ/mol per slab, force RMS 0.100, max 1.118 kJ/mol/nm; 1,022 molecules. This is the same as Codex's `slab_test.json`.
  - Continue: +1 ps from its restart.chk → `runs/smoke/smoke_350K_20261207T050612Z_915335ec/`, status complete. Physical time continued 2.0 → 3.0 ps and steps 4000 → 6000, with the thermostat RNG restored. The whole smoke test took 10 min 53 s of wall time, including two Context setups.
- **Speed: 0.51 ns/day, about 85 ms/step** for 20,440 atoms, against about 11 ms/step for the OPLS model on a 26,460-atom slab (bounded 1 fs benchmark). The TorchForce dominates, and GPU utilization was about 37%, which suggests launch/Python-loop overhead in `BoxForce` (14 blocks × 73 molecules per call). Not yet profiled. This is the next item to fix before production.
- **Not validated:** the placeholder checkpoint's physics (heats 350 → 375 K in 0.5 ps from the OPLS-equilibrated state, then cools back under the thermostat). That is expected and is not a runner problem.

## Session 2 — 2026-12-07 (GPU alphagpu52, interactive job 260496): profiling and speed-up of sGNN MD

**Workspace:** `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/profile/`. All runs use the epoch-100 placeholder model `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/models/ep00100_hex350K/`; speed doesn't depend on the weights. Scripts and logs:
- `torch_profile.py` → `torch_profile.log`, `torch_profile_precision.log`, `torch_profile_default.log`: model alone, forward + backward, kernel launches, GPU busy time, and agreement with DMFF;
- `omm_bench.py` → `omm_bench.log`, `omm_bench_260496.json`: full MD steps;
- `graph_capture_test.py`: CUDA-graph capture in PyTorch;
- `graph_parity.py` → `graph_parity.log`: graphed vs ungraphed TorchForce in OpenMM.

**1. Molecules per block were the main cost (launch overhead).** Model alone, FP64, ms per energy+forces call:
- 1 molecule per block: 3538 ms, 300k kernel launches;
- 14: 472 ms;
- 73 (Codex's choice): 130–159 ms, 4.4k launches, GPU busy only 23.6 ms;
- 146: 88 ms;
- 511: 31 ms;
- 1022 (one block): 18 ms, 327 launches, GPU busy 15.8 ms.
All block sizes give identical results (ΔE ~1e-10 kJ/mol, ΔF = 0). Memory for one block: 1.4 GB FP64, 0.83 GB mixed. The TorchScript file grows by about 320 kB per molecule in the block (327 MB for 1022).

**2. Precision (the user asked whether mixed would be faster): yes.**
- **Why:** the FP64 network ran as FP64 tensor-core GEMMs (`cutlass…d884gemm`), which are slow on this GPU.
- **What `SGNNForceMixed` does:** it copies the trainer's mixed mode (`/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204/train_precision.py`). Features are computed in FP64 and cast to FP32; the network and message passing run in FP32; the final sum is FP64.
- **Speed:** GPU time per call falls from 15.8 to 4.85 ms.
- **Accuracy vs the FP64 model:** max |ΔF| = 1.5e-3 kJ/mol/nm, ΔE = −0.12 kJ/mol over the slab (1.1e-4 per molecule).
- **Accuracy vs the DMFF FP64 export:** ΔE −0.134 kJ/mol, force RMS 0.1002 kJ/mol/nm, the same as FP64 (0.1002).
- **About that 0.1 kJ/mol/nm floor:** it comes from the FP32 position input (OpenMM-Torch passes FP32 positions in a mixed Context), not from the network precision.

**3. CUDA graphs.**
- **The blocker:** OpenMM-Torch `useCUDAGraphs` failed during capture ("operation failed due to a previous error during capture"). Testing single ops showed `torch.linalg.inv` (the box inverse in `features`) is the only op in the model that can't be captured. Indexing, `index_select`, `norm`, `cross` and `floor` all capture.
- **The fix:** `SGNNForceGraphSafe` (in `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runner/sgnn_ts_mixed.py`) computes the inverse from cross products. Results are bit-identical to the original module.
- **In PyTorch:** graph replay of the mixed model takes 4.81 ms per call, against 12.4 ms launched normally.
- **In OpenMM** (`graph_parity.log`):
  - graphed and ungraphed agree at the export positions, at the positions of another state, and at the export positions again: |ΔE| ≤ 3.5e-3 kJ/mol over the slab, |ΔF| < 1e-3;
  - the ungraphed run itself varies by 3.5e-3 between calls (FP32 nondeterminism);
  - after 200 MD steps from identical starts the trajectories diverge (ΔE 0.1, max ΔF 2.5), which is expected chaos.
- **Discarded:** the `torchonly` benchmark (TorchForce in a system on its own) reported 0.027 ms/step, which is impossible. Not explained.

**4. Full MD, 0.5 fs, CUDA mixed, 350 K slab** (`omm_bench.log`, 400–1000 timed steps after 50 warm-up):

| Hamiltonian | ms/step | ns/day |
|---|---:|---:|
| OPLS + PhyNEO (production) | 9.7–9.8 | 4.41–4.45 |
| sGNN 73/block FP64 (session-1 default) | 133.7 | 0.32 |
| sGNN 1 block FP64 | 29.2 | 1.48 |
| sGNN 1 block mixed | 23.0–23.8 | 1.81–1.88 |
| sGNN 1 block FP64 + graphs | 26.2 | 1.65 |
| **sGNN 1 block mixed + graphs** | **15.0** | **2.88** |

- **Note on the session-1 number:** that test reported 85 ms/step on alphagpu51; this benchmark gives 134 ms on alphagpu52 for the same setup. A launch-bound path depends on the CPU.
- **The broken variant:** a first benchmark variant with all bonded terms removed crashed (`CUDA_ERROR_ILLEGAL_ADDRESS`, core dumped, no core file found) because the atoms fly apart. That was a fault in the benchmark design, and it's removed.

**5. New defaults.**
- `script_sgnn.py`: one block, mixed precision.
- `run_sgnn_md.py`: CUDA graphs on (`--no-torch-cuda-graphs` turns them off), plus `--torchscript NAME`.
- The default model `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/models/ep00100_hex350K/sgnn_box.pt` was rebuilt. Its hash changed, so the session-1 smoke runs can no longer be continued with it; the runner refuses, as designed.
- **Runner smoke test:** `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runs/smoke/fast_350K_20261207T053952Z_addf43e5/`, 1 ps, complete. Parity −1.3e-4 kJ/mol per molecule, force RMS 0.100. Speed **2.89 ns/day**. Temperature at 0.5 and 1.0 ps (375.5, 366.5 K) matches the session-1 FP64 run (375.52, 366.49).
- **Kept for reference** in the model directory: `prof_block{73,1022}{,_mixed}.pt` and `gs_block1022_{double,mixed}.pt`. Deleted: `prof_block{1,14,146,511}.pt`.

**6. What remains in the sGNN's ~4.8 ms GPU time** (`torch_profile_default.log`):
- FP32 GEMMs;
- FP64 3×3 `@ box_inv` products in `_pbc`, which run as FP64 tensor-core GEMMs;
- `cat` and dtype `copy_`, about 1.4 ms together;
- advanced-indexing backward (`index_put_` with sort).
Possible further gain is perhaps down to about 12 ms/step. Not pursued.

## Correction (2026-12-07, after the user pointed to the paper)

- **Paper:** Chen & Yu, JCTC 2024, 20, 253, at `/mnt/home/rli10/screenshot/document/Chen and Yu - 2024 - PhyNEO A Neural-Network-Enhanced Physics-Driven Force Field Development Workflow for Bulk Organic M.pdf`.
  - §2.1 step 4 and §2.2.4: the sGNN labels are single-molecule MP2 conformation energies minus the nonbonded terms.
  - §2.1 and §3.2: "all nonbonding interactions are turned off within 5 bonds", matching DMFF mScale12–16 = 0.
- **The labels are right.** They are a gas-phase, single-molecule quantity. `remove_nonbonding.py` (CutoffPeriodic, 2.4 nm, 5 nm box: no image within the cutoff, so effectively an isolated molecule) does exactly this.
- **Retracted:** the session-1 suggestion to regenerate the labels with DMFF PME at 0.6 nm. The user's point is that a single molecule should not be evaluated with PME for labels; that is not the workflow.
- **What the session-1 PME runs actually test.** They evaluate an isolated octane with the production MD settings, to see what the MD Hamiltonian assigns to intramolecular nonbonded energy.
  - PME at 2.4 nm = labels (0.0002 kJ/mol RMS).
  - PME at 0.6 nm ≠ labels (2.58 kJ/mol RMS), in both DMFF and the plugin.
  - An Ewald sum should not depend on the real-space cutoff. The working hypothesis (unproven) is that pairs within 5 bonds but more than 0.6 nm apart are not fully excluded at a 0.6 nm real-space cutoff. That would break the paper's "no nonbonded within 5 bonds" rule in the production slab MD too, not only in this single-molecule test.
- **Open question:** is this real in bulk, and how large is it for hexane? Proposed checks, not run:
  1. correlate the octane error with the number of excluded pairs beyond 0.6 nm;
  2. repeat the check on hexane conformers;
  3. measure the per-molecule intramolecular nonbonded energy in a slab frame at 0.6 nm vs 2.4 nm real-space cutoff.
  The paper's MD used DMFF through i-PI; its cutoff was not found in the main text.

## Session 3 — 2026-12-07 (GPU alphagpu53, interactive job 261369): cutoff scan of intramolecular nonbonded energy

**Folder:** `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/nb_parity/cutoff_scan/`.

**Reference.** The gas-phase nonbonded energy of an isolated molecule, computed exactly as for the sGNN labels: DMFF `CutoffPeriodic` at 2.4 nm, 5 nm box, ethresh 1e-4, step_pol 5. Source check: `dmff/generators/admp.py` sets `lpme=False` for CutoffPeriodic, and `dmff/admp/pme.py` then sets kappa = 0 with no reciprocal space ("useful when doing cluster calculations"). So the reference is a plain direct sum with every pair within 5 bonds excluded, which is the paper's definition. No PME is involved in the reference.
- **Octane:** the stored `ff` of `train_1204/dataset_test_remove_nb.pickle`.
- **Hexane:** `hexane_gas_reference.py` (dmff, CPU) → `hexane_gas_reference.npz`, built from the 1022 whole molecules of the 350 K ep1500 slab final state (`models/ep00100_hex350K/dmff_reference.npz`), each placed alone in a 5 nm box (`hexane1.pdb`). Mean −20.94, std 4.62 kJ/mol, dominated by the ADMPPme multipole/polarization term. The plugin at ≥0.7 nm reproduces these values to 0.0002 kJ/mol, so they are this model's property, not a bug.

**Test.** `plugin_cutoff_scan.py MOLECULE 1000 RC...` (phyneo_env, CUDA double). It uses the production plugin builder with only `CUTOFF_NM` changed, and reports energy per force group against the reference. It also counts pairs within 5 bonds (graph distance 1–5) lying beyond the cutoff. Outputs: `scan_{hexane,octane}.npz`, `per_conformer_summary.txt`.

| rc (nm) | Hexane: centred RMS / max error (kJ/mol) | Octane: centred RMS / max |
|---|---|---|
| 0.60 (production) | **4.04 / 20.0** (mean +0.76) | **2.53 / 6.35** (mean +1.78) |
| 0.65 | 0.61 / 19.2 | 0.76 / 6.07 |
| 0.70, 0.8, 1.0, 1.2, 1.6, 2.4 | 0.0002 / 0.0005 | 0.0002 / 0.0007 |

- **Longest pair within 5 bonds:** 0.654 nm (hexane), 0.669 nm (octane). The error vanishes exactly once rc exceeds it.
- **Per conformer at 0.6 nm:**
  - conformers with no such pair beyond the cutoff: error ≤ 0.001 kJ/mol;
  - hexane, with such a pair (102 of 1000): mean +7.46, range −2.5 to +20.8 kJ/mol;
  - octane, with such a pair (856 of 1000): mean +2.09, range −4.6 to +6.7.
- **Which term:** almost entirely PhyNEOForce (multipoles + polarization). Hexane mean +7.48; CustomNonbonded +0.04 and dispersion PME −0.06.
- **Which pairs cross 0.6 nm in hexane:** mainly terminal C1–C6 (a 1-6 pair in extended conformers), plus H–C 1-6 pairs.
- **Conclusion (verified):** with the production 0.6 nm cutoff, the plugin does not fully exclude pairs within 5 bonds once they are farther apart than the real-space cutoff. DMFF PME at 0.6 nm shows the same thing (session 1, `pme06_conv`), so it is the generic "exclusion correction only for pairs inside the cutoff" behaviour. This breaks the paper's "no nonbonded within 5 bonds" separation that the sGNN relies on.
- **Not yet determined:** which multipole/polarization piece gives up to ~7–20 kJ/mol per pair.
- **Consequences, inferred and not measured in MD:**
  - **OPLS + PhyNEO slab runs at 0.6 nm (old charged, ep200, ep1500) carry it too.** In the 350 K slab frame, about 10% of hexanes have such a pair, worth about +7.5 kJ/mol each, which penalizes extended conformers. A sum over that frame gives roughly +760 kJ/mol for the slab, assuming molecules contribute independently.
  - **The energy is discontinuous when a pair crosses 0.6 nm.** Forces on either side correspond to different exclusion states.
  - **Possible effects:** conformer populations, density and coexistence. Not measured.
- **Fix options:**
  1. **Run at rc ≥ 0.7 nm.** Exact here, but costs extra real-space work; the PME grid gets smaller.
  2. **Fix the plugin (proper).** Apply the excluded-pair correction for every covalent-map pair regardless of distance, in the CUDA kernels and the Reference platform.
  3. Either way, rerun this scan and the dimer, slab and vapor parity checks.

**The labels need no change.**

### Session 3, continued: user chose a 0.7 nm cutoff; implemented in the sGNN runner

- **Decision (user, 2026-12-07):** use a real-space cutoff of 0.7 nm, not the plugin fix.
- **Runner changes** (`/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runner/run_sgnn_md.py`; the version before this change is in the session scratchpad):
  - `--cutoff` (default 0.7) sets `md.previous.CUTOFF_NM` in memory before `build_system`/`add_dispersion`. The production file `/projects/co/jyeo1/neural/rli10/phyneo_openmm/openmm_hexane_neutral/all_mixed_realfft/run_hexane_md.py` is unchanged.
  - `build()` checks that PhyNEOForce, CustomNonbonded and native dispersion all use that cutoff and records `actual_cutoffs_nm`. Checked at 0.6 and 0.7.
  - New exclusion monitor: all pairs within 5 bonds (166,586 in the 1022-hexane slab), with minimum-image distances at the start and at every report interval, written to `exclusion_check.csv`. `--exclusion-action stop` (default) raises if any pair is ≥ the cutoff; `warn` counts it in `exclusion_violations`.
  - Continuations inherit `cutoff_nm`. Old runs without the field count as 0.6 nm with `warn`.
  - The run.json caveat text was updated.
  - `build()` now returns 6 values; `profile/omm_bench.py` and `profile/graph_parity.py` were updated to match. `omm_bench.py` takes the cutoff from `SGNN_CUTOFF`.
- **Speed** (`/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/profile/omm_bench_cutoff.log`; 1000 steps, 0.5 fs, mixed, alphagpu53): a larger cutoff is faster because the PME grid shrinks.
  - OPLS + PhyNEO: 9.72 / 8.45 / 7.78 ms/step at 0.6 / 0.7 / 0.8 nm.
  - sGNN (mixed, one block, graphs): 15.50 / **14.09** / 13.24 ms/step, i.e. 2.79 / **3.07** / 3.26 ns/day.
  - PME grids: 128×128×640, 112×112×560, 96×96×480.
- **Runner smoke test at 0.7 nm** (`runs/smoke/smoke_rc07.sh`):
  - Start, 1 ps → `runs/smoke/rc07_350K_20261207T080029Z_63fd0743/`.
  - Continue, +0.5 ps → `runs/smoke/rc07_350K_20261207T080201Z_895bfaa0/`. The cutoff was inherited and the RNG restored.
  - Both complete. Parity unchanged (−1.3e-4 kJ/mol per molecule, force RMS 0.100). Electrostatic PME [4.169, 112, 112, 560].
  - Longest within-5-bond distance 0.654–0.661 nm over 1.5 ps; no violations. About 3.1 ns/day.
- **Margin:** about 0.04 nm at 350 K. Higher T or other molecules could come closer; the monitor stops the run if a pair reaches the cutoff.
- **Consequence:** results at 0.7 nm are a different, corrected Hamiltonian. They are not directly comparable with the existing 0.6 nm production slabs, test-area or tagged-removal results.

## Session 4 (2026-12-07): organised for the move off alpha (maintenance from 2026-12-08 08:00)

**Code made relocatable** (re-tested on alphagpu53: TorchScript bit-identical, 0.5 ps runner start passed parity):
- `runner/vendor/` holds an unmodified `sgnn_ts.py` and `build_torch_plugin.sh`, with provenance in `NOTICE.md`.
- Cluster paths can be overridden:
  - `PHYNEO_RUNTIME`, `OPENMM_TORCH_PLUGIN_DIR`, `SGNN_TORCH_RUNTIME`, `SGNN_SCRATCH_ROOT`, `DMFF_PY`, `OMM_PY`, `SGNN_RUNNER_DIR`.
  - The defaults are the alpha paths.
- New top-level summary: `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/README.md`.

**Git (local only, NOT pushed):**
- Repo `/mnt/home/rli10/openmm-phyneo-plugin/mywork/github_handoff`, branch `sgnn-md-integration` (from `all-mixed-realfft` f5cebd1), commit fb8d12e.
- It contains `mywork/sgnn_md/` (5.1 MB):
  - runner, profile and nb_parity code with their logs and small npz files;
  - a text-only snapshot of the alpha runtime `all_mixed_realfft` (no .so files);
  - the ep1500 model XMLs and a copy of this handoff.
- To publish: `git push -u origin sgnn-md-integration`.

**Training job 257913** (`/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204/run_257913`):
- It hits its 24 h limit at 2026-12-07 20:20, before the maintenance.
- At 03:14 it was at epoch ~4100. Best held-out error so far is 2.377 at epoch 3925.
- A checkpoint is saved every epoch (130 MB total). Choose the checkpoint by held-out error from `nn.err` (lines: `grep "test error" nn.err`).

**What the new cluster needs (sizes are apparent sizes):**

| Item | Path on alpha | Size | Copy or rebuild |
|---|---|---:|---|
| sGNN MD code + docs | git branch above (or `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md` minus `models/`, `runs/`) | 5 MB | git |
| Handoffs | `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/Phyneo_ML_{CLAUDE,SESSION}_HANDOFF.md`, `/mnt/home/rli10/PhyNEO_codex/mywork/converged_fits_20261120/HANDOFF_SR_CONVERGENCE.md`, `/mnt/home/rli10/openmm-phyneo-plugin/mywork/Phyneo_codex_SESSION_HANDOFF_120326.md` | <1 MB | copy |
| sGNN training: datasets, scripts, run | `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204` **excluding** `hex_slab_350K_sgnn/torch_runtime` | ~160 MB | copy (needed to choose/continue checkpoints) |
| Older training | `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1118` | 23 MB | copy |
| Slab start structures/states | `/projects/co/jyeo1/neural/rli10/phyneo_openmm/neutral_ep1500_transfer/hex_slab_{350,400,450}K` | 1.3–1.8 GB each | copy at least `em_phyneo.pdb` + the `final_state.xml` used, or the whole dirs for analysis |
| Model XMLs | `/projects/co/jyeo1/neural/rli10/phyneo_openmm/neutral_ep1500_transfer/model` | 24 KB | in git (`mywork/sgnn_md/model_ep1500`) |
| Production runtime | `/projects/co/jyeo1/neural/rli10/phyneo_openmm/openmm_hexane_neutral/all_mixed_realfft` | 14 MB (+ runs) | text in git; **rebuild** libraries and update pins |
| OpenMM-Torch runtime | `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204/hex_slab_350K_sgnn/torch_runtime` | 6.3 GB | **rebuild** (`runner/vendor/build_torch_plugin.sh`; pip-install torch 2.8.0+cu128 into it first) |
| sGNN model dirs | `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/models` | 1.6 GB | **regenerate** with `runner/prepare_model.sh` (the epoch-100 placeholder is obsolete) |
| Smoke runs | `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runs` | 71 MB | optional |

**Not portable yet:** `run_sgnn_md.py` imports the alpha runtime, whose scripts pin the SHA-256 hashes of alpha-built libraries. On a new cluster:
- either rebuild the runtime and update its pins;
- or port the runner onto the repository's portable `mywork/run_hexane_md_pme.py` (`portable_runtime.py` manifest).

**Next steps after the move:**
1. Pick the trained checkpoint and run `prepare_model.sh`.
2. NVE drift test, then a ~100 ps NVT stability run at 0.7 nm.
3. Decide whether the OPLS + PhyNEO production runs should also move to 0.7 nm.
