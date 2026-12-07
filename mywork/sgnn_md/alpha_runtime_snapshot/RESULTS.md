# All-mixed real-FFT experiment — 2026-11-15 local / November 16 UTC

## Result and scope

The full model runs with FP32 force arithmetic and real R2C/C2R FFTs for both
electrostatics/polarization and native C6/C8/C10 dispersion. Double integration,
double energy reductions/accumulated native forces, fixed-point OpenMM force
buffers, and double neighbor-list bookkeeping remain. See README.md for the
precise mapping. This is mixed precision, not all-single precision.

Production files, installed libraries and earlier experiment files were not
changed. The neutral XML, corrected scale mappings/CUDA kernels, 0.6 nm cutoff,
PME meshes and polarization convergence settings are unchanged. No DMFF run
was needed: this tests precision against the existing double implementation.

All ten full-model comparisons completed with finite energies, forces and
induced dipoles, including 80 MD steps each. All seven CTests passed. CUDA
memcheck on the complete 400-atom mixed real-FFT workflow reported **0 errors**.
This was memcheck, not initcheck; no claim is made that older initialization
warnings or whole-model energy-conservation issues have been resolved.
The actual MD entry point also completed minimization and ten NVT steps,
writing its normal DCD/state/checkpoint outputs under `results/runner_smoke/`.

## Numerical comparisons

The slab contains 26,460 atoms / 1,323 hexane molecules. Five saved frames
(0, 195, 391, 586, 782) were evaluated at identical positions and boxes in five
separate-process variants. Three vapor configurations contain 400 atoms each.
The saved trajectory is unchanged. The new neutral force field is used for all
variants, even though the historical trajectory was generated with an older XML.

### All-mixed real FFT versus original double

| Maximum/error metric | Vapor | Slab |
|---|---:|---:|
| Absolute total-energy difference, kJ/mol of simulation boxes | 0.003000 | 0.252103 |
| Relative total-force L2 difference | 0.003056% | 0.011245% |
| RMS Cartesian force difference, kJ/mol/nm | 0.02847 | 0.10262 |
| Maximum Cartesian force difference, kJ/mol/nm | 0.19511 | 1.47279 |
| Maximum induced-dipole component difference, e nm | 8.38e-9 | 2.48e-7 |
| Relative induced-dipole L2 difference | 0.000541% | 0.001902% |

Relative norms combine all atoms, Cartesian components and tested frames.
The force norm includes bonded forces; it is not a relative error measure for
the weaker nonbonded force alone.

Maximum absolute component-energy differences, kJ/mol of simulation boxes:

| Component | Vapor | Slab |
|---|---:|---:|
| Bonds | 0.001877 | 0.109875 |
| Angles | 0.002232 | 0.054404 |
| Torsions | 0.0000901 | 0.006664 |
| Combined custom short-range force | 0.0000701 | 0.044040 |
| Permanent electrostatics + polarization | 0.000827 | 0.055768 |
| Native dispersion PME-minus-cutoff correction | 0.001154 | 0.030271 |

The last row is **only the native PME-minus-cutoff correction**, not the entire
damped dispersion potential. The combined custom force includes damping and
other short-range terms. Permanent and induced electrostatic energies are
reported together by `PhyNEOForce`.

The rebuilt double control remains equivalent to the original double: vapor
arrays identical, slab max energy difference 7.28e-11 kJ/mol, max force-component
difference 2.33e-10 kJ/mol/nm, induced dipoles identical.

### What comes specifically from replacing mixed complex FFTs?

Compare `electro_mixed` with `previous_mixed`: identical mixed precision and
unchanged FP64 native dispersion; only the electrostatic FFT implementation
changes from C2C to R2C/C2R.

| Maximum difference | Vapor | Slab |
|---|---:|---:|
| Total energy, kJ/mol | 1.21e-6 | 1.80e-4 |
| Force component, kJ/mol/nm | 4.71e-5 | 8.22e-5 |
| Induced-dipole component, e nm | 8.91e-10 | 1.90e-9 |

These differences are much smaller than changing double to mixed overall.
There is no indication in these tests that float real FFT is intrinsically
unusable for electrostatics. The odd-grid conjugate-averaging correction was
preserved; this is not a naive switch of FFT function names.

Changing native dispersion from FP64 to mixed while holding electrostatic
mixed real FFT fixed adds at most 0.03245 kJ/mol total-energy difference and
0.10007 kJ/mol/nm force-component difference on the slab. Tiny dipole/electrostatic
differences between these independent runs reflect existing numerical
repeatability limits, not a physical coupling of dispersion to induced dipoles
at fixed coordinates. Component queries are separate evaluations, so their
differences need not sum exactly to a separately evaluated total in mixed mode.

## Initial short timing

GPU: RTX PRO 6000 Blackwell Server Edition, driver 580.173.02, 400 W limit.
Sequential runs; 20 warmup steps followed by three 20-step blocks, 1 fs NVT.
These exclude initialization/compilation and include an end-of-block energy
query for synchronization. Median times:

| Variant | Vapor, ms/step | Slab, ms/step |
|---|---:|---:|
| Original double | 14.31 | 104.74 |
| Rebuilt double control | 14.09 | 104.38 |
| Previous mixed: complex electrostatic FFT + FP64 dispersion | 8.64 | 66.35 |
| Mixed real electrostatic FFT + FP64 dispersion | 8.93 | 64.47 |
| Mixed real FFT for both electrostatics and dispersion | 5.99 | 11.42 |

The electrostatic real-FFT change alone produces only a small timing change
in mixed mode here. Most of the large additional speedup occurs when the native
dispersion arithmetic/FFTs also move from double to mixed. This is an ablation
result, not a detailed kernel-level attribution of every saved millisecond.

### Longer paired confirmation

`benchmark_pair.py` built the same physical System once, then created separate
double and mixed Contexts sequentially using the candidate libraries. Both
started at slab frame 782 with the same velocity seed, 450 K NVT, 1 fs.
Each ran 50 warmup steps and three 200-step timed blocks (650 total steps).
No other task-owned GPU tests ran concurrently. Setup and output writing are
excluded. Final energy, force and induced-dipole arrays were finite.

| Mode | Median ms/step | Equivalent ns/day |
|---|---:|---:|
| Double real FFT throughout | 99.305 | 0.870 |
| Mixed real FFT throughout | 11.106 | 7.780 |

The measured throughput improvement is **8.94x**. Mixed blocks were
11.106, 11.027 and 11.151 ms/step; double blocks were 99.282, 99.305 and
99.308 ms/step. This confirms that the short-loop speedup was not just a
single-block timing fluctuation. It remains a sub-picosecond timing check,
not a several-nanosecond production/stability result. The full setup still
takes substantially longer than a timed block; initialization is not optimized.
See `results/benchmark_pair.json` and `.log` for raw results and hashes.

## Remaining issues and scientific limits

- Mixed repeatability is not exact. Repeating full energy/force evaluations at
  fixed slab coordinates differs by up to **0.004279 kJ/mol** and
  **0.0001343 kJ/mol/nm** in the all-mixed candidate. The previous mixed candidate
  had much smaller energy repeat differences. FP32 mesh atomic accumulation is
  order-dependent; that is a plausible contributor, but this experiment does
  not separately diagnose every source of repeat noise.
- Translating the slab by one box vector changes mixed energy by -0.01640
  kJ/mol and maximum force component by 0.50510 kJ/mol/nm. Double differences
  are near roundoff. This includes lower-precision coordinate/force arithmetic,
  not just FFT rounding.
- Restoring the original box/coordinates after a box-size trial still leaves
  +0.718635 kJ/mol in the original double model and +0.725562 kJ/mol in this
  candidate. The pre-existing box-history problem is not solved. The passing
  native adapter/math box tests do not establish full-model box invariance.
- These are bounded precision and finite-value checks. They do not establish
  long-term NVE conservation, ensemble agreement, NPT safety or accurate
  test-area surface tension. Small per-molecule error does not by itself bound
  error in tiny differences between strained and unstrained boxes.

Recommendation: this is a promising experimental fixed-box MD candidate,
**not an automatic production replacement**. Before use for surface tension,
validate the actual deformation energy differences and investigate box history.
Before long production, perform longer stability/energy-drift checks.

## Test evidence and hashes

- `results/electro_ctest.log`: double and mixed real/complex tests, 16 cases
  each, even/odd grids, four polarization configurations, two box sizes.
  Mixed maximum observed energy/force-component differences were about
  7.38e-6 kJ/mol and 3.58e-6 kJ/mol/nm; dipoles matched in these fixtures.
- `results/native_ctest.log`: five tests, including unchanged double reference
  and neighbor-list tests, mixed adapter and 20 mixed FFT/component cases.
  Mixed initial-state max CPU-reference energy difference 1.54e-7 kJ/mol,
  force-component difference 1.64e-6 kJ/mol/nm; finite-difference residual
  3.63e-5 kJ/mol/nm using 1e-3 nm perturbations.
- `results/memcheck.log`: full vapor mixed real-FFT workflow, 0 memory errors.
- `results/benchmark_pair.json`: longer paired slab timing, 650 steps per mode.
- `results/runner_smoke.log`: minimization, ten-step run and output writing.
- `results/summary.json`: all paired errors and raw timing blocks.
- Per-variant `report.json` and `states.npz`: provenance, component energies,
  full forces, dipoles, finite-value checks and state-history diagnostics.

SHA256 pins:

- Neutral XML: `2df9adae80620c2be107319251969a909da56aa9523bb8d7009932a881c5774c`
- Candidate electrostatics: `4a45eb081db5225d0c155b83effe09a501e06ea51c3b64d06e3e16af5a21b145`
- Candidate native dispersion: `c994613bd7ba8164fd69d9e0827856afc346568df775c99f42bb964743b2b8f0`

No task-owned files were deliberately created under `/tmp`; compiler, test and
CUDA cache directories were directed into the experiment folder.
