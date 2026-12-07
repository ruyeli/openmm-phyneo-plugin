# Neutral hexane production trial: all-mixed real FFT, 0.5 fs

From either `hexane_350_slab` or `hexane_450_slab`:

```bash
sbatch continue_mixed_realfft.sh
```

Default: resume the most recently modified **recognized `restart.chk`** in that
job folder and finish the original 10000 ps / 10 ns physical-time target.
Both original canceled runs and new production continuations are recognized.
Diagnostic runs marked `production_continuation: false` are excluded. A stale
`run.json` status of `running` is not treated as evidence that its old job is
still active. The actual saved step/time comes from loading the checkpoint,
not from the CSV or manifest. Stop all older writers before submitting.

Optional duration is **additional ps**, for example:

```bash
sbatch continue_mixed_realfft.sh 1000
```

This adds 1 ns, not 1000 steps. At 0.5 fs, 1000 fs = 1 ps = 2000 steps.
The script preserves the source temperature, NVT ensemble, neutral XML, OPLS
bonding, corrected scales/CUDA kernels, cutoff, PME meshes and polarization
settings. Only precision/implementation and timestep change. No minimization
or velocity reseeding is performed. Existing `run_phyneo.sh` files still launch
the OLD fresh double-precision runs; use the new continuation scripts instead.

## Checkpoint conversion

Old double-precision binary checkpoints are not loaded directly into mixed
Contexts. A separate process loads each checkpoint with its original pinned
libraries, precision, OpenMM version and integrator timestep. It writes a
portable State containing the saved positions, velocities, box and time.
The mixed Context receives that physical state and a fresh thermostat random
stream; its seed is recorded. Stored LangevinMiddle half-step velocities are
copied as-is, without resampling, scaling or an extra force kick. This change
of precision/timestep is a physical-state continuation, not a bitwise continuation
of the old stochastic trajectory. Converted segments reset their step count
to zero while retaining physical simulation time.

The first mixed-context position upload can trigger periodic molecule
reordering with FP32 image translations in OpenMM 8.5.1. The runner detects
this small coordinate roundoff, reuploads the same saved positions after the
initial reorder, and still requires positions/velocities to match within
1e-10 nm / nm ps^-1 before starting. It does not merely loosen the check.
See OpenMM's [setPositions implementation](https://github.com/openmm/openmm/blob/8.5.1/platforms/common/src/CommonKernels.cpp)
and [mixed atom-reordering implementation](https://github.com/openmm/openmm/blob/8.5.1/platforms/common/src/ComputeContext.cpp).

Future restarts from these same all-mixed/0.5-fs binaries load the mixed binary
checkpoint directly, preserving its RNG/integrator state. Missing/changed
libraries, incompatible OpenMM, changed model/topology or failed checkpoint
loading abort; there is no silent fallback to the initial PDB or an old DCD frame.
Changing GPU architecture/OpenMM may invalidate binary checkpoints. This is a
same-cluster workflow, not a checkpoint-portability guarantee.

## Outputs and time limits

Each submission makes a new `*_mixed_realfft_0p5fs_*` subdirectory in the same
temperature folder. Old trajectories/checkpoints are not appended or modified.

- DCD trajectory, thermodynamic CSV and atomic checkpoint every **2000 steps
  / 1 ps**, retaining the original trajectory frame spacing despite the smaller
  integration timestep. No PDB trajectory is written.
- `restart.chk` plus a previous distinct-step checkpoint for recovery.
- Snapshot of the source checkpoint/manifest; portable source State for the
  double-to-mixed conversion; initial/final State XMLs; detailed `run.json`.
- DCD time is segment-relative; `start_time_ps` records the physical-time offset.
  CSV time is the Context's continuing physical time.
- Slurm requests USR1 three minutes before the 48-hour limit. The runner checks
  stop signals between chunks of at most 1 ps, then saves a checkpoint and State.
  Hard kills cannot be handled; the latest periodic checkpoint remains usable.
- A folder lock prevents two copies of the new submission script from running
  concurrently. It does not lock older scripts that do not participate.

After a time-limited job ends, resubmit the same script: it selects the latest
recognized checkpoint and retains the physical-time target. To explicitly pin
a source instead, export `PHYNEO_SOURCE_RUN=/absolute/path/to/run` before `sbatch`.
Files in `all_mixed_realfft/` are copied runtime/source files, not symlinks to the
experimental working directory. This cluster's conda/core OpenMM dependencies
remain shared and hash/version checked.

The new implementation remains experimental. The earlier box-history issue and
mixed small-energy-difference noise remain relevant to test-area analysis; a
short finite MD test does not establish long-term stability or surface tension
accuracy. See `RESULTS.md` for the precision experiment.
