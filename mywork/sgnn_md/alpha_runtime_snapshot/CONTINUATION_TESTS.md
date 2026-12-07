# Checkpoint continuation validation — 2026-11-16 UTC

The deployed `continue_md.py` was exercised directly on the allocated GPU,
without submitting either production job. Both tests started from the canceled
jobs' original binary checkpoints, not their initial PDB coordinates.

| Test | Atoms | Start/end physical time | Steps | Timestep | Result |
|---|---:|---|---:|---|---|
| 350 K NVT | 20,440 | 98 → 99 ps | 2000 | 0.5 fs | Complete, finite energies/forces |
| 450 K NVT | 26,460 | 81 → 82 ps | 2000 | 0.5 fs | Complete, finite energies/forces |

The user subsequently said the 350 K test was sufficient. The 450 K test had
already completed when its status was checked; no further GPU tests were run.

Both use the pinned all-mixed real-FFT electrostatic and dispersion libraries.
The original checkpoint readers used the source double-precision libraries.
No minimization or velocity resampling occurred. Saved box and physical time
were retained; conversion starts a new thermostat RNG stream, with its seed
recorded. Future compatible mixed/0.5-fs restarts preserve the checkpoint RNG.

For 350/450 K, maximum position-transfer differences were respectively
2.84e-14 / 5.68e-14 nm, and velocities matched exactly. Initial potential-energy
changes after precision conversion were +0.136905 / +0.051067 kJ/mol.

The first 350 K attempt intentionally stopped before integration when the
strict transfer check caught ~1.10e-6 nm initial periodic-reordering roundoff.
The deployed fix reuploads saved positions after that first reorder and retains
the original 1e-10 tolerance. The failed attempt is preserved separately.
See `CONTINUATION.md` for the OpenMM source references and conversion details.

Each successful test wrote a DCD frame, thermodynamic CSV, checkpoint, previous
checkpoint, portable State files and a completion manifest. The 350 K DCD header
was checked: one frame, first step 2000, interval 2000. CSV speed on the first
and only report is not a useful throughput estimate. This is a short restart/
finite-value test, not a long-term stability or ensemble validation.

The source checkpoint SHA256 values were rechecked after both runs and are
unchanged. Test directories are outside the production temperature folders and
marked `production_continuation: false`, so automatic production source
selection will not choose them.

Raw successful outputs:

- `/mnt/home/rli10/PhyNEO_codex/mywork/sr_fitting/work_nov15/mixed_realfft_candidate/continuation_validation/350/em_phyneo_mixed_realfft_0p5fs_20261116T043459Z_cd492253`
- `/mnt/home/rli10/PhyNEO_codex/mywork/sr_fitting/work_nov15/mixed_realfft_candidate/continuation_validation/450/phyneo_slab_450_whole_mixed_realfft_0p5fs_20261116T043622Z_bc220a0d`

Submit from either temperature directory with:

```bash
sbatch continue_mixed_realfft.sh
```

Default target remains 10000 ps physical time. At the currently selected
original checkpoints this means 19,804,000 remaining steps at 350 K and
19,838,000 at 450 K. The runtime is a copied package in `../all_mixed_realfft/`.
Old scripts and original trajectories/checkpoints remain untouched.
