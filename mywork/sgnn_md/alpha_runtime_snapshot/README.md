# All-mixed real-FFT runtime for the two neutral hexane slabs

Use `continue_mixed_realfft.sh` in each temperature directory. It invokes
`continue_md.py` here: **0.5 fs**, original NVT temperature, latest recognized
checkpoint, no minimization or velocity reseeding, new output segment.

See `CONTINUATION.md` for submission, checkpoint conversion, automatic future
resume selection, duration semantics and safeguards. `RESULTS.md` describes
the preceding implementation/precision experiment; its raw diagnostic artifacts
and comparison scripts are retained at:

`/mnt/home/rli10/PhyNEO_codex/mywork/sr_fitting/work_nov15/mixed_realfft_candidate`

The `run_hexane_md*.py` files here supply shared model-building helpers. Calling
their fresh-MD entry points directly is **not** the continuation workflow and
would use their original 1 fs default. Use `continue_md.py` / the submission
scripts for the requested 0.5 fs checkpoint restarts.

Candidate sources, tests, pinned shared libraries and force-field files are
copies, not links to the experimental folder. Only the installed conda/core
OpenMM dependencies remain shared. The copied CUDA platform is hash-checked
against that installation and preloaded to prevent duplicate platform libraries.

These scripts do not automatically submit further jobs. Old production scripts,
trajectories, checkpoints and input PDBs are untouched.
