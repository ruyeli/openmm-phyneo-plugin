# Snapshot of the alpha-cluster production runtime (text only)

- **What:** a copy of `/projects/co/jyeo1/neural/rli10/phyneo_openmm/openmm_hexane_neutral/all_mixed_realfft` taken 2026-12-07, before the alpha maintenance.
- **Left out:** binaries (`electrostatics/plugins_fixed/*.so`, `native_dispersion/build/`) and `runs/`.
- **Why it is here:** `../runner/run_sgnn_md.py` imports `continue_md.py` and `run_hexane_md*.py` from this runtime (`PHYNEO_RUNTIME`). Those scripts pin SHA-256 hashes of the alpha-built CUDA and dispersion libraries.
- **On another cluster:** rebuild with `electrostatics/build.sh` and `native_dispersion/build.sh`, then validate and update the pins. Alternatively, port the runner to the portable `mywork/run_hexane_md_pme.py` workflow of this repository.
