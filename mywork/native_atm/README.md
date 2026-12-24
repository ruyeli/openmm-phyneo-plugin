# Native ATM for PhyNEO in OpenMM

This module adds an opt-in Axilrod–Teller–Muto (ATM) force to the [sGNN hexane workflow](../sgnn_md/README.md). It also provides an optimized sGNN export and a separate GPU adapter for the native C6/C8/C10 dispersion correction. The existing OpenMM plugin and its defaults are unchanged.

## Build and test

Use a GPU compute node with one visible NVIDIA GPU, CMake, a CUDA toolkit, a compatible C++17 compiler with OpenMP, `patch`, NumPy and OpenMM including its CUDA plugin. The build expects OpenMM headers, libraries and plugins under `CONDA_PREFIX`. We tested with OpenMM 8.5.1 and CUDA 13. Run these commands from the repository root in the activated environment. Select the CUDA architecture of the target GPU. Blackwell compute capability 12.0 uses `120`.

```bash
cd mywork/native_atm
export RT="$(cd .. && pwd)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_ARCH=120
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DOPENMM_DIR="$CONDA_PREFIX" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DATM_NATIVE_DISPERSION="$RT/native_dispersion" -DATM_DEVICE_DISPERSION=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

For just the ATM library, use `-DATM_NATIVE_DISPERSION=` in place of the two dispersion options. The optional adapters patch private build copies of the [native dispersion sources](../native_dispersion/). Keep the upstream [notice](../native_dispersion/NOTICE.txt) and [DMFF license](../native_dispersion/LICENSE.DMFF) with those sources.

The following tests use the included [hexane fixtures](../c9/tests/). Set `TMPDIR` to a writable job scratch directory. The Python tests use the same `PYTHONPATH` as above.

```bash
python tests/validate.py --platforms Reference CPU CUDA --mixed-smoke --out "$TMPDIR/validation.json"
python tests/mixed.py --out "$TMPDIR/mixed.json"
```

To compare the grid binding on CPU and Reference with the original correction, build the original library too.

```bash
cmake -S "$RT/native_dispersion" -B "$RT/native_dispersion/build" \
    -DCMAKE_BUILD_TYPE=Release -DOPENMM_DIR="$CONDA_PREFIX" \
    -DPOCKETFFT_INCLUDE_DIR="$RT/native_dispersion/vendor" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
cmake --build "$RT/native_dispersion/build" --target NativeDispersion --parallel 4
python tests/grid_binding.py
```

## Attach ATM

The [C9 table](../c9/c9_table.csv) uses four all-atom hexane site types from the epoch 1500 XML. Each accepted triangle contains atoms from three distinct molecules. The force closes periodic triangles using consistent images and switches each edge independently. A monomer or dimer has zero ATM energy. Keep `c9` and `native_atm` as sibling directories.

For the mixed slab configuration, start with the epoch 1500 System, the matching PDB topology and plugin XML. Attach the forces before creating the OpenMM Context.

```python
from phyneo_atm import add_atm, add_pair_margin, hexane_sites

types, molecules = hexane_sites(pdb.topology, xml_path)
add_pair_margin(system, margin=0.001)
atm_index = add_atm(system, types, molecules, rc=1.0, rs=0.9, scale=1.09,
                    arithmetic="mixed", search="cell", skin=0.2, kernel="fused")
```

The zero-energy margin widens candidate collection for the existing periodic short-range force. Its physical cutoff stays at 0.7 nm. The independent ATM list uses a 0.2 nm buffer and checks active edges every step. Overflowing rows are recomputed by the warp kernel. The alternative `shared`, `split` and `tiles` searches require the separate shared dispersion adapter. See [the binding](phyneo_atm.py) for options and [the slab test](tests/slab_nvt.py) for system construction.

Set the CUDA Context precision independently. Reference and CPU use double precision. The tested configuration uses a single GPU and orthorhombic periodic boxes with lengths greater than twice the applicable cutoff. Recreate the System before loading a checkpoint. The ATM force has no XML serialization proxy.

## Dispersion grid

Use [the adaptive binding](dispersion_grid.py) when constructing the dispersion correction. Attach exactly one PME-minus-cutoff correction per System. Supply the per-particle C6, C8 and C10 coefficients in the same nm and kJ/mol units as [the native binding](../native_dispersion/native.py).

```python
from dispersion_grid import add_adaptive_dispersion, grid_for_box, mesh_status

grid = grid_for_box(box_nm, cutoff=0.7, tolerance=1e-4)
correction = add_adaptive_dispersion(system, coefficients, box_nm,
                                     cutoff=0.7, tolerance=1e-4, group=30)
# After creating the Context and setting the box and positions
context.getState(getEnergy=True, groups={30})
print(mesh_status(context))
```

For each axis the [selector](dispersion/Grid.h) rounds the native minimum upward to the smallest supported multiple of four with prime factors drawn from 2, 3, 5 and 7. The adapter reuses FFT plans until the chosen dimensions change. The spacing limit is preserved. The timing gain depends on the FFT shape and GPU. Grid transitions can introduce small energy jumps. Check pressure-sensitive simulations separately.

## Export an optimized sGNN

Use [the runner](../sgnn_md/runner/README.md) to create a fresh homogeneous hexane export containing `export.json` and `sgnn_graph.npz`. From `mywork/native_atm` with a compatible PyTorch runtime, run

```bash
PYTHONPATH="../sgnn_md/runner:$PYTHONPATH" python sgnn_features.py "$MODEL_DIR" map_edges_split
```

Select `sgnn_map_edges_split.pt` as the TorchForce model. The exporter reuses distinct input rows and directed displacements, precomputes the linear message mapping and caches the first-layer atom-type contribution. `reuse_edges` retains the original first layer and message order. Both recalculate geometry every step. Regenerate the export after changing the checkpoint or molecule count, then compare energies and forces on identical coordinates. No training checkpoint is distributed here.

## Validation scope

The mixed slab tests used the epoch 1500 pair model, epoch 5987 sGNN and a 0.5 fs timestep with all forces evaluated every step. The 450 K system of 1,323 hexanes reached 5.74 ns/day in a short NVT benchmark on an RTX PRO 6000 Blackwell GPU. These timings do not establish long-term stability or equilibrium properties.

[run_checks.sh](run_checks.sh) contains the development and profiling workflows. The `validate` and `bench` modes use the bundled fixtures. Extended modes require external runtime builds, trained models, slab or liquid archives and, for profiling, CUPTI. The script lists the input variables and expected archive layout. Keep the local runtime and library checks when reproducing an archived experiment.

For OpenMM-Torch with CUDA graphs, verify energy reporting after position changes. On the tested runtime a joint energy and force query could return a stale scalar. The comparison refreshed energy at the same coordinates before joint queries. Check near-cutoff mixed-precision effects separately from PME interpolation error.
