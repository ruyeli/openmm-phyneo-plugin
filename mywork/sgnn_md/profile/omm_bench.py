"""Time 0.5 fs LangevinMiddle steps (CUDA mixed) on the 350 K slab for several Hamiltonians.

Usage: python omm_bench.py MODEL_DIR NSTEPS VARIANT [VARIANT ...]
VARIANT: 'opls' (production OPLS + PhyNEO baseline), 'nonbonded' (PhyNEO without any bonded force),
'torchonly:NAME.pt[:graphs]' (TorchForce alone), or 'NAME.pt[:graphs]' (runner Hamiltonian).
Systems are built with run_sgnn_md.build (or the production builder for 'opls'/'nonbonded').
Real-space cutoff: environment variable SGNN_CUTOFF (nm, default 0.6) for every variant.
"""
import json
import os
import sys
import time
from pathlib import Path

RUNNER = Path('/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runner')
sys.path.insert(0, str(RUNNER))
import run_sgnn_md as R  # noqa: E402

CASE = Path('/projects/co/jyeo1/neural/rli10/phyneo_openmm/neutral_ep1500_transfer')
PDB = CASE/'hex_slab_350K/em_phyneo.pdb'
XML = CASE/'model/phyneo_hexane_opls_md_neutral_ep1500.xml'

model_dir = Path(sys.argv[1]).resolve()
nsteps = int(sys.argv[2])
variants = sys.argv[3:]
rt, md, mm, app, unit, plugin, np, torch, openmmtorch, platform, libraries, versions = \
    R.import_everything(str(XML), 'mixed')
ref = np.load(model_dir/'dmff_reference.npz')
CUTOFF = float(os.environ.get('SGNN_CUTOFF', '0.6'))
box = np.asarray(ref['box_nm'])
results = []
for variant in variants:
    parts = variant.split(':')
    kind = 'torchonly' if parts[0] == 'torchonly' else parts[0]
    if kind == 'torchonly':
        parts = parts[1:]
    if kind in ('opls', 'nonbonded'):
        pdb = app.PDBFile(str(PDB))
        md.previous.CUTOFF_NM = CUTOFF
        system, native = md.previous.build_system(pdb, mm, app, unit, plugin)
        md.add_dispersion(system, box, mm, unit, np, library_path=md.LIBRARY)
        if kind == 'nonbonded':
            for i in reversed(range(system.getNumForces())):
                if type(system.getForce(i)).__name__ in R.OPLS_TYPES:
                    system.removeForce(i)
    else:
        cfg = dict(pdb=str(PDB), torchscript=str(model_dir/parts[0]), torch_cuda_graphs=parts[-1] == 'graphs',
                   cutoff_nm=CUTOFF)
        pdb, system, native, _, _, _ = R.build(cfg, md, mm, app, unit, plugin, np, openmmtorch, box)
        if kind == 'torchonly':
            keep = {'TorchForce', 'CustomBondForce', 'CMMotionRemover'}
            for i in reversed(range(system.getNumForces())):
                if type(system.getForce(i)).__name__ not in keep:
                    system.removeForce(i)
    integ = mm.LangevinMiddleIntegrator(350*unit.kelvin, 1/unit.picosecond, 0.0005*unit.picoseconds)
    ctx = mm.Context(system, integ, platform, {'Precision': 'mixed', 'TempDirectory': os.environ['TMPDIR']})
    ctx.setPeriodicBoxVectors(*box)
    R.set_positions_exactly(ctx, ref['positions_nm'], unit, np)
    ctx.setVelocitiesToTemperature(350*unit.kelvin, 1)
    integ.step(50)  # warm-up (JIT, CUDA graph capture, neighbour lists)
    ctx.getState(getEnergy=True)
    t = time.perf_counter()
    integ.step(nsteps)
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    ms = (time.perf_counter()-t)/nsteps*1e3
    row = dict(variant=variant, cutoff_nm=CUTOFF, pme=list(native.getPMEParametersInContext(ctx)), ms_per_step=ms, ns_per_day=0.0005*86400/ms, finite=bool(np.isfinite(e)))
    results.append(row)
    print(json.dumps(row), flush=True)
    del ctx, integ
    torch.cuda.empty_cache()
(Path(__file__).resolve().parent/f'omm_bench_{os.environ.get("SLURM_JOB_ID", "nojob")}_rc{CUTOFF:g}.json').write_text(
    json.dumps(dict(device=versions['device'], nsteps=nsteps, results=results), indent=2)+'\n')
