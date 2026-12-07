"""Does the CUDA-graph TorchForce give the same sGNN energy/forces as the ungraphed one at NEW positions?

Usage: python graph_parity.py MODEL_DIR NAME.pt OTHER_STATE_XML
Evaluates group 31 at (1) the export positions, (2) another state's positions, (3) after 200 MD steps
started from identical states/seeds, for useCUDAGraphs false and true.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, '/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/runner')
import run_sgnn_md as R  # noqa: E402

CASE = Path('/projects/co/jyeo1/neural/rli10/phyneo_openmm/neutral_ep1500_transfer')
PDB = CASE/'hex_slab_350K/em_phyneo.pdb'
XML = CASE/'model/phyneo_hexane_opls_md_neutral_ep1500.xml'
model_dir = Path(sys.argv[1]).resolve()
rt, md, mm, app, unit, plugin, np, torch, openmmtorch, platform, libraries, versions = R.import_everything(str(XML), 'mixed')
ref = np.load(model_dir/'dmff_reference.npz')
box = np.asarray(ref['box_nm'])
other = mm.XmlSerializer.deserialize(Path(sys.argv[3]).read_text())
other_pos = other.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
ku, fu = unit.kilojoule_per_mole, unit.kilojoule_per_mole/unit.nanometer
out = {}
for graphs in (False, True):
    cfg = dict(pdb=str(PDB), torchscript=str(model_dir/sys.argv[2]), torch_cuda_graphs=graphs)
    pdb, system, native, _, _, _ = R.build(cfg, md, mm, app, unit, plugin, np, openmmtorch, box)
    integ = mm.LangevinMiddleIntegrator(350*unit.kelvin, 1/unit.picosecond, 0.0005*unit.picoseconds)
    integ.setRandomNumberSeed(7)
    ctx = mm.Context(system, integ, platform, {'Precision': 'mixed', 'TempDirectory': os.environ['TMPDIR']})
    ctx.setPeriodicBoxVectors(*box)
    rows = []
    for label, pos in (('export', ref['positions_nm']), ('other', other_pos), ('export again', ref['positions_nm'])):
        R.set_positions_exactly(ctx, pos, unit, np)
        s = ctx.getState(getEnergy=True, getForces=True, groups={R.SGNN_GROUP})
        rows.append((label, s.getPotentialEnergy().value_in_unit(ku), s.getForces(asNumpy=True).value_in_unit(fu)))
    ctx.setVelocities(other.getVelocities())
    integ.step(200)
    s = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={R.SGNN_GROUP})
    rows.append(('after 200 steps', s.getPotentialEnergy().value_in_unit(ku), s.getForces(asNumpy=True).value_in_unit(fu)))
    out[graphs] = rows
    del ctx, integ
for (label, e0, f0), (_, e1, f1) in zip(out[False], out[True]):
    print(f'{label:16s} E(no graph)={e0:.4f} E(graph)={e1:.4f} dE={e1-e0:+.2e}  max|dF|={np.abs(f1-f0).max():.2e}')
print('DMFF export energy', float(ref['energies'].sum()))
