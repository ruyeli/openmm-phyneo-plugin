"""Check OpenMM-Torch energy and force refresh on alternating 450 K slab positions."""
import argparse
import json
import os
from pathlib import Path

import run_sgnn_md as runner

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', required=True, type=Path)
args = parser.parse_args()
model = Path(os.environ['TMPDIR'])/'ep05987_hex450K'
source = sorted((Path(os.environ['SLAB']).parent/'alpha/runs/450K').glob('slab_*Z_*/run.json'))[0]
record = json.loads(source.read_text())
rt, md, mm, app, unit, plugin, np, torch, openmmtorch, platform, libs, versions = \
    runner.import_everything(record['xml'], 'mixed')
ref = np.load(model/'dmff_reference.npz')
state = mm.XmlSerializer.deserialize(source.with_name('final_state.xml').read_text())
x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).reshape(-1, 20, 3)
box = ref['box_nm']
lengths = box.diagonal()
x -= lengths*np.rint((x-x[:, :1])/lengths)
x -= lengths*np.floor(x.mean(axis=1, keepdims=True)/lengths)
frames = dict(pdb=ref['positions_nm'], warm=x.reshape(-1, 3))
script = str(model/'sgnn_box.pt')
direct = torch.jit.load(script, map_location='cuda')
reference = {}
for name, coords in frames.items():
    y = torch.tensor(coords, dtype=torch.float32, device='cuda', requires_grad=True)
    energy = direct(y, torch.tensor(box, dtype=torch.float32, device='cuda'))
    grad, = torch.autograd.grad(energy, y)
    reference[name] = float(energy.detach()), -grad.detach().cpu().numpy()
del direct, y, energy, grad
np.savez(model/'direct_450.npz', **{name+suffix: val for name, pair in reference.items()
                                   for suffix, val in zip(('_energy', '_forces'), pair)})
report = dict(versions=versions, checkpoint=json.loads((model/'export.json').read_text())['checkpoint_sha256'],
              state_sha256=runner.sha256(source.with_name('final_state.xml')), tests=[])
E = unit.kilojoule_per_mole
for graphs in (True, False):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*box)
    for i in range(len(x)*20):
        system.addParticle(1.)
    force = openmmtorch.TorchForce(script)
    force.setUsesPeriodicBoundaryConditions(True)
    force.setProperty('useCUDAGraphs', 'true' if graphs else 'false')
    system.addForce(force)
    ctx = mm.Context(system, mm.LangevinMiddleIntegrator(450., 1., .0005), platform,
                     {'Precision':'mixed', 'TempDirectory':os.environ['TMPDIR']})
    for name in ('pdb','warm','pdb','warm'):
        runner.set_positions_exactly(ctx, frames[name], unit, np)
        e, f = reference[name]
        row = dict(graphs=graphs, frame=name, direct=e)
        st = ctx.getState(getEnergy=True, getForces=True)
        row['joint'] = st.getPotentialEnergy().value_in_unit(E)
        row['second_joint'] = ctx.getState(getEnergy=True, getForces=True).getPotentialEnergy().value_in_unit(E)
        row['energy_only'] = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(E)
        row['repeat_joint'] = ctx.getState(getEnergy=True, getForces=True).getPotentialEnergy().value_in_unit(E)
        df = st.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)-f
        row.update(max_dF=float(abs(df).max()), rms_dF=float(np.sqrt(np.mean(df**2))))
        if (max(abs(row[key]-e) for key in ('energy_only', 'repeat_joint')) > .01
                or row['max_dF'] > .01 or (not graphs and abs(row['joint']-e) > .01)):
            raise ValueError(f'TorchForce mismatch after refresh: {row}')
        print(row, flush=True)
        report['tests'].append(row)
    del ctx
args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
