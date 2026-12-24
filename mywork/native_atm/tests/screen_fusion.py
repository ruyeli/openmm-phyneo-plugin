"""Time the two mixed ATM paths with identical 450 K coordinates and mask checks."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit
from bench import make_system, context
from dispersion_450 import inputs, measure, E
from phyneo_atm import GROUP, add_atm, hexane_sites, last_count

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
info, _, frames = inputs()
source = sorted((Path(os.environ['SLAB']).parent/'alpha/runs/450K').glob('slab_*Z_*/run.json'))[0]
types, molecules = hexane_sites(app.PDBFile(info['pdb']).topology, json.loads(source.read_text())['xml'])
x, box = frames['warm']
# Compress a slab snapshot just for the overflow test. Never use it for MD.
frames = {'warm': (x, box), 'dense': (x*.72, box*.72), 'restore': (x, box)}
original = {}
report = {}
for kernel in ('rows', 'fused'):
    system = make_system(len(x), box[0, 0])
    system.setDefaultPeriodicBoxVectors(*box)
    idx = add_atm(system, types, molecules, rc=1., rs=.9, scale=1.09, search='cell',
                  kernel=kernel, arithmetic='mixed')
    ctx = context(system, 'CUDA', 'mixed', mm.LangevinMiddleIntegrator(450., 1., .0005))
    rows = {}
    for name, (coords, sides) in frames.items():
        ctx.setPeriodicBoxVectors(*sides)
        ctx.setPositions(coords)
        st = ctx.getState(getForces=True, getEnergy=True, groups={GROUP})
        f = st.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
        e = st.getPotentialEnergy().value_in_unit(E)
        count = last_count(ctx, idx)
        if kernel == 'rows':
            original[name] = e, f, count
        dE = e-original[name][0]
        dF = abs(f-original[name][1]).max()
        rows[name] = dict(energy=e, triples=count, dE=dE, max_dF=float(dF))
        print(kernel, name, rows[name], flush=True)
        if not (count == original[name][2] and abs(dE) < .005 and dF < .0005 and
                abs(f.sum(0)).max() < 1e-9):
            raise ValueError('Fusion parity')
    times = measure(ctx, {GROUP})
    print(kernel, {k: v['ms'] for k,v in times.items()}, flush=True)
    report[kernel] = dict(frames=rows, times=times)
    del ctx
args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
