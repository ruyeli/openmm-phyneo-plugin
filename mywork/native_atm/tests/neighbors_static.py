"""450 K slab. Compare CUDA searches on identical frames, including changes at a fixed step."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from openmm import app
from bench import context, make_system
from validate import check, sample
from phyneo_atm import ROOT, GROUP, SEARCHES, add_atm, hexane_sites, search_stats

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--search', choices=SEARCHES, nargs='+', required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
model = Path(os.environ['TMPDIR'])/'ep05987_hex450K'
info = json.loads((model/'export.json').read_text())
data = np.load(model/'dmff_reference.npz')
box, x = data['box_nm'], data['positions_nm']
old = json.loads((ROOT/'results/slab_5987/nvt_450_mixed.json').read_text())
check(info['pdb_sha256'] == old['export']['pdb_sha256'], '450 K input')
types, molecules = hexane_sites(app.PDBFile(info['pdb']).topology, old['xml'])
check(len(types) == 26460, 'Expected 450 K hexane slab')
small = x.copy()
small[:20, 0] += .04
small[40:60, 1] -= box[1, 1]
large = x.copy()
large[:20, 0] += .11
changed = box*np.array([1., 1., 1.003])
cases = [('input', x, box), ('reuse', small, box), ('move', large, box),
         ('resize', large, changed), ('restore', x, box)]


def evaluate(search, platform, precision, control=None):
    system = make_system(len(x), float(box[0, 0]))
    system.setDefaultPeriodicBoxVectors(*box)
    idx = add_atm(system, types, molecules, rs=.9, rc=1., scale=1.09, search=search, arithmetic=precision)
    ctx = context(system, platform, precision)
    rows, samples = [], []
    for name, coords, cell in cases:
        ctx.setPeriodicBoxVectors(*cell)
        start = time.perf_counter()
        e, f, count = sample(ctx, idx, coords, 1.09)
        row = dict(case=name, energy=e, triples=count, first_ms=(time.perf_counter()-start)*1000,
                   net=float(abs(f.sum(axis=0)).max()), stats=search_stats(ctx, idx))
        if control is not None:
            ref, force, triples = control[name]
            row.update(dE=e-ref, max_dF=float(abs(f-force).max()), rms_dF=float(np.sqrt(np.mean((f-force)**2))))
            check(count == triples and row['net'] == 0., f'count/net {row}')
            check(abs(e-ref) < (1.e-7 if precision == 'double' else 5.e-4) and
                  row['max_dF'] < (1.e-6 if precision == 'double' else 1.e-4), f'precision {row}')
        rows.append(row)
        samples.append((name, (e, f, count)))
    if search != 'scan':
        check([r['stats']['builds'] for r in rows] == [1, 1, 2, 3, 4], str(rows))
    if platform == 'CPU':
        return dict(samples)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        for k in range(10):
            ctx.getState(getEnergy=True, getForces=True, groups={GROUP})
        times.append((time.perf_counter()-start)*100)
    result = dict(search=search, precision=precision, frames=rows, ms=float(np.median(times)),
                  batches_ms=times, final_stats=search_stats(ctx, idx))
    print(search, precision, 'median ms', result['ms'], 'max energy and force errors',
          max(abs(r['dE']) for r in rows), max(r['max_dF'] for r in rows), result['final_stats'], flush=True)
    return result


control_file = Path(os.environ['TMPDIR'])/'control_450.npz'
if not control_file.exists():
    ref = evaluate('scan', 'CPU', 'double')
    np.savez(control_file, **{name+str(i): v for name, sample_data in ref.items()
                              for i, v in enumerate(sample_data)})
with np.load(control_file) as controls:
    ref = {k: (float(controls[k+'0']), controls[k+'1'], int(controls[k+'2'])) for k, _, _ in cases}
report = dict(library=hashlib.sha256((ROOT/'build/libPhyNEOATM.so').read_bytes()).hexdigest(),
              input=info['pdb_sha256'], cpu={k: dict(energy=e, triples=c) for k,(e, _, c) in ref.items()}, tests=[])
for variant in args.search:
    for p in ('mixed', 'double'):
        report['tests'].append(evaluate(variant, 'CUDA', p, ref))
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
