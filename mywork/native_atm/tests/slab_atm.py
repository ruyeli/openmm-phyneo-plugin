"""ATM energy and force comparison on each whole-molecule slab PDB export."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from openmm import app
from bench import context, make_system
from phyneo_atm import ROOT, C9_FILE, GROUP, add_atm, hexane_sites
from validate import check, sample


def evaluate(t, cutoff):
    model = Path(os.environ['TMPDIR'])/f'ep05987_hex{t}K'
    info = json.loads((model/'export.json').read_text())
    data = np.load(model/'dmff_reference.npz')
    box, x = data['box_nm'], data['positions_nm']
    records = Path(os.environ['SLAB']).parent/'alpha'/'runs'/f'{t}K'
    old = json.loads(sorted(records.glob('slab_*Z_*/run.json'))[0].read_text())
    pdb = app.PDBFile(info['pdb'])
    types, mol = hexane_sites(pdb.topology, old['xml'])
    switch = round(cutoff-.1, 6)
    result = dict(T=t, atoms=len(x), molecules=info['molecules'], box_nm=box.diagonal().tolist(),
                  rc_nm=cutoff, rs_nm=switch, scale=1.09, pdb_sha256=info['pdb_sha256'])
    for name, platform, precision in [('cpu', 'CPU', 'double'), ('double', 'CUDA', 'double'),
                                      ('mixed', 'CUDA', 'mixed')]:
        system = make_system(len(x), box[0, 0])
        system.setDefaultPeriodicBoxVectors(*box)
        index = add_atm(system, types, mol, rc=cutoff, rs=switch, scale=1.09, arithmetic=precision)
        ctx = context(system, platform, precision)
        e, f, count = sample(ctx, index, x, 1.09)
        net = float(np.max(np.abs(np.sum(f, axis=0))))
        row = dict(energy=e, triples=count, rms_force=float(np.sqrt(np.mean(f**2))), max_net=net)
        if name == 'cpu':
            e0, f0, n0 = e, f, count
        else:
            row.update(dE=e-e0, rms_dF=float(np.sqrt(np.mean((f-f0)**2))),
                       max_dF=float(np.abs(f-f0).max()), count_difference=count-n0)
            check(net == 0 and abs(e-e0) < (1.e-7 if name == 'double' else 5.e-4)
                  and row['max_dF'] < (1.e-6 if name == 'double' else 1.e-4), str(row))
            times = []
            for batch in range(6):
                start = time.perf_counter()
                for _ in range(10):
                    ctx.getState(getEnergy=True, getForces=True, groups={GROUP})
                if batch:
                    times.append(100*(time.perf_counter()-start))
            row.update(batch_ms=times, ms=float(np.median(times)))
        result[name] = row
        print(t, cutoff, name, row, flush=True)
        del ctx
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--empty', action='store_true', help='Time the pair scan with zero triples')
    args = parser.parse_args()
    results = dict(library=hashlib.sha256((ROOT/'build/libPhyNEOATM.so').read_bytes()).hexdigest(),
                   table=hashlib.sha256(C9_FILE.read_bytes()).hexdigest(), rows=[])
    cases = [(450, 1.), (350, 1.), (400, 1.), (450, .9), (450, 1.2)]
    if args.empty:
        cases = [(t, .1) for t in (450, 350, 400)]
    for temp, rc in cases:
        row = evaluate(temp, rc)
        if args.empty:
            check(all(row[k]['triples'] == 0 for k in ('cpu', 'double', 'mixed')), 'Expected zero triples')
        results['rows'].append(row)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
