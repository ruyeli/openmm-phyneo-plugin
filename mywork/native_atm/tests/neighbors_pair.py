"""Exercise the real dispersion PME correction independently of the ATM force mask."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from xml.etree import ElementTree

import numpy as np
from openmm import app, unit
from phyneo_atm import GROUP, ROOT, SEARCHES, add_atm, last_count, search_stats, hexane_sites
from bench import context, make_system
from validate import check

sys.path.insert(0, os.environ['RT'])
from native_dispersion.native import add_correction

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--search', choices=SEARCHES, nargs='+', required=True)
parser.add_argument('--profile', action='store_true', help='Time list rebuilds and reuse in mixed precision')
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
temp = Path(os.environ['TMPDIR'])
model = temp/'ep05987_hex450K'
info = json.loads((model/'export.json').read_text())
data = np.load(model/'dmff_reference.npz')
box, x = data['box_nm'], data['positions_nm']
old = json.loads((ROOT/'results/slab_5987/nvt_450_mixed.json').read_text())
check(info['pdb_sha256'] == old['export']['pdb_sha256'], '450 K input')
types, molecules = hexane_sites(app.PDBFile(info['pdb']).topology, old['xml'])
params = ElementTree.parse(old['xml']).find('CustomNonbondedForce')
table = {int(a.get('type'))-6: [float(a.get(c)) for c in ('C6','C8','C10')] for a in params.findall('Atom')}
coeffs = [table[t] for t in types]
original = Path(os.environ['RT'])/'native_dispersion/build/libNativeDispersion.so'
adapter = ROOT/'build/libSharedDispersion.so'


def create_context(search, precision):
    system = make_system(len(types), box[0,0])
    system.setDefaultPeriodicBoxVectors(*box)
    correction = add_correction(system, coeffs, box, cutoff=.7,
                                library_path=original if search in ('scan', 'cell') else adapter)
    check(correction['grid'] == old['dispersion_grid'], 'Dispersion PME grid')
    idx = add_atm(system, types, molecules, rs=.9, rc=1., scale=1.09, search=search, arithmetic=precision)
    ctx = context(system, 'CUDA', precision)
    ctx.setPositions(x)
    return ctx, idx


def profile(search):
    ctx, idx = create_context(search, 'mixed')
    out = dict(search=search)
    shifted = x+np.array([.11, 0., 0.])
    # Keep the shape of the slab fixed. Translation exceeds half the skin.
    # Query each new position twice with identical upload and force masks.
    for name, groups in [('dispersion', {30}), ('both', {30, GROUP})]:
        uses_rows = search not in ('scan', 'cell') or (search == 'cell' and name == 'both')
        rebuild, reuse = [], []
        for rep in range(24):
            target = shifted if rep%2 == 0 else x
            values = []
            for changed, times in [(True, rebuild), (False, reuse)]:
                before = search_stats(ctx, idx)['builds']
                ctx.setPositions(target)
                start = time.perf_counter()
                state = ctx.getState(getForces=True, getEnergy=True, groups=groups)
                elapsed = (time.perf_counter()-start)*1000
                values.append(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
                if rep >= 4:
                    times.append(elapsed)
                    check(search_stats(ctx, idx)['builds']-before == int(changed and uses_rows),
                          f'Unexpected build count {search} {name} {rep} {changed}')
            check(abs(values[0]-values[1]) < .01, f'Rebuild changed {name} energy')
        out[name] = dict(rebuild_ms=float(np.median(rebuild)), reuse_ms=float(np.median(reuse)),
                         paired_overhead_ms=float(np.median(np.subtract(rebuild, reuse))),
                         rebuild_samples_ms=rebuild, reuse_samples_ms=reuse)
        print(search, name, 'rebuild, reuse, paired difference (ms)', out[name]['rebuild_ms'],
              out[name]['reuse_ms'], out[name]['paired_overhead_ms'], flush=True)
    return out


def exercise(search, precision):
    ctx, idx = create_context(search, precision)
    checkpoint = ctx.createCheckpoint()
    out = dict(precision=precision, search=search, frames=[])
    control = temp/f'pair_ref_{precision}.npz'
    if search != 'scan' and not control.exists():
        raise RuntimeError('Run the scan control first')
    values = {}
    # The correction includes all directed pairs. Test queries in both
    # orders, change positions without stepping, and restore the checkpoint.
    for name, move, resize, first in [('input', 0., 1., 30), ('reuse', .04, 1., GROUP),
                                      ('move', .11, 1., 30), ('box', .11, 1.003, GROUP),
                                      ('restore', 0., 1., 30)]:
        if name == 'restore':
            ctx.loadCheckpoint(checkpoint)
        else:
            coords = x.copy()
            coords[:20,0] += move
            ctx.setPeriodicBoxVectors(*(box*np.array([1., 1., resize])))
            ctx.setPositions(coords)
        row = dict(case=name)
        for g in (first, 30 if first == GROUP else GROUP):
            state = ctx.getState(getForces=True, getEnergy=True, groups={g})
            v = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            f = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
            check(np.isfinite(v) and np.isfinite(f).all(), 'Nonfinite result')
            tag = name+str(g)
            values[tag+'E'], values[tag+'F'] = v, f
            row[str(g)] = dict(energy=v)
            if search != 'scan':
                with np.load(control) as ref:
                    df = f-ref[tag+'F']
                    row[str(g)].update(dE=float(v-ref[tag+'E']), max_dF=float(abs(df).max()),
                                       rms_dF=float(np.sqrt(np.mean(df*df))))
                    de_limit, df_limit = ((1.e-7, 1.e-6) if precision == 'double' else
                                           (5.e-4, 1.e-4) if g == GROUP else (.1, .01))
                    check(abs(v-ref[tag+'E']) < de_limit and abs(df).max() < df_limit, f'{search} {row}')
        row.update(triples=last_count(ctx, idx), stats=search_stats(ctx, idx))
        values[name+'count'] = row['triples']
        if search != 'scan':
            with np.load(control) as ref:
                check(row['triples'] == int(ref[name+'count']), f'Triples {row}')
        out['frames'].append(row)
    if search == 'scan':
        np.savez(control, **values)
    else:
        check([r['stats']['builds'] for r in out['frames']] == [1, 1, 2, 3, 4], str(out))
        stats = out['frames'][-1]['stats']
        check((stats['pair_calls'] >= 5) == (search != 'cell') and stats['atm_calls'] >= 5, str(stats))
        check((stats['pair_candidates'] == stats['atm_candidates']) == (search == 'shared'), str(stats))
    print(search, precision, 'last frame', row, flush=True)
    return out


report = dict(atm_sha256=hashlib.sha256((ROOT/'build/libPhyNEOATM.so').read_bytes()).hexdigest(),
              adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
              original_sha256=hashlib.sha256(original.read_bytes()).hexdigest(), tests=[])
if args.profile:
    report['tests'] = [profile(search) for search in args.search]
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
else:
    for precision in ('double','mixed'):
        for search in args.search:
            report['tests'].append(exercise(search, precision))
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
