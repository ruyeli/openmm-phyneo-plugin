"""Validate dispersion grid selection and matched timings on the three archived slabs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median

import numpy as np
import openmm as mm
from openmm import app, unit
from adaptive_grid import expected
from dispersion_450 import inputs, add_correction, make_system, context, E
from dispersion_grid import add_adaptive_dispersion, mesh_status, DEFAULT_LIBRARY
from grid_convergence import away_from_cutoff
from phyneo_atm import GROUP, add_atm, hexane_sites, last_count

ORIGINAL = Path(os.environ['RT'])/'native_dispersion/build/libNativeDispersion.so'
FINE = [480, 480, 2400]


def evaluate(ctx, xyz, group):
    ctx.setPositions(xyz)
    ctx.setPositions(xyz)
    s = ctx.getState(getForces=True, getEnergy=True, getPositions=True, groups={group})
    if abs(s.getPositions(asNumpy=True).value_in_unit(unit.nanometer)-xyz).max() > 1.e-9:
        raise ValueError('Coordinate upload failed')
    return s.getPotentialEnergy().value_in_unit(E), s.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)


def delta(a, b):
    diff = a[1]-b[1]
    return dict(dE=float(a[0]-b[0]), rms_dF=float(np.sqrt(np.mean(diff*diff))), max_dF=float(abs(diff).max()))


def atm_checks(info, frames, xml):
    types, molecules = hexane_sites(app.PDBFile(info['pdb']).topology, xml)
    ref = {}
    rows = {}
    for platform, precision in [('CPU', 'double'), ('CUDA', 'mixed')]:
        coords, box = frames['warm']
        system = make_system(len(coords), box[0,0])
        system.setDefaultPeriodicBoxVectors(*box)
        gpu = platform == 'CUDA'
        index = add_atm(system, types, molecules, rc=1., rs=.9, scale=1.09, arithmetic=precision,
                        kernel='fused' if gpu else 'warp', search='cell' if gpu else 'scan')
        ctx = context(system, platform, precision)
        for label in ('pdb','warm'):
            value = evaluate(ctx, frames[label][0], GROUP)
            count = last_count(ctx, index)
            if not gpu:
                ref[label] = value, count
                continue
            row = delta(value, ref[label][0])
            row.update(triples=count, net_force=float(abs(value[1].sum(0)).max()))
            if not (count == ref[label][1] and row['net_force'] == 0. and
                    abs(row['dE']) < .0005 and row['max_dF'] < .0001):
                raise ValueError(f'ATM mismatch {row}')
            rows[label] = row
        del ctx
    return rows


def compare(folder, t):
    info, q, frames = inputs(t)
    model = Path(os.environ['TMPDIR'])/f'ep05987_hex{t}K'
    x, box = frames['warm']
    source = sorted((Path(os.environ['SLAB']).parent/f'alpha/runs/{t}K').glob('slab_*Z_*/run.json'))[0]
    archive = json.loads(source.read_text())
    fixed = archive['dispersion']['grid']
    auto = expected(box, archive['dispersion']['alpha_per_nm'], 1e-4)
    if np.any(np.array(auto) < fixed):
        raise ValueError('Mesh coarsening')
    result = dict(molecules=info['molecules'], box_nm=box.diagonal().tolist(), default_grid=fixed,
                  adaptive_grid=auto, spacing_nm=(box.diagonal()/auto).tolist(),
                  atm_vs_cpu=atm_checks(info, frames, archive['xml']), md={}, correction={})

    def dispersion(precision, grid, coords, adaptive=False, library=ORIGINAL):
        system = make_system(len(x), box[0,0])
        system.setDefaultPeriodicBoxVectors(*box)
        if adaptive:
            params = add_adaptive_dispersion(system, q, box, cutoff=.7)
        else:
            params = add_correction(system, q, box, cutoff=.7, grid=grid, library_path=library)
        if params['grid'] != grid:
            raise ValueError('Unexpected grid')
        ctx = context(system, 'CUDA', precision)
        values = [evaluate(ctx, xyz, 30) for xyz in coords]
        if adaptive and mesh_status(ctx, params['force_index']) != dict(grid=grid, replans=0):
            raise ValueError('Unexpected adaptive plan')
        return values

    coords = [frames['pdb'][0], x]
    masks = [away_from_cutoff(frame, box) for frame in coords]
    reference = dispersion('double', FINE, coords)
    for precision in ('double', 'mixed'):
        for method, grid in [('default', fixed), ('auto', auto)]:
            measured = dispersion(precision, grid, coords, method=='auto', DEFAULT_LIBRARY)
            checks = {}
            for name, row, ref, away in zip(('pdb','warm'), measured, reference, masks):
                diff = row[1]-ref[1]
                large = abs(diff).max(axis=1) > .002
                checks[name] = dict(**delta(row, ref), atoms_near_cutoff=int((~away).sum()),
                                    rms_away=float(np.sqrt(np.mean(diff[away]**2))),
                                    max_away=float(abs(diff[away]).max()),
                                    large_near=int(large[~away].sum()), large_away=int(large[away].sum()))
            result['correction'][method+'_'+precision] = checks
    runs = {}
    for method, grid in [('default',fixed), ('auto',auto)]:
        label = f'{method}_{t}'
        run = json.loads((folder/f'{label}.json').read_text())
        runs[method] = run
        expected_adapter = hashlib.sha256(DEFAULT_LIBRARY.read_bytes()).hexdigest()
        if not (run['dispersion_grid']==grid and run['adapter_sha256']==expected_adapter and
                run['features']=='map_edges_split' and run['temperature_K']==t and
                run['kernel']=='fused' and run['atm_variant']=='mixed' and run['rc_nm']==1. and
                run['prec']=='mixed' and run['step_fs']==.5 and run['steps']==2000 and
                run['warmup']==run['block_steps']==200 and run['seed']==t and run['device_dispersion'] and
                run['dispersion_alpha']==archive['dispersion']['alpha_per_nm'] and
                run['scale']==1.09 and run['rs_nm']==.9 and run['skin_nm']==.2 and
                run['export']==info and run['checkpoint_dE_atm'] < 1.e-6 and
                run['warm_atm']['triples']==result['atm_vs_cpu']['warm']['triples'] and
                all(g==dict(processes=1, own_visible=True) for g in run['gpu_load'])):
            raise ValueError(f'Invalid run {label}')
        if method == 'auto' and run['mesh_status'] != dict(grid=auto, replans=0):
            raise ValueError('Unexpected replanning')
        snap = np.load(model/f'{label}_pair.npz')
        archived, = dispersion('mixed', grid, [snap['positions']])
        diff = delta((snap['energy'],snap['forces']), archived)
        if not (abs(diff['dE']) < .002 and diff['max_dF'] < .001):
            raise ValueError(f'Checkpoint mismatch {label} {diff}')
        times = [r['ms'] for r in run['observations'] if r['ms'] is not None]
        if len(times) != 9:
            raise ValueError('Missing blocks')
        result['md'][method] = dict(ms=median(times), ns_day=43.2/median(times), elapsed_rate=43.2/mean(times),
                                     checkpoint_vs_fixed=diff, overflow_steps=sum(
                                         k['count'] for k in run['trace']['atm'] if k['kernel']=='evaluateATM'))
    for key in ('state_sha256','seed','cutoffs_nm','dispersion_alpha','pme','torchscript_sha256','atm_library',
                'c9_sha256','xml_sha256','scale','box_nm','libraries','versions','job','host',
                'runner_sha256','search','pair_margin_nm','torch_cuda_graphs','friction_per_ps'):
        if runs['default'][key] != runs['auto'][key]:
            raise ValueError(f'Unmatched {t} K {key}')
    result['speedup'] = result['md']['default']['ms']/result['md']['auto']['ms']
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    report = dict(reference=FINE, grid_rule='multiple of 4 with prime factors 2, 3, 5, 7',
                  adapter_sha256=hashlib.sha256(DEFAULT_LIBRARY.read_bytes()).hexdigest(), slabs={})
    for t in (350, 400, 450):
        report['slabs'][t] = compare(args.folder, t)
        print(t, report['slabs'][t]['md'], flush=True)
        (args.folder/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
