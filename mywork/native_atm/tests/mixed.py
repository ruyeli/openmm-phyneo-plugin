"""Isolate the effect of mixed CUDA ATM arithmetic in the same mixed OpenMM Context precision."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import openmm as mm
from bench import DATA, context, make_system
from phyneo_atm import ROOT, add_atm
from validate import EXPECTED, check, energy, sample


def make_contexts(data, **kwargs):
    """CPU double, CUDA double math on mixed positions, CUDA mixed math on mixed positions."""
    cases = {}
    for label, platform, arithmetic in (('cpu', 'CPU', 'double'), ('fp64', 'CUDA', 'double'),
                                        ('mixed', 'CUDA', 'mixed')):
        system = make_system(len(data['type']), 3.)
        idx = add_atm(system, data['type'], data['molecule'], arithmetic=arithmetic, **kwargs)
        cases[label] = context(system, platform, 'mixed' if platform == 'CUDA' else 'double'), idx
    return cases


def evaluate(cases, x, scale=1., box=None):
    values = {}
    for name, (ctx, idx) in cases.items():
        if box is not None:
            ctx.setPeriodicBoxVectors(*np.diag(np.broadcast_to(box, (3,))))
        values[name] = sample(ctx, idx, x, scale)
    e0, f0, n0 = values['cpu']
    e64, f64, n64 = values['fp64']
    e, f, n = values['mixed']
    check(n == n0 == n64, f'Triple counts differ: {n} {n0} {n64}')
    check(abs(e64-e0) < 1.e-8 and abs(f64-f0).max() < 1.e-6, 'FP64 CUDA/CPU reference')
    check(not f.sum(axis=0).any(), 'Nonzero mixed net force')
    # Absolute numerical regression limits in OpenMM units, independent of trajectory comparisons.
    check(abs(e-e0) < 5.e-4 and abs(f-f0).max() < 1.e-4, 'Mixed CUDA/CPU mismatch')
    return dict(triples=n, energy=e, cpu_energy=e0, dE=e-e0,
                max_dF=float(abs(f-f0).max()), rms_dF=float(np.sqrt(np.mean((f-f0)**2))),
                cpu_rms_force=float(np.sqrt(np.mean(f0**2))), cuda_dE=e-e64,
                cuda_max_dF=float(abs(f-f64).max())), f


def trimers(switched):
    d = np.load(DATA/'trimers.npz')
    cases = make_contexts(d, periodic=False, rc=.8 if switched else None, rs=.7 if switched else None)
    rows = {}
    for name, x, force in zip(d['ids'], d['x_nm'], d['F_rc0p8_switch0p7']):
        row, f = evaluate(cases, x)
        ref = EXPECTED['trimers'][name]['E_rc0p8_switch0p7' if switched else 'E_no_cutoff']
        check(abs(row['cpu_energy']-ref) < 1.e-10 and abs(row['energy']-ref) < 1.e-6, name)
        if switched:
            row['fixture_max_dF'] = float(abs(f-force).max())
            check(row['fixture_max_dF'] < 1.e-5, 'Mixed trimer force')
        else:
            check(row['triples'] == 8000, 'Missing trimer triples')
        rows[str(name)] = row
    return rows


def small():
    d = np.load(DATA/'trimers.npz')
    for n in (20, 40):
        system = make_system(n, 3.)
        idx = add_atm(system, d['type'][:n], d['molecule'][:n], arithmetic='mixed')
        ctx = context(system, precision='mixed')
        e, f, count = sample(ctx, idx, d['x_nm'][0, :n])
        check(e == 0 and not f.any() and count == 0, 'Nonzero monomer/dimer')
        del ctx
    system = make_system(3, 2.64)
    idx = add_atm(system, [0, 1, 2], [0, 1, 2], arithmetic='mixed')
    ctx = context(system, precision='mixed')
    for length in (1.76, .9+1.e-9, .9-1.e-9, .85, .8, .4):
        x = np.array([[0., 0., 0.], [length/2, 0., 0.], [length, 0., 0.]])
        e, f, count = sample(ctx, idx, x)
        check(count == int(length < .9), f'Incorrect count at {length}')
        if length > .9:
            check(e == 0 and not f.any(), 'Nonclosing triangle or cutoff')
        if length <= .85:
            check(e < 0, 'Collinear sign')
    return 'passed'


def fixture(d, rc, rs):
    key = f'rc{rc}_switch{rs}' if rs < rc else f'rc{rc}_sharp'
    cases = make_contexts(d, rc=rc, rs=rs)
    row, _ = evaluate(cases, d['x_nm'], box=float(d['box_nm']))
    ref = EXPECTED['liquid_frame'][key]
    check(row['triples'] == ref['triples'] and abs(row['cpu_energy']-ref['E_total']) < 1.e-8, key)
    return key, row


def liquid(sites, rc):
    from cutoff_scan import frames, mass, KJ_PER_MOL_NM3_TO_BAR
    cases = make_contexts(sites, rc=rc, rs=round(rc-.1, 6))
    rows = []
    for x, length, t in zip(frames['x_nm'], frames['box_nm'], frames['time_ps']):
        row, _ = evaluate(cases, x.reshape(-1, 3), scale=1.09, box=length)
        row['time_ps'] = float(t)
        center = np.average(x, axis=1, weights=mass)[:, None]
        # Evaluate the same rigid-molecule volume perturbations on both GPU paths.
        # Use a finite step large enough to resolve a difference of FP32 terms.
        h = 1.e-4
        for name in ('mixed', 'fp64'):
            ctx, _ = cases[name]
            def shifted(d):
                ctx.setPeriodicBoxVectors(*np.eye(3)*(length*(1+d)))
                return energy(ctx, (x+d*center).reshape(-1, 3))

            row[name+'_bar'] = -(shifted(h)-shifted(-h))/(6*h*length**3)*KJ_PER_MOL_NM3_TO_BAR
        row['d_bar'] = row['mixed_bar']-row['fp64_bar']
        check(abs(row['d_bar']) < .5, 'Pressure mismatch')
        rows.append(row)
    return rows


def summarize(rows):
    rms = np.sqrt(np.mean([r['rms_dF']**2 for r in rows]))
    ref = np.sqrt(np.mean([r['cpu_rms_force']**2 for r in rows]))
    stats = dict(n=len(rows), max_abs_dE=max(abs(r['dE']) for r in rows),
                 max_dF=max(r['max_dF'] for r in rows), rms_dF=float(rms), relative_rms_dF=float(rms/ref))
    if 'd_bar' in rows[0]:
        stats.update(mean_dE=float(np.mean([r['dE'] for r in rows])),
                     mean_d_bar=float(np.mean([r['d_bar'] for r in rows])),
                     max_abs_d_bar=max(abs(r['d_bar']) for r in rows))
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frames', action='store_true', help='Also use the archived liquid frames in VAP_B2')
    args = parser.parse_args()
    result = dict(openmm=mm.__version__, threads=os.getenv('OMP_NUM_THREADS'),
                  library=hashlib.sha256((ROOT/'build/libPhyNEOATM.so').read_bytes()).hexdigest(),
                  cuda_context='mixed', cpu_arithmetic='double', small=small(), summary={})
    for key, flag in [('isolated', False), ('switched', True)]:
        result[key] = trimers(flag)
        result['summary'][key] = summarize(list(result[key].values()))
        print(key, result['summary'][key], flush=True)
    sites = np.load(DATA/'liquid_frame.npz')
    result['fixture'] = dict(fixture(sites, rc, rs) for rc, rs in ((.8, .8), (.8, .7), (.9, .9), (.9, .8)))
    result['summary']['fixture'] = summarize(list(result['fixture'].values()))
    print('fixture', result['summary']['fixture'], flush=True)
    if args.frames:
        for rc in (.9, 1., 1.2):
            key = f'liquid_{rc}'
            result[key] = liquid(sites, rc)
            result['summary'][key] = summarize(result[key])
            print(key, result['summary'][key], flush=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
