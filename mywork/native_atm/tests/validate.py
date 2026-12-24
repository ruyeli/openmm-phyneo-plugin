"""Compare the native force with the supplied C9 fixtures and independent identities."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

from bench import DATA, context, make_system
from phyneo_atm import GROUP, SCALE_NAME, add_atm, last_count, read_c9

EXPECTED = json.loads((DATA/'expected.json').read_text())
ENERGY = unit.kilojoule_per_mole
FORCE = ENERGY / unit.nanometer


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def sample(ctx, idx, x, scale=1.):
    ctx.setParameter(SCALE_NAME, scale)
    ctx.setPositions(x)
    state = ctx.getState(getEnergy=True, getForces=True, groups={GROUP})
    e = float(state.getPotentialEnergy().value_in_unit(ENERGY))
    f = state.getForces(asNumpy=True).value_in_unit(FORCE)
    check(np.isfinite(e) and np.isfinite(f).all(), 'nonfinite state')
    return e, f, last_count(ctx, idx)


def energy(ctx, x):
    ctx.setPositions(x)
    return ctx.getState(getEnergy=True, groups={GROUP}).getPotentialEnergy().value_in_unit(ENERGY)


def finite_diff(ctx, x, analytic):
    h = 1.e-6
    errors = []
    for i, k in [(0, 0), (4, 2), (19, 0), (20, 2), (25, 0), (33, 2), (45, 1), (59, 2)]:
        dx = np.zeros_like(x)
        dx[i, k] = h
        fd = (energy(ctx, x-dx)-energy(ctx, x+dx))/(2*h)
        errors.append(abs(fd-analytic[i, k]))
    err = float(max(errors))
    check(err < 3e-7, f'finite differences: {err}')
    return err


def trimers(platform, precision, switched):
    data = np.load(DATA/'trimers.npz')
    system = make_system(len(data['type']), 5.)
    idx = add_atm(system, data['type'], data['molecule'], periodic=False,
                  rc=.8 if switched else None, rs=.7 if switched else None, scale=1.)
    ctx = context(system, platform, precision)
    fields = 'E_rc0p8_switch0p7' if switched else 'E_no_cutoff'
    rows = {}
    for name, x, expected_f in zip(data['ids'], data['x_nm'], data['F_rc0p8_switch0p7']):
        e, f, count = sample(ctx, idx, x)
        de = abs(e-EXPECTED['trimers'][name][fields])
        net = float(np.max(abs(f.sum(axis=0))))
        row = dict(energy=e, error=de, triples=count, max_net_force=net)
        check(de < 1.e-10 and net < 1.e-6, f'{name} energy or net force: {row}')
        if switched:
            row['max_force_error'] = float(np.max(abs(f-expected_f)))
            check(row['max_force_error'] < 5e-7, f'{name} force: {row}')
        else:
            check(count == 8000, 'Expected exactly 20^3 triples')
        rows[str(name)] = row
    if switched:
        x = data['x_nm'][0]
        e, f, count = sample(ctx, idx, x)
        rows['finite_difference_max'] = finite_diff(ctx, x, f)
        es, fs, ns = sample(ctx, idx, x, 1.09)
        check(abs(es-e*1.09) < 1e-10 and np.max(abs(fs-1.09*f)) < 1e-6 and ns == count,
              'scale changed geometry or failed to scale energy/forces')
        check(ctx.getState(getEnergy=True, groups={0}).getPotentialEnergy().value_in_unit(ENERGY) == 0,
              'force group isolation')
        zero, fzero, _ = sample(ctx, idx, x, 0.)
        check(zero == 0 and not fzero.any(), 'zero scale')
    return rows


def liquid(platform, precision, rc, rs, baseline):
    data = np.load(DATA/'liquid_frame.npz')
    key = f'rc{rc}_switch{rs}' if rs < rc else f'rc{rc}_sharp'
    ref = EXPECTED['liquid_frame'][key]
    box, x = float(data['box_nm']), data['x_nm']
    system = make_system(len(x), box)
    idx = add_atm(system, data['type'], data['molecule'], rc=rc, rs=rs, scale=1.)
    ctx = context(system, platform, precision)
    e, f, count = sample(ctx, idx, x)
    de = abs(e-ref['E_total'])
    net = float(np.max(abs(f.sum(axis=0))))
    check(de < 1.e-8 and count == ref['triples'], f'{key}: {e} {count}')
    check(net < 1.e-5, f'{key} net force {net}')
    row = dict(energy=e, error=de, triples=count, max_net_force=net)
    if key in baseline:
        df = f-baseline[key]
        row.update(cpu_force_max=float(abs(df).max()), cpu_force_rms=float(np.sqrt(np.mean(df**2))))
        check(abs(df).max() < 1e-6, f'{key} force mismatch {row}')
    else:
        baseline[key] = f
    if rc == .9 and rs == .8:
        rng = np.random.default_rng(17)
        es, fs, ns = sample(ctx, idx, x+box*rng.integers(-3, 4, x.shape), 1.09)
        row.update(reimage_scaled_dE=abs(es-1.09*e), reimage_scaled_dF=float(abs(fs-1.09*f).max()))
        check(row['reimage_scaled_dE'] < 1e-8 and row['reimage_scaled_dF'] < 2e-6 and ns == count, 'reimaging')
        # One shared Context, with box changes in both directions, including L < 3*rc.
        for length in (2.67, 2.86, box):
            ctx.setPeriodicBoxVectors(*np.diag([length]*3))
            et, ft, nt = sample(ctx, idx, x*(length/box))
            label = str(length)
            if label in baseline:
                e0, f0, n0 = baseline[label]
                check(abs(et-e0) < 1.e-8 and abs(ft-f0).max() < 1e-6 and nt == n0, 'box change')
            else:
                baseline[label] = et, ft, nt
            row[f'box_{label}'] = dict(energy=et, triples=nt)
        check(nt == count and abs(et-e) < 1.e-8 and abs(ft-f).max() < 1.e-6, 'box restoration')
        # A directional derivative includes all 6000 force components.
        d = rng.normal(size=x.shape)
        h = 1.e-6
        approx = (energy(ctx, x-h*d)-energy(ctx, x+h*d))/(2*h)
        row['directional_fd_error'] = abs(float(approx-np.sum(d*f)))
        check(row['directional_fd_error'] < 3.e-5, 'liquid finite differences')
    return key, row


def permutation(platform, precision, baseline):
    # Make molecules noncontiguous, use three unequal lengths, and bring the
    # long cutoff well above L/3. Compare in the original atom order.
    data = np.load(DATA/'liquid_frame.npz')
    x = data['x_nm']
    lengths = np.array([2.63, 2.8, 2.95])
    x = x*(lengths/float(data['box_nm']))
    order = np.random.default_rng(73).permutation(len(x))
    if 'permutation' not in baseline:
        order = np.arange(len(x))
    system = make_system(len(x), 3.)
    system.setDefaultPeriodicBoxVectors(*np.diag(lengths))
    idx = add_atm(system, data['type'][order], data['molecule'][order], rc=1.2, rs=1.1)
    ctx = context(system, platform, precision)
    e, f, count = sample(ctx, idx, x[order], 1.09)
    f = f[np.argsort(order)]
    e0, f0, n0 = baseline.setdefault('permutation', (e, f, count))
    row = dict(energy=e, triples=count, error=abs(e-e0), max_force_error=float(abs(f-f0).max()))
    check(count == n0 and row['error'] < 1.e-8 and row['max_force_error'] < 1.e-6, 'permutation')
    return row


def small(platform, precision):
    for m in (1, 2):
        d = np.load(DATA/'trimers.npz')
        n = 20*m
        system = make_system(n, 3.)
        idx = add_atm(system, d['type'][:n], d['molecule'][:n])
        ctx = context(system, platform, precision)
        e, f, count = sample(ctx, idx, d['x_nm'][0, :n])
        check(e == 0 and not f.any() and count == 0, 'nonzero monomer/dimer')
        del ctx
    system = make_system(3, 2.64)
    idx = add_atm(system, [0, 1, 2], [0, 1, 2])
    ctx = context(system, platform, precision)
    e, f, count = sample(ctx, idx, np.array([[0, 0, 0], [.88, 0, 0], [1.76, 0, 0]]))
    check(e == 0 and not f.any() and count == 0, 'included a nonclosing triangle')
    # Crossing the switch boundaries, and an exactly collinear triangle.
    for length in (.4, .8, .800001, .899999, .9, .91):
        x = np.array([[0., 0, 0], [length/2, 0, 0], [length, 0, 0]])
        e, f, count = sample(ctx, idx, x)
        if length >= .9:
            check(e == 0 and not f.any() and count == 0, 'cutoff')
        elif length <= .8:
            ref = -2*read_c9()[0, 1, 2]/(length**3/4)**3
            check(abs(e-ref) < 1.e-11 and count == 1, 'linear geometry')
        else:
            check(e <= 0 and count == 1, 'switch')
    ctx.setPeriodicBoxVectors(*np.diag([1.79, 2.64, 2.64]))
    try:
        energy(ctx, x)
    except mm.OpenMMException as error:
        check('twice the cutoff' in str(error), f'unexpected small box error: {error}')
    else:
        raise AssertionError('accepted a periodic box narrower than 2*rc')
    return 'passed'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--platforms', nargs='+', default=['Reference', 'CUDA'])
    parser.add_argument('--mixed-smoke', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    runs = [(p, 'double') for p in args.platforms]
    if args.mixed_smoke:
        runs.append(('CUDA', 'mixed'))
    baseline = {}
    report = dict(openmm=mm.__version__, threads=os.getenv('OMP_NUM_THREADS'), cases={})
    for platform, precision in runs:
        label = platform+'_'+precision
        print(label, flush=True)
        section = report['cases'][label] = {}
        section['small'] = small(platform, precision)
        section['no_cutoff'] = trimers(platform, precision, False)
        section['switched'] = trimers(platform, precision, True)
        print('monomers, dimers, PBC and 12 trimers passed', flush=True)
        for rc, rs in ((.8, .8), (.8, .7), (.9, .9), (.9, .8)):
            key, row = liquid(platform, precision, rc, rs, baseline)
            print(key, row, flush=True)
            section[key] = row
        section['permutation'] = permutation(platform, precision, baseline)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
