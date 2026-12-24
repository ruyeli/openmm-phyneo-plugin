"""Time static force + energy requests on identical double precision coordinates."""
import argparse
import json
import os
import time

import numpy as np
import openmm as mm
from openmm import unit
from phyneo_atm import ROOT, GROUP

DATA = ROOT.parent / 'c9' / 'tests'


def make_system(n, length):
    system = mm.System()
    for _ in range(n):
        system.addParticle(1.)
    system.setDefaultPeriodicBoxVectors(*np.diag([length]*3))
    return system


def context(system, platform='CUDA', precision='double', integrator=None):
    properties = {'Precision': precision, 'TempDirectory': os.environ['TMPDIR']} if platform == 'CUDA' else {}
    return mm.Context(system, integrator or mm.VerletIntegrator(.0005),
                      mm.Platform.getPlatformByName(platform), properties)


def run(method, precision, rc, repeats, platform, arithmetic='double'):
    if arithmetic == 'mixed' and (method != 'native' or platform != 'CUDA'):
        raise ValueError('Mixed ATM arithmetic requires native CUDA')
    f = np.load(DATA / 'liquid_frame.npz')
    length = float(f['box_nm'])
    system = make_system(len(f['type']), length)
    rs = round(rc - .1, 6)
    if method == 'custom':
        from custom import add_custom
        if 3*rc >= length:
            raise ValueError('Custom comparison only for unambiguous periodic triangles')
        add_custom(system, f['type'], f['molecule'], rc, rs)
    else:
        from phyneo_atm import add_atm
        add_atm(system, f['type'], f['molecule'], rc=rc, rs=rs, scale=1., arithmetic=arithmetic)
    ctx = context(system, platform=platform, precision=precision)
    ctx.setPositions(f['x_nm'])

    def evaluate():
        return ctx.getState(getEnergy=True, getForces=True, groups={GROUP})

    state = evaluate()
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    if rc in (.8, .9):
        ref = json.loads((DATA/'expected.json').read_text())['liquid_frame'][f'rc{rc}_switch{rs}']['E_total']
        if abs(energy - ref) > (.0005 if precision == 'mixed' else .00001):
            raise ValueError(f'Energy mismatch: {energy} vs {ref}')
    for _ in range(3):
        evaluate()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(repeats):
            evaluate()
        times.append(1e3*(time.perf_counter()-start)/repeats)
    return dict(method=method, platform=platform, precision=precision, rc_nm=rc, rs_nm=rs, energy=energy,
                atm_arithmetic=arithmetic if method == 'native' else None,
                ms=float(np.median(times)), batches_ms=times, evals_per_batch=repeats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=('custom', 'native'))
    parser.add_argument('--precision', default='double', choices=('double', 'mixed'))
    parser.add_argument('--arithmetic', default='double', choices=('double', 'mixed'))
    parser.add_argument('--platform', default='CUDA', choices=('CPU', 'Reference', 'CUDA'))
    parser.add_argument('--rc', nargs='+', type=float, default=[.8, .9])
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    for rc in args.rc:
        print(json.dumps(run(args.method, args.precision, rc, args.repeats, args.platform, args.arithmetic)), flush=True)
