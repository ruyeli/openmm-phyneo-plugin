"""Compare general mesh rounding rules on three slabs and resized orthorhombic boxes."""
import argparse
import hashlib
import json
from math import ceil, log, prod, sqrt
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from openmm import unit
from dispersion_450 import inputs, add_correction, make_system, context, E
from dispersion_grid import DEFAULT_LIBRARY
from kernel_times import gpu_load

TOLERANCE = 1.e-4
CUTOFF = .7
ALPHA = sqrt(-log(2*TOLERANCE))/CUTOFF
SPACING = 3*TOLERANCE**.2/(2*ALPHA)
POLICIES = {'raw': (1, ()), 'smooth4': (4, (2,3,5)), 'smooth8': (8, (2,3,5)),
            'smooth16': (16, (2,3,5)), 'with7': (8, (2,3,5,7)), 'four7': (4, (2,3,5,7))}


def select(raw, multiple, primes):
    if not primes:
        return raw
    def rounded(n):
        n = ceil(max(n,6)/multiple)*multiple
        while True:
            rest = n
            for p in primes:
                while rest % p == 0:
                    rest //= p
            if rest == 1:
                return n
            n += multiple
    return tuple(rounded(n) for n in raw)


def measure(coords, box, coeffs, grid, monitor):
    system = make_system(len(coords), box[0,0])
    system.setDefaultPeriodicBoxVectors(*box)
    add_correction(system, coeffs, box, cutoff=CUTOFF, tolerance=TOLERANCE,
                   grid=grid, library_path=DEFAULT_LIBRARY)
    ctx = context(system, 'CUDA', 'mixed')
    ctx.setPositions(coords)
    ctx.setPositions(coords)
    state = ctx.getState(getForces=True, getEnergy=True, groups={30})
    f = state.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
    if not (np.isfinite(f).all() and np.isfinite(state.getPotentialEnergy().value_in_unit(E))):
        raise ValueError('Nonfinite response')
    if monitor is not None:
        monitor.append(gpu_load())
        if monitor[-1] != dict(processes=1, own_visible=True):
            raise ValueError('GPU is shared')
    times = []
    for i in range(6):
        start = perf_counter()
        for _ in range(12):
            ctx.getState(getForces=True, groups={30})
        if i:
            times.append((perf_counter()-start)*1000/12)
    return dict(grid=grid, ms=median(times), batches=times)


def cases(rng, original):
    # Use the same dimensionless range for every temperature. Resized frames
    # probe FFT performance only and are never used for dynamics.
    yield 'original', original
    for _ in range(4):
        yield 'isotropic', original*rng.uniform(.90, 1.20)
    for _ in range(6):
        yield 'anisotropic', original*rng.uniform(.90, 1.20, size=3)
    # Also test cases where simple raw rounding already has favorable factors.
    for n in (100, 112, 120, 128):
        yield 'smooth_control', np.array([n-.25,n-.25,5*n-.25])*SPACING


def summarize(rows):
    output = {}
    for kind, items in [('all', rows), ('resized', [r for r in rows if r['kind'] in ('isotropic','anisotropic')]),
                        ('controls', [r for r in rows if r['kind']=='smooth_control'])]:
        output[kind] = {}
        for policy in POLICIES:
            values = [row['measures'][policy] for row in items]
            speed = [row['measures']['raw']['ms']/v['ms'] for row,v in zip(items, values)]
            volume = [prod(v['grid'])/prod(row['measures']['raw']['grid']) for row,v in zip(items, values)]
            best = [v['ms']/min(x['ms'] for x in row['measures'].values()) for row,v in zip(items, values)]
            output[kind][policy] = dict(samples=len(items), median_speed=median(speed), min_speed=min(speed),
                slower_3pct=sum(g < .97 for g in speed), median_volume=median(volume), max_volume=max(volume),
                median_vs_fastest=median(best), max_vs_fastest=max(best))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(5987)
    order = np.random.default_rng(1500)
    rows = []
    report = dict(job=os.environ['SLURM_JOB_ID'], host=os.uname().nodename, policies=POLICIES,
                  sha256=hashlib.sha256(DEFAULT_LIBRARY.read_bytes()).hexdigest(),
                  max_spacing=SPACING, rows=rows, gpu_load=[])
    for t in (350,400,450):
        _, coeffs, frames = inputs(t)
        xyz, original = frames['warm']
        for kind, lengths in cases(rng, original.diagonal()):
            box = np.diag(lengths)
            coords = xyz*(lengths/original.diagonal())
            raw = tuple(ceil(x/SPACING) for x in lengths)
            grids = {p:select(raw, *rule) for p,rule in POLICIES.items()}
            unique = list(dict.fromkeys(grids.values()))
            order.shuffle(unique)
            if any(any(a < b for a,b in zip(grid,raw)) for grid in unique):
                raise ValueError('Coarsening')
            monitor = report['gpu_load'] if kind == 'original' else None
            times = {grid:measure(coords, box, coeffs, grid, monitor if i == 0 else None)
                     for i,grid in enumerate(unique)}
            measures = {p:times[grid] for p,grid in grids.items()}
            rows.append(dict(t=t, kind=kind, lengths=lengths.tolist(), measures=measures))
            print(t, kind, raw, {p:round(v['ms'],3) for p,v in measures.items()}, flush=True)
        report['summary'] = summarize(rows)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report['summary']['all'])
