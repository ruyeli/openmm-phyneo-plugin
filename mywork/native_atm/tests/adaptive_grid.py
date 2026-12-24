"""Test live box changes, a mesh transition and a rejected volume move on the warm slab."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit
from dispersion_450 import inputs, add_correction, context, make_system, E
from dispersion_grid import add_adaptive_dispersion, grid_for_box, mesh_status, DEFAULT_LIBRARY


def expected(box, alpha, tolerance):
    def length(n):
        while True:
            if n >= 6 and n % 4 == 0:
                rest = n
                for f in (2, 3, 5, 7):
                    while rest % f == 0:
                        rest //= f
                if rest == 1:
                    return n
            n += 1
    return [length(math.ceil(2*alpha*x/3/tolerance**.2)) for x in box.diagonal()]


def test(precision, coefficients, coords, initial):
    tolerance = 1e-4
    alpha = math.sqrt(-math.log(2*tolerance))/.7
    boundary = 576*3*tolerance**.2/(2*alpha)
    a, b, z = initial.diagonal()
    cases = [('warm', initial), ('same_mesh', initial*[1., 1., 1.003]),
             ('below', np.diag([a, b, boundary-1.e-8])),
             ('above', np.diag([a, b, boundary+1.e-8])),
             ('expand_x', np.diag([a*1.10, b, z])),
             ('expand_z', np.diag([a, b, z*1.10])),
             ('reject', initial), ('shrink', np.diag([a,b,z*.97])), ('restore', initial)]
    original = Path(os.environ['RT'])/'native_dispersion/build/libNativeDispersion.so'

    def create(box, grid=None):
        system = make_system(len(coords), a)
        system.setDefaultPeriodicBoxVectors(*box)
        if grid is None:
            params = add_adaptive_dispersion(system, coefficients, box, cutoff=.7, tolerance=tolerance)
            if params['grid'] != expected(box, alpha, tolerance):
                raise ValueError('Wrong initial mesh')
        else:
            params = add_correction(system, coefficients, box, cutoff=.7, grid=grid, library_path=original)
        ctx = context(system, 'CUDA', precision, mm.LangevinMiddleIntegrator(450., 1., .0005))
        ctx.setPositions(coords)
        ctx.setPositions(coords)
        return ctx, params['force_index']

    def query(ctx):
        state = ctx.getState(getForces=True, getEnergy=True, getPositions=True, groups={30})
        if abs(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)-coords).max() > 1e-9:
            raise ValueError('Positions changed')
        return (state.getPotentialEnergy().value_in_unit(E),
                state.getForces(asNumpy=True).value_in_unit(E/unit.nanometer))

    ctx, index = create(initial)
    plan = expected(initial, alpha, tolerance)
    replans = 0
    rows = {}
    for name, box in cases:
        if name == 'restore':
            ctx.loadCheckpoint(checkpoint)
        else:
            ctx.setPeriodicBoxVectors(*box)
            ctx.setPositions(coords)
            ctx.setPositions(coords)
        if name == 'warm':
            checkpoint = ctx.createCheckpoint()
        next_plan = expected(box, alpha, tolerance)
        for vectors in (box, box.diagonal()):
            if grid_for_box(vectors, .7, tolerance) != next_plan:
                raise ValueError('Preview returned a different mesh')
        replans += int(next_plan != plan)
        plan = next_plan
        # The first request after the box change need not include energy.
        ctx.getState(getForces=True, groups={30})
        energy, forces = query(ctx)
        status = mesh_status(ctx, index)
        if status != dict(grid=plan, replans=replans):
            raise ValueError(f'Unexpected mesh at {name} {status}')
        fresh, _ = create(box, plan)
        ref_e, ref_f = query(fresh)
        del fresh
        row = dict(box=box.diagonal().tolist(), energy=energy, dE=energy-ref_e,
                   max_dF=float(abs(forces-ref_f).max()), **status)
        print(precision, name, row, flush=True)
        limit_e, limit_f = (.002,.001) if precision=='mixed' else (1e-6,1e-7)
        if not (abs(row['dE']) < limit_e and row['max_dF'] < limit_f):
            raise ValueError(f'Adaptive vs fixed mesh mismatch {row}')
        rows[name] = row
    # Measure the mesh discontinuity alone with exactly the same coordinates
    # and physical box. No integrator or acceptance probability is involved.
    at_edge = np.diag([a,b,boundary])
    lhs, _ = create(at_edge, rows['below']['grid'])
    rhs, _ = create(at_edge, rows['above']['grid'])
    e1, f1 = query(lhs)
    e2, f2 = query(rhs)
    if rows['below']['grid'] == rows['above']['grid']:
        raise ValueError('No mesh transition')
    return dict(frames=rows, edge_length=boundary, transition_dE=e2-e1,
                transition_max_dF=float(abs(f2-f1).max()),
                transition_rms_dF=float(np.sqrt(np.mean((f2-f1)**2))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    info, coeffs, frames = inputs()
    report = dict(export=info, job=os.environ['SLURM_JOB_ID'], host=os.uname().nodename,
                  adapter_sha256=hashlib.sha256(DEFAULT_LIBRARY.read_bytes()).hexdigest())
    for precision in ('mixed','double'):
        report[precision] = test(precision, coeffs, *frames['warm'])
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
