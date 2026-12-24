"""Validate the opt-in row kernel against the CPU scan on the same 450 K slab."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import openmm as mm
from openmm import app, unit
from bench import context, make_system
from phyneo_atm import ROOT, GROUP, add_atm, last_count, hexane_sites, search_stats

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--fused', action='store_true', help='Also compare mixed fused rows with CPU double')
args = parser.parse_args()
model = Path(os.environ['TMPDIR'])/'ep05987_hex450K'
profile = json.loads((args.out.parent/'rows.json').read_text())
reference = np.load(model/'dmff_reference.npz')
box = reference['box_nm']
x = reference['positions_nm']
types, molecules = hexane_sites(app.PDBFile(profile['export']['pdb']).topology, profile['xml'])
binary = hashlib.sha256((ROOT/'build/libPhyNEOATM.so').read_bytes()).hexdigest()
if binary != profile['atm_library'] or len(x) != 26460:
    raise ValueError('Check the profile library and slab')
E = unit.kilojoule_per_mole


def boundary_frames(coords):
    # Find an existing neighbor pair and a third atom with lower index
    # and safely short edges to both atoms. Translate a whole molecule
    # just far enough for the third edge to straddle rc at FP32 resolution.
    side = box.diagonal()
    for j in range(len(coords)//2, len(coords), 20):
        d = coords-coords[j]
        d -= side*np.rint(d/side)
        r = np.linalg.norm(d, axis=1)
        for k in np.flatnonzero((abs(r-1.) < .0005) & (molecules != molecules[j])):
            candidates = ((np.arange(len(r)) < min(j,k)) & (r < .95) &
                          (np.linalg.norm(d-d[k], axis=1) < .95) &
                          (molecules != molecules[j]) & (molecules != molecules[k]))
            if not candidates.any():
                continue
            i = int(np.flatnonzero(candidates)[0])
            test = {}
            for label, target in [('below', 1.-1.e-8), ('above', 1.+1.e-8)]:
                new = coords.copy()
                new[molecules == molecules[k]] += d[k]*((target-r[k])/r[k])
                test[label] = (new, box)
            return test, dict(atoms=[i, j, int(k)], original_jk_nm=float(r[k]), offset_nm=1.e-8)
    raise RuntimeError('No near-boundary triangle found')


frames = {'pdb': (x, box)}
for step in (0, 200, 1000, 2000):
    frames[f'step_{step}'] = (np.load(model/f'frame_{step}.npy'), box)
near, boundary = boundary_frames(frames['step_0'][0])
frames.update(near)
frames['resize'] = (near['above'][0], box*np.array([1., 1., 1.003]))
frames['restore'] = (x, box)


def check_method(platform, precision, kernel, control=None):
    system = make_system(len(x), float(box[0,0]))
    system.setDefaultPeriodicBoxVectors(*box)
    idx = add_atm(system, types, molecules, rc=1., rs=.9, scale=1.09, arithmetic=precision,
                  search='scan' if platform=='CPU' else 'cell', kernel=kernel)
    ctx = context(system, platform, precision, mm.LangevinMiddleIntegrator(450., 1., .0005))
    result = dict(platform=platform, precision=precision, kernel=kernel, frames={})
    samples = {}
    for label, (coords, sides) in frames.items():
        ctx.setPeriodicBoxVectors(*sides)
        ctx.setPositions(coords)
        state = ctx.getState(getForces=True, getEnergy=True, groups={GROUP})
        energy = state.getPotentialEnergy().value_in_unit(E)
        forces = state.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
        count = last_count(ctx, idx)
        row = dict(energy=energy, triples=count, net=float(abs(forces.sum(axis=0)).max()))
        if control is not None:
            ref, f, triples = control[label]
            df = forces-f
            row.update(dE=energy-ref, max_dF=float(abs(df).max()), rms_dF=float(np.sqrt((df*df).mean())))
            de, limit = (1.e-7, 1.e-6) if precision=='double' else (5.e-4, 1.e-4)
            if not (count == triples and row['net'] == 0 and abs(row['dE']) < de and row['max_dF'] < limit):
                raise ValueError(f'{kernel} failed CPU comparison on {label}: {row}')
            if kernel in ('rows', 'fused'):
                energy_only = ctx.getState(getEnergy=True, groups={GROUP}).getPotentialEnergy().value_in_unit(E)
                if last_count(ctx, idx) != count:
                    raise ValueError('Wrong count on energy-only query')
                force_only = ctx.getState(getForces=True, groups={GROUP}).getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
                row.update(energy_only_delta=energy_only-energy,
                           force_only_delta=float(abs(force_only-forces).max()), builds=search_stats(ctx, idx)['builds'])
                if (last_count(ctx, idx) != count or abs(energy_only-energy) >= 5.e-5 or row['force_only_delta'] >= 1.e-5):
                    raise ValueError(f'Inconsistent force masks on {label}: {row}')
        samples[label] = energy, forces, count
        result['frames'][label] = row
        print(platform, precision, kernel, label, row, flush=True)
    if kernel in ('rows', 'fused'):
        rows = result['frames']
        if rows['below']['builds'] != rows['above']['builds'] or rows['resize']['builds'] != rows['above']['builds']+1:
            raise ValueError('Unexpected neighbor reuse or box invalidation')
    if platform == 'CUDA' and precision == 'mixed':
        ctx.setPositions(frames['step_0'][0])
        result['static_ms'] = {}
        for label, forces, energy in [('forces', True, False), ('energy', False, True), ('both', True, True)]:
            times = []
            for batch in range(6):
                start = time.perf_counter()
                for rep in range(10):
                    ctx.getState(getForces=forces, getEnergy=energy, groups={GROUP})
                if batch:
                    times.append(100*(time.perf_counter()-start))
            result['static_ms'][label] = dict(median=float(np.median(times)), batches=times)
    return result, samples


cpu, ref = check_method('CPU', 'double', 'warp')
if ref['below'][2] == ref['above'][2]:
    raise ValueError('Boundary did not exercise a cutoff crossing')
report = dict(atm_library=binary, boundary=boundary, cpu=cpu, tests=[])
methods = [('double', 'warp'), ('mixed', 'warp'), ('mixed', 'rows')]
if args.fused:
    methods.append(('mixed', 'fused'))
for precision, kernel in methods:
    report['tests'].append(check_method('CUDA', precision, kernel, ref)[0])
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
