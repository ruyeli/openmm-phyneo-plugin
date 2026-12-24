"""Isolate dispersion PME grid error at fixed box, alpha, cutoff and coordinates."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit
from scipy.spatial import cKDTree
from dispersion_450 import GRIDS, inputs, add_correction, context, make_system, E, measure


def away_from_cutoff(x, box):
    # A conservative diagnostic band, independent of which pairs rounded
    # across the cutoff. The force calculations themselves include all sites.
    lengths = box.diagonal()
    tree = cKDTree(np.mod(x, lengths), boxsize=lengths)
    i, j = tree.query_pairs(.700005, output_type='ndarray').T
    dr = x[i]-x[j]
    dr -= lengths*np.rint(dr/lengths)
    close = abs(np.linalg.norm(dr, axis=1)-.7) <= .000005
    mask = np.ones(len(x), dtype=bool)
    mask[i[close]] = mask[j[close]] = False
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    info, coefficients, raw = inputs()
    x, box = raw['warm']
    # Rigid translations probe the phase relative to the mesh. They do not
    # change any true pair separation or the exact periodic energy.
    frames = dict(pdb=raw['pdb'][0], warm=x)
    masks = {k: away_from_cutoff(coords, box) for k, coords in frames.items()}
    for i in range(1, 4):
        frames[f'translate_{i}'] = x + i*np.array([.0117, -.0143, .0091])
    library = Path(os.environ['RT'])/'native_dispersion/build/libNativeDispersion.so'
    grids = dict(GRIDS)
    for n in (128, 144, 160, 240, 360, 480):
        grids[str(5*n)] = [n, n, 5*n]
    report = dict(export=info, box=box.diagonal().tolist(), job=os.environ['SLURM_JOB_ID'],
                  host=os.uname().nodename, tests={})
    samples = {}
    for label, grid in grids.items():
        for precision in (('double', 'mixed') if grid[0] <= 160 else ('double',)):
            tag = label+'_'+precision
            system = make_system(len(x), box[0,0])
            system.setDefaultPeriodicBoxVectors(*box)
            params = add_correction(system, coefficients, box, cutoff=.7, grid=grid, library_path=library)
            ctx = context(system, 'CUDA', precision, mm.LangevinMiddleIntegrator(450., 1., .0005))
            data = {}
            for name, xyz in frames.items():
                ctx.setPositions(xyz)
                ctx.setPositions(xyz)
                state = ctx.getState(getEnergy=True, getForces=True, groups={30})
                e = state.getPotentialEnergy().value_in_unit(E)
                f = state.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
                if not (np.isfinite(e) and np.isfinite(f).all()):
                    raise ValueError(tag)
                data[name] = e, f
            samples[tag] = data
            np.savez(Path(os.environ['TMPDIR'])/f'fine_{tag}.npz',
                     energy=data['warm'][0], forces=data['warm'][1])
            result = dict(params=params, precision=precision, energy_warm=data['warm'][0])
            report['tests'][tag] = result
            if precision == 'mixed':
                ctx.setPositions(x)
                result['times'] = measure(ctx, {30})
            print(tag, data['warm'][0], result.get('times', {}).get('force', {}).get('ms'), flush=True)
            del ctx, system
    reference = samples['2400_double']
    for tag, data in samples.items():
        rows = {}
        for name, (energy, force) in data.items():
            de = energy-reference[name][0]
            df = force-reference[name][1]
            away = masks['pdb' if name == 'pdb' else 'warm']
            rows[name] = dict(dE=de, rms_dF=float(np.sqrt(np.mean(df*df))), max_dF=float(abs(df).max()),
                              atoms_near_cutoff=int((~away).sum()), max_away=float(abs(df[away]).max()),
                              rms_away=float(np.sqrt(np.mean(df[away]**2))),
                              large_near=int((abs(df[~away]).max(axis=1) > .002).sum()),
                              large_away=int((abs(df[away]).max(axis=1) > .002).sum()))
        result = report['tests'][tag]
        result['frames'] = rows
        result['max_abs_dE'] = max(abs(r['dE']) for r in rows.values())
        result['max_rms_dF'] = max(r['rms_dF'] for r in rows.values())
        result['max_dF'] = max(r['max_dF'] for r in rows.values())
    report['reference'] = '2400_double'
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
