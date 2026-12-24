"""Compare dispersion corrections on identical snapshots of the epoch 5987 slab."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
import time
from xml.etree import ElementTree

import numpy as np
import openmm as mm
from openmm import app, unit
from bench import make_system, context
from phyneo_atm import ROOT, hexane_sites
from kernel_times import gpu_load

sys.path.insert(0, os.environ['RT'])
from native_dispersion.native import add_correction

GRIDS = {'original': [118, 118, 586], '588': [120, 120, 588], '600': [120, 120, 600]}
DEVICE_GRIDS = {**GRIDS, '640': [128, 128, 640], '720': [144, 144, 720]}
E = unit.kilojoule_per_mole


def inputs(temperature=450):
    model = Path(os.environ['TMPDIR'])/f'ep05987_hex{temperature}K'
    source = sorted((Path(os.environ['SLAB']).parent/f'alpha/runs/{temperature}K').glob('slab_*Z_*/run.json'))[0]
    record = json.loads(source.read_text())
    info = json.loads((model/'export.json').read_text())
    if info['pdb_sha256'] != record['sha256']['pdb'] or info['atoms_per_molecule'] != 20:
        raise ValueError('Wrong slab')
    ref = np.load(model/'dmff_reference.npz')
    box = ref['box_nm']
    types, _ = hexane_sites(app.PDBFile(info['pdb']).topology, record['xml'])
    params = ElementTree.parse(record['xml']).find('CustomNonbondedForce')
    table = {int(a.get('type'))-6: [float(a.get(c)) for c in ('C6','C8','C10')] for a in params.findall('Atom')}
    coefficients = np.array([table[t] for t in types])
    state = mm.XmlSerializer.deserialize(source.with_name('final_state.xml').read_text())
    x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).reshape(-1, 20, 3)
    x -= box.diagonal()*np.rint((x-x[:, :1])/box.diagonal())
    x -= box.diagonal()*np.floor(x.mean(axis=1, keepdims=True)/box.diagonal())
    x = x.reshape(-1, 3)
    np.save(model/'warm.npy', x)
    moved = x.copy()
    moved[:20, 0] += .11
    shifted = x.copy()
    shifted[::3] += box[2]
    frames = {'pdb': (ref['positions_nm'], box), 'warm': (x, box), 'move': (moved, box),
              'wrapped': (shifted, box), 'resize': (x, box*[1., 1., 1.003]), 'restore': (x, box)}
    return info, coefficients, frames


def measure(ctx, groups):
    result = {}
    for name, force, energy in [('force', True, False), ('energy', False, True), ('both', True, True)]:
        timings = []
        for batch in range(8):
            start = time.perf_counter()
            for _ in range(15):
                ctx.getState(getForces=force, getEnergy=energy, groups=groups)
            if batch:
                timings.append((time.perf_counter()-start)*1000/15)
        result[name] = dict(ms=median(timings), batches=timings)
    return result


def evaluate(library, grid, platform, precision, frames, coefficients, tag):
    box = frames['warm'][1]
    system = make_system(len(coefficients), box[0,0])
    system.setDefaultPeriodicBoxVectors(*box)
    params = add_correction(system, coefficients, box, cutoff=.7, grid=grid, library_path=library)
    ctx = context(system, platform, precision, mm.LangevinMiddleIntegrator(450., 1., .0005))
    result = dict(params=params, precision=precision, platform=platform,
                  library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(), frames={})
    original = tag == 'original_mixed'
    temp = Path(os.environ['TMPDIR'])
    for name, (coords, sides) in frames.items():
        if platform == 'CPU' and name != 'warm':
            continue
        if name == 'restore':
            ctx.loadCheckpoint(checkpoint)
        else:
            ctx.setPeriodicBoxVectors(*sides)
            ctx.setPositions(coords)
            ctx.setPositions(coords)
        if name == 'warm':
            checkpoint = ctx.createCheckpoint()
        st = ctx.getState(getForces=True, getEnergy=True, getPositions=True, groups={30})
        energy = st.getPotentialEnergy().value_in_unit(E)
        forces = st.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
        pos = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        if not (np.isfinite(forces).all() and np.isfinite(energy) and np.max(abs(pos-coords)) < 1e-9):
            raise ValueError(f'Invalid state {name}')
        path = temp/f'disp_{name}.npz'
        if original:
            np.savez(path, energy=energy, forces=forces)
        with np.load(path) as ref:
            df = forces-ref['forces']
            row = dict(energy=energy, dE=float(energy-ref['energy']), max_dF=float(abs(df).max()),
                       rms_dF=float(np.sqrt(np.mean(df*df))))
        if platform == 'CUDA' and precision == 'mixed':
            f = ctx.getState(getForces=True, groups={30}).getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
            e = ctx.getState(getEnergy=True, groups={30}).getPotentialEnergy().value_in_unit(E)
            row.update(force_only_delta=float(abs(f-forces).max()), energy_only_delta=e-energy)
            if not (abs(e-energy) < .01 and row['force_only_delta'] < .01):
                raise ValueError(f'Force mask mismatch {name} {row}')
        if name == 'warm':
            np.savez(temp/f'{tag}_warm.npz', forces=forces, energy=energy)
        result['frames'][name] = row
    if platform == 'CUDA' and precision == 'mixed':
        result['times'] = measure(ctx, {30})
        result['load'] = gpu_load()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=['grid', 'device', 'cpu'], required=True)
    args = parser.parse_args()
    info, coefficients, frames = inputs()
    original = Path(os.environ['RT'])/'native_dispersion/build/libNativeDispersion.so'
    report = dict(export=info, host=os.uname().nodename, job=os.environ['SLURM_JOB_ID'], tests={})
    grids = DEVICE_GRIDS if args.mode == 'device' else GRIDS
    precisions = {'grid': ('mixed','double'), 'cpu': ('double',), 'device': ('mixed',)}
    cases = [(key, precision) for precision in precisions[args.mode] for key in grids]
    for key, precision in cases:
        tag = key+'_'+precision
        if args.mode != 'grid':
            tag = args.mode+'_'+tag
        library = ROOT/'build/libDeviceDispersion.so' if args.mode == 'device' else original
        data = evaluate(library, grids[key], 'CPU' if args.mode=='cpu' else 'CUDA', precision,
                        frames, coefficients, tag)
        report['tests'][tag] = data
        print(tag, {k: round(v['ms'],4) for k,v in data.get('times', {}).items()}, data['frames']['warm'], flush=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
