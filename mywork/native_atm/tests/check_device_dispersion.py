"""Check the device adapter against the pinned mixed force on the same PME grid."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit
from dispersion_450 import inputs, add_correction, context, make_system, E, DEVICE_GRIDS


def compare(energy, forces, reference):
    delta = np.asarray(forces) - reference['forces']
    return dict(dE=float(energy-reference['energy']), max_dF=float(np.max(abs(delta))),
                rms_dF=float(np.sqrt(np.mean(delta**2))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    tmp = Path(os.environ['TMPDIR'])
    model = tmp/'ep05987_hex450K'
    info, coefficients, frames = inputs()
    library = Path(os.environ['RT'])/'native_dispersion/build/libNativeDispersion.so'
    result = dict(export=info, warm={}, snapshots={})
    fine = np.load(tmp/'fine_2400_double.npz')
    for label in DEVICE_GRIDS:
        with np.load(tmp/f'device_{label}_mixed_warm.npz') as state, \
             np.load(tmp/f'fine_{label}_mixed.npz') as reference:
            row = compare(state['energy'], state['forces'], reference)
            row['vs_fine_double'] = compare(state['energy'], state['forces'], fine)
        if (tmp/f'cpu_{label}_double_warm.npz').exists():
            with np.load(tmp/f'cpu_{label}_double_warm.npz') as cpu, \
                 np.load(tmp/f'{label}_double_warm.npz') as gpu:
                row['double_cpu_gpu'] = compare(gpu['energy'], gpu['forces'], cpu)
                if abs(row['double_cpu_gpu']['dE']) > 1.e-5 or row['double_cpu_gpu']['max_dF'] > 1.e-6:
                    raise ValueError(f'CPU vs CUDA double {label} {row}')
        if not (abs(row['dE']) < .002 and row['max_dF'] < .001):
            raise ValueError(f'Warm adapter mismatch {label} {row}')
        result['warm'][label] = row
    for path in sorted(model.glob('*_pair.npz')):
        name = path.stem[:-5]
        report = json.loads((args.folder/f'{name}.json').read_text())
        if not report['device_dispersion']:
            raise ValueError('Expected device adapter')
        coords = np.load(path)
        box = coords['box']
        system = make_system(len(coefficients), box[0, 0])
        system.setDefaultPeriodicBoxVectors(*box)
        add_correction(system, coefficients, box, cutoff=.7, grid=report['dispersion_grid'], library_path=library)
        ctx = context(system, 'CUDA', 'mixed', mm.LangevinMiddleIntegrator(450., 1., .0005))
        ctx.setPositions(coords['positions'])
        ctx.setPositions(coords['positions'])
        st = ctx.getState(getPositions=True, getEnergy=True, getForces=True, groups={30})
        if abs(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)-coords['positions']).max() > 1e-9:
            raise ValueError('Coordinates changed')
        ref = dict(energy=st.getPotentialEnergy().value_in_unit(E),
                   forces=st.getForces(asNumpy=True).value_in_unit(E/unit.nanometer))
        row = compare(coords['energy'], coords['forces'], ref)
        print(name, row, flush=True)
        if not (abs(row['dE']) < .002 and row['max_dF'] < .001):
            raise ValueError(f'Checkpoint adapter mismatch {name} {row}')
        result['snapshots'][name] = row
        del ctx, system
    if not result['snapshots']:
        raise ValueError('Missing MD checkpoint checks')
    (args.folder/'device_checks.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
