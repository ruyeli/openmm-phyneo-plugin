"""Resolve ATM energies by distance to the slab center for each input structure."""
import argparse
from io import StringIO
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from openmm import app
from phyneo_atm import hexane_sites, read_c9


def layers(t, executable):
    model = Path(os.environ['TMPDIR'])/f'ep05987_hex{t}K'
    info = json.loads((model/'export.json').read_text())
    data = np.load(model/'dmff_reference.npz')
    lengths, x = data['box_nm'].diagonal(), data['positions_nm']
    records = Path(os.environ['SLAB']).parent/'alpha'/'runs'/f'{t}K'
    old = json.loads(sorted(records.glob('slab_*Z_*/run.json'))[0].read_text())
    pdb = app.PDBFile(info['pdb'])
    types, mol = hexane_sites(pdb.topology, old['xml'])
    n = info['molecules']
    if not np.array_equal(mol, np.repeat(np.arange(n), 20)):
        raise ValueError('Molecule order')
    stream = StringIO()
    print(len(x), n, *lengths, *(1.09*read_c9().ravel()), file=stream)
    np.savetxt(stream, np.column_stack([x, types, mol]), fmt='%.17g %.17g %.17g %d %d')
    output = subprocess.run([executable], input=stream.getvalue(), text=True, check=True, stdout=subprocess.PIPE)
    energies = np.loadtxt(StringIO(output.stdout))
    if energies.shape != (n, 3) or not np.isfinite(energies).all():
        raise ValueError('Invalid layer output')
    # COM is defined on whole molecules. Use the periodic circular mean of z.
    mass = np.where(np.isin(types[:20], [0, 2]), 12.011, 1.008)
    z = np.average(x[:, 2].reshape(n, 20), axis=1, weights=mass)
    L = lengths[2]
    mid = (np.angle(np.mean(np.exp(2j*np.pi*z/L)))*L/(2*np.pi)) % L
    distance = np.abs((z-mid+L/2) % L-L/2)
    rows = []
    for lo in np.arange(0., L/2, .5):
        mask = (distance >= lo) & (distance < lo+.5)
        if mask.any():
            rows.append(dict(lo_nm=lo, hi_nm=min(lo+.5, L/2), molecules=int(mask.sum()),
                             mean=energies[mask].mean(axis=0).tolist()))
    result = dict(T=t, molecules=n, mid_nm=mid, totals=energies.sum(axis=0).tolist(),
                  per_molecule=energies.mean(axis=0).tolist(), layers=rows)
    print(t, result['totals'], result['per_molecule'], rows[:2], flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    program = Path(os.environ['TMPDIR'])/'slab_layers'
    subprocess.run(['c++', '-std=c++17', '-O3', '-fopenmp', str(Path(__file__).with_name('SlabLayers.cpp')),
                    '-o', str(program)], check=True)
    report = dict(rc_nm=[.9, 1., 1.2], rs_nm=[.8, .9, 1.1], scale=1.09,
                  rows=[layers(t, program) for t in (450, 350, 400)])
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
