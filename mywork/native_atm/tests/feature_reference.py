"""Evaluate the original DMFF model on the 450 K test frames with CPU FP64."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from openmm import app
from dmff.sgnn.graph import TopGraph
from dmff.sgnn.gnn import MolGNNForce


def main():
    directory = Path(os.environ['TMPDIR'])/'ep05987_hex450K'
    info = json.loads((directory/'export.json').read_text())
    ref = np.load(directory/'dmff_reference.npz')
    box = ref['box_nm']
    n = info['atoms_per_molecule']
    pdb = app.PDBFile(info['pdb'])
    elements = np.array([atom.element.symbol for atom in pdb.topology.atoms()][:n])
    bonds = sorted(tuple(sorted((a.index, b.index))) for a, b in pdb.topology.bonds() if a.index < n)
    graph = TopGraph(elements, bonds, ref['positions_nm'][:n]*10., box*10.)
    model = MolGNNForce(graph, nn=1)
    model.load_params(info['checkpoint'])

    def energy(x):
        return model.forward(x*10., jnp.array(box*10.), model.params)

    evaluate = jax.jit(jax.vmap(jax.value_and_grad(energy)))
    if jax.default_backend() != 'cpu':
        raise ValueError('Expected CPU DMFF')
    results = {}
    for name in ('pdb', '0', '200', '1000', '2000'):
        xyz = ref['positions_nm'] if name == 'pdb' else np.load(directory/f'frame_{name}.npy')
        molecules = xyz.reshape(-1, n, 3)
        batches = [evaluate(molecules[j:j+14]) for j in range(0, len(molecules), 14)]
        energies = np.concatenate([np.asarray(e) for e, grad in batches])
        forces = -np.concatenate([np.asarray(grad) for e, grad in batches])
        if any(v.dtype != np.float64 or not np.isfinite(v).all() for v in (energies, forces)):
            raise ValueError(f'Expected finite FP64 reference at {name}')
        if name == 'pdb':
            np.testing.assert_allclose(energies, ref['energies'], rtol=0, atol=1e-9)
            np.testing.assert_allclose(forces, ref['forces'], rtol=0, atol=1e-9)
        results[name+'_energy'] = energies.sum()
        results[name+'_forces'] = forces.reshape(-1, 3)
        print(name, float(energies.sum()), flush=True)
    np.savez(directory/'frame_reference.npz', **results)


if __name__ == '__main__':
    main()
