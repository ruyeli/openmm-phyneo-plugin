"""Step 1 (dmff env): export sGNN weights + the per-molecule graph, and DMFF reference energies/forces.

Usage: python export_sgnn.py CHECKPOINT PDB MODEL_DIR [--state STATE_XML]

PDB: hexane topology with CONECT (identical C6H14 molecules, contiguous 20-atom blocks).
STATE_XML: optional OpenMM State whose positions/box are the start structure; else PDB coordinates.
Writes MODEL_DIR/{sgnn_graph.npz, dmff_reference.npz, export.json}. The reference is evaluated
at the start structure and is used by run_sgnn_md.py for a TorchForce-vs-DMFF parity check.
Adapted from Codex's train_1204/hex_slab_350K_sgnn/export_slab.py (same graph and weight layout).
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from openmm import app, unit, XmlSerializer
from dmff.sgnn.graph import TopGraph
from dmff.sgnn.gnn import MolGNNForce

ATOMS_PER_MOLECULE = 20


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def whole_molecules(xyz, box):
    """Unwrap each molecule along its atoms, then put its centre in the primary cell."""
    inv = np.linalg.inv(box)
    first = xyz[:, :1, :]
    d = xyz - first
    d -= np.round(d @ inv) @ box
    xyz = first + d
    return xyz - (np.floor(xyz.mean(axis=1) @ inv) @ box)[:, None, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('pdb', type=Path)
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('--state', type=Path)
    args = parser.parse_args()
    out = args.model_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pdb = app.PDBFile(str(args.pdb))
    if args.state:
        state = XmlSerializer.deserialize(args.state.read_text())
        box = np.array(state.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
        xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    else:
        box = np.array(pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
        xyz = np.array(pdb.positions.value_in_unit(unit.nanometer))
    natoms = pdb.topology.getNumAtoms()
    assert natoms % ATOMS_PER_MOLECULE == 0 and len(xyz) == natoms
    nmol = natoms // ATOMS_PER_MOLECULE
    xyz = whole_molecules(np.asarray(xyz).reshape(nmol, ATOMS_PER_MOLECULE, 3), box)
    elements = np.array([a.element.symbol for a in pdb.topology.atoms()]).reshape(nmol, ATOMS_PER_MOLECULE)
    assert np.all(elements == elements[0]) and list(elements[0]).count('C') == 6
    edges = [[] for _ in range(nmol)]
    for a, b in pdb.topology.bonds():
        assert a.index // ATOMS_PER_MOLECULE == b.index // ATOMS_PER_MOLECULE, 'bond between molecules'
        edges[a.index // ATOMS_PER_MOLECULE].append(tuple(sorted((a.index % 20, b.index % 20))))
    bonds = sorted(edges[0])
    assert len(bonds) == 19 and all(sorted(e) == bonds for e in edges), 'molecules differ in atom order'

    g = TopGraph(elements[0], bonds, xyz[0]*10, box*10)
    model = MolGNNForce(g, nn=1)
    model.load_params(str(args.checkpoint))
    p = model.params
    arrays = {k: np.asarray(getattr(g, k)) for k in
              ('bonds', 'angles', 'diheds', 'b0', 'cos_a0', 'weights', 'nb_connect',
               'fscale_bond', 'fscale_angle', 'max_valence')}
    arrays.update({'fi_'+k: np.asarray(v) for k, v in g.feature_indices.items()})
    arrays.update(box=box*10, feat_atypes=g.feature_atypes, sigma=model.sigma, mu=model.mu,
                  w=p['w'], fcf_w=p['fc_final.weight'], fcf_b=p['fc_final.bias'])
    for stage in ('fc0', 'fc1'):
        for key, short in [('weight', 'w'), ('bias', 'b')]:
            values = p[stage+'.'+key]
            arr = np.empty(len(values), dtype=object)
            for i, v in enumerate(values):
                arr[i] = np.asarray(v)
            arrays[stage+'_'+short] = arr
    np.savez_compressed(out/'sgnn_graph.npz', **arrays)

    def energy(x):  # x in nm; forces come out in kJ/mol/nm
        return model.forward(x*10, jnp.array(box*10), p)
    evaluate = jax.jit(jax.vmap(jax.value_and_grad(energy)))
    energies, forces = [], []
    for start in range(0, nmol, 14):
        e, grad = evaluate(xyz[start:start+14])
        energies.extend(np.asarray(e))
        forces.extend(-np.asarray(grad))
    energies, forces = np.array(energies), np.array(forces)
    assert np.isfinite(energies).all() and np.isfinite(forces).all()
    np.savez_compressed(out/'dmff_reference.npz', energies=energies, forces=forces,
                        positions_nm=xyz.reshape(-1, 3), box_nm=box)
    info = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest(args.checkpoint),
                pdb=str(args.pdb.resolve()), pdb_sha256=digest(args.pdb),
                state=str(args.state.resolve()) if args.state else None,
                state_sha256=digest(args.state) if args.state else None,
                molecules=nmol, atoms_per_molecule=ATOMS_PER_MOLECULE,
                dmff_summed_energy_kj_mol=float(energies.sum()), jax_backend=jax.default_backend())
    (out/'export.json').write_text(json.dumps(info, indent=2)+'\n')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
