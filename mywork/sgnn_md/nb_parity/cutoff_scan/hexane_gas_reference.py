"""Gas-phase (label-style) nonbonded energy of isolated hexane conformers taken from the 350 K slab.

Settings identical to train_1204/remove_nonbonding.py: DMFF, CutoffPeriodic 2.4 nm, ethresh 1e-4, step_pol 5,
in a 5 nm cubic box (no periodic image within the cutoff), with the ep1500 DMFF XML
(train_1204/output.xml, byte-identical to neutral_ep1500_transfer/model/dmff_output_neutral_ep1500.xml).
Conformers: the 1022 whole molecules saved in models/ep00100_hex350K/dmff_reference.npz (slab final state).
Writes hexane1.pdb (one molecule, 5 nm box, CONECT) and hexane_gas_reference.npz (positions_nm, ff).
Usage (dmff env): JAX_PLATFORMS=cpu python -B hexane_gas_reference.py
"""
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from openmm import app, unit, Vec3
from dmff.api import Hamiltonian
from dmff.common import nblist

HERE = Path(__file__).resolve().parent
SLAB_PDB = Path('/projects/co/jyeo1/neural/rli10/phyneo_openmm/neutral_ep1500_transfer/hex_slab_350K/em_phyneo.pdb')
XML = Path('/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204/output.xml')
CONFS = Path('/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/claude_sgnn_md/models/ep00100_hex350K/dmff_reference.npz')
L = 5.0

slab = app.PDBFile(str(SLAB_PDB))
mod = app.Modeller(slab.topology, slab.positions)
mod.delete([a for a in slab.topology.atoms() if a.index >= 20])
mod.topology.setPeriodicBoxVectors([Vec3(L, 0, 0), Vec3(0, L, 0), Vec3(0, 0, L)]*unit.nanometer)
xyz = np.load(CONFS)['positions_nm'].reshape(-1, 20, 3)
xyz = xyz - xyz.mean(axis=1, keepdims=True) + L/2  # each molecule alone, centred in the box
with open(HERE/'hexane1.pdb', 'w') as f:
    app.PDBFile.writeFile(mod.topology, xyz[0]*unit.nanometer, f)
pdb = app.PDBFile(str(HERE/'hexane1.pdb'))
assert pdb.topology.getNumBonds() == 19
box = jnp.array(pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
rc = 2.4
H = Hamiltonian(str(XML))
pots = H.createPotential(pdb.topology, nonbondedCutoff=rc*unit.nanometer, nonbondedMethod=app.CutoffPeriodic,
                         ethresh=1e-4, step_pol=5)
efunc = pots.getPotentialFunc()
params = H.getParameters()
nbl = nblist.NeighborListFreud(box, rc, pots.meta['cov_map'])
nbl.allocate(jnp.array(xyz[0]), box)
pairs = nbl.pairs  # all pairs fit inside 2.4 nm for a hexane, as in remove_nonbonding.py
f = jax.jit(lambda x: efunc(x, box, pairs, params))
ff = np.array([float(f(jnp.array(x))) for x in xyz])
print('hexane gas ff: mean', ff.mean(), 'std', ff.std(), 'n', len(ff))
np.savez(HERE/'hexane_gas_reference.npz', positions_nm=xyz, ff=ff)
