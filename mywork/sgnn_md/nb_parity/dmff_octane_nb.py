"""Re-evaluate the DMFF nonbonded energy of octane test conformers under several settings.

Variant 'label' repeats remove_nonbonding.py exactly (CutoffPeriodic 2.4 nm, step_pol=5) and must
reproduce the stored `ff`. Other variants change one setting at a time. Per-generator energies are
saved so the plugin mismatch can be attributed.

Usage (dmff env): python -B dmff_octane_nb.py VARIANT [N]
"""
import sys
import pickle
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from openmm import app, unit
from dmff.api import Hamiltonian
from dmff.common import nblist

HERE = Path(__file__).resolve().parent
TRAIN = Path('/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204')
variant = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
settings = {
    'label':      dict(method=app.CutoffPeriodic, rc=2.4, step_pol=5),
    'cut_conv':   dict(method=app.CutoffPeriodic, rc=2.4, step_pol=None),
    'pme24_s5':   dict(method=app.PME, rc=2.4, step_pol=5),
    'pme06_conv': dict(method=app.PME, rc=0.6, step_pol=None),
}[variant]
pdb = app.PDBFile(str(TRAIN/'pe8.pdb'))
box = jnp.array(pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
H = Hamiltonian(str(TRAIN/'output.xml'))
kw = dict(nonbondedCutoff=settings['rc']*unit.nanometer, nonbondedMethod=settings['method'], ethresh=1e-4)
if settings['step_pol'] is not None:
    kw['step_pol'] = settings['step_pol']
pots = H.createPotential(pdb.topology, **kw)
params = H.getParameters()
nbl = nblist.NeighborListFreud(box, settings['rc'], pots.meta['cov_map'])
data = pickle.load(open(TRAIN/'dataset_test_remove_nb.pickle', 'rb'))
xyz = np.asarray(data['positions'][:n]) * 0.1
names = list(pots.dmff_potentials)
wrap = jax.jit if settings["step_pol"] is not None else (lambda g: g)
funcs = {k: wrap(lambda p, b, pr, f=f: f(p, b, pr, params)) for k, f in pots.dmff_potentials.items()}
rows = []
for x in xyz:
    nbl.allocate(x, box)  # pairs depend on the conformer once rc < molecule size
    pairs = jnp.array(nbl.pairs)
    rows.append([float(funcs[k](jnp.array(x), box, pairs)) for k in names])
rows = np.array(rows)
tot = rows.sum(1)
d = tot - np.asarray(data['ff'][:n])
print(variant, names, flush=True)
print(f'{variant}: total-ff mean {d.mean():.6f} centered RMS {d.std():.6f} max {np.abs(d-d.mean()).max():.6f}', flush=True)
np.savez(HERE/f'dmff_nb_{variant}.npz', names=np.array(names), comps=rows, total=tot)
