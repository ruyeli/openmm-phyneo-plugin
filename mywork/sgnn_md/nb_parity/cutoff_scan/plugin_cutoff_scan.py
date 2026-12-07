"""Production plugin nonbonded energy of isolated molecules vs real-space cutoff, against the gas-phase reference.

The reference is DMFF CutoffPeriodic at 2.4 nm (kappa = 0, no reciprocal space: a plain direct sum with all pairs
within 5 bonds excluded), the setting used for the sGNN labels. A correct Ewald sum for one neutral molecule in a
5 nm box must reproduce it at any real-space cutoff.
For each cutoff the production runtime builds the system (PME, mutual polarization, native dispersion PME,
m=p=d=[1,0,0,0,0,0], ep1500 XML); only CUTOFF_NM is changed. Energies per force group, CUDA double.
Also records, per conformer, the pairs within 5 bonds (graph distance 1..5) that lie beyond each cutoff.

Usage (phyneo_env, GPU): python -B plugin_cutoff_scan.py octane|hexane N RC [RC ...]
Writes scan_<molecule>.npz.
"""
import os
import sys
import pickle
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUNTIME = Path('/projects/co/jyeo1/neural/rli10/phyneo_openmm/openmm_hexane_neutral/all_mixed_realfft')
XML = Path('/projects/co/jyeo1/neural/rli10/phyneo_openmm/neutral_ep1500_transfer/model/phyneo_hexane_opls_md_neutral_ep1500.xml')
TRAIN = Path('/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204')
molecule, n = sys.argv[1], int(sys.argv[2])
cutoffs = [float(x) for x in sys.argv[3:]]
sys.path.insert(0, str(RUNTIME))
import continue_md as rt  # noqa: E402
md = rt.md
md.previous.XML = md.XML = XML
md.XML_SHA256 = md.previous.sha256(XML)
mm, app, unit, plugin, np, libraries = rt.import_runtime()

if molecule == 'octane':
    pdb = app.PDBFile(str(TRAIN/'pe8.pdb'))
    data = pickle.load(open(TRAIN/'dataset_test_remove_nb.pickle', 'rb'))
    xyz, ref = np.asarray(data['positions'][:n])*0.1, np.asarray(data['ff'][:n])
else:
    pdb = app.PDBFile(str(HERE/'hexane1.pdb'))
    data = np.load(HERE/'hexane_gas_reference.npz')
    xyz, ref = data['positions_nm'][:n], data['ff'][:n]
box = np.asarray(pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
natoms = pdb.topology.getNumAtoms()

# topological distance -> pairs within 5 bonds (1-2 .. 1-6), excluded from every nonbonded term in the model
nbr = [set() for _ in range(natoms)]
for a, b in pdb.topology.bonds():
    nbr[a.index].add(b.index)
    nbr[b.index].add(a.index)
within5 = []
for i in range(natoms):
    seen, frontier = {i}, {i}
    for depth in range(5):
        frontier = {j for k in frontier for j in nbr[k]} - seen
        seen |= frontier
        within5 += [(i, j) for j in frontier if j > i]
within5 = np.array(within5)
r = np.linalg.norm(xyz[:, within5[:, 0]] - xyz[:, within5[:, 1]], axis=-1)  # (n, npairs) nm
beyond = np.array([(r > c).sum(axis=1) for c in cutoffs]).T
print(f'{molecule}: {n} conformers, {len(within5)} pairs within 5 bonds, longest {r.max():.3f} nm', flush=True)

ku = unit.kilojoule_per_mole
energies, names = [], None
for rc in cutoffs:
    md.previous.CUTOFF_NM = rc
    system, native = md.previous.build_system(pdb, mm, app, unit, plugin)
    md.add_dispersion(system, box, mm, unit, np, library_path=md.LIBRARY)
    bonded = (mm.HarmonicBondForce, mm.HarmonicAngleForce, mm.PeriodicTorsionForce, mm.CMMotionRemover)
    named = sorted((f.getForceGroup(), f.getName() or type(f).__name__) for f in system.getForces() if not isinstance(f, bonded))
    groups, names = [g for g, _ in named], [nm for _, nm in named]
    ctx = mm.Context(system, mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName('CUDA'),
                     {'Precision': 'double', 'TempDirectory': os.environ['TMPDIR']})
    ctx.setPeriodicBoxVectors(*box)
    rows = []
    for x in xyz:
        ctx.setPositions(x)
        rows.append([ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(ku) for g in groups])
    rows = np.array(rows)
    energies.append(rows)
    d = rows.sum(1) - ref
    print(f'rc={rc:.2f} nm  pme={list(native.getPMEParametersInContext(ctx))}  '
          f'total-ref: mean {d.mean():+.4f} centred RMS {d.std():.4f} max {np.abs(d-d.mean()).max():.4f} kJ/mol', flush=True)
    del ctx
np.savez(HERE/f'scan_{molecule}.npz', cutoffs=cutoffs, energies=np.array(energies), group_names=np.array(names),
         ref=ref, beyond=beyond, within5=within5, pair_r=r)
