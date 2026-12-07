"""Plugin nonbonded energy of isolated octane conformers vs the DMFF `ff` used to make sGNN labels.

The production runtime (ep1500 XML, PME 0.6 nm, mutual polarization, native C6/C8/C10
dispersion PME correction, m=p=d=[1,0,0,0,0,0]) is imported read-only. The three OPLS bonded
forces are left out of the energy groups. Positions and box are those used for the labels.

Usage (phyneo_env, GPU node): python -B omm_octane_nb.py PRECISION [N_FORCE_FRAMES]
Writes omm_nb_<precision>.npz next to this script.
"""
import os
import sys
import pickle
import hashlib
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUNTIME = Path('/projects/co/jyeo1/neural/rli10/phyneo_openmm/openmm_hexane_neutral/all_mixed_realfft')
XML = Path('/projects/co/jyeo1/neural/rli10/phyneo_openmm/neutral_ep1500_transfer/model/phyneo_hexane_opls_md_neutral_ep1500.xml')
TRAIN = Path('/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204')
PDB = TRAIN/'pe8.pdb'
DATA = TRAIN/'dataset_test_remove_nb.pickle'

precision = sys.argv[1]
n_force = int(sys.argv[2]) if len(sys.argv) > 2 else 50
assert precision in ('mixed', 'double')
sys.path.insert(0, str(RUNTIME))
import continue_md as rt  # noqa: E402
md = rt.md
md.previous.XML = md.XML = XML
mm, app, unit, plugin, np, libraries = rt.import_runtime()

pdb = app.PDBFile(str(PDB))
box = np.asarray(pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
system, native = md.previous.build_system(pdb, mm, app, unit, plugin)
dispersion = md.add_dispersion(system, box, mm, unit, np, library_path=md.LIBRARY)
bonded = (mm.HarmonicBondForce, mm.HarmonicAngleForce, mm.PeriodicTorsionForce)
nb_groups = {f.getForceGroup() for f in system.getForces()
             if not isinstance(f, bonded) and not isinstance(f, mm.CMMotionRemover)}
names = {f.getForceGroup(): (f.getName() or type(f).__name__) for f in system.getForces()}
print('nonbonded groups:', {g: names[g] for g in sorted(nb_groups)}, flush=True)

data = pickle.load(open(DATA, 'rb'))
assert [a.element.symbol for a in pdb.topology.atoms()] == list(data['elements'][0])
xyz = np.asarray(data['positions']) * 0.1  # A -> nm
platform = mm.Platform.getPlatformByName('CUDA')
ctx = mm.Context(system, mm.VerletIntegrator(0.0005), platform,
                 {'Precision': precision, 'TempDirectory': os.environ['TMPDIR']})
ctx.setPeriodicBoxVectors(*box)
ku = unit.kilojoule_per_mole
energies, comps, forces = [], [], []
for i, x in enumerate(xyz):
    ctx.setPositions(x)
    s = ctx.getState(getEnergy=True, getForces=i < n_force, groups=nb_groups)
    energies.append(s.getPotentialEnergy().value_in_unit(ku))
    if i < n_force:
        forces.append(s.getForces(asNumpy=True).value_in_unit(ku/unit.nanometer))
    if i < 200:
        comps.append([ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy().value_in_unit(ku)
                      for g in sorted(nb_groups)])
energies = np.array(energies)
d = energies - np.asarray(data['ff'])
print(f'{precision}: N={len(d)} mean(omm-ff)={d.mean():.6f} centered RMS={d.std():.6f} '
      f'max|centered|={np.abs(d-d.mean()).max():.6f} kJ/mol; std(ff)={np.std(data["ff"]):.4f}', flush=True)
np.savez(HERE/f'omm_nb_{precision}.npz', energies=energies, ff=np.asarray(data['ff']),
         forces=np.array(forces), comps=np.array(comps), groups=np.array(sorted(nb_groups)),
         group_names=np.array([names[g] for g in sorted(nb_groups)]),
         xml_sha256=hashlib.sha256(XML.read_bytes()).hexdigest(),
         libraries=np.array([f'{k} {v}' for k, v in libraries.items()]))
