"""Locate group 2 force changes when the OpenMM spatial search is widened on the 450 K slab."""
import argparse
import json
import math
import os
from pathlib import Path
from xml.etree import ElementTree

import run_sgnn_md as runner
from phyneo_atm import add_atm, add_pair_margin, hexane_sites

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
scratch = Path(os.environ['TMPDIR'])
model = scratch/'ep05987_hex450K'
control = json.loads((args.out.parent/'nvt_scan.json').read_text())
rt, md, mm, app, unit, plugin, np, torch, openmmtorch, platform, libs, versions = \
    runner.import_everything(control['xml'], 'mixed')
data = np.load(model/'dmff_reference.npz')
box = data['box_nm']
lengths = box.diagonal()
state = mm.XmlSerializer.deserialize(Path(control['archive']).with_name('final_state.xml').read_text())
x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).reshape(-1, 20, 3)
x -= lengths*np.rint((x-x[:, :1])/lengths)
x -= lengths*np.floor(x.mean(axis=1, keepdims=True)/lengths)
frames = dict(pdb=data['positions_nm'], warm=x.reshape(-1, 3))
pdb = app.PDBFile(control['export']['pdb'])
types, molecules = hexane_sites(pdb.topology, control['xml'])
md.previous.CUTOFF_NM = .7
E = unit.kilojoule_per_mole
slater = ElementTree.parse(control['xml']).find('CustomNonbondedForce')
params = {int(atom.get('type'))-6: {k: float(v) for k,v in atom.attrib.items()}
          for atom in slater.findall('Atom')}


def pair_energy(i, j, r):
    # Evaluate this XML's CustomNonbondedForce expression independently.
    a, b = params[types[i]], params[types[j]]
    br = r*math.sqrt(a['Bexp']*b['Bexp'])
    x = br-(2*br**2+3*br)/(br**2+3*br+3)
    amplitude = a['Aexch']*b['Aexch']-sum(a[k]*b[k] for k in ('Aelec', 'Aind', 'Adhf', 'Adisp'))
    energy = amplitude*(1+br+br**2/3)*math.exp(-br)
    energy -= 138.935455846*a['Q']*b['Q']*math.exp(-br)*(1+br)/r
    for n in (6, 8, 10):
        damping = 1-math.exp(-x)*sum(x**k/math.factorial(k) for k in range(n+1))
        energy -= math.sqrt(a[f'C{n}']*b[f'C{n}'])*damping/r**n
    return energy


def short_range(precision, search):
    # Retain PhyNEO's OpenMM neighbor list settings. Only evaluate the
    # short-range pair group. Neither ATM nor dispersion contributes here.
    system, native = md.previous.build_system(pdb, mm, app, unit, plugin)
    pair = [f for f in system.getForces() if isinstance(f, mm.CustomNonbondedForce)]
    if len(pair) != 1 or pair[0].getForceGroup() != 2 or pair[0].getCutoffDistance().value_in_unit(unit.nanometer) != .7:
        raise RuntimeError('Unexpected short-range group or cutoff')
    if search == 'guard':
        # Widen only the OpenMM candidate search. The real group 2 expression
        # and its physical cutoff stay untouched. Group 29 contributes zero.
        add_pair_margin(system)
    add_atm(system, types, molecules, rs=.9, rc=1., search='scan' if search=='guard' else search, arithmetic=precision)
    ctx = mm.Context(system, mm.LangevinMiddleIntegrator(450., 1., .0005), platform,
                     {'Precision':precision, 'TempDirectory': str(scratch)})
    ctx.setPeriodicBoxVectors(*box)
    output = {}
    for label, coords in frames.items():
        runner.set_positions_exactly(ctx, coords, unit, np)
        st = ctx.getState(getEnergy=True, getForces=True, groups={2})
        output[label] = (st.getPotentialEnergy().value_in_unit(E),
                         st.getForces(asNumpy=True).value_in_unit(E/unit.nanometer))
    return output


def locate(coords, df):
    # For atoms with the largest discrepancies, find the closest pair
    # distance to the 0.7 nm boundary and check for opposite force changes.
    norms = np.linalg.norm(df, axis=1)
    affected = np.flatnonzero(norms > 1.e-3)
    edges = {}
    for i in affected[np.argsort(-norms[affected])[:32]]:
        delta = coords-coords[i]
        delta -= lengths*np.rint(delta/lengths)
        r = np.linalg.norm(delta, axis=1)
        j = int(np.argmin(abs(r-.7)))
        key = min(int(i),j), max(int(i),j)
        h = 1.e-6
        slope = (pair_energy(i, j, r[j]+h)-pair_energy(i, j, r[j]-h))/(2*h)
        predicted = slope*delta[j]/r[j]
        edges[key] = dict(atoms=key, distance_nm=float(r[j]), offset_nm=float(r[j]-.7),
                          xml_energy=float(pair_energy(i, j, r[j])),
                          xml_force_residual=float(np.linalg.norm(df[i]-predicted)),
                          force_difference_norm=float(norms[i]), opposite_residual=float(np.linalg.norm(df[i]+df[j])))
    return dict(affected_atoms=int(len(affected)), xml_energy_sum=sum(v['xml_energy'] for v in edges.values()),
                closest_to_cutoff=list(edges.values()))


report = dict(pdb_sha256=control['export']['pdb_sha256'], xml_sha256=control['xml_sha256'],
              state_sha256=control['state_sha256'], cutoff_nm=.7, tests=[])
mixed = {}
for precision in ('mixed', 'double'):
    scan = short_range(precision, 'scan')
    tiles = short_range(precision, 'tiles')
    if precision == 'mixed':
        guard = short_range(precision, 'guard')
    for label, coords in frames.items():
        e, f = scan[label]
        et, ft = tiles[label]
        df = ft-f
        row = dict(precision=precision, frame=label, dE=et-e, max_dF=float(abs(df).max()),
                   rms_dF=float(np.sqrt(np.mean(df**2))), **locate(coords, df))
        if precision == 'mixed':
            row['scan_vs_full_control'] = e-control[label+'_check']['short_range']['energy']
            row['guard_vs_tiles'] = dict(guard_nm=.001, dE=guard[label][0]-et,
                                         max_dF=float(abs(guard[label][1]-ft).max()))
            mixed[label] = scan[label], tiles[label]
        else:
            affected = np.linalg.norm(mixed[label][1][1]-mixed[label][0][1], axis=1) > .001
            for method, (mixed_energy, mixed_force) in zip(('scan', 'tiles'), mixed[label]):
                row[method+'_mixed_vs_double'] = dict(dE=mixed_energy-e,
                    affected_max_dF=float(abs(mixed_force-f)[affected].max(initial=0.)),
                    max_dF=float(abs(mixed_force-f).max()), rms_dF=float(np.sqrt(np.mean((mixed_force-f)**2))))
        print({k:v for k,v in row.items() if k != 'closest_to_cutoff'}, flush=True)
        report['tests'].append(row)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
