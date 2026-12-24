"""Short validation only, on the original 298 K ep1500 + sGNN system.

Import the original runner before OpenMM. Use its exact pinned libraries,
sGNN, pair parameters, PME grid, and box moves, with an optional ATM group.
Run each variant in a fresh process. No production trajectory is written.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from phyneo_atm import add_atm, hexane_sites, last_count, ROOT, GROUP, C9_FILE

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode', choices=['npt', 'nve'])
parser.add_argument('rc', type=float, help='ATM cutoff (nm) or 0 to omit the force')
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--nve-ps', type=int, default=5, choices=range(1, 21))
parser.add_argument('--arithmetic', default='double', choices=('double', 'mixed'))
args = parser.parse_args()
base = Path(os.environ['VAP_B2'])
folder = base/'runs/npt_liq100_298K/npt_liq100_298.15K_20261215T000043Z_3d0f6ca7'
cfg = json.loads((folder/'run.json').read_text())
sys.path.insert(0, str(base))
import run_sgnn_md_npt as runner


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


for name in ['torchscript', 'pdb', 'xml']:
    require(runner.sha256(cfg[name]) == cfg['sha256'][name], f'Unexpected {name}')
require(runner.sha256(runner.__file__) == cfg['runner_sha256'], 'Unexpected runner')
rt, md, mm, app, unit, plugin, np, torch, openmmtorch, platform, libraries, versions = \
    runner.import_everything(cfg['xml'], cfg['precision'])
require(libraries == cfg['libraries'], 'Loaded libraries differ from the NPT baseline')
if args.mode == 'nve':
    cfg['pressure_bar'] = None
ref = np.load(Path(cfg['model_dir'])/'dmff_reference.npz')
pdb, system, native, dispersion, _, cutoffs = runner.build(
    cfg, md, mm, app, unit, plugin, np, openmmtorch, ref['box_nm'])
require(cutoffs == cfg['actual_cutoffs_nm'] and dispersion['grid'] == cfg['dispersion']['grid'],
        'Changed pair cutoff or dispersion grid')
types, mol = hexane_sites(pdb.topology, cfg['xml'])
fixture = np.load(ROOT.parent/'c9/tests/liquid_frame.npz')
require(np.array_equal(types, fixture['type']) and np.array_equal(mol, fixture['molecule']),
        'Production topology does not match the reference sites')
scale = 1.09
rs = round(args.rc-.1, 6) if args.rc else 0.
if args.rc:
    idx = add_atm(system, types, mol, rc=args.rc, rs=rs, scale=scale, arithmetic=args.arithmetic)
dt = cfg['timestep_fs']/1000
if args.mode == 'nve':
    integrator = mm.VerletIntegrator(dt)
else:
    integrator = mm.LangevinMiddleIntegrator(cfg['temperature_K'], cfg['friction_per_ps'], dt)
    integrator.setRandomNumberSeed(cfg['seed'])
ctx = mm.Context(system, integrator, platform, {'Precision': cfg['precision'], 'TempDirectory': os.environ['TMPDIR']})
require(len(ctx.getMolecules()) == 100, 'Incorrect OpenMM molecules')
E = unit.kilojoule_per_mole
initial = mm.XmlSerializer.deserialize((folder/'final_state.xml').read_text())
box = initial.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
ctx.setPeriodicBoxVectors(*box)
x = initial.getPositions(asNumpy=True).value_in_unit(unit.nanometer).reshape(100, 20, 3)
# Translate whole molecules back into the box (preserve internal coordinates).
x -= np.floor(x.mean(axis=1, keepdims=True)/box.diagonal())*box.diagonal()
runner.set_positions_exactly(ctx, x.reshape(-1, 3), unit, np)
ctx.setVelocities(initial.getVelocities())
excluded = runner.within_bonds_pairs(pdb.topology, 5, np)
bonds = np.array([(a.index, b.index) for a, b in pdb.topology.bonds()])
report = dict(mode=args.mode, versions=versions, baseline=folder.name, stepsize_fs=dt*1000,
              atm_arithmetic=args.arithmetic if args.rc else None,
              precision=cfg['precision'], atm_scale=scale if args.rc else 0., rc_nm=args.rc, rs_nm=rs,
              atm_library=runner.sha256(ROOT/'build/libPhyNEOATM.so') if args.rc else None,
              c9_sha256=runner.sha256(C9_FILE), sides_nm=[], max_excluded_nm=0., bond_range_nm=[1., 0.])


def check_state():
    st = ctx.getState(getPositions=True, getEnergy=True)
    length = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer).diagonal()
    r = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    report['sides_nm'].append(float(length[0]))

    def lengths(pairs):
        d = r[pairs[:, 0]]-r[pairs[:, 1]]
        d -= length*np.round(d/length)
        return np.linalg.norm(d, axis=1)

    d = lengths(bonds)
    max_excl = float(np.max(lengths(excluded)))
    report['max_excluded_nm'] = max(report['max_excluded_nm'], max_excl)
    lo, hi = report['bond_range_nm']
    report['bond_range_nm'] = [min(lo, float(d.min())), max(hi, float(d.max()))]
    pe = st.getPotentialEnergy().value_in_unit(E)
    ke = st.getKineticEnergy().value_in_unit(E)
    require(np.isfinite(pe+ke) and max_excl < .7 and .06 < d.min() <= d.max() < .22,
            'Unstable dynamics or pair exclusion violation')
    return pe+ke


def atm_energy():
    if not args.rc:
        return 0.
    return ctx.getState(getEnergy=True, groups={GROUP}).getPotentialEnergy().value_in_unit(E)


def total_energy():
    return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(E)


check_state()
pe0 = total_energy()
ea = atm_energy()
report.update(initial_atm=ea, initial_base_delta=pe0-ea-cfg['final']['energy_kj_mol'],
              initial_count=last_count(ctx, idx) if args.rc else 0,
              pme=list(native.getPMEParametersInContext(ctx)))
print('Starting', args.mode, args.rc, report, flush=True)
require(abs(report['initial_base_delta']) < .1, 'Archived energy not recovered')
require(np.allclose(report['pme'], cfg['actual_electrostatic_pme']), 'Changed electrostatic grid')
if args.mode == 'npt':
    # Include the barostat in the timings. Only 0.65 ps, no property estimates.
    integrator.step(100)
    check_state()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        integrator.step(400)
        total_energy()
        times.append((time.perf_counter()-start)*1000/400)
        check_state()
    ms = float(np.median(times))
    report.update(steps=1300, ms=ms, batches_ms=times, ns_day=dt*86400/ms)
    require(np.ptp(report['sides_nm']) > 0., 'No accepted barostat moves')
else:
    # 0.01 ps sampling. Report the drift and a block-based uncertainty for the slope.
    samples = [check_state()]
    for i in range(args.nve_ps*100):
        integrator.step(20)
        if i % 100 == 99:
            samples.append(check_state())
        else:
            state = ctx.getState(getEnergy=True)
            samples.append((state.getPotentialEnergy()+state.getKineticEnergy()).value_in_unit(E))
    t = np.arange(len(samples))*.01
    slope, offset = np.polyfit(t, samples, 1)
    blocks = [np.polyfit(t[b], np.asarray(samples)[b], 1)[0]
              for b in np.array_split(np.arange(1, len(samples)), 5)]
    report.update(steps=args.nve_ps*2000, energy_rms=float(np.std(samples-slope*t)),
                  slope_kj_mol_ps=float(slope), block_slopes=blocks,
                  block_se=float(np.std(blocks, ddof=1)/np.sqrt(5)), sample_interval_ps=.01,
                  energy_changes_kj_mol=np.round(np.asarray(samples)-samples[0], 8).tolist())
report['final_atm'] = atm_energy()
report['final_count'] = last_count(ctx, idx) if args.rc else 0
if args.rc:
    # Force-only requests must be consistent with a joint energy/force request.
    a = ctx.getState(getForces=True, groups={GROUP})
    b = ctx.getState(getForces=True, getEnergy=True, groups={GROUP})
    af = a.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
    bf = b.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
    require(np.max(abs(af-bf)) < 1e-6 and abs(np.sum(af, axis=0)).max() < 1e-8, 'force-only evaluation')
    require(abs(b.getPotentialEnergy().value_in_unit(E)-report['final_atm']) < 1e-7, 'energy-only evaluation')
    # Roll back a short diagnostic displacement using a binary checkpoint.
    checkpoint = ctx.createCheckpoint()
    integrator.step(5)
    ctx.loadCheckpoint(checkpoint)
    report['checkpoint_atm_error'] = abs(atm_energy()-report['final_atm'])
    require(report['checkpoint_atm_error'] < 1e-7, 'ATM changed after restoring checkpoint')
args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('Complete', {k: v for k, v in report.items() if k != 'energy_changes_kj_mol'}, flush=True)
