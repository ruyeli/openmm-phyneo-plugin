"""Step 3 (phyneo_env + torch_runtime, GPU): NVT MD with PhyNEO nonbonded + sGNN bonded (OpenMM-Torch).

  start:    python run_sgnn_md.py start --model MODEL_DIR --pdb PDB --xml PLUGIN_XML --state STATE_XML
                  --temperature 350 --length-ps 100 [--minimize-iterations 0] [--new-velocities] [--seed S]
  continue: python run_sgnn_md.py continue RUN_DIR --additional-ps 100

Hamiltonian = production physical model, built by the production runtime imported read-only
(/projects/co/jyeo1/neural/rli10/phyneo_openmm/openmm_hexane_neutral/all_mixed_realfft):
polarizable multipole PME, 0.6 nm, mutual polarization 1e-5, m=p=d=[1,0,0,0,0,0], Slater/damped
dispersion CustomNonbondedForce, native C6/C8/C10 dispersion PME correction (group 30),
MINUS the OPLS HarmonicBond/HarmonicAngle/PeriodicTorsion forces, PLUS a periodic TorchForce sGNN
(group 31) and a zero-energy CustomBondForce that keeps OpenMM's molecule definition (imaging).
Real-space cutoff: --cutoff (default 0.7 nm; the production runtime's 0.6 nm is overridden in memory only).
At 0.6 nm, intramolecular pairs within 5 bonds that lie beyond the cutoff keep their reciprocal-space
interaction (the exclusion correction is applied only inside the cutoff): see Phyneo_ML_CLAUDE_HANDOFF.md,
session 3. The runner therefore monitors the longest within-5-bond distance (exclusion_check.csv) at the start
and at every report interval; --exclusion-action stop|warn decides what happens if it reaches the cutoff.
Each segment writes a new directory: run.json (settings, hashes, libraries, checks), trajectory.dcd,
thermodynamics.csv, restart.chk (every report interval), initial_state.xml, final_state.xml.
A start run checks TorchForce against the DMFF reference written by export_sgnn.py before any step.
"""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import sys
import uuid

sys.dont_write_bytecode = True
# Cluster-specific locations; override with environment variables on another machine.
RUNTIME = Path(os.environ.get('PHYNEO_RUNTIME', '/projects/co/jyeo1/neural/rli10/phyneo_openmm/openmm_hexane_neutral/all_mixed_realfft'))
TORCH_PLUGIN = Path(os.environ.get('OPENMM_TORCH_PLUGIN_DIR', '/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204/hex_slab_350K_sgnn/torch_runtime/local_plugin'))
DEFAULT_ROOT = Path(__file__).resolve().parent.parent/'runs'
SGNN_GROUP = 31
OPLS_TYPES = ('HarmonicBondForce', 'HarmonicAngleForce', 'PeriodicTorsionForce')
DEFAULT_CUTOFF_NM = 0.7
EXCLUSION_BONDS = 5  # the model excludes all nonbonded pairs within 5 bonds (mScale/pScale 12..16 = 0)
FRICTION_PER_PS = 1.0


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_write(path, data):
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_json(path, data):
    atomic_write(path, (json.dumps(data, indent=2, allow_nan=False)+'\n').encode())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    s = sub.add_parser('start')
    s.add_argument('--model', type=Path, required=True, help='directory from export_sgnn.py + script_sgnn.py')
    s.add_argument('--pdb', type=Path, required=True)
    s.add_argument('--xml', type=Path, required=True, help='PhyNEO plugin XML (its OPLS forces are removed)')
    s.add_argument('--state', type=Path, help='OpenMM State XML (positions, box, optional velocities)')
    s.add_argument('--temperature', type=float, required=True)
    s.add_argument('--length-ps', type=float, required=True)
    s.add_argument('--dt-fs', type=float, default=0.5)
    s.add_argument('--report-ps', type=float, default=1.0)
    s.add_argument('--minimize-iterations', type=int, default=0)
    s.add_argument('--new-velocities', action='store_true', help='Maxwell-Boltzmann velocities at T')
    s.add_argument('--seed', type=int)
    s.add_argument('--precision', choices=['mixed', 'double'], default='mixed')
    s.add_argument('--output-root', type=Path, default=DEFAULT_ROOT)
    s.add_argument('--label', default='sgnn')
    s.add_argument('--torchscript', default='sgnn_box.pt', help='file name inside --model')
    s.add_argument('--cutoff', type=float, default=DEFAULT_CUTOFF_NM, help='real-space cutoff, nm (default 0.7)')
    s.add_argument('--exclusion-action', choices=['stop', 'warn'], default='stop',
                   help='if a within-5-bond pair reaches the cutoff at a check: stop the run (default) or record it')
    s.add_argument('--no-torch-cuda-graphs', dest='torch_cuda_graphs', action='store_false',
                   help='disable OpenMM-Torch useCUDAGraphs (on by default; needs a graph-safe TorchScript)')
    c = sub.add_parser('continue')
    c.add_argument('run_dir', type=Path)
    c.add_argument('--additional-ps', type=float, required=True)
    c.add_argument('--output-root', type=Path, help='default: parent of run_dir')
    return parser.parse_args(argv)


def import_everything(xml, precision):
    """Production runtime first (it pins the PhyNEO/CUDA libraries), then torch and OpenMM-Torch."""
    os.environ['PHYNEO_PRECISION'] = precision
    sys.path.insert(0, str(RUNTIME))
    import continue_md as rt
    md = rt.md
    md.previous.PRECISION = precision
    md.previous.XML = md.XML = Path(xml)
    md.XML_SHA256 = sha256(xml)
    md.verify_installation()  # checks the pinned native-dispersion library
    mm, app, unit, plugin, np, libraries = rt.import_runtime()
    import torch
    ctypes.CDLL(str(TORCH_PLUGIN/'libOpenMMTorch.so'), mode=ctypes.RTLD_GLOBAL)
    import openmmtorch
    platform = mm.Platform.getPlatformByName('CUDA')
    platform.loadPluginLibrary(str(TORCH_PLUGIN/'libOpenMMTorchCUDA.so'))
    libraries[str(md.LIBRARY)] = sha256(md.LIBRARY)
    for name in ('libOpenMMTorch.so', 'libOpenMMTorchCUDA.so'):
        libraries[str(TORCH_PLUGIN/name)] = sha256(TORCH_PLUGIN/name)
    versions = dict(openmm=mm.__version__, torch=torch.__version__, openmmtorch=getattr(openmmtorch, '__version__', '?'),
                    device=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    return rt, md, mm, app, unit, plugin, np, torch, openmmtorch, platform, libraries, versions


def build(cfg, md, mm, app, unit, plugin, np, openmmtorch, box):
    pdb = app.PDBFile(cfg['pdb'])
    md.previous.CUTOFF_NM = cfg.get('cutoff_nm', 0.6)  # module global read by build_system/add_dispersion
    md.previous.validate_hexane(pdb.topology, box, np)
    if not np.allclose(box, np.diag(np.diag(box)), atol=1e-12, rtol=0):
        raise ValueError('Only orthorhombic NVT boxes are supported')
    system, native = md.previous.build_system(pdb, mm, app, unit, plugin)
    dispersion = md.add_dispersion(system, box, mm, unit, np, library_path=md.LIBRARY)
    removed = {}
    for name in OPLS_TYPES:
        idx = [i for i, f in enumerate(system.getForces()) if type(f).__name__ == name]
        if len(idx) != 1:
            raise ValueError(f'Expected exactly one {name}, found {len(idx)}')
        force = system.getForce(idx[0])
        removed[name] = force.getNumBonds() if hasattr(force, 'getNumBonds') else (
            force.getNumAngles() if hasattr(force, 'getNumAngles') else force.getNumTorsions())
        system.removeForce(idx[0])
    if any(f.getForceGroup() == SGNN_GROUP for f in system.getForces()):
        raise ValueError(f'Force group {SGNN_GROUP} already used')
    connectivity = mm.CustomBondForce('0')
    connectivity.setName('Hexane connectivity (zero energy, molecule imaging only)')
    for a, b in pdb.topology.bonds():
        connectivity.addBond(a.index, b.index, [])
    system.addForce(connectivity)
    sgnn = openmmtorch.TorchForce(cfg['torchscript'])
    sgnn.setName('Hexane sGNN')
    sgnn.setUsesPeriodicBoundaryConditions(True)
    sgnn.setForceGroup(SGNN_GROUP)
    if cfg.get('torch_cuda_graphs'):
        sgnn.setProperty('useCUDAGraphs', 'true')
    system.addForce(sgnn)
    actual = {type(f).__name__: f.getCutoffDistance().value_in_unit(unit.nanometer)
              for f in system.getForces() if type(f).__name__ in ('CustomNonbondedForce', 'PhyNEOForce')}
    actual['NativeDispersion'] = dispersion.get('cutoff_nm')
    rc_native = native.getCutoffDistance()
    actual['PhyNEOForce'] = float(rc_native.value_in_unit(unit.nanometer) if hasattr(rc_native, 'value_in_unit') else rc_native)
    if any(abs(v - md.previous.CUTOFF_NM) > 1e-12 for v in actual.values()):
        raise ValueError(f'Cutoffs differ from the requested {md.previous.CUTOFF_NM} nm: {actual}')
    return pdb, system, native, dispersion, removed, actual


def within_bonds_pairs(topology, nbonds, np):
    """All atom pairs separated by 1..nbonds bonds (the pairs the model excludes from nonbonded terms)."""
    nbr = [set() for _ in range(topology.getNumAtoms())]
    for a, b in topology.bonds():
        nbr[a.index].add(b.index)
        nbr[b.index].add(a.index)
    pairs = []
    for i in range(len(nbr)):
        seen, frontier = {i}, {i}
        for _ in range(nbonds):
            frontier = {j for k in frontier for j in nbr[k]} - seen
            seen |= frontier
            pairs.extend((i, j) for j in frontier if j > i)
    return np.array(pairs, dtype=np.int64)


def exclusion_distances(positions, box, pairs, np):
    """Minimum-image distances (nm) of the excluded pairs; orthorhombic box."""
    d = positions[pairs[:, 1]] - positions[pairs[:, 0]]
    lengths = np.diag(box)
    d -= np.round(d/lengths)*lengths
    return np.linalg.norm(d, axis=1)


def snapshot(context, unit, np):
    state = context.getState(getPositions=True, getVelocities=True, getEnergy=True, getForces=True)
    f = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    e = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    ke = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
    box = np.asarray(state.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    if not (np.isfinite(f).all() and np.isfinite([e, ke]).all()):
        raise RuntimeError('Non-finite energy or forces')
    sg = context.getState(getEnergy=True, groups={SGNN_GROUP}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    return state, dict(step=state.getStepCount(), time_ps=state.getTime().value_in_unit(unit.picosecond),
                       energy_kj_mol=float(e), sgnn_energy_kj_mol=float(sg), kinetic_kj_mol=float(ke),
                       max_force_kj_mol_nm=float(np.max(np.linalg.norm(f, axis=1))), box_nm=box.tolist())


def set_positions_exactly(context, positions, unit, np):
    """Mixed precision reorders/wraps on the first upload; upload again (as continue_md.py does)."""
    target = np.asarray(positions)
    context.setPositions(target)
    got = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    if np.max(np.abs(got-target)) > 1e-10:
        context.setPositions(target)
        got = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    return float(np.max(np.abs(got-target)))


def main(argv=None):
    args = parse_args(argv)
    if args.mode == 'start':
        model = args.model.resolve()
        cfg = dict(mode='start', model_dir=str(model), torchscript=str(model/args.torchscript),
                   torch_cuda_graphs=args.torch_cuda_graphs,
                   export=json.loads((model/'export.json').read_text()),
                   pdb=str(args.pdb.resolve()), xml=str(args.xml.resolve()),
                   state=str(args.state.resolve()) if args.state else None,
                   temperature_K=args.temperature, timestep_fs=args.dt_fs, friction_per_ps=FRICTION_PER_PS,
                   precision=args.precision, minimize_iterations=args.minimize_iterations,
                   new_velocities=args.new_velocities or args.state is None,
                   seed=args.seed if args.seed is not None else secrets.randbelow(2**31-2)+1,
                   report_interval_steps=round(args.report_ps*1000/args.dt_fs),
                   cutoff_nm=args.cutoff, exclusion_action=args.exclusion_action)
        if sha256(args.pdb) != cfg['export']['pdb_sha256']:
            raise ValueError('PDB differs from the one used for the sGNN export')
        root, length_ps = args.output_root, args.length_ps
    else:
        src = args.run_dir.resolve()
        old = json.loads((src/'run.json').read_text())
        cfg = {k: old[k] for k in ('model_dir', 'torchscript', 'export', 'pdb', 'xml', 'temperature_K', 'timestep_fs',
                                   'friction_per_ps', 'precision', 'seed', 'report_interval_steps')}
        cfg['torch_cuda_graphs'] = old.get('torch_cuda_graphs', False)
        cfg['cutoff_nm'] = old.get('cutoff_nm', 0.6)  # runs before the --cutoff option used the production 0.6 nm
        cfg['exclusion_action'] = old.get('exclusion_action', 'warn')
        cfg.update(mode='continue', source_run=str(src), source_checkpoint_sha256=sha256(src/'restart.chk'))
        for key in ('torchscript', 'xml', 'pdb'):
            if sha256(cfg[key]) != old['sha256'][key]:
                raise ValueError(f'{key} changed since the source run: {cfg[key]}')
        root, length_ps = args.output_root or src.parent, args.additional_ps
    if not length_ps > 0:
        raise ValueError('Length must be positive')
    rt, md, mm, app, unit, plugin, np, torch, openmmtorch, platform, libraries, versions = \
        import_everything(cfg['xml'], cfg['precision'])
    if cfg['mode'] == 'continue' and libraries != old['libraries']:
        raise ValueError('Loaded libraries differ from the source run; a binary checkpoint restart is unsafe')

    label = args.label if cfg['mode'] == 'start' else Path(cfg['source_run']).name.split('_')[0]
    out = Path(root).resolve()/f'{label}_{cfg["temperature_K"]:g}K_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}'
    out.mkdir(parents=True, exist_ok=False)
    report = dict(cfg, status='initializing', output_directory=str(out), versions=versions, libraries=libraries,
                  runner_sha256=sha256(__file__), command=sys.argv,
                  sha256=dict(torchscript=sha256(cfg['torchscript']), xml=sha256(cfg['xml']), pdb=sha256(cfg['pdb'])),
                  hostname=os.uname().nodename, slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  caveats=['sGNN labels use the gas-phase nonbonded energy (DMFF CutoffPeriodic, kappa=0, 2.4 nm). '
                           'The plugin reproduces it only if every within-5-bond pair is inside the real-space cutoff '
                           '(true for all hexane/octane conformers tested at >= 0.7 nm). See exclusion_check.csv and '
                           'Phyneo_ML_CLAUDE_HANDOFF.md session 3.'])
    if cfg['mode'] == 'start' and cfg['state']:
        report['sha256']['state'] = sha256(cfg['state'])
    save_json(out/'run.json', report)
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, lambda signum, frame: stop.append(signum))
    simulation = None
    print(f'Outputs: {out}', flush=True)
    try:
        if cfg['mode'] == 'start':
            ref = np.load(Path(cfg['model_dir'])/'dmff_reference.npz')
            box = np.asarray(ref['box_nm'])
        else:
            box = np.asarray(old['final']['box_nm'] if 'final' in old else old['initial']['box_nm'])
        pdb, system, native, dispersion, removed, cutoffs = build(cfg, md, mm, app, unit, plugin, np, openmmtorch, box)
        report['actual_cutoffs_nm'] = cutoffs
        excluded = within_bonds_pairs(pdb.topology, EXCLUSION_BONDS, np)
        report['within_5_bond_pairs'] = int(len(excluded))
        exclusion_log = out/'exclusion_check.csv'
        if not exclusion_log.exists():
            exclusion_log.write_text('step,time_ps,max_within5_distance_nm,n_pairs_beyond_cutoff\n')

        def check_exclusions(context):
            st = context.getState(getPositions=True)
            x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            r = exclusion_distances(np.asarray(x), box, excluded, np)
            rmax, nbeyond = float(r.max()), int((r >= cfg['cutoff_nm']).sum())
            with exclusion_log.open('a') as fh:
                fh.write(f'{st.getStepCount()},{st.getTime().value_in_unit(unit.picosecond):.4f},{rmax:.5f},{nbeyond}\n')
            report['max_within5_distance_nm'] = max(rmax, report.get('max_within5_distance_nm', 0.0))
            report['exclusion_violations'] = report.get('exclusion_violations', 0) + (nbeyond > 0)
            if nbeyond and cfg['exclusion_action'] == 'stop':
                raise RuntimeError(f'{nbeyond} within-5-bond pair(s) at or beyond the {cfg["cutoff_nm"]} nm cutoff '
                                   f'(max {rmax:.4f} nm) at step {st.getStepCount()}; the exclusion is incomplete there')
        dt = cfg['timestep_fs']/1000
        integrator = mm.LangevinMiddleIntegrator(cfg['temperature_K']*unit.kelvin,
                                                 cfg['friction_per_ps']/unit.picosecond, dt*unit.picosecond)
        integrator.setRandomNumberSeed(cfg['seed'])
        properties = {'Precision': cfg['precision'], 'TempDirectory': os.environ['TMPDIR']}
        simulation = app.Simulation(pdb.topology, system, integrator, platform, properties)
        ctx = simulation.context
        report.update(opls_terms_removed=removed, dispersion=dispersion,
                      openmm_molecules=len(ctx.getMolecules()), atoms=system.getNumParticles())
        if report['openmm_molecules'] != cfg['export']['molecules']:
            raise ValueError(f'OpenMM sees {report["openmm_molecules"]} molecules, expected {cfg["export"]["molecules"]}')
        if cfg['mode'] == 'start':
            ctx.setPeriodicBoxVectors(*box)
            report['position_upload_max_nm'] = set_positions_exactly(ctx, ref['positions_nm'], unit, np)
            # Parity with the DMFF export at the same coordinates, before any dynamics.
            s = ctx.getState(getEnergy=True, getForces=True, groups={SGNN_GROUP})
            e = s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            f = s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
            df = f - ref['forces'].reshape(-1, 3)
            parity = dict(sgnn_minus_dmff_kj_mol=float(e-ref['energies'].sum()),
                          per_molecule=float((e-ref['energies'].sum())/len(ref['energies'])),
                          force_rms=float(np.sqrt(np.mean(df**2))), force_max=float(np.abs(df).max()))
            report['sgnn_parity'] = parity
            print('sGNN parity vs DMFF:', json.dumps(parity), flush=True)
            if abs(parity['per_molecule']) > 0.005 or parity['force_rms'] > 0.5:
                raise ValueError(f'TorchForce does not reproduce the DMFF export: {parity}')
            vel = None
            if cfg['state'] and not cfg['new_velocities']:
                st = mm.XmlSerializer.deserialize(Path(cfg['state']).read_text())
                try:
                    vel = st.getVelocities()
                except Exception:
                    vel = None
            if cfg['minimize_iterations'] > 0:
                _, before = snapshot(ctx, unit, np)
                mm.LocalEnergyMinimizer.minimize(ctx, 10.0, cfg['minimize_iterations'])
                _, after = snapshot(ctx, unit, np)
                report['minimization'] = dict(before=before, after=after)
            if vel is not None and not cfg['new_velocities']:
                ctx.setVelocities(vel)
                report['velocities'] = 'copied from start state'
            else:
                ctx.setVelocitiesToTemperature(cfg['temperature_K']*unit.kelvin, cfg['seed'])
                report['velocities'] = f'Maxwell-Boltzmann at {cfg["temperature_K"]} K, seed {cfg["seed"]}'
            ctx.setTime(0.0)
            ctx.setStepCount(0)
        else:
            ctx.loadCheckpoint((Path(cfg['source_run'])/'restart.chk').read_bytes())
            report['restart_method'] = 'binary checkpoint (same libraries, TorchScript, XML); RNG restored'
        state, report['initial'] = snapshot(ctx, unit, np)
        check_exclusions(ctx)
        report['actual_electrostatic_pme'] = list(native.getPMEParametersInContext(ctx))
        steps = round(length_ps/dt)
        start_step = simulation.currentStep = report['initial']['step']
        target = start_step + steps
        interval = cfg['report_interval_steps']
        report.update(status='running', start_step=start_step, target_step=target, steps=steps,
                      length_ps=steps*dt, completed_steps=start_step)
        atomic_write(out/'initial_state.xml', mm.XmlSerializer.serialize(state).encode())
        save_json(out/'run.json', report)

        def checkpoint_now():
            atomic_write(out/'restart.chk', ctx.createCheckpoint())
            report.update(completed_steps=simulation.currentStep,
                          checkpoint_time_ps=ctx.getTime().value_in_unit(unit.picosecond))
            save_json(out/'run.json', report)

        simulation.reporters.append(app.DCDReporter(str(out/'trajectory.dcd'), interval))
        simulation.reporters.append(app.StateDataReporter(
            str(out/'thermodynamics.csv'), interval, step=True, time=True, potentialEnergy=True,
            kineticEnergy=True, totalEnergy=True, temperature=True, density=True, speed=True))
        print(f'{cfg["precision"]} / {cfg["timestep_fs"]} fs / {cfg["temperature_K"]} K NVT / cutoff {cfg["cutoff_nm"]} nm, '
              f'{steps} steps from step {start_step}', flush=True)
        while simulation.currentStep < target and not stop:
            simulation.step(min(interval, target-simulation.currentStep))
            check_exclusions(ctx)
            checkpoint_now()
        final, report['final'] = snapshot(ctx, unit, np)
        atomic_write(out/'final_state.xml', mm.XmlSerializer.serialize(final).encode())
        report.update(status='complete' if simulation.currentStep >= target else 'interrupted', stop_signals=stop)
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if simulation is not None:
            report['completed_steps'] = simulation.currentStep
        save_json(out/'run.json', report)
    print(f'{report["status"]}: step {report["completed_steps"]}; {out}', flush=True)


if __name__ == '__main__':
    main()
