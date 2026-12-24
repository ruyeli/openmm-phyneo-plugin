"""Short NVT checks with run 257913 epoch 5987, using the archived slab runner."""
import argparse
import json
import os
from pathlib import Path
import time

import run_sgnn_md as runner
from phyneo_atm import C9_FILE, GROUP, ROOT, SEARCHES, add_atm, hexane_sites, last_count, search_stats

CHECKPOINT = '1e84a9f0278bbd75bf165943bf29a2757b68bc972e982eba3d034cfc03f5afd9'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('temperature', type=int, choices=[350, 400, 450])
    p.add_argument('variant', choices=['mixed', 'double', 'off'])
    p.add_argument('--rc', type=float, default=1.0)
    p.add_argument('--warm', action='store_true', help='Start dynamics from the archived import state')
    p.add_argument('--blocks', type=int, default=10, choices=range(4, 51))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--neighbors', choices=SEARCHES, help='Check the given search on the warm 450 K slab')
    p.add_argument('--pair-margin', action='store_true', help='Test 0.001 nm extra OpenMM candidate padding')
    p.add_argument('--profile', action='store_true', help='Time a warm slab and trace 100 additional steps')
    p.add_argument('--kernel', choices=('warp', 'rows', 'fused'), default='warp')
    p.add_argument('--device-dispersion', action='store_true', help='Use the opt-in mixed CUDA dispersion adapter')
    p.add_argument('--dispersion-grid', choices=('auto', '600', '640', '720'),
                   help='Use the live box rule or an explicit grid from the 450 K sweep')
    p.add_argument('--save-frames', action='store_true', help='Save four snapshots for matched-frame checks')
    p.add_argument('--groups', action='store_true', help='Measure individual force groups at the warm frame after profiling')
    p.add_argument('--features', default='box',
                   choices=('box', 'cast', 'split', 'reuse', 'reuse_split', 'map', 'map_split',
                            'reuse_edges', 'map_edges', 'map_edges_split'),
                   help='Use an alternate sGNN export for the slab profile')
    p.add_argument('--energy-check', action='store_true', help='Run a separate 2 ps Verlet energy check on the profile setup')
    args = p.parse_args()
    t = args.temperature
    if args.features != 'box':
        require(args.profile, 'Feature comparisons require --profile')
    if args.device_dispersion or args.dispersion_grid or args.save_frames:
        require(args.profile and args.features == 'map_edges_split', 'Use the optimized slab profile')
    if args.dispersion_grid == 'auto':
        require(args.device_dispersion, 'Use --device-dispersion for the adaptive grid')
    elif args.dispersion_grid:
        require(t == 450, 'Fixed test grids belong to the 450 K sweep')
    if args.kernel in ('rows', 'fused'):
        require(args.variant == 'mixed' and (args.profile or args.neighbors in ('cell', 'shared', 'split', 'tiles')),
                'The row kernel needs mixed arithmetic and a buffered list')
    if args.groups:
        require(args.profile and not args.energy_check, 'Group timings require --profile')
    if args.energy_check:
        require(args.profile, 'Use the slab profile setup for the energy check')
    if args.profile:
        require(args.warm and args.pair_margin and not args.neighbors and
                args.variant in ('off', 'mixed') and args.rc == 1, 'Unexpected profile setup')
        from kernel_times import gpu_load, trace
    if args.pair_margin:
        require(args.profile or args.neighbors in ('cell', 'shared', 'split'), 'Use a cell strategy with --pair-margin')
    if args.neighbors:
        require(t == 450 and args.warm and args.rc == 1 and args.variant == 'mixed',
                'Search comparisons use 450 K, --warm and mixed ATM at 1.0 nm')
        from neighbor_checks import compare_state
    model = Path(os.environ['TMPDIR'])/f'ep05987_hex{t}K'
    # Import only the original system settings. Use a fresh PDB start in all cases.
    records = Path(os.environ['SLAB']).parent/'alpha'/'runs'/f'{t}K'
    archived = sorted(records.glob('slab_*Z_*/run.json'))[0]
    old = json.loads(archived.read_text())
    export = json.loads((model/'export.json').read_text())
    require(export['checkpoint_sha256'] == runner.sha256(export['checkpoint']) == CHECKPOINT,
            'Expected run 257913 epoch 5987')
    require(export['pdb_sha256'] == runner.sha256(export['pdb']) == old['sha256']['pdb'],
            'Unexpected slab PDB')
    require(export['torchscript_precision'] == 'mixed' and export['state'] is None, 'Unexpected model')
    require(runner.sha256(old['xml']) == old['sha256']['xml'], 'Unexpected ep1500 XML')
    cfg = dict(xml=old['xml'], pdb=export['pdb'], torchscript=str(model/f'sgnn_{args.features}.pt'),
               cutoff_nm=.7, torch_cuda_graphs=True, precision='mixed')
    rt, md, mm, app, unit, plugin, np, torch, openmmtorch, platform, libs, versions = \
        runner.import_everything(cfg['xml'], cfg['precision'])
    require(libs == old['libraries'], 'Changed PhyNEO or Torch libraries')
    adapter = None
    if args.device_dispersion or args.neighbors in ('shared', 'split', 'tiles'):
        adapter = ROOT/'build'/('libDeviceDispersion.so' if args.device_dispersion else 'libSharedDispersion.so')
        # Use the archived runner's alternative-library hook. Mesh selection
        # is controlled separately during construction below.
        original = md.add_dispersion
        def use_adapter(system, box, mm, unit, np, **kwargs):
            return original(system, box, mm, unit, np, library_path=adapter)
        md.add_dispersion = use_adapter
    ref = np.load(model/'dmff_reference.npz')
    box = ref['box_nm']
    from contextlib import nullcontext
    grid_override = nullcontext()
    expected_grid = old['dispersion']['grid']
    if args.dispersion_grid:
        from functools import partial
        from unittest.mock import patch
        from native_dispersion import native as binding
        if args.dispersion_grid == 'auto':
            from dispersion_grid import add_adaptive_dispersion, mesh_status
            grid_override = patch.object(binding, 'add_correction', add_adaptive_dispersion)
        else:
            nz = int(args.dispersion_grid)
            expected_grid = [nz//5, nz//5, nz]
            grid_override = patch.object(binding, 'add_correction', partial(binding.add_correction, grid=expected_grid))
    with grid_override:
        pdb, system, native, dispersion, removed, cutoffs = runner.build(
            cfg, md, mm, app, unit, plugin, np, openmmtorch, box)
    if args.dispersion_grid == 'auto':
        expected_grid = dispersion['grid']
    require(np.all(np.array(expected_grid) >= old['dispersion']['grid']), 'Grid coarsening')
    require(cutoffs == old['actual_cutoffs_nm'] and dispersion['grid'] == expected_grid and
            dispersion['alpha_per_nm'] == old['dispersion']['alpha_per_nm'],
            'Unexpected cutoff or PME change')
    if args.pair_margin:
        from phyneo_atm import add_pair_margin
        add_pair_margin(system)
    types, molecules = hexane_sites(pdb.topology, cfg['xml'])
    n = export['molecules']
    require(np.array_equal(molecules, np.repeat(np.arange(n), 20)), 'Broken molecule topology')
    active = args.variant != 'off'
    rc, rs = (args.rc, round(args.rc-.1, 6)) if active else (0., 0.)
    if active:
        idx = add_atm(system, types, molecules, rc=rc, rs=rs, scale=1.09, arithmetic=args.variant,
                      search='cell' if args.profile else args.neighbors or 'scan', kernel=args.kernel)
    dt = .0005
    if args.energy_check:
        integrator = mm.VerletIntegrator(dt)
    else:
        integrator = mm.LangevinMiddleIntegrator(t, 1., dt)
        integrator.setRandomNumberSeed(t)
    ctx = mm.Context(system, integrator, platform, {'Precision': 'mixed', 'TempDirectory': os.environ['TMPDIR']})
    require(len(ctx.getMolecules()) == n, 'Incorrect number of OpenMM molecules')
    ctx.setPeriodicBoxVectors(*box)
    uploaded = runner.set_positions_exactly(ctx, ref['positions_nm'], unit, np)
    pme = list(native.getPMEParametersInContext(ctx))
    require(np.allclose(pme, old['actual_electrostatic_pme']), 'Changed electrostatic grid')
    E = unit.kilojoule_per_mole
    F = E/unit.nanometer
    st = ctx.getState(getEnergy=True, getForces=True, groups={runner.SGNN_GROUP})
    de = st.getPotentialEnergy().value_in_unit(E)-ref['energies'].sum()
    df = st.getForces(asNumpy=True).value_in_unit(F)-ref['forces'].reshape(-1, 3)
    parity = dict(dE=float(de), per_molecule=float(de/n), rms_force=float(np.sqrt(np.mean(df**2))),
                  max_force=float(np.abs(df).max()))
    print(t, args.variant, rc, 'TorchForce vs DMFF', parity, flush=True)
    require(abs(de/n) < .005 and parity['rms_force'] < .5 and ref['forces'].dtype == np.float64,
            'TorchForce differed from the DMFF export')
    bonds = np.array([(a.index, b.index) for a, b in pdb.topology.bonds()])
    excluded = runner.within_bonds_pairs(pdb.topology, 5, np)
    report = dict(export=export, archive=str(archived.resolve()), libraries=libs, versions=versions,
                  host=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'),
                  runner_sha256=runner.sha256(runner.__file__), torchscript_sha256=runner.sha256(cfg['torchscript']),
                  xml=cfg['xml'], xml_sha256=old['sha256']['xml'], prec=cfg['precision'],
                  atm_variant=args.variant, atm_library=runner.sha256(ROOT/'build/libPhyNEOATM.so') if active else None,
                  c9_sha256=runner.sha256(C9_FILE), rc_nm=rc, rs_nm=rs, scale=1.09 if active else 0.,
                  pme=pme, dispersion_grid=dispersion['grid'], cutoffs_nm=cutoffs, box_nm=box.diagonal().tolist(),
                  temperature_K=t, seed=t, friction_per_ps=1., step_fs=dt*1000, minimum_iterations_limit=1000,
                  excluded_pairs=len(excluded), upload_max_nm=uploaded, sgnn_vs_dmff=parity,
                  opls_removed=removed, observations=[])

    def atm():
        if not active:
            return dict(energy=0., triples=0)
        state = ctx.getState(getEnergy=True, getForces=True, groups={GROUP})
        f = state.getForces(asNumpy=True).value_in_unit(F)
        require(np.abs(f.sum(axis=0)).max() < 1.e-8, 'Nonzero ATM net force')
        return dict(energy=state.getPotentialEnergy().value_in_unit(E), triples=last_count(ctx, idx),
                    rms_force=float(np.sqrt(np.mean(f**2))))

    def potential():
        return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(E)

    def observe(elapsed_ms=None):
        state = ctx.getState(getEnergy=True, getPositions=True)
        x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        r = runner.exclusion_distances(x, box, excluded, np)
        b = runner.exclusion_distances(x, box, bonds, np)
        temp = 2*state.getKineticEnergy().value_in_unit(E)/((3*len(x)-3)*.00831446261815324)
        pe = state.getPotentialEnergy().value_in_unit(E)
        row = dict(step=state.getStepCount(), pe=pe, temperature_K=temp, max_excluded_nm=float(r.max()),
                   min_bond_nm=float(b.min()), max_bond_nm=float(b.max()), ms=elapsed_ms)
        report['observations'].append(row)
        if (args.profile and (args.features == 'box' or args.save_frames) and not (args.groups or args.energy_check)
                and args.kernel == 'rows' and row['step'] in (0, steps, 5*steps, 10*steps)):
            # Outside the timing window. Re-evaluate these exact coordinates
            # with the independent CPU implementation before discarding them.
            np.save(model/f'frame_{row["step"]}.npy', x)
        require(np.isfinite(pe+temp) and 0 < temp < 2*t and r.max() < .7 and .06 < b.min() <= b.max() < .22,
                f'Unstable dynamics or incomplete exclusion at {row}')
        print(row, flush=True)

    report['initial_atm'] = atm()
    report['kernel'] = args.kernel if active else None
    if args.profile:
        report.update(dispersion_alpha=dispersion['alpha_per_nm'], device_dispersion=args.device_dispersion)
        if args.device_dispersion:
            report['adapter_sha256'] = runner.sha256(adapter)
            del libs[str(md.LIBRARY)]
            libs[str(adapter)] = report['adapter_sha256']
        report.update(search='cell' if active else 'off', pair_margin_nm=.001, torch_cuda_graphs=True, features=args.features,
                      skin_nm=.2 if active else None, gpu_load=[])
    if args.neighbors:
        report.update(search=args.neighbors, adapter_sha256=runner.sha256(adapter) if adapter else None,
                      torch_cuda_graphs=cfg['torch_cuda_graphs'], skin_nm=.2)
        if args.pair_margin:
            report['pair_margin_nm'] = .001
            guard = ctx.getState(getEnergy=True, getForces=True, groups={29})
            require(guard.getPotentialEnergy().value_in_unit(E) == 0 and
                    not np.any(guard.getForces(asNumpy=True).value_in_unit(F)), 'Nonzero pair margin force')
        if adapter:
            del libs[str(md.LIBRARY)]
            libs[str(adapter)] = report['adapter_sha256']
        report['pdb_check'] = compare_state('pdb', args.neighbors, ctx, idx, unit, np)
    # Record cold-start energy separately. Compare repeated requests to a
    # joint energy/force evaluation before starting the benchmark.
    initial = [potential() for _ in range(3)]
    joint = ctx.getState(getEnergy=True, getForces=True).getPotentialEnergy().value_in_unit(E)
    initial.append(potential())
    report.update(initial_pe=joint, initial_energy_only=initial)
    print('Initial energy-only calls', initial, 'joint', joint, flush=True)
    if not active:
        groups = sorted({f.getForceGroup() for f in system.getForces()})
        components = {g: ctx.getState(getEnergy=True, getForces=True, groups={g})
                      .getPotentialEnergy().value_in_unit(E) for g in groups}
        report['initial_components'] = components
        report['component_sum_delta'] = sum(components.values())-joint
        print('Joint components', components, 'sum delta', report['component_sum_delta'], flush=True)
        require(abs(report['component_sum_delta']) < .1, 'Inconsistent force group energy sum')
    require(max(abs(v-joint) for v in initial) < .1, 'Inconsistent repeated energy queries')
    print('Initial potential', report['initial_pe'], report['initial_atm'], flush=True)
    if args.warm:
        # Carry over coordinates and velocities only. The old Hamiltonian and
        # thermostat state do not enter the new simulation.
        state_file = archived.with_name('final_state.xml')
        state = mm.XmlSerializer.deserialize(state_file.read_text())
        sides = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        require(old['mode'] == 'import' and np.allclose(box, sides), 'Unexpected warm start')
        x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).reshape(n, 20, 3)
        lengths = box.diagonal()
        x -= lengths*np.rint((x-x[:, :1])/lengths)
        x -= lengths*np.floor(x.mean(axis=1, keepdims=True)/lengths)
        deviation = runner.set_positions_exactly(ctx, x.reshape(-1, 3), unit, np)
        require(deviation < 1.e-9, 'Warm position upload failed')
        ctx.setVelocities(state.getVelocities())
        report.update(minimum_iterations_limit=0, state_sha256=runner.sha256(state_file),
                      source_time_ps=old['final']['time_ps'], warm_atm=atm())
        if args.neighbors:
            report['warm_check'] = compare_state('warm', args.neighbors, ctx, idx, unit, np)
    else:
        mm.LocalEnergyMinimizer.minimize(ctx, 10., 1000)
        ctx.setVelocitiesToTemperature(t, t)
    steps = 200
    observe()
    if args.energy_check:
        # Use Verlet's on-step kinetic energy. No thermostat or barostat.
        def total_energy():
            state = ctx.getState(getEnergy=True)
            return (state.getPotentialEnergy()+state.getKineticEnergy()).value_in_unit(E)
        report.update(integrator='Verlet', seed=None, friction_per_ps=0., steps=4000,
                      ps=2., sample_ps=.01)
        samples = [total_energy()]
        for k in range(200):
            integrator.step(20)
            samples.append(total_energy())
            if k%20 == 19:
                observe()
        elapsed = np.arange(len(samples))*.01
        change = np.asarray(samples)-samples[0]
        require(np.isfinite(change).all(), 'Nonfinite energy trace')
        slope = float(np.polyfit(elapsed, change, 1)[0])
        report.update(energy_changes=change.tolist(), slope_kj_mol_ps=slope,
                      energy_rms=float(np.std(change-elapsed*slope)), final_atm=atm())
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print('Verlet energy check', slope, report['energy_rms'], flush=True)
        return
    if args.groups:
        warm_checkpoint = ctx.createCheckpoint()
    if args.neighbors:
        require(abs(report['observations'][0]['pe']-report['warm_check']['all']['energy']) < .1,
                'Warm energy changed between joint and energy-only calls')
    integrator.step(steps)
    observe()
    if args.profile:
        report['gpu_load'].append(gpu_load())
        if active:
            report['before_timing'] = search_stats(ctx, idx)
    if args.neighbors:
        report['before_timing'] = search_stats(ctx, idx)
    times = []
    for block in range(1, args.blocks):
        start = time.perf_counter()
        integrator.step(steps)
        potential()  # synchronize before stopping the clock
        times.append((time.perf_counter()-start)*1000/steps)
        observe(times[-1])
        if args.profile and block in (args.blocks//2, args.blocks-1):
            report['gpu_load'].append(gpu_load())
    if args.profile and active:
        report['after_timing'] = search_stats(ctx, idx)
    ms = float(np.median(times))
    if args.neighbors:
        report['after_timing'] = search_stats(ctx, idx)
        delta = {k: v-report['before_timing'][k] for k,v in report['after_timing'].items()
                 if not k.endswith('_candidates')}
        if adapter:
            require(delta['pair_calls'] == delta['atm_calls'] > 0, 'Dispersion did not use the shared list')
        if args.neighbors != 'scan':
            require(0 < delta['builds'] < delta['atm_calls'], 'Expected neighbor rebuilds and reuse')
        report['timed_stats'] = delta
    report.update(warmup=steps, block_steps=steps, steps=steps*args.blocks,
                  ps=dt*steps*args.blocks, ms=ms, ns_day=dt*86400/ms, final_atm=atm())
    checkpoint = ctx.createCheckpoint()
    integrator.step(5)
    ctx.loadCheckpoint(checkpoint)
    restored = atm()
    delta = abs(restored['energy']-report['final_atm']['energy'])
    require(delta < 1.e-6 and restored['triples'] == report['final_atm']['triples'] and
            ctx.getStepCount() == steps*args.blocks, 'Checkpoint restore failed')
    report['checkpoint_dE_atm'] = delta
    if args.dispersion_grid == 'auto':
        # runner.build removes OPLS terms after attaching the correction, renumbering forces.
        report['mesh_status'] = mesh_status(ctx)
        require(report['mesh_status'] == dict(grid=expected_grid, replans=0),
                'Unexpected grid change in NVT')
    if args.device_dispersion:
        # Verify the device mapping after OpenMM reordering and checkpoint reload.
        pair = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={30})
        np.savez(model/f'{args.out.stem}_pair.npz', box=box,
                 positions=pair.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                 energy=pair.getPotentialEnergy().value_in_unit(E),
                 forces=pair.getForces(asNumpy=True).value_in_unit(F))
    if args.profile:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        report['trace'] = trace(ctx, integrator, 100, torch)
        print('CUPTI', report['trace']['atm'], report['trace']['total_kernel_ms_per_step'], flush=True)
        if active:
            require(any(r['count']==100 and r['kernel'].startswith('evaluate')
                        for r in report['trace']['atm']), 'Incomplete ATM trace')
        if args.groups:
            from kernel_times import force_groups
            ctx.loadCheckpoint(warm_checkpoint)
            report['groups'] = force_groups(ctx, active, unit, np)
            print('Group times', {k:v['ms'] for k,v in report['groups'].items()}, flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('Complete', t, args.variant, rc, report['ns_day'], 'ns/day', flush=True)


if __name__ == '__main__':
    main()
