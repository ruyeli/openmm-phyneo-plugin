"""Compare mixed sGNN exports on identical 450 K coordinates and time captured force queries."""
import argparse
import json
import os
from pathlib import Path
import time

import run_sgnn_md as runner
from kernel_times import gpu_load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('variants', nargs='+')
    args = parser.parse_args()
    model = Path(os.environ['TMPDIR'])/'ep05987_hex450K'
    source = sorted((Path(os.environ['SLAB']).parent/'alpha/runs/450K').glob('slab_*Z_*/run.json'))[0]
    record = json.loads(source.read_text())
    _, _, mm, _, unit, _, np, torch, omt, platform, libs, versions = runner.import_everything(record['xml'], 'mixed')
    export = json.loads((model/'export.json').read_text())
    ref = np.load(model/'dmff_reference.npz')
    dmff = np.load(model/'frame_reference.npz')
    box = ref['box_nm']
    frames = {'pdb': ref['positions_nm']}
    for step in (0, 200, 1000, 2000):
        frames[str(step)] = np.load(model/f'frame_{step}.npy')
    wrapped = frames['0'].copy()
    wrapped[::2] += box[0]
    frames['wrapped'] = wrapped
    frames['return'] = frames['0']
    E = unit.kilojoule_per_mole
    report = dict(versions=versions, libraries=libs, job=os.environ['SLURM_JOB_ID'], host=os.uname().nodename,
                  precision='mixed', export=export, variants={}, cpu_reference='DMFF FP64',
                  frame_sha256={k: runner.sha256(model/f'frame_{k}.npy') for k in (0, 200, 1000, 2000)})
    original = torch.jit.load(str(model/'sgnn_box.pt'), map_location='cuda')
    original_results = {}
    for name, coords in frames.items():
        y = torch.tensor(coords, dtype=torch.float32, device='cuda', requires_grad=True)
        energy = original(y, torch.tensor(box, dtype=torch.float32, device='cuda'))
        grad, = torch.autograd.grad(energy, y)
        original_results[name] = float(energy.detach()), -grad.detach().cpu().double().numpy()
    del original, energy, grad, y

    def differences(e, f, reference):
        de = float(e-reference[0])
        df = f-reference[1]
        return dict(dE=de, dE_per_molecule=de/export['molecules'], max_dF=float(abs(df).max()),
                    rms_dF=float(np.sqrt((df**2).mean())))

    captured = {}

    def check(variant):
        path = model/f'sgnn_{variant}.pt'
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(*box)
        for _ in frames['0']:
            system.addParticle(1.)
        force = omt.TorchForce(str(path))
        force.setUsesPeriodicBoundaryConditions(True)
        force.setProperty('useCUDAGraphs', 'true')
        system.addForce(force)
        ctx = mm.Context(system, mm.LangevinMiddleIntegrator(450., 1., .0005), platform,
                         {'Precision': 'mixed', 'TempDirectory': os.environ['TMPDIR']})
        result = dict(sha256=runner.sha256(path), MiB=path.stat().st_size/2**20, frames={})
        for name, coords in frames.items():
            if runner.set_positions_exactly(ctx, coords, unit, np) > 1e-9:
                raise ValueError(f'Position upload changed {name}')
            # Match slab_nvt's capture order. The pinned plugin reports energy
            # from the last graph captured, so capture the energy-only path last.
            if name == 'pdb':
                ctx.getState(getEnergy=True, getForces=True)
            e_only = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(E)
            st = ctx.getState(getEnergy=True, getForces=True)
            e = st.getPotentialEnergy().value_in_unit(E)
            f = st.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
            f_only = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
            if variant == 'box':
                captured[name] = (e, f)
            delta = differences(e, f, captured[name])
            delta['vs_direct'] = differences(e, f, original_results[name])
            delta.update(energy=e, energy_only_delta=e_only-e, force_only_delta=float(abs(f_only-f).max()))
            result['frames'][name] = delta
            if name+'_energy' in dmff:
                cpu = differences(e, f, (dmff[name+'_energy'], dmff[name+'_forces']))
                if not (abs(cpu['dE_per_molecule']) < .005 and cpu['rms_dF'] < .5):
                    raise ValueError(f'{variant} {name} vs CPU DMFF failed {cpu}')
                delta['vs_dmff'] = cpu
            if not (abs(delta['dE']) < .1 and delta['rms_dF'] < .002 and delta['max_dF'] < .05
                    and abs(delta['vs_direct']['dE']) < .1 and delta['vs_direct']['max_dF'] < .05
                    and abs(delta['energy_only_delta']) < .01 and delta['force_only_delta'] < .01):
                raise ValueError(f'{variant} {name} failed {delta}')
        # Warm frame, force-only queries include the OpenMM state transfer.
        samples = []
        for i in range(10):
            start = time.perf_counter()
            for _ in range(20):
                ctx.getState(getForces=True)
            if i:
                samples.append((time.perf_counter()-start)*1000/20)
        result.update(batches_ms=samples, ms=float(np.median(samples)), gpu_load=gpu_load())
        print(variant, result['ms'], {key: max(abs(row[key]) for row in result['frames'].values())
                                     for key in ('dE','rms_dF','max_dF')}, flush=True)
        return result

    for variant in ['box', *args.variants]:
        report['variants'][variant] = check(variant)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
