"""Compare components on the same 450 K states, independent of MD trajectory divergence."""
from pathlib import Path
import os

from phyneo_atm import GROUP, last_count, search_stats


def compare_state(label, search, ctx, idx, unit, np):
    path = Path(os.environ['TMPDIR'])/f'neighbor_reference_{label}.npz'
    if search != 'scan' and not path.is_file():
        raise ValueError('Run the scan control before the other strategies')
    E = unit.kilojoule_per_mole
    groups = {'short_range': {2}, 'electrostatics': {5}, 'dispersion': {30},
              'sgnn': {31}, 'atm': {GROUP}, 'all': -1}
    values, report = {}, {}
    # On this OpenMM-Torch build, after an energy-only graph capture, a
    # joint query may return the last energy-only scalar with fresh forces.
    # Refresh on unchanged coordinates, then check both against TorchScript.
    refresh = ctx.getState(getEnergy=True, groups=groups['sgnn']).getPotentialEnergy().value_in_unit(E)
    for name, mask in groups.items():
        state = ctx.getState(getEnergy=True, getForces=True, groups=mask)
        energy = state.getPotentialEnergy().value_in_unit(E)
        f = state.getForces(asNumpy=True).value_in_unit(E/unit.nanometer)
        if not (np.isfinite(energy) and np.isfinite(f).all()):
            raise ValueError(f'Nonfinite {name}')
        values[name+'_energy'] = energy
        values[name+'_forces'] = f
        report[name] = dict(energy=energy)
        if name == 'sgnn':
            with np.load(path.parent/'ep05987_hex450K/direct_450.npz') as direct:
                delta = float(energy-direct[label+'_energy'])
                error = float(abs(f-direct[label+'_forces']).max())
            report[name].update(energy_only=refresh, direct_dE=delta, direct_max_dF=error)
            if not (abs(refresh-energy) < .01 and abs(delta) < .01 and error < .01):
                raise ValueError(f'Stale TorchForce energy or forces: {report[name]}')
        if name in ('all', 'atm'):
            report[name]['triples'] = last_count(ctx, idx)
    if report['all']['triples'] != report['atm']['triples']:
        raise ValueError('ATM count depends on force mask')
    values['triples'] = report['atm']['triples']
    report['group_sum_delta'] = sum(v['energy'] for k, v in report.items() if k != 'all')-report['all']['energy']
    if abs(report['group_sum_delta']) > .1:
        raise ValueError(f'Group sum mismatch on {label}: {report}')
    report['stats'] = search_stats(ctx, idx)
    if search == 'scan':
        np.savez(path, **values)
        return report
    with np.load(path) as ref:
        if int(ref['triples']) != values['triples']:
            raise ValueError(f"Wrong triple count for {label}: {values['triples']} vs {ref['triples']}")
        for name in groups:
            df = values[name+'_forces']-ref[name+'_forces']
            de = float(values[name+'_energy']-ref[name+'_energy'])
            report[name].update(dE=de, max_dF=float(abs(df).max()), rms_dF=float(np.sqrt(np.mean(df*df))))
            # FP32 PME spreading, FFTs and atomic reductions are not bitwise reproducible.
            if name == 'atm':
                limits = (5.e-4, 1.e-4)
            else:
                limits = (.1, .1)
            if abs(de) > limits[0] or report[name]['max_dF'] > limits[1]:
                raise ValueError(f'Force/energy mismatch on {label}: {report}')
    print(label, 'component checks', report, flush=True)
    return report
