"""Summarize the 450 K sGNN experiments and check that only the selected features and ATM differ."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


CASES = {'baseline': 'box', 'reuse': 'reuse', 'reuse_edges': 'reuse_edges',
         'map_edges_split': 'map_edges_split', 'off': 'box', 'off_fast': 'map_edges_split'}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def summarize(folder):
    def load(name):
        return json.loads((folder/f'{name}.json').read_text())

    base = load('baseline')
    validation = load('validation')
    variants = validation['variants']
    for key in ('export', 'host', 'versions', 'job', 'libraries'):
        require(base[key] == validation[key], f'Validation setup differs for {key}')
    require(base['prec'] == 'mixed' and base['temperature_K'] == 450 and base['step_fs'] == .5
            and base['torch_cuda_graphs'] and base['kernel'] == 'rows' and base['search'] == 'cell'
            and base['atm_variant'] == 'mixed' and base['rc_nm'] == 1.0, 'Unexpected baseline')
    isolated = {}
    for name, result in variants.items():
        rows = list(result['frames'].values())
        require(len(rows) == 7 and result['gpu_load'] == dict(processes=1, own_visible=True),
                f'Incomplete or contended force test for {name}')
        cpu = [r['vs_dmff'] for r in rows if 'vs_dmff' in r]
        require(len(cpu) == 5, f'Missing FP64 comparisons for {name}')

        def maxima(data):
            return {key: max(abs(row[key]) for row in data)
                    for key in ('dE', 'dE_per_molecule', 'rms_dF', 'max_dF')}

        isolated[name] = dict(ms=result['ms'], MiB=result['MiB'], vs_box=maxima(rows), vs_dmff=maxima(cpu),
                              speedup=variants['box']['ms']/result['ms'])
        if name in ('cast', 'reuse', 'reuse_edges'):
            require(isolated[name]['vs_box']['dE'] < 1e-6, f'Unexpected energy shift for {name}')

    def check(run, name, nve=False):
        for key in ('export', 'state_sha256', 'libraries', 'runner_sha256', 'versions', 'host', 'job',
                    'box_nm', 'temperature_K', 'prec', 'step_fs', 'xml_sha256', 'c9_sha256',
                    'torch_cuda_graphs', 'pair_margin_nm', 'pme', 'dispersion_grid', 'cutoffs_nm'):
            require(run[key] == base[key], f'{name} changed {key}')
        features = CASES[name]
        require(run['torchscript_sha256'] == variants[features]['sha256']
                and run.get('features', 'box') == features, f'Wrong sGNN export in {name}')
        if name.startswith('off'):
            require(run['atm_library'] is None and run['atm_variant'] == 'off', 'ATM control')
        else:
            for key in ('atm_library', 'atm_variant', 'kernel', 'search', 'rc_nm', 'rs_nm', 'scale', 'skin_nm'):
                require(run[key] == base[key], f'{name} changed {key}')
            require(run['warm_atm']['triples'] == base['warm_atm']['triples']
                    and abs(run['warm_atm']['energy'] - base['warm_atm']['energy']) < 1e-5, 'ATM warm state')
        if nve:
            require(run['integrator'] == 'Verlet' and run['steps'] == 4000 and len(run['energy_changes']) == 201,
                    f'Incomplete NVE run for {name}')
            return
        require(run['seed'] == base['seed'] and run['friction_per_ps'] == base['friction_per_ps']
                and run['steps'] == 2000 and run['warmup'] == run['block_steps'] == 200
                and run['trace']['steps'] == 100 and run['checkpoint_dE_atm'] < 1e-6, f'NVT setup for {name}')
        require(len(run['gpu_load']) == 3 and all(load == dict(processes=1, own_visible=True)
                for load in run['gpu_load']), f'GPU contention during {name}')

    md = {}
    for name in CASES:
        runs = [load(name)]
        if name != 'reuse':
            runs.append(load(name+'_repeat'))
        for run in runs:
            check(run, name)
        samples = [r['ms'] for run in runs for r in run['observations'] if r['ms'] is not None]
        require(len(samples) == 9*len(runs), f'Missing samples for {name}')
        groups = runs[-1].get('groups', {})
        md[name] = dict(ms=median(samples), ns_day=86.4*base['step_fs']/median(samples),
                        aggregate_ns_day=86.4*base['step_fs']/mean(samples),
                        runs_ns_day=[run['ns_day'] for run in runs],
                        max_excluded_nm=max(r['max_excluded_nm'] for run in runs for r in run['observations']),
                        mean_atm_ms=mean(run['trace']['atm_kernel_ms_per_step'] for run in runs),
                        group_ms={k: g['ms'] for k, g in groups.items()},
                        repeat_kernels=runs[-1]['trace'].get('selected', {}))
    nve = {}
    for label, name in [('nve_baseline', 'baseline'), ('nve_fast', 'map_edges_split')]:
        run = load(label)
        check(run, name, nve=True)
        time = np.arange(201)*run['sample_ps']
        changes = np.asarray(run['energy_changes'])
        nve[name] = dict(slope=run['slope_kj_mol_ps'], rms=run['energy_rms'],
                         half_ps_slopes=[float(np.polyfit(time[s], changes[s], 1)[0])
                                         for s in np.array_split(np.arange(1, 201), 4)])
    return dict(isolated=isolated, md=md, nve=nve, with_atm_speedup=md['baseline']['ms']/md['map_edges_split']['ms'],
                without_atm_speedup=md['off']['ms']/md['off_fast']['ms'],
                atm_cost_original_ms=md['baseline']['ms']-md['off']['ms'],
                atm_cost_optimized_ms=md['map_edges_split']['ms']-md['off_fast']['ms'])


def plot(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    fig.subplots_adjust(left=.16, right=.97, top=.71, bottom=.10, wspace=.54)
    fig.text(.024, .89, 'How sGNN feature reuse affects the 450 K slab', color='#17364a', fontsize=16, weight='bold')
    fig.text(.024, .81, '26,460 atoms    /    epoch 5987    /    CUDA mixed precision    /    0.5 fs timestep',
             color='#476073', fontsize=10)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e4e9ed')
        ax.tick_params(length=0, pad=6, labelsize=10, colors='#244155')
        for edge in ax.spines.values():
            edge.set_visible(False)
    left, right = axes
    left.set_title('sGNN only  ·  ms per force query', loc='left', fontsize=11, weight='bold')
    right.set_title('Full MD  ·  ns per day', loc='left', fontsize=11, weight='bold')
    names = ['box', 'cast', 'reuse', 'reuse_edges', 'map_edges', 'map_edges_split']
    labels = ['Original', 'Cast before join', '+ Reuse rows', '+ Reuse vectors', '+ Map messages', '+ Cache types']
    data = [summary['isolated'][name]['ms'] for name in names]
    colors = ['#627c91'] + ['#3d83af']*4 + ['#007b6c']
    bars = left.barh(labels, data, height=.62, color=colors)
    left.bar_label(bars, fmt='%.2f', padding=4, fontsize=9)
    left.set_xlim(0, max(data)*1.18)
    left.invert_yaxis()
    rates = [summary['md'][name]['ns_day'] for name in ('baseline', 'map_edges_split', 'off', 'off_fast')]
    bars = right.barh([0, 1, 2.5, 3.5], rates, height=.7, color=[colors[0], colors[-1]]*2)
    right.set_yticks([0, 1, 2.5, 3.5], ['Original + ATM', 'Fast + ATM', 'Original, ATM off', 'Fast, ATM off'])
    right.bar_label(bars, fmt='%.2f', padding=4, fontsize=9)
    right.set_xlim(0, max(rates)*1.2)
    right.invert_yaxis()
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    directory = parser.parse_args().folder
    report = summarize(directory)
    (directory/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    plot(report, directory/'features.png')
    print('Speedup with ATM', report['with_atm_speedup'], 'without ATM', report['without_atm_speedup'])
