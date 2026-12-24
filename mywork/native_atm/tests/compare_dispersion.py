"""Check paired GPU benchmarks and plot dispersion grid convergence on the 450 K slab."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def require(cond, message):
    if not cond:
        raise ValueError(message)


def summarize(folder):
    def read(tag):
        return json.loads((folder/f'{tag}.json').read_text())

    base = read('rows')
    original = read('grid')['tests']['original_mixed']
    device = read('device')['tests']
    validation = read('validation')
    snapshots = read('device_checks')['snapshots']
    con = read('convergence')['tests']
    require(base['temperature_K'] == 450 and base['prec'] == 'mixed' and base['step_fs'] == .5 and
            base['features'] == 'map_edges_split' and base['atm_variant'] == 'mixed' and
            base['rc_nm'] == 1. and base['rs_nm'] == .9 and base['search'] == 'cell', 'Incorrect baseline')
    require(base['atm_library'] == validation['atm_library'], 'Different ATM library')
    errors = {}
    for test in validation['tests']:
        if test['kernel'] not in ('rows', 'fused'):
            continue
        require(all(row['triples'] == validation['cpu']['frames'][name]['triples'] and row['net']==0
                    for name, row in test['frames'].items()), 'ATM count or balance')
        errors[test['kernel']] = {k: max(abs(row[k]) for row in test['frames'].values())
                                  for k in ('dE','rms_dF','max_dF')}
    require(len(errors) == 2, 'Missing ATM checks')

    def check(run, label):
        adapter = label not in ('rows','fused')
        kernel = 'rows' if label in ('rows','device_base') else 'fused'
        grid = label[4:] if label.startswith('fine') else 'original'
        reference = device[f'device_{grid}_mixed'] if adapter else original
        require(run['kernel'] == kernel and run['device_dispersion'] == adapter and
                run['dispersion_grid'] == reference['params']['grid'], f'Wrong experiment {label}')
        require(reference['library_sha256'] in run['libraries'].values(), f'Dispersion library {label}')
        for key in ('state_sha256', 'export', 'torchscript_sha256', 'xml_sha256', 'runner_sha256',
                    'c9_sha256', 'atm_library', 'features', 'search', 'temperature_K', 'box_nm', 'step_fs',
                    'versions', 'host', 'job', 'torch_cuda_graphs', 'cutoffs_nm', 'dispersion_alpha',
                    'pme', 'prec', 'atm_variant', 'scale', 'rs_nm', 'rc_nm', 'pair_margin_nm', 'skin_nm'):
            require(run[key] == base[key], f'{label} changed {key}')
        for path, digest in base['libraries'].items():
            if not path.endswith('/libNativeDispersion.so'):
                require(run['libraries'].get(path)==digest, f'Changed {path}')
        require(run['warm_atm']['triples'] == base['warm_atm']['triples'] and
                abs(run['warm_atm']['energy'] - base['warm_atm']['energy']) < .0001, 'Warm ATM mismatch')

    md = {}
    for label in ('rows','device_base','fused','combined','fine600','fine640','fine720'):
        names = [label]
        if label in ('rows','combined') or label.startswith('fine'):
            names.append(label+'_repeat')
        runs = [read(name) for name in names]
        for name, run in zip(names, runs):
            check(run, label)
            require(run['steps']==2000 and run['block_steps']==run['warmup']==200 and run['seed']==450
                    and run['friction_per_ps']==1 and run['checkpoint_dE_atm'] < 1.e-6, f'Bad timing {name}')
            require(len(run['gpu_load'])==3 and all(r == dict(processes=1, own_visible=True)
                    for r in run['gpu_load']), f'GPU contention {name}')
            expected = 'evaluateFused' if run['kernel']=='fused' else 'evaluateRows'
            require(any(k['kernel']==expected and k['count']==100 for k in run['trace']['atm']),
                    f'Missing kernel in {name}')
            if run['device_dispersion']:
                require(name in snapshots, f'Missing checkpoint validation for {name}')
        samples = [row['ms'] for run in runs for row in run['observations'] if row['ms'] is not None]
        require(len(samples)==9*len(runs), f'Missing blocks for {label}')
        md[label] = dict(ms=median(samples), ns_day=43.2/median(samples), elapsed_rate=43.2/mean(samples),
                         rates=[run['ns_day'] for run in runs],
                         atm_ms=mean(run['trace']['atm_kernel_ms_per_step'] for run in runs),
                         overflow_steps=sum(k['count'] for run in runs for k in run['trace']['atm']
                                            if k['kernel']=='evaluateATM'),
                         group_ms={key:row['ms'] for key,row in runs[-1].get('groups', {}).items()},
                         max_excluded_nm=max(r['max_excluded_nm'] for run in runs for r in run['observations']))
    for data in md.values():
        data['speedup'] = md['rows']['ms']/data['ms']
    grids = {}
    for label in ('original','588','600','640','720','800'):
        d = con[label+'_double']
        m = con[label+'_mixed']
        require(m['params']['alpha_per_nm']==d['params']['alpha_per_nm']==base['dispersion_alpha'],
                'Ewald parameter changed')
        grids[label] = dict(grid=d['params']['grid'], double_dE=d['max_abs_dE'], double_rms=d['max_rms_dF'],
                            mixed_dE=m['max_abs_dE'], mixed_rms=m['max_rms_dF'],
                            mixed_away_rms=max(r['rms_away'] for r in m['frames'].values()),
                            max_away=max(r['max_away'] for r in m['frames'].values()),
                            device_ms=device[f'device_{label}_mixed']['times']['force']['ms']
                                      if label != '800' else None)
    nve = {}
    for name, label in [('nve_rows', 'rows'), ('nve_640', 'fine640')]:
        run = read(name)
        check(run, label)
        require(run['integrator']=='Verlet' and run['steps']==4000 and len(run['energy_changes'])==201,
                'Incomplete energy check')
        t = np.arange(201)*run['sample_ps']
        e = np.array(run['energy_changes'])
        nve[label] = dict(slope=run['slope_kj_mol_ps'], rms=run['energy_rms'],
                          half_ps_slopes=[float(np.polyfit(t[s], e[s], 1)[0])
                                          for s in np.array_split(np.arange(1,201),4)])
    return dict(md=md, grids=grids, nve=nve, atm_vs_cpu=errors,
                device_at_checkpoint={k:max(abs(v[k]) for v in snapshots.values())
                                      for k in ('dE','rms_dF','max_dF')})


def plot(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    fig.subplots_adjust(left=.15, right=.97, top=.74, bottom=.21, wspace=.36)
    fig.text(.028,.90,'Dispersion grid accuracy and full MD speed',fontsize=16,weight='bold',color='#17364a')
    fig.text(.028,.826,'450 K hexane slab    /    26,460 atoms    /    epoch 5987    /    0.5 fs timestep',
             fontsize=10, color='#486477')
    for ax in axes:
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.tick_params(length=0, colors='#244155', labelsize=9, pad=5)
        ax.set_axisbelow(True)
    left, right = axes
    left.grid(axis='x', color='#e4e9ed')
    left.set_title('CUDA mixed MD  ·  ns/day', loc='left', fontsize=11, weight='bold')
    labels = ['Baseline','Device adapter','Fused ATM','Both, original grid',
              'Both, 120 × 120 × 600','Both, 128 × 128 × 640','Both, 144 × 144 × 720']
    rates = [data['ns_day'] for data in summary['md'].values()]
    colors = ['#61788c','#467ea6','#467ea6','#22567d','#159181','#007262','#159181']
    bars = left.barh(labels, rates, height=.66, color=colors)
    left.set_xlim(0,max(rates)*1.15)
    left.bar_label(bars, fmt='%.2f', padding=4, fontsize=9)
    left.invert_yaxis()
    right.grid(axis='y', color='#e4e9ed')
    right.set_title('Maximum RMS force error  ·  kJ/mol/nm', loc='left', fontsize=11, weight='bold')
    keys = ['original','600','640','720','800']
    x = np.arange(len(keys))
    for k,name,color in [('mixed_rms','Mixed','#b46424'),('mixed_away_rms','Mixed, away from cutoff','#007262'),
                         ('double_rms','Double','#22567d')]:
        right.plot(x,[summary['grids'][key][k] for key in keys], 'o-', color=color, label=name, lw=2, ms=5)
    right.set_xticks(x, ['118 / 586','120 / 600','128 / 640','144 / 720','160 / 800'])
    right.set_xlabel('Grid dimensions (x and y / z)', fontsize=9, labelpad=8)
    right.set_ylim(bottom=0, top=.00031)
    right.legend(frameon=False, fontsize=8, loc='center right')
    fig.text(.028,.046,'Reference grid 480 × 480 × 2400 in double precision. The cutoff band is ±0.000005 nm.',
             color='#486477', fontsize=9)
    fig.savefig(path, dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    report = summarize(folder)
    (folder/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    plot(report, folder/'comparison.png')
    print('Combined, original grid', report['md']['combined']['ns_day'])
    print('Combined, 128 × 128 × 640', report['md']['fine640']['ns_day'])
