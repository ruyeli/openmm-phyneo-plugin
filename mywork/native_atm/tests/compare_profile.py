"""Verify matched inputs and compare untraced timings and independent 100-step traces."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(folder, stem):
    return json.loads((folder/(stem+'.json')).read_text())


def summarize(folder):
    validation = read(folder, 'validation')
    control = read(folder, 'off')
    results = {}
    for name in ('off', 'original', 'rows'):
        runs = [read(folder, name+suffix) for suffix in ('', '_repeat')]
        timings, traces = [], []
        for run in runs:
            for key in ('export', 'state_sha256', 'libraries', 'runner_sha256', 'versions', 'host', 'temperature_K',
                        'box_nm', 'prec', 'seed', 'step_fs', 'friction_per_ps', 'xml_sha256', 'c9_sha256',
                        'torchscript_sha256', 'torch_cuda_graphs', 'pair_margin_nm', 'pme', 'dispersion_grid',
                        'cutoffs_nm', 'warmup', 'block_steps', 'steps'):
                require(run[key] == control[key], f'{name} changed {key}')
            require(run['temperature_K'] == 450 and run['steps'] == 2000 and run['prec']=='mixed', 'Setup')
            if name == 'off':
                require(run['atm_library'] is None and run['atm_variant']=='off', 'Control enabled ATM')
            else:
                require(run['search']=='cell' and run['atm_variant']=='mixed' and run['rc_nm']==1.
                        and run['rs_nm']==.9 and run['scale']==1.09 and run['skin_nm']==.2, 'ATM changed')
                require(run.get('kernel','warp') == ('rows' if name=='rows' else 'warp'), 'Kernel mismatch')
                require(run['warm_atm']['triples'] == validation['cpu']['frames']['step_0']['triples'],
                        'Warm triangle count')
                require(abs(run['warm_atm']['energy']-validation['cpu']['frames']['step_0']['energy']) < .0005,
                        'Warm ATM energy')
            require(run['checkpoint_dE_atm'] < 1.e-6, 'Checkpoint mismatch')
            blocks = [x['ms'] for x in run['observations'] if x['ms'] is not None]
            require(len(blocks)==9 and abs(median(blocks)-run['ms']) < 1.e-9, 'Timing mismatch')
            timings.extend(blocks)
            trace = run['trace']
            require(trace['steps'] == 100 and trace['total_kernel_ms_per_step'] > 0, 'Invalid trace')
            table = {r['kernel']: r for r in trace['atm']}
            if name != 'off':
                chosen = 'evaluateRows' if name=='rows' else 'evaluateATM'
                require(table[chosen]['count'] == trace['steps'], 'Unexpected kernel or fallback')
            else:
                require(len(table)==0, 'ATM in control trace')
            def total(*keys):
                return sum(table[k]['ms_per_step'] for k in keys if k in table)
            traces.append(dict(triangles=total('evaluateATM','evaluateRows'), edges=total('buildEdges'),
                               neighbors=total('binAtoms','listFromCells','checkMotion'),
                               total=trace['atm_kernel_ms_per_step']))
        ms = median(timings)
        results[name] = dict(ms=ms, ns_day=86.4*control['step_fs']/ms,
                             elapsed_ns_day=86.4*control['step_fs']/mean(timings),
                             run_ms=[r['ms'] for r in runs], run_ns_day=[r['ns_day'] for r in runs],
                             gpu_load=[row for run in runs for row in run['gpu_load']],
                             trace_ms={k:mean(t[k] for t in traces) for k in traces[0]},
                             warm_group_ms={k:v['ms'] for k,v in runs[1]['groups'].items()})
        if name != 'off':
            require(runs[1]['atm_library']==validation['atm_library'], 'Repeat uses different ATM binary')
        energy_run = read(folder, 'nve_'+name)
        for key in ('state_sha256', 'export', 'torchscript_sha256', 'xml_sha256', 'atm_library',
                    'kernel', 'pair_margin_nm', 'step_fs', 'cutoffs_nm', 'rc_nm', 'rs_nm', 'scale', 'prec'):
            require(energy_run[key] == runs[1][key], f'NVE setup changed for {name}: {key}')
        require(energy_run['integrator']=='Verlet' and energy_run['steps']==4000, 'NVE integrator')
        values = np.array(energy_run['energy_changes'])
        require(len(values)==201 and np.isfinite(values).all(), 'NVE samples')
        times = np.arange(len(values))*energy_run['sample_ps']
        slopes = [float(np.polyfit(times[part],values[part],1)[0])
                  for part in np.array_split(np.arange(1,len(times)),4)]
        results[name]['nve'] = dict(rms_kj_mol=energy_run['energy_rms'],
                                    slope_kj_mol_ps=energy_run['slope_kj_mol_ps'],
                                    half_ps_slopes=slopes, final_change_kj_mol=float(values[-1]),
                                    max_excluded_nm=max(r['max_excluded_nm'] for r in energy_run['observations']))
    current, original, off = (results[k] for k in ('rows', 'original', 'off'))
    errors = {}
    for test in validation['tests']:
        data = test['frames']
        require(all(r['triples']==validation['cpu']['frames'][k]['triples'] for k,r in data.items()),
                'Mismatch vs CPU')
        errors[test['kernel']+'_'+test['precision']] = dict(
            max_dE=max(abs(r['dE']) for r in data.values()), max_dF=max(r['max_dF'] for r in data.values()),
            max_rms_dF=max(r['rms_dF'] for r in data.values()))
    return dict(results=results, vs_cpu=errors, md_speedup=original['ms']/current['ms'],
                fraction_of_no_atm=off['ms']/current['ms'],
                extra_ms=current['ms']-off['ms'],
                fraction_overhead_removed=1-(current['ms']-off['ms'])/(original['ms']-off['ms']),
                triangle_speedup=original['trace_ms']['triangles']/current['trace_ms']['triangles'])


def plot(summary, path):
    data = list(summary['results'].values())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.25), gridspec_kw={'width_ratios':[1.25,1]})
    fig.subplots_adjust(left=.14, bottom=.24, right=.97, top=.71, wspace=.46)
    fig.text(.025, .91, 'What does ATM cost on the 450 K slab?', color='#113549', fontsize=16, weight='bold')
    fig.text(.025, .83, '26,460 atoms    /    sGNN epoch 5987    /    CUDA mixed precision    /    0.5 fs steps',
             color='#435d6d', fontsize=10)
    colors = ['#748593','#296288','#008071']
    tags = ['ATM off','Original','New kernel']
    for index, ax in enumerate(axes):
        ticks = [0,1,2] if index==0 else [0,1]
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e2e8eb')
        ax.set_title(['Full MD · ns/day', 'ATM kernels · ms/step'][index], loc='left',
                     color='#15384a', fontsize=11, weight='bold')
        ax.set_yticks(ticks, tags[index:])
        ax.set_ylim(len(ticks)-.45,-.55)
        ax.tick_params(length=0, pad=6, labelsize=10, colors='#29485b')
        for side in ax.spines.values():
            side.set_visible(False)
    left, right = axes
    v = [d['ns_day'] for d in data]
    left.barh(range(3), v, height=.55, color=colors)
    left.set_xlim(0,1.23*max(v))
    for i,x in enumerate(v):
        left.text(x+.08,i,f'{x:.2f}', va='center', fontsize=10)
    base = [0., 0.]
    for key, label, color in [('triangles','Triangles','#2a638a'),('edges','Edges','#dc8c3f'),
                              ('neighbors','List','#008071')]:
        part = [r['trace_ms'][key] for r in data[1:]]
        right.barh([0,1], part, left=base, height=.43, label=label, color=color)
        base = [x+y for x,y in zip(base,part)]
    right.set_xlim(0,max(base)*1.22)
    for i,x in enumerate(base):
        right.text(x+.3,i,f'{x:.2f}', va='center', fontsize=10)
    right.legend(loc='upper center', bbox_to_anchor=(.5,-.1), frameon=False, ncol=3,
                 handlelength=1, columnspacing=1, fontsize=9)
    fig.text(.025,.04,'MD uses median block time over two runs. CUDA kernel times come from separate 100-step traces.',
             color='#435d6d', fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    folder = p.parse_args().directory
    report = summarize(folder)
    (folder/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for name, row in report['results'].items():
        print(name, row['ns_day'], 'ns/day', row['trace_ms'], 'group timings', row['warm_group_ms'])
    plot(report, folder/'profile.png')
