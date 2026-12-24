"""Validate and summarize the single-slab GPU comparison. Pass the results directory."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def worst(rows):
    return dict(max_abs_dE=max(abs(r['dE']) for r in rows), max_abs_dF=max(r['max_dF'] for r in rows))


def summarize(folder):
    static = read(folder/'static.json')
    pair = read(folder/'pair.json')
    profile = read(folder/'profile.json')
    torch = read(folder/'torch_refresh.json')
    base = read(folder/'nvt_scan.json')
    check(static['library'] == pair['atm_sha256'] == base['atm_library'], 'ATM binary changed')
    for key in ('atm_sha256', 'adapter_sha256', 'original_sha256'):
        check(profile[key] == pair[key], 'Different binaries during profiling')
    check(static['input'] == base['export']['pdb_sha256'], 'Slab changed')
    check(torch['checkpoint'] == base['export']['checkpoint_sha256'] and
          torch['state_sha256'] == base['state_sha256'], 'Torch inputs changed')
    check(base['temperature_K'] == 450 and base['prec'] == base['atm_variant'] == 'mixed'
          and base['export']['molecules'] == 1323 and base['step_fs'] == .5, 'Unexpected setup')
    results = {'atm_vs_cpu': {}, 'dispersion_vs_original': {}, 'strategies': {}}
    strategies = ('scan', 'cell', 'shared', 'split', 'tiles')
    check([row['search'] for row in profile['tests']] == list(strategies), 'Missing timing profile')
    for precision in ('mixed', 'double'):
        isolated = [t for t in static['tests'] if t['precision'] == precision]
        shared = [t for t in pair['tests'] if t['precision'] == precision]
        check([t['search'] for t in isolated] == list(strategies), 'Missing ATM test')
        check([t['search'] for t in shared] == ['scan', 'shared', 'split', 'tiles'], 'Missing dispersion test')
        for t in isolated:
            for frame in t['frames']:
                check(frame['triples'] == static['cpu'][frame['case']]['triples'], 'ATM count')
        results['atm_vs_cpu'][precision] = worst([f for t in isolated for f in t['frames']])
        results['dispersion_vs_original'][precision] = worst(
            [f['30'] for t in shared[1:] for f in t['frames']])
    for strategy in strategies:
        runs = [read(folder/f'nvt_{strategy}.json')]
        if strategy in ('cell', 'shared', 'split'):
            runs.append(read(folder/f'repeat_{strategy}.json'))
        for run in runs:
            for key in ('atm_library', 'state_sha256', 'xml_sha256', 'c9_sha256', 'export', 'torchscript_sha256',
                        'torch_cuda_graphs', 'pme', 'dispersion_grid', 'cutoffs_nm', 'seed', 'friction_per_ps',
                        'step_fs', 'rc_nm', 'rs_nm', 'scale', 'skin_nm', 'temperature_K', 'prec', 'atm_variant',
                        'box_nm', 'steps', 'warmup', 'block_steps', 'host', 'versions'):
                check(run[key] == base[key], f'{strategy} has a different {key}')
            check(run['search'] == strategy and run['checkpoint_dE_atm'] < 1e-6, 'Run/checkpoint mismatch')
            if strategy in ('shared', 'split', 'tiles'):
                check(run['adapter_sha256'] == pair['adapter_sha256'], 'Dispersion adapter changed')
            else:
                check(pair['original_sha256'] in run['libraries'].values(), 'Original dispersion changed')
            for frame in ('pdb_check', 'warm_check'):
                check(run[frame]['all']['triples'] == base[frame]['all']['triples'], 'Wrong number of triples')
                check(abs(run[frame]['sgnn']['direct_dE']) < .01, 'sGNN energy was stale')
            if strategy != 'scan':
                check(run['pdb_check']['stats']['atm_candidates'] == runs[0]['pdb_check']['stats']['atm_candidates'],
                      'Inconsistent candidate count')
        blocks = [[r['ms'] for r in run['observations'] if r['ms'] is not None] for run in runs]
        check(all(len(row) == 9 for row in blocks), 'Expected nine timed blocks per run')
        check(all(abs(median(row)-run['ms']) < 1e-9 for row,run in zip(blocks,runs)), 'Timing mismatch')
        all_blocks = [x for row in blocks for x in row]
        # Use the single forward pass for a like-for-like five-way plot.
        # The optional reverse-order checks also ran under concurrent GPU load.
        ms = median(blocks[0])
        ns_day = base['step_fs']*86.4/ms
        snapshots = [run[k] for run in runs for k in ('pdb_check', 'warm_check')]
        stats = runs[0]['pdb_check']['stats']
        timing = next(t for t in profile['tests'] if t['search'] == strategy)
        result = dict(runs_ms=[run['ms'] for run in runs], ms=ms, ns_day=ns_day,
                      runs_ns_day=[run['ns_day'] for run in runs],
                      elapsed_ns_day=[base['step_fs']*86.4/mean(row) for row in blocks],
                      pooled_median_ns_day=base['step_fs']*86.4/median(all_blocks),
                      pooled_elapsed_ns_day=base['step_fs']*86.4/mean(all_blocks),
                      range_ms=[min(all_blocks), max(all_blocks)],
                      speedup=base['ms']/ms, timed_blocks_ms=blocks,
                      isolated_ms={t['precision']: t['ms'] for t in static['tests'] if t['search']==strategy},
                      builds=[run['timed_stats']['builds'] for run in runs],
                      tile_retries=[run['after_timing']['tile_retries'] for run in runs],
                      profile={key: {k: v for k,v in timing[key].items() if 'samples' not in k}
                               for key in ('dispersion', 'both')},
                      pdb_atm_candidates=stats['atm_candidates'], pdb_pair_candidates=stats['pair_candidates'],
                      max_group_sum_error=max(abs(s['group_sum_delta']) for s in snapshots),
                      max_excluded_nm=max(r['max_excluded_nm'] for run in runs for r in run['observations']))
        if strategy != 'scan':
            result['vs_scan'] = {k: worst([s[k] for s in snapshots]) for k in
                                 ('all', 'atm', 'dispersion', 'short_range', 'electrostatics', 'sgnn')}
        results['strategies'][strategy] = result
        print(f'{strategy:6} {ms:6.3f} ms  {ns_day:.4f} ns/day  {base["ms"]/ms:.3f}x  {result["runs_ms"]}')
    counts = results['strategies']
    for key in ('shared', 'split', 'tiles'):
        check(counts[key]['pdb_atm_candidates'] == counts['cell']['pdb_atm_candidates'],
              'Different numbers of outer candidates')
    check(counts['split']['pdb_pair_candidates'] == counts['tiles']['pdb_pair_candidates']
          < counts['shared']['pdb_pair_candidates'], 'Different numbers of inner candidates')
    margin = read(folder/'margin_cell.json')
    tile = read(folder/'nvt_tiles.json')
    diagnostic = read(folder/'tile_cutoff.json')
    check(margin['pair_margin_nm'] == .001 and margin['search'] == 'cell', 'Wrong margin test')
    for key in ('state_sha256', 'xml_sha256', 'atm_library', 'torchscript_sha256', 'cutoffs_nm',
                'pme', 'dispersion_grid', 'export'):
        check(margin[key] == base[key], 'Different inputs in margin test')
    check(len(diagnostic['tests']) == 4, 'Incomplete cutoff diagnostic')
    for row in diagnostic['tests']:
        if row['precision'] == 'mixed':
            check(abs(row['guard_vs_tiles']['dE']) < .001 and row['guard_vs_tiles']['max_dF'] < .001,
                  'Extra 0.001 nm search distance did not reproduce the wider group 2 search')
        else:
            check(abs(row['dE']) < 1.e-6 and row['max_dF'] < 1.e-6, 'Double pair result changed')
    delta = {}
    for frame in ('pdb_check', 'warm_check'):
        check(margin[frame]['all']['triples'] == base[frame]['all']['triples'], 'Margin affected ATM count')
        delta[frame] = {k: margin[frame][k]['energy']-tile[frame][k]['energy']
                        for k in ('all', 'atm', 'short_range', 'electrostatics', 'dispersion')}
        check(abs(delta[frame]['short_range']) < .001 and abs(delta[frame]['all']) < .01,
              f'Margin and tile search disagree on {frame}: {delta[frame]}')
    results['margin_cell'] = dict(ns_day=margin['ns_day'], vs_tiles_dE=delta)
    return results


def plot(data, dest):
    rows = list(data['strategies'].values())
    labels = ['All-pairs scan', 'ATM cell list', 'One shared list', 'Two filtered lists', 'OpenMM tiles']
    colors = ['#778696', '#205681', '#387da0', '#007867', '#765594']
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.25), gridspec_kw={'width_ratios': [1.15, 1]})
    fig.subplots_adjust(left=.175, bottom=.20, right=.98, top=.73, wspace=.13)
    fig.text(.02, .92, 'Neighbor search on the 450 K hexane slab', weight='bold', fontsize=16, color='#122d42')
    fig.text(.02, .85, '26,460 atoms    /    sGNN epoch 5987    /    CUDA mixed precision    /    0.5 fs steps',
             fontsize=10, color='#455b6c')
    for k, ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.set_title(['Full MD · ns/day', 'ATM alone · ms/evaluation'][k], loc='left', fontsize=11, weight='bold')
        ax.set_yticks(range(5), labels if k == 0 else ['']*5)
        ax.tick_params(axis='both', length=0, colors='#263f54', pad=6, labelsize=10)
        ax.grid(axis='x', color='#e4eaed')
        for edge in ax.spines.values():
            edge.set_visible(False)
        values = [r['ns_day'] if k == 0 else r['isolated_ms']['mixed'] for r in rows]
        ax.set_xlim(0, max(values)*1.22)
        ax.set_ylim(4.55, -.55)
        ax.barh(range(5), values, color=colors, height=.59)
        for i,v in enumerate(values):
            ax.text(v+.025*max(values), i, f'{v:.3f}' if k == 0 else f'{v:.2f}', va='center', fontsize=10)
    fig.text(.02, .045, 'First pass, median block time after warmup. Some blocks ran slowly. See the report for elapsed throughput and repeats.',
             color='#455b6c', fontsize=9)
    fig.savefig(dest, dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    directory = parser.parse_args().results
    summary = summarize(directory)
    (directory/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    plot(summary, directory/'timings.png')
