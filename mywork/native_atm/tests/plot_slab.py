"""Cross-check the separate slab calculations and plot the validation summary."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('results', type=Path)
folder = parser.parse_args().results


def read(name):
    return json.loads((folder/(name+'.json')).read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


temps = [350, 400, 450]
layers = read('layers')
profiles = {row['T']: row for row in layers['rows']}
stretch = read('stretch')
atm = read('atm')
runs = {}
for t in temps:
    p = profiles[t]
    weights = [v['molecules'] for v in p['layers']]
    total = np.array(weights) @ np.array([v['mean'] for v in p['layers']])
    check(sum(weights) == p['molecules'] and np.allclose(total, p['totals'], atol=1.e-7, rtol=0),
          'Layer sum mismatch')
    for variant in (['off', 'mixed', 'double'] if t == 450 else ['off', 'mixed']):
        r = read(f'nvt_{t}_{variant}')
        runs[t, variant] = r
        base = runs[t, 'off']
        check(r['export']['checkpoint_sha256'] == stretch['5987']['checkpoint_sha256'] and
              r['torchscript_sha256'] == base['torchscript_sha256'], 'Model mismatch')
        check(r['temperature_K'] == t and r['atm_variant'] == variant and r['upload_max_nm'] < 1.e-9,
              'Incorrect input state')
        deviation = r['initial_pe']-base['initial_pe']-r['initial_atm']['energy']
        check(abs(deviation) < .1, 'Initial energy decomposition mismatch')
        if variant != 'off':
            check(r['atm_library'] == atm['library'] and r['c9_sha256'] == atm['table'], 'Library mismatch')
            check(abs(r['initial_atm']['energy']-total[1]) < 5.e-4, 'Full system vs layer sum')
        print(t, variant, 'ns/day', r['ns_day'], 'initial base delta', deviation)
for row in atm['rows']:
    t, rc = row['T'], row['rc_nm']
    check(row['pdb_sha256'] == runs[t, 'mixed']['export']['pdb_sha256'], 'Different slab')
    check(abs(profiles[t]['totals'][layers['rc_nm'].index(rc)]-row['cpu']['energy']) < 1.e-7,
          'Layer vs OpenMM ATM energy mismatch')
    for variant in ['double', 'mixed']:
        check(row[variant]['count_difference'] == 0, 'Check cutoff boundary counts')
        if rc == 1 and (t, variant) in runs:
            start = runs[t, variant]['initial_atm']
            check(start['triples'] == row[variant]['triples']
                  and abs(start['energy']-row[variant]['energy']) < 1.e-5, 'Full vs isolated ATM')

ink, gray, blue, teal, rust = '#18344c', '#8094a1', '#396da8', '#007a68', '#b54b33'
plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink,
                     'ytick.color': ink, 'axes.edgecolor': '#d7e2e9', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.left': False, 'axes.axisbelow': True})
fig, axs = plt.subplots(2, 2, figsize=(12, 8.8))
fig.subplots_adjust(left=.087, right=.962, bottom=.125, top=.83, hspace=.57, wspace=.30)
fig.text(.057, .937, 'Three-body dispersion in hexane slabs', size=20, weight='bold')
fig.text(.057, .892, 'sGNN epoch 5987    /    ep1500 pair cutoff 0.7 nm    /    ATM scale 1.09    /    RTX PRO 6000 Blackwell',
         size=11, color='#455f72')
for ax in axs.flat:
    ax.tick_params(length=0, pad=6)
    ax.grid(axis='y', color='#d7e2e9', lw=.7)

ax = axs[0, 0]
ax.set_title('Full NVT speed at a 1.0 nm ATM cutoff', loc='left', weight='bold', pad=13)
for ix, (variant, label, color) in enumerate([('off','Off',gray), ('mixed','Mixed',teal), ('double','Double',blue)]):
    keys = [t for t in temps if (t, variant) in runs]
    bars = ax.bar([temps.index(t)+.25*(ix-(1 if t == 450 else .5)) for t in keys],
                  [runs[t,variant]['ns_day'] for t in keys], width=.215, color=color, label=label)
    ax.bar_label(bars, fmt='%.2f', padding=4, color=ink, size=9)
ax.set_xticks(range(3), [f"{t} K\n{profiles[t]['molecules']:,} molecules" for t in temps])
ax.set(ylabel='Throughput (ns/day)', ylim=(0, 1.32*max(r['ns_day'] for r in runs.values())))
ax.legend(loc='upper right', ncol=3, frameon=False, fontsize=9)

ax = axs[0, 1]
ax.set_title('Temperature during startup with mixed ATM', loc='left', weight='bold', pad=13)
palette = {350:blue, 400:teal, 450:rust}
for t in temps:
    rows = runs[t,'mixed']['observations']
    ax.plot([r['step']*.0005 for r in rows], [r['temperature_K']-t for r in rows],
            marker='o', ms=3.8, lw=1.9, label=f'{t} K', color=palette[t])
ax.axhline(0, lw=1., color=ink, ls='--')
ax.set(xlim=(-.03, 2.04), xticks=np.arange(0, 2.1, .5), xlabel='Time (ps)', ylabel='Temperature minus target (K)')
ax.legend(loc='best', frameon=False, fontsize=9)

ax = axs[1, 0]
ax.set_title('ATM energy by layer in each input structure', loc='left', weight='bold', pad=13)
for t in temps:
    rows = profiles[t]['layers']
    points = np.array([.5*(r['lo_nm']+r['hi_nm']) for r in rows])
    v = np.array([r['mean'] for r in rows])
    ax.fill_between(points, v[:,0], v[:,2], alpha=.16, color=palette[t])
    ax.plot(points, v[:,1], marker='o', ms=3.6, lw=1.8, label=f'{t} K', color=palette[t])
ax.set(xlim=(0, 6.05), xlabel='Distance from slab center (nm)', ylabel='kJ/mol per hexane')
ax.legend(frameon=False, loc='upper right', fontsize=9)

ax = axs[1, 1]
ax.set_title('C–H stretch in molecule 528 at 4815 ps', loc='left', weight='bold', pad=13)
ax.axvspan(.083, .134, color='#e5edf4', label='Training range')
ax.axhline(0, color=ink, lw=.9, ls='--')
for epoch, color in [('9999',gray),('5987',teal)]:
    v = stretch[epoch]['mixed']['relative_kj_mol']
    ax.plot(stretch['radius_nm'], v, color=color, label=f'Epoch {epoch}', lw=2)
    ax.scatter([.25], [v[stretch['radius_nm'].index(.25)]], color=color, zorder=4, s=22)
ax.set(xlim=(.06, .27), ylim=(-170, 333), xlabel='C4–H5 distance (nm)', ylabel='Relative sGNN energy (kJ/mol)')
ax.legend(frameon=False, loc='lower left', ncol=1, fontsize=9)
fig.text(.052, .045, 'Layer curves use a 1.0 nm cutoff. Shading spans 0.9 to 1.2 nm. Each switch covers the final 0.1 nm.',
         color='#455f72', size=10)
fig.text(.052, .022, 'The bond scan uses a separate archived 450 K geometry. The short NVT tests measure startup and speed only.',
         color='#455f72', size=10)
fig.savefig(folder/'review.png', dpi=150)
