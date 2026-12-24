"""Plot measured energy, timing and matched NVE checks from run_checks.sh integration."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('results', type=Path)
parser.add_argument('--duration', type=int, choices=(5, 20), default=20)
parser.add_argument('--out', type=Path)
args = parser.parse_args()
root = args.results


def read(filename):
    return json.loads((root/filename).read_text())


blue, teal, ink, pale = '#356BA2', '#037764', '#18344c', '#dae2e9'
plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink,
                     'xtick.color': ink, 'ytick.color': ink, 'axes.edgecolor': pale,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'axes.axisbelow': True})
fig = plt.figure(figsize=(11, 7.6), facecolor='white')
grid = fig.add_gridspec(2, 2, left=.105, right=.965, top=.817, bottom=.116,
                        wspace=.33, hspace=.68, height_ratios=(1, 1))
ae, ah, ad = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
for ax in (ae, ah, ad):
    ax.grid(axis='y', color=pale, lw=.8)
    ax.tick_params(length=0, pad=6)

fig.text(.06, .935, 'Three-body dispersion in liquid hexane', fontsize=19, fontweight='bold')
fig.text(.06, .893, '100 molecules    /    298.15 K starting state    /    ATM scale 1.09    /    0.1 nm switching interval',
         fontsize=11, color='#455f72')
rows = [json.loads(row) for row in (root/'cutoffs.jsonl').read_text().splitlines()]
rows = [row for row in rows if np.isclose(row['rc_nm']-row['rs_nm'], .1)]
rc = [row['rc_nm'] for row in rows]
u = [row['energy_per_molecule'] for row in rows]
error = [row['energy_se'] for row in rows]
colors = [teal if r == 1. else blue for r in rc]
ae.set_title('ATM energy on 20 archived frames', loc='left', pad=12, fontweight='bold')
ae.plot(rc, u, color=blue, lw=1.5)
for r, val, se, color in zip(rc, u, error, colors):
    ae.errorbar(r, val, yerr=se, color=color, capsize=4, marker='o', ms=7)
    ae.text(r, val+.055, f'{val:.3f}', ha='center', color=color, fontweight='bold')
ae.set(xlim=(.75, 1.25), xticks=rc, ylim=(1.57, 2.215), ylabel='kJ/mol per hexane', xlabel='ATM cutoff (nm)')

ah.set_title('Estimated GPU hours for 4 ns', loc='left', pad=12, fontweight='bold')
hours = [96/read(f'npt_bench_{r}.json')['ns_day'] for r in [0]+rc]
ah.bar(range(len(hours)), hours, width=.62, color=['#8596a1']+colors)
for i, val in enumerate(hours):
    ah.text(i, val+1.5, f'{val:.1f}', ha='center', fontweight='bold')
ah.set_xticks(range(len(hours)), ['Off']+[f'{r:.1f}' for r in rc])
ah.set(ylim=(0, 67), xlabel='ATM cutoff (nm)', ylabel='Hours on one GPU')

ad.set_title(f'Energy conservation over {args.duration} ps', loc='left', pad=12, fontweight='bold')
stem = 'nve_20ps_' if args.duration == 20 else 'nve_'
for r, label, color in [(0, 'ATM off', blue), (1., 'ATM 0.9–1.0 nm', teal)]:
    d = read(f'{stem}{r}.json')
    # Each curve is centered separately, removing the constant ATM offset.
    values = np.asarray(d['energy_changes_kj_mol'])[1:]
    time = np.arange(1, len(values)+1)*d['sample_interval_ps']
    centered = values-values.mean()
    block = 20
    ad.plot(time.reshape(-1, block).mean(1), centered.reshape(-1, block).mean(1),
            color=color, lw=1.35, alpha=.82, label=label)
    ad.plot(time, (time-time.mean())*d['slope_kj_mol_ps'], color=color, lw=1.8, ls='--')
ad.set(xlim=(0, args.duration), xlabel='Time (ps)', ylabel='Centered box energy\n(kJ/mol)')
ad.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, 1.015), ncol=2, borderaxespad=0)
fig.text(.06, .023, 'Bars on energy points show one standard error. Timings exclude I/O. NVE curves show 0.2 ps means and dashed linear fits.',
         fontsize=9.5, color='#455f72')
fig.savefig(args.out or root/'review.png', dpi=150)
