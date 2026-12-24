"""Compare the precision tests to the earlier 20 ps double-arithmetic controls."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('results', type=Path, help='Output folder for run_checks.sh mixed')
parser.add_argument('--controls', type=Path, default=Path(__file__).resolve().parents[1]/'results')
args = parser.parse_args()
data = args.results
controls = args.controls


def read(folder, name):
    return json.loads((folder/name).read_text())


ink, blue, teal, gray = '#18344c', '#356BA2', '#037764', '#8798a4'
plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink,
                     'xtick.color': ink, 'ytick.color': ink, 'axes.edgecolor': '#d7e2e9',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'axes.axisbelow': True})
fig = plt.figure(figsize=(10.5, 7.4), facecolor='white')
grid = fig.add_gridspec(2, 2, left=.103, right=.953, top=.805, bottom=.123, wspace=.34, hspace=.66)
ax1 = fig.add_subplot(grid[0, 0])
ax2 = fig.add_subplot(grid[0, 1])
ax3 = fig.add_subplot(grid[1, :])
fig.text(.06, .927, 'Mixed precision for three-body dispersion', size=19, weight='bold')
fig.text(.06, .879, '100 hexanes    /    RTX PRO 6000 Blackwell    /    Mixed OpenMM Context for both ATM kernels',
         color='#455f72', size=11)
for ax in (ax1, ax2, ax3):
    ax.tick_params(length=0, pad=6)
    ax.grid(axis='y', lw=.75, color='#d7e2e9')
ax1.set_title('ATM energy and forces', loc='left', weight='bold', pad=12)
for key, name, color in [('double', 'Double', blue), ('mixed', 'Mixed', teal)]:
    rows = [json.loads(line) for line in (data/f'static_{key}.jsonl').read_text().splitlines()]
    ax1.plot([r['rc_nm'] for r in rows], [r['ms'] for r in rows], marker='o', color=color, lw=2, label=name)
ax1.set(xticks=[.8, .9, 1., 1.2], xlabel='ATM cutoff (nm)', ylabel='Time (ms per evaluation)', ylim=(0, 27))
ax1.legend(frameon=False, loc='upper left')

ax2.set_title('Full MD at a 1.0 nm ATM cutoff', loc='left', weight='bold', pad=12)
speeds = [read(data, f'npt_{case}.json')['ns_day'] for case in ('double_0', 'double_1.0', 'mixed_1.0')]
ax2.bar(range(3), speeds, color=[gray, blue, teal], width=.55)
for i, value in enumerate(speeds):
    ax2.text(i, value+.36, f'{value:.2f}', weight='bold', ha='center')
ax2.set_xticks(range(3), ['ATM off', 'Double ATM', 'Mixed ATM'])
ax2.set(ylabel='Throughput (ns/day)', ylim=(0, 13))

ax3.set_title('Energy conservation at 1.0 nm', loc='left', pad=13, weight='bold')
for folder, case, label, color in [(controls, '0', 'ATM off', gray), (controls, '1.0', 'Double ATM', blue),
                                    (data, '1.0', 'Mixed ATM', teal)]:
    d = read(folder, f'nve_20ps_{case}.json')
    e = np.array(d['energy_changes_kj_mol'])[1:]
    time = np.arange(1, len(e)+1)*d['sample_interval_ps']
    block = 50
    ax3.plot(time.reshape(-1, block).mean(1), (e-e.mean()).reshape(-1, block).mean(1),
             lw=1.3, alpha=.88, label=label, color=color)
    ax3.plot(time, (time-time.mean())*d['slope_kj_mol_ps'], color=color, ls='--', lw=1.7)
ax3.set(xlim=(0, 20), xlabel='Time (ps)', ylabel='Centered box energy\n(kJ/mol)')
ax3.legend(frameon=False, loc='lower right', ncol=3, bbox_to_anchor=(1, 1.03), borderaxespad=0)
fig.text(.05, .025, 'NVE lines show 0.5 ps means and dashed linear fits. Timings exclude setup and trajectory output.',
         color='#455f72', size=9.5)
fig.savefig(data/'review.png', dpi=150)
