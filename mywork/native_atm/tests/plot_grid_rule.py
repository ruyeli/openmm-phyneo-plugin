"""Plot the compiled dispersion rule over continuous lengths and the measured boxes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from dispersion_grid import grid_for_box


def plot(directory):
    data = json.loads((directory/'sweep.json').read_text())
    slabs = [r for r in data['rows'] if r['kind'] == 'original']
    spacing = data['max_spacing']
    for row in data['rows']:
        if grid_for_box(row['lengths']) != row['measures']['four7']['grid']:
            raise ValueError('Measured rule differs from the compiled selector')
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.6), dpi=155)
    fig.subplots_adjust(top=.74, bottom=.16, left=.07, right=.98, wspace=.17)
    ink, gray, teal, orange = '#17364a', '#65788a', '#00786c', '#c55517'
    fig.text(.026, .915, 'Dispersion grid selection as box lengths change', color=ink,
             fontsize=17, weight='bold')
    fig.text(.027, .849, '0.7 nm cutoff   /   10⁻⁴ tolerance   /   maximum spacing %.5f nm' % spacing,
             color=gray, fontsize=10.5)
    fig.legend([Line2D([0], [0], color=gray, lw=1.5, ls='--'),
                Line2D([0], [0], color=teal, lw=2.5),
                Line2D([0], [0], marker='o', markersize=6, color=orange, ls='none')],
               ['Minimum', 'Selected grid', 'Input slabs'], frameon=False, ncol=3, columnspacing=1.4,
               fontsize=10, loc='center right', bbox_to_anchor=(.99,.86), labelcolor=ink)
    for ax, axis, low, high, label in [(axes[0],0,5.7,7.45,'Short axis'),
                                        (axes[1],2,28.8,35.5,'Long axis')]:
        xs = np.linspace(low, high, 2201)
        raw = np.ceil(xs/spacing)
        mesh = np.array([grid_for_box((length, 6., 6.))[0] for length in xs])
        if not np.all(mesh >= raw):
            raise ValueError('Spacing limit exceeded')
        ax.set_title(label, color=ink, weight='bold', loc='left', fontsize=12, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e3e9eb', linewidth=.8)
        ax.step(xs, raw, where='post', color=gray, lw=1.3, ls='--')
        ax.step(xs, mesh, where='post', color=teal, lw=2.2)
        ax.set_xlim(low, high)
        ax.set_ylim(raw.min()-2, mesh.max()+(3 if axis == 0 else 7))
        ax.set_xlabel('Box length (nm)', color=ink, labelpad=6)
        if axis == 0:
            ax.set_ylabel('Grid points along axis', color=ink, labelpad=7)
        ax.tick_params(colors=gray, length=0, pad=5)
        for side in ('top','right','left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#ccd8dd')
        for row in slabs:
            t = row['t']
            x = row['lengths'][axis]
            y = row['measures']['four7']['grid'][axis]
            dx = {350:-21, 400:-16, 450:-19 if axis == 2 else 0}[t]
            dy = {350:11, 400:39 if axis == 0 else 27, 450:21 if axis == 2 else 12}[t]
            ax.scatter([x], [y], s=55, color=orange, edgecolors='white', linewidths=1.2, zorder=4)
            ax.annotate(f'{t} K', (x,y), xytext=(dx,dy), textcoords='offset points',
                        color=ink, fontsize=9, weight='semibold', ha='center', va='bottom',
                        arrowprops=dict(arrowstyle='-', color=orange, lw=.8, shrinkA=1, shrinkB=5))
    fig.savefig(directory/'rule.png')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    plot(parser.parse_args().directory)
