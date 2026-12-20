"""Plot the online fine-tuning sweeps over the BC coefficient, with and without offline data and the BC term online.

Makes one figure per algorithm in ALGORITHMS (IQL with DDPG+BC, and ReBRAC). Each figure is a 2x2 table of cells: offline
data retained (left) or not (right) during fine-tuning, and BC term kept (top) or dropped (bottom) during fine-tuning.
Each cell has two panels, success rate and episode return, with training steps on the x axis and one curve per
(environment, BC coefficient). Each environment has its own color family, with darker shades for larger coefficients, and
the colors are the same in all cells and figures. If a run group has several seeds, the curve is their mean and the shaded
band spans their min and max. The style follows plot_ablations.py, but with the font Computer Modern.

Read-only on the experiment data: it only opens eval.csv and flags.json files for reading, and writes figures to
--out_dir only (which must be outside --sweeps_dir).

Usage:
    python plot_bc_and_buffer.py
    python plot_bc_and_buffer.py --algorithms=rebrac --nolegend --notitle
"""

import csv
import glob
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
from absl import app, flags
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

FLAGS = flags.FLAGS

flags.DEFINE_string('sweeps_dir', 'exp/fql/sweeps', 'Directory with one folder per sweep.')
flags.DEFINE_string('out_dir', 'figures/bc_and_buffer', 'Directory to write the figures to (outside --sweeps_dir).')
flags.DEFINE_string('format', 'pdf', 'Figure file format (png, pdf, svg).')
flags.DEFINE_list('algorithms', ['iql', 'rebrac'], 'Algorithms to plot (keys of ALGORITHMS).')
flags.DEFINE_bool('legend', True, 'Whether to show the legend (--nolegend to remove it).')
flags.DEFINE_bool('title', True, "Whether to show the algorithm's name as the title (--notitle to remove it).")

# Metrics plotted in every cell, left to right: (eval.csv column, y axis label).
METRICS = [
    ('evaluation/success', 'Success rate'),
    ('evaluation/episode.return', 'Episode return'),
]

# Columns (fine-tuning buffer) and rows (BC term) of the table: (key, heading).
BUFFERS = [
    ('combined', 'Retaining offline data during finetuning'),
    ('online', 'No offline data during finetuning'),
]
BC_TERMS = [
    ('bc', 'Keeping BC term\nduring finetuning'),
    ('no-bc', 'Dropping BC term\nduring finetuning'),
]

# Algorithm -> title, name of the BC coefficient in the legend, and run group folder (under --sweeps_dir) of each cell.
ALGORITHMS = {
    'iql': dict(
        title='IQL (DDPG+BC)',
        alpha_label=r'$\alpha$',
        groups={
            ('combined', 'bc'): 'iql_ddpgbc_combined_hp_sweep/ddpgbc-combined_iql',
            ('combined', 'no-bc'): 'iql_ddpgbc_combined_no-bc_hp_sweep/ddpgbc-combined-no-bc_iql',
            ('online', 'bc'): 'iql_ddpgbc_online_hp_sweep/ddpgbc-online_iql',
            ('online', 'no-bc'): 'iql_ddpgbc_online_no-bc_hp_sweep/ddpgbc-online-no-bc_iql',
        },
    ),
    'rebrac': dict(
        title='ReBRAC (TD3+BC)',
        alpha_label=r'$\alpha_{\mathrm{actor}}$',
        groups={
            ('combined', 'bc'): 'rebrac_combined_hp_sweep/combined_rebrac',
            ('combined', 'no-bc'): 'rebrac_combined_no-bc_hp_sweep/combined-no-bc_rebrac',
            ('online', 'bc'): 'rebrac_online_hp_sweep/online_rebrac',
            ('online', 'no-bc'): 'rebrac_online_no-bc_hp_sweep/online-no-bc_rebrac',
        },
    ),
}

ALPHAS = ['0.003', '0.01', '0.03', '0.1', '0.3', '1', '3', '10']
DISCOUNT = '0.99'

# Environment (name in the run group) -> its color family, from the smallest to the largest BC coefficient.
ENV_COLORS = {
    'antmaze-large-navigate-task1': ['#8fd3f5', '#257de0', '#0a1f5c'],
    'cube-double-play-task2': ['#ffc857', '#f0601f', '#5e0f0a'],
}


def get_colors():
    """Return the fixed color of each curve as {(env, alpha): color}."""
    colors = {}
    for env, family in ENV_COLORS.items():
        cmap = LinearSegmentedColormap.from_list(env, family)
        for alpha, x in zip(ALPHAS, np.linspace(0, 1, len(ALPHAS))):
            colors[env, alpha] = to_hex(cmap(x))
    return colors


COLORS = get_colors()

# Latin Modern Roman (the modern version of Computer Modern) has separate files for different text sizes (5pt to 17pt), and
# matplotlib may pick any of them (e.g., the wide 6pt one). Keep only the standard 10pt design.
font_manager.fontManager.ttflist = [
    font
    for font in font_manager.fontManager.ttflist
    if font.name != 'Latin Modern Roman' or os.path.basename(font.fname).startswith('lmroman10-')
]

# Same text style as plot_ablations.py, except for the font.
plt.rcParams.update(
    {
        'text.color': 'black',
        'axes.labelcolor': 'black',
        'axes.titlecolor': 'black',
        'axes.edgecolor': 'black',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'xtick.labelcolor': 'black',
        'ytick.labelcolor': 'black',
        'legend.labelcolor': 'black',
        'font.family': 'Latin Modern Roman',
        'font.size': 19,
        'axes.labelsize': 25,
        'legend.fontsize': 22,
        'mathtext.fontset': 'cm',
    }
)


def load_run_group(group_dir, metric):
    """Return (steps, metric values per seed with shape (num_seeds, num_steps), offline_steps) for one run group.

    Runs without evaluations are skipped. If a seed has several runs, the latest one (by folder name, which starts with its
    start time) is used. Seeds are aligned on the steps they share. Returns (None, None, None) if there is no data.
    """
    curves = {}
    offline_steps = None
    for eval_path in sorted(glob.glob(os.path.join(group_dir, '*', 'eval.csv'))):
        run_dir = os.path.dirname(eval_path)
        with open(eval_path, 'r', newline='') as f:
            rows = [r for r in csv.DictReader(f) if r.get(metric) not in (None, '')]
        if not rows:
            continue
        seed = os.path.basename(run_dir).rsplit('_sd', 1)[-1]
        curves[seed] = {int(float(r['step'])): float(r[metric]) for r in rows}
        with open(os.path.join(run_dir, 'flags.json'), 'r') as f:
            offline_steps = json.load(f)['offline_steps']
    if not curves:
        return None, None, None
    steps = sorted(set.intersection(*(set(c) for c in curves.values())))
    return np.array(steps), np.array([[c[s] for s in steps] for c in curves.values()]), offline_steps


def add_heading(fig, spec, text, **kwargs):
    """Add a bold table heading in its own (invisible) axes and return its text."""
    ax = fig.add_subplot(spec)
    ax.axis('off')
    return ax.text(0.5, 0.5, text, ha='center', va='center', fontsize=27, fontweight='bold', transform=ax.transAxes, **kwargs)


def add_separators(fig, cells, headings):
    """Add a vertical and a horizontal line halfway between the cells of the 2x2 table.

    Args:
        fig: Figure.
        cells: Axes of each cell, as {(row, column): list of axes}.
        headings: Heading texts, which the lines also extend along.
    """
    fig.canvas.draw()  # Compute the layout, so that the positions are final.

    def get_bbox(artists):
        # Bounding box in figure coordinates, including tick and axis labels.
        bboxes = [artist.get_tightbbox(fig.canvas.get_renderer()) for artist in artists]
        return Bbox.union(bboxes).transformed(fig.transFigure.inverted())

    left, right = [get_bbox(cells[0, c] + cells[1, c]) for c in range(2)]
    top, bottom = [get_bbox(cells[r, 0] + cells[r, 1]) for r in range(2)]
    table = Bbox.union([left, right, get_bbox(headings)])
    x = (left.x1 + right.x0) / 2
    y = (top.y0 + bottom.y1) / 2
    for xs, ys in [([x, x], [table.y0, table.y1]), ([table.x0, table.x1], [y, y])]:
        line = Line2D(xs, ys, color='black', linewidth=4, transform=fig.transFigure)
        line.set_in_layout(False)
        fig.add_artist(line)


def plot_figure(name):
    algorithm = ALGORITHMS[name]
    num_metrics = len(METRICS)
    # Table layout: a heading row and a heading column, then the cells, with a thin empty column and row between the cells
    # for the lines that separate them. The empty first and last rows are the space below the title and above the legend.
    fig = plt.figure(figsize=(5.9 * len(BUFFERS) * num_metrics + 2.8, 5.0 * len(BC_TERMS) + 3.1), constrained_layout=True)
    grid = fig.add_gridspec(
        6,
        2 + 2 * num_metrics,
        height_ratios=[0.06, 0.13, 1, 0.16, 1, 0.06],
        width_ratios=[0.17] + [1] * num_metrics + [0.2] + [1] * num_metrics,
    )
    first_cols = [1, 2 + num_metrics]
    cell_rows = [2, 4]
    headings = []
    for (_, heading), col in zip(BUFFERS, first_cols):
        headings.append(add_heading(fig, grid[1, col : col + num_metrics], heading))
    for r, (_, heading) in enumerate(BC_TERMS):
        headings.append(add_heading(fig, grid[cell_rows[r], 0], heading, rotation=90))

    metric_axes = {metric: [] for metric, _ in METRICS}
    cells = {}
    for r, (bc_term, _) in enumerate(BC_TERMS):
        for c, ((buffer, _), first_col) in enumerate(zip(BUFFERS, first_cols)):
            group_prefix = os.path.join(FLAGS.sweeps_dir, algorithm['groups'][buffer, bc_term])
            for m, (metric, ylabel) in enumerate(METRICS):
                ax = fig.add_subplot(grid[cell_rows[r], first_col + m])
                metric_axes[metric].append(ax)
                cells.setdefault((r, c), []).append(ax)
                offline_steps = None
                for (env, alpha), color in COLORS.items():
                    group_dir = f'{group_prefix}_{env}_a{alpha}_g{DISCOUNT}'
                    steps, values, group_offline_steps = load_run_group(group_dir, metric)
                    if steps is None:
                        print(f'  [missing] {group_dir}')
                        continue
                    offline_steps = offline_steps or group_offline_steps
                    if len(values) > 1:
                        ax.fill_between(steps, values.min(0), values.max(0), color=color, alpha=0.15, linewidth=0)
                    ax.plot(steps, values.mean(0), color=color, linewidth=2.75)
                    print(
                        f'  {buffer} / {bc_term} / {env} / a{alpha} / {metric}: {len(values)} seed(s), '
                        f'last step {steps[-1]}, final {values.mean(0)[-1]:.3f}'
                    )
                ax.set_ylabel(ylabel, labelpad=6)
                if r == len(BC_TERMS) - 1:
                    ax.set_xlabel('Steps')
                ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(500_000))
                ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'{x / 1e6:g}M' if x else '0'))
                if offline_steps:
                    ax.axvline(offline_steps, color='black', linestyle='--', linewidth=1)
                for side in ('top', 'right'):
                    ax.spines[side].set_visible(False)

    # Use the same axis ranges in all cells, so that they can be compared directly.
    for metric, axes in metric_axes.items():
        ylims = [ax.get_ylim() for ax in axes]
        xlims = [ax.get_xlim() for ax in axes]
        for ax in axes:
            ax.set_xlim(min(lo for lo, _ in xlims), max(hi for _, hi in xlims))
            if metric == 'evaluation/success':
                ax.set_ylim(-0.03, 1.03)
            else:
                ax.set_ylim(min(lo for lo, _ in ylims), max(hi for _, hi in ylims))

    if FLAGS.title:
        fig.suptitle(algorithm['title'], fontsize=36, fontweight='bold')
    if FLAGS.legend:
        # One row per environment: its name, then its curves. The legend is filled column by column.
        handles = [Line2D([], [], linestyle='none') for _ in ENV_COLORS]
        labels = list(ENV_COLORS)
        for alpha in ALPHAS:
            for env in ENV_COLORS:
                handles.append(Line2D([], [], color=COLORS[env, alpha], linewidth=5))
                labels.append(f'{algorithm["alpha_label"]}={alpha}')
        legend = fig.legend(
            handles,
            labels,
            loc='outside lower center',
            ncol=1 + len(ALPHAS),
            frameon=False,
            columnspacing=1.2,
            handlelength=1.3,
            handletextpad=0.5,
        )
        for text in legend.get_texts()[: len(ENV_COLORS)]:
            text.set_family('monospace')

    add_separators(fig, cells, headings)

    out_path = os.path.join(FLAGS.out_dir, f'{name}.{FLAGS.format}')
    # Fit the page to the contents with a small margin, so that the title is not cut off.
    fig.savefig(out_path, dpi=200, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print(f'Saved {out_path}')


def main(_):
    sweeps_dir = os.path.realpath(FLAGS.sweeps_dir)
    out_dir = os.path.realpath(FLAGS.out_dir)
    if os.path.commonpath([sweeps_dir, out_dir]) == sweeps_dir:
        raise ValueError(f'--out_dir ({out_dir}) must be outside --sweeps_dir ({sweeps_dir}) so the data stays untouched.')
    for name in FLAGS.algorithms:
        if name not in ALGORITHMS:
            raise ValueError(f'Unknown algorithm {name} (available: {", ".join(ALGORITHMS)}).')
    os.makedirs(FLAGS.out_dir, exist_ok=True)
    for name in FLAGS.algorithms:
        print(f'Figure "{name}":')
        plot_figure(name)


if __name__ == '__main__':
    app.run(main)
