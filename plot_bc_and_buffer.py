"""Plot the online fine-tuning sweeps over the BC coefficient, with and without offline data and the BC term online, and
with different numbers of warmup steps.

Makes one figure per (algorithm, environment) pair, for the algorithms in ALGORITHMS (IQL with DDPG+BC, and ReBRAC) and the
environments in ENV_COLORS. Each figure is a table of cells. The columns
are: offline data retained during fine-tuning, no offline data, and no offline data with each number of warmup steps in
--warmups. The rows are: BC term kept (top) or dropped (bottom) during fine-tuning. Each cell has two panels, success rate
and episode return, with training steps on the x axis and one curve per BC coefficient. Each environment
has its own color family, with darker shades for larger coefficients (and a second family for coefficients above 10), and
the colors are the same in all cells and figures. If a run group has several seeds, the curve is their mean and the shaded
band spans their min and max. The style follows plot_ablations.py, but with the font Computer Modern.

With warmups, the figures are named <algorithm>_<environment>_warmup. Without them (--warmups=), they are named
<algorithm>_<environment>, and have only the first two columns.

Read-only on the experiment data: it only opens eval.csv and flags.json files for reading, and writes figures to
--out_dir only (which must be outside --sweeps_dir).

Usage:
    python plot_bc_and_buffer.py
    python plot_bc_and_buffer.py --warmups=
    python plot_bc_and_buffer.py --algorithms=rebrac --envs=cube-double-play-task2 --nolegend --notitle
"""

import csv
import functools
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
flags.DEFINE_list(
    'envs',
    ['antmaze-large-navigate-task1', 'cube-double-play-task2'],
    'Environments to plot, one figure each (keys of ENV_COLORS).',
)
flags.DEFINE_list(
    'warmups',
    ['5', '10', '20', '40', '80', '160', '320', '640'],
    'Warmup steps (in thousands) with their own column (--warmups= for none).',
)
flags.DEFINE_bool('legend', True, 'Whether to show the legend (--nolegend to remove it).')
flags.DEFINE_bool(
    'title', True, "Whether to show the algorithm's and environment's names as the title (--notitle to remove it)."
)

# Metrics plotted in every cell, left to right (or top to bottom with warmup columns): (eval.csv column, y axis label).
METRICS = [
    ('evaluation/success', 'Success rate'),
    ('evaluation/episode.return', 'Episode return'),
]

# Rows of the table (BC term): (key, heading).
BC_TERMS = [
    ('bc', 'Keeping BC term\nduring finetuning'),
    ('no-bc', 'Dropping BC term\nduring finetuning'),
]

# Algorithm -> title, name of the BC coefficient in the legend, run group folder (under --sweeps_dir) of each cell without
# warmup, and that of the cells of the warmup sweep (which also has a control without warmup, 0k).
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
        warmup_group='iql_ddpgbc_online_{bc}_noise0.2_wu{warmup}k/ddpgbc_online_{bc}_noise0.2_wu{warmup}k_iql',
        # The runs of `groups` collect data with noise 1 instead of 0.2, so they cannot fill in for missing controls.
        control_fallback=False,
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
        warmup_group='rebrac_online_{bc}_wu{warmup}k/online_{bc}_wu{warmup}k_rebrac',
        # The runs of `groups` have the same settings as the controls, so they are used for coefficients without controls.
        control_fallback=True,
    ),
}

ALPHAS = ['0.003', '0.01', '0.03', '0.1', '0.3', '1', '3', '10']
LARGE_ALPHAS = ['30', '100', '300', '1000', '3000', '10000']
DISCOUNT = '0.99'

# Environment (name in the run group) -> its color family, from the smallest to the largest BC coefficient.
ENV_COLORS = {
    'antmaze-large-navigate-task1': ['#8fd3f5', '#257de0', '#0a1f5c'],
    'cube-double-play-task2': ['#ffc857', '#f0601f', '#5e0f0a'],
}
# The same for LARGE_ALPHAS.
LARGE_ALPHA_ENV_COLORS = {
    'cube-double-play-task2': ['#8fe0c0', '#00a37a', '#003d2e'],
}


def get_colors():
    """Return the fixed color of each curve as {(env, alpha): color}."""
    colors = {}
    for env_colors, alphas in [(ENV_COLORS, ALPHAS), (LARGE_ALPHA_ENV_COLORS, LARGE_ALPHAS)]:
        for env, family in env_colors.items():
            cmap = LinearSegmentedColormap.from_list(env, family)
            for alpha, x in zip(alphas, np.linspace(0, 1, len(alphas))):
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


@functools.lru_cache(maxsize=None)
def load_runs(group_dir):
    """Return [(seed, eval.csv rows, offline steps)] of the runs in one run group, sorted by start time.

    Runs without evaluations are skipped.
    """
    runs = []
    for eval_path in sorted(glob.glob(os.path.join(group_dir, '*', 'eval.csv'))):
        run_dir = os.path.dirname(eval_path)
        with open(eval_path, 'r', newline='') as f:
            rows = list(csv.DictReader(f))
        if rows:
            with open(os.path.join(run_dir, 'flags.json'), 'r') as f:
                offline_steps = json.load(f)['offline_steps']
            runs.append((os.path.basename(run_dir).rsplit('_sd', 1)[-1], rows, offline_steps))
    return runs


def load_run_group(group_dir, metric):
    """Return (steps, metric values per seed with shape (num_seeds, num_steps), offline_steps) for one run group.

    Runs without evaluations are skipped. If a seed has several runs, the latest one (by folder name, which starts with its
    start time) is used. Seeds are aligned on the steps they share. Returns (None, None, None) if there is no data.
    """
    curves = {}
    offline_steps = None
    for seed, rows, run_offline_steps in load_runs(group_dir):
        rows = [r for r in rows if r.get(metric) not in (None, '')]
        if rows:
            curves[seed] = {int(float(r['step'])): float(r[metric]) for r in rows}
            offline_steps = run_offline_steps
    if not curves:
        return None, None, None
    steps = sorted(set.intersection(*(set(c) for c in curves.values())))
    return np.array(steps), np.array([[c[s] for s in steps] for c in curves.values()]), offline_steps


def add_heading(fig, spec, text, **kwargs):
    """Add a bold table heading in its own (invisible) axes and return its text."""
    ax = fig.add_subplot(spec)
    ax.axis('off')
    return ax.text(0.5, 0.5, text, ha='center', va='center', fontsize=27, fontweight='bold', transform=ax.transAxes, **kwargs)


def add_separators(fig, cells, headings, num_cols):
    """Add lines halfway between the columns and between the two rows of the table.

    Args:
        fig: Figure.
        cells: Axes of each cell, as {(row, column): list of axes}.
        headings: Heading texts, which the lines also extend along.
        num_cols: Number of columns.
    """
    fig.canvas.draw()  # Compute the layout, so that the positions are final.

    def get_bbox(artists):
        # Bounding box in figure coordinates, including tick and axis labels.
        bboxes = [artist.get_tightbbox(fig.canvas.get_renderer()) for artist in artists]
        return Bbox.union(bboxes).transformed(fig.transFigure.inverted())

    cols = [get_bbox(cells[0, c] + cells[1, c]) for c in range(num_cols)]
    top, bottom = [get_bbox([ax for c in range(num_cols) for ax in cells[r, c]]) for r in range(2)]
    table = Bbox.union([*cols, get_bbox(headings)])
    y = (top.y0 + bottom.y1) / 2
    lines = [([table.x0, table.x1], [y, y])]
    for left, right in zip(cols[:-1], cols[1:]):
        x = (left.x1 + right.x0) / 2
        lines.append(([x, x], [table.y0, table.y1]))
    for xs, ys in lines:
        line = Line2D(xs, ys, color='black', linewidth=4, transform=fig.transFigure)
        line.set_in_layout(False)
        fig.add_artist(line)


def get_columns(algorithm):
    """Return the columns of the table as [(heading, {BC term: run group folders})].

    For each curve, the first of the run group folders with data is used.
    """
    groups = algorithm['groups']
    bc_terms = [bc_term for bc_term, _ in BC_TERMS]
    combined = {bc_term: [groups['combined', bc_term]] for bc_term in bc_terms}
    online = {bc_term: [groups['online', bc_term]] for bc_term in bc_terms}
    if not FLAGS.warmups:
        return [
            ('Retaining offline data during finetuning', combined),
            ('No offline data during finetuning', online),
        ]

    def get_warmup_groups(warmup):
        return {bc_term: [algorithm['warmup_group'].format(bc=bc_term, warmup=warmup)] for bc_term in bc_terms}

    control = get_warmup_groups(0)
    if algorithm['control_fallback']:
        control = {bc_term: control[bc_term] + online[bc_term] for bc_term in bc_terms}
    return [
        ('Retaining offline data,\nno warmup', combined),
        ('No offline data,\nno warmup', control),
        *[(f'No offline data,\n{warmup}k warmup steps', get_warmup_groups(warmup)) for warmup in FLAGS.warmups],
    ]


def add_legend(fig, algorithm, env, plotted):
    """Add the legend for one environment, with one row per color family: its coefficient range, then its curves.

    The row for LARGE_ALPHAS is left out if none of them is in `plotted`, the set of plotted alphas.
    """
    rows = [(f'{algorithm["alpha_label"]}$\leq${ALPHAS[-1]}', env, ALPHAS)]
    if env in LARGE_ALPHA_ENV_COLORS and any(alpha in plotted for alpha in LARGE_ALPHAS):
        rows.append((f'{algorithm["alpha_label"]}$\geq${LARGE_ALPHAS[0]}', env, LARGE_ALPHAS))
    # The legend is filled column by column.
    handles = [Line2D([], [], linestyle='none') for _ in rows]
    labels = [name for name, _, _ in rows]
    for i in range(len(ALPHAS)):
        for _, env, alphas in rows:
            if i < len(alphas):
                handles.append(Line2D([], [], color=COLORS[env, alphas[i]], linewidth=5))
                labels.append(f'{algorithm["alpha_label"]}={alphas[i]}')
            else:
                handles.append(Line2D([], [], linestyle='none'))
                labels.append('')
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
    for text in legend.get_texts()[: len(rows)]:
        text.set_fontweight('bold')


def plot_figure(name, env):
    """Plot the figure of one algorithm (key of ALGORITHMS) in one environment (key of ENV_COLORS)."""
    algorithm = ALGORITHMS[name]
    env_colors = {alpha: color for (color_env, alpha), color in COLORS.items() if color_env == env}
    columns = get_columns(algorithm)
    # The panels of a cell are side by side, or stacked if there are more than two columns (to limit the figure's width).
    stacked = len(columns) > 2
    panel_rows, panel_cols = (len(METRICS), 1) if stacked else (1, len(METRICS))
    # Table layout: a heading row and a heading column, then the cells, with thin empty columns and an empty row between the
    # cells for the lines that separate them. The empty first and last rows are the space below the title and above the
    # legend.
    heading_height = 0.22 if stacked else 0.13  # Two lines or one.
    fig = plt.figure(
        figsize=(
            5.9 * len(columns) * panel_cols + 0.8 * (len(columns) - 1) + 2,
            5.0 * len(BC_TERMS) * panel_rows + 3.1,
        ),
        constrained_layout=True,
    )
    grid = fig.add_gridspec(
        4 + 2 * panel_rows,
        (1 + panel_cols) * len(columns),
        height_ratios=[0.06, heading_height] + [1] * panel_rows + [0.16] + [1] * panel_rows + [0.06],
        width_ratios=[0.17] + [1] * panel_cols + ([0.2] + [1] * panel_cols) * (len(columns) - 1),
    )
    first_cols = [1 + (1 + panel_cols) * c for c in range(len(columns))]
    first_rows = [2, 3 + panel_rows]
    headings = []
    for (heading, _), col in zip(columns, first_cols):
        headings.append(add_heading(fig, grid[1, col : col + panel_cols], heading))
    for (_, heading), row in zip(BC_TERMS, first_rows):
        headings.append(add_heading(fig, grid[row : row + panel_rows, 0], heading, rotation=90))

    metric_axes = {metric: [] for metric, _ in METRICS}
    cells = {}
    plotted = set()
    for r, (bc_term, _) in enumerate(BC_TERMS):
        for c, (heading, groups) in enumerate(columns):
            cell_name = f'{heading} / {bc_term}'.replace('\n', ' ')
            for m, (metric, ylabel) in enumerate(METRICS):
                panel_row, panel_col = (m, 0) if stacked else (0, m)
                ax = fig.add_subplot(grid[first_rows[r] + panel_row, first_cols[c] + panel_col])
                metric_axes[metric].append(ax)
                cells.setdefault((r, c), []).append(ax)
                offline_steps = None
                for alpha, color in env_colors.items():
                    for group in groups[bc_term]:
                        group_dir = os.path.join(FLAGS.sweeps_dir, f'{group}_{env}_a{alpha}_g{DISCOUNT}')
                        steps, values, group_offline_steps = load_run_group(group_dir, metric)
                        if steps is not None:
                            break
                    else:
                        if m == 0:
                            print(f'  [missing] {cell_name} / a{alpha}')
                        continue
                    plotted.add(alpha)
                    offline_steps = offline_steps or group_offline_steps
                    if len(values) > 1:
                        ax.fill_between(steps, values.min(0), values.max(0), color=color, alpha=0.15, linewidth=0)
                    ax.plot(steps, values.mean(0), color=color, linewidth=2.75)
                    print(
                        f'  {cell_name} / a{alpha} / {metric}: {len(values)} seed(s), '
                        f'last step {steps[-1]}, final {values.mean(0)[-1]:.3f}'
                    )
                # With stacked panels, only the first column has y axis labels, since all columns have the same axes.
                if not stacked or c == 0:
                    ax.set_ylabel(ylabel, labelpad=6)
                if r == len(BC_TERMS) - 1 and panel_row == panel_rows - 1:
                    ax.set_xlabel('Steps')
                ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(500_000))
                ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'{x / 1e6:g}M' if x else '0'))
                if offline_steps:
                    ax.axvline(offline_steps, color='black', linestyle='--', linewidth=1)
                for side in ('top', 'right'):
                    ax.spines[side].set_visible(False)

    # Use the same axis ranges in all cells, so that they can be compared directly.
    for metric, axes in metric_axes.items():
        axes_with_data = [ax for ax in axes if ax.lines] or axes
        ylims = [ax.get_ylim() for ax in axes_with_data]
        xlims = [ax.get_xlim() for ax in axes_with_data]
        for ax in axes:
            ax.set_xlim(min(lo for lo, _ in xlims), max(hi for _, hi in xlims))
            if metric == 'evaluation/success':
                ax.set_ylim(-0.03, 1.03)
            else:
                ax.set_ylim(min(lo for lo, _ in ylims), max(hi for _, hi in ylims))

    if FLAGS.title:
        fig.suptitle(f'{algorithm["title"]}: {env}', fontsize=36, fontweight='bold')
    if FLAGS.legend:
        add_legend(fig, algorithm, env, plotted)
    add_separators(fig, cells, headings, len(columns))

    out_path = os.path.join(FLAGS.out_dir, f'{name}_{env}{"_warmup" if FLAGS.warmups else ""}.{FLAGS.format}')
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
    for env in FLAGS.envs:
        if env not in ENV_COLORS:
            raise ValueError(f'Unknown environment {env} (available: {", ".join(ENV_COLORS)}).')
    os.makedirs(FLAGS.out_dir, exist_ok=True)
    for name in FLAGS.algorithms:
        for env in FLAGS.envs:
            print(f'Figure "{name}" / {env}:')
            plot_figure(name, env)


if __name__ == '__main__':
    app.run(main)
