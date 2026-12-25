"""Plot the online fine-tuning sweeps over the BC coefficient, with and without offline data and the BC term online, and
with different numbers of warmup steps.

Makes one figure per (algorithm, environment) pair, for the algorithms in ALGORITHMS (IQL with DDPG+BC, ReBRAC, and TD3 with an optional BC term) and the
environments in ENV_COLORS. Each figure is a table of cells. The columns
are: offline data retained during fine-tuning, no offline data, and no offline data with each number of warmup steps in
--warmups. The rows are: BC term kept (top) or dropped (bottom) during fine-tuning. Each cell has two panels, success rate
and episode return, with training steps on the x axis and one curve per BC coefficient. Each environment
has its own color family, with darker shades for larger coefficients (and a second family for coefficients above 10), and
the colors are the same in all cells and figures. If a run group has several seeds, the curve is their mean and the shaded
band spans their min and max. The style follows plot_ablations.py, but with the font Computer Modern.

With warmups, the figures are named <algorithm>_<environment>_warmup. Without them (--warmups=), they are named
<algorithm>_<environment>, and have only the first two columns.

With --details=best_per_warmup, each figure instead has one curve per column of the table (each warmup, no warmup,
and retaining offline data), for the BC coefficient with the highest success AUC during online fine-tuning in that
column. The candidates of each column are its coefficients whose runs have finished, and ties are broken by the episode
return AUC. The rows are the BC terms, and the columns the metrics. These figures are named
<algorithm>_<environment>_best.

With --details=warmup_noise, each figure is the table of the warmup noise sweep (utils/warmup_noise_sweep.py): one column per number
of warmup steps, all without offline data, with one curve per noise setting (noise throughout, only after warmup, or none)
at a fixed BC coefficient. --warmups is ignored. These figures are named <algorithm>_<environment>_warmup_noise.
With --noise_std=0.1, the noise has that std instead of 0.2, and the names end in _warmup_noise_std0.1. With
--noise_std=0.1,0.2, there are curves for both stds, and the names end in _warmup_noise_std0.1-0.2.

Read-only on the experiment data: it only opens eval.csv and flags.json files for reading, and writes figures to
--out_dir only (which must be outside --sweeps_dir).

Usage:
    python plot_bc_and_buffer.py
    python plot_bc_and_buffer.py --warmups=
    python plot_bc_and_buffer.py --algorithms=rebrac --envs=cube-double-play-task2 --nolegend --notitle
    python plot_bc_and_buffer.py --details=best_per_warmup
    python plot_bc_and_buffer.py --details=warmup_noise --algorithms=iql,td3
    python plot_bc_and_buffer.py --details=warmup_noise --algorithms=iql,td3 --noise_std=0.1,0.2
"""

import csv
import dataclasses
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

from utils import warmup_noise_sweep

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
flags.DEFINE_enum(
    'details',
    'full',
    ['full', 'best_per_warmup', 'warmup_noise'],
    'full: one curve per BC coefficient in each column of the table. best_per_warmup: one curve per column, for its BC '
    'coefficient with the highest online success AUC. warmup_noise: one curve per collection noise setting in each column.',
)
flags.DEFINE_list(
    'noise_std',
    [warmup_noise_sweep.DEFAULT_NOISE_STD],
    'Std(s) of the collection noise in the --details=warmup_noise figures, each with its own curves (from '
    'NOISE_STDS in utils/warmup_noise_sweep.py).',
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
SUCCESS, RETURN = (metric for metric, _ in METRICS)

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
    'td3': dict(
        title='TD3 (+BC)',
        alpha_label=r'$\alpha$',
        groups={
            ('combined', 'bc'): 'td3_combined_hp_sweep/combined_td3',
            ('combined', 'no-bc'): 'td3_combined_no-bc_hp_sweep/combined-no-bc_td3',
            ('online', 'bc'): 'td3_online_hp_sweep/online_td3',
            ('online', 'no-bc'): 'td3_online_no-bc_hp_sweep/online-no-bc_td3',
        },
        warmup_group='td3_online_{bc}_wu{warmup}k/online_{bc}_wu{warmup}k_td3',
        control_fallback=True,
    ),
}

ALPHAS = ['0.003', '0.01', '0.03', '0.1', '0.3', '1', '3', '10']
LARGE_ALPHAS = ['30', '100', '300', '1000', '3000', '10000']
DISCOUNT = '0.99'

# Noise setting of utils/warmup_noise_sweep.py -> (legend label, color).
NOISE_STYLES = {
    'all': ('Noise throughout', '#0072b2'),
    'online': ('No noise during warmup, noise after', '#e69f00'),
    'none': ('No noise', '#009e73'),
}
# Colors of the smaller noise stds in figures with several stds (the largest one has the colors of NOISE_STYLES).
LIGHT_NOISE_COLORS = {'all': '#7cc4ee', 'online': '#f7d08a'}

# Environment (name in the run group) -> its color family, from the smallest to the largest BC coefficient.
ENV_COLORS = {
    'antmaze-large-navigate-task1': ['#8fd3f5', '#257de0', '#0a1f5c'],
    'cube-double-play-task2': ['#ffc857', '#f0601f', '#5e0f0a'],
}
# The same for LARGE_ALPHAS.
LARGE_ALPHA_ENV_COLORS = {
    'antmaze-large-navigate-task1': ['#d4b8f0', '#8a3fd1', '#2e0a52'],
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


@dataclasses.dataclass(frozen=True)
class Curve:
    """One metric of one run group: its eval steps, values per seed, and the schedule of its runs."""

    steps: np.ndarray  # Eval steps shared by all seeds, shape (num_steps,).
    values: np.ndarray  # Metric values per seed, shape (num_seeds, num_steps).
    offline_steps: int
    total_steps: int  # Offline plus online steps.
    eval_interval: int

    @property
    def mean(self):
        return self.values.mean(0)

    @property
    def finished(self):
        """Whether every seed reached the last evaluation of the schedule."""
        return self.steps[-1] + max(self.eval_interval, 1) > self.total_steps

    def online_auc(self):
        """Return the normalized area under the mean curve during online fine-tuning (its average over that phase).

        Uses the trapezoidal rule over the evaluations from the start of fine-tuning on, divided by the length of that
        window. Returns None if there are fewer than two such evaluations.
        """
        online = self.steps >= self.offline_steps
        steps, mean = self.steps[online], self.mean[online]
        if len(steps) < 2:
            return None
        return float(np.trapz(mean, steps) / (steps[-1] - steps[0]))


@dataclasses.dataclass(frozen=True)
class Column:
    """A setting of the sweep: a column of the full table, and a curve of the best_per_warmup figure."""

    heading: str  # Column heading of the full table.
    label: str  # Name in the best_per_warmup legend.
    groups: dict  # BC term -> run group folders; for each curve, the first one with data is used.
    warmup: int | None = None  # Warmup steps in thousands, or None if offline data is retained.


@functools.lru_cache(maxsize=None)
def load_runs(group_dir):
    """Return [(seed, eval.csv rows, flags.json contents)] of the runs in one run group, sorted by start time.

    Runs without evaluations are skipped.
    """
    runs = []
    for eval_path in sorted(glob.glob(os.path.join(group_dir, '*', 'eval.csv'))):
        run_dir = os.path.dirname(eval_path)
        with open(eval_path, 'r', newline='') as f:
            rows = list(csv.DictReader(f))
        if rows:
            with open(os.path.join(run_dir, 'flags.json'), 'r') as f:
                run_flags = json.load(f)
            runs.append((os.path.basename(run_dir).rsplit('_sd', 1)[-1], rows, run_flags))
    return runs


def load_run_group(group_dir, metric):
    """Return the Curve of one metric in one run group, or None if there is no data.

    Runs without evaluations are skipped. If a seed has several runs, the latest one (by folder name, which starts with its
    start time) is used. Seeds are aligned on the steps they share.
    """
    curves = {}
    run_flags = None
    for seed, rows, flags_json in load_runs(group_dir):
        rows = [r for r in rows if r.get(metric) not in (None, '')]
        if rows:
            curves[seed] = {int(float(r['step'])): float(r[metric]) for r in rows}
            run_flags = flags_json
    if not curves:
        return None
    steps = sorted(set.intersection(*(set(c) for c in curves.values())))
    return Curve(
        steps=np.array(steps),
        values=np.array([[c[s] for s in steps] for c in curves.values()]),
        offline_steps=run_flags['offline_steps'],
        total_steps=run_flags['offline_steps'] + run_flags['online_steps'],
        eval_interval=run_flags['eval_interval'],
    )


def load_curve(groups, env, alpha, metric):
    """Return the Curve of the first of the run group folders `groups` with data for (env, alpha, metric), or None."""
    for group in groups:
        curve = load_run_group(os.path.join(FLAGS.sweeps_dir, f'{group}_{env}_a{alpha}_g{DISCOUNT}'), metric)
        if curve is not None:
            return curve
    return None


def get_env_alphas(env):
    """Return the BC coefficients with a color in the environment, from the smallest to the largest."""
    return [alpha for color_env, alpha in COLORS if color_env == env]


def get_columns(algorithm):
    """Return the settings of the sweep (columns of the full table) as a list of Column."""
    groups = algorithm['groups']
    bc_terms = [bc_term for bc_term, _ in BC_TERMS]
    combined = {bc_term: [groups['combined', bc_term]] for bc_term in bc_terms}
    online = {bc_term: [groups['online', bc_term]] for bc_term in bc_terms}
    if not FLAGS.warmups:
        return [
            Column('Retaining offline data during finetuning', 'Retaining offline data', combined),
            Column('No offline data during finetuning', 'No offline data', online, warmup=0),
        ]

    def get_warmup_groups(warmup):
        return {bc_term: [algorithm['warmup_group'].format(bc=bc_term, warmup=warmup)] for bc_term in bc_terms}

    control = get_warmup_groups(0)
    if algorithm['control_fallback']:
        control = {bc_term: control[bc_term] + online[bc_term] for bc_term in bc_terms}
    return [
        Column('Retaining offline data,\nno warmup', 'Retaining offline data', combined),
        Column('No offline data,\nno warmup', 'No warmup', control, warmup=0),
        *[
            Column(
                f'No offline data,\n{warmup}k warmup steps', f'{warmup}k warmup', get_warmup_groups(warmup), int(warmup)
            )
            for warmup in FLAGS.warmups
        ],
    ]


def select_best_alphas(columns, env, bc_term):
    """Select the BC coefficient with the highest online success AUC in each column, for one environment and BC term.

    Each column picks from its own candidates: the coefficients whose runs in that column have finished (so columns may
    have different candidates). Ties are broken by the online episode return AUC.

    Returns:
        A list with, for each column, None if no candidate is left, or a dict with the selected `alpha`, its `curves`
        ({metric: Curve}), and its `auc` ({metric: online AUC}).
    """
    print(f'  {bc_term}:')
    selections = []
    for column in columns:
        candidates = {}
        for alpha in get_env_alphas(env):
            alpha_curves = {metric: load_curve(column.groups[bc_term], env, alpha, metric) for metric, _ in METRICS}
            if any(curve is None for curve in alpha_curves.values()):
                continue  # Not run (or no evaluations yet).
            if not all(curve.finished for curve in alpha_curves.values()):
                print(f'    [unfinished] {column.label} / a{alpha}: skipped')
                continue
            candidates[alpha] = alpha_curves
        if not candidates:
            print(f'    [missing] {column.label}: no finished run')
            selections.append(None)
            continue
        scores = {
            alpha: {metric: curve.online_auc() for metric, curve in alpha_curves.items()}
            for alpha, alpha_curves in candidates.items()
        }
        best = max(scores, key=lambda alpha: tuple(scores[alpha][metric] for metric, _ in METRICS))
        selections.append(dict(alpha=best, curves=candidates[best], auc=scores[best]))
        print(
            f'    {column.label}: a{best} (success AUC {scores[best][SUCCESS]:.3f}, '
            f'return AUC {scores[best][RETURN]:.1f}; out of {", ".join(candidates)})'
        )
    return selections


def plot_curve(ax, curve, **kwargs):
    """Plot the mean of a curve, with a band from the min to the max over seeds if there are several."""
    if len(curve.values) > 1:
        ax.fill_between(
            curve.steps, curve.values.min(0), curve.values.max(0), color=kwargs['color'], alpha=0.15, linewidth=0
        )
    ax.plot(curve.steps, curve.mean, linewidth=2.75, **kwargs)


def style_axis(ax, offline_steps, ylabel=None, xlabel=None):
    """Format the x axis in millions of steps, mark the end of offline training, and remove the top and right spines."""
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=6)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(500_000))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'{x / 1e6:g}M' if x else '0'))
    if offline_steps:
        ax.axvline(offline_steps, color='black', linestyle='--', linewidth=1)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def share_limits(metric_axes):
    """Use the same axis ranges in all panels of each metric, so that they can be compared directly.

    Args:
        metric_axes: {metric: list of axes}.
    """
    for metric, axes in metric_axes.items():
        axes_with_data = [ax for ax in axes if ax.lines] or axes
        ylims = [ax.get_ylim() for ax in axes_with_data]
        xlims = [ax.get_xlim() for ax in axes_with_data]
        for ax in axes:
            ax.set_xlim(min(lo for lo, _ in xlims), max(hi for _, hi in xlims))
            if metric == SUCCESS:
                ax.set_ylim(-0.03, 1.03)
            else:
                ax.set_ylim(min(lo for lo, _ in ylims), max(hi for _, hi in ylims))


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


def add_full_legend(fig, algorithm, env, plotted):
    """Add the legend of the full table for one environment, with one row per color family: its coefficient range,
    then its curves.

    Only the alphas in `plotted`, the set of plotted alphas, are listed, and a row with none of them is left out.
    """
    rows = [(f'{algorithm["alpha_label"]}$\\leq${ALPHAS[-1]}', env, ALPHAS)]
    if env in LARGE_ALPHA_ENV_COLORS:
        rows.append((f'{algorithm["alpha_label"]}$\\geq${LARGE_ALPHAS[0]}', env, LARGE_ALPHAS))
    rows = [(name, env, [alpha for alpha in alphas if alpha in plotted]) for name, env, alphas in rows]
    rows = [row for row in rows if row[2]]
    num_columns = max((len(alphas) for _, _, alphas in rows), default=0)
    # The legend is filled column by column.
    handles = [Line2D([], [], linestyle='none') for _ in rows]
    labels = [name for name, _, _ in rows]
    for i in range(num_columns):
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
        ncol=1 + num_columns,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.3,
        handletextpad=0.5,
    )
    for text in legend.get_texts()[: len(rows)]:
        text.set_fontweight('bold')


def finish_figure(fig, algorithm, env, filename):
    """Add the title (unless --notitle) and save the figure to --out_dir as `filename`, in the format of --format."""
    if FLAGS.title:
        fig.suptitle(f'{algorithm["title"]}: {env}', fontsize=36, fontweight='bold')
    out_path = os.path.join(FLAGS.out_dir, f'{filename}.{FLAGS.format}')
    # Fit the page to the contents with a small margin, so that the title is not cut off.
    fig.savefig(out_path, dpi=200, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print(f'Saved {out_path}')


def plot_table(algorithm, env, columns, get_curves, add_legend, filename):
    """Plot a table with the BC terms as rows and `columns` as columns, and save it as `filename`.

    Args:
        algorithm: Value of ALGORITHMS.
        env: Environment (key of ENV_COLORS).
        columns: List of Column.
        get_curves: Function of (column, BC term, metric) that returns the curves of a panel as a list of
            (key, name, Curve or None if there is no data, plot() keyword arguments).
        add_legend: Function of (figure, set of the plotted keys) that adds the legend.
        filename: Name of the figure's file, without extension.
    """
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
    for column, col in zip(columns, first_cols):
        headings.append(add_heading(fig, grid[1, col : col + panel_cols], column.heading))
    for (_, heading), row in zip(BC_TERMS, first_rows):
        headings.append(add_heading(fig, grid[row : row + panel_rows, 0], heading, rotation=90))

    metric_axes = {metric: [] for metric, _ in METRICS}
    cells = {}
    plotted = set()
    for r, (bc_term, _) in enumerate(BC_TERMS):
        for c, column in enumerate(columns):
            cell_name = f'{column.heading} / {bc_term}'.replace('\n', ' ')
            for m, (metric, ylabel) in enumerate(METRICS):
                panel_row, panel_col = (m, 0) if stacked else (0, m)
                ax = fig.add_subplot(grid[first_rows[r] + panel_row, first_cols[c] + panel_col])
                metric_axes[metric].append(ax)
                cells.setdefault((r, c), []).append(ax)
                offline_steps = None
                for key, curve_name, curve, style in get_curves(column, bc_term, metric):
                    if curve is None:
                        if m == 0:
                            print(f'  [missing] {cell_name} / {curve_name}')
                        continue
                    plotted.add(key)
                    offline_steps = offline_steps or curve.offline_steps
                    plot_curve(ax, curve, **style)
                    print(
                        f'  {cell_name} / {curve_name} / {metric}: {len(curve.values)} seed(s), '
                        f'last step {curve.steps[-1]}, final {curve.mean[-1]:.3f}'
                    )
                # With stacked panels, only the first column has y axis labels, since all columns have the same axes.
                style_axis(
                    ax,
                    offline_steps,
                    ylabel=ylabel if not stacked or c == 0 else None,
                    xlabel='Steps' if r == len(BC_TERMS) - 1 and panel_row == panel_rows - 1 else None,
                )

    share_limits(metric_axes)
    if FLAGS.legend:
        add_legend(fig, plotted)
    add_separators(fig, cells, headings, len(columns))
    finish_figure(fig, algorithm, env, filename)


def plot_full_figure(name, env):
    """Plot the full table of one algorithm (key of ALGORITHMS) in one environment (key of ENV_COLORS)."""
    algorithm = ALGORITHMS[name]

    def get_curves(column, bc_term, metric):
        return [
            (
                alpha,
                f'a{alpha}',
                load_curve(column.groups[bc_term], env, alpha, metric),
                dict(color=COLORS[env, alpha]),
            )
            for alpha in get_env_alphas(env)
        ]

    plot_table(
        algorithm,
        env,
        get_columns(algorithm),
        get_curves,
        lambda fig, plotted: add_full_legend(fig, algorithm, env, plotted),
        f'{name}_{env}{"_warmup" if FLAGS.warmups else ""}',
    )


def plot_warmup_noise_figure(name, env):
    """Plot the table of the warmup noise sweep of one algorithm in one environment (keys of
    warmup_noise_sweep.CONFIGS)."""
    if (name, env) not in warmup_noise_sweep.CONFIGS:
        raise ValueError(f'The warmup noise sweep has no runs of {name} in {env}.')
    alpha = warmup_noise_sweep.CONFIGS[name, env]['alpha']
    # The groups depend on the noise setting too, so get_curves looks them up instead of using Column.groups.
    columns = [
        Column(f'{warmup}k warmup steps' if warmup else 'No warmup', f'{warmup}k warmup', {}, warmup)
        for warmup in warmup_noise_sweep.WARMUPS
    ]

    stds = sorted(set(FLAGS.noise_std), key=float)
    is_default_std = stds == [warmup_noise_sweep.DEFAULT_NOISE_STD]
    # (noise setting, std) -> (legend label, color), from the largest to the smallest std of each setting.
    styles = {}
    for noise, (label, color) in NOISE_STYLES.items():
        if noise == 'none':
            styles[noise, stds[-1]] = (label, color)  # The same runs for all stds.
            continue
        for std in reversed(stds):
            std_label = label if is_default_std else f'{label} (std {std})'
            styles[noise, std] = (std_label, color if std == stds[-1] else LIGHT_NOISE_COLORS[noise])

    def get_curves(column, bc_term, metric):
        curves = []
        for (noise, std), (label, color) in styles.items():
            group = warmup_noise_sweep.get_group(name, bc_term, noise, column.warmup, std)
            style = dict(color=color)
            if column.warmup == 0 and noise == 'online':
                style['linestyle'] = (0, (3, 3))  # The same runs as with noise throughout, so keep both visible.
            curves.append(((noise, std), label, load_curve([group], env, alpha, metric), style))
        return curves

    def add_legend(fig, plotted):
        plotted_styles = [style for key, style in styles.items() if key in plotted]
        fig.legend(
            [Line2D([], [], color=color, linewidth=5) for _, color in plotted_styles],
            [label for label, _ in plotted_styles],
            loc='outside lower center',
            ncol=max(len(plotted_styles), 1),
            frameon=False,
        )

    std_suffix = '' if is_default_std else f'_std{"-".join(stds)}'
    plot_table(ALGORITHMS[name], env, columns, get_curves, add_legend, f'{name}_{env}_warmup_noise{std_suffix}')


def get_column_styles(columns, env):
    """Return the line style of each column in the best_per_warmup figure, as a list of plot() keyword arguments.

    The warmups (including no warmup) are shades of the environment's color family, from light (fewest steps) to dark
    (most steps). Retaining offline data is a dashed gray line.
    """
    warmups = sorted(column.warmup for column in columns if column.warmup is not None)
    cmap = LinearSegmentedColormap.from_list(env, ENV_COLORS[env])
    shades = {warmup: to_hex(cmap(x)) for warmup, x in zip(warmups, np.linspace(0, 1, len(warmups)))}
    return [
        dict(color='#6b6b6b', linestyle='--') if column.warmup is None else dict(color=shades[column.warmup])
        for column in columns
    ]


def plot_best_figure(name, env):
    """Plot, for one algorithm (key of ALGORITHMS) in one environment (key of ENV_COLORS), the best BC coefficient of
    each column of the full table (by online success AUC; see select_best_alphas) as one curve.

    The rows are the BC terms and the columns the metrics. Each row has its own legend, with the selected coefficients.
    """
    algorithm = ALGORITHMS[name]
    columns = get_columns(algorithm)
    styles = get_column_styles(columns, env)
    fig = plt.figure(figsize=(6.5 * len(METRICS) + 7.5, 5.0 * len(BC_TERMS) + 1.5), constrained_layout=True)
    grid = fig.add_gridspec(len(BC_TERMS), 1 + len(METRICS), width_ratios=[0.12] + [1] * len(METRICS))

    metric_axes = {metric: [] for metric, _ in METRICS}
    for r, (bc_term, heading) in enumerate(BC_TERMS):
        add_heading(fig, grid[r, 0], heading, rotation=90)
        selections = select_best_alphas(columns, env, bc_term)
        for m, (metric, ylabel) in enumerate(METRICS):
            ax = fig.add_subplot(grid[r, 1 + m])
            metric_axes[metric].append(ax)
            offline_steps = None
            for column, style, selection in zip(columns, styles, selections):
                if selection is None:
                    continue
                curve = selection['curves'][metric]
                offline_steps = offline_steps or curve.offline_steps
                label = f'{column.label} ({algorithm["alpha_label"]}={selection["alpha"]})'
                plot_curve(ax, curve, label=label, **style)
            style_axis(ax, offline_steps, ylabel=ylabel, xlabel='Steps' if r == len(BC_TERMS) - 1 else None)
            if FLAGS.legend and m == len(METRICS) - 1 and ax.lines:
                ax.legend(loc='center left', bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=17, handlelength=1.6)

    share_limits(metric_axes)
    finish_figure(fig, algorithm, env, f'{name}_{env}_best')


PLOTTERS = {
    'full': plot_full_figure,
    'best_per_warmup': plot_best_figure,
    'warmup_noise': plot_warmup_noise_figure,
}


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
    if not FLAGS.noise_std or not set(FLAGS.noise_std) <= set(warmup_noise_sweep.NOISE_STDS):
        raise ValueError(f'--noise_std must be among {", ".join(warmup_noise_sweep.NOISE_STDS)}.')
    os.makedirs(FLAGS.out_dir, exist_ok=True)
    for name in FLAGS.algorithms:
        for env in FLAGS.envs:
            print(f'Figure "{name}" / {env} ({FLAGS.details}):')
            PLOTTERS[FLAGS.details](name, env)


if __name__ == '__main__':
    app.run(main)
