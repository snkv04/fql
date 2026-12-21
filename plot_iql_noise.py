"""Compare IQL (DDPG+BC) fine-tuning with collection noise std 1 and std 0.2.

Both sets of runs fine-tune online without offline data and without warmup, and differ only in the noise of the actions
collected online: std 1 (the runs of the online hyperparameter sweeps, made before --collection_temperature existed) or
std 0.2 (the controls of the warmup sweep, with --collection_temperature=0.2).

Makes one figure per metric. Its rows are the BC term during fine-tuning (kept or dropped), and its columns are the
environments, each with one plot per BC coefficient run at both noise levels. Each plot has one curve per noise level. If a run group has several seeds,
the curve is their mean and the shaded band spans their min and max. The style is that of plot_bc_and_buffer.py, whose
data loading this script also uses, and whose flags --sweeps_dir, --out_dir, --format, --legend and --title it shares
(--algorithms and --warmups are ignored).

Read-only on the experiment data: it only opens eval.csv and flags.json files for reading, and writes figures to
--out_dir only (which must be outside --sweeps_dir).

Usage:
    python plot_iql_noise.py
    python plot_iql_noise.py --metrics=success,return --nolegend
"""

import os

import matplotlib
import matplotlib.pyplot as plt
from absl import app, flags
from matplotlib.lines import Line2D

import plot_bc_and_buffer as base

FLAGS = flags.FLAGS

flags.DEFINE_list('metrics', ['success'], 'Metrics to plot, one figure each (keys of METRICS).')

# Metric -> (eval.csv column, y axis label, suffix of the figure's name).
METRICS = {
    'success': ('evaluation/success', 'Success rate', ''),
    'return': ('evaluation/episode.return', 'Episode return', '_return'),
}

# BC term during fine-tuning -> its row heading.
BC_TERMS = {
    'bc': 'Keeping BC term\nduring finetuning',
    'no-bc': 'Dropping BC term\nduring finetuning',
}

# Environment (name in the run group) -> (name in the figure, BC coefficients run at both noise levels).
ENVS = {
    'antmaze-large-navigate-task1': ('antmaze-large', ['0.01', '0.03', '0.1']),
    'cube-double-play-task2': ('cube-double', ['0.3', '1', '3']),
}

IQL = base.ALGORITHMS['iql']

# Noise levels: (legend label, color, run group folder under --sweeps_dir for each BC term).
NOISES = [
    (
        'Collection noise std 1',
        '#f0601f',
        lambda bc_term: IQL['groups']['online', bc_term],
    ),
    (
        'Collection noise std 0.2',
        '#257de0',
        lambda bc_term: IQL['warmup_group'].format(bc=bc_term, warmup=0),
    ),
]


def plot_figure(metric_name):
    metric, ylabel, suffix = METRICS[metric_name]
    num_cols = sum(len(alphas) for _, alphas in ENVS.values())
    fig = plt.figure(figsize=(5.4 * num_cols + 1.5, 4.6 * len(BC_TERMS) + 2.6), constrained_layout=True)
    # Table layout: a heading row for the environments' names and a heading column for the BC terms, then the plots, with a
    # thin empty column between the environments and an empty row between the BC terms for the lines that separate them.
    # The empty first and last rows are the space below the title and above the legend.
    width_ratios = [0.12]
    for e, (_, alphas) in enumerate(ENVS.values()):
        width_ratios += ([0.2] if e else []) + [1] * len(alphas)
    grid = fig.add_gridspec(
        6, len(width_ratios), height_ratios=[0.06, 0.1, 1, 0.16, 1, 0.06], width_ratios=width_ratios
    )
    first_rows = [2, 4]
    first_cols = []
    col = 1
    for _, alphas in ENVS.values():
        first_cols.append(col)
        col += len(alphas) + 1
    headings = []
    for (env_name, alphas), first_col in zip(ENVS.values(), first_cols):
        headings.append(base.add_heading(fig, grid[1, first_col : first_col + len(alphas)], env_name))
        headings[-1].set_family('monospace')
    for heading, row in zip(BC_TERMS.values(), first_rows):
        headings.append(base.add_heading(fig, grid[row, 0], heading, rotation=90))

    axes = []
    cells = {}
    for r, bc_term in enumerate(BC_TERMS):
        for e, ((env, (_, alphas)), first_col) in enumerate(zip(ENVS.items(), first_cols)):
            for c, alpha in enumerate(alphas):
                ax = fig.add_subplot(grid[first_rows[r], first_col + c])
                axes.append(ax)
                cells.setdefault((r, e), []).append(ax)
                offline_steps = None
                for label, color, get_group in NOISES:
                    group_dir = os.path.join(FLAGS.sweeps_dir, f'{get_group(bc_term)}_{env}_a{alpha}_g{base.DISCOUNT}')
                    steps, values, group_offline_steps = base.load_run_group(group_dir, metric)
                    if steps is None:
                        print(f'  [missing] {label} / {bc_term} / {env} / a{alpha}')
                        continue
                    offline_steps = offline_steps or group_offline_steps
                    if len(values) > 1:
                        ax.fill_between(steps, values.min(0), values.max(0), color=color, alpha=0.15, linewidth=0)
                    ax.plot(steps, values.mean(0), color=color, linewidth=2.75)
                    print(
                        f'  {label} / {bc_term} / {env} / a{alpha}: {len(values)} seed(s), last step {steps[-1]}, '
                        f'final {values.mean(0)[-1]:.3f}'
                    )
                ax.set_title(f'{IQL["alpha_label"]}={alpha}', fontsize=25, pad=10)
                if first_col == 1 and c == 0:
                    ax.set_ylabel(ylabel, labelpad=6)
                if r == len(BC_TERMS) - 1:
                    ax.set_xlabel('Steps')
                ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1_000_000))
                ax.xaxis.set_major_formatter(
                    matplotlib.ticker.FuncFormatter(lambda x, _: f'{x / 1e6:g}M' if x else '0')
                )
                if offline_steps:
                    ax.axvline(offline_steps, color='black', linestyle='--', linewidth=1)
                for side in ('top', 'right'):
                    ax.spines[side].set_visible(False)

    # Use the same axis ranges in all plots, so that they can be compared directly.
    axes_with_data = [ax for ax in axes if ax.lines] or axes
    xlims = [ax.get_xlim() for ax in axes_with_data]
    ylims = [ax.get_ylim() for ax in axes_with_data]
    for ax in axes:
        ax.set_xlim(min(lo for lo, _ in xlims), max(hi for _, hi in xlims))
        if metric_name == 'success':
            ax.set_ylim(-0.03, 1.03)
        else:
            ax.set_ylim(min(lo for lo, _ in ylims), max(hi for _, hi in ylims))

    if FLAGS.title:
        fig.suptitle(f'{IQL["title"]} \u2014 No Offline Data Retention', fontsize=36, fontweight='bold')
    if FLAGS.legend:
        fig.legend(
            [Line2D([], [], color=color, linewidth=5) for _, color, _ in NOISES],
            [label for label, _, _ in NOISES],
            loc='outside lower center',
            ncol=len(NOISES),
            frameon=False,
            columnspacing=2.5,
            handlelength=1.3,
            handletextpad=0.5,
        )
    base.add_separators(fig, cells, headings, len(ENVS))

    out_path = os.path.join(FLAGS.out_dir, f'iql_noise{suffix}.{FLAGS.format}')
    # Fit the page to the contents with a small margin, so that the title is not cut off.
    fig.savefig(out_path, dpi=200, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print(f'Saved {out_path}')


def main(_):
    sweeps_dir = os.path.realpath(FLAGS.sweeps_dir)
    out_dir = os.path.realpath(FLAGS.out_dir)
    if os.path.commonpath([sweeps_dir, out_dir]) == sweeps_dir:
        raise ValueError(f'--out_dir ({out_dir}) must be outside --sweeps_dir ({sweeps_dir}) so the data stays untouched.')
    for metric_name in FLAGS.metrics:
        if metric_name not in METRICS:
            raise ValueError(f'Unknown metric {metric_name} (available: {", ".join(METRICS)}).')
    os.makedirs(FLAGS.out_dir, exist_ok=True)
    for metric_name in FLAGS.metrics:
        print(f'Figure "{metric_name}":')
        plot_figure(metric_name)


if __name__ == '__main__':
    app.run(main)
