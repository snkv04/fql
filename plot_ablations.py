"""Plot evaluation success rate and episode return over training for the freeze-and-buffer sweep ablations.

Makes four figures: the planning ablation (default planner vs. no planning vs. no rollouts) and the freezing
ablation (default planner vs. each frozen subset of networks), each with the combined fine-tuning buffer (offline
dataset + online data) and with online data only. The online-only figures also show the combined buffer's default
planner as a grey dashed reference curve. Each row of environments in ENV_ROWS becomes two rows of panels: success
rate above and episode return below, one panel per environment (side by side), with training steps on the x axis and
one curve per sweep arm. If an arm has several seeds, the curve is their mean and the shaded band spans their min and
max. The last panel of each row averages the environment's tasks: each seed's curve is its mean over the tasks (at the
evaluation steps that all tasks share), and the curve and band are then taken over seeds as in the other panels.

Read-only on the experiment data: it only opens eval.csv and flags.json files for reading, and writes figures to
--out_dir only (which must be outside --sweep_dir).

Usage:
    python plot_ablations.py
    python plot_ablations.py --out_dir=figures/ablations --format=pdf
"""

import csv
import glob
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from absl import app, flags

FLAGS = flags.FLAGS

flags.DEFINE_string(
    'sweep_dir', 'exp/fql/sweeps/freeze_and_buffer_sweep', 'Sweep directory with one folder per run group.'
)
flags.DEFINE_string('run_group_prefix', 'freeze-buffer', 'Prefix of the run group folders.')
flags.DEFINE_string('out_dir', 'figures/ablations', 'Directory to write the figures to (outside --sweep_dir).')
flags.DEFINE_string('format', 'pdf', 'Figure file format (png, pdf, svg).')

# Metrics plotted for every row of environments, top to bottom: (eval.csv column, y axis label).
METRICS = [
    ('evaluation/success', 'Success rate'),
    ('evaluation/episode.return', 'Episode return'),
]

# One row of panels per list: (env name in the run group, panel title). Shorter rows are centered. For an
# (alpha, discount) pair that is not the environment's pair in UNSUFFIXED_HPARAMS of submit_freeze_and_buffer_sweep.py
# (as of commit 842131b), the name includes the pair, e.g. ('cube-double-play-task1_a1000_g0.99', '... (alpha=1000)'), and for online steps other
# than BASE_ONLINE_STEPS (1M) it ends with them, e.g. ('cube-triple-play-task2_a300_g0.99_3mon', '... (3M online)').
# A panel whose env name is a tuple of env names averages them (see load_task_average).
def env_row(env_prefix, suffix):
    """Return a row with the panels of the environment's 5 tasks and a last panel with their average."""
    tasks = [(f'{env_prefix}-task{t}{suffix}', f'{env_prefix}-task{t}') for t in range(1, 6)]
    return tasks + [(tuple(env for env, _ in tasks), f'{env_prefix}-all_tasks')]


ENV_ROWS = [
    env_row('cube-double-play', '_a1000_g0.995'),
    env_row('antmaze-large-navigate', '_a10_g0.995'),
]

# Fixed categorical order (validated palette): slot 1 is always the default planner.
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']

# Curves of each ablation: (label, arm suffix after the buffer name). Colors follow list order, so a condition has the
# same color in the combined and online-only figures, and the default planner (listed first) is always slot 1.
ABLATIONS = {
    'planning': [
        ('Default planner (H=10, N=32)', ''),
        ('No planning (H=0, N=1)', '_no-plan'),
        ('No rollouts (H=0, N=32)', '_no-rollout'),
    ],
    'freezing': [
        ('Nothing frozen', ''),
        ('Frozen BC prior', '_frz-bc'),
        ('Frozen actor', '_frz-actor'),
        ('Frozen critic', '_frz-critic'),
        ('Frozen dynamics', '_frz-dyn'),
        ('Frozen BC prior + dynamics', '_frz-bc-dyn'),
    ],
}
# Reference curve of the online-only figures: the combined buffer's default planner (grey and dashed, without a band).
REFERENCE = ('Default planner, offline + online data', 'combined', dict(color='#666666', linestyle=(0, (6, 3))))

# Figure name -> curves: (label, sweep arm, plot style).
FIGURES = {
    f'{buffer}_{ablation}': [
        (label, f'{buffer}{suffix}', dict(color=COLORS[i], linestyle='-')) for i, (label, suffix) in enumerate(curves)
    ]
    + ([REFERENCE] if buffer == 'online' else [])
    for buffer in ['combined', 'online']
    for ablation, curves in ABLATIONS.items()
}

# All text, axis lines, ticks, and the offline/online divider in black.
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
        # Base size for ticks, axis labels, and the legend (matplotlib's default is 10).
        # Panel titles stay monospace.
        'font.family': 'Montserrat',
        'font.size': 19,
        'axes.labelsize': 25,
        'legend.fontsize': 25,
    }
)


def load_seed_curves(env, arm, metric):
    """Return ({seed: {step: metric value}}, offline_steps) for one run group.

    Runs without an eval.csv (crashed or requeued jobs) are skipped. Run folders end with _sd<seed> (see get_exp_name in
    utils/log_utils.py). If a seed has several runs, the latest one (by folder name, which starts with its start time)
    is used.
    """
    group_dir = os.path.join(FLAGS.sweep_dir, f'{FLAGS.run_group_prefix}_{env}_{arm}')
    curves = {}
    offline_steps = None
    for eval_path in sorted(glob.glob(os.path.join(group_dir, '*', 'eval.csv'))):
        with open(eval_path, 'r', newline='') as f:
            rows = [r for r in csv.DictReader(f) if r.get(metric) not in (None, '')]
        if not rows:
            continue
        seed = os.path.basename(os.path.dirname(eval_path)).rsplit('_sd', 1)[-1]
        curves[seed] = {int(float(r['step'])): float(r[metric]) for r in rows}
        flags_path = os.path.join(os.path.dirname(eval_path), 'flags.json')
        if offline_steps is None and os.path.exists(flags_path):
            with open(flags_path, 'r') as f:
                offline_steps = json.load(f).get('offline_steps')
    return curves, offline_steps


def stack_curves(curves):
    """Return (steps, values with shape (num_curves, num_steps)) of curves ({step: value}), on the steps they share."""
    steps = sorted(set.intersection(*(set(c) for c in curves)))
    return np.array(steps), np.array([[c[s] for s in steps] for c in curves])


def load_arm(env, arm, metric):
    """Return (steps, metric values per seed with shape (num_seeds, num_steps), offline_steps) for one run group.

    Seeds are aligned on the steps they share. Returns (None, None, offline_steps) if the run group has no data.
    """
    curves, offline_steps = load_seed_curves(env, arm, metric)
    if not curves:
        return None, None, offline_steps
    return (*stack_curves(list(curves.values())), offline_steps)


def load_task_average(envs, arm, metric):
    """Return (steps, metric values per seed with shape (num_seeds, num_steps), offline_steps), where each seed's values
    are its mean over the run groups of the tasks `envs`.

    Only the seeds that every task has are used, at the evaluation steps that all of their runs share (so the average
    stops at the slowest run). Returns (None, None, offline_steps) if no seed has data for every task.
    """
    task_curves = []
    offline_steps = None
    for env in envs:
        curves, env_offline_steps = load_seed_curves(env, arm, metric)
        task_curves.append(curves)
        offline_steps = offline_steps or env_offline_steps
    seeds = sorted(set.intersection(*(set(curves) for curves in task_curves)))
    if not seeds:
        return None, None, offline_steps
    steps, _ = stack_curves([curves[seed] for curves in task_curves for seed in seeds])
    values = np.array([np.mean([[curves[seed][s] for s in steps] for curves in task_curves], axis=0) for seed in seeds])
    return steps, values, offline_steps


def plot_figure(name, curves):
    # Each panel spans 2 columns of a grid that is 2x the widest row, so a shorter row can be centered.
    # Each row of ENV_ROWS becomes len(METRICS) rows of panels (success rate above, episode return below). The
    # environment title goes on the top panel of each environment, and the x axis label on the bottom one.
    num_cols = max(len(row) for row in ENV_ROWS)
    num_rows = len(ENV_ROWS) * len(METRICS)
    fig = plt.figure(figsize=(5.9 * num_cols, 4.6 * num_rows), constrained_layout=True)
    grid = fig.add_gridspec(num_rows, 2 * num_cols)
    panels = []
    for r, row in enumerate(ENV_ROWS):
        offset = num_cols - len(row)
        for m, (metric, ylabel) in enumerate(METRICS):
            for c, env_and_title in enumerate(row):
                ax = fig.add_subplot(grid[r * len(METRICS) + m, offset + 2 * c : offset + 2 * c + 2])
                if c == 0:
                    ax.set_ylabel(ylabel, labelpad=10)
                panels.append((ax, env_and_title, metric, m == 0, m == len(METRICS) - 1))
    handles = {}
    for ax, (env, title), metric, is_top, is_bottom in panels:
        offline_steps = None
        for label, arm, style in curves:
            if isinstance(env, tuple):
                steps, values, arm_offline_steps = load_task_average(env, arm, metric)
            else:
                steps, values, arm_offline_steps = load_arm(env, arm, metric)
            if steps is None:
                print(f'  [missing] {title} / {arm} / {metric}: no eval.csv found (for some seed of every task)')
                continue
            offline_steps = offline_steps or arm_offline_steps
            is_reference = (label, arm, style) == REFERENCE
            if len(values) > 1 and not is_reference:
                ax.fill_between(steps, values.min(0), values.max(0), color=style['color'], alpha=0.15, linewidth=0)
            # The reference curve is thinner and drawn below the others.
            line_kwargs = dict(linewidth=2.25, zorder=1.9) if is_reference else dict(linewidth=2.75, zorder=2)
            (line,) = ax.plot(steps, values.mean(0), label=label, **line_kwargs, **style)
            handles[label] = line
            print(
                f'  {title} / {arm} / {metric}: {len(values)} seed(s), {len(steps)} evals, '
                f'final {values.mean(0)[-1]:.3f}'
            )
        if is_top:
            # Titles longer than the per-task ones (e.g. antmaze-large-navigate-all_tasks) are shrunk to fit the panel.
            ax.set_title(title, fontsize=19.5 * min(1, 28 / len(title)), pad=12, family='monospace')
        if metric == 'evaluation/success':
            ax.set_ylim(-0.03, 1.03)
        if is_bottom:
            ax.set_xlabel('Steps')
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(500_000))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'{x / 1e6:g}M' if x else '0'))
        if offline_steps:
            ax.axvline(offline_steps, color='black', linestyle='--', linewidth=1)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    labels = [label for label, _, _ in curves if label in handles]
    fig.legend(
        [handles[l] for l in labels],
        labels,
        loc='outside lower center',
        # One row if the labels are short enough to fit, otherwise two rows.
        ncol=len(labels) if sum(len(l) for l in labels) <= 90 else (len(labels) + 1) // 2,
        frameon=False,
        prop={'weight': 'bold'},
        columnspacing=1.2,
    )
    out_path = os.path.join(FLAGS.out_dir, f'{name}.{FLAGS.format}')
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'Saved {out_path}')


def main(_):
    sweep_dir = os.path.realpath(FLAGS.sweep_dir)
    out_dir = os.path.realpath(FLAGS.out_dir)
    if os.path.commonpath([sweep_dir, out_dir]) == sweep_dir:
        raise ValueError(f'--out_dir ({out_dir}) must be outside --sweep_dir ({sweep_dir}) so the data stays untouched.')
    os.makedirs(FLAGS.out_dir, exist_ok=True)
    for name, curves in FIGURES.items():
        print(f'Figure "{name}":')
        plot_figure(name, curves)


if __name__ == '__main__':
    app.run(main)
