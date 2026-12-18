"""Plot evaluation success rate and episode return over training for the freeze-and-buffer sweep ablations.

Makes three figures, one per ablation group. Each row of environments in ENV_ROWS becomes two rows of panels: success
rate above and episode return below, one panel per environment (side by side), with training steps on the x axis and
one curve per sweep arm. If an arm has several seeds, the curve is their mean and the shaded band spans their min and
max.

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
# (alpha, discount) pair that is not the environment's pair in UNSUFFIXED_HPARAMS of submit_freeze_and_buffer_sweep.py,
# the name includes the pair, e.g. ('cube-double-play-task1_a1000_g0.99', '... (alpha=1000)'), and for online steps other
# than BASE_ONLINE_STEPS (1M) it ends with them, e.g. ('cube-triple-play-task2_a300_g0.99_3mon', '... (3M online)').
ENV_ROWS = [
    [
        ('cube-double-play-task1', 'cube-double-play-task1'),
        ('cube-double-play-task2', 'cube-double-play-task2'),
        ('cube-double-play-task3_a1000_g0.995', 'cube-double-play-task3'),
        ('cube-double-play-task4_a1000_g0.995', 'cube-double-play-task4'),
        ('cube-double-play-task5_a1000_g0.995', 'cube-double-play-task5'),
        ('cube-triple-play-task1', 'cube-triple-play-task1'),
        ('antmaze-large-navigate-task1', 'antmaze-large-navigate-task1'),
        ('antmaze-large-navigate-task2', 'antmaze-large-navigate-task2'),
        ('antmaze-large-navigate-task4_a100_g0.995', 'antmaze-large-navigate-task4'),
        ('antmaze-large-navigate-task5_a100_g0.995', 'antmaze-large-navigate-task5'),
    ],
]

# Curve label -> sweep arm. Colors follow list order, so the default planner (listed first) is always the same color.
DEFAULT = ('Default planner (H=10, N=32)', 'combined')
FIGURES = {
    'planning': [
        DEFAULT,
        ('No planning (H=0, N=1)', 'combined_no-plan'),
        ('No rollouts (H=0, N=32)', 'combined_no-rollout'),
    ],
    'freezing': [
        ('Nothing frozen', 'combined'),
        ('Frozen BC prior', 'combined_frz-bc'),
        ('Frozen actor', 'combined_frz-actor'),
        ('Frozen critic', 'combined_frz-critic'),
        ('Frozen dynamics', 'combined_frz-dyn'),
    ],
    'buffer': [
        ('Offline + online data', 'combined'),
        ('Online data only', 'online'),
        ('Online data only, BC + dynamics frozen', 'online_frz-bc-dyn'),
        ('Online data only, BC frozen', 'online_frz-bc'),
        ('Online data only, dynamics frozen', 'online_frz-dyn'),
    ],
}

# Fixed categorical order (validated palette): slot 1 is always the default planner.
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']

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


def load_arm(env, arm, metric):
    """Return (steps, metric values per seed with shape (num_seeds, num_steps), offline_steps) for one run group.

    Runs without an eval.csv (crashed or requeued jobs) are skipped. Seeds are aligned on the steps they share.
    """
    group_dir = os.path.join(FLAGS.sweep_dir, f'{FLAGS.run_group_prefix}_{env}_{arm}')
    curves = []
    offline_steps = None
    for eval_path in sorted(glob.glob(os.path.join(group_dir, '*', 'eval.csv'))):
        with open(eval_path, 'r', newline='') as f:
            rows = [r for r in csv.DictReader(f) if r.get(metric) not in (None, '')]
        if not rows:
            continue
        curves.append({int(float(r['step'])): float(r[metric]) for r in rows})
        flags_path = os.path.join(os.path.dirname(eval_path), 'flags.json')
        if offline_steps is None and os.path.exists(flags_path):
            with open(flags_path, 'r') as f:
                offline_steps = json.load(f).get('offline_steps')
    if not curves:
        return None, None, offline_steps
    steps = sorted(set.intersection(*(set(c) for c in curves)))
    returns = np.array([[c[s] for s in steps] for c in curves])
    return np.array(steps), returns, offline_steps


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
        for i, (label, arm) in enumerate(curves):
            steps, values, arm_offline_steps = load_arm(env, arm, metric)
            if steps is None:
                print(f'  [missing] {env} / {arm} / {metric}: no eval.csv found')
                continue
            offline_steps = offline_steps or arm_offline_steps
            color = COLORS[i]
            if len(values) > 1:
                ax.fill_between(steps, values.min(0), values.max(0), color=color, alpha=0.15, linewidth=0)
            (line,) = ax.plot(steps, values.mean(0), color=color, linewidth=2.75, label=label)
            handles[label] = line
            print(
                f'  {env} / {arm} / {metric}: {len(values)} seed(s), {len(steps)} evals, '
                f'final {values.mean(0)[-1]:.3f}'
            )
        if is_top:
            ax.set_title(title, fontsize=19.5, pad=12, family='monospace')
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
    labels = [label for label, _ in curves if label in handles]
    fig.legend(
        [handles[l] for l in labels],
        labels,
        loc='outside lower center',
        # One row if the labels are short enough to fit (the freezing figure's five do), otherwise two rows.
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
