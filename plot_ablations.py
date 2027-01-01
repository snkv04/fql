"""Plot evaluation success rate and episode return over training for the freeze-and-buffer sweep ablations.

Makes figures per agent (fql_plan, iql_plan, and td3_plan; also ifql_plan, with --agents=ifql_plan) of the runs of
submit_freeze_and_buffer_sweep.py: the
planning ablation (default planner vs. no planning vs. no rollouts), for fql_plan also the same ablation with a frozen
BC prior (planning_frozen-bc), and the freezing ablation (default planner vs. each frozen subset of networks). Each has
one figure with the combined fine-tuning buffer (offline dataset + online data) and one with online data only. The
online-only figures also show the combined buffer's default planner as a grey dotted reference curve (with a frozen BC
prior in planning_frozen-bc, so that only the buffer differs).

By default (--tasks=single), each figure has one panel per environment (side by side) with its default task. With
--tasks=average, these panels average the environment's 5 tasks instead. With --tasks=all, each environment has a row
with its 5 tasks and their average. Each row becomes two rows of panels: success rate above and episode return below,
with training steps on the x axis and one curve per sweep arm. If an arm has several seeds, the curve is their mean and
the shaded band spans their min and max (drawn once for arms with the same offline part). In the panel that averages the
tasks, each seed's curve is its mean over the tasks (at the evaluation steps that all tasks share), and the curve and
band are then taken over seeds as in the other panels; it stays empty until all tasks have runs.

The dashed vertical line is the start of online fine-tuning, and the thin dotted one the end of the warm start (if any).
Arms that act in the same way share their offline evaluations, so their curves are the same until the dashed line. Arms
without data are skipped, so the figures can be made while the sweep is running.

Read-only on the experiment data: it only opens eval.csv and flags.json files for reading, and writes figures to
<out_dir>/<agent>/ only (which must be outside --sweep_dir).

Usage:
    python plot_ablations.py
    python plot_ablations.py --agents=iql_plan,td3_plan --tasks=all --format=png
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
    'sweep_dir', 'exp/fql/sweeps/freeze_and_buffer_shared_sweep', 'Sweep directory with one folder per run group.'
)
flags.DEFINE_list('agents', ['fql_plan', 'iql_plan', 'td3_plan'], 'Agents to plot (keys of ENVS).')
flags.DEFINE_enum(
    'tasks',
    'single',
    ['single', 'average', 'all'],
    "Whether to plot only each environment's default task, only the average of its 5 tasks (<figure>_average), or all "
    '5 tasks and their average (<figure>_all-tasks).',
)
flags.DEFINE_string('run_group_prefix', 'freeze-buffer', 'Prefix of the run group folders.')
flags.DEFINE_string(
    'out_dir', 'figures/ablations_shared', 'Directory with one folder of figures per agent (outside --sweep_dir).'
)
flags.DEFINE_string('format', 'pdf', 'Figure file format (png, pdf, svg).')

# Metrics plotted for every row of environments, top to bottom: (eval.csv column, y axis label).
METRICS = [
    ('evaluation/success', 'Success rate'),
    ('evaluation/episode.return', 'Episode return'),
]

# Agent -> environments, as (name without the task, default task, hyperparameters in the run group), as in CONFIGS of
# submit_freeze_and_buffer_sweep.py. For online steps other than 1M, the hyperparameters end with them (e.g.,
# '_a300_g0.99_3mon').
ENVS = {
    'fql_plan': [
        ('antmaze-large-navigate', 1, '_a10_g0.995'),
        ('cube-double-play', 2, '_a1000_g0.995'),
        ('antsoccer-arena-navigate', 4, '_a30_g0.995'),
    ],
    'ifql_plan': [
        ('antmaze-large-navigate', 1, '_g0.99'),
        ('cube-double-play', 2, '_g0.99'),
        ('antsoccer-arena-navigate', 4, '_g0.995'),
    ],
    'iql_plan': [('antmaze-large-navigate', 1, '_a0.03_g0.99'), ('cube-double-play', 2, '_a0.3_g0.99')],
    'td3_plan': [('antmaze-large-navigate', 1, '_a3_g0.99'), ('cube-double-play', 2, '_a100_g0.99')],
}


def get_env_rows(agent):
    """Return the rows of panels, each a list of (env name in the run group, panel title).

    A panel whose env name is a tuple of env names averages them (see load_task_average).
    """

    def panel(env, task, hparams):
        return f'{agent}_{env}-task{task}{hparams}', f'{env}-task{task}'

    if FLAGS.tasks == 'single':
        return [[panel(env, task, hparams) for env, task, hparams in ENVS[agent]]]
    rows = []
    for env, _, hparams in ENVS[agent]:
        tasks = [panel(env, task, hparams) for task in range(1, 6)]
        rows.append([*tasks, (tuple(name for name, _ in tasks), f'{env} ({len(tasks)} tasks)')])
    if FLAGS.tasks == 'average':
        return [[row[-1] for row in rows]]
    return rows


def solid(color):
    return dict(color=color, linestyle='-')


def dashed(color):
    return dict(color=color, linestyle=(0, (4, 1.5)))


# Each condition has the same color in all figures of its ablation, for all agents. The colors were checked for color
# vision deficiencies.
BLUE, ORANGE, GREEN, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
PINK, DARK_GREEN, INDIGO, RED = '#ee7fac', '#008a17', '#4b3bb0', '#d62839'

# Curves of each ablation: (label, arm suffix after the buffer name, plot style).
PLANNING = [
    ('Default planner (H=10, N=32)', '', solid(BLUE)),
    ('No planning (H=0, N=1)', '_no-plan', solid(ORANGE)),
    ('No rollouts (H=0, N=32)', '_no-rollout', solid(GREEN)),
]
# For ifql_plan, the same arms are the BC flow and IFQL's policy.
PLANNING_IFQL = [
    PLANNING[0],
    ('BC policy (H=0, N=1)', '_no-plan', solid(ORANGE)),
    ('IFQL (H=0, N=32)', '_no-rollout', solid(GREEN)),
]
# The same curves with a frozen BC prior (fql_plan only), in the same colors but dashed.
PLANNING_FROZEN_BC = [
    ('Default planner, frozen BC', '_frz-bc', dashed(BLUE)),
    ('No planning, frozen BC', '_no-plan_frz-bc', dashed(ORANGE)),
    ('No rollouts, frozen BC', '_no-rollout_frz-bc', dashed(GREEN)),
]
NOTHING_FROZEN = ('Nothing frozen', '', solid(BLUE))
FROZEN_ACTOR = ('Frozen actor', '_frz-actor', solid(GREEN))
FROZEN_CRITIC = ('Frozen critic', '_frz-critic', solid(YELLOW))
FROZEN_DYNAMICS = ('Frozen dynamics', '_frz-dyn', solid(PINK))


def only_dynamics(suffix):
    """Return the curve of the arm that freezes everything but the dynamics model."""
    return ('All frozen but dynamics', suffix, solid(INDIGO))


# Agent -> ablation name -> curves. The freezing ablation has all arms that act with the default planner.
ABLATIONS = {
    'fql_plan': {
        'planning': PLANNING,
        'planning_frozen-bc': PLANNING_FROZEN_BC,
        'freezing': [
            NOTHING_FROZEN,
            ('Frozen BC prior', '_frz-bc', solid(ORANGE)),
            FROZEN_ACTOR,
            FROZEN_CRITIC,
            FROZEN_DYNAMICS,
            ('Frozen BC prior + dynamics', '_frz-bc-dyn', solid(DARK_GREEN)),
            only_dynamics('_frz-fql'),
        ],
    },
    'ifql_plan': {
        'planning': PLANNING_IFQL,
        'freezing': [
            NOTHING_FROZEN,
            ('Frozen BC prior', '_frz-bc', solid(ORANGE)),
            FROZEN_CRITIC,
            FROZEN_DYNAMICS,
            ('Frozen BC prior + dynamics', '_frz-bc-dyn', solid(DARK_GREEN)),
        ],
    },
    'iql_plan': {
        'planning': PLANNING,
        'freezing': [
            NOTHING_FROZEN,
            FROZEN_ACTOR,
            FROZEN_CRITIC,
            ('Frozen V', '_frz-v', solid(RED)),
            FROZEN_DYNAMICS,
            only_dynamics('_frz-iql'),
        ],
    },
    'td3_plan': {
        'planning': PLANNING,
        'freezing': [NOTHING_FROZEN, FROZEN_ACTOR, FROZEN_CRITIC, FROZEN_DYNAMICS, only_dynamics('_frz-td3bc')],
    },
}
# Reference curve of the online-only figures: the combined buffer's default planner (grey and dotted, without a band).
REFERENCE_STYLE = dict(color='#666666', linestyle=(0, (1, 1.5)))
REFERENCE = ('Default planner, offline + online data', 'combined', REFERENCE_STYLE)
# The reference of planning_frozen-bc also has a frozen BC prior, so that only the buffer differs.
REFERENCE_FROZEN_BC = ('Default planner, frozen BC, offline + online data', 'combined_frz-bc', REFERENCE_STYLE)


def get_figures(agent):
    """Return {figure name: curves}, where the curves are (label, sweep arm, plot style)."""
    return {
        f'{buffer}_{ablation}': [(label, f'{buffer}{suffix}', style) for label, suffix, style in curves]
        + ([REFERENCE_FROZEN_BC if ablation == 'planning_frozen-bc' else REFERENCE] if buffer == 'online' else [])
        for buffer in ['combined', 'online']
        for ablation, curves in ABLATIONS[agent].items()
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
    """Return ({seed: {step: metric value}}, phases) for one run group, where phases is (offline steps, warm start steps)
    or None if there are no runs.

    Runs without an eval.csv (crashed or requeued jobs) are skipped. Run folders end with _sd<seed> (see get_exp_name in
    utils/log_utils.py). If a seed has several runs, the latest one (by folder name, which starts with its start time)
    is used.
    """
    group_dir = os.path.join(FLAGS.sweep_dir, f'{FLAGS.run_group_prefix}_{env}_{arm}')
    curves = {}
    phases = None
    for eval_path in sorted(glob.glob(os.path.join(group_dir, '*', 'eval.csv'))):
        with open(eval_path, 'r', newline='') as f:
            rows = [r for r in csv.DictReader(f) if r.get(metric) not in (None, '')]
        if not rows:
            continue
        seed = os.path.basename(os.path.dirname(eval_path)).rsplit('_sd', 1)[-1]
        curves[seed] = {int(float(r['step'])): float(r[metric]) for r in rows}
        flags_path = os.path.join(os.path.dirname(eval_path), 'flags.json')
        if phases is None and os.path.exists(flags_path):
            with open(flags_path, 'r') as f:
                run_flags = json.load(f)
            phases = (run_flags['offline_steps'], run_flags.get('warmup_steps', 0))
    return curves, phases


def stack_curves(curves):
    """Return (steps, values with shape (num_curves, num_steps)) of curves ({step: value}), on the steps they share."""
    steps = sorted(set.intersection(*(set(c) for c in curves)))
    return np.array(steps), np.array([[c[s] for s in steps] for c in curves])


def load_arm(env, arm, metric):
    """Return (steps, metric values per seed with shape (num_seeds, num_steps), phases) for one run group.

    Seeds are aligned on the steps they share. Returns (None, None, phases) if the run group has no data.
    """
    curves, phases = load_seed_curves(env, arm, metric)
    if not curves:
        return None, None, phases
    return (*stack_curves(list(curves.values())), phases)


def load_task_average(envs, arm, metric):
    """Return (steps, metric values per seed with shape (num_seeds, num_steps), phases), where each seed's values
    are its mean over the run groups of the tasks `envs`.

    Only the seeds that every task has are used, at the evaluation steps that all of their runs share (so the average
    stops at the slowest run). Returns (None, None, phases) if no seed has data for every task.
    """
    task_curves = []
    phases = None
    for env in envs:
        curves, env_phases = load_seed_curves(env, arm, metric)
        task_curves.append(curves)
        phases = phases or env_phases
    seeds = sorted(set.intersection(*(set(curves) for curves in task_curves)))
    if not seeds:
        return None, None, phases
    steps, _ = stack_curves([curves[seed] for curves in task_curves for seed in seeds])
    values = np.array([np.mean([[curves[seed][s] for s in steps] for curves in task_curves], axis=0) for seed in seeds])
    return steps, values, phases


def plot_figure(agent, name, curves):
    env_rows = get_env_rows(agent)
    # Each panel spans 2 columns of a grid that is 2x the widest row, so a shorter row can be centered.
    # Each row of env_rows becomes len(METRICS) rows of panels (success rate above, episode return below). The
    # environment title goes on the top panel of each environment, and the x axis label on the bottom one.
    num_cols = max(len(row) for row in env_rows)
    num_rows = len(env_rows) * len(METRICS)
    fig = plt.figure(figsize=(5.9 * num_cols, 4.6 * num_rows), constrained_layout=True)
    grid = fig.add_gridspec(num_rows, 2 * num_cols)
    panels = []
    for r, row in enumerate(env_rows):
        offset = num_cols - len(row)
        for m, (metric, ylabel) in enumerate(METRICS):
            for c, env_and_title in enumerate(row):
                ax = fig.add_subplot(grid[r * len(METRICS) + m, offset + 2 * c : offset + 2 * c + 2])
                if c == 0:
                    ax.set_ylabel(ylabel, labelpad=10)
                panels.append((ax, env_and_title, metric, m == 0, m == len(METRICS) - 1))
    handles = {}
    for ax, (env, title), metric, is_top, is_bottom in panels:
        phases = None
        offline_bands = []  # (steps, values) of the offline parts whose band is already drawn.
        for label, arm, style in curves:
            if isinstance(env, tuple):
                steps, values, arm_phases = load_task_average(env, arm, metric)
            else:
                steps, values, arm_phases = load_arm(env, arm, metric)
            if steps is None:
                print(f'  [missing] {title} / {arm} / {metric}: no eval.csv found (for some seed of every task)')
                continue
            phases = phases or arm_phases
            is_reference = (label, arm, style) in (REFERENCE, REFERENCE_FROZEN_BC)
            if len(values) > 1 and not is_reference:
                # Arms with the same offline part only draw its band once (in the color of the first one), since
                # overlapping bands would look darker.
                offline_steps = arm_phases[0] if arm_phases else 0
                offline = (steps[steps <= offline_steps], values[:, steps <= offline_steps])
                is_drawn = any(all(map(np.array_equal, offline, band)) for band in offline_bands)
                offline_bands.append(offline)
                shown = steps >= offline_steps if is_drawn else np.ones(len(steps), dtype=bool)
                ax.fill_between(
                    steps[shown],
                    values.min(0)[shown],
                    values.max(0)[shown],
                    color=style['color'],
                    alpha=0.15,
                    linewidth=0,
                )
            # The reference curve is thinner and drawn below the others. The first curve (the default planner) is drawn on
            # top, so that the offline part that it shares with other arms has its color.
            if is_reference:
                line_kwargs = dict(linewidth=2.25, zorder=1.9)
            else:
                line_kwargs = dict(linewidth=2.75, zorder=2.1 if label == curves[0][0] else 2)
            (line,) = ax.plot(steps, values.mean(0), label=label, **line_kwargs, **style)
            handles[label] = line
            print(
                f'  {title} / {arm} / {metric}: {len(values)} seed(s), {len(steps)} evals, '
                f'final {values.mean(0)[-1]:.3f}'
            )
        if is_top:
            # Titles longer than the per-task ones (e.g. antmaze-large-navigate (5 tasks)) are shrunk to fit the panel.
            ax.set_title(title, fontsize=19.5 * min(1, 28 / len(title)), pad=12, family='monospace')
        if metric == 'evaluation/success':
            ax.set_ylim(-0.03, 1.03)
        if is_bottom:
            ax.set_xlabel('Steps')
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(500_000))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'{x / 1e6:g}M' if x else '0'))
        if phases:
            offline_steps, warmup_steps = phases
            ax.axvline(offline_steps, color='black', linestyle='--', linewidth=1)
            if warmup_steps > 0:
                ax.axvline(offline_steps + warmup_steps, color='black', linestyle=':', linewidth=1)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    labels = [label for label, _, _ in curves if label in handles]
    if not labels:
        print('  No data yet, so the figure is not saved.')
        plt.close(fig)
        return
    # Use as many columns as fit in the figure's width.
    for ncol in range(len(labels), 0, -1):
        legend = fig.legend(
            [handles[l] for l in labels],
            labels,
            loc='outside lower center',
            ncol=ncol,
            frameon=False,
            prop={'weight': 'bold', 'size': 25 if num_cols > 2 else 17},
            columnspacing=1.2,
            handlelength=2.6,  # Long enough to tell dashed and solid curves apart.
        )
        if ncol == 1 or legend.get_window_extent(fig.canvas.get_renderer()).width <= 0.98 * fig.bbox.width:
            break
        legend.remove()
    suffix = {'single': '', 'average': '_average', 'all': '_all-tasks'}[FLAGS.tasks]
    out_path = os.path.join(FLAGS.out_dir, agent, f'{name}{suffix}.{FLAGS.format}')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'Saved {out_path}')


def main(_):
    sweep_dir = os.path.realpath(FLAGS.sweep_dir)
    out_dir = os.path.realpath(FLAGS.out_dir)
    if os.path.commonpath([sweep_dir, out_dir]) == sweep_dir:
        raise ValueError(f'--out_dir ({out_dir}) must be outside --sweep_dir ({sweep_dir}) so the data stays untouched.')
    for agent in FLAGS.agents:
        if agent not in ENVS:
            raise ValueError(f'Unknown agent {agent} (supported: {list(ENVS)}).')
    for agent in FLAGS.agents:
        for name, curves in get_figures(agent).items():
            print(f'Figure "{agent}/{name}":')
            plot_figure(agent, name, curves)


if __name__ == '__main__':
    app.run(main)
