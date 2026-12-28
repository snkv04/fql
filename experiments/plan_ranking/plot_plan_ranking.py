"""Plot the results of eval_plan_ranking.py: how well the planner's ranking of its candidates with a learned dynamics
model matches the ranking with the real simulator, over training.

Makes one figure per task, <out_dir>/<env>.pdf, with these panels:
- Regret: real score of the best candidate minus that of the model's pick, divided by the same for a random pick (each
  averaged over states). 0 is a perfect pick, and 1 is as bad as a random one.
- Top-1 and top-5: how often the model's pick is the real best candidate, or one of the real best 5.
- Spearman corr.: rank correlation between the model's and the real scores.
- Training loss: dynamics loss during training, on each run's own batches (from train.csv, smoothed).
- Rollout loss: the same loss on the real transitions of the evaluated candidates.

All online curves are evaluated on the checkpoints of arm A (fine-tuned dynamics), with the same actor, critic, and states,
so only the dynamics model differs. The exception is the training loss of the frozen model, which is from arm B, the run
that was trained with it. The other results of arm B are only written to summary.csv.

If --envs has several tasks of an environment, this also makes a figure of their average, <out_dir>/<env without task>.pdf.
The curves are averaged over tasks within each seed (geometric mean for the losses, which have a log scale), so the bands
still only show the variation across seeds. It only uses the seeds that all tasks have.

The thin dotted lines are the values of a random ranking. All metrics are computed per state and then averaged. With
several seeds, the curves are the mean over seeds and the bands span their min and max. The metrics are also written to
<results_dir>/<env>/summary.csv, for all states and without those where a candidate reaches the goal, with the paired
difference between the frozen and the fine-tuned dynamics model.

Example:
    python -m experiments.plan_ranking.plot_plan_ranking --envs=cube-double-play-task1,cube-double-play-task2
"""

import argparse
import csv
import dataclasses
import glob
import os
import re
from collections import defaultdict
from typing import Optional

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiments.plan_ranking.common import (
    ARM_A,
    ARM_B,
    HPARAMS,
    OFFLINE,
    RESULTS_DIR,
    SWEEP_DIR,
    average_states,
    compute_state_metrics,
    get_run_dir,
)

# Importing plot_ablations also sets its fonts and text sizes (rcParams), so both kinds of figures look the same.
from plot_ablations import BLUE, ORANGE, REFERENCE_STYLE, solid


@dataclasses.dataclass(frozen=True)
class Curve:
    label: str
    arm: str
    model: str  # As in ARM_MODELS of eval_plan_ranking.py.
    style: dict  # Color and line style.
    training_arm: Optional[str] = None  # Run whose log has the model's training loss (None: not plotted).


@dataclasses.dataclass(frozen=True)
class Panel:
    metric: str
    label: str
    chance: Optional[float] = None  # Value of a random ranking.
    ylim: Optional[tuple] = None
    log_scale: bool = False


ONLINE_CURVES = [
    Curve('Fine-tuned dynamics', ARM_A, 'own', solid(BLUE), training_arm=ARM_A),
    Curve('Frozen dynamics', ARM_A, 'frozen', solid(ORANGE), training_arm=ARM_B),
    Curve('Random dynamics', ARM_A, 'random', REFERENCE_STYLE),
]
OFFLINE_CURVE = Curve('Offline', OFFLINE, 'own', solid('black'), training_arm=OFFLINE)

PANELS = [
    Panel('regret', 'Regret', chance=1),
    Panel('top1', 'Top-1 agreement', chance=1 / 32, ylim=(-0.03, 1.03)),
    Panel('top5', 'Top-5 agreement', chance=5 / 32, ylim=(-0.03, 1.03)),
    Panel('spearman', 'Spearman corr.', chance=0),
    Panel('training_loss', 'Training loss', log_scale=True),
    Panel('rollout_loss', 'Rollout loss', log_scale=True),
]
NUM_SMOOTHED_LOGS = 10  # Window of the moving average of the training loss (logged every 5000 steps).


# Loading.


def summarize_checkpoint(path):
    """Return the averaged metrics of a checkpoint as {(model, subset of states): metrics}.

    The model 'frozen-minus-own' is the difference between these two models, which are evaluated at the same states.
    """
    with np.load(path) as data:
        data = dict(data)
    subsets = dict(all=np.ones(len(data['episode']), dtype=bool), no_goal=~data['reached_goal'].any(-1))
    metrics = {}
    for m, model in enumerate(data['models'].tolist()):
        metrics[model] = compute_state_metrics(data['real_scores'], data['model_scores'][:, m])
        metrics[model]['rollout_loss'] = data['rollout_losses'][:, m]

    summary = {}
    for subset, mask in subsets.items():
        for model in metrics:
            summary[model, subset] = dict(num_states=mask.sum(), **average_states(metrics[model], mask))
        if 'frozen' in metrics:
            own, frozen = summary['own', subset], summary['frozen', subset]
            difference = {k: frozen[k] - own[k] for k in own if k not in ['num_states', 'random_regret', 'spread']}
            summary['frozen-minus-own', subset] = dict(num_states=mask.sum(), **difference)
    return summary


def load_summaries(seed_dir):
    """Return {(arm, step): summary (see summarize_checkpoint)} of a training seed."""
    summaries = {}
    for path in glob.glob(os.path.join(seed_dir, '*.npz')):
        match = re.fullmatch(r'([^.]+)_(\d+)\.npz', os.path.basename(path))
        if match is not None:  # Not a temporary file.
            summaries[match.group(1), int(match.group(2))] = summarize_checkpoint(path)
    return summaries


def write_summary_csv(path, summaries):
    """Write the summaries of all seeds ({seed: summaries}) to a CSV file."""
    rows = [
        dict(seed=seed, arm=arm, step=step, model=model, subset=subset, **metrics)
        for seed, seed_summaries in summaries.items()
        for (arm, step), summary in sorted(seed_summaries.items())
        for (model, subset), metrics in summary.items()
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def load_training_loss(run_dir):
    """Return the dynamics loss {step: loss} in the training log of a run (online runs' logs include the offline run)."""
    key = 'training/dynamics/dynamics_loss'
    with open(os.path.join(run_dir, 'train.csv'), newline='') as f:
        return {int(row['step']): float(row[key]) for row in csv.DictReader(f) if row.get(key)}


def smooth(curve):
    """Return the moving average of a curve ({step: value}) over the last NUM_SMOOTHED_LOGS steps."""
    steps = sorted(curve)
    values = [curve[s] for s in steps]
    return {s: np.mean(values[max(0, i + 1 - NUM_SMOOTHED_LOGS) : i + 1]) for i, s in enumerate(steps)}


# Curves. Both functions return {step: value} of a seed.


def get_metric_curve(summaries, curve, metric, offline_steps):
    """Return the metric of a curve. Online curves start with the offline run's last checkpoint, where the fine-tuned and
    frozen models are still the same. The random model's curve covers the whole offline run."""

    def select(arm, model):
        return {step: s[model, 'all'][metric] for (a, step), s in summaries.items() if a == arm}

    if curve.arm == OFFLINE:
        return select(OFFLINE, curve.model)
    if curve.model == 'random':
        return {**select(OFFLINE, 'random'), **select(curve.arm, 'random')}
    last_offline = {step: v for step, v in select(OFFLINE, 'own').items() if step == offline_steps}
    return {**last_offline, **select(curve.arm, curve.model)}


def get_training_loss_curve(run_dirs, curve, offline_steps):
    """Return the smoothed training loss of a curve, or {} if it has no training run (see Curve.training_arm)."""
    if curve.training_arm is None:
        return {}
    losses = load_training_loss(run_dirs[curve.training_arm])
    # The offline and online parts are smoothed separately, since the loss jumps between them.
    return smooth({step: loss for step, loss in losses.items() if (step <= offline_steps) == (curve.arm == OFFLINE)})


def get_seed_curves(summaries, run_dirs, offline_steps):
    """Return the curves of a seed, {(metric, curve label): {step: value}}."""
    seed_curves = {}
    for panel in PANELS:
        for curve in [*ONLINE_CURVES, OFFLINE_CURVE]:
            if panel.metric == 'training_loss':
                values = get_training_loss_curve(run_dirs, curve, offline_steps)
            else:
                values = get_metric_curve(summaries, curve, panel.metric, offline_steps)
            seed_curves[panel.metric, curve.label] = values
    return seed_curves


def average_tasks(task_curves):
    """Average the curves of a seed over tasks, from a list with the result of get_seed_curves for each task."""
    log_scale = {panel.metric: panel.log_scale for panel in PANELS}
    averages = {}
    for metric, label in task_curves[0]:
        curves = [c[metric, label] for c in task_curves]
        steps = sorted(set.intersection(*(set(c) for c in curves)))
        values = np.array([[c[s] for s in steps] for c in curves])
        mean = np.exp(np.log(values).mean(0)) if log_scale[metric] else values.mean(0)
        averages[metric, label] = dict(zip(steps, mean))
    return averages


# Plotting.


def plot_curve(ax, curve, seed_curves):
    """Plot the mean and the range over seeds of a curve, on the steps that the seeds share."""
    seed_curves = [c for c in seed_curves if c]
    if not seed_curves:
        return
    steps = sorted(set.intersection(*(set(c) for c in seed_curves)))
    values = np.array([[c[s] for s in steps] for c in seed_curves])
    ax.plot(
        steps,
        values.mean(0),
        label=curve.label,
        linewidth=2.25 if curve.model == 'random' else 2.75,
        zorder=3 if curve is OFFLINE_CURVE else 2,
        **curve.style,
    )
    if len(values) > 1:
        ax.fill_between(steps, values.min(0), values.max(0), color=curve.style['color'], alpha=0.15, linewidth=0)


def style_panel(ax, panel, offline_steps):
    ax.set_ylabel(panel.label, labelpad=10)
    if panel.log_scale:
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f'{y:g}'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if panel.chance is not None:
        ax.axhline(panel.chance, color='black', linestyle=':', linewidth=1)
    if panel.ylim is not None:
        ax.set_ylim(*panel.ylim)
    ax.axvline(offline_steps, color='black', linestyle='--', linewidth=1)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(500_000))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'{x / 1e6:g}M' if x else '0'))
    ax.tick_params(labelbottom=True)  # Also on the upper row, whose labels sharex hides.
    ax.spines[['top', 'right']].set_visible(False)


def plot_figure(title, curves, offline_steps, path):
    """Plot all panels, from {seed: curves (see get_seed_curves)}."""
    fig, axes = plt.subplots(2, 3, figsize=(5.9 * 3, 4.6 * 2), sharex=True, constrained_layout=True)
    for ax, panel in zip(axes.flat, PANELS):
        for curve in [*ONLINE_CURVES, OFFLINE_CURVE]:
            plot_curve(ax, curve, [c[panel.metric, curve.label] for c in curves.values()])
        style_panel(ax, panel, offline_steps)
    for ax in axes[-1]:
        ax.set_xlabel('Steps')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc='outside lower center',
        ncol=4,
        frameon=False,
        prop={'weight': 'bold', 'size': 20},
        columnspacing=1.2,
        handlelength=2.6,
    )
    fig.suptitle(title, fontsize=19.5, family='monospace')
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.985))  # Adds a small space below the title.
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f'Saved {path}')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--envs', default=','.join(f'cube-double-play-task{i}' for i in range(1, 6)))
    parser.add_argument('--hparams', default=HPARAMS, help='Hyperparameters in the run groups.')
    parser.add_argument('--offline_steps', type=int, default=1000000)
    parser.add_argument('--results_dir', default=RESULTS_DIR, help='--out_dir of eval_plan_ranking.py.')
    parser.add_argument('--sweep_dir', default=SWEEP_DIR)
    parser.add_argument('--out_dir', default='figures/plan_ranking')
    parser.add_argument('--format', default='pdf')
    return parser.parse_args()


def main():
    args = parse_args()
    task_curves = defaultdict(dict)  # {environment without task: {env: {seed: curves}}}
    for env in args.envs.split(','):
        env_dir = os.path.join(args.results_dir, env)
        seed_dirs = {int(os.path.basename(d)[2:]): d for d in sorted(glob.glob(os.path.join(env_dir, 'sd*')))}
        summaries = {seed: load_summaries(seed_dir) for seed, seed_dir in seed_dirs.items()}
        summaries = {seed: s for seed, s in summaries.items() if s}
        if not summaries:
            print(f'{env}: no results in {env_dir}.')
            continue
        write_summary_csv(os.path.join(env_dir, 'summary.csv'), summaries)
        curves = {}
        for seed, seed_summaries in summaries.items():
            arms = [OFFLINE, ARM_A, ARM_B]
            run_dirs = {arm: get_run_dir(args.sweep_dir, env, args.hparams, arm, seed) for arm in arms}
            curves[seed] = get_seed_curves(seed_summaries, run_dirs, args.offline_steps)
        plot_figure(env, curves, args.offline_steps, os.path.join(args.out_dir, f'{env}.{args.format}'))
        task_curves[re.sub(r'-task\d+$', '', env)][env] = curves

    for name, tasks in task_curves.items():
        if len(tasks) < 2:
            continue
        seeds = sorted(set.intersection(*(set(curves) for curves in tasks.values())))
        if not seeds:
            print(f'{name}: no seed has results for all tasks.')
            continue
        averages = {seed: average_tasks([curves[seed] for curves in tasks.values()]) for seed in seeds}
        print(f'{name}: average of {len(tasks)} tasks ({", ".join(tasks)}), seeds {seeds}.')
        plot_figure(name, averages, args.offline_steps, os.path.join(args.out_dir, f'{name}.{args.format}'))


if __name__ == '__main__':
    main()
