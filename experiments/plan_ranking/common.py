"""Paths and metrics shared by eval_plan_ranking.py and plot_plan_ranking.py."""

import os

import numpy as np
from scipy.stats import rankdata

from utils.sweep_utils import find_completed_run

SWEEP_DIR = 'exp/fql/sweeps/freeze_and_buffer_shared_sweep'
RESULTS_DIR = 'exp/fql/plan_ranking'
HPARAMS = 'a1000_g0.995'  # Hyperparameters of cube-double in the run groups.

# Runs that are compared (the last part of their run groups).
OFFLINE = 'offline'
ARM_A = 'online_frz-bc'  # Frozen BC flow.
ARM_B = 'online_frz-bc-dyn'  # Frozen BC flow and dynamics model.


def get_run_dir(sweep_dir, env, hparams, arm, seed):
    """Return the folder of the arm's completed training run."""
    group_dir = os.path.join(sweep_dir, f'freeze-buffer_fql_plan_{env}_{hparams}_{arm}')
    run_dir = find_completed_run(group_dir, seed)
    assert run_dir is not None, f'No completed run of seed {seed} in {group_dir}.'
    return run_dir


def get_seed_dir(results_dir, env, seed):
    """Return the folder with the results (<arm>_<step>.npz) of a training seed."""
    return os.path.join(results_dir, env, f'sd{seed:03d}')


def spearman(x, y):
    """Return the rank correlation (with average ranks for ties) along the last axis. It is NaN if x or y is constant."""
    x, y = rankdata(x, axis=-1), rankdata(y, axis=-1)
    x, y = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    with np.errstate(invalid='ignore'):
        return (x * y).sum(-1) / np.sqrt((x**2).sum(-1) * (y**2).sum(-1))


def compute_state_metrics(real, model):
    """Return the ranking metrics of each state, from the real and the model's scores (states, candidates)."""
    picked = np.take_along_axis(real, model.argmax(-1)[:, None], axis=-1)
    num_better = (real > picked).sum(-1)
    return dict(
        spearman=spearman(real, model),
        top1=(num_better < 1).astype(float),
        top5=(num_better < 5).astype(float),
        raw_regret=real.max(-1) - picked[:, 0],
        random_regret=real.max(-1) - real.mean(-1),  # Expected regret of a random pick.
        spread=real.std(-1),
    )


def average_states(metrics, mask):
    """Average the metrics over the states in the mask, and add the regret relative to that of a random pick."""

    def mean(x):
        x = x[mask]
        return np.nanmean(x) if np.isfinite(x).any() else np.nan

    means = {k: mean(v) for k, v in metrics.items()}
    means['regret'] = means['raw_regret'] / means['random_regret'] if means['random_regret'] > 0 else np.nan
    return means
