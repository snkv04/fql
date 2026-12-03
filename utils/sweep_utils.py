"""Helpers shared by the sweep submission scripts (submit_*_sweep.py)."""

import fnmatch
import getpass
import os
import subprocess

# Environment-specific flags passed to main.py, as {environment name pattern: flags}.
# Patterns use shell-style wildcards (fnmatch), and the flags of every matching pattern are used.
ENV_EXTRA_FLAGS = {
    # Clipped double Q-learning, as in FQL's settings for antmaze-{large, giant}.
    'antmaze-large-*': ['--agent.q_agg=min'],
    'antmaze-giant-*': ['--agent.q_agg=min'],
    # cube-triple's dataset has 3M transitions. With the default buffer size (2M), the combined buffer would only have
    # room for the dataset, and online transitions would overwrite the offline data.
    'cube-triple-*': ['--buffer_size=4000000'],
}


def get_env_extra_flags(env_name):
    """Return the environment-specific flags (from ENV_EXTRA_FLAGS) of the environment."""
    env_flags = []
    for pattern, pattern_flags in ENV_EXTRA_FLAGS.items():
        if fnmatch.fnmatch(env_name, pattern):
            env_flags += pattern_flags
    return env_flags


def get_env_tag(env_name):
    """Return a short name of the environment for run groups and script names (e.g., cube-double-play-task1)."""
    return env_name.replace('-singletask', '').removesuffix('-v0')


def find_completed_run(run_group_dir, seed):
    """Return a completed run of the seed in the run group's folder, or None.

    A run is completed if it wrote timing.json, which main.py does only after training finishes. Run folders are named
    <time>[_job<id>]_sd<seed> (see get_exp_name in utils/log_utils.py).
    """
    if not os.path.isdir(run_group_dir):
        return None
    for run_name in sorted(os.listdir(run_group_dir)):
        run_dir = os.path.join(run_group_dir, run_name)
        if run_name.endswith(f'_sd{int(seed):03d}') and os.path.exists(os.path.join(run_dir, 'timing.json')):
            return run_dir
    return None


def get_queued_job_names():
    """Return the names of the user's Slurm jobs that are pending or running (a job's name is its script's name)."""
    result = subprocess.run(
        ['squeue', '--noheader', '--user', getpass.getuser(), '--format=%j'], check=True, capture_output=True, text=True
    )
    return set(result.stdout.split())
