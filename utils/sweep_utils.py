"""Helpers shared by the sweep submission scripts (submit_*_sweep.py)."""

import fnmatch
import getpass
import os
import subprocess

# Environment-specific flags passed to main.py for every agent, as {environment name pattern: flags}.
# Patterns use shell-style wildcards (fnmatch), and the flags of every matching pattern are used.
ENV_EXTRA_FLAGS = {
    # cube-triple's dataset has 3M transitions. With the default buffer size (2M), the combined buffer would only have
    # room for the dataset, and online transitions would overwrite the offline data.
    'cube-triple-*': ['--buffer_size=4000000'],
}

# Agent- and environment-specific flags passed to main.py, as {agent name: {environment name pattern: flags}}. They come
# after the flags of ENV_EXTRA_FLAGS. Agent flags (--agent.*) must exist in the agent's config, or main.py fails.
AGENT_ENV_EXTRA_FLAGS = {
    # Clipped double Q-learning, as in FQL's settings for antmaze-{large, giant}. (IQL always takes the min of its two
    # Q functions and has no q_agg.)
    'fql': {
        'antmaze-large-*': ['--agent.q_agg=min'],
        'antmaze-giant-*': ['--agent.q_agg=min'],
    },
    'fql_plan': {
        'antmaze-large-*': ['--agent.q_agg=min'],
        'antmaze-giant-*': ['--agent.q_agg=min'],
    },
    # Smaller networks on state-based OGBench manipulation tasks, as in FQL's IQL baseline (IQL overfits there with the
    # default [512, 512, 512, 512]). The patterns do not match the pixel-based visual-* tasks. The values are quoted,
    # since the flags are written into bash scripts.
    'iql': {
        pattern: [
            "--agent.actor_hidden_dims='(256, 256, 256, 256)'",
            "--agent.value_hidden_dims='(256, 256, 256, 256)'",
        ]
        for pattern in ['cube-*', 'scene-*', 'puzzle-*']
    },
}
AGENT_ENV_EXTRA_FLAGS['iql_plan'] = AGENT_ENV_EXTRA_FLAGS['iql']


def get_env_extra_flags(env_name, agent_name):
    """Return the environment-specific flags of the environment for the agent (from ENV_EXTRA_FLAGS and
    AGENT_ENV_EXTRA_FLAGS)."""
    env_flags = []
    for extra_flags in [ENV_EXTRA_FLAGS, AGENT_ENV_EXTRA_FLAGS.get(agent_name, {})]:
        for pattern, pattern_flags in extra_flags.items():
            if fnmatch.fnmatch(env_name, pattern):
                env_flags += pattern_flags
    return env_flags


# File with the Slurm nodes that the submission scripts never use (see get_excluded_nodes).
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDED_NODES_PATH = os.path.join(REPO_DIR, 'excluded_nodes.txt')


def get_excluded_nodes():
    """Return the Slurm nodes in EXCLUDED_NODES_PATH (one per line; '#' starts a comment)."""
    with open(EXCLUDED_NODES_PATH, 'r') as f:
        lines = [line.split('#', 1)[0].strip() for line in f]
    return [line for line in lines if line]


def get_exclude_directive():
    """Return the #SBATCH line that excludes the nodes of get_excluded_nodes (empty if there are none)."""
    nodes = get_excluded_nodes()
    return f'#SBATCH --exclude={",".join(nodes)}' if nodes else ''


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


def get_queued_jobs():
    """Return {name: job ID} of the user's Slurm jobs that are pending or running (a job's name is its script's name).

    If several jobs have the same name, the ID is that of the latest one.
    """
    result = subprocess.run(
        ['squeue', '--noheader', '--user', getpass.getuser(), '--format=%A %j'],
        check=True,
        capture_output=True,
        text=True,
    )
    jobs = sorted((int(job_id), name) for job_id, name in (line.split() for line in result.stdout.splitlines() if line))
    return {name: job_id for job_id, name in jobs}


def get_queued_job_names():
    """Return the names of the user's Slurm jobs that are pending or running."""
    return set(get_queued_jobs())
