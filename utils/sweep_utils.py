"""Helpers shared by the sweep submission scripts (submit_*_sweep.py)."""

import fnmatch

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
