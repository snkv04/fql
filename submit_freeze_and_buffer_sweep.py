"""Generate and submit Slurm scripts for the freezing and fine-tuning buffer ablation of fql_plan (offline-to-online).

For each (configuration, arm, seed) in the cartesian product, one script is written to
slurm_scripts/generated/<sweep_name>/. Each job trains fql_plan from scratch (offline_steps offline + the configuration's
online steps, with utd_ratio updates per online step). Online data are collected and evaluations are run with the planner
(H=plan_horizon, N=plan_samples). The arms only differ in online fine-tuning:
- combined*: all networks are trained on the combined buffer (offline dataset + online data), optionally with some
  networks frozen (--agent.freeze_*_online). combined_no-plan acts with the one-step policy (H=0, N=1, as in FQL)
  instead of the planner, and combined_no-rollout picks the best of 32 one-step-policy actions by Q (H=0, N=32).
- online / online_wu*: all networks (including the dynamics model) are trained only on online data, optionally after a
  warm start (--warmup_steps) that only collects data. The warm start counts toward the online steps. online_frz-*
  instead freeze some networks (--agent.freeze_*_online) and train the others only on online data, and
  online_no-plan and online_no-rollout act like combined_no-plan and combined_no-rollout.
- mixed_*: some networks are trained only on online data and the others on the combined buffer.
- balanced*: RLPD-style sampling (--balanced_sampling); every batch of all networks is half offline dataset, half
  online data. balanced_utd4 also uses 4 updates per online step. balanced_anc-<ep|tr>-<pct>pct samples the offline
  half only from a fixed anchor with <pct>% of the offline dataset's episodes (ep) or transitions (tr)
  (--anchor_fraction, --anchor_unit).

Each (configuration, arm) gets its own run group, <run_group_prefix>_<env>[_a<alpha>_g<discount>][_<N>on]_<arm>, so
that its seeds are grouped together on disk (exp/fql/sweeps/<sweep_name>/<run_group>/) and in W&B. An environment can
appear in CONFIGS several times with different (alpha, discount, online steps). The _a<alpha>_g<discount> part is left
out only for the environment's pair in UNSUFFIXED_HPARAMS, and the _<N>on part (e.g., _3mon) only for
BASE_ONLINE_STEPS online steps (the runs from before these could differ per configuration).

Each job's replay buffer holds the offline dataset and all of its online data (--buffer_size, from DATASET_SIZES), and
jobs with more than BASE_ONLINE_STEPS online steps get the Slurm resources of LONG_JOB_RESOURCES.

Example:
    python submit_freeze_and_buffer_sweep.py --dry_run
"""

import fnmatch
import itertools
import json
import os
import subprocess

from absl import app, flags, logging

from utils.sweep_utils import (
    find_completed_run,
    get_env_extra_flags,
    get_env_tag,
    get_exclude_directive,
    get_queued_job_names,
)

FLAGS = flags.FLAGS

flags.DEFINE_list('seeds', ['0'], 'Training seeds.')
flags.DEFINE_string('agent', 'agents/fql_plan.py', 'Agent config file (--agent).')
flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('utd_ratio', 1, 'Update-to-data ratio during online fine-tuning (unless the arm sets its own).')
flags.DEFINE_integer('plan_horizon', 10, 'Planning horizon H for online data collection and evaluation.')
flags.DEFINE_integer('plan_samples', 32, 'Number of planning candidates N for online data collection and evaluation.')
flags.DEFINE_string('run_group_prefix', 'freeze-buffer', 'Prefix of the run groups.')
flags.DEFINE_string(
    'extra_flags', '', 'Additional flags passed to main.py in every job (e.g., "--eval_interval=200000").'
)
flags.DEFINE_string(
    'sweep_name',
    'freeze_and_buffer_sweep',
    'Name of the sweep: folder of the generated scripts (slurm_scripts/generated/<sweep_name>/) and of the runs '
    '(exp/fql/sweeps/<sweep_name>/<run_group>/).',
)
flags.DEFINE_bool('dry_run', False, 'Whether to only write the scripts without submitting them with sbatch.')
flags.DEFINE_bool(
    'force',
    False,
    'Whether to also submit jobs that already completed (a run of the seed with timing.json in the run group) or that '
    'are pending or running in Slurm (a job with the same name). Otherwise, these jobs are skipped.',
)

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# (environment, alpha, discount[, online steps]). Without online steps, a configuration uses the environment's online
# steps in ENV_ONLINE_STEPS, or DEFAULT_ONLINE_STEPS if the environment is not there.
# Environment-specific flags (e.g., q_agg) come from ENV_EXTRA_FLAGS in utils/sweep_utils.py, except --buffer_size,
# which this script sets from DATASET_SIZES and the online steps.
CONFIGS = [
    ('cube-double-play-singletask-task1-v0', '1000', '0.995'),
    ('cube-double-play-singletask-task2-v0', '1000', '0.995'),
    ('cube-double-play-singletask-task3-v0', '1000', '0.995'),
    ('cube-double-play-singletask-task4-v0', '1000', '0.995'),
    ('cube-double-play-singletask-task5-v0', '1000', '0.995'),
    # ('cube-triple-play-singletask-task1-v0', '300', '0.99'),
    # ('cube-triple-play-singletask-task2-v0', '300', '0.99'),
    # ('cube-triple-play-singletask-task3-v0', '300', '0.99'),
    ('antmaze-large-navigate-singletask-task1-v0', '10', '0.995'),
    ('antmaze-large-navigate-singletask-task2-v0', '10', '0.995'),
    ('antmaze-large-navigate-singletask-task3-v0', '10', '0.995'),
    ('antmaze-large-navigate-singletask-task4-v0', '10', '0.995'),
    ('antmaze-large-navigate-singletask-task5-v0', '10', '0.995'),
]

# Environment -> the (alpha, discount) whose run groups and script names have no _a<alpha>_g<discount> part. These are
# the pairs that were run before an environment could appear in CONFIGS with several pairs, so that their existing runs
# keep their names. Do not change these: a changed pair would be named like (and mixed up with) the existing runs.
# Every other pair, including any pair of an environment not listed here, gets the _a<alpha>_g<discount> part.
UNSUFFIXED_HPARAMS = {
    'cube-double-play-singletask-task1-v0': ('3000', '0.99'),
    'cube-double-play-singletask-task2-v0': ('1000', '0.99'),
    'cube-triple-play-singletask-task1-v0': ('300', '0.99'),
    'antmaze-large-navigate-singletask-task1-v0': ('10', '0.99'),
    'antmaze-large-navigate-singletask-task2-v0': ('100', '0.995'),
}

# Online steps of the runs from before the online steps could differ per configuration. Configurations with these online
# steps have no _<N>on part in their names, so that the existing runs keep their names. Do not change this.
BASE_ONLINE_STEPS = 1000000

# Online steps (including warm start steps) of the configurations without their own: the environment's in
# ENV_ONLINE_STEPS ({environment name pattern: online steps}, shell-style wildcards), or DEFAULT_ONLINE_STEPS.
DEFAULT_ONLINE_STEPS = 1000000
ENV_ONLINE_STEPS = {
    'cube-triple-play-*': 3000000,
}

# Number of transitions in the offline dataset, as {environment name pattern: size} (shell-style wildcards). An
# environment must match exactly one pattern, so that its replay buffer can hold the dataset and all online data.
DATASET_SIZES = {
    'cube-double-play-*': 1000000,
    'cube-triple-play-*': 3000000,
    'antmaze-large-navigate-*': 1000000,
}
# Default --buffer_size of main.py. --buffer_size is passed only when a job needs a larger buffer.
DEFAULT_BUFFER_SIZE = 2000000

# Slurm resources of jobs with more than BASE_ONLINE_STEPS online steps (others get DEFAULT_JOB_RESOURCES). A run of
# cube-triple-play-task2 with 1M offline and 3M online steps took about 30 h.
DEFAULT_JOB_RESOURCES = {'time': '48:00:00', 'mem': '32G'}
LONG_JOB_RESOURCES = {'time': '96:00:00', 'mem': '64G'}

# Trains all networks (actor, BC flow, critic, and dynamics model) only on online data during online fine-tuning.
ONLINE_BUFFER_FLAGS = [
    '--actor_finetuning_buffer=online',
    '--bc_finetuning_buffer=online',
    '--critic_finetuning_buffer=online',
    '--dynamics_finetuning_buffer=online',
]

# Arm name -> flags passed to main.py. An arm's --utd_ratio replaces the --utd_ratio of this script.
ARMS = {
    'combined': [],
    'combined_frz-bc': ['--agent.freeze_bc_online=True'],
    'combined_frz-dyn': ['--agent.freeze_dynamics_online=True'],
    'combined_frz-bc-dyn': ['--agent.freeze_bc_online=True', '--agent.freeze_dynamics_online=True'],
    'combined_frz-critic': ['--agent.freeze_critic_online=True'],
    'combined_frz-actor': ['--agent.freeze_actor_online=True'],
    # Default FQL behavior: no planner for data collection and evaluation (H=0, N=1). The dynamics model is still
    # trained, but it never affects the actions, and its loss does not change the FQL updates.
    'combined_no-plan': [],
    # Best-of-N by Q without model rollouts (H=0, N=32): the planner scores N one-step-policy actions with Q(s, a) and
    # takes the best one, so the dynamics model never affects the actions.
    'combined_no-rollout': [],
    'online': ONLINE_BUFFER_FLAGS,
    # Online data only for the networks that are not frozen during online fine-tuning.
    'online_frz-bc': ONLINE_BUFFER_FLAGS + ['--agent.freeze_bc_online=True'],
    'online_frz-dyn': ONLINE_BUFFER_FLAGS + ['--agent.freeze_dynamics_online=True'],
    'online_frz-bc-dyn': ONLINE_BUFFER_FLAGS + ['--agent.freeze_bc_online=True', '--agent.freeze_dynamics_online=True'],
    'online_frz-critic': ONLINE_BUFFER_FLAGS + ['--agent.freeze_critic_online=True'],
    'online_frz-actor': ONLINE_BUFFER_FLAGS + ['--agent.freeze_actor_online=True'],
    # Like combined_no-plan and combined_no-rollout (see ARM_PLAN_SETTINGS), with online data only.
    'online_no-plan': ONLINE_BUFFER_FLAGS,
    'online_no-rollout': ONLINE_BUFFER_FLAGS,
    # **{f'online_wu{k}k': ONLINE_BUFFER_FLAGS + [f'--warmup_steps={k * 1000}'] for k in [5, 10, 20, 40, 80, 160, 320]},
    # Actor and critic on online data only; BC flow and dynamics model on the combined buffer.
    # 'mixed_online-ac': [
    #     '--actor_finetuning_buffer=online',
    #     '--critic_finetuning_buffer=online',
    #     '--bc_finetuning_buffer=combined',
    #     '--dynamics_finetuning_buffer=combined',
    # ],
    # Dynamics model on online data only; actor, BC flow, and critic on the combined buffer.
    # 'mixed_online-dyn': ['--dynamics_finetuning_buffer=online'],
    # RLPD-style sampling: every batch (of all networks) is half offline dataset, half online data.
    # 'balanced': ['--balanced_sampling=1'],
    # 'balanced_utd4': ['--balanced_sampling=1', '--utd_ratio=4'],
    # RLPD-style sampling whose offline half comes from a fixed anchor subset of the offline dataset (chosen with the
    # seed): <pct>% of its episodes (ep) or transitions (tr). The names are short so that run groups fit in 64 characters
    # and so are also added as W&B tags (setup_wandb leaves out longer tags).
    # **{
    #     f'balanced_anc-{unit[:2]}-{pct}pct': [
    #         '--balanced_sampling=1',
    #         f'--anchor_fraction={pct / 100}',
    #         f'--anchor_unit={unit}',
    #     ]
    #     for unit in ['episodes', 'transitions']
    #     for pct in [1, 3, 10, 30]
    # },
}
# Arms with their own (planning horizon H, number of candidates N) instead of (--plan_horizon, --plan_samples). With
# (0, 1), the arm acts with the one-step policy instead of the planner.
ARM_PLAN_SETTINGS = {
    'combined_no-plan': (0, 1),
    'combined_no-rollout': (0, 32),
    'online_no-plan': (0, 1),
    'online_no-rollout': (0, 32),
}

SCRIPT_TEMPLATE = """#!/bin/bash

#SBATCH --output={repo_dir}/slurm_logs/%x_%j.out
#SBATCH --error={repo_dir}/slurm_logs/%x_%j.err

#SBATCH --time={time}
#SBATCH --mem={mem}
#SBATCH --partition=gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
# Nodes in excluded_nodes.txt.
{exclude_directive}

# Print Slurm job info
echo "===== Slurm job info ====="
echo "Job: ${{SLURM_JOB_NAME}} (${{SLURM_JOB_ID}})"
echo "Node(s): ${{SLURM_JOB_NODELIST}} (running on $(hostname))"
echo "Started: $(date)"
echo "SBATCH directives:"
grep '^#SBATCH' "$0" | sed 's/^#SBATCH /    /'
echo "CUDA_VISIBLE_DEVICES: ${{CUDA_VISIBLE_DEVICES:-<unset>}}"
nvidia-smi -L 2>/dev/null
echo "=========================="

export MUJOCO_GL=osmesa  # To enable headless rendering

# Freezing and fine-tuning buffer ablation (generated by submit_freeze_and_buffer_sweep.py).
cd {repo_dir}/
source .venv/bin/activate
unset LD_LIBRARY_PATH  # use .venv's own CUDA libs, not text-planning's from ~/.bashrc
export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin  # MuJoCo 2.1.0 for mujoco_py (needed by D4RL)
export MUJOCO_PY_FORCE_CPU=1  # Use mujoco_py's CPU build on GPU nodes (only D4RL physics needs it; no rendering)
export TMPDIR=/cs/data/people/svangaru/tmp  # Node-local /ltmp can be full
mkdir -p "$TMPDIR"
python main.py \\
    --agent={agent} \\
    --env_name={env_name} \\
    --offline_steps={offline_steps} \\
    --online_steps={online_steps} \\
    --utd_ratio={utd_ratio} \\
    --agent.alpha={alpha} \\
    --agent.discount={discount} \\
    --agent.plan_horizon={plan_horizon} \\
    --agent.plan_samples={plan_samples} \\{planner_flags}
    --save_subdir=sweeps/{sweep_name} \\
    --run_group={run_group} \\
    --seed={seed}{extra_flags}
"""


def get_default_online_steps(env_name):
    """Return the online steps of the environment's configurations without their own: the environment's in
    ENV_ONLINE_STEPS, or DEFAULT_ONLINE_STEPS."""
    steps = [steps for pattern, steps in ENV_ONLINE_STEPS.items() if fnmatch.fnmatch(env_name, pattern)]
    assert len(steps) <= 1, f'{env_name} matches more than one pattern of ENV_ONLINE_STEPS.'
    return steps[0] if steps else DEFAULT_ONLINE_STEPS


def get_configs():
    """Return CONFIGS as (environment, alpha, discount, online steps), filling in the online steps where none is given
    (see get_default_online_steps)."""
    configs = []
    for config in CONFIGS:
        assert len(config) in (3, 4), f'A configuration must be (env, alpha, discount[, online steps]): {config}'
        env_name, alpha, discount = config[:3]
        online_steps = int(config[3]) if len(config) == 4 else get_default_online_steps(env_name)
        float(alpha), float(discount)  # Check that the hyperparameters are numbers.
        assert online_steps > 0, f'The arms only differ in online fine-tuning (online steps must be positive): {config}'
        configs.append((env_name, alpha, discount, online_steps))
    return configs


def format_steps(steps):
    """Return a short name of a number of steps (e.g., 3m for 3000000 and 500k for 500000)."""
    if steps % 1000000 == 0:
        return f'{steps // 1000000}m'
    if steps % 1000 == 0:
        return f'{steps // 1000}k'
    return str(steps)


def get_config_name(env_name, alpha, discount, online_steps):
    """Return the configuration's part of its run groups and script names: <env>[_a<alpha>_g<discount>][_<N>on]."""
    config_name = get_env_tag(env_name)
    unsuffixed = UNSUFFIXED_HPARAMS.get(env_name)
    if unsuffixed is None or (float(alpha), float(discount)) != tuple(map(float, unsuffixed)):
        config_name += f'_a{alpha}_g{discount}'
    if online_steps != BASE_ONLINE_STEPS:
        config_name += f'_{format_steps(online_steps)}on'
    return config_name


def get_buffer_size(env_name, online_steps):
    """Return the replay buffer size that holds the environment's offline dataset and all online data."""
    sizes = [size for pattern, size in DATASET_SIZES.items() if fnmatch.fnmatch(env_name, pattern)]
    assert len(sizes) == 1, f'{env_name} must match exactly one pattern of DATASET_SIZES (matches {len(sizes)}).'
    return max(DEFAULT_BUFFER_SIZE, sizes[0] + online_steps)


def check_run_config(run_dir, alpha, discount, online_steps):
    """Raise an error if the run in run_dir (from its flags.json) was trained with a different alpha, discount, offline
    steps, or online steps than the job whose run group it is in."""
    flags_path = os.path.join(run_dir, 'flags.json')
    if not os.path.exists(flags_path):
        return
    with open(flags_path, 'r') as f:
        run_flags = json.load(f)
    agent_config = run_flags.get('agent', {})
    run_values = {
        'alpha': agent_config.get('alpha'),
        'discount': agent_config.get('discount'),
        'offline_steps': run_flags.get('offline_steps'),
        'online_steps': run_flags.get('online_steps'),
    }
    job_values = {
        'alpha': float(alpha),
        'discount': float(discount),
        'offline_steps': FLAGS.offline_steps,
        'online_steps': online_steps,
    }
    if run_values != job_values:
        raise ValueError(
            f'{run_dir} was trained with {run_values}, but this job (with the same run group) is for {job_values}. '
            'Check UNSUFFIXED_HPARAMS, BASE_ONLINE_STEPS, and --offline_steps.'
        )


def main(_):
    configs = get_configs()
    config_names = [get_config_name(*config) for config in configs]
    assert len(set(config_names)) == len(config_names), f'A configuration appears more than once: {config_names}'
    for env_name, _, _, online_steps in configs:
        get_buffer_size(env_name, online_steps)  # Check that the dataset size is known.
    min_online_steps = min(online_steps for _, _, _, online_steps in configs)
    for arm_name, arm_flags in ARMS.items():
        for flag in arm_flags:
            if flag.startswith('--warmup_steps='):
                warmup_steps = int(flag.split('=')[1])
                assert warmup_steps < min_online_steps, f'Arm {arm_name} warms up for all online steps.'

    agent_name = os.path.splitext(os.path.basename(FLAGS.agent))[0]
    script_dir = os.path.join(REPO_DIR, 'slurm_scripts', 'generated', FLAGS.sweep_name)
    os.makedirs(script_dir, exist_ok=True)
    if not FLAGS.dry_run:
        os.makedirs(os.path.join(REPO_DIR, 'slurm_logs'), exist_ok=True)

    queued_job_names = set() if FLAGS.force else get_queued_job_names()
    jobs = list(itertools.product(configs, ARMS.items(), FLAGS.seeds))
    num_skipped = 0
    for (env_name, alpha, discount, online_steps), (arm_name, arm_flags), seed in jobs:
        config_name = get_config_name(env_name, alpha, discount, online_steps)
        run_group = f'{FLAGS.run_group_prefix}_{config_name}_{arm_name}'
        script_name = f'train_{agent_name}_{config_name}_{arm_name}_sd{seed}.sh'
        script_path = os.path.join(script_dir, script_name)

        # Skip jobs that already completed or are pending or running (unless --force).
        if not FLAGS.force:
            run_group_dir = os.path.join(REPO_DIR, 'exp', 'fql', 'sweeps', FLAGS.sweep_name, run_group)
            completed_run = find_completed_run(run_group_dir, seed)
            if completed_run is not None:
                check_run_config(completed_run, alpha, discount, online_steps)
                print(f'[skip: completed] {script_name} ({completed_run})')
                num_skipped += 1
                continue
            if script_name in queued_job_names:
                print(f'[skip: pending or running] {script_name}')
                num_skipped += 1
                continue

        if os.path.exists(script_path):
            logging.warning('Overwriting existing script %s.', script_path)

        arm_utd_flags = [flag for flag in arm_flags if flag.startswith('--utd_ratio=')]
        utd_ratio = arm_utd_flags[-1].split('=')[1] if arm_utd_flags else FLAGS.utd_ratio
        arm_flags = [flag for flag in arm_flags if not flag.startswith('--utd_ratio=')]
        # This script sets --buffer_size itself (from DATASET_SIZES), instead of ENV_EXTRA_FLAGS. --extra_flags come
        # last, so they can still override it.
        env_flags = [
            flag for flag in get_env_extra_flags(env_name, agent_name) if not flag.startswith('--buffer_size=')
        ]
        buffer_size = get_buffer_size(env_name, online_steps)
        buffer_flags = [f'--buffer_size={buffer_size}'] if buffer_size > DEFAULT_BUFFER_SIZE else []
        extra_flags = arm_flags + env_flags + buffer_flags + FLAGS.extra_flags.split()
        resources = LONG_JOB_RESOURCES if online_steps > BASE_ONLINE_STEPS else DEFAULT_JOB_RESOURCES
        plan_horizon, plan_samples = ARM_PLAN_SETTINGS.get(arm_name, (FLAGS.plan_horizon, FLAGS.plan_samples))
        use_planner = (plan_horizon, plan_samples) != (0, 1)
        script = SCRIPT_TEMPLATE.format(
            exclude_directive=get_exclude_directive(),
            repo_dir=REPO_DIR,
            time=resources['time'],
            mem=resources['mem'],
            agent=FLAGS.agent,
            env_name=env_name,
            offline_steps=FLAGS.offline_steps,
            online_steps=online_steps,
            utd_ratio=utd_ratio,
            alpha=alpha,
            discount=discount,
            plan_horizon=plan_horizon,
            plan_samples=plan_samples,
            planner_flags='\n    --collect_with_planner \\\n    --eval_with_planner \\' if use_planner else '',
            sweep_name=FLAGS.sweep_name,
            run_group=run_group,
            seed=seed,
            extra_flags=''.join(f' \\\n    {flag}' for flag in extra_flags),
        )
        with open(script_path, 'w') as f:
            f.write(script)
        os.chmod(script_path, 0o755)

        if FLAGS.dry_run:
            print(f'[dry run] {script_path}')
        else:
            result = subprocess.run(['sbatch', script_path], check=True, capture_output=True, text=True)
            print(f'{result.stdout.strip()} ({script_path})')

    num_jobs = len(jobs) - num_skipped
    print(f'{num_jobs} jobs {"written" if FLAGS.dry_run else "submitted"}, {num_skipped} skipped (of {len(jobs)}).')


if __name__ == '__main__':
    app.run(main)
