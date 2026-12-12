"""Generate and submit Slurm scripts for the freezing and fine-tuning buffer ablation of fql_plan (offline-to-online).

For each (configuration, arm, seed) in the cartesian product, one script is written to
slurm_scripts/generated/<sweep_name>/. Each job trains fql_plan from scratch (offline_steps offline + online_steps
online, with utd_ratio updates per online step). Online data are collected and evaluations are run with the planner
(H=plan_horizon, N=plan_samples). The arms only differ in online fine-tuning:
- combined*: all networks are trained on the combined buffer (offline dataset + online data), optionally with some
  networks frozen (--agent.freeze_*_online). combined_no-plan acts with the one-step policy (H=0, N=1, as in FQL)
  instead of the planner, and combined_no-rollout picks the best of 32 one-step-policy actions by Q (H=0, N=32).
- online / online_wu*: all networks (including the dynamics model) are trained only on online data, optionally after a
  warm start (--warmup_steps) that only collects data. The warm start counts toward online_steps. online_frz-*
  instead freeze some networks (--agent.freeze_*_online) and train the others only on online data.
- mixed_*: some networks are trained only on online data and the others on the combined buffer.
- balanced*: RLPD-style sampling (--balanced_sampling); every batch of all networks is half offline dataset, half
  online data. balanced_utd4 also uses 4 updates per online step. balanced_anc-<ep|tr>-<pct>pct samples the offline
  half only from a fixed anchor with <pct>% of the offline dataset's episodes (ep) or transitions (tr)
  (--anchor_fraction, --anchor_unit).

Each (configuration, arm) gets its own run group, <run_group_prefix>_<env>[_a<alpha>_g<discount>]_<arm>, so that its
seeds are grouped together on disk (exp/fql/sweeps/<sweep_name>/<run_group>/) and in W&B. An environment can appear in
CONFIGS several times with different (alpha, discount). The _a<alpha>_g<discount> part is left out only for the
environment's pair in UNSUFFIXED_HPARAMS (the runs from before several pairs per environment were allowed).

Example:
    python submit_freeze_and_buffer_sweep.py --dry_run
"""

import itertools
import json
import os
import subprocess

from absl import app, flags, logging

from utils.sweep_utils import find_completed_run, get_env_extra_flags, get_env_tag, get_queued_job_names

FLAGS = flags.FLAGS

flags.DEFINE_list('seeds', ['0'], 'Training seeds.')
flags.DEFINE_string('agent', 'agents/fql_plan.py', 'Agent config file (--agent).')
flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('online_steps', 1000000, 'Number of online steps (including warm start steps).')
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

# (environment, alpha, discount). Environment-specific flags (e.g., q_agg, buffer_size) come from ENV_EXTRA_FLAGS in
# utils/sweep_utils.py.
CONFIGS = [
    # ('cube-double-play-singletask-task1-v0', '3000', '0.99'),
    # ('cube-double-play-singletask-task2-v0', '1000', '0.99'),
    ('cube-double-play-singletask-task3-v0', '1000', '0.995'),
    ('cube-double-play-singletask-task4-v0', '1000', '0.995'),
    ('cube-double-play-singletask-task5-v0', '1000', '0.995'),
    # ('cube-triple-play-singletask-task1-v0', '300', '0.99'),
    # ('antmaze-large-navigate-singletask-task1-v0', '10', '0.99'),
    # ('antmaze-large-navigate-singletask-task2-v0', '100', '0.995'),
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
    # 'combined_frz-bc-dyn': ['--agent.freeze_bc_online=True', '--agent.freeze_dynamics_online=True'],
    'combined_frz-critic': ['--agent.freeze_critic_online=True'],
    # 'combined_frz-actor': ['--agent.freeze_actor_online=True'],
    # Default FQL behavior: no planner for data collection and evaluation (H=0, N=1). The dynamics model is still
    # trained, but it never affects the actions, and its loss does not change the FQL updates.
    'combined_no-plan': [],
    # Best-of-N by Q without model rollouts (H=0, N=32): the planner scores N one-step-policy actions with Q(s, a) and
    # takes the best one, so the dynamics model never affects the actions.
    'combined_no-rollout': [],
    'online': ONLINE_BUFFER_FLAGS,
    # Online data only for the networks that are not frozen during online fine-tuning.
    # 'online_frz-bc': ONLINE_BUFFER_FLAGS + ['--agent.freeze_bc_online=True'],
    # 'online_frz-dyn': ONLINE_BUFFER_FLAGS + ['--agent.freeze_dynamics_online=True'],
    'online_frz-bc-dyn': ONLINE_BUFFER_FLAGS + ['--agent.freeze_bc_online=True', '--agent.freeze_dynamics_online=True'],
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
ARM_PLAN_SETTINGS = {'combined_no-plan': (0, 1), 'combined_no-rollout': (0, 32)}

SCRIPT_TEMPLATE = """#!/bin/bash

#SBATCH --output={repo_dir}/slurm_logs/%x_%j.out
#SBATCH --error={repo_dir}/slurm_logs/%x_%j.err

#SBATCH --time=48:00:00
#SBATCH --mem=32G
#SBATCH --partition=gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
# Every job on gpu2601 has failed immediately (exit code 0:53, no logs).
#SBATCH --exclude=gpu2601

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


def get_config_name(env_name, alpha, discount):
    """Return the configuration's part of its run groups and script names: <env>[_a<alpha>_g<discount>]."""
    env_tag = get_env_tag(env_name)
    unsuffixed = UNSUFFIXED_HPARAMS.get(env_name)
    if unsuffixed is not None and (float(alpha), float(discount)) == tuple(map(float, unsuffixed)):
        return env_tag
    return f'{env_tag}_a{alpha}_g{discount}'


def check_run_hparams(run_dir, alpha, discount):
    """Raise an error if the run in run_dir (from its flags.json) was trained with a different alpha or discount."""
    flags_path = os.path.join(run_dir, 'flags.json')
    if not os.path.exists(flags_path):
        return
    with open(flags_path, 'r') as f:
        agent_config = json.load(f).get('agent', {})
    run_hparams = (agent_config.get('alpha'), agent_config.get('discount'))
    if run_hparams != (float(alpha), float(discount)):
        raise ValueError(
            f'{run_dir} has (alpha, discount) = {run_hparams}, but its run group is for ({alpha}, {discount}). '
            'Check UNSUFFIXED_HPARAMS.'
        )


def main(_):
    assert FLAGS.online_steps > 0, 'The arms only differ in online fine-tuning (--online_steps must be positive).'
    for _, alpha, discount in CONFIGS:
        float(alpha), float(discount)  # Check that the hyperparameters are numbers.
    config_names = [get_config_name(*config) for config in CONFIGS]
    assert len(set(config_names)) == len(config_names), f'A configuration appears more than once: {config_names}'
    for arm_name, arm_flags in ARMS.items():
        for flag in arm_flags:
            if flag.startswith('--warmup_steps='):
                warmup_steps = int(flag.split('=')[1])
                assert warmup_steps < FLAGS.online_steps, f'Arm {arm_name} warms up for all online steps.'

    agent_name = os.path.splitext(os.path.basename(FLAGS.agent))[0]
    script_dir = os.path.join(REPO_DIR, 'slurm_scripts', 'generated', FLAGS.sweep_name)
    os.makedirs(script_dir, exist_ok=True)
    if not FLAGS.dry_run:
        os.makedirs(os.path.join(REPO_DIR, 'slurm_logs'), exist_ok=True)

    queued_job_names = set() if FLAGS.force else get_queued_job_names()
    jobs = list(itertools.product(CONFIGS, ARMS.items(), FLAGS.seeds))
    num_skipped = 0
    for (env_name, alpha, discount), (arm_name, arm_flags), seed in jobs:
        config_name = get_config_name(env_name, alpha, discount)
        run_group = f'{FLAGS.run_group_prefix}_{config_name}_{arm_name}'
        script_name = f'train_{agent_name}_{config_name}_{arm_name}_sd{seed}.sh'
        script_path = os.path.join(script_dir, script_name)

        # Skip jobs that already completed or are pending or running (unless --force).
        if not FLAGS.force:
            run_group_dir = os.path.join(REPO_DIR, 'exp', 'fql', 'sweeps', FLAGS.sweep_name, run_group)
            completed_run = find_completed_run(run_group_dir, seed)
            if completed_run is not None:
                check_run_hparams(completed_run, alpha, discount)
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
        extra_flags = arm_flags + get_env_extra_flags(env_name) + FLAGS.extra_flags.split()
        plan_horizon, plan_samples = ARM_PLAN_SETTINGS.get(arm_name, (FLAGS.plan_horizon, FLAGS.plan_samples))
        use_planner = (plan_horizon, plan_samples) != (0, 1)
        script = SCRIPT_TEMPLATE.format(
            repo_dir=REPO_DIR,
            agent=FLAGS.agent,
            env_name=env_name,
            offline_steps=FLAGS.offline_steps,
            online_steps=FLAGS.online_steps,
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
