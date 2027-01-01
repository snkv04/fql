"""Generate and submit Slurm scripts for the freezing and fine-tuning buffer ablation of the planning agents
(offline-to-online fql_plan, iql_plan, and td3_plan; also ifql_plan, with --agents=ifql_plan).

Each (agent, configuration, seed) has two stages:
1. One offline job trains all networks on the offline dataset for offline_steps steps and saves checkpoints. At every
   evaluation step, it evaluates the same networks in each of the modes (see get_plan_modes): with the default planner
   (eval.csv), without planning (eval_no-plan.csv), and without rollouts (eval_no-rollout.csv).
2. One online job per arm resumes from the offline job's last checkpoint and trains for the configuration's online steps.
   Slurm starts it only after the offline job succeeds (--dependency=afterok), and cancels it if the offline job fails.
   Its logs start with the offline job's: train.csv, and the evaluations in the arm's own mode. All arms with the same
   mode thus have exactly the same offline curve.

The arms are <buffer>[_<variant>] for each buffer and variant in the agent's VARIANTS:
- Buffer: 'combined' trains all networks on the offline dataset and the online data, and 'online' only on the online data.
- Variant: frz-* freezes some networks during online fine-tuning (--agent.freeze_*_online), no-plan acts with the policy
  instead of the planner (H=0, N=1), and no-rollout picks the best of plan_samples policy actions by Q, without the
  dynamics model (H=0, N=plan_samples). Both apply to evaluation and online data collection. For ifql_plan, no-plan is
  the BC flow, and no-rollout is IFQL's policy.

iql_plan and td3_plan start with a warm start (WARMUP_STEPS) that only collects data, for both buffers, and add Gaussian
noise to the collected actions (COLLECTION_TEMPERATURES). The warm start counts toward the online steps.

Scripts are written to slurm_scripts/generated/<sweep_name>/. The run groups are
<run_group_prefix>_<agent>_<env>_a<alpha>_g<discount>[_<N>on]_<arm> (or ..._g<discount>_offline for the offline job;
agents without an alpha have no _a<alpha>), so that seeds are grouped together on disk
(exp/fql/sweeps/<sweep_name>/<run_group>/) and in W&B. The _<N>on part (e.g., _3mon) is left out for DEFAULT_ONLINE_STEPS online steps.

Jobs that already completed, or are pending or running, are skipped, so running the script again only submits what is
missing (and reuses the offline runs). Jobs use the code in the repository at the time they start, so do not edit it while
jobs are pending.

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
    get_queued_jobs,
)

FLAGS = flags.FLAGS

flags.DEFINE_list('agents', ['fql_plan', 'iql_plan', 'td3_plan'], 'Agents to run (keys of CONFIGS).')
flags.DEFINE_list('seeds', ['0'], 'Training seeds.')
flags.DEFINE_list(
    'envs',
    None,
    'Environments to run, as patterns with shell-style wildcards (e.g., "cube-double-*,antsoccer-*"; default: all in '
    'CONFIGS).',
)
flags.DEFINE_list(
    'arms', None, 'Online arms to run, as <buffer>[_<variant>] (e.g., "online,online_frz-bc"; default: all arms).'
)
flags.DEFINE_list('discounts', None, 'Discounts to run (e.g., "0.99"; default: all in CONFIGS).')
flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer(
    'online_steps', None, 'Number of online steps of all configurations (default: see get_online_steps).'
)
flags.DEFINE_integer('warmup_steps', None, 'Warm start steps of the agents in WARMUP_STEPS (default: their value there).')
flags.DEFINE_integer('utd_ratio', 1, 'Update-to-data ratio during online fine-tuning.')
flags.DEFINE_integer('plan_horizon', 10, 'Planning horizon H for online data collection and evaluation.')
flags.DEFINE_integer('plan_samples', 32, 'Number of planning candidates N for online data collection and evaluation.')
flags.DEFINE_integer(
    'offline_save_interval', 100000, 'Checkpoint interval of the offline jobs (must divide --offline_steps).'
)
flags.DEFINE_string('run_group_prefix', 'freeze-buffer', 'Prefix of the run groups.')
flags.DEFINE_string(
    'extra_flags', '', 'Additional flags passed to main.py in every job (e.g., "--eval_interval=200000").'
)
flags.DEFINE_string(
    'sweep_name',
    'freeze_and_buffer_shared_sweep',
    'Name of the sweep: folder of the generated scripts (slurm_scripts/generated/<sweep_name>/) and of the runs '
    '(exp/fql/sweeps/<sweep_name>/<run_group>/).',
)
flags.DEFINE_enum('cluster', 'cs', ['cs', 'oscar'], 'Slurm cluster to submit to (key of CLUSTERS).')
flags.DEFINE_bool('dry_run', False, 'Whether to only write the scripts without submitting them with sbatch.')
flags.DEFINE_bool(
    'force',
    False,
    'Whether to also submit jobs (including offline jobs) that already completed (a run of the seed with timing.json in '
    'the run group) or that are pending or running in Slurm (a job with the same name). Otherwise, these are skipped.',
)

REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# Agent -> configurations (environment, alpha or None if it has none, discount). Environment-specific flags (e.g., q_agg
# and network sizes) come from utils/sweep_utils.py, except --buffer_size, which this script sets from DATASET_SIZES and the online steps.
CONFIGS = {
    'fql_plan': [
        ('antmaze-large-navigate-singletask-task1-v0', '10', '0.995'),
        ('cube-double-play-singletask-task2-v0', '1000', '0.995'),
        ('antsoccer-arena-navigate-singletask-task4-v0', '30', '0.995'),
    ],
    # cube-double has two discounts to compare (see --discounts).
    'ifql_plan': [
        ('antmaze-large-navigate-singletask-task1-v0', None, '0.99'),
        ('cube-double-play-singletask-task2-v0', None, '0.99'),
        ('cube-double-play-singletask-task2-v0', None, '0.995'),
        ('antsoccer-arena-navigate-singletask-task4-v0', None, '0.995'),
    ],
    'iql_plan': [
        ('antmaze-large-navigate-singletask-task1-v0', '0.03', '0.99'),
        ('cube-double-play-singletask-task2-v0', '0.3', '0.99'),
    ],
    'td3_plan': [
        ('antmaze-large-navigate-singletask-task1-v0', '3', '0.99'),
        ('cube-double-play-singletask-task2-v0', '100', '0.99'),
    ],
}
# Run all 5 tasks of each environment, with the hyperparameters of its default task.
CONFIGS = {
    agent: [
        (f'{env.split("-task")[0]}-task{task}-v0', alpha, discount)
        for env, alpha, discount in configs
        for task in range(1, 6)
    ]
    for agent, configs in CONFIGS.items()
}

# Agent -> flags passed to main.py in all of its jobs.
AGENT_FLAGS = {
    'fql_plan': [],
    'ifql_plan': [],
    'iql_plan': ['--agent.actor_loss=ddpgbc'],
    'td3_plan': [],
}

# Agent -> --collection_temperature, which multiplies the agent's own noise std (1 for iql_plan with const_std=True, and
# actor_noise=0.2 for td3_plan). Both give a std of 0.1, during and after the warm start. fql_plan has no such noise.
COLLECTION_TEMPERATURES = {'iql_plan': '0.1', 'td3_plan': '0.5'}

# Agent -> number of initial online steps that only collect data (0 for agents that are not listed).
WARMUP_STEPS = {'iql_plan': 40000, 'td3_plan': 40000}

# Online steps (including warm start steps) of the environments in ENV_ONLINE_STEPS ({environment name pattern: online
# steps}, shell-style wildcards), and of all others.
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
    'antsoccer-arena-navigate-*': 1000000,
}
# Default --buffer_size of main.py. --buffer_size is passed only when a job needs a larger buffer.
DEFAULT_BUFFER_SIZE = 2000000

# Cluster -> its settings in the Slurm scripts. The nodes in excluded_nodes.txt are those of 'cs'.
CLUSTERS = {
    'cs': {
        'partition': 'gpus',
        'tmpdir': '/cs/data/people/svangaru/tmp  # Node-local /ltmp can be full',
        'setup': '',
        'exclude_nodes': True,
    },
    'oscar': {
        'partition': '3090-gcondo',
        'tmpdir': '/users/svangaru/scratch/tmp',
        # Provides libOSMesa for MUJOCO_GL=osmesa (dm_control imports OpenGL). It extends LD_LIBRARY_PATH, so it must be
        # loaded after the template sets that.
        'setup': 'module load mesa/25.0.5-2kqs\n',
        'exclude_nodes': False,
    },
}

# Slurm resources of jobs with more than DEFAULT_ONLINE_STEPS online steps (others get DEFAULT_JOB_RESOURCES).
DEFAULT_JOB_RESOURCES = {'time': '48:00:00', 'mem': '32G'}
LONG_JOB_RESOURCES = {'time': '96:00:00', 'mem': '64G'}

# Buffer name -> flags. Agents other than fql_plan use the actor's buffer for all networks, but the flags have to agree.
BUFFERS = {
    buffer: [f'--{network}_finetuning_buffer={buffer}' for network in ['actor', 'bc', 'critic', 'dynamics']]
    for buffer in ['combined', 'online']
}


def freeze(*networks):
    """Return the flags that freeze the networks during online fine-tuning."""
    return [f'--agent.freeze_{network}_online=True' for network in networks]


# Agent -> variant name -> flags ('': the default planner with nothing frozen). Freezing a critic or td3_plan's actor also
# freezes its target network.
VARIANTS = {
    'fql_plan': {
        '': [],
        'frz-critic': freeze('critic'),
        'frz-actor': freeze('actor'),
        'frz-bc': freeze('bc'),
        'frz-dyn': freeze('dynamics'),
        'frz-bc-dyn': freeze('bc', 'dynamics'),
        'frz-fql': freeze('bc', 'actor', 'critic'),  # Only the dynamics model is trained.
        'no-plan': [],
        'no-plan_frz-bc': freeze('bc'),
        'no-rollout': [],
        'no-rollout_frz-bc': freeze('bc'),
    },
    'ifql_plan': {
        '': [],
        'frz-critic': freeze('critic'),  # Also freezes V.
        'frz-bc': freeze('bc'),
        'frz-dyn': freeze('dynamics'),
        'frz-bc-dyn': freeze('bc', 'dynamics'),
        'no-plan': [],
        'no-rollout': [],
    },
    'iql_plan': {
        '': [],
        # The value network (V) is still trained, but only the critic's loss uses it, so this acts like freezing both.
        'frz-critic': freeze('critic'),
        'frz-actor': freeze('actor'),
        'frz-v': freeze('value'),
        'frz-dyn': freeze('dynamics'),
        'frz-iql': freeze('actor', 'critic', 'value'),  # Only the dynamics model is trained.
        'no-plan': [],
        'no-rollout': [],
    },
    'td3_plan': {
        '': [],
        'frz-critic': freeze('critic'),
        'frz-actor': freeze('actor'),
        'frz-dyn': freeze('dynamics'),
        'frz-td3bc': freeze('actor', 'critic'),  # Only the dynamics model is trained.
        'no-plan': [],
        'no-rollout': [],
    },
}

SCRIPT_TEMPLATE = """#!/bin/bash

#SBATCH --output={repo_dir}/slurm_logs/%x_%j.out
#SBATCH --error={repo_dir}/slurm_logs/%x_%j.err

#SBATCH --time={time}
#SBATCH --mem={mem}
#SBATCH --partition={partition}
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
{setup}export MUJOCO_PY_FORCE_CPU=1  # Use mujoco_py's CPU build on GPU nodes (only D4RL physics needs it; no rendering)
export TMPDIR={tmpdir}
mkdir -p "$TMPDIR"
{find_checkpoint}python main.py \\
    {main_flags}
"""

# Part of the online jobs' scripts that finds the offline run. A requeued offline job has several run folders, so only a
# completed one (with timing.json, as in find_completed_run) is used. It waits for up to 2 minutes, since a file that was
# just written on another node may not be visible yet.
FIND_CHECKPOINT_TEMPLATE = """
# Find the completed offline run to resume from.
for _ in $(seq 12); do
    TIMING_PATH=$(ls -d {offline_run_pattern}/timing.json 2>/dev/null | head -n 1)
    [ -n "$TIMING_PATH" ] && break
    sleep 10
done
if [ -z "$TIMING_PATH" ]; then
    echo "No completed offline run matches {offline_run_pattern}" >&2
    exit 1
fi
RESTORE_PATH=$(dirname "$TIMING_PATH")
echo "Resuming from $RESTORE_PATH"

"""


def get_online_steps(env_name):
    """Return the online steps in the environment: --online_steps, or its steps in ENV_ONLINE_STEPS, or
    DEFAULT_ONLINE_STEPS."""
    if FLAGS.online_steps is not None:
        return FLAGS.online_steps
    steps = [steps for pattern, steps in ENV_ONLINE_STEPS.items() if fnmatch.fnmatch(env_name, pattern)]
    assert len(steps) <= 1, f'{env_name} matches more than one pattern of ENV_ONLINE_STEPS.'
    return steps[0] if steps else DEFAULT_ONLINE_STEPS


def get_warmup_steps(agent_name):
    """Return the warm start steps of the agent (--warmup_steps replaces those in WARMUP_STEPS)."""
    if agent_name in WARMUP_STEPS and FLAGS.warmup_steps is not None:
        return FLAGS.warmup_steps
    return WARMUP_STEPS.get(agent_name, 0)


def get_buffer_size(env_name, online_steps):
    """Return the replay buffer size that holds the environment's offline dataset and all online data."""
    sizes = [size for pattern, size in DATASET_SIZES.items() if fnmatch.fnmatch(env_name, pattern)]
    assert len(sizes) == 1, f'{env_name} must match exactly one pattern of DATASET_SIZES (matches {len(sizes)}).'
    return max(DEFAULT_BUFFER_SIZE, sizes[0] + online_steps)


def format_steps(steps):
    """Return a short name of a number of steps (e.g., 3m for 3000000 and 500k for 500000)."""
    if steps % 1000000 == 0:
        return f'{steps // 1000000}m'
    if steps % 1000 == 0:
        return f'{steps // 1000}k'
    return str(steps)


def get_plan_modes():
    """Return {mode: (planning horizon H, number of candidates N)}, where '' is the default planner."""
    return {
        '': (FLAGS.plan_horizon, FLAGS.plan_samples),
        'no-plan': (0, 1),
        'no-rollout': (0, FLAGS.plan_samples),
    }


def get_plan_mode(variant):
    """Return the variant's mode (a key of get_plan_modes): the part before '_', unless it is a frz-* variant."""
    mode = variant.split('_')[0]
    return mode if mode in get_plan_modes() else ''


def get_arm_name(buffer, variant):
    return f'{buffer}_{variant}' if variant else buffer


def get_run_group_dir(run_group):
    return os.path.join(REPO_DIR, 'exp', 'fql', 'sweeps', FLAGS.sweep_name, run_group)


def check_run_config(run_dir, expected):
    """Raise an error if the settings of the run in run_dir (from its flags.json) differ from the expected ones, which
    are given as {flag name: value}, with 'agent.<name>' for agent settings."""
    with open(os.path.join(run_dir, 'flags.json'), 'r') as f:
        run_flags = json.load(f)
    for name, value in expected.items():
        run_value = run_flags['agent'].get(name[len('agent.') :]) if name.startswith('agent.') else run_flags.get(name)
        if run_value != value:
            raise ValueError(
                f'{run_dir} was run with {name}={run_value}, but this sweep (with the same run group) needs {value}. Use '
                'another --sweep_name.'
            )


def write_script(script_path, main_flags, resources, find_checkpoint=''):
    """Write the Slurm script that runs main.py with the flags."""
    if os.path.exists(script_path):
        logging.warning('Overwriting existing script %s.', script_path)
    cluster = CLUSTERS[FLAGS.cluster]
    script = SCRIPT_TEMPLATE.format(
        partition=cluster['partition'],
        tmpdir=cluster['tmpdir'],
        setup=cluster['setup'],
        exclude_directive=get_exclude_directive() if cluster['exclude_nodes'] else '',
        repo_dir=REPO_DIR,
        find_checkpoint=find_checkpoint,
        main_flags=' \\\n    '.join(main_flags),
        **resources,
    )
    with open(script_path, 'w') as f:
        f.write(script)
    os.chmod(script_path, 0o755)


def submit(script_path, dependency=None):
    """Submit the script with sbatch and return its job ID (None in a dry run). With a dependency (a job ID), the job only
    starts after that job succeeds, and is cancelled if that job fails."""
    dependency_note = '' if dependency is None else f' [after job {dependency}]'
    if FLAGS.dry_run:
        print(f'[dry run] {script_path}{dependency_note}')
        return None
    args = ['sbatch', '--parsable']
    if dependency is not None:
        args += [f'--dependency=afterok:{dependency}', '--kill-on-invalid-dep=yes']
    result = subprocess.run([*args, script_path], check=True, capture_output=True, text=True)
    job_id = int(result.stdout.strip().split(';')[0])  # <job ID>[;<cluster>]
    print(f'Submitted job {job_id}{dependency_note} ({script_path})')
    return job_id


def main(_):
    for agent_name in FLAGS.agents:
        assert agent_name in CONFIGS, f'Unknown agent {agent_name} (supported: {list(CONFIGS)}).'
        for env_name, _, _ in CONFIGS[agent_name]:
            assert get_warmup_steps(agent_name) < get_online_steps(env_name), 'The warm start must end before training.'
    known_arms = {get_arm_name(b, v) for agent_name in FLAGS.agents for b in BUFFERS for v in VARIANTS[agent_name]}
    unknown_arms = set(FLAGS.arms or []) - known_arms
    assert not unknown_arms, f'Unknown arms {sorted(unknown_arms)} (supported: {sorted(known_arms)}).'
    assert FLAGS.offline_steps % FLAGS.offline_save_interval == 0, (
        '--offline_save_interval must divide --offline_steps, so that the last step has a checkpoint.'
    )

    script_dir = os.path.join(REPO_DIR, 'slurm_scripts', 'generated', FLAGS.sweep_name)
    os.makedirs(script_dir, exist_ok=True)
    if not FLAGS.dry_run:
        os.makedirs(os.path.join(REPO_DIR, 'slurm_logs'), exist_ok=True)

    queued_jobs = {} if FLAGS.force else get_queued_jobs()
    counts = dict(offline=0, online=0, skipped_offline=0, skipped_online=0)

    def find_existing(stage, script_name, run_group, seed, expected):
        """Return (completed run folder or None, ID of the pending or running job or None), and report them.

        Existing jobs are counted as skipped for the stage ('offline' or 'online').
        """
        if FLAGS.force:
            return None, None
        completed_run = find_completed_run(get_run_group_dir(run_group), seed)
        job_id = queued_jobs.get(script_name)
        if completed_run is not None:
            check_run_config(completed_run, expected)
            print(f'[skip: completed] {script_name} ({completed_run})')
        elif job_id is not None:
            print(f'[skip: pending or running] {script_name} (job {job_id})')
        else:
            return None, None
        counts[f'skipped_{stage}'] += 1
        return completed_run, job_id

    jobs = [
        (agent_name, *config)
        for agent_name in FLAGS.agents
        for config in CONFIGS[agent_name]
        if FLAGS.envs is None or any(fnmatch.fnmatch(config[0], pattern) for pattern in FLAGS.envs)
        if FLAGS.discounts is None or config[2] in FLAGS.discounts
    ]
    assert jobs, f'Nothing in CONFIGS matches --envs={FLAGS.envs} and --discounts={FLAGS.discounts}.'
    for (agent_name, env_name, alpha, discount), seed in itertools.product(jobs, FLAGS.seeds):
        online_steps = get_online_steps(env_name)
        warmup_steps = get_warmup_steps(agent_name)
        buffer_size = get_buffer_size(env_name, online_steps)
        alpha_tag = '' if alpha is None else f'_a{alpha}'
        config_name = f'{agent_name}_{get_env_tag(env_name)}{alpha_tag}_g{discount}'

        # Flags and expected settings of both the offline and the online jobs.
        common_flags = [
            f'--agent=agents/{agent_name}.py',
            f'--env_name={env_name}',
            f'--seed={seed}',
            f'--save_subdir=sweeps/{FLAGS.sweep_name}',
            f'--offline_steps={FLAGS.offline_steps}',
            *([] if alpha is None else [f'--agent.alpha={alpha}']),
            f'--agent.discount={discount}',
            *AGENT_FLAGS[agent_name],
            *(f for f in get_env_extra_flags(env_name, agent_name) if not f.startswith('--buffer_size=')),
        ]
        expected = {
            'agent.agent_name': agent_name,
            'env_name': env_name,
            'offline_steps': FLAGS.offline_steps,
            **({} if alpha is None else {'agent.alpha': float(alpha)}),
            'agent.discount': float(discount),
        }
        if agent_name in COLLECTION_TEMPERATURES:
            common_flags.append(f'--collection_temperature={COLLECTION_TEMPERATURES[agent_name]}')
            expected['collection_temperature'] = float(COLLECTION_TEMPERATURES[agent_name])

        # Stage 1: offline job, evaluated in all modes.
        extra_evals = [f'{mode}:{h}:{n}' for mode, (h, n) in get_plan_modes().items() if mode]
        offline_group = f'{FLAGS.run_group_prefix}_{config_name}_offline'
        script_name = f'train_{config_name}_offline_sd{seed}.sh'
        offline_expected = {
            **expected,
            'online_steps': 0,
            'extra_evals': extra_evals,
            'agent.plan_horizon': FLAGS.plan_horizon,
            'agent.plan_samples': FLAGS.plan_samples,
        }
        offline_run, offline_job_id = find_existing('offline', script_name, offline_group, seed, offline_expected)
        if offline_run is None and offline_job_id is None:
            script_path = os.path.join(script_dir, script_name)
            write_script(
                script_path,
                [
                    *common_flags,
                    f'--run_group={offline_group}',
                    f'--agent.plan_horizon={FLAGS.plan_horizon}',
                    f'--agent.plan_samples={FLAGS.plan_samples}',
                    '--eval_with_planner',
                    f'--extra_evals={",".join(extra_evals)}',
                    *FLAGS.extra_flags.split(),
                    # These come after --extra_flags, since the online jobs depend on them.
                    '--online_steps=0',
                    f'--save_interval={FLAGS.offline_save_interval}',
                ],
                DEFAULT_JOB_RESOURCES,
            )
            offline_job_id = submit(script_path)
            counts['offline'] += 1

        # Folder of the offline run, which is only known if the run has completed. Otherwise, it is found when the online
        # job starts, from the ID of the offline job (or from any completed run of the seed in a dry run).
        if offline_run is not None:
            offline_run_pattern = offline_run
            dependency = None
        else:
            job_part = '*' if offline_job_id is None else f'*_job{offline_job_id}'
            offline_run_pattern = os.path.join(get_run_group_dir(offline_group), f'{job_part}_sd{int(seed):03d}')
            dependency = '<offline job>' if offline_job_id is None else offline_job_id

        # Stage 2: one online job per arm.
        online_config_name = config_name
        if online_steps != DEFAULT_ONLINE_STEPS:
            online_config_name += f'_{format_steps(online_steps)}on'
        for (buffer, buffer_flags), (variant, variant_flags) in itertools.product(
            BUFFERS.items(), VARIANTS[agent_name].items()
        ):
            arm_name = get_arm_name(buffer, variant)
            if FLAGS.arms is not None and arm_name not in FLAGS.arms:
                continue
            run_group = f'{FLAGS.run_group_prefix}_{online_config_name}_{arm_name}'
            script_name = f'train_{online_config_name}_{arm_name}_sd{seed}.sh'
            plan_mode = get_plan_mode(variant)
            plan_horizon, plan_samples = get_plan_modes()[plan_mode]
            arm_expected = {
                **expected,
                'online_steps': online_steps,
                'warmup_steps': warmup_steps,
                'agent.plan_horizon': plan_horizon,
                'agent.plan_samples': plan_samples,
            }
            if find_existing('online', script_name, run_group, seed, arm_expected) != (None, None):
                continue

            script_path = os.path.join(script_dir, script_name)
            # As in needs_planner of agents/planning.py (not imported, since it needs JAX).
            use_planner = agent_name == 'ifql_plan' or (plan_horizon, plan_samples) != (0, 1)
            write_script(
                script_path,
                [
                    *common_flags,
                    f'--run_group={run_group}',
                    f'--online_steps={online_steps}',
                    f'--warmup_steps={warmup_steps}',
                    f'--utd_ratio={FLAGS.utd_ratio}',
                    f'--agent.plan_horizon={plan_horizon}',
                    f'--agent.plan_samples={plan_samples}',
                    *(['--collect_with_planner', '--eval_with_planner'] if use_planner else []),
                    *buffer_flags,
                    *variant_flags,
                    *([f'--buffer_size={buffer_size}'] if buffer_size > DEFAULT_BUFFER_SIZE else []),
                    *FLAGS.extra_flags.split(),
                    '--restore_path="$RESTORE_PATH"',
                    f'--restore_epoch={FLAGS.offline_steps}',
                    f'--restored_eval_file={f"eval_{plan_mode}.csv" if plan_mode else "eval.csv"}',
                ],
                LONG_JOB_RESOURCES if online_steps > DEFAULT_ONLINE_STEPS else DEFAULT_JOB_RESOURCES,
                find_checkpoint=FIND_CHECKPOINT_TEMPLATE.format(offline_run_pattern=offline_run_pattern),
            )
            submit(script_path, dependency)
            counts['online'] += 1

    print(
        f'{counts["offline"]} offline and {counts["online"]} online jobs {"written" if FLAGS.dry_run else "submitted"}, '
        f'{counts["skipped_offline"]} offline and {counts["skipped_online"]} online jobs skipped.'
    )


if __name__ == '__main__':
    app.run(main)
