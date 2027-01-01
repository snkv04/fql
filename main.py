import os
import platform

import csv
import glob
import json
import pickle
import random
import time
from collections import defaultdict

import imageio
import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags, logging
from ml_collections import config_flags

from agents import agents
from agents.planning import GAUSSIAN_PLAN_AGENTS, PLAN_AGENTS, get_plan_kwargs, needs_planner
from envs.env_utils import make_env_and_datasets
from utils.datasets import Dataset, ReplayBuffer
from utils.evaluation import evaluate, flatten
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import (
    CsvLogger,
    Timer,
    get_exp_name,
    get_flag_dict,
    get_wandb_video,
    save_timing_plot,
    setup_wandb,
)

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_enum('wandb_mode', 'online', ['online', 'offline'], 'W&B mode (offline: do not upload the run).')
flags.DEFINE_string('env_name', 'cube-double-play-singletask-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string(
    'save_subdir', '', 'Subfolder of <save_dir>/<project>/ for the run group (e.g., the sweep name; empty: none).'
)
flags.DEFINE_string(
    'restore_path',
    None,
    'Run directory (or a glob matching exactly one) to resume from: training continues at step --restore_epoch + 1, and '
    'the rows of its train.csv and eval.csv up to --restore_epoch are copied into this run\'s logs.',
)
flags.DEFINE_integer('restore_epoch', None, 'Step of the checkpoint to resume from (params_<restore_epoch>.pkl).')
flags.DEFINE_string(
    'restored_eval_file',
    'eval.csv',
    'File of the restored run (see --restore_path) whose rows up to --restore_epoch are copied into this run\'s eval.csv. '
    'Use eval_<name>.csv for a mode of the restored run\'s --extra_evals, if this run evaluates in that mode.',
)

flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('online_steps', 0, 'Number of online steps.')
flags.DEFINE_integer('buffer_size', 2000000, 'Replay buffer size.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 100000, 'Saving interval.')

flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 3, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_bool('save_eval_data', False, 'Save evaluation trajectories and videos to save_dir.')
flags.DEFINE_bool(
    'accurate_profiling',
    False,
    'Whether to wait for each (asynchronous) agent update to finish inside its timed section, so that the time/update '
    'profiling metrics include the update\'s GPU time. This makes training slightly slower. Otherwise, the GPU time of '
    'updates is counted in the next timed section that waits for a result (e.g., act, log, or eval).',
)
flags.DEFINE_bool(
    'eval_with_planner',
    False,
    'Evaluate a planning agent (fql_plan, ifql_plan, iql_plan, or td3_plan) with its planner (replanning at every step) '
    'instead of its policy. The candidates of iql_plan and td3_plan are the policy\'s deterministic action and actions with noise '
    'of --collection_temperature. Requires '
    '--agent.plan_horizon > 0 or --agent.plan_samples > 1, and --agent.plan_execute_steps=1.',
)
flags.DEFINE_list(
    'extra_evals',
    [],
    'Additional ways to evaluate a planning agent at every evaluation step, as <name>:<plan_horizon>:<plan_samples> (e.g., '
    '"no-plan:0:1,no-rollout:0:32"; 0:1 uses the policy without the planner, or the BC flow for '
    'ifql_plan). The results are saved in eval_<name>.csv '
    '(and in W&B as evaluation_<name>/*). They do not affect training, or the usual evaluation in eval.csv.',
)
flags.DEFINE_bool(
    'collect_with_planner',
    False,
    'Collect online data with the planner of a planning agent (replanning at every step) instead of its policy. Uses '
    'the same planning setting as --eval_with_planner, but all candidates of iql_plan and td3_plan have noise. Requires '
    '--agent.plan_horizon > 0 or --agent.plan_samples > 1, and --agent.plan_execute_steps=1.',
)

flags.DEFINE_float('p_aug', None, 'Probability of applying image augmentation.')
flags.DEFINE_integer('frame_stack', None, 'Number of frames to stack.')
flags.DEFINE_integer(
    'balanced_sampling',
    0,
    'Whether to use balanced (half offline, half online) sampling for online fine-tuning, mainly for RLPD. '
    'Overrides the *_finetuning_buffer flags.',
)
flags.DEFINE_float(
    'anchor_fraction',
    1.0,
    'With --balanced_sampling, the offline half of each batch is sampled from a fixed "anchor" subset with this '
    'fraction of the offline dataset, chosen once with --seed (1: the whole dataset). Ignored without '
    '--balanced_sampling.',
)
flags.DEFINE_enum(
    'anchor_unit',
    'episodes',
    ['episodes', 'transitions'],
    'Whether the anchor subset (--anchor_fraction) consists of randomly chosen whole episodes or transitions.',
)
flags.DEFINE_integer(
    'utd_ratio',
    1,
    'Update-to-data ratio during online fine-tuning: number of updates (of all networks) per environment step.',
)
flags.DEFINE_integer(
    'warmup_steps',
    0,
    'Number of initial online steps (WSRL warm start) that only collect data with the pre-trained policy, '
    'without updating the agent.',
)
flags.DEFINE_float(
    'collection_temperature',
    None,
    'Action sampling temperature for online data collection. It multiplies the standard deviation of the exploration '
    'noise: 1 for IQL with const_std=True, and actor_noise for ReBRAC and TD3 (whose target action noise is not '
    'affected). With the planner of iql_plan or td3_plan, it is the temperature of the candidates\' noise in both data '
    'collection and evaluation. Unused by flow policies (e.g., FQL and FQL-plan). (default: the value for the agent '
    'in DEFAULT_COLLECTION_TEMPERATURES, or 1 for other agents).',
)
flags.DEFINE_float(
    'warmup_collection_temperature',
    None,
    'Like --collection_temperature, but for the warmup steps (--warmup_steps) only. 0 collects the warmup data without '
    'noise, as in evaluation. Must equal --collection_temperature when planning (default: --collection_temperature).',
)
finetuning_buffer_names = ['offline', 'combined', 'online']
flags.DEFINE_enum(
    'actor_finetuning_buffer',
    'combined',
    finetuning_buffer_names,
    'Buffer for the actor batch during online fine-tuning. For non-FQL agents, this batch is used for all updates.',
)
flags.DEFINE_enum(
    'bc_finetuning_buffer',
    'combined',
    finetuning_buffer_names,
    'Buffer for the FQL BC flow batch during online fine-tuning.',
)
flags.DEFINE_enum(
    'critic_finetuning_buffer',
    'combined',
    finetuning_buffer_names,
    'Buffer for the FQL critic batch during online fine-tuning.',
)
flags.DEFINE_enum(
    'dynamics_finetuning_buffer',
    None,
    finetuning_buffer_names,
    'Buffer for the fql_plan dynamics model batch during online fine-tuning (default: --actor_finetuning_buffer).',
)

config_flags.DEFINE_config_file('agent', 'agents/fql.py', lock_config=False)

# Agent name -> default of --collection_temperature (1 for agents that are not listed). The temperature is not the std
# of the collection noise, but a multiplier of the agent's own std:
#     noise std = temperature * (agent's std at temperature 1).
# These defaults give both agents a noise std of 0.1, as in the TD3+BC paper:
DEFAULT_COLLECTION_TEMPERATURES = {
    'iql': 0.1,  # 0.1 * 1.0 (std of the policy with const_std=True) = 0.1.
    # 0.5 * 0.2 (default actor_noise) = 0.1. We lower the temperature instead of actor_noise, because actor_noise is also
    # the std of the target policy smoothing noise in the critic update, which should stay at 0.2.
    'td3': 0.5,
}
DEFAULT_COLLECTION_TEMPERATURES['iql_plan'] = DEFAULT_COLLECTION_TEMPERATURES['iql']
DEFAULT_COLLECTION_TEMPERATURES['td3_plan'] = DEFAULT_COLLECTION_TEMPERATURES['td3']

# Agents that share FQL's update signature and online fine-tuning options.
FQL_AGENTS = ['fql', 'fql_plan']


def update_agent(agent, batch, config, i, bc_batch=None, critic_batch=None, dynamics_batch=None):
    """Update the agent on a batch and return the new agent and update info.

    For FQL (and FQL-plan), the BC flow and critic are trained on `bc_batch` and `critic_batch` (default: `batch`), and
    FQL-plan's dynamics model on `dynamics_batch` (default: `batch`). Other agents only use `batch`.
    """
    if config['agent_name'] in FQL_AGENTS:
        logging.info(f'Update step {i}')
        return agent.update(batch, bc_batch=bc_batch, critic_batch=critic_batch, dynamics_batch=dynamics_batch)
    if config['agent_name'] in ['rebrac', 'td3', 'td3_plan']:
        # ReBRAC and TD3 update the actor only every `actor_freq` steps.
        return agent.update(batch, full_update=(i % config['actor_freq'] == 0))
    return agent.update(batch)


def use_planner_for(flag_name, config):
    """Return whether to select actions with the agent's planner for the given flag (--eval_with_planner or
    --collect_with_planner), after checking that the agent's planning setting supports it.

    The planner replans at every step, so it requires plan_execute_steps=1. With plan_horizon=0 and plan_samples=1, the
    planner would only use the policy (with the usual noise in data collection), so the policy is used directly instead
    (with the same RNG usage as without the flag). For ifql_plan, this setting is the BC flow instead of the policy, so
    it does use the planner.
    """
    if not FLAGS[flag_name].value:
        return False
    if config['agent_name'] not in PLAN_AGENTS:
        raise ValueError(
            f'--{flag_name} requires a planning agent ({", ".join(PLAN_AGENTS)}), but got {config["agent_name"]}.'
        )
    # The planner uses --collection_temperature for all data collection and evaluation.
    if FLAGS.warmup_collection_temperature != FLAGS.collection_temperature:
        raise ValueError(
            f'--{flag_name} requires --warmup_collection_temperature ({FLAGS.warmup_collection_temperature}) to equal '
            f'--collection_temperature ({FLAGS.collection_temperature}).'
        )
    if config['plan_execute_steps'] != 1:
        raise ValueError(
            f'--{flag_name} replans at every step, so it requires --agent.plan_execute_steps=1, but got '
            f'--agent.plan_execute_steps={config["plan_execute_steps"]}. (eval_plan.py can evaluate saved checkpoints '
            f'with plan_execute_steps > 1.)'
        )
    if not needs_planner(config['agent_name'], config['plan_horizon'], config['plan_samples']):
        logging.warning(
            f'--{flag_name} is set with --agent.plan_horizon=0 and --agent.plan_samples=1, so the planner is not used '
            f'(it would only use the policy).'
        )
        return False
    if config['agent_name'] in GAUSSIAN_PLAN_AGENTS and FLAGS.collection_temperature == 0:
        logging.warning(f'--{flag_name} has no effect with --collection_temperature=0 (all candidates are the same).')
    return True


def get_anchor_idxs(dataset, fraction, unit, seed):
    """Return the indices of a random subset with `fraction` of the dataset's episodes or transitions.

    The subset is chosen with its own random generator (seeded with `seed`), so it is the same for all runs with the
    same seed and does not change the global random state.
    """
    rng = np.random.default_rng(seed)
    if unit == 'transitions':
        num_anchor = max(1, round(fraction * dataset.size))
        return np.sort(rng.choice(dataset.size, num_anchor, replace=False))
    num_episodes = len(dataset.initial_locs)
    episodes = np.sort(rng.choice(num_episodes, max(1, round(fraction * num_episodes)), replace=False))
    return np.concatenate([np.arange(dataset.initial_locs[e], dataset.terminal_locs[e] + 1) for e in episodes])


def get_extra_evals(config):
    """Return the (name, agent config overrides, whether to use the planner) of each mode in --extra_evals."""
    extra_evals = []
    for extra_eval in FLAGS.extra_evals:
        assert config['agent_name'] in PLAN_AGENTS, f'--extra_evals requires a planning agent ({", ".join(PLAN_AGENTS)}).'
        name, horizon, num_samples = extra_eval.split(':')
        horizon, num_samples = int(horizon), int(num_samples)
        assert horizon >= 0 and num_samples >= 1, f'Invalid planning setting in --extra_evals: {extra_eval}'
        overrides = dict(plan_horizon=horizon, plan_samples=num_samples, plan_execute_steps=1)
        extra_evals.append((name, overrides, needs_planner(config['agent_name'], horizon, num_samples)))
    names = [name for name, _, _ in extra_evals]
    assert all(names) and len(set(names)) == len(names), f'--extra_evals needs unique, nonempty names: {names}'
    return extra_evals


def run_extra_evals(agent, i, eval_env, config, extra_evals, extra_eval_loggers, timer):
    """Evaluate the agent in each mode of `extra_evals` (see get_extra_evals), and log the results at step `i`."""
    for name, overrides, use_planner in extra_evals:
        with timer('eval'):
            eval_info, _, _ = evaluate(
                agent=agent.replace(config=agent.config.copy(overrides)),
                env=eval_env,
                config=config,
                num_eval_episodes=FLAGS.eval_episodes,
                eval_temperature=FLAGS.collection_temperature if use_planner else 0,
                use_planner=use_planner,
            )
            wandb.log({f'evaluation_{name}/{k}': v for k, v in eval_info.items()}, step=i)
            # The columns are named as in eval.csv, so that a run in this mode can copy them (--restored_eval_file).
            extra_eval_loggers[name].log({f'evaluation/{k}': v for k, v in eval_info.items()}, step=i)


def run_eval(agent, i, eval_env, config, eval_logger, timer, use_planner):
    """Evaluate the agent on `eval_env`, and log (and optionally save) the results at step `i`."""
    with timer('eval'):
        renders = []
        eval_metrics = {}
        eval_info, trajs, cur_renders = evaluate(
            agent=agent,
            env=eval_env,
            config=config,
            num_eval_episodes=FLAGS.eval_episodes,
            num_video_episodes=FLAGS.video_episodes,
            video_frame_skip=FLAGS.video_frame_skip,
            eval_temperature=FLAGS.collection_temperature if use_planner else 0,
            use_planner=use_planner,
        )
        renders.extend(cur_renders)
        for k, v in eval_info.items():
            eval_metrics[f'evaluation/{k}'] = v

        if FLAGS.video_episodes > 0:
            video = get_wandb_video(renders=renders)
            eval_metrics['video'] = video

        wandb.log(eval_metrics, step=i)
        eval_logger.log(eval_metrics, step=i)

        # Save evaluation trajectories and videos.
        if FLAGS.save_eval_data:
            eval_dir = os.path.join(FLAGS.save_dir, 'eval')
            os.makedirs(eval_dir, exist_ok=True)
            with open(os.path.join(eval_dir, f'trajs_{i}.pkl'), 'wb') as f:
                pickle.dump(trajs, f)
            # Use cur_renders, since get_wandb_video pads and adds borders to the entries of renders.
            if len(cur_renders) > 0:
                video_dir = os.path.join(eval_dir, f'videos_{i}')
                os.makedirs(video_dir, exist_ok=True)
                for j, render in enumerate(cur_renders):
                    imageio.mimwrite(os.path.join(video_dir, f'episode_{j}.mp4'), render, fps=15, macro_block_size=1)


def log_copied_rows_to_wandb(paths, max_step):
    """Log the rows with step <= `max_step` of the CSV logs to W&B, in the order of their steps."""
    metrics = defaultdict(dict)
    for path in paths:
        if os.path.exists(path):
            with open(path, 'r', newline='') as f:
                for row in csv.DictReader(f):
                    metrics[int(row.pop('step'))].update({k: float(v) for k, v in row.items() if v != ''})
    for step in sorted(step for step in metrics if step <= max_step):
        wandb.log(metrics[step], step=step)


def resume_from_checkpoint(agent, config, train_logger, eval_logger):
    """Resume training from the checkpoint params_<--restore_epoch>.pkl of the run in --restore_path.

    The run continues at the step after the checkpoint. Its logs start with the rows of the restored run's train.csv and
    eval.csv (or --restored_eval_file) up to the checkpoint, so that they cover the whole run, as if it had not been
    interrupted. These rows are also logged to W&B.

    Returns:
        The restored agent, the first step to train, and the steps of the eval.csv rows copied from the restored run.
    """
    epoch = FLAGS.restore_epoch
    total_steps = FLAGS.offline_steps + FLAGS.online_steps
    assert epoch is not None, '--restore_path requires --restore_epoch.'
    assert 0 < epoch < total_steps, f'--restore_epoch={epoch} leaves no steps to train out of {total_steps}.'

    # Find the restored run's directory (--restore_path may be a glob).
    run_dirs = glob.glob(FLAGS.restore_path)
    assert len(run_dirs) == 1, f'--restore_path matches {len(run_dirs)} directories: {run_dirs}'
    run_dir = run_dirs[0]

    # Check that the restored run has the same environment, agent, and seed.
    with open(os.path.join(run_dir, 'flags.json'), 'r') as f:
        run_flags = json.load(f)
    assert FLAGS.env_name == run_flags['env_name'], f'The restored run is on {run_flags["env_name"]}.'
    assert config['agent_name'] == run_flags['agent']['agent_name'], (
        f'The restored run is of {run_flags["agent"]["agent_name"]}.'
    )
    assert FLAGS.seed == run_flags['seed'], f'The restored run has seed {run_flags["seed"]}.'

    # Restore the agent (networks, optimizer states, and RNG).
    agent = restore_agent(agent, run_dir, epoch)

    # Copy the logged rows up to the checkpoint.
    copied_eval_steps = []
    if os.path.exists(os.path.join(run_dir, 'train.csv')):
        train_logger.prefill(os.path.join(run_dir, 'train.csv'), max_step=epoch)
    eval_path = os.path.join(run_dir, FLAGS.restored_eval_file)
    if os.path.exists(eval_path):
        copied_eval_steps = eval_logger.prefill(eval_path, max_step=epoch)
    else:
        # A run without evaluations has no eval.csv, but another file is only given if it should exist.
        assert FLAGS.restored_eval_file == 'eval.csv', f'--restored_eval_file does not exist: {eval_path}'
    log_copied_rows_to_wandb([train_logger.path, eval_logger.path], max_step=epoch)

    print(f'Resuming at step {epoch + 1} from {run_dir}.')
    return agent, epoch + 1, copied_eval_steps


def resolve_default_flags_for_logging():
    """Replace the unset (None) collection temperatures in FLAGS with their defaults.

    This has to be called before the flags are logged, so that W&B and flags.json have the values that the run uses
    instead of None. The run itself also reads these values from FLAGS.
    """
    if FLAGS.collection_temperature is None:
        FLAGS.collection_temperature = DEFAULT_COLLECTION_TEMPERATURES.get(FLAGS.agent['agent_name'], 1.0)
    if FLAGS.warmup_collection_temperature is None:
        FLAGS.warmup_collection_temperature = FLAGS.collection_temperature


def main(_):
    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed)
    resolve_default_flags_for_logging()
    setup_wandb(project='fql', group=FLAGS.run_group, name=exp_name, mode=FLAGS.wandb_mode)

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.save_subdir, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f, indent=4)
        f.write('\n')

    # Make environment and datasets.
    config = FLAGS.agent
    env, eval_env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, frame_stack=FLAGS.frame_stack)
    if FLAGS.video_episodes > 0:
        assert 'singletask' in FLAGS.env_name, 'Rendering is currently only supported for OGBench environments.'
    assert FLAGS.utd_ratio >= 1, 'UTD ratio must be a positive integer.'
    assert FLAGS.collection_temperature >= 0, 'Collection temperature must be nonnegative.'
    assert FLAGS.warmup_collection_temperature >= 0, 'Warmup collection temperature must be nonnegative.'
    assert FLAGS.warmup_steps >= 0, 'Warmup steps must be a nonnegative integer.'
    assert 0 < FLAGS.anchor_fraction <= 1, '--anchor_fraction must be in (0, 1].'
    if FLAGS.dynamics_finetuning_buffer is None:
        FLAGS.dynamics_finetuning_buffer = FLAGS.actor_finetuning_buffer
    elif FLAGS.dynamics_finetuning_buffer != FLAGS.actor_finetuning_buffer:
        assert FLAGS.agent['agent_name'] == 'fql_plan', '--dynamics_finetuning_buffer is only supported for fql_plan.'
        assert not FLAGS.balanced_sampling, '--balanced_sampling overrides --dynamics_finetuning_buffer.'
    if FLAGS.warmup_steps > 0:
        assert FLAGS.balanced_sampling or {
            FLAGS.actor_finetuning_buffer,
            FLAGS.bc_finetuning_buffer,
            FLAGS.critic_finetuning_buffer,
            FLAGS.dynamics_finetuning_buffer,
        } != {'offline'}, 'Warm start requires at least one network to use online data (online or combined buffer).'
    if FLAGS.online_steps > 0:
        assert 'visual' not in FLAGS.env_name, 'Online fine-tuning is currently not supported for visual environments.'

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    # Set up datasets.
    train_dataset = Dataset.create(**train_dataset)
    example_transition = {k: v[0] for k, v in train_dataset.items()}
    online_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
    combined_buffer = ReplayBuffer.create_from_initial_dataset(
        dict(train_dataset), size=max(FLAGS.buffer_size, train_dataset.size + 1)
    )
    finetuning_buffers = dict(offline=train_dataset, combined=combined_buffer, online=online_buffer)
    # Anchor subset of the offline dataset for balanced sampling (None: the whole dataset).
    anchor_idxs = None
    if FLAGS.balanced_sampling and FLAGS.anchor_fraction < 1:
        anchor_idxs = get_anchor_idxs(train_dataset, FLAGS.anchor_fraction, FLAGS.anchor_unit, FLAGS.seed)
        logging.info(
            'Anchor: %d of %d offline transitions (%s, fraction %g).',
            len(anchor_idxs),
            train_dataset.size,
            FLAGS.anchor_unit,
            FLAGS.anchor_fraction,
        )
    # Set p_aug and frame_stack.
    for dataset in [train_dataset, val_dataset, online_buffer, combined_buffer]:
        if dataset is not None:
            dataset.p_aug = FLAGS.p_aug
            dataset.frame_stack = FLAGS.frame_stack
            if config['agent_name'] == 'rebrac':
                dataset.return_next_actions = True

    # Create agent.
    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )
    if config['agent_name'] in PLAN_AGENTS:
        # Normalization statistics of the dynamics model.
        agent = agent.set_dynamics_stats(train_dataset)

    # Evaluate and collect online data with the agent's planner if requested (otherwise, with its policy). Both
    # use the agent's planning setting (plan_horizon, plan_samples, planning_score).
    eval_with_planner = use_planner_for('eval_with_planner', config)
    collect_with_planner = use_planner_for('collect_with_planner', config)
    extra_evals = get_extra_evals(config)
    if FLAGS.collect_with_planner and FLAGS.online_steps == 0:
        logging.warning('--collect_with_planner has no effect without online steps (--online_steps=0).')
    if FLAGS.eval_with_planner and FLAGS.eval_interval == 0:
        logging.warning('--eval_with_planner has no effect without evaluation during training (--eval_interval=0).')

    # Train agent.
    total_steps = FLAGS.offline_steps + FLAGS.online_steps
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    extra_eval_loggers = {name: CsvLogger(os.path.join(FLAGS.save_dir, f'eval_{name}.csv')) for name, _, _ in extra_evals}

    # Resume from a checkpoint, or start from scratch.
    start = 1
    restored_eval_steps = []
    if FLAGS.restore_path is not None:
        agent, start, restored_eval_steps = resume_from_checkpoint(agent, config, train_logger, eval_logger)
    first_time = time.time()
    last_time = time.time()
    # Wall-clock time of the main parts of training (logged as cumulative seconds and fractions of the total time).
    timer = Timer(['buffer_sample', 'update', 'act', 'env_reset', 'env_step', 'buffer_add', 'eval', 'log', 'save'])

    if FLAGS.eval_interval != 0 and start > 1 and start - 1 not in restored_eval_steps:
        # Evaluate the restored agent, which the restored run's eval.csv does not cover.
        run_eval(agent, start - 1, eval_env, config, eval_logger, timer, eval_with_planner)

    step = 0
    done = True
    expl_metrics = dict()
    online_rng = jax.random.PRNGKey(FLAGS.seed)
    for i in tqdm.tqdm(
        range(start, total_steps + 1), initial=start - 1, total=total_steps, smoothing=0.1, dynamic_ncols=True
    ):
        if i <= FLAGS.offline_steps:
            # Offline RL.
            with timer('buffer_sample'):
                batch = train_dataset.sample(config['batch_size'])
            with timer('update'):
                agent, update_info = update_agent(agent, batch, config, i, bc_batch=batch, critic_batch=batch)
                if FLAGS.accurate_profiling:
                    # Wait for the (asynchronous) update, so that it is timed here.
                    jax.block_until_ready(update_info)
        else:
            # Online fine-tuning.
            if i == max(start, FLAGS.offline_steps + 1):
                # First online step of this run (also when resuming from a checkpoint saved during fine-tuning).
                online_overrides = {}
                if config.get('online_alpha') is not None:
                    online_overrides['alpha'] = config['online_alpha']
                if config.get('online_alpha_actor') is not None:
                    online_overrides['alpha_actor'] = config['online_alpha_actor']
                if config['agent_name'] in FQL_AGENTS:
                    if config['online_use_q_loss'] is not None:
                        online_overrides['use_q_loss'] = config['online_use_q_loss']
                # Each agent's config only has the flags of the networks that it can freeze.
                for module_name in ['bc', 'actor', 'critic', 'value', 'dynamics']:
                    if config.get(f'freeze_{module_name}_online', False):
                        online_overrides[f'freeze_{module_name}'] = True
                if online_overrides:
                    # Switch to the online config (the update is re-jitted since the config is static).
                    agent = agent.replace(config=agent.config.copy(online_overrides))

            online_rng, key = jax.random.split(online_rng)

            if done:
                step = 0
                with timer('env_reset'):
                    ob, _ = env.reset()

            # Warm start: only collect data with the pre-trained policy for the first `warmup_steps` online steps.
            in_warmup = i - FLAGS.offline_steps <= FLAGS.warmup_steps

            with timer('act'):
                if collect_with_planner:
                    plan_kwargs = get_plan_kwargs(
                        config['agent_name'], FLAGS.collection_temperature, include_policy_action=False
                    )
                    action = agent.plan_actions(ob, key, **plan_kwargs)[0]
                else:
                    temperature = FLAGS.warmup_collection_temperature if in_warmup else FLAGS.collection_temperature
                    action = agent.sample_actions(observations=ob, temperature=temperature, seed=key)
                action = np.array(action)  # Waits for the action, so that it is timed here.

            with timer('env_step'):
                next_ob, reward, terminated, truncated, info = env.step(action.copy())
            done = terminated or truncated

            if 'antmaze' in FLAGS.env_name and (
                'diverse' in FLAGS.env_name or 'play' in FLAGS.env_name or 'umaze' in FLAGS.env_name
            ):
                # Adjust reward for D4RL antmaze.
                reward = reward - 1.0

            transition = dict(
                observations=ob,
                actions=action,
                rewards=reward,
                terminals=float(done),
                masks=1.0 - terminated,
                next_observations=next_ob,
            )
            with timer('buffer_add'):
                online_buffer.add_transition(transition)
                combined_buffer.add_transition(transition)
            ob = next_ob

            if done:
                expl_metrics = {f'exploration/{k}': np.mean(v) for k, v in flatten(info).items()}

            step += 1

            if in_warmup:
                update_info = dict()

            # Update agent `utd_ratio` times, with fresh batches for each update.
            for _ in range(0 if in_warmup else FLAGS.utd_ratio):
                with timer('buffer_sample'):
                    if FLAGS.balanced_sampling:
                        # Half-and-half sampling from the offline dataset (or its anchor subset)
                        # and the online buffer.
                        if anchor_idxs is None:
                            dataset_batch = train_dataset.sample(config['batch_size'] // 2)
                        else:
                            idxs = anchor_idxs[np.random.randint(len(anchor_idxs), size=config['batch_size'] // 2)]
                            dataset_batch = train_dataset.sample(config['batch_size'] // 2, idxs=idxs)
                        online_batch = online_buffer.sample(config['batch_size'] // 2)
                        batch = {
                            k: np.concatenate([dataset_batch[k], online_batch[k]], axis=0) for k in dataset_batch
                        }
                        bc_batch = batch
                        critic_batch = batch
                        dynamics_batch = batch
                    else:
                        # Sample once per distinct buffer, so networks that use the same buffer share a batch.
                        buffer_names = [
                            FLAGS.actor_finetuning_buffer,
                            FLAGS.bc_finetuning_buffer,
                            FLAGS.critic_finetuning_buffer,
                            FLAGS.dynamics_finetuning_buffer,
                        ]
                        batches = {
                            name: finetuning_buffers[name].sample(config['batch_size'])
                            for name in dict.fromkeys(buffer_names)
                        }
                        batch, bc_batch, critic_batch, dynamics_batch = [batches[name] for name in buffer_names]

                with timer('update'):
                    agent, update_info = update_agent(
                        agent,
                        batch,
                        config,
                        i,
                        bc_batch=bc_batch,
                        critic_batch=critic_batch,
                        dynamics_batch=dynamics_batch,
                    )
                    if FLAGS.accurate_profiling:
                        # Wait for the (asynchronous) update, so that it is timed here.
                        jax.block_until_ready(update_info)

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            with timer('log'):
                train_metrics = {f'training/{k}': v for k, v in update_info.items()}
                if val_dataset is not None:
                    val_batch = val_dataset.sample(config['batch_size'])
                    _, val_info = agent.total_loss(val_batch, grad_params=None)
                    train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
                train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
                train_metrics['time/total_time'] = time.time() - first_time
                for name, total in timer.totals.items():
                    train_metrics[f'time/{name}'] = total
                    train_metrics[f'time/{name}_frac'] = total / train_metrics['time/total_time']
                train_metrics.update(expl_metrics)
                last_time = time.time()
                wandb.log(train_metrics, step=i)
                train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if FLAGS.eval_interval != 0 and (i == 1 or i % FLAGS.eval_interval == 0):
            run_eval(agent, i, eval_env, config, eval_logger, timer, eval_with_planner)
            run_extra_evals(agent, i, eval_env, config, extra_evals, extra_eval_loggers, timer)

        # Save agent.
        if i % FLAGS.save_interval == 0:
            with timer('save'):
                save_agent(agent, FLAGS.save_dir, i)

    # Save a bar graph of the wall-clock time of each section.
    total_time = time.time() - first_time
    timing_plot_path = os.path.join(FLAGS.save_dir, 'timing.png')
    save_timing_plot(
        timer.totals,
        total_time,
        timing_plot_path,
        f'Wall-clock time per section ({FLAGS.run_group}/{exp_name}, total {total_time / 3600:.2f} h)',
    )
    print(f'Saved the timing plot to {timing_plot_path}')

    # Save the wall-clock time (in seconds) of each section, the untimed rest, and the total.
    timing_path = os.path.join(FLAGS.save_dir, 'timing.json')
    with open(timing_path, 'w') as f:
        json.dump(
            dict(
                sections=dict(timer.totals),
                untimed=max(total_time - sum(timer.totals.values()), 0.0),
                total=total_time,
            ),
            f,
            indent=4,
        )
        f.write('\n')
    print(f'Saved the timing totals to {timing_path}')

    train_logger.close()
    eval_logger.close()
    for extra_eval_logger in extra_eval_loggers.values():
        extra_eval_logger.close()


if __name__ == '__main__':
    app.run(main)
