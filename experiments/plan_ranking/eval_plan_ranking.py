"""Compare how fql_plan's planner ranks its candidates with a learned dynamics model and with the real simulator.

For a task of submit_freeze_and_buffer_sweep.py, this evaluates every checkpoint of three runs of a seed: the shared
offline run, and the online-only runs with a frozen BC flow (arm A) and with a frozen BC flow and dynamics model (arm B).
For each checkpoint:

1. The checkpoint's planner plays episodes, and some of the visited states are sampled uniformly (play_episode).
2. At each sampled state, the planner's candidates are scored with every dynamics model in ARM_MODELS (score_with_model):
   the one-step policy acts for H steps in the model, and the score is Q(s_H, a_H), as with planning_score='last'. The
   policy and critic are always the checkpoint's own.
3. The real scores are computed in the same way in the simulator (CandidateSimulator). The noises are the same as in 2, so
   only the dynamics differ. As in the planner, a rollout does not stop at the goal.

The scores are saved to <out_dir>/<env>/sd<seed>/<arm>_<step>.npz, and plotted by plot_plan_ranking.py. Checkpoints that
already have a file with the same settings are skipped.

Example (from the root of the repository):
    python -m experiments.plan_ranking.eval_plan_ranking --env=cube-double-play-task1 --num_workers=12

Locomotion environments (e.g., antsoccer) render a frame when they are created, so they need MUJOCO_GL=egl.
"""

import os
import sys

# Each worker process uses one core. These have to be set before JAX and NumPy are imported.
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['XLA_FLAGS'] = os.environ.get('XLA_FLAGS', '') + ' --xla_cpu_multi_thread_eigen=false'
os.environ.setdefault('MUJOCO_GL', 'disable')
# Gymnasium imports mujoco_py if it is installed, which may compile it. OGBench does not need it.
sys.modules['mujoco_py'] = None

import argparse
import dataclasses
import functools
import glob
import multiprocessing
import re
import time
from collections import defaultdict
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import ogbench

from eval_plan import load_run_flags, make_agent
from experiments.plan_ranking.common import (
    ARM_A,
    ARM_B,
    HPARAMS,
    OFFLINE,
    RESULTS_DIR,
    SWEEP_DIR,
    get_run_dir,
    get_seed_dir,
)
from utils.flax_utils import restore_agent

# Arm -> dynamics models that score its candidates. 'own' is the checkpoint's own model, 'frozen' the one at the end of
# offline training, and 'random' an untrained one.
ARM_MODELS = {
    OFFLINE: ['own', 'random'],
    ARM_A: ['own', 'frozen', 'random'],
    ARM_B: ['own'],  # Its own model is the frozen one (see check_frozen).
}


@dataclasses.dataclass(frozen=True)
class Job:
    """A checkpoint to evaluate."""

    arm: str
    step: int
    run_dir: str
    offline_dir: str  # Run with the frozen dynamics model, at step `offline_step`.
    offline_step: int
    path: str  # Output file.
    episodes: int
    states_per_episode: int
    eval_seed: int

    @property
    def settings(self):
        return [self.episodes, self.states_per_episode, self.eval_seed]

    def is_done(self):
        """Return whether the results exist. Raise an error if they are from other settings."""
        if not os.path.exists(self.path):
            return False
        with np.load(self.path) as data:
            settings = data['settings'].tolist()
        if settings != self.settings:
            raise ValueError(f'{self.path} has other settings ({settings}). Use another --out_dir.')
        return True


@dataclasses.dataclass
class State:
    """A state visited in an episode, with the transition that followed it."""

    step: int
    observation: Any
    action: Any
    next_observation: Any
    data: mujoco.MjData  # Full simulator state (qpos and qvel alone do not reproduce the episode).


# Planner. These functions follow FQLPlanAgent.plan_actions and PlannerMixin.select_plan.


def policy_actions(agent, observations, noises):
    """Return the one-step policy's actions."""
    return jnp.clip(agent.network.select('actor_onestep_flow')(observations, noises), -1, 1)


def policy_values(agent, observations, noises):
    """Return the planner's Q values of the one-step policy's actions."""
    actions = policy_actions(agent, observations, noises)
    return agent.aggregate_plan_qs(agent.network.select('critic')(observations, actions=actions))


jit_policy_actions = jax.jit(policy_actions)
jit_policy_values = jax.jit(policy_values)


@jax.jit
def sample_noises(agent, key):
    """Return the candidates' noises (H + 1, N, action_dim), which are those of plan_actions with this key."""
    shape = (agent.config['plan_samples'], agent.config['action_dim'])
    return jnp.stack([jax.random.normal(k, shape) for k in jax.random.split(key, agent.config['plan_horizon'] + 1)])


@jax.jit
def score_with_model(agent, observation, noises):
    """Return the candidates' scores (N,) with the agent's dynamics model."""
    observations = jnp.repeat(observation[None], noises.shape[1], axis=0)
    for step_noises in noises[:-1]:
        actions = policy_actions(agent, observations, step_noises)
        observations = agent.predict_next_observations(observations, actions)
    return policy_values(agent, observations, noises[-1])


@jax.jit
def compute_dynamics_loss(agent, observations, actions, next_observations):
    """Return the training loss of the agent's dynamics model on the transitions."""
    batch = dict(observations=observations, actions=actions, next_observations=next_observations)
    return agent.dynamics_loss(batch, grad_params=None)[0]


# Simulator.


def get_sim_attrs(env):
    """Return the names of the (unwrapped) environment's attributes with its MjModel and MjData."""
    # OGBench's manipulation environments use _model and _data, and its locomotion environments (Gymnasium's MujocoEnv)
    # model and data.
    return ('_model', '_data') if hasattr(env, '_data') else ('model', 'data')


class CandidateSimulator:
    """Rolls out the planner's candidates in the simulator.

    Every candidate has its own MjData, which the environment is pointed to while it steps that candidate. This leaves the
    environment's own state unchanged.
    """

    def __init__(self, env, num_samples):
        self.env = env.unwrapped
        model_attr, self.data_attr = get_sim_attrs(self.env)
        self.model = getattr(self.env, model_attr)
        self.buffers = [mujoco.MjData(self.model) for _ in range(num_samples)]

    def step(self, data, action):
        """Step the environment from `data` (in place), and return the next observation and whether it is at the goal."""
        env_data = getattr(self.env, self.data_attr)
        setattr(self.env, self.data_attr, data)
        try:
            observation, _, terminated, _, _ = self.env.step(action)
        finally:
            setattr(self.env, self.data_attr, env_data)
        return observation, terminated

    def check_replay(self, state):
        """Check that stepping from the saved state reproduces the episode exactly."""
        data = self.buffers[0]
        mujoco.mj_copyData(data, self.model, state.data)
        observation, _ = self.step(data, state.action)
        assert np.array_equal(observation, state.next_observation), 'The saved simulator state is not exact.'

    def score(self, agent, state, noises):
        """Return the candidates' real scores (N,), whether each was at the goal at some step (N,), and the transitions
        (observations, actions, next observations) of all rollouts."""
        for data in self.buffers:
            mujoco.mj_copyData(data, self.model, state.data)
        observations = np.repeat(np.asarray(state.observation, dtype=np.float32)[None], len(self.buffers), axis=0)
        reached_goal = np.zeros(len(self.buffers), dtype=bool)
        transitions = []
        for step_noises in noises[:-1]:
            actions = np.array(jit_policy_actions(agent, observations, step_noises))
            next_observations = np.empty_like(observations)
            for i, data in enumerate(self.buffers):
                next_observations[i], at_goal = self.step(data, actions[i])
                reached_goal[i] |= at_goal
            transitions.append((observations, actions, next_observations))
            observations = next_observations
        scores = np.array(jit_policy_values(agent, observations, noises[-1]))
        return scores, reached_goal, [np.concatenate(x) for x in zip(*transitions)]


def play_episode(env, agent, seed, key, num_states, rng):
    """Play an episode with the planner.

    Returns:
        A uniform sample of (up to) `num_states` visited states, the episode length, and whether it was successful.
    """
    base = env.unwrapped
    model_attr, data_attr = get_sim_attrs(base)
    np.random.seed(seed)
    observation, _ = env.reset(seed=seed)
    states = []
    done, step = False, 0
    while not done:
        # Reservoir sampling, since the episode length is not known in advance.
        slot = step if step < num_states else rng.integers(step + 1)
        keep = slot < num_states
        if keep:
            model = getattr(base, model_attr)
            data = mujoco.MjData(model)
            mujoco.mj_copyData(data, model, getattr(base, data_attr))
        key, action_key = jax.random.split(key)
        action = np.clip(np.array(agent.plan_actions(observation, action_key)[0]), -1, 1)
        next_observation, _, terminated, truncated, info = env.step(action)
        if keep:
            states[slot : slot + 1] = [State(step, observation, action, next_observation, data)]
        observation = next_observation
        done = terminated or truncated
        step += 1
    return states, step, bool(info['success'])


# Agents and environments (cached, since a worker evaluates several checkpoints).


@functools.lru_cache(maxsize=None)
def get_env(env_name):
    return ogbench.make_env_and_datasets(env_name, env_only=True)


@functools.lru_cache(maxsize=None)
def get_env_and_template(run_dir):
    """Return the environment and an untrained agent of a training run."""
    train_flags, config = load_run_flags(run_dir)
    assert config['agent_name'] == 'fql_plan' and config['planning_score'] == 'last' and config['plan_horizon'] > 0
    env = get_env(train_flags['env_name'])
    example_batch = dict(
        observations=np.zeros((1, *env.observation_space.shape), dtype=np.float32),
        actions=np.zeros((1, *env.action_space.shape), dtype=np.float32),
    )
    return env, make_agent(train_flags, config, example_batch)


def load_agent(run_dir, step):
    """Return the agent of the checkpoint, without its optimizer state (it is not needed, and slows down jitted calls)."""
    _, template = get_env_and_template(run_dir)
    agent = restore_agent(template, glob.escape(run_dir), step)
    return agent.replace(network=agent.network.replace(opt_state=None))


def get_dynamics(agent):
    return agent.network.params['modules_dynamics']


def with_dynamics(agent, dynamics_params):
    """Return the agent with the parameters of another dynamics model."""
    params = {**agent.network.params, 'modules_dynamics': dynamics_params}
    return agent.replace(network=agent.network.replace(params=params))


def get_model_agents(job, agent):
    """Return {model name: agent with this dynamics model} for the models in ARM_MODELS."""
    _, template = get_env_and_template(job.run_dir)
    frozen_dynamics = get_dynamics(load_agent(job.offline_dir, job.offline_step))
    if job.arm == ARM_B:
        is_equal = jax.tree_util.tree_map(np.array_equal, get_dynamics(agent), frozen_dynamics)
        assert jax.tree_util.tree_all(is_equal), f'The dynamics model of {job.run_dir} is not frozen.'
    model_agents = dict(
        own=agent,
        frozen=with_dynamics(agent, frozen_dynamics),
        random=with_dynamics(agent, get_dynamics(template)),
    )
    return {name: model_agents[name] for name in ARM_MODELS[job.arm]}


# Evaluation.


def check_planner_scores(agent, observation, key):
    """Check that the candidate with the best score is the one that the agent's planner executes."""
    noises = sample_noises(agent, key)
    best = np.argmax(score_with_model(agent, observation, noises))
    observations = jnp.repeat(observation[None], noises.shape[1], axis=0)
    action = policy_actions(agent, observations, noises[0])[best]
    planned_action = agent.plan_actions(observation, key)[0]
    assert np.allclose(action, planned_action, atol=1e-5), "The scores are not the planner's."


def evaluate_state(agent, model_agents, simulator, state, key):
    """Return the results of a state: the candidates' real scores and those with each dynamics model."""
    simulator.check_replay(state)
    noises = sample_noises(agent, key)
    real_scores, reached_goal, transitions = simulator.score(agent, state, noises)
    return dict(
        real_scores=real_scores,
        model_scores=[np.array(score_with_model(a, state.observation, noises)) for a in model_agents.values()],
        rollout_losses=[float(compute_dynamics_loss(a, *transitions)) for a in model_agents.values()],
        reached_goal=reached_goal,
        episode_step=state.step,
    )


def save_results(path, results):
    """Save the results, so that an interrupted job does not leave an incomplete file."""
    tmp_path = f'{path}.{os.getpid()}.tmp.npz'
    np.savez_compressed(tmp_path, **{k: np.array(v) for k, v in results.items()})
    os.replace(tmp_path, path)


def evaluate_checkpoint(job):
    """Evaluate a checkpoint (see the module docstring), save the results, and return a message about them."""
    start_time = time.time()
    env, _ = get_env_and_template(job.run_dir)
    agent = load_agent(job.run_dir, job.step)
    model_agents = get_model_agents(job, agent)
    env.reset(seed=job.eval_seed)  # Compiles the simulator's model.
    simulator = CandidateSimulator(env, agent.config['plan_samples'])

    # The same episode seeds and keys are used for every checkpoint.
    rng = np.random.default_rng(job.eval_seed)
    root_key = jax.random.PRNGKey(job.eval_seed)
    results = defaultdict(list)
    for episode in range(job.episodes):
        episode_key, *state_keys = jax.random.split(
            jax.random.fold_in(root_key, episode), 1 + job.states_per_episode
        )
        states, length, success = play_episode(
            env, agent, job.eval_seed + episode, episode_key, job.states_per_episode, rng
        )
        results['episode_length'].append(length)
        results['episode_success'].append(success)
        if episode == 0:
            check_planner_scores(agent, states[0].observation, state_keys[0])
        for state, key in zip(states, state_keys):
            results['episode'].append(episode)
            for k, v in evaluate_state(agent, model_agents, simulator, state, key).items():
                results[k].append(v)

    save_results(job.path, dict(**results, models=list(model_agents), settings=job.settings, run_dir=job.run_dir))
    return (
        f'{job.arm} {job.step}: {len(results["episode"])} states, success {np.mean(results["episode_success"]):.2f}, '
        f'length {np.mean(results["episode_length"]):.0f}, {(time.time() - start_time) / 60:.1f} min'
    )


# Jobs.


def get_checkpoint_steps(run_dir):
    paths = glob.glob(os.path.join(glob.escape(run_dir), 'params_*.pkl'))
    return sorted(int(re.search(r'params_(\d+)\.pkl$', path).group(1)) for path in paths)


def get_jobs(args, seed):
    """Return the checkpoints to evaluate for a training seed, in the order of their steps.

    Episodes get shorter during training, so this starts with the slowest checkpoints.
    """
    run_dirs = {arm: get_run_dir(args.sweep_dir, args.env, args.hparams, arm, seed) for arm in ARM_MODELS}
    offline_step = load_run_flags(run_dirs[OFFLINE])[0]['offline_steps']
    checkpoints = [(arm, step) for arm, run_dir in run_dirs.items() for step in get_checkpoint_steps(run_dir)]
    if args.checkpoints:
        selected = args.checkpoints.split(',')
        checkpoints = [(arm, step) for arm, step in checkpoints if f'{arm}:{step}' in selected]
        assert len(checkpoints) == len(selected), f'Some of --checkpoints={args.checkpoints} do not exist.'
    return [
        Job(
            arm=arm,
            step=step,
            run_dir=run_dirs[arm],
            offline_dir=run_dirs[OFFLINE],
            offline_step=offline_step,
            path=os.path.join(get_seed_dir(args.out_dir, args.env, seed), f'{arm}_{step}.npz'),
            episodes=args.episodes,
            states_per_episode=args.states_per_episode,
            eval_seed=args.eval_seed,
        )
        for arm, step in sorted(checkpoints, key=lambda checkpoint: checkpoint[1])
    ]


def init_worker(cores):
    """Pin the worker process to one of the available cores."""
    os.sched_setaffinity(0, {cores.get()})


def run_jobs(jobs, num_workers):
    """Evaluate the checkpoints in parallel, with one core per worker."""
    cores = sorted(os.sched_getaffinity(0))
    num_workers = min(num_workers, len(jobs))
    assert num_workers <= len(cores), f'--num_workers={num_workers}, but only {len(cores)} cores are available.'
    context = multiprocessing.get_context('spawn')
    core_queue = context.Queue()
    for core in cores[:num_workers]:
        core_queue.put(core)
    start_time = time.time()
    with context.Pool(num_workers, initializer=init_worker, initargs=(core_queue,)) as pool:
        for i, message in enumerate(pool.imap_unordered(evaluate_checkpoint, jobs), 1):
            print(f'[{i}/{len(jobs)}, {(time.time() - start_time) / 60:.1f} min] {message}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--env', required=True, help='Environment and task, as in the run groups.')
    parser.add_argument('--hparams', default=HPARAMS, help='Hyperparameters in the run groups.')
    parser.add_argument('--seeds', default='0', help='Training seeds (comma-separated).')
    parser.add_argument('--checkpoints', default='', help='Only these checkpoints (<arm>:<step>, comma-separated).')
    parser.add_argument('--episodes', type=int, default=50, help='Episodes per checkpoint.')
    parser.add_argument('--states_per_episode', type=int, default=5, help='States sampled from each episode.')
    parser.add_argument('--eval_seed', type=int, default=0, help='Seed of the episodes, states, and noises.')
    parser.add_argument('--num_workers', type=int, default=1, help='Worker processes (at most one per core).')
    parser.add_argument('--sweep_dir', default=SWEEP_DIR)
    parser.add_argument('--out_dir', default=RESULTS_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    jobs = [job for seed in args.seeds.split(',') for job in get_jobs(args, int(seed))]
    todo = [job for job in jobs if not job.is_done()]
    print(f'{args.env}: {len(todo)} checkpoints to evaluate, {len(jobs) - len(todo)} already done.', flush=True)
    for job in todo:
        os.makedirs(os.path.dirname(job.path), exist_ok=True)
    if todo:
        run_jobs(todo, args.num_workers)


if __name__ == '__main__':
    main()
