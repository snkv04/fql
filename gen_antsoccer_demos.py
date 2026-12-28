"""Generate one expert episode per task for OGBench antsoccer environments.

Follows OGBench's own data-generation recipe (data_gen_scripts/generate_antsoccer.py): a pretrained SAC expert walks the
ant to the ball, and once it is close, a second one dribbles the ball to the goal. In mazes with walls (medium), both
head for the next cell on the shortest grid path (`get_oracle_subgoal`). As in OGBench, the actions (tanh of the actor
mean) have a little Gaussian noise, since the ant often gets stuck in one pose without it. The ant still gets stuck in
many episodes, so several seeds are tried per task.

The expert checkpoints come from https://rail.eecs.berkeley.edu/datasets/ogbench/experts.tar.gz
(extract so that `<expert_dir>/ant/params_400000.pkl` and `<expert_dir>/antball/params_12000000.pkl` exist).

Usage:
    MUJOCO_GL=egl python gen_antsoccer_demos.py --mazes arena,medium --out_dir exp/demos
"""

import argparse
import json
import os
import pickle
import sys

# Gymnasium imports mujoco_py if it is installed, which fails on nodes without OSMesa. OGBench doesn't need it.
sys.modules['mujoco_py'] = None

import gymnasium
import imageio
import numpy as np
import ogbench  # noqa: F401  (registers environments)

DRIBBLE_DIST = 2  # Dribble when the ant is within this distance of the ball, and walk to the ball otherwise.
MAX_BALL_GOAL_DIST = 10  # The dribbling expert was not trained with goals farther than this from the ball.


def load_actor(path):
    """Load the deterministic policy of a SAC checkpoint as a numpy function."""
    with open(path, 'rb') as f:
        params = pickle.load(f)['agent']['network']['params']['modules_actor']
    assert set(params['actor_net']) == {'Dense_0', 'Dense_1'}, f'Unexpected layers: {list(params["actor_net"])}'
    layers = [params['actor_net']['Dense_0'], params['actor_net']['Dense_1'], params['mean_net']]
    layers = [(np.asarray(layer['kernel']), np.asarray(layer['bias'])) for layer in layers]

    def gelu(x):  # flax nn.gelu default (tanh approximation).
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

    def actor(ob):
        h = ob
        for w, b in layers[:-1]:
            h = gelu(h @ w + b)
        w, b = layers[-1]
        return np.tanh(h @ w + b)

    return actor


def get_action(env, ob, walk_actor, dribble_actor):
    """Return the expert action. `ob` is qpos (ant: 0-14, ball: 15-21) and qvel (ant: 22-35, ball: 36-41)."""
    agent_xy, ball_xy = env.get_agent_ball_xy()
    goal_xy = np.array(env.cur_goal_xy)
    has_walls = env._maze_type != 'arena'
    if np.linalg.norm(agent_xy - ball_xy) > DRIBBLE_DIST:
        target_xy = env.get_oracle_subgoal(agent_xy, ball_xy)[0] if has_walls else ball_xy
        direction = target_xy - agent_xy
        direction = direction / (np.linalg.norm(direction) + 1e-6)
        action = walk_actor(np.concatenate([ob[2:15], ob[22:36], direction]))
    else:
        if has_walls:
            goal_xy = env.get_oracle_subgoal(ball_xy, goal_xy)[0]
        to_goal = goal_xy - ball_xy
        dist = np.linalg.norm(to_goal)
        if dist > MAX_BALL_GOAL_DIST:
            to_goal = to_goal * MAX_BALL_GOAL_DIST / dist
        action = dribble_actor(np.concatenate([ob[2:15], ob[17:], ball_xy - agent_xy, to_goal]))
    return action


def run_task(env_name, actors, noise, seed, render):
    env = gymnasium.make(env_name, render_mode='rgb_array', width=256, height=256)
    u = env.unwrapped
    # The initial positions and the noise are drawn from np.random, and the reset also takes a few random actions.
    np.random.seed(seed)
    u.action_space.seed(seed)
    ob, info = env.reset(seed=seed, options={})

    obs, actions, rewards, qpos, frames = [ob], [], [], [u.data.qpos.copy()], []
    if render:
        frames.append(env.render())
    while True:
        action = get_action(u, ob, *actors)
        action = np.clip(action + np.random.normal(0, noise, action.shape), -1, 1)
        ob, reward, terminated, truncated, info = env.step(action)
        obs.append(ob), actions.append(action), rewards.append(reward), qpos.append(u.data.qpos.copy())
        if render:
            frames.append(env.render())
        if info['success'] or terminated or truncated:
            break

    data = dict(
        observations=np.array(obs),
        actions=np.array(actions),
        rewards=np.array(rewards),
        qpos=np.array(qpos),
        goal_xy=np.array(u.cur_goal_xy),
    )
    env.close()
    return data, frames, bool(info['success'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mazes', default='arena,medium')
    parser.add_argument('--tasks', default='1,2,3,4,5')
    parser.add_argument('--expert_dir', default='exp/ogbench_experts/experts')
    parser.add_argument('--out_dir', default='exp/demos')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--noise', type=float, default=0.2, help='Standard deviation of the action noise.')
    parser.add_argument('--attempts', type=int, default=20, help='Seeds to try per task; the shortest success is kept.')
    parser.add_argument('--no_video', action='store_true')
    args = parser.parse_args()

    actors = (
        load_actor(os.path.join(args.expert_dir, 'ant/params_400000.pkl')),
        load_actor(os.path.join(args.expert_dir, 'antball/params_12000000.pkl')),
    )
    for maze in args.mazes.split(','):
        out = os.path.join(args.out_dir, f'antsoccer-{maze}')
        os.makedirs(out, exist_ok=True)
        summary = {}
        for task_id in map(int, args.tasks.split(',')):
            # Registered env ids omit the dataset type (e.g. `navigate`); tasks are identical across datasets.
            env_name = f'antsoccer-{maze}-singletask-task{task_id}-v0'
            seeds = range(args.seed, args.seed + args.attempts)
            results = {seed: run_task(env_name, actors, args.noise, seed, False) for seed in seeds}
            successes = [seed for seed in seeds if results[seed][2]]
            if not successes:
                print(f'{env_name}: skipped, since no seed succeeds (0/{args.attempts})', flush=True)
                continue
            seed = min(successes, key=lambda s: len(results[s][0]['actions']))
            data, frames, _ = results[seed]
            if not args.no_video:  # Re-run the chosen seed with rendering (deterministic given the seed).
                data, frames, _ = run_task(env_name, actors, args.noise, seed, True)
                assert np.array_equal(data['qpos'], results[seed][0]['qpos']), 'The rendered episode differs.'
                assert np.std(frames[0]) > 0, 'The rendered frames are blank.'

            length = len(data['actions'])
            print(
                f'{env_name}: length={length} seed={seed} '
                f'({len(successes)}/{args.attempts} seeds succeed)',
                flush=True,
            )
            summary[env_name] = dict(length=length, seed=seed)
            np.savez_compressed(os.path.join(out, f'task{task_id}.npz'), **data)
            if frames:
                imageio.mimsave(os.path.join(out, f'task{task_id}.mp4'), frames, fps=30)

        # Merge into the existing summary, so that generating some tasks keeps the entries of the others.
        summary_path = os.path.join(out, 'summary.json')
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                summary = {**json.load(f), **summary}
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
