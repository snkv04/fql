"""Generate one expert episode per task for OGBench antmaze environments.

Follows OGBench's own data-generation recipe (data_gen_scripts/generate_locomaze.py), minus the noise:
at every step the maze's BFS oracle (`get_oracle_subgoal`) gives the next cell on the shortest grid path,
and OGBench's pretrained SAC ant expert walks toward it. Actions are deterministic (tanh of the actor mean).

The expert checkpoint comes from https://rail.eecs.berkeley.edu/datasets/ogbench/experts.tar.gz
(extract so that `<expert_dir>/params_400000.pkl` exists).

Usage:
    MUJOCO_GL=egl python gen_antmaze_demos.py --mazes medium,large,giant --out_dir exp/demos
"""

import argparse
import json
import os
import pickle

import gymnasium
import imageio
import numpy as np
import ogbench  # noqa: F401  (registers environments)


def load_ant_actor(expert_dir, epoch=400000):
    """Load the SAC actor weights as numpy arrays (cached to .npz so later runs don't need JAX to unpickle)."""
    cache = os.path.join(expert_dir, f'actor_{epoch}.npz')
    if not os.path.exists(cache):
        with open(os.path.join(expert_dir, f'params_{epoch}.pkl'), 'rb') as f:
            p = pickle.load(f)['agent']['network']['params']['modules_actor']
        np.savez(
            cache,
            w0=np.asarray(p['actor_net']['Dense_0']['kernel']),
            b0=np.asarray(p['actor_net']['Dense_0']['bias']),
            w1=np.asarray(p['actor_net']['Dense_1']['kernel']),
            b1=np.asarray(p['actor_net']['Dense_1']['bias']),
            wm=np.asarray(p['mean_net']['kernel']),
            bm=np.asarray(p['mean_net']['bias']),
        )
    w = dict(np.load(cache))

    def gelu(x):  # flax nn.gelu default (tanh approximation).
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

    def actor(ob):
        h = gelu(ob @ w['w0'] + w['b0'])
        h = gelu(h @ w['w1'] + w['b1'])
        return np.tanh(h @ w['wm'] + w['bm'])  # Deterministic mode of the tanh-squashed Gaussian.

    return actor


def run_task(env_name, task_id, actor, seed, render):
    env = gymnasium.make(env_name, render_mode='rgb_array', width=256, height=256)
    np.random.seed(seed)
    ob, info = env.reset(seed=seed, options=dict(task_id=task_id))
    u = env.unwrapped

    obs, actions, rewards, qpos, frames = [ob], [], [], [u.data.qpos.copy()], []
    if render:
        frames.append(env.render())
    success = False
    while True:
        xy = u.get_xy()
        subgoal_xy, _ = u.get_oracle_subgoal(xy, u.cur_goal_xy)
        direction = subgoal_xy - xy
        direction = direction / (np.linalg.norm(direction) + 1e-6)
        agent_ob = np.concatenate([u.get_ob(ob_type='states')[2:], direction])
        action = np.clip(actor(agent_ob), -1, 1)

        ob, reward, terminated, truncated, info = env.step(action)
        obs.append(ob), actions.append(action), rewards.append(reward), qpos.append(u.data.qpos.copy())
        if render:
            frames.append(env.render())
        if info['success'] or terminated or truncated:
            success = bool(info['success'])
            break

    data = dict(
        observations=np.array(obs),
        actions=np.array(actions),
        rewards=np.array(rewards),
        qpos=np.array(qpos),
        goal_xy=np.array(u.cur_goal_xy),
    )
    env.close()
    return data, frames, success


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mazes', default='medium,large,giant')
    parser.add_argument('--tasks', default='1,2,3,4,5')
    parser.add_argument('--expert_dir', default='exp/ogbench_experts/experts/ant')
    parser.add_argument('--out_dir', default='exp/demos')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--attempts', type=int, default=5, help='Seeds to try per task; the shortest success is kept.')
    parser.add_argument('--no_video', action='store_true')
    args = parser.parse_args()

    actor = load_ant_actor(args.expert_dir)
    summary = {}
    for maze in args.mazes.split(','):
        for task_id in map(int, args.tasks.split(',')):
            # Registered env ids omit the dataset type (e.g. `navigate`); tasks are identical across datasets.
            env_name = f'antmaze-{maze}-singletask-task{task_id}-v0'
            best = None
            for attempt in range(args.attempts):
                seed = args.seed + attempt
                result = run_task(env_name, task_id, actor, seed, False)
                if result[2] and (best is None or len(result[0]['actions']) < len(best[1][0]['actions'])):
                    best = (seed, result)
            if best is None:
                best = (args.seed, result)
            seed = best[0]
            if not args.no_video:  # Re-run the chosen seed with rendering (deterministic given the seed).
                data, frames, success = run_task(env_name, task_id, actor, seed, True)
            else:
                (data, frames, success) = best[1]

            length = len(data['actions'])
            print(f'{env_name}: success={success} length={length} seed={seed}', flush=True)
            summary[env_name] = dict(success=success, length=length, seed=seed)

            out = os.path.join(args.out_dir, f'antmaze-{maze}')
            os.makedirs(out, exist_ok=True)
            np.savez_compressed(os.path.join(out, f'task{task_id}.npz'), **data)
            if frames:
                imageio.mimsave(os.path.join(out, f'task{task_id}.mp4'), frames, fps=30)

    # Merge into the existing summary, so that generating some mazes keeps the entries of the others.
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, 'antmaze_summary.json')
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = {**json.load(f), **summary}
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
