"""Generate one scripted expert episode per task for OGBench cube environments.

For each `cube-{size}-singletask-task{k}-v0`, a high-level planner picks which cube to move next
(respecting stacking order and parking a cube temporarily when goals form a cycle), and OGBench's
noise-free `CubePlanOracle` executes each pick-and-place. The planner re-reads the true cube
positions after every move, so a placement that drifts is retried.

Usage:
    MUJOCO_GL=egl python gen_cube_demos.py --sizes double,triple,quadruple --out_dir exp/demos
"""

import argparse
import json
import os

import gymnasium
import imageio
import numpy as np
import ogbench  # noqa: F401  (registers environments)
from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle

PLACED_TOL = 0.025  # Stricter than the env's 0.04 success radius, so stacks stay stable.
XY_TOL = 0.025  # Two cubes closer than this in xy are considered to be in the same column.
CUBE = 0.04  # Cube edge length / stacking height.


def block_positions(info, n):
    return np.array([info[f'privileged/block_{i}_pos'] for i in range(n)])


def goal_positions(env, n):
    u = env.unwrapped
    return np.array([u._data.mocap_pos[u._cube_target_mocap_ids[i]].copy() for i in range(n)])


def is_free(i, pos):
    """No other cube sits on top of cube i."""
    for j in range(len(pos)):
        if j != i and pos[j][2] > pos[i][2] + 0.02 and np.linalg.norm(pos[j][:2] - pos[i][:2]) < XY_TOL:
            return False
    return True


def is_placed(i, pos, goals):
    return np.linalg.norm(pos[i] - goals[i]) < PLACED_TOL


def spot_occupied(spot, pos, exclude):
    for j in range(len(pos)):
        if j != exclude and np.linalg.norm(pos[j] - spot) < CUBE * 0.9:
            return True
    return False


def support_ready(i, pos, goals):
    """If cube i's goal is elevated, the cube below it must already be in its goal."""
    if goals[i][2] < 0.03:
        return True
    below = goals[i] - np.array([0, 0, CUBE])
    for j in range(len(pos)):
        if j != i and np.linalg.norm(goals[j] - below) < 0.01:
            return is_placed(j, pos, goals)
    return False  # Nothing is supposed to be below it.


def find_parking_spot(pos, goals, env):
    """A table spot far from every cube and every goal."""
    lo, hi = env.unwrapped._target_sampling_bounds
    best, best_d = None, -1
    for x in np.linspace(lo[0], hi[0], 9):
        for y in np.linspace(lo[1], hi[1], 15):
            p = np.array([x, y, 0.02])
            d = min(np.min(np.linalg.norm(pos[:, :2] - p[:2], axis=1)), np.min(np.linalg.norm(goals[:, :2] - p[:2], axis=1)))
            if d > best_d:
                best, best_d = p, d
    return best


def choose_move(pos, goals, env):
    """Return (cube index, target position) for the next pick-and-place, or None if done."""
    n = len(pos)
    unplaced = [i for i in range(n) if not is_placed(i, pos, goals)]
    if not unplaced:
        return None

    # 1. A cube that can go directly to its goal. Prefer lower goals first (build stacks bottom-up).
    direct = [
        i
        for i in unplaced
        if is_free(i, pos) and not spot_occupied(goals[i], pos, i) and support_ready(i, pos, goals)
    ]
    if direct:
        i = min(direct, key=lambda k: goals[k][2])
        return i, goals[i]

    # 2. Otherwise park a blocking cube somewhere out of the way. Blocking means it is free and either
    #    sits on another cube's goal spot / support column, or sits on top of a cube that still has to move.
    def blocking_score(i):
        s = 0
        for j in unplaced:
            if j != i and np.linalg.norm(pos[i][:2] - goals[j][:2]) < XY_TOL:
                s += 2
            if j != i and np.linalg.norm(pos[i][:2] - pos[j][:2]) < XY_TOL and pos[i][2] > pos[j][2]:
                s += 2
        return s + (0 if is_placed(i, pos, goals) else 1)

    candidates = [i for i in range(n) if is_free(i, pos)]
    i = max(candidates, key=blocking_score)
    return i, find_parking_spot(pos, goals, env)


def run_task(env_name, task_id, seed, render, max_moves):
    env = gymnasium.make(env_name, render_mode='rgb_array', width=256, height=256)
    np.random.seed(seed)
    ob, info = env.reset(seed=seed, options=dict(task_id=task_id))
    n = env.unwrapped._num_cubes
    goals = goal_positions(env, n)
    oracle = CubePlanOracle(env=env, noise=0.0)

    obs, actions, rewards, qpos, frames, moves = [ob], [], [], [info['qpos']], [], []
    if render:
        frames.append(env.render())
    success, done = False, False

    for _ in range(max_moves):
        pos = block_positions(info, n)
        move = choose_move(pos, goals, env)
        if move is None:
            break
        i, target = move
        moves.append(dict(cube=int(i), target=np.round(target, 3).tolist()))

        plan_info = dict(info)
        plan_info['privileged/target_block'] = i
        plan_info['privileged/target_block_pos'] = target
        plan_info['privileged/target_block_yaw'] = np.array([0.0])
        oracle.reset(ob, plan_info)

        while not oracle.done:
            action = oracle.select_action(ob, info)
            ob, reward, terminated, truncated, info = env.step(action)
            obs.append(ob), actions.append(action), rewards.append(reward), qpos.append(info['qpos'])
            if render:
                frames.append(env.render())
            if info['success'] or terminated or truncated:
                success, done = bool(info['success']), True
                break
        if done:
            break

    env.close()
    return dict(
        observations=np.array(obs),
        actions=np.array(actions),
        rewards=np.array(rewards),
        qpos=np.array(qpos),
        goals=goals,
    ), frames, success, moves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', default='double,triple,quadruple')
    parser.add_argument('--tasks', default='1,2,3,4,5')
    parser.add_argument('--out_dir', default='exp/demos')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--attempts', type=int, default=5, help='Seeds to try per task; the shortest successful episode is kept.')
    parser.add_argument('--no_video', action='store_true')
    args = parser.parse_args()

    summary = {}
    for size in args.sizes.split(','):
        for task_id in map(int, args.tasks.split(',')):
            env_name = f'cube-{size}-singletask-task{task_id}-v0'
            # Try several seeds (the initial cube yaw and the oracle's approach heights are random)
            # and keep the shortest successful episode.
            best = None
            for attempt in range(args.attempts):
                seed = args.seed + attempt
                result = run_task(env_name, task_id, seed, False, max_moves=6 * 4)
                if result[2] and (best is None or len(result[0]['actions']) < len(best[1][0]['actions'])):
                    best = (seed, result)
            if best is None:
                best = (args.seed, result)
            seed = best[0]
            if not args.no_video:  # Re-run the chosen seed with rendering (deterministic given the seed).
                data, frames, success, moves = run_task(env_name, task_id, seed, True, max_moves=6 * 4)
            else:
                data, frames, success, moves = best[1]
            length = len(data['actions'])
            print(f'{env_name}: success={success} length={length} seed={seed} moves={len(moves)}', flush=True)
            summary[env_name] = dict(success=success, length=length, seed=seed, moves=moves)

            out = os.path.join(args.out_dir, f'cube-{size}')
            os.makedirs(out, exist_ok=True)
            np.savez_compressed(os.path.join(out, f'task{task_id}.npz'), **data)
            if frames:
                imageio.mimsave(os.path.join(out, f'task{task_id}.mp4'), frames, fps=20)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'cube_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
