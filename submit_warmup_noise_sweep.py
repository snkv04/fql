"""Generate and submit Slurm scripts for the warmup noise sweep (settings in utils/warmup_noise_sweep.py).

Every job resumes from the offline checkpoint shared by its (algorithm, environment) pair, so it only runs online
fine-tuning. Settings covered by earlier runs from the same checkpoint are left out. The scripts are written and submitted
by submit_train_sweep.py, which also skips jobs that already completed or are queued (unless --force). Only its --dry_run
and --force flags can be used here, besides --algorithms and --noise_std. Plot the results with `python plot_bc_and_buffer.py --details=warmup_noise`.

Example:
    python submit_warmup_noise_sweep.py --dry_run
    python submit_warmup_noise_sweep.py --noise_std=0.1 --dry_run
"""

import os

from absl import app, flags

import submit_train_sweep
from utils import warmup_noise_sweep

FLAGS = flags.FLAGS

flags.DEFINE_list('algorithms', list(warmup_noise_sweep.ALGORITHMS), 'Algorithms to run.')
flags.DEFINE_enum(
    'noise_std',
    warmup_noise_sweep.DEFAULT_NOISE_STD,
    warmup_noise_sweep.NOISE_STDS,
    'Std of the collection noise. The runs without noise are only part of the default.',
)


def get_extra_flags(algorithm, env, bc_term, noise, warmup, noise_std=warmup_noise_sweep.DEFAULT_NOISE_STD):
    """Return the flags of main.py for a setting that submit_train_sweep.py has no flag for."""
    settings = warmup_noise_sweep.ALGORITHMS[algorithm]
    warmup_temperature, temperature = warmup_noise_sweep.get_temperatures(algorithm, noise, noise_std)
    extra_flags = [
        f'--restore_path=exp/fql/sweeps/{warmup_noise_sweep.CONFIGS[algorithm, env]["checkpoint"]}',
        f'--restore_epoch={warmup_noise_sweep.OFFLINE_STEPS}',
        *settings['flags'],
        '--actor_finetuning_buffer=online',
        '--critic_finetuning_buffer=online',
        '--bc_finetuning_buffer=online',
        f'--warmup_steps={warmup * 1000}',
        f'--warmup_collection_temperature={warmup_temperature}',
        f'--collection_temperature={temperature}',
        '--save_interval=1000000',
    ]
    if bc_term == 'no-bc':
        extra_flags.append('--agent.online_alpha=0')
    return extra_flags


def main(_):
    for name in ['envs', 'alphas', 'alpha_name', 'discounts', 'seeds', 'agent', 'offline_steps', 'online_steps',
                 'run_group_prefix', 'extra_flags', 'sweep_name', 'script_tag']:
        assert not FLAGS[name].present, f'--{name} is set by this script (see utils/warmup_noise_sweep.py).'
    for name in FLAGS.algorithms:
        assert name in warmup_noise_sweep.ALGORITHMS, f'Unknown algorithm {name}.'
    for config in warmup_noise_sweep.CONFIGS.values():
        path = os.path.join(
            submit_train_sweep.REPO_DIR,
            'exp/fql/sweeps',
            config['checkpoint'],
            f'params_{warmup_noise_sweep.OFFLINE_STEPS}.pkl',
        )
        assert os.path.exists(path), f'Missing checkpoint {path}.'

    jobs = [job for job in warmup_noise_sweep.get_jobs(FLAGS.noise_std) if job[0] in FLAGS.algorithms]
    for algorithm, env, bc_term, noise, warmup in jobs:
        config = warmup_noise_sweep.CONFIGS[algorithm, env]
        FLAGS.sweep_name = warmup_noise_sweep.SWEEP_NAME
        FLAGS.run_group_prefix = warmup_noise_sweep.get_run_group_prefix(bc_term, noise, warmup, FLAGS.noise_std)
        FLAGS.script_tag = FLAGS.run_group_prefix  # The jobs share a sweep name, so their names need the setting.
        FLAGS.agent = f'agents/{algorithm}.py'
        FLAGS.envs = [config['env_name']]
        FLAGS.alphas = [config['alpha']]
        FLAGS.discounts = [warmup_noise_sweep.DISCOUNT]
        FLAGS.seeds = [str(warmup_noise_sweep.SEED)]
        FLAGS.offline_steps = warmup_noise_sweep.OFFLINE_STEPS
        FLAGS.online_steps = 1000000
        FLAGS.extra_flags = ' '.join(get_extra_flags(algorithm, env, bc_term, noise, warmup, FLAGS.noise_std))
        submit_train_sweep.main(None)
    print(f'Went through all {len(jobs)} jobs of the warmup noise sweep.')


if __name__ == '__main__':
    app.run(main)
