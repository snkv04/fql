"""Settings of the warmup noise sweep, shared by submit_warmup_noise_sweep.py and plot_bc_and_buffer.py.

For each algorithm, environment, BC term (kept or dropped online), and warmup length, there are three noise settings (see
NOISES). All runs of an (algorithm, environment) pair start from the same offline checkpoint, that of the run which keeps
the BC term and has no warmup, so they only differ in online fine-tuning.

The noise has a std of DEFAULT_NOISE_STD, or another one in NOISE_STDS. The runs without noise are shared by all stds.
"""

SWEEP_NAME = 'warmup_noise_sweep'  # All new runs are in exp/fql/sweeps/<SWEEP_NAME>/.
SEED = 0  # Seed of the checkpoints (main.py requires the resumed run to have the same seed).
OFFLINE_STEPS = 1000000
DISCOUNT = '0.99'
WARMUPS = [0, 5, 10, 20, 40, 80, 160, 320, 640]  # In thousands of steps.
BC_TERMS = ['bc', 'no-bc']

# Noise setting -> whether noise is added to the collected actions (during warmup, after warmup).
NOISES = {
    'all': (True, True),
    'online': (False, True),
    'none': (False, False),
}

# Std of the noise added to the collected actions. TD3's target policy smoothing noise and its clipping threshold for both
# kinds of noise do not change with it.
DEFAULT_NOISE_STD = '0.2'
NOISE_STDS = [DEFAULT_NOISE_STD, '0.1']

# Algorithm -> std of its collection noise at --collection_temperature=1, and extra flags of all of its runs.
ALGORITHMS = {
    'iql': dict(unit_std=1.0, flags=['--agent.actor_loss=ddpgbc']),
    'td3': dict(unit_std=0.2, flags=[]),
}

# (algorithm, environment name in the run group) -> full environment name, BC coefficient, and the run whose checkpoint
# after OFFLINE_STEPS all runs start from (under exp/fql/sweeps/).
CONFIGS = {
    ('iql', 'antmaze-large-navigate-task1'): dict(
        env_name='antmaze-large-navigate-singletask-task1-v0',
        alpha='0.03',
        checkpoint='iql_ddpgbc_online_bc_noise0.2_wu0k/ddpgbc_online_bc_noise0.2_wu0k_iql_antmaze-large-navigate-task1_'
        'a0.03_g0.99/20261220_151705_job369965_sd000',
    ),
    ('iql', 'cube-double-play-task2'): dict(
        env_name='cube-double-play-singletask-task2-v0',
        alpha='0.3',
        checkpoint='iql_ddpgbc_online_bc_noise0.2_wu0k/ddpgbc_online_bc_noise0.2_wu0k_iql_cube-double-play-task2_'
        'a0.3_g0.99/20261220_152136_job369967_sd000',
    ),
    ('td3', 'antmaze-large-navigate-task1'): dict(
        env_name='antmaze-large-navigate-singletask-task1-v0',
        alpha='3',
        checkpoint='td3_online_hp_sweep/online_td3_antmaze-large-navigate-task1_a3_g0.99/'
        '20261222_015307_job371820_sd000',
    ),
    ('td3', 'cube-double-play-task2'): dict(
        env_name='cube-double-play-singletask-task2-v0',
        alpha='100',
        checkpoint='td3_online_hp_sweep/online_td3_cube-double-play-task2_a100_g0.99/20261222_015314_job371832_sd000',
    ),
}


def get_temperatures(algorithm, noise, noise_std=DEFAULT_NOISE_STD):
    """Return (--warmup_collection_temperature, --collection_temperature) of a setting."""
    temperature = float(noise_std) / ALGORITHMS[algorithm]['unit_std']
    return tuple(temperature if has_noise else 0.0 for has_noise in NOISES[noise])


def get_run_group_prefix(bc_term, noise, warmup, noise_std=DEFAULT_NOISE_STD):
    """Return the run group prefix of a setting that this sweep runs itself (e.g., noise-all_bc_wu20k, or
    noise0.1-all_bc_wu20k with a noise std other than the default)."""
    std_tag = '' if noise == 'none' or noise_std == DEFAULT_NOISE_STD else noise_std
    return f'noise{std_tag}-{noise}_{bc_term}_wu{warmup}k'


def get_existing_group(algorithm, bc_term, noise, warmup, noise_std=DEFAULT_NOISE_STD):
    """Return the run group folder (without environment and hyperparameters) of earlier runs that already cover the
    setting from the shared checkpoint, or None if this sweep has to run it."""
    if noise != 'all' or noise_std != DEFAULT_NOISE_STD:
        return None
    if warmup == 0:
        # The run that the checkpoint comes from. (Without the BC term, the earlier runs have their own offline training.)
        if bc_term != 'bc':
            return None
        return {
            'iql': 'iql_ddpgbc_online_bc_noise0.2_wu0k/ddpgbc_online_bc_noise0.2_wu0k_iql',
            'td3': 'td3_online_hp_sweep/online_td3',
        }[algorithm]
    if algorithm == 'td3':
        return f'td3_online_{bc_term}_wu{warmup}k/online_{bc_term}_wu{warmup}k_td3'
    return None  # The earlier IQL runs each have their own offline training.


def get_group(algorithm, bc_term, noise, warmup, noise_std=DEFAULT_NOISE_STD):
    """Return the run group folder (without environment and hyperparameters) with the runs of a setting."""
    if warmup == 0 and noise == 'online':
        noise = 'all'  # Without warmup, these are the same.
    existing = get_existing_group(algorithm, bc_term, noise, warmup, noise_std)
    if existing is not None:
        return existing
    return f'{SWEEP_NAME}/{get_run_group_prefix(bc_term, noise, warmup, noise_std)}_{algorithm}'


def get_jobs(noise_std=DEFAULT_NOISE_STD):
    """Return the settings to run with a noise std, without those covered by earlier runs, as a list of
    (algorithm, environment, BC term, noise, warmup), in the order to submit them: fewest warmup steps first.

    The settings without noise are only listed for the default std, since they are the same for all stds.
    """
    return [
        (algorithm, env, bc_term, noise, warmup)
        for warmup in WARMUPS
        for algorithm, env in CONFIGS
        for bc_term in BC_TERMS
        for noise in NOISES
        if not (warmup == 0 and noise == 'online')
        and not (noise == 'none' and noise_std != DEFAULT_NOISE_STD)
        and get_existing_group(algorithm, bc_term, noise, warmup, noise_std) is None
    ]
