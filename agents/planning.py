"""Dynamics model and test-time planning shared by the planning agents (fql_plan, ifql_plan, iql_plan, and td3_plan)."""

from functools import partial

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from utils.flax_utils import ModuleDict, TrainState
from utils.networks import MLP

# Planning agents whose policy is a deterministic action plus Gaussian noise (see GaussianPlannerMixin).
GAUSSIAN_PLAN_AGENTS = ['iql_plan', 'td3_plan']
PLAN_AGENTS = ['fql_plan', 'ifql_plan', *GAUSSIAN_PLAN_AGENTS]


def needs_planner(agent_name, plan_horizon, plan_samples):
    """Return whether the planning setting differs from the agent's policy (`sample_actions`).

    With plan_horizon=0 and plan_samples=1, the planner only uses the policy, except for ifql_plan: its candidates come
    from the BC flow, while its policy is already the best of `num_samples` of them.
    """
    return agent_name == 'ifql_plan' or (plan_horizon, plan_samples) != (0, 1)


def get_plan_kwargs(agent_name, temperature, include_policy_action):
    """Return the keyword arguments of the agent's `plan_actions`, besides the observation and the seed.

    fql_plan and ifql_plan have none: their candidates come from flow policies, which have no temperature or noiseless
    action.
    """
    if agent_name in GAUSSIAN_PLAN_AGENTS:
        return dict(temperature=temperature, include_policy_action=include_policy_action)
    return {}


def check_plan_config(config):
    """Check the planning settings of an agent config."""
    name = config['agent_name']
    # Only fql_plan has a q_agg to fall back to.
    q_aggs = [None, 'min', 'mean'] if name == 'fql_plan' else ['min', 'mean']
    assert config['encoder'] is None, f'{name} only supports state-based observations.'
    assert config['planning_score'] in ['last', 'best', 'all'], f'Unsupported planning_score: {config["planning_score"]}'
    assert config['plan_q_agg'] in q_aggs, f'Unsupported plan_q_agg: {config["plan_q_agg"]}'
    assert config['plan_samples'] >= 1, 'plan_samples must be positive.'
    assert 1 <= config['plan_execute_steps'] <= config['plan_horizon'] + 1, (
        'plan_execute_steps must be between 1 and plan_horizon + 1.'
    )


def create_dynamics(seed, ex_observations, ex_actions, config):
    """Create the dynamics model.

    It is initialized with its own RNG, so the other networks and the agent's RNG are the same as without it.

    Returns:
        A tuple of the module, its parameters, and the agent's normalization statistics (identity normalization, until
        `set_dynamics_stats` is called or the statistics are restored from a checkpoint).
    """
    ob_dim = ex_observations.shape[-1]
    dynamics_def = MLP((*config['dynamics_hidden_dims'], ob_dim), activate_final=False, layer_norm=True)
    ex_dynamics_inputs = jnp.concatenate([ex_observations, ex_actions], axis=-1)
    dynamics_rng = jax.random.fold_in(jax.random.PRNGKey(seed), 1)
    dynamics_params = dynamics_def.init(dynamics_rng, ex_dynamics_inputs)['params']

    zeros, ones = jnp.zeros(ob_dim, dtype=jnp.float32), jnp.ones(ob_dim, dtype=jnp.float32)
    stats = dict(obs_mean=zeros, obs_std=ones, delta_mean=zeros, delta_std=ones)
    return dynamics_def, dynamics_params, stats


def add_dynamics_to_network(network, dynamics_def, dynamics_params, config):
    """Return a new train state with the modules of `network` and the dynamics model."""
    network_def = ModuleDict({**network.model_def.modules, 'dynamics': dynamics_def})
    network_params = {**network.params, 'modules_dynamics': dynamics_params}
    return TrainState.create(network_def, network_params, tx=optax.adam(learning_rate=config['lr']))


class PlannerMixin:
    """Dynamics model f(s, a) -> s' and plan selection.

    Agents have the fields obs_mean, obs_std, delta_mean, and delta_std (normalization statistics of the dynamics
    model), and define `plan_actions`.
    """

    @property
    def dynamics_network(self):
        """Train state with the dynamics model."""
        return self.network

    @property
    def critic_network(self):
        """Train state with the critic."""
        return self.network

    def set_dynamics_stats(self, dataset):
        """Return the agent with normalization statistics computed from the dataset's transitions."""
        observations = np.asarray(dataset['observations'], dtype=np.float64)
        deltas = np.asarray(dataset['next_observations'], dtype=np.float64) - observations

        def stats(x):
            return jnp.asarray(x.mean(axis=0), dtype=jnp.float32), jnp.asarray(
                np.maximum(x.std(axis=0), 1e-6), dtype=jnp.float32
            )

        obs_mean, obs_std = stats(observations)
        delta_mean, delta_std = stats(deltas)
        return self.replace(obs_mean=obs_mean, obs_std=obs_std, delta_mean=delta_mean, delta_std=delta_std)

    def dynamics_inputs(self, observations, actions):
        """Return the dynamics model inputs (normalized observations and actions)."""
        return jnp.concatenate([(observations - self.obs_mean) / self.obs_std, actions], axis=-1)

    def predict_next_observations(self, observations, actions):
        """Predict the next observations with the dynamics model."""
        out = self.dynamics_network.select('dynamics')(self.dynamics_inputs(observations, actions))
        if self.config['predict_delta']:
            return observations + out * self.delta_std + self.delta_mean
        return out * self.obs_std + self.obs_mean

    def dynamics_loss(self, batch, grad_params):
        """Compute the dynamics loss (MSE in the normalized target space)."""
        observations, next_observations = batch['observations'], batch['next_observations']
        if self.config['predict_delta']:
            target = (next_observations - observations - self.delta_mean) / self.delta_std
        else:
            target = (next_observations - self.obs_mean) / self.obs_std

        # A frozen dynamics model is evaluated with its current params (no gradient) to keep the diagnostics.
        dynamics_params = None if self.config['freeze_dynamics'] else grad_params
        pred = self.dynamics_network.select('dynamics')(
            self.dynamics_inputs(observations, batch['actions']), params=dynamics_params
        )
        dynamics_loss = jnp.mean((pred - target) ** 2)

        # MSE of the predicted next observations in the original (unnormalized) space, for logging.
        if self.config['predict_delta']:
            pred_next_observations = observations + pred * self.delta_std + self.delta_mean
        else:
            pred_next_observations = pred * self.obs_std + self.obs_mean
        next_ob_mse = jnp.mean((pred_next_observations - next_observations) ** 2)

        return dynamics_loss, {
            'dynamics_loss': dynamics_loss,
            'next_ob_mse': next_ob_mse,
        }

    def aggregate_plan_qs(self, qs):
        """Aggregate Q values over the critic ensemble (axis 0) for scoring plans."""
        q_agg = self.config['plan_q_agg'] or self.config['q_agg']
        if q_agg == 'min':
            return qs.min(axis=0)
        return qs.mean(axis=0)

    def select_plan(self, obs, actions, policy, rngs):
        """Roll out candidate first actions with the dynamics model and return the actions of the best candidate.

        With plan_horizon H > 0, each candidate is rolled out for H steps with the dynamics model, taking the policy's
        action at each predicted state, and scored with Q(s_t, a_t) at the predicted states t = 1..H according to
        `planning_score` ('last': t = H, 'best': max over t, 'all': sum over t). With H = 0, candidates are scored with
        Q(s, a) (best-of-N).

        Args:
            obs: Current observation, repeated for each candidate (N, ob_dim).
            actions: First actions of the candidates (N, action_dim).
            policy: Function of (observations, RNG key) that returns the actions of the later steps.
            rngs: H RNG keys, one for each later step.

        Returns:
            Actions of shape (plan_execute_steps, action_dim) from the best candidate.
        """

        def q_value(obs, actions):
            return self.aggregate_plan_qs(self.critic_network.select('critic')(obs, actions=actions))

        planned_actions = [actions]
        if self.config['plan_horizon'] == 0:
            scores = q_value(obs, actions)
        else:
            qs = []
            for t in range(self.config['plan_horizon']):
                obs = self.predict_next_observations(obs, actions)
                actions = policy(obs, rngs[t])
                planned_actions.append(actions)
                qs.append(q_value(obs, actions))
            qs = jnp.stack(qs)  # (H, N)

            if self.config['planning_score'] == 'last':
                scores = qs[-1]
            elif self.config['planning_score'] == 'best':
                scores = qs.max(axis=0)
            else:
                scores = qs.sum(axis=0)

        planned_actions = jnp.stack(planned_actions)  # (H + 1, N, action_dim)
        best = jnp.argmax(scores)
        return planned_actions[: self.config['plan_execute_steps'], best]


class GaussianPlannerMixin(PlannerMixin):
    """Planner for agents whose `sample_actions` adds Gaussian noise, scaled by the temperature, to a deterministic
    action (the policy's action, at temperature 0)."""

    @partial(jax.jit, static_argnames=('include_policy_action',))
    def plan_actions(self, observations, seed, *, temperature, include_policy_action):
        """Plan from a single (unbatched) observation and return the first `plan_execute_steps` planned actions.

        The `plan_samples` candidates differ in their first action, which is sampled with `sample_actions` at the given
        temperature. The later actions of the rollouts (see `select_plan`) are the policy's deterministic actions, or
        also sampled at this temperature with plan_rollout_noise=True.

        Args:
            observations: Observation.
            seed: RNG key.
            temperature: Temperature of the noise. At 0, all candidates are the same.
            include_policy_action: Whether the first action of one of the `plan_samples` candidates is the policy's
                deterministic action. This should be True for evaluation, so that plan_samples=1 is the evaluated policy
                without planning, and False for data collection, so that every candidate has exploration noise and
                plan_samples=1 is the usual noisy data collection.

        Returns:
            Actions of shape (plan_execute_steps, action_dim) from the best candidate.
        """
        rngs = jax.random.split(seed, self.config['plan_horizon'] + 1)

        def policy(obs, rng):
            return self.sample_actions(
                obs, seed=rng, temperature=temperature if self.config['plan_rollout_noise'] else 0.0
            )

        obs = jnp.repeat(observations[None], self.config['plan_samples'], axis=0)
        actions = self.sample_actions(obs, seed=rngs[0], temperature=temperature)
        if include_policy_action:
            policy_action = self.sample_actions(observations, seed=rngs[0], temperature=0.0)
            actions = actions.at[0].set(policy_action)
        return self.select_plan(obs, actions, policy, rngs[1:])


def add_plan_config(config):
    """Add the settings of the dynamics model and the planner that all planning agents share to an agent's config.

    Each agent also has to define plan_q_agg, whose default depends on the agent.
    """
    config.dynamics_hidden_dims = (512, 512, 512, 512)  # Dynamics model hidden dimensions.
    config.freeze_dynamics_online = False  # Whether to freeze the dynamics model during online fine-tuning.
    config.freeze_dynamics = False  # Whether the dynamics model is frozen (set automatically from freeze_dynamics_online).
    config.predict_delta = True  # Whether the dynamics model predicts s' - s (True) or s' (False).
    config.plan_horizon = 0  # Number of dynamics model steps per plan (0: best-of-N without the dynamics model).
    config.plan_samples = 1  # Number of candidates.
    config.planning_score = 'last'  # How to score rollouts ('last', 'best', or 'all').
    config.plan_execute_steps = 1  # Number of planned actions to execute before replanning.
    return config


def add_gaussian_plan_config(config):
    """Add the settings of the dynamics model and the planner to the config of an agent with GaussianPlannerMixin."""
    config = add_plan_config(config)
    config.plan_q_agg = 'min'  # Q aggregation for scoring plans ('min' or 'mean').
    config.plan_rollout_noise = False  # Whether to add noise to all actions of the rollouts, not only to the first.
    return config


def to_plan_agent(agent, plan_agent_class, plan_config):
    """Return a planning agent with the networks of a trained agent without a dynamics model (e.g., IQLPlanAgent from an
    IQLAgent). It can only plan with plan_horizon=0, and cannot be trained."""
    assert plan_config['plan_horizon'] == 0, 'Agents without a dynamics model can only plan with plan_horizon=0.'
    check_plan_config(plan_config)
    fields = {name: getattr(agent, name) for name in agent.__dataclass_fields__ if name != 'config'}
    return plan_agent_class(**fields, config=flax.core.FrozenDict(**plan_config))
