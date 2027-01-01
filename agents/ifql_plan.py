from typing import Any

import jax
import jax.numpy as jnp

from agents.ifql import IFQLAgent
from agents.ifql import get_config as get_ifql_config
from agents.planning import (
    PlannerMixin,
    add_dynamics_to_network,
    add_plan_config,
    check_plan_config,
    create_dynamics,
)


class IFQLPlanAgent(PlannerMixin, IFQLAgent):
    """IFQL agent with a learned dynamics model for test-time planning.

    The value function, critic, and BC flow are trained exactly as in IFQL. A dynamics model f(s, a) -> s' is trained
    alongside them on the same batches, with an MSE loss on normalized states, and is only used by `plan_actions`.
    `sample_actions` is unchanged (IFQL's policy: the best of `num_samples` BC flow actions by Q).
    """

    # Normalization statistics of the dynamics model (set from the dataset with `set_dynamics_stats`).
    obs_mean: Any = None
    obs_std: Any = None
    delta_mean: Any = None
    delta_std: Any = None

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss (IFQL loss + dynamics loss).

        The dynamics model has its own parameters, so adding its loss does not change the IFQL updates.
        """
        loss, info = super().total_loss(batch, grad_params, rng=rng)

        dynamics_loss, dynamics_info = self.dynamics_loss(batch, grad_params)
        for k, v in dynamics_info.items():
            info[f'dynamics/{k}'] = v

        return loss + dynamics_loss, info

    def frozen_modules(self):
        """Return the names of the network modules that are frozen (not updated)."""
        return super().frozen_modules() + (['dynamics'] if self.config['freeze_dynamics'] else [])

    def sample_rollout_actions(self, observations, rng):
        """Return the actions of the rollout policy for a batch of observations (N, ob_dim).

        As in IFQL's policy, each action is the best of several BC flow actions by Q (the min of the two critics), but
        out of `plan_rollout_samples` (K) instead of `num_samples`. With K = 1, this is the BC flow.
        """
        n_observations = jnp.repeat(observations[None], self.config['plan_rollout_samples'], axis=0)
        noises = jax.random.normal(rng, (*n_observations.shape[:-1], self.config['action_dim']))
        actions = self.compute_flow_actions(n_observations, noises)  # (K, N, action_dim)
        qs = self.network.select('critic')(n_observations, actions=actions).min(axis=0)  # (K, N)
        return jnp.take_along_axis(actions, jnp.argmax(qs, axis=0)[None, :, None], axis=0)[0]

    @jax.jit
    def plan_actions(self, observations, seed):
        """Plan from a single (unbatched) observation and return the first `plan_execute_steps` planned actions.

        The first actions of the `plan_samples` candidates are sampled from the BC flow, without selecting them by Q.
        With `plan_horizon` H > 0, each candidate is rolled out for H steps with the dynamics model, taking the action of
        `sample_rollout_actions` at each predicted state, and scored as described in `select_plan`. With H = 0,
        candidates are scored with Q(s, a), so plan_samples = `num_samples` is IFQL's policy, and plan_samples = 1 is the
        BC flow (unlike in fql_plan, where it is the agent's policy).

        Returns:
            Actions of shape (plan_execute_steps, action_dim) from the best candidate.
        """
        rngs = jax.random.split(seed, self.config['plan_horizon'] + 1)
        obs = jnp.repeat(observations[None], self.config['plan_samples'], axis=0)
        noises = jax.random.normal(rngs[0], (self.config['plan_samples'], self.config['action_dim']))
        actions = self.compute_flow_actions(obs, noises)
        return self.select_plan(obs, actions, self.sample_rollout_actions, rngs[1:])

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        check_plan_config(config)
        assert config['plan_rollout_samples'] >= 1, 'plan_rollout_samples must be positive.'
        agent = super().create(seed, ex_observations, ex_actions, config)
        dynamics_def, dynamics_params, stats = create_dynamics(seed, ex_observations, ex_actions, config)
        network = add_dynamics_to_network(agent.network, dynamics_def, dynamics_params, config)
        return agent.replace(network=network, **stats)


def get_config():
    config = add_plan_config(get_ifql_config())
    config.agent_name = 'ifql_plan'  # Agent name.
    config.plan_q_agg = 'min'  # Q aggregation for scoring plans ('min' or 'mean').
    config.plan_rollout_samples = 8  # Number of BC flow actions (K) to pick the best of at each predicted state.
    return config
