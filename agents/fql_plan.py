from typing import Any

import jax
import jax.numpy as jnp
import ml_collections

from agents.fql import FQLAgent
from agents.fql import get_config as get_fql_config
from agents.planning import (
    PlannerMixin,
    add_dynamics_to_network,
    add_plan_config,
    check_plan_config,
    create_dynamics,
)


class FQLPlanAgent(PlannerMixin, FQLAgent):
    """FQL agent with a learned dynamics model for test-time planning.

    The BC flow, one-step policy, and critic are trained exactly as in FQL. A dynamics model f(s, a) -> s' is trained
    alongside them with an MSE loss on normalized states, and is only used by `plan_actions` at evaluation time.
    `sample_actions` is unchanged, so training, online data collection, and in-training evaluation use the plain FQL
    policy.
    """

    # Normalization statistics of the dynamics model (set from the dataset with `set_dynamics_stats`).
    obs_mean: Any = None
    obs_std: Any = None
    delta_mean: Any = None
    delta_std: Any = None

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None, bc_batch=None, critic_batch=None, dynamics_batch=None):
        """Compute the total loss (FQL loss + dynamics loss).

        The dynamics model has its own parameters, so adding its loss does not change the FQL updates. It is trained on
        `dynamics_batch`, which defaults to `batch` (the one-step policy's batch).
        """
        loss, info = super().total_loss(batch, grad_params, rng=rng, bc_batch=bc_batch, critic_batch=critic_batch)

        dynamics_batch = batch if dynamics_batch is None else dynamics_batch
        dynamics_loss, dynamics_info = self.dynamics_loss(dynamics_batch, grad_params)
        for k, v in dynamics_info.items():
            info[f'dynamics/{k}'] = v

        return loss + dynamics_loss, info

    def frozen_modules(self):
        """Return the names of the network modules that are frozen (not updated)."""
        return super().frozen_modules() + (['dynamics'] if self.config['freeze_dynamics'] else [])

    @jax.jit
    def plan_actions(self, observations, seed):
        """Plan from a single (unbatched) observation and return the first `plan_execute_steps` planned actions.

        `plan_samples` candidates are proposed by the one-step policy with different noises. With `plan_horizon` H > 0,
        each candidate is rolled out for H steps with the dynamics model, taking the one-step policy's action at each
        predicted state, and scored with Q(s_t, a_t) at the predicted states t = 1..H according to `planning_score`
        ('last': t = H, 'best': max over t, 'all': sum over t). With H = 0, candidates are scored with Q(s, a) (best-of-N).
        With H = 0 and plan_samples = 1, this is the plain FQL policy.

        Returns:
            Actions of shape (plan_execute_steps, action_dim) from the best candidate.
        """
        num_samples = self.config['plan_samples']
        rngs = jax.random.split(seed, self.config['plan_horizon'] + 1)

        def policy(obs, rng):
            noises = jax.random.normal(rng, (num_samples, self.config['action_dim']))
            return jnp.clip(self.network.select('actor_onestep_flow')(obs, noises), -1, 1)

        obs = jnp.repeat(observations[None], num_samples, axis=0)
        return self.select_plan(obs, policy(obs, rngs[0]), policy, rngs[1:])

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
        agent = super().create(seed, ex_observations, ex_actions, config)

        # Add the dynamics model to the FQL networks.
        dynamics_def, dynamics_params, stats = create_dynamics(seed, ex_observations, ex_actions, config)
        network = add_dynamics_to_network(agent.network, dynamics_def, dynamics_params, config)
        return agent.replace(network=network, **stats)


def get_config():
    config = add_plan_config(get_fql_config())
    config.agent_name = 'fql_plan'  # Agent name.
    config.freeze_dynamics_online = False  # Whether to freeze the dynamics model during online fine-tuning.
    config.freeze_dynamics = False  # Whether the dynamics model is frozen (set automatically from freeze_dynamics_online).
    config.plan_q_agg = ml_collections.config_dict.placeholder(str)  # Q aggregation for scoring plans ('min' or 'mean'; None: use q_agg).
    return config
