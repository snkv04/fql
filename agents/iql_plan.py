from typing import Any

import jax

from agents.iql import IQLAgent
from agents.iql import get_config as get_iql_config
from agents.planning import (
    GaussianPlannerMixin,
    add_dynamics_to_network,
    add_gaussian_plan_config,
    check_plan_config,
    create_dynamics,
)


class IQLPlanAgent(GaussianPlannerMixin, IQLAgent):
    """IQL agent with a learned dynamics model for test-time planning.

    The value function, critic, and policy are trained exactly as in IQL. A dynamics model f(s, a) -> s' is trained
    alongside them on the same batches, with an MSE loss on normalized states, and is only used by `plan_actions`.
    """

    # Normalization statistics of the dynamics model (set from the dataset with `set_dynamics_stats`).
    obs_mean: Any = None
    obs_std: Any = None
    delta_mean: Any = None
    delta_std: Any = None

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss (IQL loss + dynamics loss).

        The dynamics model has its own parameters, so adding its loss does not change the IQL updates.
        """
        loss, info = super().total_loss(batch, grad_params, rng=rng)

        dynamics_loss, dynamics_info = self.dynamics_loss(batch, grad_params)
        for k, v in dynamics_info.items():
            info[f'dynamics/{k}'] = v

        return loss + dynamics_loss, info

    def frozen_modules(self):
        """Return the names of the network modules that are frozen (not updated)."""
        return super().frozen_modules() + (['dynamics'] if self.config['freeze_dynamics'] else [])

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
        dynamics_def, dynamics_params, stats = create_dynamics(seed, ex_observations, ex_actions, config)
        network = add_dynamics_to_network(agent.network, dynamics_def, dynamics_params, config)
        return agent.replace(network=network, **stats)


def get_config():
    config = add_gaussian_plan_config(get_iql_config())
    config.agent_name = 'iql_plan'  # Agent name.
    return config
