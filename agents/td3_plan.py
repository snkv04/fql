from functools import partial
from typing import Any

import jax
import optax

from agents.planning import GaussianPlannerMixin, add_gaussian_plan_config, check_plan_config, create_dynamics
from agents.td3 import TD3Agent
from agents.td3 import get_config as get_td3_config
from utils.flax_utils import ModuleDict, TrainState


class TD3PlanAgent(GaussianPlannerMixin, TD3Agent):
    """TD3 agent (with an optional actor BC term) with a learned dynamics model for test-time planning.

    The critic and actor are trained exactly as in TD3. A dynamics model f(s, a) -> s' is trained alongside them on the
    same batches, with an MSE loss on normalized states, and is only used by `plan_actions`. It has its own optimizer,
    like the critic and actor, and is updated at every step, like the critic (unless it is frozen).
    """

    dynamics: Any = None  # TrainState of the dynamics model.

    # Normalization statistics of the dynamics model (set from the dataset with `set_dynamics_stats`).
    obs_mean: Any = None
    obs_std: Any = None
    delta_mean: Any = None
    delta_std: Any = None

    @property
    def dynamics_network(self):
        return self.dynamics

    @property
    def critic_network(self):
        return self.critic

    @jax.jit
    def total_loss(self, batch, grad_params=None, rng=None):
        """Compute the losses of all networks with their stored parameters (for validation)."""
        loss, info = super().total_loss(batch, grad_params, rng=rng)
        dynamics_loss, dynamics_info = self.dynamics_loss(batch, self.dynamics.params)
        info.update({f'dynamics/{k}': v for k, v in dynamics_info.items()})
        return loss + dynamics_loss, info

    @partial(jax.jit, static_argnames=('full_update',))
    def update(self, batch, full_update=True):
        """Update the TD3 networks (see TD3Agent.update) and the dynamics model."""
        agent, info = super().update(batch, full_update=full_update)
        if self.config['freeze_dynamics']:
            new_dynamics = self.dynamics
            _, dynamics_info = self.dynamics_loss(batch, self.dynamics.params)
        else:
            new_dynamics, dynamics_info = self.dynamics.apply_loss_fn(
                loss_fn=lambda grad_params: self.dynamics_loss(batch, grad_params)
            )
        info.update({f'dynamics/{k}': v for k, v in dynamics_info.items()})
        return agent.replace(dynamics=new_dynamics), info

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
        dynamics = TrainState.create(
            ModuleDict({'dynamics': dynamics_def}),
            {'modules_dynamics': dynamics_params},
            tx=optax.adam(learning_rate=config['lr']),
        )
        return agent.replace(dynamics=dynamics, **stats)


def get_config():
    config = add_gaussian_plan_config(get_td3_config())
    config.agent_name = 'td3_plan'  # Agent name.
    return config
