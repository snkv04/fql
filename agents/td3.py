import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import Actor, Value


class TD3Agent(flax.struct.PyTreeNode):
    """Twin delayed deep deterministic policy gradient (TD3) agent, with an optional actor BC term.

    The actor loss is that of TD3 (Fujimoto et al., 2018), -Q1(s, pi(s)), plus alpha times the mean squared error
    between pi(s) and the dataset action, averaged over the batch and the action dimensions. With alpha=0, the update
    rule is that of TD3.

    Differences from TD3+BC (Fujimoto & Gu, 2021):
    - To recover TD3 with alpha=0 and keep the Q term identical with and without BC: the Q term is not normalized by the
      mean of |Q|. The BC strength thus depends on the scale of the Q-values, so alpha should be tuned per environment.
    - For consistency with ReBRAC and FQL: alpha multiplies the BC term, not the Q term (higher alpha = more BC).
    - For consistency with the other agents in this codebase: observations are not normalized.

    Differences from both TD3 and TD3+BC, for consistency with the other agents in this codebase:
    - The networks use GELU (not ReLU), critic layer normalization, a small initialization of the actor's final layer
      (so that initial actions are close to 0), and by default 4 hidden layers of 512 units (not 2 of 256).
    - By default, the agent is trained offline, then optionally online. Online, there is no initial random-action phase,
      the exploration noise is clipped to [-0.5, 0.5] (its std is 0.1 by default, see main.py), and the BC term uses
      the actions of the sampled buffer, which can include the agent's own past actions.

    Differences from the update step of this codebase's ReBRAC (agents/rebrac.py):
    - To keep Adam's momentum from moving the actor on steps that skip its update: the actor and critic have separate
      optimizers.
    - For consistency with the TD3 paper: the actor is updated against the updated critic, and the target networks are
      moved toward the updated networks.
    """

    rng: Any
    critic: Any  # TrainState of the critic and the target critic.
    actor: Any  # TrainState of the actor and the target actor.
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng):
        """Compute the TD3 critic loss: the sum of the MSE losses of the two Q functions."""
        next_actions = self.actor.select('target_actor')(batch['next_observations']).mode()
        # Target policy smoothing.
        noise = jnp.clip(
            jax.random.normal(rng, next_actions.shape) * self.config['actor_noise'],
            -self.config['actor_noise_clip'],
            self.config['actor_noise_clip'],
        )
        next_actions = jnp.clip(next_actions + noise, -1, 1)

        # Clipped double Q-learning.
        next_qs = self.critic.select('target_critic')(batch['next_observations'], actions=next_actions)
        next_q = next_qs.min(axis=0)
        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q

        qs = self.critic.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
        critic_loss = jnp.square(qs - target_q).mean(axis=-1).sum()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': qs.mean(),
            'q_max': qs.max(),
            'q_min': qs.min(),
        }

    def actor_loss(self, batch, grad_params):
        """Compute the actor loss: -Q1(s, pi(s)) plus the BC term, with the stored (most recent) critic."""
        actions = self.actor.select('actor')(batch['observations'], params=grad_params).mode()

        # Q loss, with the first Q function only.
        q = self.critic.select('critic')(batch['observations'], actions=actions)[0]
        q_loss = -q.mean()

        # BC loss: MSE averaged over the batch and the action dimensions.
        mse = jnp.square(actions - batch['actions']).mean()
        bc_loss = self.config['alpha'] * mse

        total_loss = q_loss + bc_loss

        return total_loss, {
            'total_loss': total_loss,
            'q_loss': q_loss,
            'bc_loss': bc_loss,
            'mse': mse,
            'q': q.mean(),
        }

    @jax.jit
    def total_loss(self, batch, grad_params=None, rng=None):
        """Compute the losses of both networks with their stored parameters (for validation).

        `grad_params` is unused, since the critic and the actor have separate parameters; it is kept for the
        `agent.total_loss(batch, grad_params=None)` call of main.py.
        """
        del grad_params
        rng = rng if rng is not None else self.rng
        critic_loss, critic_info = self.critic_loss(batch, self.critic.params, rng)
        actor_loss, actor_info = self.actor_loss(batch, self.actor.params)

        info = {f'critic/{k}': v for k, v in critic_info.items()}
        info.update({f'actor/{k}': v for k, v in actor_info.items()})
        return critic_loss + actor_loss, info

    def target_update(self, network, module_name):
        """Return the train state with its target network moved toward its (updated) online network."""
        params = dict(network.params)
        params[f'modules_target_{module_name}'] = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            params[f'modules_{module_name}'],
            params[f'modules_target_{module_name}'],
        )
        return network.replace(params=params)

    @partial(jax.jit, static_argnames=('full_update',))
    def update(self, batch, full_update=True):
        """Update the agent and return a new agent with information dictionary.

        The critic is updated at every call. When `full_update` is True, the actor is then updated against the updated
        critic, and both target networks are moved toward the updated networks.

        A frozen critic or actor is not updated, and neither is its target network. Its loss is still computed, to keep
        the diagnostics.
        """
        new_rng, critic_rng = jax.random.split(self.rng)
        info = {}

        if self.config['freeze_critic']:
            new_critic = self.critic
            _, critic_info = self.critic_loss(batch, self.critic.params, critic_rng)
        else:
            new_critic, critic_info = self.critic.apply_loss_fn(
                loss_fn=lambda grad_params: self.critic_loss(batch, grad_params, critic_rng)
            )
        info.update({f'critic/{k}': v for k, v in critic_info.items()})
        agent = self.replace(critic=new_critic, rng=new_rng)

        if full_update:
            if self.config['freeze_actor']:
                _, actor_info = agent.actor_loss(batch, agent.actor.params)
            else:
                new_actor, actor_info = agent.actor.apply_loss_fn(
                    loss_fn=lambda grad_params: agent.actor_loss(batch, grad_params)
                )
                agent = agent.replace(actor=agent.target_update(new_actor, 'actor'))
            info.update({f'actor/{k}': v for k, v in actor_info.items()})
            if not self.config['freeze_critic']:
                agent = agent.replace(critic=agent.target_update(agent.critic, 'critic'))

        return agent, info

    @jax.jit
    def sample_actions(
        self,
        observations,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor, with clipped Gaussian noise of std `actor_noise * temperature`."""
        actions = self.actor.select('actor')(observations).mode()
        noise = jnp.clip(
            (jax.random.normal(seed, actions.shape) * self.config['actor_noise'] * temperature),
            -self.config['actor_noise_clip'],
            self.config['actor_noise_clip'],
        )
        actions = jnp.clip(actions + noise, -1, 1)
        return actions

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
        rng = jax.random.PRNGKey(seed)
        rng, critic_rng, actor_rng = jax.random.split(rng, 3)

        action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['actor'] = encoder_module()

        # Define networks.
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            encoder=encoders.get('critic'),
        )
        actor_def = Actor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            tanh_squash=config['tanh_squash'],
            state_dependent_std=False,
            const_std=True,
            final_fc_init_scale=config['actor_fc_scale'],
            encoder=encoders.get('actor'),
        )

        def make_train_state(init_rng, name, module_def, ex_args):
            """Return a train state of the module and its target network, initialized to the same parameters."""
            network_def = ModuleDict({name: module_def, f'target_{name}': copy.deepcopy(module_def)})
            params = network_def.init(init_rng, **{name: ex_args, f'target_{name}': ex_args})['params']
            params[f'modules_target_{name}'] = params[f'modules_{name}']
            return TrainState.create(network_def, params, tx=optax.adam(learning_rate=config['lr']))

        critic = make_train_state(critic_rng, 'critic', critic_def, (ex_observations, ex_actions))
        actor = make_train_state(actor_rng, 'actor', actor_def, (ex_observations,))

        return cls(rng, critic=critic, actor=actor, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='td3',  # Agent name.
            lr=3e-4,  # Learning rate (of both the actor and the critic).
            batch_size=256,  # Batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            actor_layer_norm=False,  # Whether to use layer normalization for the actor.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            tanh_squash=True,  # Whether to squash actions with tanh.
            actor_fc_scale=0.01,  # Final layer initialization scale for actor.
            alpha=0.0,  # Actor BC coefficient (0: plain TD3).
            online_alpha=ml_collections.config_dict.placeholder(float),  # alpha during online fine-tuning (None: use alpha).
            freeze_actor_online=False,  # Whether to freeze the actor (and target actor) during online fine-tuning.
            freeze_critic_online=False,  # Whether to freeze the critic (and target critic) during online fine-tuning.
            freeze_actor=False,  # Whether the actor is frozen (set automatically from freeze_actor_online).
            freeze_critic=False,  # Whether the critic is frozen (set automatically from freeze_critic_online).
            actor_freq=2,  # Actor (and target network) update frequency.
            actor_noise=0.2,  # Std of the target policy smoothing noise, and of the collection noise at temperature 1.
            actor_noise_clip=0.5,  # Clipping threshold of the target policy smoothing and collection noise.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
        )
    )
    return config
