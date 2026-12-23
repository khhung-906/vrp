from functools import partial
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.training.train_state import TrainState

import numpy as np

from vrp.agents import optim
from vrp.agents.agent import Agent, make_state, target_copy
from vrp.data.dataset import DatasetDict
from vrp.distributions import TanhNormal
from vrp.networks import (DDPM, MLP, BatchEncoder, PixelActorMultiplexer, PixelMultiplexer, ddpm_noise,
                           ddpm_sampler_state, ddpm_schedule)
from vrp.networks.encoders import make_encoder


@jax.jit
def _select_action(agent, observations, states):
    rng = agent.rng
    latents = agent.encode(jnp.expand_dims(jnp.squeeze(observations), axis=0))
    states = jnp.expand_dims(jnp.squeeze(states), axis=0)

    actor_params = agent.target_actor.params
    if agent.policy == "gaussian":
        action = agent.actor.apply_fn({"params": actor_params}, latents, p=states).mode()
    else:
        actions, rng = ddpm_sampler_state(
            agent.actor.apply_fn, actor_params, agent.T, rng, agent.action_dim,
            latents, states, agent.alphas, agent.alpha_hats, agent.betas, agent.ddpm_temperature)
        action = actions[0]

    rng, _ = jax.random.split(rng, 2)
    return jnp.squeeze(action), rng


class PixelBCLearner(Agent):
    """BC on EXPO's encoder stack: a DDPM (policy='ddpm', denoising loss) or TanhNormal (policy=
    'gaussian', maximum likelihood, acts with the mode) head. With no critic, the BC loss also
    trains the encoder."""
    target_actor: TrainState
    batch_encoder: TrainState
    betas: jnp.ndarray
    alphas: jnp.ndarray
    alpha_hats: jnp.ndarray
    actor_tau: float
    ddpm_temperature: float
    action_dim: int = struct.field(pytree_node=False)
    T: int = struct.field(pytree_node=False)
    policy: str = struct.field(pytree_node=False)

    @classmethod
    def create(cls, seed: int, observations, actions, states, *, policy, hidden_dims, T,
               ddpm_temperature, actor_tau, encoder, latent_dim):
        """observations / actions / states: one example each (image stack, action, proprio)."""
        action_dim = actions.shape[-1]

        rng = jax.random.PRNGKey(seed)
        rng, actor_key, encoder_key = jax.random.split(rng, 3)

        encoder_def = BatchEncoder(encoder_cls=make_encoder(encoder), latent_dim=latent_dim)
        batch_encoder = make_state(encoder_def, optim.encoder_tx(), encoder_key, observations)

        # The heads take encoder latents, not pixels.
        latents = jnp.ones((1, latent_dim))
        actions = jnp.expand_dims(actions, axis=0)
        states = jnp.expand_dims(states, axis=0)

        if policy == "ddpm":
            actor_def = PixelActorMultiplexer(network_cls=DDPM(action_dim), latent_dim=latent_dim)
            init_args = (latents, actions, jnp.zeros((1, 1)))
        elif policy == "gaussian":
            actor_def = PixelMultiplexer(
                network_cls=partial(TanhNormal, partial(MLP, hidden_dims=hidden_dims), action_dim),
                latent_dim=latent_dim)
            init_args = (latents,)
        else:
            raise ValueError(f"Invalid policy: {policy}")
        actor = make_state(actor_def, optim.mlp_tx(), actor_key, *init_args, p=states)
        betas, alphas, alpha_hats = ddpm_schedule(T)

        return cls(
            rng=rng, actor=actor, target_actor=target_copy(actor), batch_encoder=batch_encoder,
            betas=betas, alphas=alphas, alpha_hats=alpha_hats, action_dim=action_dim, T=T,
            actor_tau=actor_tau, ddpm_temperature=ddpm_temperature, policy=policy)

    def eval_actions(self, observations, states):
        action, rng = _select_action(self, observations, states)
        return np.asarray(action), self.replace(rng=rng)

    def update_actor(self, batch: DatasetDict) -> Tuple[Agent, Dict[str, float]]:
        rng = self.rng
        if self.policy == "ddpm":
            time, noise, noisy_actions, rng = ddpm_noise(rng, batch["actions"], self.alpha_hats,
                                                         self.T)
            _, rng = jax.random.split(rng)

        def loss_fn(params):
            latents = self.encode(batch["observations"], params["batch_encoder"])
            if self.policy == "ddpm":
                eps_pred = self.actor.apply_fn({"params": params["actor"]}, latents, noisy_actions,
                                               time, p=batch["states"])
                loss = ((eps_pred - noise) ** 2).sum(axis=-1).mean()
            else:
                dist = self.actor.apply_fn({"params": params["actor"]}, latents, p=batch["states"])
                # the dataset clips actions to 1 - 1e-5, so the tanh log-prob is finite
                loss = -dist.log_prob(batch["actions"]).mean()
            return loss, {"actor_loss": loss}

        grads, info = jax.grad(loss_fn, has_aux=True)(
            {"actor": self.actor.params, "batch_encoder": self.batch_encoder.params})
        actor = self.actor.apply_gradients(grads=grads["actor"])
        batch_encoder = self.batch_encoder.apply_gradients(grads=grads["batch_encoder"])
        target_actor = self.target_actor.replace(params=optax.incremental_update(
            actor.params, self.target_actor.params, self.actor_tau))
        return self.replace(actor=actor, batch_encoder=batch_encoder, target_actor=target_actor,
                            rng=rng), info

    @jax.jit
    def update(self, batch: DatasetDict):
        agent, batch = self.augment(batch, keys=("observations",))
        return agent.update_actor(batch)
