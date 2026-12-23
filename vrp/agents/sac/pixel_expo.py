from functools import partial
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.training.train_state import TrainState

from vrp.agents import optim
from vrp.agents.agent import Agent, last, make_state, split_utd, target_copy
from vrp.agents.sac.temperature import Temperature, update_temperature
from vrp.data.dataset import DatasetDict
from vrp.distributions import TanhNormal
from vrp.networks import (DDPM, MLP, BatchEncoder, Ensemble, PixelActorMultiplexer,
                           PixelEditMultiplexer, PixelMultiplexer, StateActionValue, ddpm_noise,
                           ddpm_sampler_state, ddpm_schedule, subsample_image_ensemble)
from vrp.networks.encoders import make_encoder


def _sample_actions(rng, apply_fn, params, observations, states, actions):
    key, rng = jax.random.split(rng)
    dist = apply_fn({"params": params}, observations, actions=actions, p=states)
    return dist.sample(seed=key), rng


class PixelEXPOLearner(Agent):
    """EXPO: a DDPM base policy, a TanhNormal edit policy on its actions, and a critic ensemble
    whose argmax over base candidates and their edits both acts and builds the Bellman target."""
    critic: TrainState
    batch_encoder: TrainState
    target_critic: TrainState
    target_actor: TrainState
    residual_actor: TrainState
    temp: TrainState
    betas: jnp.ndarray
    alphas: jnp.ndarray
    alpha_hats: jnp.ndarray
    action_dim: int = struct.field(pytree_node=False)
    T: int = struct.field(pytree_node=False)
    N: int = struct.field(pytree_node=False)
    train_N: int = struct.field(pytree_node=False)
    nr_samples: int = struct.field(pytree_node=False)
    nr_samples_train: int = struct.field(pytree_node=False)
    utd_main: int = struct.field(pytree_node=False)   # base-policy steps per update()
    r_action_scale: float = struct.field(pytree_node=False)
    actor_tau: float
    tau: float
    discount: float
    target_entropy: float
    num_qs: int = struct.field(pytree_node=False)
    num_min_qs: int = struct.field(pytree_node=False)   # RedQ's M

    @classmethod
    def create(cls, seed: int, observations, actions, states, *, T, N, train_N, nr_samples,
               nr_samples_train, r_action_scale, utd_main, hidden_dims, num_qs, num_min_qs, discount,
               tau, init_temperature, temp_lr, encoder, latent_dim):
        """observations / actions / states: one example each (image stack, action, proprio)."""
        assert (N > 1 and train_N > 1 and 0 < nr_samples <= N and 0 < nr_samples_train <= train_N
                and utd_main >= 1), (N, train_N, nr_samples, nr_samples_train, utd_main)
        action_dim = np.shape(actions)[-1]

        rng = jax.random.PRNGKey(seed)
        rng, actor_key, critic_key, temp_key = jax.random.split(rng, 4)
        rng, encoder_key = jax.random.split(rng, 2)

        encoder_def = BatchEncoder(encoder_cls=make_encoder(encoder), latent_dim=latent_dim)
        batch_encoder = make_state(encoder_def, optim.encoder_tx(), encoder_key, observations)

        # The heads take encoder latents, not pixels.
        latents = jnp.ones((1, latent_dim))
        actions = jnp.expand_dims(actions, axis=0)
        states = jnp.expand_dims(states, axis=0)

        actor_def = PixelActorMultiplexer(network_cls=DDPM(action_dim), latent_dim=latent_dim)
        actor = make_state(actor_def, optim.mlp_tx(), actor_key, latents, actions, jnp.zeros((1, 1)),
                           p=states)
        betas, alphas, alpha_hats = ddpm_schedule(T)

        residual_actor_def = PixelEditMultiplexer(
            network_cls=TanhNormal(partial(MLP, hidden_dims=hidden_dims), action_dim),
            latent_dim=latent_dim)
        residual_actor = make_state(residual_actor_def, optim.mlp_tx(), actor_key, latents,
                                    actions=jnp.ones((1, action_dim)), p=states)

        critic_def = PixelMultiplexer(
            network_cls=partial(Ensemble, num=num_qs, net_cls=partial(
                StateActionValue, base_cls=partial(MLP, hidden_dims=hidden_dims, use_layer_norm=True))),
            latent_dim=latent_dim)
        critic = make_state(critic_def, optim.mlp_tx(), critic_key, latents, actions, p=states)

        temp = make_state(Temperature(init_temperature),
                          optim.logged(optax.adam, learning_rate=temp_lr), temp_key)

        return cls(
            rng=rng, actor=actor, target_actor=target_copy(actor), residual_actor=residual_actor,
            critic=critic, target_critic=target_copy(critic), batch_encoder=batch_encoder, temp=temp,
            betas=betas, alphas=alphas, alpha_hats=alpha_hats, action_dim=action_dim, T=T, N=N,
            train_N=train_N, nr_samples=nr_samples, nr_samples_train=nr_samples_train,
            utd_main=utd_main, r_action_scale=r_action_scale, actor_tau=0.001, tau=tau,
            discount=discount, target_entropy=-action_dim / 2, num_qs=num_qs, num_min_qs=num_min_qs)

    def sample_actions(self, observations, states):
        action, rng = _select_action(self, observations, states)
        return np.asarray(action), self.replace(rng=rng)

    # Evaluation acts exactly as data collection does.
    eval_actions = sample_actions

    def sample_batch_actions(self, observations, states):
        """The Bellman target's action at each observation: the target critic's argmax over
        train_N base samples plus edits of the first nr_samples_train of them."""
        rng = self.rng
        batch_size = observations.shape[0]
        # update_critic encodes the same observations; XLA merges the two, so hoisting gains nothing.
        latents = self.encode(observations)

        actions, rng = ddpm_sampler_state(
            self.actor.apply_fn, self.actor.params, self.T, rng, self.action_dim,
            jnp.repeat(latents, self.train_N, axis=0), jnp.repeat(states, self.train_N, axis=0),
            self.alphas, self.alpha_hats, self.betas)
        actions = actions.reshape(batch_size, self.train_N, -1)                  # (B, train_N, A)

        n_cand = self.train_N + self.nr_samples_train
        cand_latents = jnp.repeat(latents, n_cand, axis=0)
        cand_states = jnp.repeat(states, n_cand, axis=0)

        key, rng = jax.random.split(rng)
        r_latents = jnp.repeat(latents, self.nr_samples_train, axis=0)
        r_states = jnp.repeat(states, self.nr_samples_train, axis=0)
        d_actions = actions[:, :self.nr_samples_train].reshape(-1, actions.shape[-1])
        edits, rng = _sample_actions(key, self.residual_actor.apply_fn, self.residual_actor.params,
                                     r_latents, r_states, d_actions)
        edited = (edits * self.r_action_scale + d_actions).reshape(batch_size, self.nr_samples_train, -1)
        actions = jnp.concatenate([actions, edited], axis=1)                    # (B, n_cand, A)
        cand_actions = actions.reshape(-1, actions.shape[-1])

        key, rng = jax.random.split(rng)
        target_params = subsample_image_ensemble(
            key, self.target_critic.params, self.num_min_qs, self.num_qs)
        qs = self.target_critic.apply_fn({"params": target_params}, cand_latents, cand_actions,
                                         p=cand_states).min(axis=0).reshape(batch_size, n_cand)
        best = jnp.argmax(qs, axis=1)
        return actions[jnp.arange(batch_size), best]

    def update_residual_actor(self, batch: DatasetDict) -> Tuple[Agent, Dict[str, float]]:
        """The edit policy: SAC on the critic at data action + r_action_scale * edit."""
        key, rng = jax.random.split(self.rng)
        _, rng = jax.random.split(rng)
        _, rng = jax.random.split(rng)
        latents = self.encode(batch["observations"])

        def loss_fn(params):
            dist = self.residual_actor.apply_fn({"params": params}, latents, actions=batch["actions"],
                                                p=batch["states"])
            edits = dist.sample(seed=key)
            log_probs = dist.log_prob(edits)
            edits = edits * self.r_action_scale
            # the scaled edit's density: one log(scale) per dimension
            log_probs -= edits.shape[-1] * jnp.log(self.r_action_scale)
            actions = edits + batch["actions"]
            q = self.critic.apply_fn({"params": self.critic.params}, latents, actions,
                                     p=batch["states"]).mean(axis=0)
            loss = (log_probs * self.temp.apply_fn({"params": self.temp.params}) - q).mean()
            return loss, {"residual_q": q.mean(), "residual_actor_loss": loss,
                          "entropy": -log_probs.mean()}

        grads, info = jax.grad(loss_fn, has_aux=True)(self.residual_actor.params)
        return self.replace(residual_actor=self.residual_actor.apply_gradients(grads=grads),
                            rng=rng), info

    def update_actor(self, batch: DatasetDict) -> Tuple[Agent, Dict[str, float]]:
        """The base policy's denoising step, on detached latents (the critic trains the encoder)."""
        time, noise, noisy_actions, rng = ddpm_noise(self.rng, batch["actions"], self.alpha_hats,
                                                     self.T)
        _, rng = jax.random.split(rng)

        def loss_fn(params):
            eps_pred = self.actor.apply_fn(
                {"params": params}, self.encode(batch["observations"]), noisy_actions, time,
                p=batch["states"])
            loss = ((eps_pred - noise) ** 2).sum(axis=-1).mean()
            return loss, {"actor_loss": loss}

        grads, info = jax.grad(loss_fn, has_aux=True)(self.actor.params)
        actor = self.actor.apply_gradients(grads=grads)
        target_actor = self.target_actor.replace(params=optax.incremental_update(
            actor.params, self.target_actor.params, self.actor_tau))
        return self.replace(actor=actor, target_actor=target_actor, rng=rng), info

    def update_critic(self, batch: DatasetDict) -> Tuple[Agent, Dict[str, float]]:
        next_actions = self.sample_batch_actions(batch["next_observations"], batch["next_states"])
        key, rng = jax.random.split(self.rng)
        target_params = subsample_image_ensemble(
            key, self.target_critic.params, self.num_min_qs, self.num_qs)
        _, rng = jax.random.split(rng)
        next_q = self.target_critic.apply_fn(
            {"params": target_params}, self.encode(batch["next_observations"]), next_actions,
            p=batch["next_states"]).min(axis=0)
        target_q = batch["rewards"] + self.discount * batch["masks"] * next_q
        _, rng = jax.random.split(rng)

        def loss_fn(params):   # the only loss that trains the encoder
            latents = self.encode(batch["observations"], params["batch_encoder"])
            qs = self.critic.apply_fn({"params": params["critic"]}, latents, batch["actions"],
                                      p=batch["states"])
            loss = ((qs - target_q) ** 2).mean()
            return loss, {"critic_loss": loss, "q": qs.mean()}

        grads, info = jax.grad(loss_fn, has_aux=True)(
            {"critic": self.critic.params, "batch_encoder": self.batch_encoder.params})
        critic = self.critic.apply_gradients(grads=grads["critic"])
        batch_encoder = self.batch_encoder.apply_gradients(grads=grads["batch_encoder"])
        target_critic = self.target_critic.replace(params=optax.incremental_update(
            critic.params, self.target_critic.params, self.tau))
        return self.replace(critic=critic, target_critic=target_critic, batch_encoder=batch_encoder,
                            rng=rng), info

    @partial(jax.jit, static_argnames="utd_ratio")
    def update(self, batch: DatasetDict, utd_ratio: int):
        """utd_ratio critic steps on consecutive slices of the batch, then min(utd_main, utd_ratio)
        base-policy steps on the last slices, then one edit-policy and temperature step on the last."""
        # The steps below start from self.rng again, not the augmented rng: it fixes the stream.
        _, batch = self.augment(batch)
        slices = split_utd(batch, utd_ratio)
        agent, critic_infos = jax.lax.scan(lambda a, b: a.update_critic(b), self, slices)
        critic_info = last(critic_infos)
        mini_batch = last(slices)

        base_slices = jax.tree_util.tree_map(lambda x: x[-self.utd_main:], slices)
        agent, base_infos = jax.lax.scan(lambda a, b: a.update_actor(b), agent, base_slices)
        base_info = last(base_infos)

        agent, actor_info = agent.update_residual_actor(mini_batch)
        temp, temp_info = update_temperature(agent.temp, actor_info["entropy"], agent.target_entropy)
        return agent.replace(temp=temp), {**base_info, **actor_info, **temp_info, **critic_info}


@jax.jit
def _select_action(agent, observations, states):
    """Acting as one kernel: N base candidates from target_actor plus an edit of each of the
    first nr_samples of them, ranked by the target critic. The agent's static fields stay
    compile-time constants."""
    rng = agent.rng
    latents = agent.encode(jnp.expand_dims(jnp.squeeze(observations), axis=0)).repeat(agent.N, axis=0)
    states = jnp.expand_dims(jnp.squeeze(states), axis=0).repeat(agent.N, axis=0)

    base_actions, rng = ddpm_sampler_state(
        agent.actor.apply_fn, agent.target_actor.params, agent.T, rng, agent.action_dim,
        latents, states, agent.alphas, agent.alpha_hats, agent.betas)

    key, rng = jax.random.split(rng)
    target_params = subsample_image_ensemble(
        key, agent.target_critic.params, agent.num_min_qs, agent.num_qs)

    # an edit of each of the first nr_samples base candidates, appended to the N candidates
    key, rng = jax.random.split(rng)
    nr = agent.nr_samples
    d_actions = base_actions[:nr]
    edits, rng = _sample_actions(key, agent.residual_actor.apply_fn, agent.residual_actor.params,
                                 latents[:nr], states[:nr], d_actions)
    actions = jnp.concatenate([base_actions, edits * agent.r_action_scale + d_actions], axis=0)

    qs = agent.target_critic.apply_fn(
        {"params": target_params}, jnp.concatenate([latents, latents[:nr]]), actions,
        p=jnp.concatenate([states, states[:nr]])).min(axis=0)
    rng, _ = jax.random.split(rng)
    return jnp.squeeze(actions[jnp.argmax(qs)]), rng
