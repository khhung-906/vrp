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
from vrp.networks import (MLP, BatchEncoder, Ensemble, PixelMultiplexer, StateActionValue,
                           subsample_image_ensemble)
from vrp.networks.encoders import make_encoder

_BC_SEED_OFFSET = 15485863  # pi_bc's init seed, apart from the actor's


class PixelVRPLearner(Agent):
    """VRP: a critic trained with a conservative value regulariser (a soft max over random and
    policy actions pushed down, the data actions, averaged with pi_bc's, pushed up) plus the
    Bellman MSE; a SAC actor on it, and pi_bc by maximum likelihood."""
    critic: TrainState
    target_critic: TrainState
    batch_encoder: TrainState
    bc_actor: TrainState
    temp: TrainState
    tau: float
    discount: float
    target_entropy: float
    num_qs: int = struct.field(pytree_node=False)
    num_min_qs: int = struct.field(pytree_node=False)   # RedQ's M
    vrp_alpha: float = struct.field(pytree_node=False)
    vrp_n_actions: int = struct.field(pytree_node=False)
    up_bc_weight: float = struct.field(pytree_node=False)
    td_weight: float = struct.field(pytree_node=False)

    @classmethod
    def create(cls, seed: int, observations, actions, states, *, vrp_alpha, up_bc_weight, td_weight,
               vrp_n_actions, hidden_dims, num_qs, num_min_qs, discount, tau, init_temperature,
               temp_lr, encoder, latent_dim):
        """observations / actions / states: one example each (image stack, action, proprio)."""
        assert vrp_n_actions >= 1 and up_bc_weight >= 0.0 and td_weight >= 0.0, (
            vrp_n_actions, up_bc_weight, td_weight)
        action_dim = np.shape(actions)[-1]

        rng = jax.random.PRNGKey(seed)
        rng, actor_key, critic_key, temp_key, encoder_key = jax.random.split(rng, 5)

        encoder_def = BatchEncoder(encoder_cls=make_encoder(encoder), latent_dim=latent_dim)
        batch_encoder = make_state(encoder_def, optim.encoder_tx(), encoder_key, observations)

        # The heads take encoder latents, not pixels.
        latents = jnp.ones((1, latent_dim))
        actions = jnp.expand_dims(actions, axis=0)
        states = jnp.expand_dims(states, axis=0)

        actor_def = PixelMultiplexer(
            network_cls=partial(TanhNormal, base_cls=partial(MLP, hidden_dims=hidden_dims),
                                action_dim=action_dim),
            latent_dim=latent_dim)
        actor = make_state(actor_def, optim.mlp_tx(), actor_key, latents, p=states)

        critic_base = partial(MLP, hidden_dims=hidden_dims, use_layer_norm=True)
        critic_def = PixelMultiplexer(
            network_cls=partial(Ensemble, net_cls=partial(StateActionValue, base_cls=critic_base),
                                num=num_qs),
            latent_dim=latent_dim)
        critic = make_state(critic_def, optim.mlp_tx(), critic_key, latents, actions, p=states)

        temp = make_state(Temperature(init_temperature),
                          optim.logged(optax.adam, learning_rate=temp_lr), temp_key)

        # pi_bc: a fresh init of the actor's network, with its own optimizer
        bc_key = jax.random.PRNGKey(int(seed) + _BC_SEED_OFFSET)
        bc_actor = make_state(actor_def, optim.mlp_tx(), bc_key, latents, p=states)

        return cls(
            rng=rng, actor=actor, critic=critic, target_critic=target_copy(critic),
            batch_encoder=batch_encoder, bc_actor=bc_actor, temp=temp, tau=tau, discount=discount,
            target_entropy=-action_dim / 2, num_qs=num_qs, num_min_qs=num_min_qs,
            vrp_alpha=float(vrp_alpha), vrp_n_actions=int(vrp_n_actions),
            up_bc_weight=float(up_bc_weight), td_weight=float(td_weight))

    def eval_actions(self, observations, states):
        """The policy's mode."""
        return np.asarray(_select_action(self, observations, states)), self

    def update_critic(self, batch: DatasetDict) -> Tuple[Agent, Dict[str, float]]:
        n = self.vrp_n_actions
        batch_size, action_dim = batch["actions"].shape
        states = batch["states"]

        # pi at s and at s' reads the encoder detached
        latents_sg = self.encode(batch["observations"])
        next_latents = self.encode(batch["next_observations"])
        cur_dist = self.actor.apply_fn({"params": self.actor.params}, latents_sg, p=states)
        next_dist = self.actor.apply_fn({"params": self.actor.params}, next_latents,
                                        p=batch["next_states"])

        # the TD target's keys, drawn whatever td_weight so every ablation shares the stream
        key_s, rng = jax.random.split(self.rng)
        key_a, _, rng = jax.random.split(rng, 3)

        # the regulariser's negatives, scored at s: blocks [uniform | pi(.|s') | pi(.|s)] of n x B
        key_r, key_c, key_n, rng = jax.random.split(rng, 4)
        rand_actions = jax.random.uniform(key_r, (n, batch_size, action_dim), minval=-1.0, maxval=1.0)
        cur_actions = cur_dist.sample(seed=key_c, sample_shape=(n,))
        cur_log_probs = cur_dist.log_prob(cur_actions)                           # (n, B)
        next_actions = next_dist.sample(seed=key_n, sample_shape=(n,))
        next_log_probs = next_dist.log_prob(next_actions)                        # (n, B)
        neg_actions = jnp.concatenate([rand_actions, next_actions, cur_actions], axis=0
                                      ).reshape(3 * n * batch_size, action_dim)
        rand_log_density = float(np.log(0.5 ** action_dim))

        if self.up_bc_weight > 0.0:   # pi_bc's actions, pushed up next to a_data
            key_bc, _ = jax.random.split(jax.random.fold_in(key_c, 2))
            bc_dist = self.bc_actor.apply_fn({"params": self.bc_actor.params}, latents_sg, p=states)
            bc_actions = bc_dist.sample(seed=key_bc, sample_shape=(1,))
        _, _, rng = jax.random.split(rng, 3)
        td_info = {}
        if self.td_weight > 0.0:   # the TD target, outside the gradient
            target_params = subsample_image_ensemble(
                key_s, self.target_critic.params, self.num_min_qs, self.num_qs)
            target_actions = next_dist.sample(seed=key_a, sample_shape=(n,))     # (n, B, A)
            next_q = self.target_critic.apply_fn(
                {"params": target_params}, jnp.tile(next_latents, (n, 1)),
                target_actions.reshape(n * batch_size, action_dim),
                p=jnp.tile(batch["next_states"], (n, 1)))
            # max over the n actions of the min over the num_min_qs heads
            next_q = next_q.min(axis=0).reshape(n, batch_size).max(axis=0)
            y = batch["rewards"] + self.discount * batch["masks"] * next_q
            td_info = {"target_q": y.mean()}

        def loss_fn(params):
            latents = self.encode(batch["observations"], params["batch_encoder"])

            def z_of(acts, k):
                """z(s, a) for k action blocks of B rows each: (num_qs, k, B)."""
                return self.critic.apply_fn(
                    {"params": params["critic"]}, jnp.tile(latents, (k, 1)), acts,
                    p=jnp.tile(states, (k, 1))).reshape(-1, k, batch_size)

            z_data = z_of(batch["actions"], 1)[:, 0]                       # (num_qs, B)
            z_neg = z_of(neg_actions, 3 * n)
            z_rand, z_next, z_cur = z_neg[:, :n], z_neg[:, n:2 * n], z_neg[:, 2 * n:]
            # importance-weighted logsumexp over the negatives
            cat_z = jnp.concatenate([z_rand - rand_log_density, z_next - next_log_probs[None],
                                     z_cur - cur_log_probs[None]], axis=1)
            ood_z = jax.scipy.special.logsumexp(cat_z, axis=1)
            share = jax.nn.softmax(cat_z, axis=1)
            info = {"vrp_share_rand": share[:, :n].sum(axis=1).mean()}

            z_up = z_data
            if self.up_bc_weight > 0.0:
                z_bc = z_of(bc_actions.reshape(batch_size, action_dim), 1).mean(axis=1)
                z_up = (z_data + self.up_bc_weight * z_bc) / (1.0 + self.up_bc_weight)
                info.update(vrp_q_up_bc=z_bc.mean(), q_bc_gap=(z_data - z_bc).mean())
            vrp_diff = (ood_z - z_up).mean()

            td_loss = 0.0
            if self.td_weight > 0.0:
                bellman = ((z_data - y) ** 2).mean()
                td_loss = self.td_weight * bellman
                info.update(bellman_loss=bellman)
            critic_loss = self.vrp_alpha * vrp_diff + td_loss
            info.update(td_info)
            info.update(critic_loss=critic_loss, vrp_diff=vrp_diff, q=z_data.mean(),
                        vrp_q_rand=z_rand.mean(), vrp_q_pi=z_cur.mean(), vrp_q_next=z_next.mean())
            return critic_loss, info

        grads, info = jax.grad(loss_fn, has_aux=True)(
            {"critic": self.critic.params, "batch_encoder": self.batch_encoder.params})
        critic = self.critic.apply_gradients(grads=grads["critic"])
        batch_encoder = self.batch_encoder.apply_gradients(grads=grads["batch_encoder"])
        target_critic = self.target_critic.replace(params=optax.incremental_update(
            critic.params, self.target_critic.params, self.tau))
        return self.replace(critic=critic, target_critic=target_critic,
                            batch_encoder=batch_encoder, rng=rng), info

    def update_actor(self, batch: DatasetDict) -> Tuple[Agent, Dict[str, float]]:
        """SAC on the ensemble mean of z. The encoder takes this loss's gradient through the
        actor; the critic reads the latent detached."""
        key, rng = jax.random.split(self.rng)
        _, rng = jax.random.split(rng)
        temperature = self.temp.apply_fn({"params": self.temp.params})

        def loss_fn(params):
            latents = self.encode(batch["observations"], params["batch_encoder"])
            dist = self.actor.apply_fn({"params": params["actor"]}, latents, p=batch["states"])
            actions = dist.sample(seed=key)
            log_probs = dist.log_prob(actions)
            q = self.critic.apply_fn({"params": self.critic.params}, jax.lax.stop_gradient(latents),
                                     actions, p=batch["states"]).mean(axis=0)
            loss = (log_probs * temperature - q).mean()
            return loss, {"actor_loss": loss, "entropy": -log_probs.mean(), "actor_q": q.mean()}

        grads, info = jax.grad(loss_fn, has_aux=True)(
            {"actor": self.actor.params, "batch_encoder": self.batch_encoder.params})
        return self.replace(actor=self.actor.apply_gradients(grads=grads["actor"]), rng=rng,
                            batch_encoder=self.batch_encoder.apply_gradients(
                                grads=grads["batch_encoder"])), info

    def update_bc(self, batch: DatasetDict) -> Tuple[Agent, Dict[str, float]]:
        """pi_bc by maximum likelihood on the data actions, on detached latents."""
        latents = self.encode(batch["observations"])

        def loss_fn(params):
            d = self.bc_actor.apply_fn({"params": params}, latents, p=batch["states"])
            # the dataset clips actions to 1 - 1e-5, so the tanh log-prob is finite
            nll = -d.log_prob(batch["actions"]).mean()
            return nll, {"bc_nll": nll, "bc_mse": ((d.mode() - batch["actions"]) ** 2).sum(-1).mean(),
                         "bc_std": d.distribution.stddev().mean()}

        grads, info = jax.grad(loss_fn, has_aux=True)(self.bc_actor.params)
        return self.replace(bc_actor=self.bc_actor.apply_gradients(grads=grads)), info

    @partial(jax.jit, static_argnames="utd_ratio")
    def update_offline(self, batch: DatasetDict, utd_ratio: int):
        """utd_ratio critic steps on consecutive slices of the batch (info averaged over them),
        then one actor, pi_bc and temperature step on the last slice."""
        agent, batch = self.augment(batch)
        slices = split_utd(batch, utd_ratio)
        agent, critic_infos = jax.lax.scan(lambda a, b: a.update_critic(b), agent, slices)
        info = jax.tree_util.tree_map(lambda x: x.mean(), critic_infos)
        mini_batch = last(slices)
        agent, actor_info = agent.update_actor(mini_batch)
        agent, bc_info = agent.update_bc(mini_batch)
        temp, temp_info = update_temperature(agent.temp, actor_info["entropy"], agent.target_entropy)
        return agent.replace(temp=temp), {**info, **actor_info, **bc_info, **temp_info}


@jax.jit
def _select_action(agent, observations, states):
    """Encode one observation and take the policy's mode, as one kernel."""
    latents = agent.encode(jnp.expand_dims(jnp.squeeze(observations), axis=0))
    dist = agent.actor.apply_fn({"params": agent.actor.params}, latents,
                                p=jnp.expand_dims(jnp.squeeze(states), axis=0))
    return jnp.squeeze(dist.mode())
