from functools import partial
from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp

default_init = nn.initializers.xavier_uniform


def ddpm_schedule(T):
    """(betas, alphas, alpha_hats) of the T-step VP schedule."""
    t = jnp.arange(1, T + 1)
    b_max, b_min = 10., 0.1
    betas = 1 - jnp.exp(-b_min / T - 0.5 * (b_max - b_min) * (2 * t - 1) / T ** 2)
    alphas = 1 - betas
    return betas, alphas, jnp.array([jnp.prod(alphas[:i + 1]) for i in range(T)])


def ddpm_noise(rng, actions, alpha_hats, T):
    """The denoising loss's inputs: per row a step t ~ U{0..T-1}, noise, and the actions
    noised to step t. Returns (t as (B, 1), noise, noisy actions, rng)."""
    key, rng = jax.random.split(rng)
    time = jax.random.randint(key, (actions.shape[0],), 0, T)
    key, rng = jax.random.split(rng)
    noise = jax.random.normal(key, (actions.shape[0], actions.shape[-1]))
    alpha_hat = alpha_hats[time]
    time = jnp.expand_dims(time, axis=1)
    alpha_1 = jnp.expand_dims(jnp.sqrt(alpha_hat), axis=1)
    alpha_2 = jnp.expand_dims(jnp.sqrt(1 - alpha_hat), axis=1)
    return time, noise, alpha_1 * actions + alpha_2 * noise, rng


class FourierFeatures(nn.Module):
    """Learned Fourier features of the diffusion time step."""
    output_size: int

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        w = self.param('kernel', nn.initializers.normal(0.2),
                       (self.output_size // 2, x.shape[-1]), jnp.float32)
        f = 2 * jnp.pi * x @ w.T
        return jnp.concatenate([jnp.cos(f), jnp.sin(f)], axis=-1)


class DDPM(nn.Module):
    """The noise predictor of EXPO's base policy and of BC's policy='ddpm'."""
    action_dim: int

    @nn.compact
    def __call__(self, s: jnp.ndarray, a: jnp.ndarray, time: jnp.ndarray):
        t_ff = FourierFeatures(128)(time)
        cond = DiffusionMLP((256, 256))(t_ff)
        return DiffusionMLPResNet(3, self.action_dim)(jnp.concatenate([a, s, cond], axis=-1))


@partial(jax.jit, static_argnames=('actor_apply_fn', 'act_dim', 'T'))
def ddpm_sampler_state(actor_apply_fn, actor_params, T, rng, act_dim, observations, state, alphas,
                       alpha_hats, betas, sample_temperature=1.0):
    """T reverse DDPM steps from N(0, I) for each row of (observations, state);
    returns (actions in [-1, 1], rng)."""
    batch_size = observations.shape[0]

    def fn(input_tuple, time):
        current_x, rng = input_tuple

        input_time = jnp.expand_dims(jnp.array([time]).repeat(current_x.shape[0]), axis=1)
        eps_pred = actor_apply_fn({"params": actor_params}, observations, current_x, input_time, p=state)

        alpha_1 = 1 / jnp.sqrt(alphas[time])
        alpha_2 = ((1 - alphas[time]) / (jnp.sqrt(1 - alpha_hats[time])))
        current_x = alpha_1 * (current_x - alpha_2 * eps_pred)

        rng, key = jax.random.split(rng, 2)
        z = jax.random.normal(key, shape=(observations.shape[0], current_x.shape[1]))
        z_scaled = sample_temperature * z
        current_x = current_x + (time > 0) * (jnp.sqrt(betas[time]) * z_scaled)
        current_x = jnp.clip(current_x, -1, 1)

        return (current_x, rng), ()

    key, rng = jax.random.split(rng, 2)
    (action_0, rng), () = jax.lax.scan(fn, (jax.random.normal(key, (batch_size, act_dim)), rng),
                                       jnp.arange(T - 1, -1, -1))
    return jnp.clip(action_0, -1, 1), rng


class DiffusionMLP(nn.Module):
    hidden_dims: Sequence[int]

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=default_init())(x)
            if i + 1 < len(self.hidden_dims):
                x = nn.swish(x)
        return x


class MLPResNetBlock(nn.Module):
    features: int

    @nn.compact
    def __call__(self, x):
        residual = x
        x = nn.LayerNorm()(x)
        x = nn.Dense(self.features * 4)(x)
        x = nn.swish(x)
        x = nn.Dense(self.features)(x)
        return residual + x


class DiffusionMLPResNet(nn.Module):
    num_blocks: int
    out_dim: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = nn.Dense(256, kernel_init=default_init())(x)
        for _ in range(self.num_blocks):
            x = MLPResNetBlock(256)(x)
        x = nn.swish(x)
        x = nn.Dense(self.out_dim, kernel_init=default_init())(x)
        return x
