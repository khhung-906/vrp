from typing import Optional, Type

import flax.linen as nn
import jax.numpy as jnp


default_init = nn.initializers.xavier_uniform


class BatchEncoder(nn.Module):
    """The shared image encoder: uint8 frames -> encoder_cls trunk (named encoder_0)
    -> Dense(latent_dim) -> LayerNorm -> tanh. Every learner applies it outside its
    heads and hands them the latent."""
    encoder_cls: Type[nn.Module]
    latent_dim: int

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        # Frames stay uint8 everywhere off device; scale to [0, 1] here.
        x = observations.astype(jnp.float32) / 255.0
        x = self.encoder_cls(name="encoder_0")(x)
        x = nn.Dense(self.latent_dim, kernel_init=default_init())(x)
        x = nn.LayerNorm()(x)
        return nn.tanh(x)


def _with_state(x, p, latent_dim):
    """[x, tanh(LayerNorm(Dense(p)))], built in the calling head's scope: its top-level
    Dense_0 / LayerNorm_0, which vrp/persist.py loads by that path."""
    y = nn.Dense(latent_dim, kernel_init=default_init())(p)
    y = nn.tanh(nn.LayerNorm()(y))
    return jnp.concatenate([x, y], axis=-1)


class PixelMultiplexer(nn.Module):
    """[latent, state branch] -> network_cls()(x[, actions]): the critics and the
    TanhNormal actors."""
    network_cls: Type[nn.Module]
    latent_dim: int

    @nn.compact
    def __call__(self, observations: jnp.ndarray, actions: Optional[jnp.ndarray] = None,
                 p: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        x = _with_state(observations, p, self.latent_dim)
        if actions is None:
            return self.network_cls()(x)
        return self.network_cls()(x, actions)


class PixelEditMultiplexer(nn.Module):
    """EXPO's edit policy: [latent, state branch, base action] -> network_cls (a
    module instance)."""
    network_cls: Type[nn.Module]
    latent_dim: int

    @nn.compact
    def __call__(self, observations: jnp.ndarray, actions: jnp.ndarray,
                 p: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        x = jnp.concatenate([_with_state(observations, p, self.latent_dim), actions], axis=-1)
        return self.network_cls(x)


class PixelActorMultiplexer(nn.Module):
    """The DDPM actor: [latent, state branch] -> network_cls (a DDPM instance)."""
    network_cls: Type[nn.Module]
    latent_dim: int

    @nn.compact
    def __call__(self, s: jnp.ndarray, a: jnp.ndarray, time: jnp.ndarray,
                 p: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        return self.network_cls(s=_with_state(s, p, self.latent_dim), a=a, time=time)
