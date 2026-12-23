from functools import partial
from typing import Any

import flax.linen as nn
import jax.numpy as jnp

default_init = nn.initializers.xavier_uniform


class TransformerBlock(nn.Module):
    """Pre-LN block: self-attention + GELU MLP (4x), residual around each."""

    embed_dim: int
    num_heads: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        y = nn.LayerNorm(dtype=jnp.float32)(x)
        y = nn.SelfAttention(
            num_heads=self.num_heads, qkv_features=self.embed_dim,
            dtype=self.dtype, kernel_init=default_init())(y)
        x = x + y
        y = nn.LayerNorm(dtype=jnp.float32)(x)
        y = nn.Dense(4 * self.embed_dim, dtype=self.dtype, kernel_init=default_init())(y)
        y = nn.gelu(y)
        y = nn.Dense(self.embed_dim, dtype=self.dtype, kernel_init=default_init())(y)
        return x + y


class ViTEncoder(nn.Module):
    """IBRL / DPPO's small ViT: a two-conv VALID patch stem (8/4 then 3/2; 84x84 -> 9x9 = 81
    tokens), a learned positional embedding, `depth` pre-LN blocks and a final LayerNorm; returns
    the flattened tokens in fp32. Build it through make_encoder(name)."""

    embed_dim: int
    depth: int
    num_heads: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        conv = partial(nn.Conv, dtype=self.dtype, kernel_init=default_init(), padding="VALID")
        x = x - 0.5  # BatchEncoder hands [0, 1]; center as IBRL does
        x = conv(self.embed_dim, (8, 8), (4, 4))(x)
        x = nn.relu(x)
        x = conv(self.embed_dim, (3, 3), (2, 2))(x)
        tokens = x.reshape((*x.shape[:-3], -1, x.shape[-1])).astype(jnp.float32)
        pos = self.param("pos_embed", nn.initializers.normal(0.02),
                         (tokens.shape[-2], self.embed_dim))
        x = tokens + pos
        for _ in range(self.depth):
            x = TransformerBlock(self.embed_dim, self.num_heads, dtype=self.dtype)(x)
        x = nn.LayerNorm(dtype=jnp.float32)(x)
        return x.reshape((*x.shape[:-2], -1))


def make_encoder(name: str):
    """BatchEncoder's encoder_cls for a preset name; vit_tiny (0.41M params: bf16 matmuls,
    fp32 norms) is the only one."""
    if name != "vit_tiny":
        raise ValueError(f"unknown encoder {name!r}; only vit_tiny exists")
    return partial(ViTEncoder, embed_dim=128, depth=1, num_heads=4, dtype=jnp.bfloat16)
