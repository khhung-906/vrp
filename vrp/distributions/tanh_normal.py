from typing import Type

import flax.linen as nn
import jax.numpy as jnp
from tensorflow_probability.substrates import jax as tfp

from vrp.distributions.tanh_transformed import TanhTransformedDistribution
from vrp.networks import default_init

tfd = tfp.distributions


class Normal(nn.Module):
    """A tanh-squashed diagonal Gaussian over base_cls's features, log-std clipped to
    [-20, 2]. Exported as TanhNormal; the class keeps the name Normal because Normal_0 is
    its auto-name in every existing parameter tree."""
    base_cls: Type[nn.Module]
    action_dim: int

    @nn.compact
    def __call__(self, inputs) -> tfd.Distribution:
        x = self.base_cls()(inputs)

        means = nn.Dense(self.action_dim, kernel_init=default_init(), name="OutputDenseMean")(x)
        log_stds = nn.Dense(self.action_dim, kernel_init=default_init(), name="OutputDenseLogStd")(x)
        log_stds = jnp.clip(log_stds, -20, 2)

        distribution = tfd.MultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds))
        return TanhTransformedDistribution(distribution)


TanhNormal = Normal
