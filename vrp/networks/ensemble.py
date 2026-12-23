from typing import Type

import flax.linen as nn
import jax


class Ensemble(nn.Module):
    net_cls: Type[nn.Module]
    num: int

    @nn.compact
    def __call__(self, *args):
        ensemble = nn.vmap(
            self.net_cls,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=None,
            # Sized at init only, so apply can run a subset of the members (RedQ's num_min_qs).
            axis_size=self.num if self.is_initializing() else None,
        )
        return ensemble()(*args)


def subsample_image_ensemble(key: jax.random.PRNGKey, params, num_sample: int, num_qs: int):
    """RedQ: num_sample of the critic's num_qs heads, drawn without replacement.
    `params` is a PixelMultiplexer critic tree; only its Ensemble_0 is subsampled."""
    indx = jax.random.choice(key, num_qs, shape=(num_sample,), replace=False)
    return {**params, "Ensemble_0": jax.tree_util.tree_map(lambda x: x[indx], params["Ensemble_0"])}
