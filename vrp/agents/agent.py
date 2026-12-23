from functools import partial

import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.training.train_state import TrainState


@partial(jax.jit, static_argnames="encoder_fn")
def batch_encode(encoder_fn, encoder_params, observations):
    return encoder_fn({"params": encoder_params}, observations)


def random_crop(key, img, padding):
    crop_from = jax.random.randint(key, (2,), 0, 2 * padding + 1)
    crop_from = jnp.concatenate([crop_from, jnp.zeros((1,), dtype=jnp.int32)])
    padded_img = jnp.pad(img, ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    return jax.lax.dynamic_slice(padded_img, crop_from, img.shape)


def random_shift(rng, images, padding=4):
    """Each image shifted by up to `padding` pixels: an edge-padded random crop."""
    key, _ = jax.random.split(rng)
    keys = jax.random.split(key, images.shape[0])
    return jax.vmap(random_crop, (0, 0, None))(keys, images, padding)


def target_copy(state: TrainState) -> TrainState:
    """A target network: `state`'s params without an optimizer, moved by Polyak averaging."""
    return TrainState.create(apply_fn=state.apply_fn, params=state.params,
                             tx=optax.GradientTransformation(lambda _: None, lambda _: None))


def make_state(module, tx, key, *init_args, **init_kwargs) -> TrainState:
    return TrainState.create(apply_fn=module.apply, tx=tx,
                             params=module.init(key, *init_args, **init_kwargs)["params"])


def split_utd(batch, utd_ratio: int):
    """Every array as (utd_ratio, B // utd_ratio, ...): consecutive slices for lax.scan."""
    def split(x):
        assert x.shape[0] % utd_ratio == 0, (x.shape, utd_ratio)
        return x.reshape((utd_ratio, x.shape[0] // utd_ratio) + x.shape[1:])
    return jax.tree_util.tree_map(split, batch)


def last(tree):
    return jax.tree_util.tree_map(lambda x: x[-1], tree)


class Agent(struct.PyTreeNode):
    """The fields every learner has; each learner defines its own eval_actions (EXPO also
    sample_actions, for data collection) and updates."""
    actor: TrainState
    rng: jnp.ndarray

    def encode(self, observations, params=None):
        """batch_encoder latents; pass the encoder's `params` to differentiate through it."""
        return batch_encode(self.batch_encoder.apply_fn,
                            self.batch_encoder.params if params is None else params, observations)

    def augment(self, batch, keys=("observations", "next_observations")):
        """(agent, batch) with batch[k] randomly shifted for each k in keys, one rng split each."""
        rng, batch = self.rng, dict(batch)
        for k in keys:
            rng, key = jax.random.split(rng)
            batch[k] = random_shift(key, batch[k])
        return self.replace(rng=rng), batch
