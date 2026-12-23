import flax.linen as nn
import jax
import jax.numpy as jnp


class Temperature(nn.Module):
    initial_temperature: float = 1.0

    @nn.compact
    def __call__(self) -> jnp.ndarray:
        log_temp = self.param(
            "log_temp",
            init_fn=lambda key: jnp.full((), jnp.log(self.initial_temperature)),
        )
        return jnp.exp(log_temp)


def update_temperature(temp, entropy, target_entropy):
    """One SAC temperature step towards target_entropy: (new temp TrainState, info)."""
    def loss_fn(params):
        temperature = temp.apply_fn({"params": params})
        loss = temperature * (entropy - target_entropy).mean()
        return loss, {"temperature": temperature, "temperature_loss": loss}

    grads, info = jax.grad(loss_fn, has_aux=True)(temp.params)
    return temp.apply_gradients(grads=grads), info
