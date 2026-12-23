import json
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from etils import epath
from flax.training.train_state import TrainState

ENCODER_LR = 1e-4         # the default; pin_recipe sets a run's value (--encoder_lr)
ENCODER_WARMUP = 15000    # warmup of a run that loads pretrained weights
SCRATCH_WARMUP = 5000     # warmup of a run from random init
MLP_LR = 3e-4             # heads
WEIGHT_DECAY = 0.01       # encoders
# Every head (critics, actors); 0.01 on the heads collapsed a high-UTD critic.
HEAD_WEIGHT_DECAY = 1e-4

# Logged as config.optim_recipe and written into every run's optim_recipe.json; bump
# when any default above, or what the record holds, changes.
RECIPE = "shared_v10"
RECIPE_FILE = "optim_recipe.json"

# The warmup in force, set by pin_recipe.
_WARMUP = ENCODER_WARMUP


class GradNormState(NamedTuple):
    grad_norm: jnp.ndarray


def record_grad_norm() -> optax.GradientTransformation:
    """Identity on updates; keeps the global norm of the last raw gradient in
    its state (read by train_metrics). With UTD > 1 that is the last minibatch."""
    def init(params):
        del params
        return GradNormState(grad_norm=jnp.zeros((), jnp.float32))

    def update(updates, state, params=None):
        del state, params
        return updates, GradNormState(grad_norm=optax.global_norm(updates))

    return optax.GradientTransformation(init, update)


def _with_grad_norm(tx):
    # Every optimizer state is (GradNormState, tx's own state).
    return optax.chain(record_grad_norm(), tx)


def pin_recipe(run_dir, kind: str, gl_renderer: str, gl_version: str, encoder_lr=None, pretrained=False):
    """Set the run's encoder lr and warmup and record them, with the GPU and driver it renders
    on (EGL, always), in <run_dir>/optim_recipe.json. Call before building the agent.
    encoder_lr None takes ENCODER_LR; pretrained sets the warmup."""
    global ENCODER_LR, _WARMUP
    ENCODER_LR = ENCODER_LR if encoder_lr is None else float(encoder_lr)
    _WARMUP = ENCODER_WARMUP if pretrained else SCRATCH_WARMUP
    rec = {"recipe": RECIPE, "kind": kind, "weight_decay": float(WEIGHT_DECAY),
           "head_weight_decay": float(HEAD_WEIGHT_DECAY), "encoder_lr": float(ENCODER_LR),
           "head_lr": float(MLP_LR), "warmup": _WARMUP, "render": "egl", "gl_renderer": gl_renderer,
           "gl_version": gl_version}
    path = epath.Path(str(run_dir)) / RECIPE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec) + "\n")
    print(f"[optim] recipe {rec}", flush=True)
    return rec


def _scheduled(peak: float, weight_decay: float):
    # adamw at lr 1 is -(adam + wd * p); the injected scale multiplies all of
    # it by peak * factor, exactly optax.adamw(peak * factor). factor starts at
    # 1 (peak) so an agent stepped without set_progress still trains.
    return _with_grad_norm(optax.chain(
        optax.adamw(learning_rate=1.0, weight_decay=weight_decay),
        optax.inject_hyperparams(lambda peak, factor: optax.scale(peak * factor))(
            peak=peak, factor=1.0),
    ))


def encoder_tx():
    """For a batch_encoder TrainState: ENCODER_LR and WEIGHT_DECAY, read at call
    time so pin_recipe's --encoder_lr takes effect."""
    return _scheduled(ENCODER_LR, WEIGHT_DECAY)


def mlp_tx():
    """For any MLP head's TrainState: MLP_LR and HEAD_WEIGHT_DECAY."""
    return _scheduled(MLP_LR, HEAD_WEIGHT_DECAY)


def logged(opt_factory, **kwargs):
    """An optimizer outside the recipe (the temperatures). Same updates as
    opt_factory(**kwargs); the wrappers only keep its checkpointed opt_state layout."""
    return _with_grad_norm(optax.inject_hyperparams(opt_factory)(**kwargs))


def _warmup_len(total: int) -> int:
    return min(_WARMUP, max(int(total), 1) // 10)


def encoder_factor(step: int, total: int) -> float:
    """Fraction of ENCODER_LR at trainer step `step` of `total` (0-based):
    warmup, then cosine from 1 down to 0."""
    warmup = _warmup_len(total)
    if step < warmup:
        return step / warmup
    frac = min((step - warmup) / max(total - warmup, 1), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * frac))


def mlp_factor(step: int, total: int) -> float:
    """Fraction of MLP_LR: warmup, then constant 1."""
    warmup = _warmup_len(total)
    return step / warmup if step < warmup else 1.0


def _train_states(agent):
    """The recipe optimizers' TrainStates: neither the targets nor the temperature."""
    for name in agent.__dataclass_fields__:
        ts = getattr(agent, name)
        if isinstance(ts, TrainState) and ts.opt_state is not None and name != "temp":
            yield name, ts


def set_progress(agent, step: int, total: int):
    """Point every recipe optimizer of `agent` at trainer step `step` of `total`, a pure
    function of the two."""
    enc = encoder_factor(step, total)
    mlp = mlp_factor(step, total)
    updates = {}
    for name, ts in _train_states(agent):
        gn, inner = ts.opt_state
        inj = inner[-1]
        old = inj.hyperparams["factor"]
        f = enc if name == "batch_encoder" else mlp
        new_inj = inj._replace(hyperparams={**inj.hyperparams,
                                            "factor": jnp.asarray(f, dtype=old.dtype)})
        updates[name] = ts.replace(opt_state=(gn, (*inner[:-1], new_inj)))
    return agent.replace(**updates)


def train_metrics(agent):
    """What the trainers log every log_interval, for every recipe optimizer's TrainState:
    lr/<net> (its lr now), param_norm/<net> and grad_norm/<net> (the last gradient's)."""
    lrs, norms = {}, {}
    for name, ts in _train_states(agent):
        hp = jax.device_get(ts.opt_state[1][-1].hyperparams)
        lrs[f"lr/{name}"] = float(hp["peak"]) * float(hp["factor"])
        norms[f"param_norm/{name}"] = optax.global_norm(ts.params)
        norms[f"grad_norm/{name}"] = ts.opt_state[0].grad_norm
    return {**lrs, **{k: float(v) for k, v in jax.device_get(norms).items()}}
