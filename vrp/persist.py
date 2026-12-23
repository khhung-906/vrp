import json
import os

import jax
import numpy as np
import orbax.checkpoint as ocp
from etils import epath
from flax.training.train_state import TrainState

from vrp.agents.optim import RECIPE_FILE


def _train_states(agent):
    """The agent's TrainState fields; everything else comes back from create()."""
    return tuple(n for n in agent.__dataclass_fields__ if isinstance(getattr(agent, n), TrainState))


def _abs(path):
    return os.path.abspath(str(path))


def agent_state(agent):
    """Array-leaf pytree of the agent's full training state (params, step, opt_state, rng)."""
    state = {"rng": np.asarray(agent.rng, dtype=np.uint32)}
    for name in _train_states(agent):
        ts = getattr(agent, name)
        # StandardSave/Restore match on dtype, and TrainState.create() leaves step
        # as a python int while apply_gradients makes it an int32 array.
        item = {"params": ts.params, "step": np.array(int(ts.step), np.int32)}
        if ts.opt_state is not None:
            item["opt_state"] = ts.opt_state
        state[name] = item
    return state


def require_new_run(ckpt_dir):
    """Refuse a run dir that already holds ckpt_dir or its optim_recipe.json."""
    ckpt = epath.Path(_abs(ckpt_dir))
    held = [p.name for p in (ckpt, ckpt.parent / RECIPE_FILE) if p.exists()]
    if held:
        raise SystemExit(f"[fatal] {ckpt.parent} already holds {' and '.join(held)}: "
                         "runs never resume; delete it or set RUN_DIR to another directory")


def require_donor_step(ckpt_dir, step=None):
    """Refuse a donor without the committed step `step` (None: any step), before the run is claimed.
    orbax renames a finished step into place, so <step>/default existing is the commit."""
    d = _abs(ckpt_dir)
    have = sorted(int(s) for s in os.listdir(d) if s.isdigit() and os.path.isdir(os.path.join(d, s, "default")))
    if not have or (step is not None and step not in have):
        raise SystemExit(f"[fatal] donor {d} has no committed step {'at all' if step is None else step}; "
                         f"steps there: {have}")


def require_egl_donor(ckpt_dir):
    """Refuse a donor whose optim_recipe.json lacks render 'egl': its encoder saw other frames."""
    path = epath.Path(_abs(ckpt_dir)).parent / RECIPE_FILE
    rec = json.loads(path.read_text()) if path.exists() else {}
    if rec.get("render") != "egl":
        raise SystemExit(f"[fatal] donor {path.parent} has render={rec.get('render')!r} in {RECIPE_FILE}, "
                         "not 'egl': its encoder was trained on frames rendered another way")


def manager(ckpt_dir):
    """Every step is kept; orbax creates the dir."""
    return ocp.CheckpointManager(epath.Path(_abs(ckpt_dir)),
                                 options=ocp.CheckpointManagerOptions(max_to_keep=None),
                                 item_handlers=ocp.StandardCheckpointHandler())


def save(mngr, step, agent):
    mngr.save(step, args=ocp.args.StandardSave(agent_state(agent)))
    mngr.wait_until_finished()


def _leaf_specs(tree, prefix=""):
    # Path-based, not treedef equality, so a plain-dict tree matches FrozenDict params.
    if hasattr(tree, "items"):
        out = {}
        for k, v in tree.items():
            out.update(_leaf_specs(v, f"{prefix}/{k}"))
        return out
    return {prefix: (tuple(np.shape(tree)), str(np.result_type(tree)))}


def _donor_state(ckpt_dir, step=None):
    """A donor's state tree, whatever its learner, on this process's device."""
    if not os.path.isdir(_abs(ckpt_dir)):   # manager() would create it
        raise FileNotFoundError(f"no donor checkpoint dir {_abs(ckpt_dir)}")
    mngr = manager(ckpt_dir)
    have = sorted(mngr.all_steps())
    if not have or (step is not None and step not in have):
        # Fail loudly: silently continuing with a random encoder wastes a run.
        raise FileNotFoundError(f"no donor checkpoint under {_abs(ckpt_dir)}"
                                + (f" for step {step}" if step is not None else "")
                                + f"; steps there: {have}")
    step = mngr.latest_step() if step is None else step
    device = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    target = jax.tree.map(lambda m: jax.ShapeDtypeStruct(m.shape, m.dtype, sharding=device),
                          mngr.item_metadata(step))
    return mngr.restore(step, args=ocp.args.StandardRestore(target))


def load_encoder(ckpt_dir, agent, step=None, parts="all"):
    """Warm-start params from another run (restored by its own metadata, so any learner here).
    parts "all" takes its batch_encoder (a BC donor); "all_state_mlp1" (a VRP donor)
    also each head's state branch and first MLP layer. step None takes the latest."""
    state = _donor_state(ckpt_dir, step)
    if "batch_encoder" not in state:
        # Fail loudly: silently continuing with a random encoder wastes a run.
        raise KeyError(f"{_abs(ckpt_dir)}@{step} has no batch_encoder "
                       f"(its top-level keys: {sorted(state)})")
    donor = state["batch_encoder"]["params"]
    want, got = _leaf_specs(agent.batch_encoder.params), _leaf_specs(donor)
    if want != got:
        lines = [f"  missing from checkpoint: {k} {want[k]}"
                 for k in sorted(set(want) - set(got))]
        lines += [f"  unexpected in checkpoint: {k} {got[k]}"
                  for k in sorted(set(got) - set(want))]
        lines += [f"  {k}: checkpoint {got[k]} != agent {want[k]}"
                  for k in sorted(set(want) & set(got)) if want[k] != got[k]]
        raise ValueError(
            f"encoder mismatch: batch_encoder of {_abs(ckpt_dir)}@{step} "
            f"(another encoder or latent_dim?):\n" + "\n".join(lines)
        )
    updates = {"batch_encoder": agent.batch_encoder.replace(params=donor)}
    print(f"ENCODER warm start: batch_encoder.params <- batch_encoder of {_abs(ckpt_dir)} "
          f"step {step} (parts={parts})", flush=True)
    if parts == "all_state_mlp1":
        updates.update(_load_heads(state, agent, ckpt_dir, step))
    return agent.replace(**updates)


# Both pieces all_state_mlp1 loads are a Dense_0 / LayerNorm_0 pair: a head's state branch,
# the proprio tanh(LayerNorm(Dense(p))) PixelMultiplexer builds in front of it (the top level
# of the head's tree), and its MLP's first layer (in the tree's first MLP_0; critic:
# Ensemble_0/VmapStateActionValue_0/MLP_0; EXPO's diffusion actor has none).
LAYER_KEYS = ("Dense_0", "LayerNorm_0")


def _state_branch_source(name, donor_state):
    """Donor net seeding `name`'s state branch: a target takes its online net's; a
    net the donor lacks (EXPO's residual_actor) takes the same-role critic or actor."""
    base = name[len("target_"):] if name.startswith("target_") else name
    if base in donor_state:
        return base
    return "critic" if "critic" in base else "actor"


def _first_mlp_path(params, prefix=()):
    """Path (tuple of keys) of the first MLP_0 subtree, breadth-first, or None."""
    level = [(prefix, params)]
    while level:
        nxt = []
        for path, tree in level:
            if not hasattr(tree, "keys"):
                continue
            for k in sorted(tree):
                if str(k) == "MLP_0" and hasattr(tree[k], "keys"):
                    return path + (k,)
                nxt.append((path + (k,), tree[k]))
        level = nxt
    return None


def _get(tree, path):
    for k in path:
        tree = tree[k]
    return tree


def _set(tree, path, value):
    """Copy of tree with tree[path] = value (dict / FrozenDict alike)."""
    if not path:
        return value
    k = path[0]
    return type(tree)({**{kk: tree[kk] for kk in tree if kk != k},
                       k: _set(tree[k], path[1:], value)})


def _load_heads(state, agent, ckpt_dir, step):
    """Each head's state branch, then its first MLP layer, from the same donor net; all
    else stays fresh. Strict, except that an actor (architectures differ across learners)
    without a same-path, same-shape donor layer keeps its first layer's init."""
    updates, log, fresh = {}, [], []
    for name in _train_states(agent):
        mine = getattr(agent, name).params
        if name == "batch_encoder" or not all(k in mine for k in LAYER_KEYS):
            continue                      # the encoder, or a head without a state branch
        src = _state_branch_source(name, state)
        donor = state[src]["params"] if state.get(src) else None
        if donor is None or not all(k in donor for k in LAYER_KEYS):
            raise KeyError(
                f"encoder parts 'all_state_mlp1': this agent's {name} has a state encoder "
                f"and {_abs(ckpt_dir)}@{step} has none to give it (looked in '{src}'; "
                f"donor keys: {sorted(state)})")
        want = _leaf_specs({k: mine[k] for k in LAYER_KEYS})
        got = _leaf_specs({k: donor[k] for k in LAYER_KEYS})
        if want != got:
            raise ValueError(
                f"state encoder mismatch: {src} of {_abs(ckpt_dir)}@{step} -> {name}: "
                f"checkpoint {got} != agent {want} (state width / latent_dim?)")
        mine = type(mine)({k: (donor[k] if k in LAYER_KEYS else mine[k]) for k in mine})
        log.append(f"{name} <- {src}")
        path, dpath = _first_mlp_path(mine), _first_mlp_path(donor)
        why = None
        if path is None:
            why = "no MLP_0 in this head"
        elif dpath != path:
            why = f"donor's {src} MLP is at {dpath}, this head's at {path}"
        else:
            layer, have = _get(mine, path), _get(donor, dpath)
            keys = [k for k in LAYER_KEYS if k in layer]
            want = _leaf_specs({k: layer[k] for k in keys})
            got = _leaf_specs({k: have[k] for k in keys}) if all(k in have for k in keys) else None
            if want != got:
                why = f"shape mismatch: checkpoint {got} != agent {want}"
        if why is None:
            mine = _set(mine, path, type(layer)({k: (have[k] if k in keys else layer[k])
                                                 for k in layer}))
            log.append(f"{name}/{'/'.join(map(str, path))} <- {src}")
        elif "critic" in name:
            raise ValueError(
                f"encoder parts 'all_state_mlp1': cannot load the first MLP layer of "
                f"{name} from '{src}' of {_abs(ckpt_dir)}@{step}: {why}")
        else:
            fresh.append(f"{name} ({why})")
        updates[name] = getattr(agent, name).replace(params=mine)
    print(f"HEADS warm start ({'/'.join(LAYER_KEYS)}): " + ", ".join(log)
          + f" of {_abs(ckpt_dir)} step {step}"
          + (f"; first layer kept fresh: {', '.join(fresh)}" if fresh else ""), flush=True)
    return updates
