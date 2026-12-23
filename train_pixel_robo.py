#! /usr/bin/env python
import os
import time

import numpy as np
import jax
import jax.numpy as jnp
from absl import app, flags
from etils import epath

from ml_collections import config_flags

import wandb

from vrp import persist
from vrp.agents import optim
from vrp.agents import PixelEXPOLearner, PixelVRPLearner
from vrp.data import benchmarks
from vrp.data.replay_buffer import RoboImageReplayBuffer
from vrp.evaluation import evaluate_image_robo

FLAGS = flags.FLAGS

# learner, wandb method label, default --utd_ratio
LEARNERS = {"PixelEXPOLearner": (PixelEXPOLearner, "expo", 20),
            "PixelVRPLearner": (PixelVRPLearner, "vrp", 5)}

flags.DEFINE_string("project_name", "rlpd", "wandb project name.")
flags.DEFINE_string("wandb_entity", None, "wandb entity (user or team); default: your wandb default.")
flags.DEFINE_enum("env_name", "square", benchmarks.ENV_NAMES, "robomimic task.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_integer("eval_episodes", 40, "Number of episodes used for evaluation.")
flags.DEFINE_integer("log_interval", 1000, "Logging interval.")
flags.DEFINE_integer("eval_interval", 10000, "Eval interval.")
flags.DEFINE_integer("batch_size", 64, "Rows per gradient step, online and offline alike.")
flags.DEFINE_integer("max_steps", 300000, "Online env steps; 0 = offline only (the whole run is --pretrain_steps).")
flags.DEFINE_integer("stop_at", 0, "Exit after this online step (0 = run to --max_steps). The lr schedules "
                     "still run over --max_steps, so the run is an exact prefix of the full one.")
flags.DEFINE_integer("pretrain_steps", 0, "Offline updates of a --max_steps=0 run.")
flags.DEFINE_string("ckpt_dir", "./local_runs/robo/ckpt", "Checkpoint directory.")
flags.DEFINE_integer("ckpt_every", 25000, "Steps between checkpoints.")
flags.DEFINE_string("dataset_path", None, "Image hdf5 of the demos.", required=True)
flags.DEFINE_string("run_name", "", "wandb run id; one that exists is refused.")
flags.DEFINE_string("init_encoder_ckpt_dir", "",
                    "Donor run's ckpt dir to warm-start the encoder from (see --init_encoder_parts).")
flags.DEFINE_integer("init_encoder_step", -1, "Donor step; -1 = latest.")
flags.DEFINE_enum("init_encoder_parts", "all", ["all", "all_state_mlp1"],
                  "'all': the image encoder (a BC donor). 'all_state_mlp1': also every head's "
                  "state encoder and the critics' first MLP layer (a VRP donor).")
flags.DEFINE_string("encoder_init", "none", "wandb label of the encoder's source (config.encoder_init, "
                    "tag enc-<name>); 'none' without a donor.")
flags.DEFINE_integer("eval_workers", 32, "Processes for eval rollouts, one env each (at most the job's CPUs).")
flags.DEFINE_integer("utd_ratio", 0, "Updates per env step (critic steps per offline update); "
                     "0 = 20 for EXPO, 5 for the offline learner.")
flags.DEFINE_float("encoder_lr", None, "Encoders' peak lr; default optim.ENCODER_LR.")
config_flags.DEFINE_config_file("config", "configs/drlpd_pixel_config.py",
                                "Learner config file.", lock_config=False)

# Recipe fields logged to wandb config under these names.
RECIPE_LOG_KEYS = ("weight_decay", "head_weight_decay", "encoder_lr", "head_lr", "render", "gl_renderer",
                   "gl_version")


@jax.jit
def combine_half(one_dict, other_dict):
    """Interleave an offline and an online batch row by row, on device."""
    return {k: jnp.stack([v, other_dict[k]], axis=1).reshape((-1, *v.shape[1:]))
            for k, v in one_dict.items()}


def main(_):
    _cls, method, default_utd = LEARNERS[FLAGS.config.model_cls]
    donor = bool(FLAGS.init_encoder_ckpt_dir)
    run_dir = epath.Path(FLAGS.ckpt_dir).parent
    # Before the run dir is claimed, so a typo does not use up the run name.
    if (method == "vrp") != (FLAGS.max_steps == 0) or bool(FLAGS.pretrain_steps) != (method == "vrp"):
        raise SystemExit("[fatal] VRP runs offline (--max_steps=0 --pretrain_steps=N), EXPO online "
                         "(--max_steps>0, no --pretrain_steps)")
    for p in [FLAGS.dataset_path] + ([FLAGS.init_encoder_ckpt_dir] if donor else []):
        if not os.path.exists(p):
            raise SystemExit(f"[fatal] {p} does not exist")
    donor_step = None if FLAGS.init_encoder_step < 0 else FLAGS.init_encoder_step
    if donor:
        persist.require_donor_step(FLAGS.init_encoder_ckpt_dir, donor_step)
    gl_renderer, gl_version = benchmarks.check_rendering(FLAGS.dataset_path, FLAGS.env_name)
    if donor:
        persist.require_egl_donor(FLAGS.init_encoder_ckpt_dir)
    persist.require_new_run(FLAGS.ckpt_dir)
    # Labels for filtering runs in wandb. wandb.init and pin_recipe claim the run.
    encoder_init = FLAGS.encoder_init if donor else "none"
    wandb.init(entity=FLAGS.wandb_entity, project=FLAGS.project_name, id=FLAGS.run_name or None,
               name=FLAGS.run_name or None, resume="never", tags=[method, f"enc-{encoder_init}"])
    recipe = optim.pin_recipe(run_dir, "rl", gl_renderer, gl_version, encoder_lr=FLAGS.encoder_lr,
                              pretrained=donor)
    if FLAGS.utd_ratio <= 0:
        FLAGS.utd_ratio = default_utd
        print(f"[utd] --utd_ratio={FLAGS.utd_ratio} ({FLAGS.config.model_cls} default)", flush=True)
    wandb.config.update(FLAGS, allow_val_change=True)
    wandb.config.update({k: recipe[k] for k in RECIPE_LOG_KEYS}, allow_val_change=True)
    wandb.config.update({"method": method, "encoder_init": encoder_init,
                         "encoder_parts": FLAGS.init_encoder_parts if donor else "none",
                         "optim_recipe": recipe["recipe"]}, allow_val_change=True)

    # Before the slow dataset load, so a storage problem fails fast.
    mngr = persist.manager(FLAGS.ckpt_dir)
    last_step = min(FLAGS.max_steps, FLAGS.stop_at) if FLAGS.stop_at > 0 else FLAGS.max_steps
    print(f"[jax {jax.__version__}] devices: {jax.devices()}", flush=True)

    ds = benchmarks.load_demos(FLAGS.dataset_path, FLAGS.env_name)
    ds.seed(FLAGS.seed + 1)   # the demo stream, apart from the replay buffer's (FLAGS.seed)
    example_obs, example_action, example_state = (
        ds.dataset_dict[k][0].squeeze() for k in ("observations", "actions", "states"))
    env_fn = benchmarks.env_fn(FLAGS.dataset_path, FLAGS.env_name)

    kwargs = dict(FLAGS.config)
    kwargs.pop("model_cls")
    agent = _cls.create(FLAGS.seed, example_obs, example_action, example_state, **kwargs)
    if donor:
        agent = persist.load_encoder(FLAGS.init_encoder_ckpt_dir, agent, parts=FLAGS.init_encoder_parts,
                                     step=donor_step)

    def log_train(info, prefix, step):
        wandb.log({**{f"{prefix}/{k}": v for k, v in info.items()}, **optim.train_metrics(agent)},
                  step=step)

    def evaluate(prefix, step):
        info = evaluate_image_robo(agent, env_fn, num_episodes=FLAGS.eval_episodes,
                                   num_workers=FLAGS.eval_workers)
        wandb.log({f"{prefix}/{k}": v for k, v in info.items()}, step=step)

    def save(i):
        """Step i's checkpoint (none at step 0); before the step's eval, so a failed eval
        never costs one."""
        nonlocal t_last, step_last
        if i and i % FLAGS.ckpt_every == 0:
            persist.save(mngr, i, agent)
            now = time.time()
            print(f"step {i}  {(i - step_last) / max(now - t_last, 1e-9):.2f} steps/s  checkpointed",
                  flush=True)
            t_last, step_last = now, i

    t_last, step_last = time.time(), 0
    if not FLAGS.max_steps:   # offline (VRP): --pretrain_steps updates on demo batches, no env
        for i in range(FLAGS.pretrain_steps):
            batch = ds.sample(FLAGS.batch_size * FLAGS.utd_ratio)
            agent = optim.set_progress(agent, i, FLAGS.pretrain_steps)
            agent, update_info = agent.update_offline(batch, FLAGS.utd_ratio)
            if i % FLAGS.log_interval == 0:
                log_train(update_info, "offline-training", i)
            save(i)
            # No eval at step 0: an untrained policy runs every episode to the horizon.
            if FLAGS.eval_interval > 0 and i and i % FLAGS.eval_interval == 0:
                evaluate("offline-evaluation", i)
        last_step = FLAGS.pretrain_steps
        persist.save(mngr, last_step, agent)   # the final checkpoint
        if FLAGS.eval_interval > 0:
            evaluate("evaluation", last_step)
    else:
        half = FLAGS.batch_size * FLAGS.utd_ratio // 2   # every batch: half demos, half replay
        replay_buffer = RoboImageReplayBuffer(example_obs, example_action, example_state,
                                              FLAGS.max_steps)
        replay_buffer.seed(FLAGS.seed)
        ds_iterator = ds.get_iterator(batch_size=half)
        replay_iterator = replay_buffer.get_iterator(batch_size=half)
        env = env_fn()
        np.random.seed([FLAGS.seed, 0])   # the env's start positions
        observation = env.reset()
        for i in range(last_step + 1):
            action, agent = agent.sample_actions(observation['obs'], observation['state'])
            next_observation, reward, done, info = env.step(action)
            replay_buffer.insert(dict(
                observations=observation['obs'], states=observation['state'], actions=action,
                rewards=reward, masks=0.0 if done else 1.0, next_states=next_observation['state'],
                next_observations=next_observation['obs']))
            observation = next_observation
            if done:
                observation = env.reset()
                wandb.log({f"training/{k}": v for k, v in info["episode"].items()}, step=i)

            agent = optim.set_progress(agent, i, FLAGS.max_steps + 1)
            online_batch = next(replay_iterator)
            agent, update_info = agent.update(combine_half(next(ds_iterator), online_batch),
                                              FLAGS.utd_ratio)
            if i % FLAGS.log_interval == 0:
                log_train(update_info, "training", i)

            save(i)
            if i == last_step and mngr.latest_step() != i:
                persist.save(mngr, i, agent)   # the final checkpoint
            if FLAGS.eval_interval > 0 and i % FLAGS.eval_interval == 0:
                evaluate("evaluation", i)
        env.close()

    print(f"DONE at step {last_step}", flush=True)


if __name__ == "__main__":
    app.run(main)
