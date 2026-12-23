#! /usr/bin/env python
import os
import time

import jax
from absl import app, flags
from etils import epath

from ml_collections import config_flags

import wandb

from vrp import persist
from vrp.agents import optim
from vrp.agents import PixelBCLearner
from vrp.data import benchmarks
from vrp.evaluation import evaluate_image_robo

FLAGS = flags.FLAGS

flags.DEFINE_string("project_name", "bc_pixel", "wandb project name.")
flags.DEFINE_string("wandb_entity", None, "wandb entity (user or team); default: your wandb default.")
flags.DEFINE_enum("env_name", "square", benchmarks.ENV_NAMES, "robomimic task.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_integer("eval_episodes", 40, "Number of episodes used for evaluation.")
flags.DEFINE_integer("log_interval", 1000, "Logging interval.")
flags.DEFINE_integer("eval_interval", 10000, "Eval interval.")
flags.DEFINE_integer("batch_size", 256, "Mini batch size.")
flags.DEFINE_integer("max_steps", int(3e5), "Number of training steps.")
flags.DEFINE_string("ckpt_dir", "./local_runs/bc/ckpt", "Checkpoint directory.")
flags.DEFINE_integer("ckpt_every", 50000, "Steps between checkpoints.")
flags.DEFINE_string("dataset_path", None, "Image hdf5 of the demos.", required=True)
flags.DEFINE_string("run_name", "", "wandb run id; one that exists is refused.")
flags.DEFINE_integer("eval_workers", 32, "Processes for eval rollouts, one env each (at most the job's CPUs).")
config_flags.DEFINE_config_file("config", "configs/bc_pixel_config.py",
                                "Learner config file.", lock_config=False)


def main(_):
    run_dir = epath.Path(FLAGS.ckpt_dir).parent
    if not os.path.exists(FLAGS.dataset_path):   # before the run dir is claimed
        raise SystemExit(f"[fatal] {FLAGS.dataset_path} does not exist")
    gl_renderer, gl_version = benchmarks.check_rendering(FLAGS.dataset_path, FLAGS.env_name)
    persist.require_new_run(FLAGS.ckpt_dir)
    # wandb.init and pin_recipe claim the run.
    wandb.init(entity=FLAGS.wandb_entity, project=FLAGS.project_name, id=FLAGS.run_name or None,
               name=FLAGS.run_name or None, resume="never", tags=["bc", "enc-none"])
    recipe = optim.pin_recipe(run_dir, "supervised", gl_renderer, gl_version)
    wandb.config.update(FLAGS, allow_val_change=True)
    wandb.config.update({**{k: recipe[k] for k in ("weight_decay", "head_weight_decay", "render",
                                                   "gl_renderer", "gl_version")},
                         "optim_recipe": recipe["recipe"], "method": "bc", "encoder_init": "none"},
                        allow_val_change=True)

    # Before the slow dataset load, so a storage problem fails fast.
    mngr = persist.manager(FLAGS.ckpt_dir)
    print(f"[jax {jax.__version__}] devices: {jax.devices()}", flush=True)

    ds = benchmarks.load_demos(FLAGS.dataset_path, FLAGS.env_name)
    ds.seed(FLAGS.seed + 1)   # the demo stream, seeded as in train_pixel_robo.py
    example_obs, example_action, example_state = (
        ds.dataset_dict[k][0].squeeze() for k in ("observations", "actions", "states"))
    env_fn = benchmarks.env_fn(FLAGS.dataset_path, FLAGS.env_name)

    agent = PixelBCLearner.create(FLAGS.seed, example_obs, example_action, example_state,
                                  **FLAGS.config)
    # BC reads no rewards or next observations, the bulk of a batch's transfer.
    ds_iterator = ds.get_iterator(batch_size=FLAGS.batch_size,
                                  keys=("observations", "states", "actions"))

    t_last, step_last = time.time(), 0
    for i in range(FLAGS.max_steps + 1):
        batch = next(ds_iterator)
        agent = optim.set_progress(agent, i, FLAGS.max_steps + 1)
        agent, update_info = agent.update(batch)

        if i % FLAGS.log_interval == 0:
            wandb.log({**{f"training/{k}": v for k, v in update_info.items()},
                       **optim.train_metrics(agent)}, step=i)

        # Checkpoints before the eval, so a failed eval never costs one.
        if i and i % FLAGS.ckpt_every == 0:
            persist.save(mngr, i, agent)
            now = time.time()
            print(f"step {i}  {(i - step_last) / max(now - t_last, 1e-9):.2f} steps/s  checkpointed",
                  flush=True)
            t_last, step_last = now, i
        if i == FLAGS.max_steps and mngr.latest_step() != i:
            persist.save(mngr, i, agent)   # the final checkpoint

        # No eval at step 0: an untrained policy runs every episode to the horizon.
        if FLAGS.eval_interval > 0 and i and i % FLAGS.eval_interval == 0:
            eval_info = evaluate_image_robo(agent, env_fn, num_episodes=FLAGS.eval_episodes,
                                            num_workers=FLAGS.eval_workers)
            wandb.log({f"evaluation/{k}": v for k, v in eval_info.items()}, step=i)

    print(f"DONE at step {FLAGS.max_steps}", flush=True)


if __name__ == "__main__":
    app.run(main)
