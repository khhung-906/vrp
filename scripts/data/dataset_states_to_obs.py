"""Re-render a robosuite demo hdf5 from its states (robomimic's script): both cameras at 84x84, on the GPU.

    python scripts/data/dataset_states_to_obs.py --dataset demo.hdf5 --output_name image.hdf5 [--keys subset.json]
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from copy import deepcopy

import h5py
import mujoco
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vrp.data.robomimic_datasets import egl_renderer  # the trainers' own GPU check

import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.tensor_utils as TensorUtils
from robomimic.envs.env_base import EnvBase

CAMERAS = ["agentview", "robot0_eye_in_hand"]
SIZE = 84


def extract_trajectory(env, initial_state, states, actions):
    """Replay states in env for obs, rewards and dones; done is 1 at the trajectory's end
    and wherever s' is a success state."""
    assert isinstance(env, EnvBase)
    assert states.shape[0] == actions.shape[0]

    obs = env.reset_to(initial_state)
    traj = dict(
        obs=[],
        next_obs=[],
        rewards=[],
        dones=[],
        actions=np.array(actions),
        states=np.array(states),
        initial_state_dict=initial_state,
    )
    traj_len = states.shape[0]
    # iteration variable @t is over "next obs" indices
    for t in range(1, traj_len + 1):
        if t == traj_len:
            # play final action to get next observation for last timestep
            next_obs, _, _, _ = env.step(actions[t - 1])
        else:
            next_obs = env.reset_to({"states": states[t]})

        # reward r(s'), AFTER the transition, so this is the current timestep's reward
        r = env.get_reward()
        done = int((t == traj_len) or env.is_success()["task"])

        traj["obs"].append(obs)
        traj["next_obs"].append(next_obs)
        traj["rewards"].append(r)
        traj["dones"].append(done)
        obs = deepcopy(next_obs)

    traj["obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["obs"])
    traj["next_obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["next_obs"])
    return traj


def env_hash():
    """Short hash of the installed packages, so files rendered by different envs are told apart."""
    dists = sorted(f"{d.metadata['Name'].lower()}=={d.version}" for d in importlib.metadata.distributions())
    return hashlib.sha256("\n".join(dists).encode()).hexdigest()[:16]


def dataset_states_to_obs(args):
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=args.dataset)
    env = EnvUtils.create_env_for_data_processing(
        env_meta=env_meta,
        camera_names=CAMERAS,
        camera_height=SIZE,
        camera_width=SIZE,
        reward_shaping=False,
    )
    # The demos are the reference every online and eval frame must match: EGL on the GPU only.
    renderer, version = egl_renderer(env.env.sim._render_context_offscreen.gl_ctx)

    f = h5py.File(args.dataset, "r")
    demos = sorted(f["data"].keys(), key=lambda k: int(k[5:]))
    if args.keys:   # each demo renders from its own model and states, so a subset renders the same
        with open(args.keys) as r:
            keep = set(json.load(r))
        assert keep <= set(demos), f"{args.dataset} lacks {sorted(keep - set(demos))}"
        demos = [d for d in demos if d in keep]

    output_path = os.path.join(args.output_dir or os.path.dirname(args.dataset), args.output_name)
    assert not os.path.exists(output_path), f"{output_path} exists"
    f_out = h5py.File(output_path + ".part", "w")
    data_grp = f_out.create_group("data")
    print("input file: {}".format(args.dataset))
    print("output file: {}".format(output_path))

    total_samples = 0
    for ep in tqdm(demos):
        states = f["data/{}/states".format(ep)][()]
        initial_state = dict(states=states[0], model=f["data/{}".format(ep)].attrs["model_file"])
        actions = f["data/{}/actions".format(ep)][()]
        traj = extract_trajectory(env=env, initial_state=initial_state, states=states, actions=actions)

        # IMPORTANT: keep the source's group names, so the filter keys stay consistent
        ep_data_grp = data_grp.create_group(ep)
        ep_data_grp.create_dataset("actions", data=np.array(traj["actions"]))
        ep_data_grp.create_dataset("states", data=np.array(traj["states"]))
        ep_data_grp.create_dataset("rewards", data=np.array(traj["rewards"]))
        ep_data_grp.create_dataset("dones", data=np.array(traj["dones"]))
        for k in traj["obs"]:
            ep_data_grp.create_dataset("obs/{}".format(k), data=np.array(traj["obs"][k]))
            ep_data_grp.create_dataset("next_obs/{}".format(k), data=np.array(traj["next_obs"][k]))
        ep_data_grp.attrs["model_file"] = traj["initial_state_dict"]["model"]  # model xml for this episode
        ep_data_grp.attrs["num_samples"] = traj["actions"].shape[0]  # number of transitions in this episode
        total_samples += traj["actions"].shape[0]

    for key in f.get("mask", {}):   # the filter keys, restricted to the rendered demos
        names = [x for x in f["mask"][key][()] if x.decode() in demos]
        f_out.create_dataset(f"mask/{key}", data=np.array(names, dtype="S"))

    data_grp.attrs["total"] = total_samples
    data_grp.attrs["env_args"] = json.dumps(env.serialize(), indent=4)  # environment info
    data_grp.attrs["render"] = "egl"
    data_grp.attrs["gl_renderer"] = renderer
    data_grp.attrs["gl_version"] = version
    data_grp.attrs["mujoco_version"] = mujoco.__version__
    data_grp.attrs["env_hash"] = env_hash()
    data_grp.attrs["source"] = os.path.abspath(args.dataset)
    print("Wrote {} trajectories to {}".format(len(demos), output_path))

    f.close()
    f_out.close()
    os.replace(output_path + ".part", output_path)
    env.env.close()   # frees the GL context before robosuite's atexit eglTerminate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="hdf5 whose per-demo states and model_file to replay")
    parser.add_argument("--output_name", type=str, required=True, help="name of the output hdf5; never overwritten")
    parser.add_argument("--output_dir", type=str, default=None, help="default: the directory of --dataset")
    parser.add_argument("--keys", type=str, default=None, help="(optional) a JSON list of the demos to render")
    dataset_states_to_obs(parser.parse_args())
