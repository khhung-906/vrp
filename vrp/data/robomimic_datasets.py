import contextlib
import importlib
import io
import multiprocessing
import os

import h5py
import numpy as np

from robomimic.config import config_factory
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils

from vrp.data.dataset import Dataset
from vrp.evaluation import call_spawned

# Proprio only: "object" (ground-truth state) is excluded; it must come from the images.
OBS_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
IMAGE_KEYS = ('agentview_image', 'robot0_eye_in_hand_image')

ENV_TO_HORIZON_MAP = {'lift': 400, 'can': 400, 'square': 400}

# Demos whose stored frames a run re-renders before training (require_egl_demos).
RENDER_CHECK_DEMOS = 3


class NoGPUError(RuntimeError):
    """EGL gave no context on the job's NVIDIA GPU."""


_shown = False


def egl_renderer(gl_ctx=None):
    """(GL_RENDERER, GL_VERSION) of gl_ctx, or of a new EGL context on this job's GPU, printed
    once by the main process. Raises unless MuJoCo renders with EGL on an NVIDIA GPU."""
    global _shown
    importlib.import_module("robosuite")   # robosuite picks EGL unless MUJOCO_GL is osmesa or glx
    if os.environ.get("MUJOCO_GL") != "egl":
        raise RuntimeError(f"[render] MUJOCO_GL={os.environ.get('MUJOCO_GL')!r}: unset it, so robosuite "
                           "renders with EGL on the GPU")
    from OpenGL import GL
    if gl_ctx is None:   # call before any env exists here: the probe leaves no context current
        from robosuite.renderers.context.egl_context import EGLGLContext
        try:
            gl_ctx = EGLGLContext(max_width=8, max_height=8, device_id=-1)
            gl_ctx.make_current()
        except Exception as e:   # e.g. "Cannot initialize a EGL device display"
            raise NoGPUError(f"[render] no usable EGL context on this job's GPU: {e}") from e
    else:
        gl_ctx.make_current()
    vendor, renderer, version = ((GL.glGetString(k) or b"").decode()
                                 for k in (GL.GL_VENDOR, GL.GL_RENDERER, GL.GL_VERSION))
    if "NVIDIA" not in vendor:
        raise NoGPUError(f"[render] EGL renders with {vendor!r} {renderer!r}, not the job's NVIDIA GPU")
    if not _shown and multiprocessing.parent_process() is None:
        print(f"[render] EGL on {renderer} ({version})", flush=True)
        _shown = True
    return renderer, version


def require_egl_demos(dataset_path, env_name):
    """Refuse demos not rendered with EGL, or whose frames this job's GPU and driver do not reproduce
    byte for byte: online and eval frames must be the demos' (a critic tells a ~1/255 difference
    apart). Re-renders a few stored states in a spawned process, through the online env."""
    with h5py.File(dataset_path, "r") as f:
        attrs = {k: str(f["data"].attrs.get(k, "")) for k in ("render", "gl_renderer", "gl_version")}
    if attrs["render"] != "egl":
        raise SystemExit(f"[fatal] {dataset_path} was rendered with {attrs['render'] or None!r}, not EGL: "
                         "render the demos with scripts/robomimic/prepare_data.sh")
    frames = call_spawned(_frame_diffs, dataset_path, env_name, RENDER_CHECK_DEMOS)
    bad = [f"{d} step {t}: max diff {m}, {frac:.2%} of values differ" for d, t, m, frac in frames if m]
    if bad:
        raise SystemExit(f"[fatal] this GPU renders the demos' states differently from {dataset_path}, "
                         f"which was rendered on {attrs['gl_renderer']} ({attrs['gl_version']}): "
                         + "; ".join(bad) + ". Render the demos on this kind of GPU and driver "
                         "(scripts/robomimic/prepare_data.sh).")
    print(f"[render] {len(frames)} demo frames re-rendered here match {dataset_path} byte for byte",
          flush=True)


def _frame_diffs(dataset_path, env_name, n_demos):
    """(demo, step, max |diff|, fraction of differing values) of the stored frames against the
    online env's renders of the same states, at the first and middle step of n_demos demos."""
    env = get_robomimic_env_image(dataset_path, env_name)
    out = []
    try:
        with h5py.File(dataset_path, "r") as f:
            for d in sorted(f["data"], key=lambda k: int(k[5:]))[:n_demos]:
                g = f["data"][d]
                states = g["states"][()]
                # as the demos were rendered: the demo's model, then each state set over it
                obs = {0: env.env.reset_to({"model": g.attrs["model_file"], "states": states[0]})}
                mid = len(states) // 2
                if mid > 0:
                    obs[mid] = env.env.reset_to({"states": states[mid]})
                for t, o in obs.items():
                    got = env._process_obs(o)["obs"].astype(np.int16)
                    want = np.concatenate([g["obs"][k][t] for k in IMAGE_KEYS], axis=-1)
                    diff = np.abs(got - want)
                    out.append((d, t, int(diff.max()), float((diff > 0).mean())))
    finally:
        env.close()
    return out


class RobosuiteGymImageWrapper():
    def __init__(self, env, horizon):
        self.env = env
        self.horizon = horizon
        self.timestep = 0
        self.returns = 0

    def step(self, action):
        next_obs, reward, _, _ = self.env.step(action)
        next_obs = self._process_obs(next_obs)
        success = self.env.is_success()["task"]

        self.timestep += 1
        self.returns += reward
        terminated = bool(success) or self.timestep >= self.horizon
        info = {}
        if terminated:
            info['episode'] = {"return": self.returns, "length": self.timestep}
        return next_obs, reward, terminated, info

    def close(self):
        # Free the GL context before exit: robosuite's atexit eglTerminate otherwise beats __del__.
        self.env.env.close()

    def reset(self):
        obs = self.env.reset()
        state_dict = self.env.get_state()
        # Hack that is necessary for robosuite tasks for deterministic action playback
        obs = self.env.reset_to(state_dict)
        obs = self._process_obs(obs)
        self.timestep = 0
        self.returns = 0
        return obs

    def _process_obs(self, obs):
        """{'obs': the (H, W, 6) uint8 stack of the IMAGE_KEYS cameras (robomimic
        hands them over as float (3, H, W) in [0, 1]), 'state': the OBS_KEYS
        proprio}."""
        new_obs = np.concatenate([obs[k] for k in OBS_KEYS], axis=-1)
        obs_arr = {}
        obs_arr['obs'] = np.concatenate(
            [np.clip(np.rint(np.transpose(obs[img_key], (1, 2, 0)) * 255.0), 0, 255).astype(np.uint8)
             for img_key in IMAGE_KEYS], axis=-1)
        obs_arr['state'] = new_obs
        return obs_arr


def process_robomimic_image(file_path, obs_keys=OBS_KEYS, image_keys=IMAGE_KEYS):
    """Every demo of an image hdf5, in h5py key order: actions / rewards / terminals, the obs_keys
    proprio as observations / next_observations, and each image_keys camera as <key>_obs /
    <key>_next_obs (uint8, as stored)."""
    with h5py.File(file_path, 'r') as f:
        demos = list(f['data'].values())

        def cat(get):
            return np.concatenate([get(d) for d in demos])

        dataset = {
            'actions': cat(lambda d: d['actions'][()]),
            'rewards': cat(lambda d: d['rewards'][()]),
            'terminals': cat(lambda d: d['dones'][()]),
            'observations': cat(lambda d: np.concatenate([d['obs'][k][()] for k in obs_keys], axis=1)),
            'next_observations': cat(
                lambda d: np.concatenate([d['next_obs'][k][()] for k in obs_keys], axis=1)),
        }
        for k in image_keys:
            dataset[f'{k}_obs'] = cat(lambda d: d['obs'][k][()])
            dataset[f'{k}_next_obs'] = cat(lambda d: d['next_obs'][k][()])
    return dataset


def get_robomimic_env_image(dataset_path, env_name):
    """The task's env, built from the dataset's metadata, rendering the IMAGE_KEYS
    cameras offscreen with EGL on the job's GPU (checked by egl_renderer)."""

    config = config_factory(algo_name='iql')
    config.observation.modalities.obs.rgb = IMAGE_KEYS

    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)
    # The sparse benchmark reward, whatever the metadata says.
    env_meta["env_kwargs"]["reward_shaping"] = False

    with contextlib.redirect_stdout(io.StringIO()):   # robomimic prints its obs spec and env per env
        ObsUtils.initialize_obs_utils_with_config(config)
        env = EnvUtils.create_env_from_metadata(
            env_meta=env_meta,
            render=False,
            render_offscreen=True,
            use_image_obs=True,
        )
    egl_renderer(env.env.sim._render_context_offscreen.gl_ctx)
    return RobosuiteGymImageWrapper(env, ENV_TO_HORIZON_MAP[env_name])


class RoboImageD4RLDataset(Dataset):
    NAME = "demo dataset"

    def __init__(self, dataset_path, obs_keys=OBS_KEYS, image_keys=IMAGE_KEYS):
        """The demos of dataset_path (process_robomimic_image)."""
        dataset = process_robomimic_image(dataset_path, obs_keys, image_keys)
        lim = 1 - 1e-5
        dataset['actions'] = np.clip(dataset['actions'], -lim, lim)
        dataset_dict = {
            'states': dataset['observations'].astype(np.float32),
            'actions': dataset['actions'].astype(np.float32),
            'rewards': dataset['rewards'].astype(np.float32),
            'masks': 1.0 - dataset['terminals'].astype(np.float32),
            'next_states': dataset['next_observations'].astype(np.float32),
            'observations': np.concatenate([dataset[f'{k}_obs'] for k in image_keys], axis=-1),
            'next_observations': np.concatenate([dataset[f'{k}_next_obs'] for k in image_keys], axis=-1),
        }

        super().__init__(dataset_dict)
