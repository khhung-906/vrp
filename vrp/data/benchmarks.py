import functools

from vrp.data.robomimic_datasets import (ENV_TO_HORIZON_MAP, IMAGE_KEYS, OBS_KEYS, RoboImageD4RLDataset,
                                          egl_renderer, get_robomimic_env_image, require_egl_demos)

ENV_NAMES = list(ENV_TO_HORIZON_MAP)


def load_demos(dataset_path, env_name):
    return RoboImageD4RLDataset(dataset_path, OBS_KEYS, IMAGE_KEYS)


def env_fn(dataset_path, env_name):
    return functools.partial(get_robomimic_env_image, dataset_path, env_name)


def check_rendering(dataset_path, env_name):
    """(gl_renderer, gl_version) of this job's GPU, after checking it renders the demos' frames
    byte for byte. Call before any env exists in this process."""
    renderer = egl_renderer()
    require_egl_demos(dataset_path, env_name)
    return renderer
