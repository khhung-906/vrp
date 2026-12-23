import os
import tempfile
import unittest

import h5py
import numpy as np

from vrp.data import benchmarks
from vrp.data.robomimic_datasets import IMAGE_KEYS, OBS_KEYS


def write_demos(path, state_keys, image_keys, lens, n_state=3):
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        for i, n in enumerate(lens):
            g = f.create_group(f"data/demo_{i}")
            states = rng.normal(size=(n + 1, n_state * len(state_keys))).astype(np.float32)
            frames = rng.integers(256, size=(n + 1, 8, 8, 3 * len(image_keys)), dtype=np.uint8)
            for name, rows in (("obs", slice(0, n)), ("next_obs", slice(1, n + 1))):
                for k, key in enumerate(state_keys):
                    g[f"{name}/{key}"] = states[rows, n_state * k:n_state * (k + 1)]
                for k, key in enumerate(image_keys):
                    g[f"{name}/{key}"] = frames[rows, ..., 3 * k:3 * k + 3]
            g["actions"] = rng.uniform(-1, 1, size=(n, 2)).astype(np.float32)
            g["rewards"] = np.eye(n, dtype=np.float32)[-1]
            g["dones"] = np.eye(n, dtype=np.int64)[-1]


class DemoLoadingTest(unittest.TestCase):
    def check(self, env_name, state_keys, image_keys):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "demos.hdf5")
            write_demos(path, state_keys, image_keys, lens=(4, 6))
            ds = benchmarks.load_demos(path, env_name)
        dd = ds.dataset_dict
        self.assertEqual(len(ds), 10)
        self.assertEqual(dd["observations"].shape, (10, 8, 8, 3 * len(image_keys)))
        self.assertEqual(dd["states"].shape, (10, 3 * len(state_keys)))
        np.testing.assert_array_equal(dd["masks"], 1 - np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 1]))
        np.testing.assert_array_equal(dd["next_observations"][:3], dd["observations"][1:4])

    def test_robomimic_layout(self):
        self.check("lift", OBS_KEYS, IMAGE_KEYS)

    def test_demo_sampling_is_seeded(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "demos.hdf5")
            write_demos(path, OBS_KEYS, IMAGE_KEYS, lens=(5, 7))
            a, b = (benchmarks.load_demos(path, "lift") for _ in range(2))
        a.seed(3)
        b.seed(3)
        for _ in range(3):
            np.testing.assert_array_equal(a.sample(16)["actions"], b.sample(16)["actions"])


if __name__ == "__main__":
    unittest.main()
