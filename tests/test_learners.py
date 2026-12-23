import importlib.util
import os
import tempfile
import unittest

import jax
import numpy as np

from vrp import persist
from vrp.agents import PixelBCLearner, PixelEXPOLearner, PixelVRPLearner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBS, STATE, ACTION = np.zeros((84, 84, 6), np.uint8), np.zeros(9, np.float32), np.zeros(7, np.float32)


def config(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "configs", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kwargs = dict(module.get_config())
    kwargs.pop("model_cls", None)
    return kwargs


def batch(n=8, seed=0):
    rng = np.random.default_rng(seed)
    frames = lambda: rng.integers(256, size=(n, *OBS.shape), dtype=np.uint8)
    states = lambda: rng.normal(size=(n, STATE.size)).astype(np.float32)
    return dict(observations=frames(), next_observations=frames(), states=states(), next_states=states(),
                actions=rng.uniform(-0.9, 0.9, size=(n, ACTION.size)).astype(np.float32),
                rewards=rng.integers(2, size=n).astype(np.float32), masks=np.ones(n, np.float32))


def leaves(tree):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(tree)]


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(leaves(a), leaves(b)))


class LearnerTest(unittest.TestCase):
    """Each learner builds and updates on random data; a donor's weights load where they should."""

    @classmethod
    def setUpClass(cls):
        cls.vrp = PixelVRPLearner.create(0, OBS, ACTION, STATE, **config("vrp_pixel_config"))
        cls.expo = PixelEXPOLearner.create(1, OBS, ACTION, STATE, **config("drlpd_pixel_config"))

    def check_info(self, info):
        self.assertTrue(info)
        for k, v in info.items():
            self.assertTrue(np.isfinite(np.asarray(v)).all(), k)

    def test_vrp_update(self):
        agent, info = self.vrp.update_offline(batch(), 2)
        self.check_info(info)
        self.assertFalse(same(agent.batch_encoder.params, self.vrp.batch_encoder.params))

    def test_bc_update(self):
        agent = PixelBCLearner.create(2, OBS, ACTION, STATE, **config("bc_pixel_config"))
        b = batch()
        _, info = agent.update({k: b[k] for k in ("observations", "states", "actions")})
        self.check_info(info)

    def test_expo_update_and_act(self):
        agent, info = self.expo.update(batch(), 2)
        self.check_info(info)
        action, _ = agent.sample_actions(OBS, STATE)
        self.assertEqual(np.asarray(action).shape, ACTION.shape)

    def test_donor_loading(self):
        with tempfile.TemporaryDirectory() as d:
            persist.save(persist.manager(f"{d}/ckpt"), 1, self.vrp)
            persist.manager(f"{d}/ckpt").wait_until_finished()
            with self.assertRaises(SystemExit):   # runs never resume
                persist.require_new_run(f"{d}/ckpt")
            enc_only = persist.load_encoder(f"{d}/ckpt", self.expo, step=1, parts="all")
            full = persist.load_encoder(f"{d}/ckpt", self.expo, step=1, parts="all_state_mlp1")
        for agent in (enc_only, full):
            self.assertTrue(same(agent.batch_encoder.params, self.vrp.batch_encoder.params))
        mlp = ("Ensemble_0", "VmapStateActionValue_0", "MLP_0", "Dense_0")
        get = lambda a, path: persist._get(a.critic.params, path)
        self.assertTrue(same(get(enc_only, mlp), get(self.expo, mlp)))   # "all": the encoder alone
        self.assertTrue(same(get(full, mlp), get(self.vrp, mlp)))        # VRP: the critic's first layer too
        self.assertTrue(same(full.critic.params["Dense_0"], self.vrp.critic.params["Dense_0"]))


if __name__ == "__main__":
    unittest.main()
