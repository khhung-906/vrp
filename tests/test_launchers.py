import os
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A stand-in python that records its arguments.
FAKE_PYTHON = '#!/bin/bash\nprintf "%s\\n" "$@" > "$ARGS_FILE"\n'


class LauncherTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        os.makedirs(f"{t}/bin")
        with open(f"{t}/bin/python", "w") as f:
            f.write(FAKE_PYTHON)
        os.chmod(f"{t}/bin/python", 0o755)
        self.env = dict(os.environ, PATH=f"{t}/bin:{os.environ['PATH']}", ARGS_FILE=f"{t}/args",
                        DATA_DIR=f"{t}/data", RUN_DIR=f"{t}/runs")

    def tearDown(self):
        self.tmp.cleanup()

    def touch(self, rel):
        path = os.path.join(self.tmp.name, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()

    def run_script(self, *args):
        p = subprocess.run(["bash", *args], cwd=ROOT, env=self.env, capture_output=True, text=True)
        if p.returncode:
            return None, p.stderr
        with open(self.env["ARGS_FILE"]) as f:
            return dict(a.split("=", 1) if "=" in a else (a, "") for a in f.read().split("\n") if a), ""

    def test_robomimic_vrp(self):
        self.touch("data/robomimic/lift/ph/image_v141_egl_5demos.hdf5")
        flags, _ = self.run_script("scripts/robomimic/pretrain_vrp.sh", "lift", "2")
        self.assertEqual(flags["--config.vrp_alpha"], "0.1")
        self.assertEqual(flags["--pretrain_steps"], "300000")
        self.assertEqual(flags["--max_steps"], "0")
        self.assertEqual(flags["--seed"], "2")
        self.assertEqual(flags["--ckpt_dir"], f"{self.tmp.name}/runs/robomimic/lift/vrp/s2/ckpt")

    def test_robomimic_online_from_vrp(self):
        self.touch("data/robomimic/can/mh/image_v141_egl_100demos.hdf5")
        _, err = self.run_script("scripts/robomimic/online_expo.sh", "can", "vrp", "1")
        self.assertIn("pretrain_vrp.sh can 1", err)   # no donor yet
        self.touch("runs/robomimic/can/vrp/s1/ckpt/300000/default/x")
        flags, _ = self.run_script("scripts/robomimic/online_expo.sh", "can", "vrp", "1", "--eval_workers=8")
        self.assertEqual(flags["--stop_at"], "200000")
        self.assertEqual(flags["--max_steps"], "300000")
        self.assertEqual(flags["--init_encoder_parts"], "all_state_mlp1")
        self.assertEqual(flags["--init_encoder_step"], "300000")
        self.assertEqual(flags["--eval_workers"], "8")

    def test_robomimic_online_from_bc_and_scratch(self):
        self.touch("data/robomimic/square/ph/image_v141_egl.hdf5")
        self.touch("runs/robomimic/square/bc/s1/ckpt/300000/default/x")
        flags, _ = self.run_script("scripts/robomimic/online_expo.sh", "square", "bc")
        self.assertEqual(flags["--init_encoder_parts"], "all")
        flags, _ = self.run_script("scripts/robomimic/online_expo.sh", "square", "scratch")
        self.assertNotIn("--init_encoder_ckpt_dir", flags)
        self.assertEqual(flags["--stop_at"], "300000")

    def test_bad_arguments(self):
        for args in (("scripts/robomimic/pretrain_vrp.sh", "stack"),
                     ("scripts/robomimic/online_expo.sh", "lift", "dino"),
                     ("scripts/robomimic/pretrain_bc.sh", "lift", "one")):
            flags, err = self.run_script(*args)
            self.assertIsNone(flags, args)
            self.assertIn("[error]", err)


if __name__ == "__main__":
    unittest.main()
