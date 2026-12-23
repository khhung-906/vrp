import json
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SubsetTest(unittest.TestCase):
    def test_paper_demo_subsets(self):
        for task, n in (("lift", 5), ("can", 100)):
            with open(os.path.join(ROOT, f"scripts/robomimic/subsets/{task}.json")) as f:
                keys = json.load(f)
            self.assertEqual(len(set(keys)), n)
            self.assertTrue(all(k.startswith("demo_") for k in keys))


if __name__ == "__main__":
    unittest.main()
