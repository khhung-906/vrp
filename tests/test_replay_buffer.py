import unittest

import numpy as np

from vrp.data.replay_buffer import RoboImageReplayBuffer


class SharedNextObservationsTest(unittest.TestCase):
    def test_reads_match_a_full_next_observation_array(self):
        rng = np.random.default_rng(0)
        cap, shape = 37, (4, 4, 3)
        frame = lambda: rng.integers(256, size=shape, dtype=np.uint8)
        buf = RoboImageReplayBuffer(np.zeros(shape, np.uint8), np.zeros(2, np.float32),
                                    np.zeros(3, np.float32), cap)
        full = np.zeros((cap, *shape), np.uint8)
        obs, n_episodes = frame(), 1
        for t in range(3 * cap + 5):   # many episodes, the ring buffer wrapping twice
            nxt, done = frame(), rng.random() < 0.15
            buf.insert(dict(observations=obs, states=np.zeros(3), actions=np.zeros(2), rewards=0.0,
                            masks=float(not done), next_states=np.zeros(3), next_observations=nxt))
            full[t % cap] = nxt
            obs = frame() if done else nxt
            n_episodes += done
            idx = rng.permutation(len(buf))
            np.testing.assert_array_equal(buf.dataset_dict["next_observations"][idx], full[idx])
        # only episode ends and the newest row keep a frame of their own
        self.assertLessEqual(len(buf.dataset_dict["next_observations"]._extra), n_episodes + 1)

    def test_read_interrupted_by_the_successors_insert(self):
        """The sampler thread copies the frames, then insert() writes the newest row's successor."""
        shape = (4, 4, 3)
        buf = RoboImageReplayBuffer(np.zeros(shape, np.uint8), np.zeros(2, np.float32),
                                    np.zeros(3, np.float32), 8)
        buf.dataset_dict["observations"][:] = 0
        frame = lambda v: np.full(shape, v, np.uint8)
        insert = lambda o, n: buf.insert(dict(observations=frame(o), states=np.zeros(3), actions=np.zeros(2),
                                              rewards=0.0, masks=1.0, next_states=np.zeros(3),
                                              next_observations=frame(n)))
        insert(1, 2)
        nxt = buf.dataset_dict["next_observations"]

        class InsertAfterCopy(np.ndarray):
            fired = False

            def __getitem__(self, i):
                out = np.ndarray.__getitem__(self, i)
                if not InsertAfterCopy.fired:
                    InsertAfterCopy.fired = True
                    insert(2, 3)
                return out

        nxt._obs = nxt._obs.view(InsertAfterCopy)
        np.testing.assert_array_equal(nxt[np.array([0])][0], frame(2))


if __name__ == "__main__":
    unittest.main()
