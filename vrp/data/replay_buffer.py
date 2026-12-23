import numpy as np

from vrp.data.dataset import Dataset, DatasetDict


class SharedNextObservations:
    """The next_observations column without a second frame array: inside an episode row j's next
    observation is row j+1's observation, so only the others (episode ends, the newest row until
    its successor arrives) are stored. Reads return exactly what a full array would."""

    def __init__(self, observations: np.ndarray):
        self._obs = observations
        self._extra = {}   # row -> frame
        self._is_extra = np.zeros(len(observations), bool)

    def __len__(self):
        return len(self._obs)

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        # Extras before the copy: insert() drops one only after writing the successor's observation.
        extra = {k: self._extra.get(int(idx[k])) for k in np.flatnonzero(self._is_extra[idx])}
        out = self._obs[(idx + 1) % len(self._obs)]
        for k, f in extra.items():
            if f is not None:
                out[k] = f
        return out

    def __setitem__(self, j, frame):
        """Called after row j's observation is written (it precedes next_observations in insert)."""
        self._extra[j] = np.array(frame)
        self._is_extra[j] = True
        prev = (j - 1) % len(self._obs)
        if self._is_extra[prev] and np.array_equal(self._extra[prev], self._obs[j]):
            self._is_extra[prev] = False
            del self._extra[prev]


class RoboImageReplayBuffer(Dataset):
    NAME = "replay buffer"

    def __init__(self, example_observation, example_action, example_state, capacity: int):
        empty = lambda x: np.empty((capacity, *x.shape), dtype=x.dtype)
        observations = empty(example_observation)
        super().__init__(dict(
            observations=observations, states=empty(example_state), next_states=empty(example_state),
            actions=empty(example_action), rewards=np.empty((capacity,), dtype=np.float32),
            masks=np.empty((capacity,), dtype=np.float32)))
        # Last, so insert() writes a row's observation before its next observation.
        self.dataset_dict["next_observations"] = SharedNextObservations(observations)
        self._size = 0
        self._capacity = capacity
        self._insert_index = 0

    def __len__(self) -> int:
        return self._size

    def insert(self, data_dict: DatasetDict):
        assert self.dataset_dict.keys() == data_dict.keys()
        for k in self.dataset_dict:
            self.dataset_dict[k][self._insert_index] = data_dict[k]
        self._insert_index = (self._insert_index + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)
