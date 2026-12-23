import queue
import threading
from typing import Dict

import jax
import numpy as np

DatasetDict = Dict[str, np.ndarray]


def prefetch(sample, name: str):
    """Yields jax.device_put(sample()) from a background thread, three batches ahead.
    The thread's exception is re-raised here; otherwise next() would wait on q.get() forever."""
    q = queue.Queue(maxsize=3)
    stop = threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.5)
                return
            except queue.Full:
                continue

    def producer():
        try:
            while not stop.is_set():
                put(jax.device_put(sample()))
        except BaseException as e:
            put(e)

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    try:
        while True:
            item = q.get()
            if isinstance(item, BaseException):
                raise RuntimeError(f"{name} sampler thread failed") from item
            yield item
    finally:
        stop.set()
        # A producer still alive at interpreter exit aborts the process (exit 134 after DONE).
        thread.join(timeout=30)


class Dataset:
    def __init__(self, dataset_dict: DatasetDict):
        self.dataset_dict = dataset_dict
        lengths = {len(v) for v in dataset_dict.values()}
        assert len(lengths) == 1, "Inconsistent item lengths in the dataset."
        self.dataset_len = lengths.pop()

    def seed(self, seed: int):
        self.np_random = np.random.default_rng(seed)   # = gym 0.23's seeding.np_random(seed)
        self.rng = jax.random.PRNGKey(seed)

    def __len__(self) -> int:
        return self.dataset_len

    def sample(self, batch_size: int) -> DatasetDict:
        indx = self.np_random.integers(len(self), size=batch_size)
        return {k: v[indx] for k, v in self.dataset_dict.items()}

    def new_sample_jax(self, batch_size: int, keys=None) -> DatasetDict:
        key, self.rng = jax.random.split(self.rng)
        # np.asarray is not cosmetic: numpy reads a jax index array of length <= 32
        # as an index tuple, silently dropping the batch axis for small batches.
        indices = np.asarray(jax.random.randint(key, (batch_size,), minval=0, maxval=len(self)))
        keys = self.dataset_dict if keys is None else keys
        return {k: self.dataset_dict[k][indices] for k in keys}

    def get_iterator(self, **sample_args):
        return prefetch(lambda: self.new_sample_jax(**sample_args), self.NAME)
