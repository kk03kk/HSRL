"""Contiguous host storage for one on-policy rollout, reusable after its learner returns."""
import numpy as np


NAMES = ("features", "cards", "mask", "actions", "old_logp", "old_value")


class RolloutStorage:
    def __init__(self, initial_capacity):
        self.capacity = initial_capacity
        self.arrays = {}
        self.used = 0
        self.leased = False

    def reserve(self, features, cards, mask):
        count = len(features)
        end = self.used + count
        if not self.arrays:
            self.capacity = max(self.capacity, end)
            for name, source in zip(NAMES[:3], (features, cards, mask), strict=True):
                self.arrays[name] = np.empty((self.capacity, *source.shape[1:]), dtype=source.dtype)
            for name, dtype in zip(NAMES[3:], (np.int64, np.float32, np.float32), strict=True):
                self.arrays[name] = np.empty(self.capacity, dtype=dtype)
        elif end > self.capacity:
            self.capacity = max(end, self.capacity + self.capacity // 2)
            for name, old in self.arrays.items():
                larger = np.empty((self.capacity, *old.shape[1:]), dtype=old.dtype)
                larger[:self.used] = old[:self.used]
                self.arrays[name] = larger
        section = slice(self.used, end)
        for name, source in zip(NAMES[:3], (features, cards, mask), strict=True):
            self.arrays[name][section] = source
        self.section = section
        self.used = end
        return tuple(self.arrays[k][section] for k in NAMES[:3])

    def record(self, actions, logp, values):
        for name, source in zip(NAMES[3:], (actions, logp, values), strict=True):
            self.arrays[name][self.section] = source

    def batch(self):
        self.leased = True
        return {k: v[:self.used] for k, v in self.arrays.items()}


def install_storage(ctx):
    storage = RolloutStorage(ctx.games * 256)

    def acquire():
        nonlocal storage
        # External consumers can still retain a previous sample. Only an
        # explicit learner release permits that sample's memory to be reused.
        if storage.leased:
            storage = RolloutStorage(storage.capacity)
        storage.used = 0
        return storage

    def release(batch):
        if storage.leased and np.shares_memory(batch["features"], storage.arrays["features"]):
            storage.leased = False

    ctx.release_rollout = release
    return acquire

