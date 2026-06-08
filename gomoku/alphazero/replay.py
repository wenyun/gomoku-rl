"""A sliding window of recent self-play samples for AlphaZero training.

AlphaZero trains on a *window* of the most recent games (old games reflect a
much weaker network, so we let them age out). Samples arrive as ``(state, pi,
z)``; on each batch we apply a random one of the 8 board symmetries for cheap
data augmentation.
"""

from __future__ import annotations

import numpy as np


class ReplayWindow:
    def __init__(self, capacity: int, channels: int, board_size: int):
        n = board_size * board_size
        self.capacity = capacity
        self.board_size = board_size
        self.size = 0
        self.pos = 0
        self.states = np.zeros((capacity, channels, board_size, board_size), dtype=np.float32)
        self.pis = np.zeros((capacity, n), dtype=np.float32)
        self.zs = np.zeros(capacity, dtype=np.float32)
        self.total_added = 0

    def add_samples(self, samples):
        for state, pi, z in samples:
            i = self.pos
            self.states[i] = state
            self.pis[i] = pi
            self.zs[i] = z
            self.pos = (self.pos + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
            self.total_added += 1

    def add_arrays(self, states, pis, zs):
        """Vectorised insert of a chunk of samples (handles ring wrap-around)."""
        m = len(zs)
        if m == 0:
            return
        if m >= self.capacity:  # keep only the most recent `capacity` samples
            states, pis, zs = states[-self.capacity:], pis[-self.capacity:], zs[-self.capacity:]
            m = self.capacity
        end = self.pos + m
        if end <= self.capacity:
            sl = slice(self.pos, end)
            self.states[sl] = states
            self.pis[sl] = pis
            self.zs[sl] = zs
        else:
            first = self.capacity - self.pos
            self.states[self.pos:] = states[:first]
            self.pis[self.pos:] = pis[:first]
            self.zs[self.pos:] = zs[:first]
            self.states[: m - first] = states[first:]
            self.pis[: m - first] = pis[first:]
            self.zs[: m - first] = zs[first:]
        self.pos = end % self.capacity
        self.size = min(self.size + m, self.capacity)
        self.total_added += m

    def _augment(self, states, pis, rng):
        """Apply a random dihedral symmetry to each sample (grouped for speed)."""
        n = self.board_size
        pis_grid = pis.reshape(-1, n, n)
        sym = rng.integers(0, 8, size=len(states))
        out_s = np.empty_like(states)
        out_p = np.empty_like(pis_grid)
        for s_id in range(8):
            idx = np.flatnonzero(sym == s_id)
            if idx.size == 0:
                continue
            k = s_id // 2
            flip = s_id % 2 == 1
            ss = np.rot90(states[idx], k, axes=(2, 3))
            pp = np.rot90(pis_grid[idx], k, axes=(1, 2))
            if flip:
                ss = np.flip(ss, axis=3)
                pp = np.flip(pp, axis=2)
            out_s[idx] = ss
            out_p[idx] = pp
        return np.ascontiguousarray(out_s), np.ascontiguousarray(out_p).reshape(len(states), -1)

    def sample_batch(self, batch_size, rng, augment=True):
        idx = rng.integers(0, self.size, size=batch_size)
        states = self.states[idx]
        pis = self.pis[idx]
        zs = self.zs[idx]
        if augment:
            states, pis = self._augment(states, pis, rng)
        return states, pis, zs

    def __len__(self):
        return self.size
