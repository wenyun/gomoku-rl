"""A simple circular replay buffer of self-play transitions."""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """Fixed-capacity ring buffer storing (s, a, r, s', done, next_mask).

    Stored as contiguous numpy arrays for fast random sampling. ``next_mask``
    marks the legal moves in ``s'`` so the Bellman max only ranges over legal
    continuations.
    """

    def __init__(self, capacity: int, channels: int, board_size: int):
        n = board_size * board_size
        self.capacity = capacity
        self.size = 0
        self.pos = 0
        self.states = np.zeros((capacity, channels, board_size, board_size), dtype=np.float32)
        self.next_states = np.zeros_like(self.states)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        self.next_masks = np.zeros((capacity, n), dtype=np.bool_)

    def add(self, state, action, reward, next_state, done, next_mask):
        i = self.pos
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = done
        if next_state is None:
            self.next_states[i] = 0.0
            self.next_masks[i] = False
        else:
            self.next_states[i] = next_state
            self.next_masks[i] = next_mask
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
            self.next_masks[idx],
        )

    def __len__(self):
        return self.size
