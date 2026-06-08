"""The simplest possible baseline: pick a uniformly random legal move."""

from __future__ import annotations

import numpy as np

from gomoku.agents.base import Agent
from gomoku.board import Board


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def select_action(self, board: Board) -> int:
        moves = board.legal_moves()
        return int(self.rng.choice(moves))
