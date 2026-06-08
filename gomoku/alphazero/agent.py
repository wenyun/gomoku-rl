"""Wrap an AlphaZero network + MCTS as an :class:`Agent` for play/evaluation."""

from __future__ import annotations

import numpy as np

from gomoku.agents.base import Agent
from gomoku.alphazero.mcts import MCTSConfig, root_visit_policy, run_mcts_batch, sample_action
from gomoku.board import Board


class AlphaZeroAgent(Agent):
    """Plays by running MCTS guided by the policy/value network.

    With ``simulations`` set high and ``temperature=0`` this is the strong,
    deterministic playing mode used for evaluation and human games.
    """

    def __init__(self, net, device="cpu", simulations=256, c_puct=2.0,
                 temperature=0.0, add_noise=False, move_radius=2, seed=None):
        self.net = net
        self.device = device
        self.config = MCTSConfig(num_simulations=simulations, c_puct=c_puct, move_radius=move_radius)
        self.temperature = temperature
        self.add_noise = add_noise
        self.rng = np.random.default_rng(seed)
        self.name = f"alphazero(sims={simulations})"

    def select_action(self, board: Board) -> int:
        roots = run_mcts_batch(
            self.net, [board], self.device, self.config,
            add_noise=self.add_noise, rng=self.rng,
        )
        pi = root_visit_policy(roots[0], board.num_actions)
        return sample_action(pi, self.temperature, self.rng)
