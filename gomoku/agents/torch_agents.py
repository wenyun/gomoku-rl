"""Agents backed by a trained PyTorch network (for play & evaluation).

These wrap a network so it satisfies the :class:`~gomoku.agents.base.Agent`
interface and can be dropped into the arena against any other agent. Imported
lazily (not in ``agents/__init__``) so the pure-engine tests need no torch.
"""

from __future__ import annotations

import numpy as np
import torch

from gomoku.agents.base import Agent
from gomoku.board import Board
from gomoku.encoding import encode_board


class PolicyNetAgent(Agent):
    """Plays using a policy network pi(a|s) (REINFORCE / AlphaZero policy head)."""

    def __init__(self, net, device="cpu", sample=False, temperature=1.0, seed=None):
        self.net = net
        self.device = device
        self.sample = sample          # sample from pi (exploration) vs argmax (strong)
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.name = "policy-net"

    @torch.no_grad()
    def select_action(self, board: Board) -> int:
        self.net.eval()
        x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(self.device)
        logits = self.net(x)
        if isinstance(logits, tuple):  # a policy/value net returns (logits, value)
            logits = logits[0]
        logits = logits[0].float().cpu().numpy()

        mask = board.legal_mask()
        logits = np.where(mask, logits, -np.inf)
        if self.sample:
            scaled = logits / max(self.temperature, 1e-8)
            scaled -= scaled.max()
            probs = np.exp(scaled)
            probs /= probs.sum()
            return int(self.rng.choice(len(probs), p=probs))
        return int(np.argmax(logits))


class QNetAgent(Agent):
    """Plays using a Q-network (DQN): pick the legal action with highest Q."""

    def __init__(self, net, device="cpu", epsilon=0.0, seed=None):
        self.net = net
        self.device = device
        self.epsilon = epsilon  # prob. of a random move (exploration)
        self.rng = np.random.default_rng(seed)
        self.name = "q-net"

    @torch.no_grad()
    def select_action(self, board: Board) -> int:
        mask = board.legal_mask()
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        self.net.eval()
        x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(self.device)
        q = self.net(x)[0].float().cpu().numpy()
        q = np.where(mask, q, -np.inf)
        return int(np.argmax(q))
