"""Batched PUCT Monte-Carlo Tree Search.

This is the search that turns a raw network into a strong player. We implement
the AlphaZero variant of MCTS:

* **Selection** -- from the root, repeatedly pick the child maximising
      Q(s,a) + U(s,a),   U = c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
  where Q is the mean value seen through that edge and P is the network prior.
  High-prior, less-explored moves get a bonus; good moves get exploited.
* **Expansion + evaluation** -- when we hit an unexpanded leaf, the network
  gives priors P and a value v for it (no random rollouts).
* **Backup** -- propagate v up the path, flipping sign every ply because the
  two players have opposite objectives (zero-sum).

Batching trick
--------------
Running thousands of independent simulations one position at a time would
starve the GPU. Instead we search **many games at once** and advance every
game's tree by one simulation per round, collecting all the leaf positions and
evaluating them in a single batched network forward. With a few hundred
concurrent games the B200 stays busy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from gomoku.board import Board, other_player
from gomoku.encoding import encode_batch


@dataclass
class MCTSConfig:
    num_simulations: int = 256
    c_puct: float = 2.0
    dirichlet_alpha: float = 0.3       # exploration noise for the (smaller) candidate set
    dirichlet_frac: float = 0.25       # weight of root exploration noise
    move_radius: int = 2               # restrict moves to within this many cells of a stone
    use_amp: bool = True               # bf16 autocast for inference speed


class Node:
    """A node in the search tree = a game state and statistics about it."""

    __slots__ = ("to_play", "prior", "visit_count", "value_sum", "children")

    def __init__(self, to_play: int, prior: float):
        self.to_play = to_play          # whose turn it is in this state
        self.prior = prior              # P(this move) from the parent's network eval
        self.visit_count = 0
        self.value_sum = 0.0            # sum of backed-up values, in `to_play`'s frame
        self.children: Dict[int, "Node"] = {}

    def expanded(self) -> bool:
        return len(self.children) > 0

    def value(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count else 0.0


@torch.no_grad()
def evaluate_boards(net, boards: List[Board], device, use_amp=True, move_radius=2):
    """Network forward over a batch of boards.

    Returns ``(priors, values)`` where ``priors[i]`` is a probability vector
    over the *candidate* cells (everything else zeroed) and ``values[i]`` in
    [-1,1] is the value for the player to move in ``boards[i]``.
    """
    x = torch.from_numpy(encode_batch(boards)).to(device, non_blocking=True)
    net.eval()
    if use_amp and device != "cpu":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, values = net(x)
    else:
        logits, values = net(x)
    logits = logits.float().cpu().numpy()
    values = values.float().cpu().numpy()

    masks = np.stack([b.candidate_mask(move_radius) for b in boards])
    logits = np.where(masks, logits, -1e9)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs *= masks  # keep non-candidate moves exactly zero
    probs /= probs.sum(axis=1, keepdims=True)
    return probs, values


def _expand(node: Node, board: Board, priors: np.ndarray, move_radius: int = 2) -> None:
    child_to_play = other_player(node.to_play)
    for action in board.candidate_moves(move_radius):
        node.children[int(action)] = Node(child_to_play, float(priors[action]))


def _add_dirichlet_noise(node: Node, config: MCTSConfig, rng: np.random.Generator) -> None:
    actions = list(node.children.keys())
    noise = rng.dirichlet([config.dirichlet_alpha] * len(actions))
    frac = config.dirichlet_frac
    for a, n in zip(actions, noise):
        child = node.children[a]
        child.prior = (1 - frac) * child.prior + frac * float(n)


def _select_child(node: Node, c_puct: float):
    best_score = -1e30
    best_action = -1
    best_child = None
    sqrt_n = math.sqrt(node.visit_count)
    for action, child in node.children.items():
        q = -child.value()  # child value is in the opponent's frame; negate
        u = c_puct * child.prior * sqrt_n / (1 + child.visit_count)
        score = q + u
        if score > best_score:
            best_score = score
            best_action = action
            best_child = child
    return best_action, best_child


def _backup(path: List[Node], value: float, leaf_to_play: int) -> None:
    for node in path:
        node.visit_count += 1
        node.value_sum += value if node.to_play == leaf_to_play else -value


def run_mcts_batch(
    net,
    boards: List[Board],
    device,
    config: MCTSConfig,
    add_noise: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> List[Node]:
    """Run MCTS for a batch of root positions; return their root nodes.

    ``boards`` are not modified (each descent works on a clone).
    """
    if rng is None:
        rng = np.random.default_rng()
    n_games = len(boards)

    roots = [Node(b.current_player, 0.0) for b in boards]
    priors, values = evaluate_boards(net, boards, device, config.use_amp, config.move_radius)
    for i in range(n_games):
        _expand(roots[i], boards[i], priors[i], config.move_radius)
        # Seed the root with one visit so the U-term is well-defined immediately.
        roots[i].visit_count = 1
        roots[i].value_sum = float(values[i])
        if add_noise:
            _add_dirichlet_noise(roots[i], config, rng)

    for _ in range(config.num_simulations):
        leaf_boards: List[Board] = []
        leaf_nodes: List[Node] = []
        leaf_paths: List[List[Node]] = []

        for i in range(n_games):
            node = roots[i]
            board = boards[i].clone()
            path = [node]
            while node.expanded() and not board.is_terminal():
                action, node = _select_child(node, config.c_puct)
                board.play(action)
                path.append(node)

            if board.is_terminal():
                winner = board.winner
                # player to move at a terminal node has, by definition, just lost
                v = 0.0 if winner == 0 else -1.0
                _backup(path, v, node.to_play)
            else:
                leaf_boards.append(board)
                leaf_nodes.append(node)
                leaf_paths.append(path)

        if leaf_boards:
            priors, values = evaluate_boards(net, leaf_boards, device, config.use_amp, config.move_radius)
            for j, node in enumerate(leaf_nodes):
                _expand(node, leaf_boards[j], priors[j], config.move_radius)
                _backup(leaf_paths[j], float(values[j]), node.to_play)

    return roots


def root_visit_policy(root: Node, num_actions: int) -> np.ndarray:
    """The improved policy pi: normalised root child visit counts (temp=1)."""
    pi = np.zeros(num_actions, dtype=np.float32)
    for a, child in root.children.items():
        pi[a] = child.visit_count
    total = pi.sum()
    if total > 0:
        pi /= total
    return pi


def sample_action(pi: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Choose a move from the visit policy with the given temperature."""
    if temperature <= 1e-6:
        return int(pi.argmax())
    logits = np.log(np.maximum(pi, 1e-12)) / temperature
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))
