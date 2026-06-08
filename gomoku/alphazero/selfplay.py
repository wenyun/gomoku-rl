"""Generate AlphaZero training data by self-play.

A *sample* is a triple ``(state, pi, z)``:
    state : the encoded board (C, n, n) from the mover's perspective
    pi    : the MCTS visit-count policy at that position (the search target)
    z     : the final game outcome from that mover's perspective (+1/-1/0)

We play many games concurrently so MCTS can batch its network calls. Early
moves use temperature 1 (sample from the visit counts) to diversify openings;
later moves use temperature ~0 (play the most-visited move) so games are
decisive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from gomoku.alphazero.mcts import MCTSConfig, root_visit_policy, run_mcts_batch, sample_action
from gomoku.board import BLACK, Board, GameResult, other_player
from gomoku.encoding import encode_board

Sample = Tuple[np.ndarray, np.ndarray, float]


@dataclass
class SelfPlayConfig:
    board_size: int = 15
    n_in_row: int = 5
    games_in_parallel: int = 128
    temperature_moves: int = 12   # plies played with temperature 1 before going greedy
    max_moves: int = 0            # 0 -> board_size**2


def _winner_player(result: GameResult) -> int:
    if result == GameResult.BLACK_WIN:
        return BLACK
    if result == GameResult.WHITE_WIN:
        return other_player(BLACK)
    return 0  # draw


def generate_selfplay(net, device, sp: SelfPlayConfig, mcts: MCTSConfig,
                      rng: np.random.Generator) -> List[Sample]:
    """Play ``sp.games_in_parallel`` games and return all training samples."""
    n = sp.board_size
    max_moves = sp.max_moves or (n * n)

    boards = [Board(n, sp.n_in_row) for _ in range(sp.games_in_parallel)]
    # per-game running record of (state, pi, player)
    histories: List[List[Tuple[np.ndarray, np.ndarray, int]]] = [[] for _ in boards]
    finished_samples: List[Sample] = []

    active = list(range(len(boards)))
    move_idx = 0
    while active and move_idx < max_moves:
        active_boards = [boards[i] for i in active]
        roots = run_mcts_batch(net, active_boards, device, mcts, add_noise=True, rng=rng)

        temperature = 1.0 if move_idx < sp.temperature_moves else 0.0
        just_finished = []
        for k, i in enumerate(active):
            board = boards[i]
            pi = root_visit_policy(roots[k], board.num_actions)
            histories[i].append((encode_board(board), pi, board.current_player))
            action = sample_action(pi, temperature, rng)
            board.play(action)
            if board.is_terminal():
                just_finished.append(i)

        if just_finished:
            for i in just_finished:
                winner = _winner_player(boards[i].result())
                for state, pi, player in histories[i]:
                    if winner == 0:
                        z = 0.0
                    else:
                        z = 1.0 if player == winner else -1.0
                    finished_samples.append((state, pi, z))
                histories[i] = []
            active = [i for i in active if i not in set(just_finished)]
        move_idx += 1

    # Any game that hit the move cap counts as a draw (z = 0).
    for i in active:
        for state, pi, player in histories[i]:
            finished_samples.append((state, pi, 0.0))

    return finished_samples


# ---------------------------------------------------------------- augmentation
def symmetries(state: np.ndarray, pi: np.ndarray, board_size: int):
    """Yield the 8 dihedral symmetries of a (state, pi) pair.

    Gomoku is invariant under rotation/reflection, so each real sample provides
    8 training examples for free -- a big sample-efficiency win.
    """
    pi_grid = pi.reshape(board_size, board_size)
    for k in range(4):
        s_rot = np.rot90(state, k, axes=(1, 2))
        p_rot = np.rot90(pi_grid, k)
        yield np.ascontiguousarray(s_rot), np.ascontiguousarray(p_rot).reshape(-1)
        s_flip = np.flip(s_rot, axis=2)
        p_flip = np.fliplr(p_rot)
        yield np.ascontiguousarray(s_flip), np.ascontiguousarray(p_flip).reshape(-1)
