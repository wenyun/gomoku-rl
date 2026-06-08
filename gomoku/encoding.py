"""Turn a :class:`~gomoku.board.Board` into a neural-network input tensor.

All three learning stages (REINFORCE, DQN, AlphaZero) share this encoding so
that what a network "sees" is identical across algorithms.

We encode from the perspective of the player *to move*. This is the standard
trick for self-play: the network only ever has to evaluate "how good is this
position for me?", which halves the amount it must learn and lets a single
network play both colours.

Channels (each ``board_size`` x ``board_size``):
    0: my stones        (1 where the player-to-move has a stone)
    1: opponent stones
    2: last-move        (1 on the single cell of the most recent stone)

We deliberately do **not** include a "colour-to-move" plane. Gomoku is
symmetric from the mover's perspective, and an explicit colour plane gives the
value head an easy shortcut: in a collapsed self-play regime where the first
player always wins, it can predict the outcome from colour alone (value loss
-> 0) and learn nothing about the actual position. Dropping it forces the value
head to read the stones.
"""

from __future__ import annotations

import numpy as np

from gomoku.board import Board, other_player

NUM_CHANNELS = 3


def encode_board(board: Board) -> np.ndarray:
    """Return a ``float32`` array of shape ``(NUM_CHANNELS, n, n)``."""
    n = board.board_size
    me = board.current_player
    opp = other_player(me)

    planes = np.zeros((NUM_CHANNELS, n, n), dtype=np.float32)
    planes[0] = (board.cells == me).astype(np.float32)
    planes[1] = (board.cells == opp).astype(np.float32)
    if board.last_move >= 0:
        r, c = board.to_rc(board.last_move)
        planes[2, r, c] = 1.0
    return planes


def encode_batch(boards) -> np.ndarray:
    """Encode a list of boards into ``(B, NUM_CHANNELS, n, n)``."""
    return np.stack([encode_board(b) for b in boards], axis=0)
