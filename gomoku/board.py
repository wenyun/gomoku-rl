"""Core Gomoku game logic: the board and the judge.

In reinforcement-learning terms this module is the *environment*. It knows the
rules and nothing about learning:

    state   = the board + whose turn it is
    action  = placing a stone on an empty intersection
    reward  = +1 for the player who makes five-in-a-row, 0 for a draw

We keep this layer deliberately small and dependency-free (only numpy) so that
every later algorithm can share exactly the same, well-tested rules.

Conventions
-----------
* The board is ``board_size`` x ``board_size`` (15x15 standard Gomoku).
* Cells hold one of ``EMPTY`` (0), ``BLACK`` (1), ``WHITE`` (2).
* Black always moves first.
* "Free-style" rules: any five (or more) in a row wins. No forbidden moves.
* Actions are flattened integers ``a = row * board_size + col`` in
  ``[0, board_size**2)`` so a neural network can emit one logit per cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional, Tuple

import numpy as np

EMPTY = 0
BLACK = 1
WHITE = 2

# The four axes along which five-in-a-row can occur: horizontal, vertical and
# the two diagonals. We only need one direction per axis and walk both ways.
_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


class GameResult(IntEnum):
    """Result from BLACK's point of view (handy for value targets)."""

    ONGOING = 0
    BLACK_WIN = 1
    WHITE_WIN = 2
    DRAW = 3


def other_player(player: int) -> int:
    """Return the opponent of ``player``."""
    return WHITE if player == BLACK else BLACK


@dataclass
class _Snapshot:
    """Everything needed to undo a single move (used by tree search)."""

    action: int
    player: int
    prev_winner: int


class Board:
    """A mutable Gomoku game state with an efficient incremental win check.

    The class supports both an immutable style (``clone`` + ``play``) used by
    MCTS, and an in-place style (``play``/``undo``) used by fast self-play.
    """

    def __init__(self, board_size: int = 15, n_in_row: int = 5):
        self.board_size = board_size
        self.n_in_row = n_in_row
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self) -> "Board":
        n = self.board_size
        self.cells = np.zeros((n, n), dtype=np.int8)
        self.current_player = BLACK
        self.last_move = -1  # flattened action of the most recent stone, or -1
        self.move_count = 0
        self._winner = EMPTY  # EMPTY while nobody has won yet
        self._history: List[_Snapshot] = []
        return self

    # --------------------------------------------------------------- geometry
    def to_rc(self, action: int) -> Tuple[int, int]:
        return divmod(action, self.board_size)

    def to_action(self, row: int, col: int) -> int:
        return row * self.board_size + col

    @property
    def num_actions(self) -> int:
        return self.board_size * self.board_size

    # --------------------------------------------------------------- querying
    def legal_moves(self) -> np.ndarray:
        """Return a 1-D array of legal flattened actions (all empty cells)."""
        return np.flatnonzero(self.cells.reshape(-1) == EMPTY)

    def legal_mask(self) -> np.ndarray:
        """Boolean mask over all actions; ``True`` where a move is legal."""
        return self.cells.reshape(-1) == EMPTY

    def is_legal(self, action: int) -> bool:
        if action < 0 or action >= self.num_actions:
            return False
        r, c = self.to_rc(action)
        return self.cells[r, c] == EMPTY

    def candidate_mask(self, radius: int = 2) -> np.ndarray:
        """Empty cells within Chebyshev ``radius`` of an existing stone.

        On a 15x15 board there are 225 legal cells, but a search budget of a few
        hundred simulations cannot meaningfully explore all of them -- so it
        fails to find the single cell that blocks an opponent's threat, and
        self-play degenerates into "first player rushes five-in-a-row, second
        player never defends". Restricting moves to the neighbourhood of played
        stones (a standard Gomoku trick) shrinks the branching factor to a few
        dozen, which is what makes AlphaZero-style search actually learn defence
        here. Five-in-a-row is always built next to existing stones, so no
        winning or blocking move is ever excluded.
        """
        n = self.board_size
        if self.move_count == 0:
            mask = np.zeros(n * n, dtype=bool)
            mask[self.to_action(n // 2, n // 2)] = True  # forced centre opening
            return mask
        occupied = self.cells != EMPTY
        near = np.zeros((n, n), dtype=bool)
        rows, cols = np.nonzero(occupied)
        for r, c in zip(rows, cols):
            r0, r1 = max(0, r - radius), min(n, r + radius + 1)
            c0, c1 = max(0, c - radius), min(n, c + radius + 1)
            near[r0:r1, c0:c1] = True
        near &= ~occupied
        return near.reshape(-1)

    def candidate_moves(self, radius: int = 2) -> np.ndarray:
        """Flattened actions corresponding to :meth:`candidate_mask`."""
        return np.flatnonzero(self.candidate_mask(radius))

    def is_full(self) -> bool:
        return self.move_count >= self.num_actions

    def is_terminal(self) -> bool:
        return self._winner != EMPTY or self.is_full()

    @property
    def winner(self) -> int:
        """``BLACK``/``WHITE`` if someone has won, else ``EMPTY``."""
        return self._winner

    def result(self) -> GameResult:
        if self._winner == BLACK:
            return GameResult.BLACK_WIN
        if self._winner == WHITE:
            return GameResult.WHITE_WIN
        if self.is_full():
            return GameResult.DRAW
        return GameResult.ONGOING

    # ------------------------------------------------------------------ moves
    def play(self, action: int) -> None:
        """Place the current player's stone on ``action`` and flip the turn.

        Records a snapshot so the move can later be undone with :meth:`undo`.
        """
        r, c = self.to_rc(action)
        if self.cells[r, c] != EMPTY:
            raise ValueError(f"illegal move {action} ({r},{c}) on occupied cell")

        player = self.current_player
        self._history.append(_Snapshot(action, player, self._winner))

        self.cells[r, c] = player
        self.last_move = action
        self.move_count += 1
        if self._creates_five(r, c, player):
            self._winner = player
        self.current_player = other_player(player)

    def undo(self) -> None:
        """Revert the most recent :meth:`play` (used by tree search)."""
        if not self._history:
            raise RuntimeError("no move to undo")
        snap = self._history.pop()
        r, c = self.to_rc(snap.action)
        self.cells[r, c] = EMPTY
        self.current_player = snap.player
        self._winner = snap.prev_winner
        self.move_count -= 1
        self.last_move = self._history[-1].action if self._history else -1

    def clone(self) -> "Board":
        """Return a deep, independent copy (history is not copied)."""
        new = Board.__new__(Board)
        new.board_size = self.board_size
        new.n_in_row = self.n_in_row
        new.cells = self.cells.copy()
        new.current_player = self.current_player
        new.last_move = self.last_move
        new.move_count = self.move_count
        new._winner = self._winner
        new._history = []
        return new

    # ---------------------------------------------------------- win detection
    def _creates_five(self, row: int, col: int, player: int) -> bool:
        """Did placing ``player`` at (row,col) make ``n_in_row`` in a line?

        We only look outward from the new stone, which is far cheaper than
        scanning the whole board after every move.
        """
        n = self.board_size
        need = self.n_in_row
        cells = self.cells
        for dr, dc in _DIRECTIONS:
            count = 1  # the stone we just placed
            # walk in the +direction
            rr, cc = row + dr, col + dc
            while 0 <= rr < n and 0 <= cc < n and cells[rr, cc] == player:
                count += 1
                rr += dr
                cc += dc
            # walk in the -direction
            rr, cc = row - dr, col - dc
            while 0 <= rr < n and 0 <= cc < n and cells[rr, cc] == player:
                count += 1
                rr -= dr
                cc -= dc
            if count >= need:
                return True
        return False

    # ------------------------------------------------------------------ misc
    def __str__(self) -> str:  # pragma: no cover - convenience only
        from gomoku.render import board_to_string

        return board_to_string(self)
