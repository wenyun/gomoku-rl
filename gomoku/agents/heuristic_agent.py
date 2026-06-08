"""A pattern-based heuristic player -- a much tougher baseline than random.

This agent uses *no* learning. It plays by a few hand-written rules that any
beginner Gomoku player knows:

1. If I can win this move, do it.
2. If the opponent could win next move, block it.
3. Otherwise score every candidate cell by the line patterns it creates,
   considering both my offence and the opponent's threats, and play the best.

Line patterns are scored by length of the run they would create and by how
"open" that run is (open on both ends is far more dangerous than blocked). This
makes the agent build and block open-threes / fours, which is enough to crush a
random player and to give an early learning agent something real to beat.

We use it as a fixed yardstick: tracking win-rate against this agent over
training is a cheap, interpretable measure of progress.
"""

from __future__ import annotations

import numpy as np

from gomoku.agents.base import Agent
from gomoku.board import EMPTY, Board, other_player

_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

# Scores for a run of consecutive friendly stones, keyed by (length, open_ends).
# These are deliberately simple but ordered so that "make five" > "block four"
# > "make open four" > ... emerges from the arithmetic.
_WIN = 10_000_000


def _run_score(length: int, open_ends: int, need: int) -> float:
    if length >= need:
        return _WIN
    if open_ends == 0:
        return 0.0  # a blocked run that cannot reach `need` is worthless here
    base = {1: 1.0, 2: 10.0, 3: 100.0, 4: 1000.0}.get(length, 0.0)
    return base * (open_ends ** 2)  # open on both ends is much stronger


class HeuristicAgent(Agent):
    name = "heuristic"

    def __init__(self, seed: int | None = None, radius: int = 2):
        self.rng = np.random.default_rng(seed)
        self.radius = radius  # only consider empties within this many cells of a stone

    # ----------------------------------------------------- candidate generation
    def _candidates(self, board: Board) -> np.ndarray:
        n = board.board_size
        if board.move_count == 0:
            return np.array([board.to_action(n // 2, n // 2)])  # centre opening
        occupied = board.cells != EMPTY
        mask = np.zeros_like(occupied)
        rad = self.radius
        rows, cols = np.nonzero(occupied)
        for r, c in zip(rows, cols):
            r0, r1 = max(0, r - rad), min(n, r + rad + 1)
            c0, c1 = max(0, c - rad), min(n, c + rad + 1)
            mask[r0:r1, c0:c1] = True
        mask &= ~occupied
        return np.flatnonzero(mask.reshape(-1))

    # --------------------------------------------------------- pattern scoring
    def _score_for(self, board: Board, row: int, col: int, player: int) -> float:
        """Score placing ``player`` at (row,col) by the runs it would form."""
        n = board.board_size
        need = board.n_in_row
        cells = board.cells
        total = 0.0
        for dr, dc in _DIRECTIONS:
            length = 1
            open_ends = 0
            # forward
            rr, cc = row + dr, col + dc
            while 0 <= rr < n and 0 <= cc < n and cells[rr, cc] == player:
                length += 1
                rr += dr
                cc += dc
            if 0 <= rr < n and 0 <= cc < n and cells[rr, cc] == EMPTY:
                open_ends += 1
            # backward
            rr, cc = row - dr, col - dc
            while 0 <= rr < n and 0 <= cc < n and cells[rr, cc] == player:
                length += 1
                rr -= dr
                cc -= dc
            if 0 <= rr < n and 0 <= cc < n and cells[rr, cc] == EMPTY:
                open_ends += 1
            total += _run_score(length, open_ends, need)
        return total

    def select_action(self, board: Board) -> int:
        me = board.current_player
        opp = other_player(me)
        candidates = self._candidates(board)

        best_score = -1.0
        best_moves: list[int] = []
        for action in candidates:
            r, c = board.to_rc(int(action))
            attack = self._score_for(board, r, c, me)
            defend = self._score_for(board, r, c, opp)
            # Winning immediately dominates; otherwise blend offence and a
            # slightly discounted defence so we both build and block threats.
            if attack >= _WIN:
                score = 2 * _WIN
            elif defend >= _WIN:
                score = _WIN  # must block an opponent win
            else:
                score = attack + 0.9 * defend
            if score > best_score:
                best_score = score
                best_moves = [int(action)]
            elif score == best_score:
                best_moves.append(int(action))
        return int(self.rng.choice(best_moves))
