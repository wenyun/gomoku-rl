"""Play games between agents and tally results.

The arena is how we *measure* progress. Because every player implements the
same :class:`~gomoku.agents.base.Agent` interface, we can drop in a random
agent, the heuristic, or any trained network and get comparable numbers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from gomoku.agents.base import Agent
from gomoku.board import BLACK, WHITE, Board, GameResult
from gomoku.render import describe_move, print_board


@dataclass
class MatchResult:
    wins: int = 0       # wins for agent A
    losses: int = 0     # wins for agent B
    draws: int = 0
    moves: List[int] = field(default_factory=list)

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def win_rate(self) -> float:
        """Score for A in [0,1] counting a draw as half a win."""
        if self.games == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games

    def __str__(self) -> str:
        return (
            f"A: {self.wins}W / {self.losses}L / {self.draws}D "
            f"over {self.games} games (A score={self.win_rate:.3f})"
        )


def play_game(
    black: Agent,
    white: Agent,
    board_size: int = 15,
    n_in_row: int = 5,
    render: bool = False,
    delay: float = 0.0,
    max_moves: Optional[int] = None,
) -> GameResult:
    """Play a single game; ``black`` moves first. Returns the result."""
    board = Board(board_size=board_size, n_in_row=n_in_row)
    black.reset()
    white.reset()
    agents = {BLACK: black, WHITE: white}
    limit = max_moves or board.num_actions

    while not board.is_terminal() and board.move_count < limit:
        agent = agents[board.current_player]
        action = agent.select_action(board)
        if not board.is_legal(action):
            # An agent that returns an illegal move forfeits -- this catches bugs.
            raise ValueError(f"{agent} returned illegal move {action}")
        if render:
            who = "Black(X)" if board.current_player == BLACK else "White(O)"
            print(f"\n{who} -> {describe_move(board, action)}")
        board.play(action)
        if render:
            print_board(board)
            if delay:
                time.sleep(delay)
    return board.result()


def play_match(
    agent_a: Agent,
    agent_b: Agent,
    games: int = 100,
    board_size: int = 15,
    n_in_row: int = 5,
    swap_colors: bool = True,
    render: bool = False,
) -> MatchResult:
    """Play ``games`` games between A and B, alternating who plays Black.

    Alternating colours removes first-move bias from the win-rate estimate.
    """
    result = MatchResult()
    for g in range(games):
        a_is_black = (g % 2 == 0) or not swap_colors
        black, white = (agent_a, agent_b) if a_is_black else (agent_b, agent_a)
        outcome = play_game(black, white, board_size, n_in_row, render=render)

        if outcome == GameResult.DRAW:
            result.draws += 1
        else:
            black_won = outcome == GameResult.BLACK_WIN
            a_won = black_won == a_is_black
            if a_won:
                result.wins += 1
            else:
                result.losses += 1
    return result
