"""The common :class:`Agent` interface."""

from __future__ import annotations

import abc

from gomoku.board import Board


class Agent(abc.ABC):
    """Anything that can choose a move for the player whose turn it is."""

    name: str = "agent"

    @abc.abstractmethod
    def select_action(self, board: Board) -> int:
        """Return a legal flattened action for ``board.current_player``."""

    def reset(self) -> None:
        """Hook called at the start of a new game (stateful agents override)."""

    def __str__(self) -> str:  # pragma: no cover
        return self.name
