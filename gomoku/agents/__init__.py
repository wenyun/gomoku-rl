"""Players that can select a move given a board.

Every agent implements :meth:`Agent.select_action`. This uniform interface lets
the arena pit *any* two agents against each other -- random vs heuristic,
heuristic vs AlphaZero, human vs network, and so on.
"""

from gomoku.agents.base import Agent
from gomoku.agents.random_agent import RandomAgent
from gomoku.agents.heuristic_agent import HeuristicAgent

__all__ = ["Agent", "RandomAgent", "HeuristicAgent"]
