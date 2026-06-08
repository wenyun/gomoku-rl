"""Gomoku reinforcement-learning tutorial package.

A progressive curriculum for learning RL on the game of Gomoku (five-in-a-row):

    gomoku.board        - the game itself (rules + judge)
    gomoku.render       - terminal visualisation
    gomoku.encoding     - turning a board into a neural-network input tensor
    gomoku.agents       - players (random, heuristic, network, AlphaZero, ...)
    gomoku.reinforce    - Stage 2: REINFORCE policy gradient
    gomoku.dqn          - Stage 3: Deep Q-Network
    gomoku.alphazero    - Stage 4: AlphaZero (MCTS + policy/value network)

The code is written to be *read*, not just run: each module starts with a
docstring explaining the idea before showing the implementation.
"""

from gomoku.board import Board, BLACK, WHITE, EMPTY, GameResult

__all__ = ["Board", "BLACK", "WHITE", "EMPTY", "GameResult"]
