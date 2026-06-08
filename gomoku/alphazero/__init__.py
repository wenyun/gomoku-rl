"""Stage 4 -- AlphaZero: search + learning, the powerful one.

Idea
----
Combine a single neural network with Monte-Carlo Tree Search (MCTS):

    f(s) = ( p, v )   where p is a prior policy over moves and v in [-1, 1]
                       estimates the game outcome for the player to move.

* **MCTS** uses ``p`` to focus its search and ``v`` to evaluate leaves instead
  of playing random rollouts. After many simulations the *visit counts* of the
  root's children form a much-improved policy, ``pi``.
* **Self-play** generates games where every move is chosen by MCTS. We store
  ``(state, pi, z)`` where ``z`` is the final game result.
* **Training** makes the network imitate the search:
      minimise   (v - z)^2  -  pi . log p   ( + L2 )
  i.e. value head regresses to the outcome, policy head is pulled toward the
  MCTS visit distribution.

This "search improves the policy, learning distils the search" loop is what
lets AlphaZero bootstrap from random play to superhuman strength with no human
data. It directly fixes REINFORCE's lack of lookahead and DQN's lack of an
explicit policy/search.

Files
-----
    model.py      - the policy/value ResNet
    mcts.py       - batched PUCT Monte-Carlo Tree Search
    selfplay.py   - turn the network into (state, pi, z) training data
    replay.py     - a window of recent self-play samples
    agent.py      - wrap net + MCTS as an Agent for play/evaluation
    train.py      - single-process trainer (used as a building block)
    orchestrate.py- multi-GPU overnight driver (self-play workers + trainer)
"""
