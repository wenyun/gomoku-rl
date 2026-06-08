"""Stage 2 -- REINFORCE: the simplest policy-gradient method.

Idea
----
Learn a *policy* network pi(a | s) directly. Play whole games of self-play,
then nudge the network to make the winner's moves more likely and the loser's
moves less likely. Formally we maximise the expected return with the policy
gradient

    grad J  =  E[ grad log pi(a|s) * (G - b) ]

where ``G`` is the return for the player who moved (+1 win / -1 loss / 0 draw)
and ``b`` is a baseline that reduces variance.

Why start here?
* It is the most direct expression of "do more of what wins".
* It needs no search, no replay buffer, no target network -- you see the core
  RL signal with minimal machinery.
* Its weaknesses (high variance, no lookahead, sparse reward) are exactly what
  the next two stages (DQN, then AlphaZero) are designed to fix, so it sets up
  the rest of the curriculum.
"""
