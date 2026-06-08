"""Stage 3 -- DQN: a value-based method.

Idea
----
Instead of learning a policy directly, learn an *action-value* function
Q(s, a) = "how good is playing move a in state s, assuming I play well
afterwards". Then play greedily w.r.t. Q. We train Q with the Bellman update

    Q(s,a)  <-  r  +  gamma * max_{a'} Q(s', a')

using three ingredients that made DQN work on Atari:

* **Replay buffer** -- store past transitions and train on random mini-batches,
  which breaks the correlation between consecutive moves.
* **Target network** -- a slowly-updated copy of Q used to compute the
  bootstrap target, which stabilises training.
* **epsilon-greedy exploration** -- act randomly a fraction of the time.

Two-player twist
----------------
Gomoku is a two-player game, but we use self-play: the same network plays both
sides. From a given player's point of view, the "environment" includes the
opponent's reply, so a transition (s, a, r, s') skips the opponent's move --
``s'`` is the next position where *the same player* is to act. The reward is
+1 if our move wins, -1 if the opponent wins on the immediate reply, else 0.

DQN adds one-step lookahead (via bootstrapping) over REINFORCE, but it still
has no real *search*. That is what AlphaZero adds next.
"""
