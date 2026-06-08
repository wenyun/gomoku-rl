# Gomoku RL — a hands-on reinforcement-learning curriculum

Learn reinforcement learning by teaching a neural network to play **Gomoku**
(five-in-a-row) from scratch, going from the simplest possible method up to an
**AlphaZero**-style agent that learns purely from self-play.

Everything runs **inside Docker** (nothing is installed on the host) and the
overnight job uses **all 8 GPUs**.

```
gomoku/
  board.py        the game + judge (the RL "environment")
  render.py       terminal board drawing
  encoding.py     board -> neural-network input tensor
  nn_common.py    shared conv/residual blocks
  agents/         players: random, heuristic, network-backed, AlphaZero
  reinforce/      Stage 2 — REINFORCE policy gradient
  dqn/            Stage 3 — Deep Q-Network
  alphazero/      Stage 4 — MCTS + policy/value net + self-play (+ multi-GPU)
  arena.py        play matches between agents, measure win-rates
  cli.py          play / watch / evaluate from the command line
tests/            engine correctness tests (pytest)
scripts/          docker helpers + overnight launcher
```

## The learning curriculum

The project is meant to be **read in order**. Each stage fixes a weakness of
the previous one — that progression *is* the lesson.

| Stage | Method | New idea | Key weakness it exposes |
|------|--------|----------|--------------------------|
| 0 | Random / Heuristic (`agents/`) | a fixed yardstick to measure against | no learning at all |
| 1 | **REINFORCE** (`reinforce/`) | learn a policy directly from the win/loss signal | high variance, no lookahead |
| 2 | **DQN** (`dqn/`) | learn action *values* + bootstrapping, replay buffer, target net | still no real search; off-policy instability |
| 3 | **AlphaZero** (`alphazero/`) | search (MCTS) guided by a policy/value net; "search improves policy, learning distils search" | compute-hungry, but strong |

Each algorithm's `__init__.py` opens with a plain-English explanation of the
idea and the math, and the training scripts are commented to match.

### Stage 1 — REINFORCE (policy gradient)
Play self-play games, then push the **winner's** moves up and the **loser's**
moves down:  `grad J = E[ grad log pi(a|s) * (return - baseline) ]`.
Direct and intuitive, but noisy and short-sighted.

### Stage 2 — DQN (value-based)
Learn `Q(s,a)` and act greedily. Adds a **replay buffer**, a **target
network**, and **epsilon-greedy** exploration. In our two-player self-play
setting a transition skips the opponent's reply, so `s'` is the next position
where the same player acts again.

### Stage 3 — AlphaZero (search + learning)
One network outputs a policy `p` and a value `v`. **MCTS** uses them to search,
producing an improved policy `pi` (visit counts). We train the network to match
the search (`v -> z`, `p -> pi`) and repeat. This loop bootstraps from random
play to strong play with **no human games**.

## Quick start

Build the image (PyTorch + CUDA 12.8, works on the B200s):

```bash
docker build -t gomoku-rl:latest .
```

Run anything inside the container with the helper (repo bind-mounted, all GPUs):

```bash
scripts/dr.sh python -m pytest -q                       # run the engine tests
scripts/dr.sh python -m gomoku.cli watch --black heuristic --white random
```

### Watch / play / evaluate

```bash
# Watch two agents play, rendered in the terminal
scripts/dr.sh python -m gomoku.cli watch --black heuristic --white random

# Play against a trained AlphaZero net yourself (you are Black). Use -it:
docker run --rm -it --gpus all -v "$PWD:/workspace" -w /workspace \
  -e PYTHONPATH=/workspace gomoku-rl:latest \
  python -m gomoku.cli play --black human --white alphazero:runs/az15/best.pt --sims 400

# Measure strength over 100 games
scripts/dr.sh python -m gomoku.cli eval --a alphazero:runs/az15/best.pt --b heuristic --games 100
```

Agent specs: `random`, `heuristic`, `human`,
`reinforce:<ckpt>`, `dqn:<ckpt>`, `alphazero:<ckpt>`.

### Train a single stage (single GPU)

```bash
scripts/dr.sh python -m gomoku.reinforce.train --board-size 15 --out runs/reinforce15
scripts/dr.sh python -m gomoku.dqn.train       --board-size 15 --out runs/dqn15
scripts/dr.sh python -m gomoku.alphazero.train --board-size 15 --out runs/az15_single
```

## Overnight training on all 8 GPUs

`scripts/run_overnight.sh` starts a **detached** container that trains all three
learners at once for `BUDGET_HOURS` (default 11), then stops on its own:

* **AlphaZero** — 30 self-play workers across **GPUs 0–5**, learner on GPU 0
* **REINFORCE** — **GPU 6**
* **DQN** — **GPU 7**

```bash
scripts/run_overnight.sh                 # start (uses all 8 GPUs)
BUDGET_HOURS=8 scripts/run_overnight.sh  # or a custom budget

docker logs -f gomoku_overnight          # supervisor overview
tail -f logs/alphazero.log               # AlphaZero learner
docker stop gomoku_overnight             # stop everything early
```

The AlphaZero learner and self-play workers are **decoupled**: workers push
samples onto a queue and reload the newest weights from `runs/az15/weights.pt`;
the learner trains and checkpoints. A crashed worker is auto-restarted, and the
learner resumes from `runs/az15/ckpt/trainer.pt` (`--resume`) after any restart.

### Watch progress with TensorBoard

```bash
docker run --rm -p 6006:6006 -v "$PWD:/workspace" -w /workspace \
  gomoku-rl:latest tensorboard --logdir runs --host 0.0.0.0
# then open http://<host>:6006
```

Key curves: `eval/winrate_vs_random`, `eval/winrate_vs_heuristic` (the headline
strength metric), `loss/*`, and for AlphaZero `data/samples_per_sec`.

## Outputs

```
runs/az15/        AlphaZero: latest.pt, best.pt, weights.pt, ckpt/trainer.pt, TB logs
runs/reinforce15/ REINFORCE: latest.pt, best.pt, TB logs
runs/dqn15/       DQN: latest.pt, best.pt, TB logs
logs/             per-job stdout from the overnight supervisor
```

`best.pt` is the checkpoint with the highest win-rate vs the heuristic so far —
use it for the strongest play.

## Notes & gotchas (worth knowing while learning)

* **Win-rate vs the heuristic is the metric that matters.** Beating *random* is
  easy and happens fast; the hand-written heuristic blocks/forms fours and open
  threes, so climbing against it reflects real tactical strength.
* **More MCTS simulations = stronger play and sharper training targets.** If a
  trained net feels weak, raise `--sims` at eval/play time first.
* **15×15 is hard.** Standard Gomoku has a 225-move action space; expect
  AlphaZero to need many hours to clearly surpass the heuristic. Smaller boards
  (`--board-size 9`) learn strong play much faster if you want quick feedback.
* REINFORCE and DQN are included to *understand the building blocks*; they are
  not expected to reach AlphaZero's strength on 15×15.
* The game engine is covered by `tests/` — if you change `board.py`, run
  `scripts/dr.sh python -m pytest -q` first; every learner trusts the judge.
```
