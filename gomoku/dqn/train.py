"""Train a Gomoku Q-network with self-play DQN (Double DQN + target network).

Run (inside the container):
    python -m gomoku.dqn.train --board-size 15 --steps 200000

Loop:
    * play self-play games with epsilon-greedy actions, pushing transitions
      into the replay buffer (transitions skip the opponent's reply -- see the
      module docstring in gomoku/dqn/__init__.py);
    * every env step, sample a mini-batch and minimise the TD error
          ( Q(s,a) - [ r + gamma * max_{a'} Q_target(s', a') ] )^2 ;
    * periodically copy the online network into the target network;
    * track win-rate vs random / heuristic baselines in TensorBoard.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from gomoku.agents import HeuristicAgent, RandomAgent
from gomoku.agents.torch_agents import QNetAgent
from gomoku.arena import play_match
from gomoku.board import BLACK, Board, GameResult, other_player
from gomoku.dqn.model import QNet
from gomoku.dqn.replay import ReplayBuffer
from gomoku.encoding import NUM_CHANNELS, encode_board


@torch.no_grad()
def select_epsilon_greedy(net, board, device, epsilon, rng):
    mask = board.legal_mask()
    if rng.random() < epsilon:
        return int(rng.choice(np.flatnonzero(mask)))
    net.eval()
    x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
    q = net(x)[0].float().cpu().numpy()
    q = np.where(mask, q, -np.inf)
    return int(np.argmax(q))


def selfplay_transitions(net, board_size, n_in_row, device, epsilon, rng):
    """Play one self-play game; return a list of transitions for the buffer.

    For a move at ply t by player p, the "next state" is the position at ply
    t+2 (when p acts again). Reward is +1 if p's move wins, -1 if the opponent
    wins on the immediate reply, else 0.
    """
    board = Board(board_size, n_in_row)
    states: List[np.ndarray] = []
    actions: List[int] = []
    masks: List[np.ndarray] = []
    players: List[int] = []

    while not board.is_terminal():
        states.append(encode_board(board))
        masks.append(board.legal_mask().copy())
        players.append(board.current_player)
        a = select_epsilon_greedy(net, board, device, epsilon, rng)
        actions.append(a)
        board.play(a)

    result = board.result()
    if result == GameResult.BLACK_WIN:
        winner = BLACK
    elif result == GameResult.WHITE_WIN:
        winner = other_player(BLACK)
    else:
        winner = 0

    T = len(actions)
    transitions = []
    for t in range(T):
        p = players[t]
        if t >= T - 2:  # one of the last two plies -> game ends, no "next" for p
            done = True
            if winner == 0:
                r = 0.0
            else:
                r = 1.0 if p == winner else -1.0
            transitions.append((states[t], actions[t], r, None, True, None))
        else:
            transitions.append((states[t], actions[t], 0.0, states[t + 2], False, masks[t + 2]))
    return transitions, result, T


def evaluate(net, device, board_size, n_in_row, games=40):
    agent = QNetAgent(net, device=device, epsilon=0.0)
    vs_random = play_match(agent, RandomAgent(0), games=games, board_size=board_size, n_in_row=n_in_row)
    vs_heur = play_match(agent, HeuristicAgent(0), games=games, board_size=board_size, n_in_row=n_in_row)
    return vs_random.win_rate, vs_heur.win_rate


def main():
    ap = argparse.ArgumentParser(description="Self-play DQN for Gomoku")
    ap.add_argument("--board-size", type=int, default=15)
    ap.add_argument("--n-in-row", type=int, default=5)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--steps", type=int, default=400000, help="env steps (transitions collected)")
    ap.add_argument("--capacity", type=int, default=200000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--train-per-step", type=float, default=1.0, help="grad steps per env step")
    ap.add_argument("--learn-start", type=int, default=5000)
    ap.add_argument("--target-sync", type=int, default=2000, help="grad steps between target copies")
    ap.add_argument("--eps-start", type=float, default=1.0)
    ap.add_argument("--eps-end", type=float, default=0.1)
    ap.add_argument("--eps-decay-steps", type=int, default=200000)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--eval-games", type=int, default=40)
    ap.add_argument("--out", type=str, default="runs/dqn")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    online = QNet(args.board_size, args.channels, args.blocks).to(device)
    target = QNet(args.board_size, args.channels, args.blocks).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    opt = torch.optim.Adam(online.parameters(), lr=args.lr)
    buf = ReplayBuffer(args.capacity, NUM_CHANNELS, args.board_size)
    writer = SummaryWriter(args.out)
    print(f"[dqn] device={device} board={args.board_size} -> {args.out}", flush=True)

    env_steps = 0
    grad_steps = 0
    best_heur = -1.0
    start = time.time()

    while env_steps < args.steps:
        eps = max(args.eps_end, args.eps_start - (args.eps_start - args.eps_end) * env_steps / args.eps_decay_steps)
        transitions, result, glen = selfplay_transitions(
            online, args.board_size, args.n_in_row, device, eps, rng
        )
        for tr in transitions:
            buf.add(*tr)
        env_steps += len(transitions)

        if len(buf) >= args.learn_start:
            n_updates = max(1, int(args.train_per_step * len(transitions)))
            for _ in range(n_updates):
                s, a, r, s2, done, mask2 = buf.sample(args.batch_size, rng)
                s = torch.from_numpy(s).to(device)
                a = torch.from_numpy(a).to(device)
                r = torch.from_numpy(r).to(device)
                s2 = torch.from_numpy(s2).to(device)
                done = torch.from_numpy(done).to(device)
                mask2 = torch.from_numpy(mask2).to(device)

                online.train()
                q = online(s).gather(1, a.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    # Double DQN: pick argmax with the online net, value it with target.
                    q2_online = online(s2)
                    q2_online = q2_online.masked_fill(~mask2, -1e9)
                    best_a2 = q2_online.argmax(dim=1, keepdim=True)
                    q2_target = target(s2).gather(1, best_a2).squeeze(1)
                    y = r + (~done).float() * args.gamma * q2_target
                loss = F.smooth_l1_loss(q, y)

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online.parameters(), 5.0)
                opt.step()
                grad_steps += 1
                if grad_steps % args.target_sync == 0:
                    target.load_state_dict(online.state_dict())

            writer.add_scalar("loss/td", float(loss), env_steps)
            writer.add_scalar("train/epsilon", eps, env_steps)
            writer.add_scalar("train/buffer", len(buf), env_steps)
            writer.add_scalar("train/game_len", glen, env_steps)

        if env_steps // args.eval_every != (env_steps - glen) // args.eval_every and len(buf) >= args.learn_start:
            wr_rand, wr_heur = evaluate(online, device, args.board_size, args.n_in_row, args.eval_games)
            writer.add_scalar("eval/winrate_vs_random", wr_rand, env_steps)
            writer.add_scalar("eval/winrate_vs_heuristic", wr_heur, env_steps)
            elapsed = time.time() - start
            print(
                f"[dqn] steps={env_steps} eps={eps:.2f} buf={len(buf)} "
                f"vs_random={wr_rand:.2f} vs_heur={wr_heur:.2f} ({elapsed/60:.1f} min)",
                flush=True,
            )
            torch.save({"model": online.state_dict(), "args": vars(args), "env_steps": env_steps},
                       os.path.join(args.out, "latest.pt"))
            if wr_heur >= best_heur:
                best_heur = wr_heur
                torch.save({"model": online.state_dict(), "args": vars(args), "env_steps": env_steps},
                           os.path.join(args.out, "best.pt"))

    writer.close()


if __name__ == "__main__":
    main()
