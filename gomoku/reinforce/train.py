"""Train a Gomoku policy with REINFORCE self-play.

Run (inside the container):
    python -m gomoku.reinforce.train --board-size 15 --iters 5000

What one iteration does:
    1. Play ``games-per-iter`` self-play games; the SAME network controls both
       colours, sampling moves from pi so it explores.
    2. Label every move with the eventual return for the player who made it
       (+1 win / -1 loss / 0 draw), optionally discounted.
    3. Take one policy-gradient step:  loss = -(return - baseline) * log pi(a|s)
       minus a small entropy bonus to keep exploring.

Progress is measured by win-rate vs the random and heuristic baselines and
logged to TensorBoard.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from gomoku.agents import HeuristicAgent, RandomAgent
from gomoku.agents.torch_agents import PolicyNetAgent
from gomoku.arena import play_match
from gomoku.board import BLACK, Board, GameResult, other_player
from gomoku.encoding import encode_board
from gomoku.nn_common import masked_log_softmax
from gomoku.reinforce.model import PolicyNet


def play_selfplay_game(net, device, board_size, n_in_row, rng, temperature=1.0, max_moves=None):
    """Play one self-play game; return per-move (state, action, player) and result."""
    board = Board(board_size, n_in_row)
    states: List[np.ndarray] = []
    actions: List[int] = []
    players: List[int] = []
    limit = max_moves or board.num_actions

    net.eval()
    while not board.is_terminal() and board.move_count < limit:
        enc = encode_board(board)
        x = torch.from_numpy(enc).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = net(x)[0]
        mask = torch.from_numpy(board.legal_mask()).to(device)
        logp = masked_log_softmax(logits, mask)
        probs = (logp / max(temperature, 1e-8)).exp()
        probs = (probs / probs.sum()).float().cpu().numpy()
        action = int(rng.choice(len(probs), p=probs))

        states.append(enc)
        actions.append(action)
        players.append(board.current_player)
        board.play(action)

    return states, actions, players, board.result()


def returns_from_result(players, result: GameResult, gamma: float) -> np.ndarray:
    """Assign each move the (optionally discounted) return for its mover."""
    if result == GameResult.BLACK_WIN:
        winner = BLACK
    elif result == GameResult.WHITE_WIN:
        winner = other_player(BLACK)  # WHITE
    else:
        winner = 0  # draw -> everyone gets 0

    n = len(players)
    out = np.zeros(n, dtype=np.float32)
    # Terminal reward for the mover, discounted back to each earlier move.
    for i, p in enumerate(players):
        if winner == 0:
            r = 0.0
        else:
            r = 1.0 if p == winner else -1.0
        steps_to_end = (n - 1 - i)
        out[i] = (gamma ** steps_to_end) * r
    return out


def evaluate(net, device, board_size, n_in_row, games=40):
    """Win-rate (greedy) of the policy vs random and heuristic baselines."""
    agent = PolicyNetAgent(net, device=device, sample=False)
    vs_random = play_match(agent, RandomAgent(0), games=games, board_size=board_size, n_in_row=n_in_row)
    vs_heur = play_match(agent, HeuristicAgent(0), games=games, board_size=board_size, n_in_row=n_in_row)
    return vs_random.win_rate, vs_heur.win_rate


def main():
    ap = argparse.ArgumentParser(description="REINFORCE self-play for Gomoku")
    ap.add_argument("--board-size", type=int, default=15)
    ap.add_argument("--n-in-row", type=int, default=5)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--games-per-iter", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-games", type=int, default=40)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--out", type=str, default="runs/reinforce")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    net = PolicyNet(args.board_size, args.channels, args.blocks).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    writer = SummaryWriter(args.out)
    print(f"[reinforce] device={device} board={args.board_size} -> logging to {args.out}", flush=True)

    baseline = 0.0  # running mean of returns, a simple variance-reducing baseline
    best_heur = -1.0
    start = time.time()

    for it in range(1, args.iters + 1):
        all_states, all_actions, all_returns = [], [], []
        outcomes = {GameResult.BLACK_WIN: 0, GameResult.WHITE_WIN: 0, GameResult.DRAW: 0}
        game_lengths = []
        for _ in range(args.games_per_iter):
            s, a, p, res = play_selfplay_game(
                net, device, args.board_size, args.n_in_row, rng, args.temperature
            )
            g = returns_from_result(p, res, args.gamma)
            all_states.extend(s)
            all_actions.extend(a)
            all_returns.extend(g.tolist())
            outcomes[res] = outcomes.get(res, 0) + 1
            game_lengths.append(len(a))

        states = torch.from_numpy(np.stack(all_states)).to(device)
        actions = torch.tensor(all_actions, dtype=torch.long, device=device)
        returns = torch.tensor(all_returns, dtype=torch.float32, device=device)

        # Update the baseline toward the mean return, then center the advantages.
        baseline = 0.95 * baseline + 0.05 * float(returns.mean())
        advantages = returns - baseline

        net.train()
        logits = net(states)
        legal = states[:, 0] + states[:, 1]  # occupied cells (own+opp); legal = not occupied
        legal_mask = (legal.flatten(1) == 0)
        logp_all = masked_log_softmax(logits, legal_mask)
        logp = logp_all.gather(1, actions.unsqueeze(1)).squeeze(1)

        policy_loss = -(advantages.detach() * logp).mean()
        probs = logp_all.exp()
        entropy = -(probs * logp_all).sum(dim=1).mean()
        loss = policy_loss - args.entropy_coef * entropy

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()

        writer.add_scalar("loss/policy", float(policy_loss), it)
        writer.add_scalar("loss/entropy", float(entropy), it)
        writer.add_scalar("train/baseline", baseline, it)
        writer.add_scalar("train/avg_game_len", float(np.mean(game_lengths)), it)
        writer.add_scalar("train/black_win_frac", outcomes[GameResult.BLACK_WIN] / args.games_per_iter, it)

        if it % args.eval_every == 0:
            wr_rand, wr_heur = evaluate(net, device, args.board_size, args.n_in_row, args.eval_games)
            writer.add_scalar("eval/winrate_vs_random", wr_rand, it)
            writer.add_scalar("eval/winrate_vs_heuristic", wr_heur, it)
            elapsed = time.time() - start
            print(
                f"[reinforce] it={it} loss={float(loss):.3f} ent={float(entropy):.3f} "
                f"vs_random={wr_rand:.2f} vs_heur={wr_heur:.2f} ({elapsed/60:.1f} min)",
                flush=True,
            )
            if wr_heur >= best_heur:
                best_heur = wr_heur
                torch.save({"model": net.state_dict(), "args": vars(args), "iter": it},
                           os.path.join(args.out, "best.pt"))

        if it % args.save_every == 0:
            torch.save({"model": net.state_dict(), "args": vars(args), "iter": it},
                       os.path.join(args.out, "latest.pt"))

    writer.close()


if __name__ == "__main__":
    main()
