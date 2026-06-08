"""AlphaZero training utilities + a single-process trainer.

The single-process loop (``python -m gomoku.alphazero.train``) alternates a
round of self-play with a round of gradient steps. It is the easy-to-read
reference; the overnight multi-GPU driver in ``orchestrate.py`` reuses the
helper functions here (``build_model``, ``compute_loss``, ``evaluate``).
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from gomoku.agents import HeuristicAgent, RandomAgent
from gomoku.alphazero.agent import AlphaZeroAgent
from gomoku.alphazero.mcts import MCTSConfig
from gomoku.alphazero.model import PolicyValueNet
from gomoku.alphazero.replay import ReplayWindow
from gomoku.alphazero.selfplay import SelfPlayConfig, generate_selfplay
from gomoku.arena import play_match
from gomoku.encoding import NUM_CHANNELS
from gomoku.nn_common import masked_log_softmax


def build_model(board_size: int, channels: int, blocks: int) -> PolicyValueNet:
    return PolicyValueNet(board_size, channels, blocks)


def compute_loss(net, states, pis, zs):
    """AlphaZero loss = value MSE + policy cross-entropy (illegal moves masked)."""
    logits, value = net(states)
    legal_mask = (states[:, 0] + states[:, 1]).flatten(1) == 0
    logp = masked_log_softmax(logits, legal_mask)
    policy_loss = -(pis * logp).sum(dim=1).mean()
    value_loss = F.mse_loss(value, zs)
    return value_loss + policy_loss, value_loss.detach(), policy_loss.detach()


@torch.no_grad()
def evaluate(net, device, board_size, n_in_row, sims=80, games=40):
    """Win-rate of MCTS(net) vs random and heuristic baselines."""
    agent = AlphaZeroAgent(net, device=device, simulations=sims, temperature=0.0)
    vs_random = play_match(agent, RandomAgent(0), games=games, board_size=board_size, n_in_row=n_in_row)
    vs_heur = play_match(agent, HeuristicAgent(0), games=games, board_size=board_size, n_in_row=n_in_row)
    return vs_random.win_rate, vs_heur.win_rate


def main():
    ap = argparse.ArgumentParser(description="Single-process AlphaZero for Gomoku")
    ap.add_argument("--board-size", type=int, default=15)
    ap.add_argument("--n-in-row", type=int, default=5)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--games-in-parallel", type=int, default=64)
    ap.add_argument("--simulations", type=int, default=256)
    ap.add_argument("--c-puct", type=float, default=2.0)
    ap.add_argument("--move-radius", type=int, default=2)
    ap.add_argument("--temperature-moves", type=int, default=12)
    ap.add_argument("--capacity", type=int, default=400000)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--train-steps-per-iter", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-sims", type=int, default=80)
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--out", type=str, default="runs/alphazero")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    net = build_model(args.board_size, args.channels, args.blocks).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    window = ReplayWindow(args.capacity, NUM_CHANNELS, args.board_size)
    writer = SummaryWriter(args.out)

    sp = SelfPlayConfig(args.board_size, args.n_in_row, args.games_in_parallel, args.temperature_moves)
    mcts = MCTSConfig(num_simulations=args.simulations, c_puct=args.c_puct, move_radius=args.move_radius)
    print(f"[az] device={device} board={args.board_size} -> {args.out}", flush=True)

    best_heur = -1.0
    start = time.time()
    for it in range(1, args.iters + 1):
        samples = generate_selfplay(net, device, sp, mcts, rng)
        window.add_samples(samples)
        writer.add_scalar("selfplay/samples", len(samples), it)
        writer.add_scalar("selfplay/window", len(window), it)

        if len(window) >= args.batch_size:
            net.train()
            last = (0.0, 0.0, 0.0)
            for _ in range(args.train_steps_per_iter):
                s, p, z = window.sample_batch(args.batch_size, rng, augment=True)
                s = torch.from_numpy(s).to(device)
                p = torch.from_numpy(p).to(device)
                z = torch.from_numpy(z).to(device)
                loss, vloss, ploss = compute_loss(net, s, p, z)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                last = (float(loss), float(vloss), float(ploss))
            writer.add_scalar("loss/total", last[0], it)
            writer.add_scalar("loss/value", last[1], it)
            writer.add_scalar("loss/policy", last[2], it)

        if it % args.eval_every == 0:
            wr_rand, wr_heur = evaluate(net, device, args.board_size, args.n_in_row,
                                        args.eval_sims, args.eval_games)
            writer.add_scalar("eval/winrate_vs_random", wr_rand, it)
            writer.add_scalar("eval/winrate_vs_heuristic", wr_heur, it)
            elapsed = time.time() - start
            print(f"[az] it={it} loss={last[0]:.3f} v={last[1]:.3f} p={last[2]:.3f} "
                  f"vs_random={wr_rand:.2f} vs_heur={wr_heur:.2f} ({elapsed/60:.1f} min)", flush=True)
            torch.save({"model": net.state_dict(), "args": vars(args), "iter": it},
                       os.path.join(args.out, "latest.pt"))
            if wr_heur >= best_heur:
                best_heur = wr_heur
                torch.save({"model": net.state_dict(), "args": vars(args), "iter": it},
                           os.path.join(args.out, "best.pt"))

    writer.close()


if __name__ == "__main__":
    main()
