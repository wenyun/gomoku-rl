"""Command-line interface to play, watch, and evaluate Gomoku agents.

Examples (inside the container, or via scripts/dr.sh):
    # Watch the heuristic crush a random player on a 15x15 board
    python -m gomoku.cli watch --black heuristic --white random

    # Play against a trained AlphaZero network yourself (you are Black)
    python -m gomoku.cli play --black human --white alphazero:runs/az15/best.pt --sims 200

    # Measure strength: 100 games, AlphaZero vs heuristic
    python -m gomoku.cli eval --a alphazero:runs/az15/best.pt --b heuristic --games 100

Agent spec strings:
    random | heuristic | human
    reinforce:<ckpt.pt> | dqn:<ckpt.pt> | alphazero:<ckpt.pt>
"""

from __future__ import annotations

import argparse

from gomoku.agents import HeuristicAgent, RandomAgent
from gomoku.agents.base import Agent
from gomoku.arena import play_game, play_match
from gomoku.board import BLACK, Board, GameResult
from gomoku.render import describe_move, parse_move, print_board


class HumanAgent(Agent):
    name = "human"

    def select_action(self, board: Board) -> int:
        print_board(board)
        while True:
            txt = input(f"Your move (e.g. {describe_move(board, board.to_action(7, 7))}): ")
            try:
                action = parse_move(board, txt)
            except ValueError as e:
                print(f"  invalid: {e}")
                continue
            if not board.is_legal(action):
                print("  that cell is taken")
                continue
            return action


def _load_checkpoint(path):
    import torch
    return torch.load(path, map_location="cpu")


def make_agent(spec: str, board_size: int, sims: int, device: str) -> Agent:
    """Build an Agent from a spec string."""
    if spec == "random":
        return RandomAgent()
    if spec == "heuristic":
        return HeuristicAgent()
    if spec == "human":
        return HumanAgent()

    kind, _, path = spec.partition(":")
    import torch
    ckpt = _load_checkpoint(path)
    a = ckpt.get("args", {})
    bs = a.get("board_size", board_size)
    ch = a.get("channels", 64)
    bl = a.get("blocks", 4)
    dev = device if torch.cuda.is_available() else "cpu"

    if kind == "reinforce":
        from gomoku.agents.torch_agents import PolicyNetAgent
        from gomoku.reinforce.model import PolicyNet
        net = PolicyNet(bs, ch, bl).to(dev)
        net.load_state_dict(ckpt["model"])
        return PolicyNetAgent(net, device=dev, sample=False)
    if kind == "dqn":
        from gomoku.agents.torch_agents import QNetAgent
        from gomoku.dqn.model import QNet
        net = QNet(bs, ch, bl).to(dev)
        net.load_state_dict(ckpt["model"])
        return QNetAgent(net, device=dev, epsilon=0.0)
    if kind == "alphazero":
        from gomoku.alphazero.agent import AlphaZeroAgent
        from gomoku.alphazero.model import PolicyValueNet
        net = PolicyValueNet(bs, a.get("channels", 128), a.get("blocks", 10)).to(dev)
        net.load_state_dict(ckpt["model"])
        return AlphaZeroAgent(net, device=dev, simulations=sims, temperature=0.0)
    raise ValueError(f"unknown agent spec: {spec!r}")


def main():
    ap = argparse.ArgumentParser(description="Play / watch / evaluate Gomoku agents")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--board-size", type=int, default=15)
    common.add_argument("--n-in-row", type=int, default=5)
    common.add_argument("--sims", type=int, default=200, help="MCTS sims for AlphaZero agents")
    common.add_argument("--device", type=str, default="cuda")

    p_play = sub.add_parser("play", parents=[common], help="play a single, rendered game")
    p_play.add_argument("--black", default="human")
    p_play.add_argument("--white", default="heuristic")

    p_watch = sub.add_parser("watch", parents=[common], help="watch agents play, rendered")
    p_watch.add_argument("--black", default="heuristic")
    p_watch.add_argument("--white", default="random")
    p_watch.add_argument("--delay", type=float, default=0.4)

    p_eval = sub.add_parser("eval", parents=[common], help="play many games, report win-rate")
    p_eval.add_argument("--a", required=True)
    p_eval.add_argument("--b", required=True)
    p_eval.add_argument("--games", type=int, default=100)

    args = ap.parse_args()

    if args.cmd in ("play", "watch"):
        black = make_agent(args.black, args.board_size, args.sims, args.device)
        white = make_agent(args.white, args.board_size, args.sims, args.device)
        render = True
        delay = getattr(args, "delay", 0.0)
        result = play_game(black, white, args.board_size, args.n_in_row, render=render, delay=delay)
        names = {GameResult.BLACK_WIN: f"Black ({black.name}) wins",
                 GameResult.WHITE_WIN: f"White ({white.name}) wins",
                 GameResult.DRAW: "Draw"}
        print("\n=== " + names[result] + " ===")
    elif args.cmd == "eval":
        a = make_agent(args.a, args.board_size, args.sims, args.device)
        b = make_agent(args.b, args.board_size, args.sims, args.device)
        res = play_match(a, b, games=args.games, board_size=args.board_size, n_in_row=args.n_in_row)
        print(f"A={args.a}  vs  B={args.b}")
        print(res)


if __name__ == "__main__":
    main()
