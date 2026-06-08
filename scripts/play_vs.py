"""Stateless helper to play a human-vs-agent game one move at a time.

The whole game is reconstructed from the list of the *human's* moves: we replay
them, letting the (greedy, deterministic) agent respond after each, then print
the resulting board. This lets a turn-by-turn game be driven from outside
without keeping a live process.

Usage:
    python scripts/play_vs.py --kind reinforce --ckpt runs/reinforce15_run2_best.pt \
        --human-color black --human-moves "H8,J10"
"""

from __future__ import annotations

import argparse

from gomoku.board import BLACK, WHITE, Board, GameResult
from gomoku.cli import make_agent
from gomoku.render import board_to_string, describe_move, parse_move


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="reinforce")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--board-size", type=int, default=15)
    ap.add_argument("--human-color", choices=["black", "white"], default="black")
    ap.add_argument("--human-moves", default="", help="comma-separated, e.g. H8,J10")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    board = Board(args.board_size)
    agent = make_agent(f"{args.kind}:{args.ckpt}", args.board_size, args.sims, args.device)
    human = BLACK if args.human_color == "black" else WHITE
    moves = [m.strip() for m in args.human_moves.split(",") if m.strip()]

    hi = 0
    last_ai = None
    error = None
    while not board.is_terminal():
        if board.current_player == human:
            if hi >= len(moves):
                break
            try:
                a = parse_move(board, moves[hi])
            except ValueError as e:
                error = f"could not parse move {moves[hi]!r}: {e}"
                break
            if not board.is_legal(a):
                error = f"illegal move {moves[hi]!r} (cell occupied or off-board)"
                break
            hi += 1
            board.play(a)
        else:
            a = agent.select_action(board)
            board.play(a)
            last_ai = a

    print(board_to_string(board, use_color=False))
    print()
    if error:
        print("ERROR:", error)
        return
    if last_ai is not None:
        print(f"AI ({args.kind}) played: {describe_move(board, last_ai)}")
    res = board.result()
    if res == GameResult.BLACK_WIN:
        print("RESULT: Black wins" + ("  (you win!)" if human == BLACK else "  (AI wins)"))
    elif res == GameResult.WHITE_WIN:
        print("RESULT: White wins" + ("  (you win!)" if human == WHITE else "  (AI wins)"))
    elif res == GameResult.DRAW:
        print("RESULT: draw")
    else:
        you = "Black (X)" if human == BLACK else "White (O)"
        print(f"Your turn ({you}). Reply with your next move, e.g. H8.")


if __name__ == "__main__":
    main()
