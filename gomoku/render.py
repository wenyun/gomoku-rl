"""Terminal visualisation of a Gomoku board.

Nothing here affects learning -- it just makes games watchable. We print column
letters (A, B, C, ...) and row numbers so a human can read off coordinates, and
highlight the most recent move so you can follow a game move-by-move.
"""

from __future__ import annotations

from gomoku.board import BLACK, EMPTY, WHITE, Board

# ANSI colours; degrade gracefully if the terminal ignores them.
_RESET = "\033[0m"
_DIM = "\033[2m"
_BLACK_STONE = "\033[1;34m"  # blue-ish for "black" so it shows on dark terminals
_WHITE_STONE = "\033[1;37m"
_LAST = "\033[1;31m"  # red ring around the last move

# Column labels skip nothing; for >25 we just wrap into numbers, which is rare.
_COL_LABELS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # 'I' omitted, like Go boards


def _col_label(c: int) -> str:
    return _COL_LABELS[c] if c < len(_COL_LABELS) else str(c)


def board_to_string(board: Board, use_color: bool = True) -> str:
    """Render ``board`` as a multi-line string.

    Black stones are ``X``, white are ``O``, empties are ``.``; the last move is
    wrapped to stand out.
    """
    n = board.board_size
    last = board.last_move

    def paint(s: str, color: str) -> str:
        return f"{color}{s}{_RESET}" if use_color else s

    lines = []
    header = "    " + " ".join(_col_label(c) for c in range(n))
    lines.append(header)
    for r in range(n):
        row_cells = []
        for c in range(n):
            v = board.cells[r, c]
            if v == BLACK:
                glyph = paint("X", _BLACK_STONE)
            elif v == WHITE:
                glyph = paint("O", _WHITE_STONE)
            else:
                glyph = paint(".", _DIM) if use_color else "."
            if board.to_action(r, c) == last and v != EMPTY:
                glyph = paint("X" if v == BLACK else "O", _LAST)
            row_cells.append(glyph)
        lines.append(f"{r + 1:>3} " + " ".join(row_cells))
    return "\n".join(lines)


def print_board(board: Board, use_color: bool = True) -> None:
    print(board_to_string(board, use_color=use_color))


def describe_move(board: Board, action: int) -> str:
    """Human-readable coordinate for an action, e.g. ``H8``."""
    r, c = board.to_rc(action)
    return f"{_col_label(c)}{r + 1}"


def parse_move(board: Board, text: str) -> int:
    """Parse human input like ``H8`` / ``h8`` into a flattened action."""
    text = text.strip().upper()
    if not text:
        raise ValueError("empty move")
    col_char, row_str = text[0], text[1:]
    if col_char not in _COL_LABELS[: board.board_size]:
        raise ValueError(f"bad column {col_char!r}")
    col = _COL_LABELS.index(col_char)
    row = int(row_str) - 1
    if not (0 <= row < board.board_size):
        raise ValueError(f"bad row {row_str!r}")
    return board.to_action(row, col)
