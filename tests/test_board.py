"""Tests for the game engine -- the one part that must be exactly correct.

If the judge is wrong, every algorithm learns garbage, so we test it hard.
Run with:  pytest -q  (inside the container)
"""

import numpy as np

from gomoku.board import BLACK, EMPTY, WHITE, Board, GameResult, other_player
from gomoku.agents import RandomAgent, HeuristicAgent
from gomoku.arena import play_game, play_match


def test_initial_state():
    b = Board(15)
    assert b.current_player == BLACK
    assert b.move_count == 0
    assert not b.is_terminal()
    assert len(b.legal_moves()) == 225


def test_play_and_turn_flip():
    b = Board(15)
    b.play(b.to_action(7, 7))
    assert b.cells[7, 7] == BLACK
    assert b.current_player == WHITE
    assert b.last_move == b.to_action(7, 7)


def test_illegal_move_raises():
    b = Board(15)
    a = b.to_action(7, 7)
    b.play(a)
    try:
        b.play(a)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_horizontal_win():
    b = Board(15)
    # BLACK plays a row, WHITE plays harmlessly elsewhere.
    for c in range(5):
        b.play(b.to_action(0, c))  # black
        if c < 4:
            b.play(b.to_action(14, c))  # white
    assert b.winner == BLACK
    assert b.result() == GameResult.BLACK_WIN
    assert b.is_terminal()


def test_diagonal_win():
    b = Board(15)
    for i in range(5):
        b.play(b.to_action(i, i))  # black diagonal
        if i < 4:
            b.play(b.to_action(0, 14 - i))  # white elsewhere
    assert b.winner == BLACK


def test_anti_diagonal_win():
    b = Board(15)
    for i in range(5):
        b.play(b.to_action(i, 10 - i))
        if i < 4:
            b.play(b.to_action(14, i))
    assert b.winner == BLACK


def test_no_win_with_gap():
    b = Board(15)
    # BLACK stones at columns 0,1,2,3,5 -> longest run is 4, no win.
    for c in [0, 1, 2, 3]:
        b.play(b.to_action(0, c))
        b.play(b.to_action(14, c))
    b.play(b.to_action(0, 5))  # gap at col 4
    assert b.winner == EMPTY


def test_clone_independence():
    b = Board(15)
    b.play(b.to_action(7, 7))
    c = b.clone()
    c.play(c.to_action(7, 8))
    assert b.move_count == 1 and c.move_count == 2
    assert b.cells[7, 8] == EMPTY


def test_undo_restores_state():
    b = Board(15)
    snapshot_before = b.cells.copy()
    b.play(b.to_action(3, 3))
    b.play(b.to_action(4, 4))
    b.undo()
    b.undo()
    assert np.array_equal(b.cells, snapshot_before)
    assert b.current_player == BLACK
    assert b.move_count == 0
    assert b.last_move == -1


def test_undo_after_win_clears_winner():
    b = Board(15)
    for c in range(4):
        b.play(b.to_action(0, c))
        b.play(b.to_action(14, c))
    b.play(b.to_action(0, 4))  # winning move
    assert b.winner == BLACK
    b.undo()
    assert b.winner == EMPTY
    assert not b.is_terminal()


def test_other_player():
    assert other_player(BLACK) == WHITE
    assert other_player(WHITE) == BLACK


def test_random_game_terminates():
    a, b = RandomAgent(0), RandomAgent(1)
    result = play_game(a, b, board_size=9, n_in_row=5)
    assert result != GameResult.ONGOING


def test_heuristic_beats_random():
    # The heuristic should crush random over a handful of games.
    res = play_match(HeuristicAgent(0), RandomAgent(1), games=20, board_size=9)
    assert res.win_rate > 0.9, res


def test_heuristic_takes_immediate_win():
    b = Board(15)
    # Black has four in a row at (7,0..3); it is Black to move -> must win at (7,4).
    for c in range(4):
        b.cells[7, c] = BLACK
    b.move_count = 4
    b.current_player = BLACK
    h = HeuristicAgent(0)
    action = h.select_action(b)
    assert action == b.to_action(7, 4), (action, b.to_action(7, 4))
