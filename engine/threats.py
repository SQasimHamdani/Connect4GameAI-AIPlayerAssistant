"""
Threat detection for Connect 4.
Scans the board for immediate wins, must-blocks, forks, and two-step traps.
"""

from typing import List, Dict, Any
import numpy as np

from engine.board import (
    ROWS, COLS, PLAYER, OPPONENT, EMPTY,
    valid_moves, drop_piece, undo_move, check_winner, get_next_open_row,
)


def _can_win_in_col(board: np.ndarray, col: int, piece: int) -> bool:
    """Return True if dropping *piece* in *col* wins immediately."""
    row = get_next_open_row(board, col)
    if row is None:
        return False
    board[row][col] = piece
    won = check_winner(board, piece)
    board[row][col] = EMPTY
    return won


def find_threats(board: np.ndarray) -> List[Dict[str, Any]]:
    """
    Analyse the board and return a list of threat dicts.
    Each dict: {type, col, row, piece, urgency}
    urgency: 0 = critical (must act NOW), 1 = high, 2 = medium
    """
    threats: List[Dict[str, Any]] = []
    moves = valid_moves(board)

    # ── Immediate wins (PLAYER can win right now) ──────────────────────
    for col in moves:
        if _can_win_in_col(board, col, PLAYER):
            row = get_next_open_row(board, col)
            threats.append({
                "type": "immediate_win",
                "col": col,
                "row": row,
                "piece": PLAYER,
                "urgency": 0,
            })

    # ── Must-block (OPPONENT wins if we don't block) ──────────────────
    for col in moves:
        if _can_win_in_col(board, col, OPPONENT):
            row = get_next_open_row(board, col)
            threats.append({
                "type": "must_block",
                "col": col,
                "row": row,
                "piece": OPPONENT,
                "urgency": 0,
            })

    # ── Fork detection (PLAYER can create 2+ winning threats) ─────────
    for col in moves:
        row = get_next_open_row(board, col)
        if row is None:
            continue
        board[row][col] = PLAYER
        win_count = sum(1 for c2 in valid_moves(board) if _can_win_in_col(board, c2, PLAYER))
        board[row][col] = EMPTY
        if win_count >= 2:
            threats.append({
                "type": "fork",
                "col": col,
                "row": row,
                "piece": PLAYER,
                "urgency": 1,
            })

    # ── Two-step traps (OPPONENT fork threats we should watch) ────────
    for col in moves:
        row = get_next_open_row(board, col)
        if row is None:
            continue
        board[row][col] = OPPONENT
        win_count = sum(1 for c2 in valid_moves(board) if _can_win_in_col(board, c2, OPPONENT))
        board[row][col] = EMPTY
        if win_count >= 2:
            threats.append({
                "type": "two_step_trap",
                "col": col,
                "row": row,
                "piece": OPPONENT,
                "urgency": 1,
            })

    return threats


def critical_threats(threats: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return only urgency-0 threats."""
    return [t for t in threats if t["urgency"] == 0]
