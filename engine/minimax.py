"""
Minimax with alpha-beta pruning for Connect 4.
Includes move ordering (center-first) and transposition table.
"""

import math
from typing import Tuple, Optional, Dict
import numpy as np

from engine.board import (
    ROWS, COLS, PLAYER, OPPONENT, EMPTY,
    valid_moves, drop_piece, undo_move, check_winner, is_terminal,
)
from engine.heuristic import evaluate

# Transposition table: board_hash → (depth, score, best_col)
_tt: Dict[int, Tuple[int, int, Optional[int]]] = {}

MAX_DEPTH = 5


def _board_hash(board: np.ndarray) -> int:
    return hash(board.tobytes())


def _order_moves(moves: list) -> list:
    """Order moves so centre columns are tried first (better pruning)."""
    centre = COLS // 2
    return sorted(moves, key=lambda c: abs(c - centre))


def minimax(
    board: np.ndarray,
    depth: int,
    alpha: float,
    beta: float,
    maximizing: bool,
) -> Tuple[Optional[int], float]:
    """
    Return (best_column, score).
    *maximizing* = True means it's PLAYER's turn.
    """
    moves = valid_moves(board)
    terminal = is_terminal(board)

    if depth == 0 or terminal:
        if terminal:
            if check_winner(board, PLAYER):
                return (None, 1_000_000 + depth)
            elif check_winner(board, OPPONENT):
                return (None, -(1_000_000 + depth))
            else:
                return (None, 0)  # draw
        return (None, evaluate(board, PLAYER))

    bh = _board_hash(board)
    if bh in _tt:
        cached_depth, cached_score, cached_col = _tt[bh]
        if cached_depth >= depth:
            return (cached_col, cached_score)

    ordered = _order_moves(moves)

    if maximizing:
        best_score = -math.inf
        best_col = ordered[0]
        for col in ordered:
            row = drop_piece(board, col, PLAYER)
            if row is None:
                continue
            _, score = minimax(board, depth - 1, alpha, beta, False)
            undo_move(board, row, col)
            if score > best_score:
                best_score = score
                best_col = col
            alpha = max(alpha, best_score)
            if alpha >= beta:
                break
        _tt[bh] = (depth, best_score, best_col)
        return (best_col, best_score)
    else:
        best_score = math.inf
        best_col = ordered[0]
        for col in ordered:
            row = drop_piece(board, col, OPPONENT)
            if row is None:
                continue
            _, score = minimax(board, depth - 1, alpha, beta, True)
            undo_move(board, row, col)
            if score < best_score:
                best_score = score
                best_col = col
            beta = min(beta, best_score)
            if alpha >= beta:
                break
        _tt[bh] = (depth, best_score, best_col)
        return (best_col, best_score)


def get_best_move(board: np.ndarray, depth: int = MAX_DEPTH) -> Tuple[int, float]:
    """Convenience wrapper — returns (best_col, score) for PLAYER."""
    col, score = minimax(board, depth, -math.inf, math.inf, True)
    return col, score


def clear_cache() -> None:
    """Clear the transposition table (call when starting a new game)."""
    _tt.clear()
