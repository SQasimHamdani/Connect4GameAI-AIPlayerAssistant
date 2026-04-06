"""
Connect4 Board representation and game logic.
6 rows × 7 columns.  Cell values: 0=empty, 1=player, 2=opponent.
Row 0 is the TOP row; row 5 is the BOTTOM row.
"""

import numpy as np
from typing import Optional, List, Tuple

ROWS = 6
COLS = 7
EMPTY = 0
PLAYER = 1
OPPONENT = 2


def create_board() -> np.ndarray:
    """Return a fresh 6×7 board filled with zeros."""
    return np.zeros((ROWS, COLS), dtype=int)


def valid_moves(board: np.ndarray) -> List[int]:
    """Return list of columns that still have room."""
    return [c for c in range(COLS) if board[0][c] == EMPTY]


def drop_piece(board: np.ndarray, col: int, piece: int) -> Optional[int]:
    """Drop *piece* into *col*.  Returns the row it landed on, or None if full."""
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == EMPTY:
            board[r][col] = piece
            return r
    return None


def undo_move(board: np.ndarray, row: int, col: int) -> None:
    """Remove the piece at (row, col)."""
    board[row][col] = EMPTY


def check_winner(board: np.ndarray, piece: int) -> bool:
    """Return True if *piece* has 4 in a row anywhere on the board."""
    # Horizontal
    for r in range(ROWS):
        for c in range(COLS - 3):
            if all(board[r][c + i] == piece for i in range(4)):
                return True
    # Vertical
    for r in range(ROWS - 3):
        for c in range(COLS):
            if all(board[r + i][c] == piece for i in range(4)):
                return True
    # Diagonal ↘
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            if all(board[r + i][c + i] == piece for i in range(4)):
                return True
    # Diagonal ↙
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            if all(board[r - i][c + i] == piece for i in range(4)):
                return True
    return False


def is_terminal(board: np.ndarray) -> bool:
    """True if the game is over (someone won or board is full)."""
    return (
        check_winner(board, PLAYER)
        or check_winner(board, OPPONENT)
        or len(valid_moves(board)) == 0
    )


def get_next_open_row(board: np.ndarray, col: int) -> Optional[int]:
    """Return the lowest open row in *col*, or None."""
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == EMPTY:
            return r
    return None


def copy_board(board: np.ndarray) -> np.ndarray:
    return board.copy()


def print_board(board: np.ndarray) -> None:
    """Pretty-print the board to stdout."""
    symbols = {EMPTY: ".", PLAYER: "X", OPPONENT: "O"}
    print()
    for r in range(ROWS):
        print(" ".join(symbols[board[r][c]] for c in range(COLS)))
    print(" ".join(str(c) for c in range(COLS)))
    print()
