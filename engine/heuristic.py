"""
Heuristic evaluation for Connect 4 board positions.
Uses sliding-window scoring across all directions.
"""

import numpy as np
from engine.board import ROWS, COLS, PLAYER, OPPONENT, EMPTY


# ---------------------------------------------------------------------------
# Scoring weights
# ---------------------------------------------------------------------------
CENTER_WEIGHT = 3
TWO_WEIGHT = 2
THREE_WEIGHT = 5
FOUR_WEIGHT = 100
OPP_THREE_WEIGHT = -4


def _score_window(window: np.ndarray, piece: int) -> int:
    """Score a 4-cell window from *piece*'s perspective."""
    opp = OPPONENT if piece == PLAYER else PLAYER
    score = 0

    p_count = int(np.count_nonzero(window == piece))
    o_count = int(np.count_nonzero(window == opp))
    e_count = int(np.count_nonzero(window == EMPTY))

    if p_count == 4:
        score += FOUR_WEIGHT
    elif p_count == 3 and e_count == 1:
        score += THREE_WEIGHT
    elif p_count == 2 and e_count == 2:
        score += TWO_WEIGHT

    if o_count == 3 and e_count == 1:
        score += OPP_THREE_WEIGHT

    return score


def evaluate(board: np.ndarray, piece: int) -> int:
    """Return an integer score for *board* from *piece*'s perspective."""
    score = 0

    # Center column preference
    center_col = board[:, COLS // 2]
    score += int(np.count_nonzero(center_col == piece)) * CENTER_WEIGHT

    # Horizontal windows
    for r in range(ROWS):
        row_arr = board[r, :]
        for c in range(COLS - 3):
            score += _score_window(row_arr[c : c + 4], piece)

    # Vertical windows
    for c in range(COLS):
        col_arr = board[:, c]
        for r in range(ROWS - 3):
            score += _score_window(col_arr[r : r + 4], piece)

    # Diagonal ↘
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            window = np.array([board[r + i][c + i] for i in range(4)])
            score += _score_window(window, piece)

    # Diagonal ↙
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            window = np.array([board[r - i][c + i] for i in range(4)])
            score += _score_window(window, piece)

    return score


def count_formations(board: np.ndarray, piece: int) -> dict:
    """Return counts of 2, 3, and 4 in a row for a specific piece."""
    counts = {2: 0, 3: 0, 4: 0}
    
    def check_window(window):
        p_count = int(np.count_nonzero(window == piece))
        e_count = int(np.count_nonzero(window == EMPTY))
        if p_count == 4:
            counts[4] += 1
        elif p_count == 3 and e_count == 1:
            counts[3] += 1
        elif p_count == 2 and e_count == 2:
            counts[2] += 1

    for r in range(ROWS):
        row_arr = board[r, :]
        for c in range(COLS - 3):
            check_window(row_arr[c : c + 4])
            
    for c in range(COLS):
        col_arr = board[:, c]
        for r in range(ROWS - 3):
            check_window(col_arr[r : r + 4])
            
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            check_window(np.array([board[r + i][c + i] for i in range(4)]))
            
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            check_window(np.array([board[r - i][c + i] for i in range(4)]))

    return counts


def calculate_win_probability_and_counts(board: np.ndarray, player_piece: int) -> tuple:
    """
    Counts formations for both players and computes probability 0.0 to 1.0.
    Returns: (prob, us_counts, them_counts)
    """
    opp_piece = OPPONENT if player_piece == PLAYER else PLAYER
    us = count_formations(board, player_piece)
    them = count_formations(board, opp_piece)
    
    if us[4] > 0: return 1.0, us, them
    if them[4] > 0: return 0.0, us, them
    
    # Compute relative strength
    our_score = us[3] * 3.0 + us[2] * 1.0
    their_score = them[3] * 3.0 + them[2] * 1.0
    
    if our_score == 0 and their_score == 0:
        prob = 0.5
    else:
        prob = our_score / (our_score + their_score)
        
    return prob, us, them
