"""
Cell detection: splits the warped board image into a 6×7 grid
and classifies each cell as empty / player / opponent using HSV thresholds.

Tuned for:
  • PLAYER  (1) — teal / cyan-green pieces
  • OPPONENT(2) — dark navy / slate pieces
  • EMPTY   (0) — white / light-gray circles
"""

import cv2
import numpy as np

from engine.board import ROWS, COLS, EMPTY, PLAYER, OPPONENT
from vision.transform import WARP_W, WARP_H

# ── HSV threshold ranges (OpenCV: H 0-180, S 0-255, V 0-255) ────────────
#
# Teal / cyan-green pieces  →  H ≈ 70-100, moderate-high S, moderate-high V
TEAL_LOW  = np.array([65,  60, 120])
TEAL_HIGH = np.array([100, 255, 255])

# Dark navy / slate pieces  →  H ≈ 95-120, moderate S, LOW V
NAVY_LOW  = np.array([90,  40,  30])
NAVY_HIGH = np.array([125, 200, 130])

# Empty cells are white / light-gray  →  very low saturation, high value
# We use this as a quick pre-filter: if a cell is mostly white, skip it.
EMPTY_SAT_MAX = 35      # cells with mean saturation below this → empty
EMPTY_VAL_MIN = 170     # cells with mean value above this → empty

# Minimum fraction of cell pixels that must match to classify
MATCH_THRESHOLD = 0.12


def detect_board(warped: np.ndarray, player_is_teal: bool = True) -> np.ndarray:
    """
    Given the warped top-down board image, return a 6x7 numpy array.
    *player_is_teal* = True  → teal/green pieces are PLAYER(1), navy/grey are OPPONENT(2)
    *player_is_teal* = False → navy/grey pieces are PLAYER(1), teal/green are OPPONENT(2)
    This is set directly by the UI toggle, independent of who goes first.
    """
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)

    cell_w = WARP_W // COLS
    cell_h = WARP_H // ROWS

    mx = max(cell_w // 5, 4)
    my = max(cell_h // 5, 4)

    if player_is_teal:
        teal_piece = PLAYER
        navy_piece = OPPONENT
    else:
        teal_piece = OPPONENT
        navy_piece = PLAYER

    board = np.zeros((ROWS, COLS), dtype=int)

    for r in range(ROWS):
        for c in range(COLS):
            y1 = r * cell_h + my
            y2 = (r + 1) * cell_h - my
            x1 = c * cell_w + mx
            x2 = (c + 1) * cell_w - mx

            cell_hsv = hsv[y1:y2, x1:x2]
            total_px = cell_hsv.shape[0] * cell_hsv.shape[1]
            if total_px == 0:
                continue

            # ── Quick empty check ─────────────────────────────────
            mean_sat = float(np.mean(cell_hsv[:, :, 1]))
            mean_val = float(np.mean(cell_hsv[:, :, 2]))
            if mean_sat < EMPTY_SAT_MAX and mean_val > EMPTY_VAL_MIN:
                board[r][c] = EMPTY
                continue

            # ── Teal mask (PLAYER) ────────────────────────────────
            mask_teal = cv2.inRange(cell_hsv, TEAL_LOW, TEAL_HIGH)
            teal_ratio = cv2.countNonZero(mask_teal) / total_px

            # ── Navy mask (OPPONENT) ──────────────────────────────
            mask_navy = cv2.inRange(cell_hsv, NAVY_LOW, NAVY_HIGH)
            navy_ratio = cv2.countNonZero(mask_navy) / total_px

            if teal_ratio > MATCH_THRESHOLD and teal_ratio >= navy_ratio:
                board[r][c] = teal_piece
            elif navy_ratio > MATCH_THRESHOLD:
                board[r][c] = navy_piece
            else:
                if mean_val < 110 and mean_sat > 25:
                    board[r][c] = navy_piece
                elif mean_sat > 50 and mean_val > 130:
                    board[r][c] = teal_piece
                else:
                    board[r][c] = EMPTY

    return board


def detect_board_adaptive(warped: np.ndarray,
                           player_hsv_ranges: list = None,
                           opponent_hsv_ranges: list = None) -> np.ndarray:
    """
    Same as detect_board but accepts custom HSV range lists.
    Each range is a tuple (low_array, high_array).
    Falls back to the teal/navy defaults if None.
    """
    if player_hsv_ranges is None:
        player_hsv_ranges = [(TEAL_LOW, TEAL_HIGH)]
    if opponent_hsv_ranges is None:
        opponent_hsv_ranges = [(NAVY_LOW, NAVY_HIGH)]

    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    cell_w = WARP_W // COLS
    cell_h = WARP_H // ROWS
    mx = max(cell_w // 5, 4)
    my = max(cell_h // 5, 4)

    board = np.zeros((ROWS, COLS), dtype=int)

    for r in range(ROWS):
        for c in range(COLS):
            y1 = r * cell_h + my
            y2 = (r + 1) * cell_h - my
            x1 = c * cell_w + mx
            x2 = (c + 1) * cell_w - mx

            cell_hsv = hsv[y1:y2, x1:x2]
            total_px = cell_hsv.shape[0] * cell_hsv.shape[1]
            if total_px == 0:
                continue

            mean_sat = float(np.mean(cell_hsv[:, :, 1]))
            mean_val = float(np.mean(cell_hsv[:, :, 2]))
            if mean_sat < EMPTY_SAT_MAX and mean_val > EMPTY_VAL_MIN:
                board[r][c] = EMPTY
                continue

            player_px = 0
            for lo, hi in player_hsv_ranges:
                player_px += cv2.countNonZero(cv2.inRange(cell_hsv, lo, hi))
            player_ratio = player_px / total_px

            opp_px = 0
            for lo, hi in opponent_hsv_ranges:
                opp_px += cv2.countNonZero(cv2.inRange(cell_hsv, lo, hi))
            opp_ratio = opp_px / total_px

            if player_ratio > MATCH_THRESHOLD and player_ratio >= opp_ratio:
                board[r][c] = PLAYER
            elif opp_ratio > MATCH_THRESHOLD:
                board[r][c] = OPPONENT

    return board
