"""
Move executor: maps column to screen coordinates and clicks via pyautogui.
Includes safety delay and toggle guard.
"""

import time
import pyautogui
import numpy as np
from typing import Optional

from engine.board import COLS

# Safety settings
pyautogui.FAILSAFE = True          # move mouse to corner to abort
CLICK_DELAY = 0.5                  # seconds to wait before clicking
CLICK_Y_OFFSET_ABOVE_BOARD = 40    # click slightly above the board top


class MoveExecutor:
    """Maps AI column choice → screen click."""

    def __init__(self):
        self._calibration_pts: Optional[np.ndarray] = None
        self._col_xs: Optional[list] = None
        self._click_y: Optional[int] = None

    def set_calibration(self, pts: np.ndarray) -> None:
        """
        Accept the 4-corner calibration points (TL, TR, BR, BL).
        Compute the X center of each column and a click Y inside the board.
        """
        self._calibration_pts = pts
        tl, tr, br, bl = pts

        # Board left/right edges (average top & bottom)
        left_x = (tl[0] + bl[0]) / 2.0
        right_x = (tr[0] + br[0]) / 2.0
        top_y = (tl[1] + tr[1]) / 2.0
        bottom_y = (br[1] + bl[1]) / 2.0

        # Column centres via linear interpolation
        col_width = (right_x - left_x) / COLS
        self._col_xs = [
            int(left_x + col_width * (c + 0.5)) for c in range(COLS)
        ]

        # Click Y = inside the top third of the board (works for most games)
        board_height = bottom_y - top_y
        self._click_y = int(top_y + board_height * 0.15)

    def execute(self, col: int, active_enabled: bool) -> bool:
        """
        Click column *col* on screen.
        Returns True if the click was performed, False if skipped.
        """
        if not active_enabled:
            return False
        if self._col_xs is None or self._click_y is None:
            return False
        if col < 0 or col >= COLS:
            return False

        x = self._col_xs[col]
        y = self._click_y

        # Safety delay — gives user time to hit F6 or move mouse to corner
        time.sleep(CLICK_DELAY)

        # Re-check in case user toggled off during the delay
        if not active_enabled:
            return False

        pyautogui.click(x, y)
        return True

    @property
    def ready(self) -> bool:
        return self._col_xs is not None

    def click_play_again(self) -> bool:
        """Click the center of the board area where 'Play Again' button usually appears."""
        if self._calibration_pts is None:
            return False
        tl, tr, br, bl = self._calibration_pts

        # Center X of the board
        center_x = int((tl[0] + tr[0] + br[0] + bl[0]) / 4.0)
        # Y above the board top (where the result text / button is)
        top_y = (tl[1] + tr[1]) / 2.0
        board_height = ((br[1] + bl[1]) / 2.0) - top_y
        click_y = int(top_y + board_height * 0.5)  # center of board

        time.sleep(0.5)
        pyautogui.click(center_x, click_y)
        return True
