"""
Screen capture module using mss for high-speed screen grabbing.
"""

import numpy as np
import mss
import cv2


class ScreenCapture:
    """Continuously grabs a region of the screen."""

    def __init__(self):
        self._sct = mss.mss()
        self._monitor = self._sct.monitors[0]  # full virtual screen

    @property
    def screen_width(self) -> int:
        return self._sct.monitors[0]["width"]

    @property
    def screen_height(self) -> int:
        return self._sct.monitors[0]["height"]

    def grab_full_screen(self) -> np.ndarray:
        """Return the full screen as a BGR numpy array."""
        img = self._sct.grab(self._monitor)
        frame = np.array(img, dtype=np.uint8)
        # mss returns BGRA; drop alpha
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def grab_region(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Grab a specific rectangle of the screen."""
        region = {"left": x, "top": y, "width": w, "height": h}
        img = self._sct.grab(region)
        frame = np.array(img, dtype=np.uint8)
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def close(self):
        self._sct.close()
