"""
4-point manual calibration for the Connect 4 board.

Opens an OpenCV window showing the full screen.  The user clicks the four
corners of the board in order: TL → TR → BR → BL.  The result is saved
to / loaded from ``calibration.json``.
"""

import json
import os
from typing import List, Tuple, Optional

import cv2
import numpy as np

from vision.capture import ScreenCapture

CALIBRATION_FILE = "calibration.json"

def auto_calibrate(frame: np.ndarray) -> Optional[np.ndarray]:
    """
    Look for a 6x7 grid of circular holes/pieces on the screen.
    Returns a 4x2 array of the board corners [TL, TR, BR, BL] if found, else None.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(gray, 5)
    
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
        param1=50, param2=30, minRadius=15, maxRadius=100
    )
    
    if circles is None:
        return None
        
    circles = np.round(circles[0, :]).astype("int")
    
    # Needs at least 20 circles of similar size to deduce the board
    if len(circles) < 20: 
        return None
        
    radii = circles[:, 2]
    hist, bin_edges = np.histogram(radii, bins=10)
    max_bin = np.argmax(hist)
    r_min = bin_edges[max_bin]
    r_max = bin_edges[max_bin + 1]
    
    valid_circles = [c for c in circles if r_min * 0.7 <= c[2] <= r_max * 1.3]
    if len(valid_circles) < 30: # Connect 4 board has 42, we need a strong majority
        return None
        
    xs = [c[0] for c in valid_circles]
    ys = [c[1] for c in valid_circles]
    
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    
    width = max_x - min_x
    height = max_y - min_y
    if width < 100 or height < 100:
        return None
        
    aspect = width / height
    if not (1.0 < aspect < 1.4):  # 7 cols / 6 rows = 1.16
        return None
        
    avg_r = np.mean([c[2] for c in valid_circles])
    # The edges of the board are outside the centers of the outer circles
    margin_x = avg_r * 1.5
    margin_y = avg_r * 1.5
    
    tl = [min_x - margin_x, min_y - margin_y]
    tr = [max_x + margin_x, min_y - margin_y]
    br = [max_x + margin_x, max_y + margin_y]
    bl = [min_x - margin_x, max_y + margin_y]
    
    return np.array([tl, tr, br, bl], dtype=np.float32)

_points: List[Tuple[int, int]] = []
_labels = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
_frame_for_display: Optional[np.ndarray] = None


def _mouse_callback(event, x, y, flags, param):
    global _points, _frame_for_display
    if event == cv2.EVENT_LBUTTONDOWN and len(_points) < 4:
        _points.append((x, y))
        if _frame_for_display is not None:
            cv2.circle(_frame_for_display, (x, y), 8, (0, 255, 0), -1)
            label = _labels[len(_points) - 1]
            cv2.putText(
                _frame_for_display, label, (x + 12, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )


def run_calibration(capture: Optional[ScreenCapture] = None) -> np.ndarray:
    """
    Show full-screen capture and let user click 4 corners.
    Returns a 4×2 float32 array of the four points.
    """
    global _points, _frame_for_display

    _points = []
    own_capture = capture is None
    if own_capture:
        capture = ScreenCapture()

    frame = capture.grab_full_screen()
    _frame_for_display = frame.copy()

    # Scale down for display if too large
    h, w = frame.shape[:2]
    scale = 1.0
    max_dim = 1400
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        _frame_for_display = cv2.resize(
            _frame_for_display, (int(w * scale), int(h * scale))
        )

    win_name = "Calibrate – Click 4 corners: TL, TR, BR, BL"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, _mouse_callback)

    while True:
        display = _frame_for_display.copy()
        remaining = 4 - len(_points)
        if remaining > 0:
            next_label = _labels[len(_points)]
            cv2.putText(
                display,
                f"Click: {next_label}  ({remaining} remaining)",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2,
            )
        else:
            cv2.putText(
                display,
                "Calibration done!  Press any key to continue...",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2,
            )

        cv2.imshow(win_name, display)
        key = cv2.waitKey(30) & 0xFF

        if len(_points) == 4:
            cv2.waitKey(800)
            break
        if key == 27:  # ESC to cancel
            break

    cv2.destroyWindow(win_name)
    if own_capture:
        capture.close()

    # Un-scale points back to original screen coords
    pts = np.array(_points, dtype=np.float32)
    if scale != 1.0:
        pts /= scale

    save_calibration(pts)
    return pts


def save_calibration(pts: np.ndarray, path: str = CALIBRATION_FILE) -> None:
    data = {"points": pts.tolist()}
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_calibration(path: str = CALIBRATION_FILE) -> Optional[np.ndarray]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if "points" not in data:
            return None
        return np.array(data["points"], dtype=np.float32)
    except (json.JSONDecodeError, KeyError, ValueError):
        return None
