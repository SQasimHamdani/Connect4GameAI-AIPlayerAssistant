"""
Perspective transform: corrects skew from the 4-point calibration
to produce an axis-aligned top-down view of the board.
"""

import cv2
import numpy as np

# Target output size for the warped board image
WARP_W = 700
WARP_H = 600


def compute_transform_matrix(src_pts: np.ndarray) -> np.ndarray:
    """
    Compute a 3×3 perspective matrix from *src_pts* (TL, TR, BR, BL)
    to an axis-aligned rectangle of WARP_W × WARP_H.
    """
    dst_pts = np.array([
        [0, 0],
        [WARP_W - 1, 0],
        [WARP_W - 1, WARP_H - 1],
        [0, WARP_H - 1],
    ], dtype=np.float32)
    return cv2.getPerspectiveTransform(src_pts, dst_pts)


def warp_frame(frame: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply the perspective transform and return the warped image."""
    return cv2.warpPerspective(frame, matrix, (WARP_W, WARP_H))
