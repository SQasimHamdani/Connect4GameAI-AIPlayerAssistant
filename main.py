"""
Connect 4 Vision AI Assistant — main entry point.

Pipeline (per frame):
  capture → transform → detect → AI → threats → render → execute (if active)

Threading model:
  • Main thread  → Pygame UI (60 FPS)
  • Worker thread → Vision + AI loop (~10 FPS)
  • Keyboard listener → F6 safety toggle (pynput)
"""

import os
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import sys
import threading
import time
import numpy as np
import cv2
from pynput import keyboard, mouse

from vision.capture import ScreenCapture
from vision.calibration import load_calibration, run_calibration, auto_calibrate
from vision.transform import compute_transform_matrix, warp_frame
from vision.cell_detection import detect_board

from engine.board import ROWS, COLS, create_board
from engine.minimax import clear_cache

from controller.mode_manager import ModeManager
from controller.move_executor import MoveExecutor

from ui.renderer import Renderer


# ── Shared state (protected by lock) ─────────────────────────────────────
_lock = threading.Lock()
_shared = {
    "board": None,
    "best_col": None,
    "threats": [],
    "our_turn": False,
    "confidence": 0.0,
    "ai_fps": 0.0,
    "vision_fps": 0.0,
    "game_over": False,
    "game_result": "",
    "running": True,
    "calibrated": False,
    "last_click_time": 0.0,
    "calib_pts": None,
    "us_counts": {2: 0, 3: 0, 4: 0},
    "them_counts": {2: 0, 3: 0, 4: 0},
}


# ── Vision + AI worker ───────────────────────────────────────────────────

def vision_worker(
    capture: ScreenCapture,
    mode_mgr: ModeManager,
    move_exec: MoveExecutor,
):
    """Runs on a background thread — grabs board region, detects, runs AI."""
    # Cached values — only recomputed when calibration changes
    cached_calib_pts = None
    local_matrix = None
    board_region = None      # (bx, by, bw, bh) in screen coords
    prev_board = None

    # Pink text throttled to once per second
    last_pink_check = 0.0
    has_pink_text = False

    while True:
        with _lock:
            if not _shared["running"]:
                break
            if not _shared["calibrated"] or _shared["calib_pts"] is None:
                time.sleep(0.1)
                continue
            calib_pts = _shared["calib_pts"]

        t0 = time.perf_counter()

        # ── Recompute region + matrix only when calibration changes ──────
        if cached_calib_pts is None or not np.array_equal(calib_pts, cached_calib_pts):
            cached_calib_pts = calib_pts
            pts_np = np.array(calib_pts, dtype=np.float32)
            x_min = max(0, int(pts_np[:, 0].min()))
            y_min = max(0, int(pts_np[:, 1].min()))
            x_max = int(pts_np[:, 0].max())
            y_max = int(pts_np[:, 1].max())
            pad_x = int((x_max - x_min) * 0.10)
            pad_y = int((y_max - y_min) * 0.10)
            bx = max(0, x_min - pad_x)
            by = max(0, y_min - pad_y)
            bw = x_max - x_min + 2 * pad_x
            bh = y_max - y_min + 2 * pad_y
            board_region = (bx, by, bw, bh)
            pts_shifted = pts_np.copy()
            pts_shifted[:, 0] -= bx
            pts_shifted[:, 1] -= by
            local_matrix = compute_transform_matrix(pts_shifted)

        # ── Capture ONLY the board region (2-5x faster than full screen) ─
        bx, by, bw, bh = board_region
        frame = capture.grab_region(bx, by, bw, bh)

        warped = warp_frame(frame, local_matrix)
        board = detect_board(warped, player_is_teal=mode_mgr._player_is_teal)

        dt_vision = time.perf_counter() - t0
        vision_fps = 1.0 / max(dt_vision, 1e-6)

        with _lock:
            last_click = _shared["last_click_time"]

        # ── Pink text check ("YOUR TURN") — tiny strip, once per second ──
        now = time.perf_counter()
        if now - last_pink_check > 1.0:
            pink_strip = capture.grab_region(0, 0, capture.screen_width, 160)
            pink_mask = cv2.inRange(pink_strip, np.array([120, 40, 200]), np.array([150, 70, 230]))
            has_pink_text = cv2.countNonZero(pink_mask) > 500
            last_pink_check = now

        # ── AI + threats ─────────────────────────────────────────────────
        result = mode_mgr.detect_turn_and_update(board, last_click, has_pink_text)

        with _lock:
            _shared["board"] = board
            _shared["best_col"] = result["best_col"]
            _shared["threats"] = result["threats"]
            _shared["our_turn"] = result["our_turn"]
            _shared["confidence"] = result["confidence"]
            _shared["us_counts"] = result.get("us_counts", {2:0, 3:0, 4:0})
            _shared["them_counts"] = result.get("them_counts", {2:0, 3:0, 4:0})
            _shared["ai_fps"] = mode_mgr.ai_fps
            _shared["vision_fps"] = vision_fps
            _shared["game_over"] = result["game_over"]
            _shared["game_result"] = result["game_result"]

        # ── Auto-play ────────────────────────────────────────────────────
        if mode_mgr.should_auto_play():
            col = result["best_col"]
            if col is not None and prev_board is not None and result["board_changed"]:
                move_exec.execute(col, mode_mgr.active_enabled)

        # ── Auto-restart ─────────────────────────────────────────────────
        if mode_mgr.should_auto_restart():
            move_exec.click_play_again()
            mode_mgr.reset_game()

        prev_board = board.copy()

        # Throttle to ~10 FPS
        elapsed = time.perf_counter() - t0
        sleep_time = max(0, (1.0 / 10.0) - elapsed)
        time.sleep(sleep_time)


# ── Keyboard & Mouse listeners ──────────────────────────────────────────

def make_key_listener(mode_mgr: ModeManager, renderer: Renderer):
    def on_press(key):
        if key == keyboard.Key.f6:
            new_mode = mode_mgr.toggle_interaction_mode()
            renderer.set_active(mode_mgr.active_enabled)
        elif key == keyboard.Key.f7:
            mode_mgr.toggle_auto_restart()
            renderer.set_auto_restart(mode_mgr.auto_restart)
    return keyboard.Listener(on_press=on_press)

def make_mouse_listener():
    def on_click(x, y, button, pressed):
        if pressed and button == mouse.Button.left:
            with _lock:
                _shared["last_click_time"] = time.time()
    return mouse.Listener(on_click=on_click)


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    capture = ScreenCapture()
    mode_mgr = ModeManager()
    move_exec = MoveExecutor()
    renderer = Renderer()

    # Try to load existing calibration
    calib_pts = load_calibration()
    worker_thread = None

    if calib_pts is not None:
        move_exec.set_calibration(calib_pts)
        _shared["calib_pts"] = calib_pts
        _shared["calibrated"] = True
        renderer.set_calibrated(True)

    worker_thread = threading.Thread(
        target=vision_worker,
        args=(capture, mode_mgr, move_exec),
        daemon=True,
    )
    worker_thread.start()

    # Listeners
    key_listener = make_key_listener(mode_mgr, renderer)
    key_listener.start()

    mouse_listener = make_mouse_listener()
    mouse_listener.start()

    # -- Main loop (Pygame)
    running = True
    while running:
        actions = renderer.handle_events()

        if actions["quit"]:
            running = False

        if actions["f6"]:
            mode_mgr.toggle_interaction_mode()
            renderer.set_active(mode_mgr.active_enabled)

        if actions["f7"]:
            mode_mgr.toggle_auto_restart()
            renderer.set_auto_restart(mode_mgr.auto_restart)

        if actions["toggle_active"]:
            mode_mgr.toggle_interaction_mode()
            renderer.set_active(mode_mgr.active_enabled)

        if actions["toggle_auto_restart"]:
            mode_mgr.toggle_auto_restart()
            renderer.set_auto_restart(mode_mgr.auto_restart)

        if actions["toggle_ai"]:
            new_ai = mode_mgr.toggle_ai_mode()
            renderer.set_ai_mode(new_ai)

        if actions["toggle_first"]:
            mode_mgr.set_player_first(not mode_mgr._player_is_first)
            renderer.set_player_first(mode_mgr._player_is_first)

        if actions["toggle_color"]:
            mode_mgr.set_player_color(not mode_mgr._player_is_teal)
            renderer.set_player_color(mode_mgr._player_is_teal)

        if actions["calibrate"]:
            # Reset calibration to force a re-scan
            with _lock:
                _shared["calibrated"] = False
            renderer.set_calibrated(False)
            renderer.lbl_status.text = "Calibrating… click 4 corners"

            # Run calibration (blocks — opens OpenCV window)
            calib_pts = run_calibration(capture)
            move_exec.set_calibration(calib_pts)
            renderer.set_calibrated(True)

            with _lock:
                _shared["calib_pts"] = calib_pts
                _shared["calibrated"] = True

            # (Re)start worker if not already running
            if worker_thread is None or not worker_thread.is_alive():
                worker_thread = threading.Thread(
                    target=vision_worker,
                    args=(capture, mode_mgr, move_exec),
                    daemon=True,
                )
                worker_thread.start()

        # Update renderer with latest shared state
        with _lock:
            is_calib = _shared["calibrated"]
            renderer.set_calibrated(is_calib)
            
            renderer.update_state(
                board=_shared["board"],
                best_col=_shared["best_col"],
                threats=_shared["threats"],
                our_turn=_shared["our_turn"],
                confidence=_shared["confidence"],
                us_counts=_shared["us_counts"],
                them_counts=_shared["them_counts"],
                ai_fps=_shared["ai_fps"],
                vision_fps=_shared["vision_fps"],
                game_over=_shared["game_over"],
                game_result=_shared["game_result"],
            )

        renderer.draw()

    # Shutdown
    with _lock:
        _shared["running"] = False

    key_listener.stop()
    mouse_listener.stop()
    capture.close()
    renderer.quit()


if __name__ == "__main__":
    main()
