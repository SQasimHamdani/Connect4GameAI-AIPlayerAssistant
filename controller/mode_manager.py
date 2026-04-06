"""
Mode manager: orchestrates passive / active modes, AI engine selection,
turn detection, game-over detection, and auto-restart.
"""

import time
import numpy as np
from typing import Optional, Tuple, Dict, Any

from engine.board import (
    ROWS, COLS, PLAYER, OPPONENT, EMPTY,
    valid_moves, check_winner,
)
from engine.minimax import get_best_move, clear_cache as _minimax_clear
from engine.heuristic import evaluate, calculate_win_probability_and_counts
from engine.threats import find_threats, critical_threats, _can_win_in_col
from engine.negamax_ids import (
    get_best_move_ids, numpy_board_to_position,
    clear_cache as _ids_clear,
)

# Heuristic: score each column, pick the best
from engine.board import drop_piece, undo_move, get_next_open_row

class ModeManager:
    """Central controller for the Connect 4 AI assistant."""

    # AI engine modes
    AI_HEURISTIC  = "heuristic"
    AI_MINIMAX    = "minimax"
    AI_NEGAMAX_IDS = "negamax_ids"    # Strongest: bitboard + iterative deepening

    # Interaction modes
    MODE_PASSIVE = "passive"
    MODE_ACTIVE = "active"

    def __init__(self):
        # ── State ──────────────────────────────────────────────────
        self.ai_mode: str = self.AI_NEGAMAX_IDS
        self.interaction_mode: str = self.MODE_PASSIVE
        self.active_enabled: bool = False  # toggled by F6 or UI button

        # ── Board tracking ─────────────────────────────────────────
        self._prev_board: Optional[np.ndarray] = None
        self._move_count: int = 0
        self._player_is_first: bool = True  # assume we go first
        self._first_detected: bool = False
        self._player_is_teal: bool = True   # True = teal/green = us, False = grey/navy = us

        # ── Latest results ─────────────────────────────────────────
        self.best_col: Optional[int] = None
        self.best_score: float = 0.0
        self.threats: list = []
        self.confidence: float = 0.0
        self.our_turn: bool = False

        # ── Game-over / auto-restart ───────────────────────────────
        self.game_over: bool = False
        self.game_result: str = ""  # "won", "lost", "draw", ""
        self.auto_restart: bool = False  # toggled by F7 or UI button
        self._game_over_time: float = 0.0  # timestamp when game ended
        self._restart_delay: float = 2.0   # seconds to wait before auto-restart click

        # ── Timing ─────────────────────────────────────────────────
        self._last_ai_time: float = 0.0
        self.ai_fps: float = 0.0

    def detect_turn_and_update(self, board: np.ndarray, last_click_time: float = 0.0, has_pink_text: bool = False) -> Dict[str, Any]:
        """
        Compare *board* to previous state, detect whose turn it is,
        run AI, detect game-over, and return a results dict.
        """
        board_changed = False
        total_pieces = int(np.count_nonzero(board))

        if self._prev_board is not None:
            diff = np.sum(board != self._prev_board)
            if diff > 0:
                board_changed = True
                self._move_count = total_pieces

        # ── Auto-detect who goes first ────────────────────────────
        if total_pieces == 0 and not self._first_detected:
            if has_pink_text:
                self._player_is_first = True
            else:
                self._player_is_first = False

        # When board goes from 0 pieces to 1 piece, confirm if WE dropped
        # it based on mouse click timing (override).
        if not self._first_detected and total_pieces == 1 and board_changed:
            time_since_click = time.time() - last_click_time
            if time_since_click < 2.5:
                # We clicked recently, so WE played Teal.
                self._player_is_first = True
            else:
                # We didn't click recently, so THEY played Teal.
                self._player_is_first = False
            self._first_detected = True

        # ── Detect new game (board cleared) ───────────────────────
        if self._prev_board is not None and board_changed:
            prev_pieces = int(np.count_nonzero(self._prev_board))
            if prev_pieces > 4 and total_pieces <= 1:
                # Board was reset — new game
                self.game_over = False
                self.game_result = ""
                self._first_detected = False
                self.best_col = None
                # clear_cache()
                _minimax_clear()
                _ids_clear()

        self._prev_board = board.copy()

        # ── Determine whose turn ──────────────────────────────────
        if self._player_is_first:
            self.our_turn = (total_pieces % 2 == 0)
        else:
            self.our_turn = (total_pieces % 2 == 1)

        # ── Game-over detection ───────────────────────────────────
        if not self.game_over:
            if check_winner(board, PLAYER):
                self.game_over = True
                self.game_result = "won"
                self._game_over_time = time.time()
            elif check_winner(board, OPPONENT):
                self.game_over = True
                self.game_result = "lost"
                self._game_over_time = time.time()
            elif len(valid_moves(board)) == 0 and total_pieces > 0:
                self.game_over = True
                self.game_result = "draw"
                self._game_over_time = time.time()

        # Only re-run AI when the board changes (saves CPU)
        if not self.game_over and (board_changed or self.best_col is None):
            self._run_ai(board)

        result: Dict[str, Any] = {
            "board_changed": board_changed,
            "our_turn": self.our_turn,
            "best_col": self.best_col,
            "best_score": self.best_score,
            "threats": self.threats,
            "confidence": self.confidence,
            "us_counts": getattr(self, "us_counts", {2:0, 3:0, 4:0}),
            "them_counts": getattr(self, "them_counts", {2:0, 3:0, 4:0}),
            "game_over": self.game_over,
            "game_result": self.game_result,
        }
        return result

    # ── AI engine ────────────────────────────────────────────────────

    def _run_ai(self, board: np.ndarray) -> None:
        moves = valid_moves(board)
        if not moves:
            self.best_col = None
            self.confidence = 0.0
            return

        t0 = time.perf_counter()

        # ── Priority 1: Take an immediate win ─────────────────────────────
        for col in moves:
            if _can_win_in_col(board, col, PLAYER):
                self.best_col = col
                self.best_score = 1_000_000
                dt = time.perf_counter() - t0
                self.ai_fps = 1.0 / max(dt, 1e-6)
                self.threats = find_threats(board)
                prob, us_counts, them_counts = calculate_win_probability_and_counts(board, PLAYER)
                self.confidence = prob
                self.us_counts = us_counts
                self.them_counts = them_counts
                return

        # ── Priority 2: Block opponent's immediate win ────────────────────
        for col in moves:
            if _can_win_in_col(board, col, OPPONENT):
                self.best_col = col
                self.best_score = -999_999
                dt = time.perf_counter() - t0
                self.ai_fps = 1.0 / max(dt, 1e-6)
                self.threats = find_threats(board)
                prob, us_counts, them_counts = calculate_win_probability_and_counts(board, PLAYER)
                self.confidence = prob
                self.us_counts = us_counts
                self.them_counts = them_counts
                return

        # ── Priority 3: Full AI search ────────────────────────────────────────
        if self.ai_mode == self.AI_NEGAMAX_IDS:
            print("3. Using Negamax IDS")
            # Strongest: bitboard negamax with iterative deepening (0.45s budget)
            pos = numpy_board_to_position(board)
            col, score = get_best_move_ids(pos, time_budget=0.45)
            self.best_col = col if col >= 0 else moves[len(moves)//2]
            self.best_score = score
        elif self.ai_mode == self.AI_MINIMAX:
            print("3. Using Minimax")
            col, score = get_best_move(board, depth=6)
            self.best_col = col
            self.best_score = score
        else:
            print("3. Using Heuristic")
            best_s = -float("inf")
            best_c = moves[0]
            for c in moves:
                row = get_next_open_row(board, c)
                if row is None:
                    continue
                board[row][c] = PLAYER
                s = evaluate(board, PLAYER)
                board[row][c] = EMPTY
                if s > best_s:
                    best_s = s
                    best_c = c
            self.best_col = best_c
            self.best_score = best_s

        dt = time.perf_counter() - t0
        self.ai_fps = 1.0 / max(dt, 1e-1)
        self._last_ai_time = dt

        # Threat detection
        self.threats = find_threats(board)

        # Win probability + formation counts (already imported at module level)
        prob, us_counts, them_counts = calculate_win_probability_and_counts(board, PLAYER)
        self.confidence = prob
        self.us_counts = us_counts
        self.them_counts = them_counts

    # ── Mode toggles ─────────────────────────────────────────────────

    def toggle_interaction_mode(self) -> str:
        if self.interaction_mode == self.MODE_PASSIVE:
            self.interaction_mode = self.MODE_ACTIVE
            self.active_enabled = True
        else:
            self.interaction_mode = self.MODE_PASSIVE
            self.active_enabled = False
        return self.interaction_mode

    def toggle_ai_mode(self) -> str:
        """Cycle: Negamax IDS → Minimax → Heuristic → Negamax IDS"""
        if self.ai_mode == self.AI_NEGAMAX_IDS:
            self.ai_mode = self.AI_MINIMAX
            _minimax_clear()
        elif self.ai_mode == self.AI_MINIMAX:
            self.ai_mode = self.AI_HEURISTIC
        else:
            self.ai_mode = self.AI_NEGAMAX_IDS
            _ids_clear()
        return self.ai_mode

    def _clear_all_caches(self):
        _minimax_clear()
        _ids_clear()

    def toggle_auto_restart(self) -> bool:
        self.auto_restart = not self.auto_restart
        return self.auto_restart

    def set_player_first(self, first: bool) -> None:
        self._player_is_first = first
        self._first_detected = True  # manual override

    def set_player_color(self, is_teal: bool) -> None:
        """Manually set which color is ours: True=Teal/Green, False=Grey/Navy."""
        self._player_is_teal = is_teal

    def should_auto_play(self) -> bool:
        return (self.active_enabled and self.our_turn
                and self.best_col is not None and not self.game_over)

    def should_auto_restart(self) -> bool:
        """True if game is over, auto-restart is on, active mode is on, and delay passed."""
        if not self.active_enabled or not self.auto_restart or not self.game_over:
            return False
        return (time.time() - self._game_over_time) >= self._restart_delay

    def reset_game(self) -> None:
        """Reset state for a new game."""
        self.game_over = False
        self.game_result = ""
        self.best_col = None
        self._prev_board = None
        self._first_detected = False
        _minimax_clear()
        _ids_clear()
