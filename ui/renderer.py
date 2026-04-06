"""
Main Pygame renderer: left panel (board + overlays), right panel (controls).
Runs at 60 FPS on the main thread.
"""

import math
import time
import pygame
import numpy as np
from typing import Optional, List, Dict, Any

from engine.board import ROWS, COLS, PLAYER, OPPONENT, EMPTY
from ui.theme import (
    WINDOW_W, WINDOW_H, BOARD_PANEL_W, CONTROL_PANEL_W, PANEL_PADDING,
    BG_DARK, BG_PANEL, GRID_NEON_BLUE, GRID_LINE,
    PLAYER_CYAN, PLAYER_CYAN_DIM, OPPONENT_PINK, OPPONENT_PINK_DIM, EMPTY_CELL,
    BEST_MOVE_GREEN, DANGER_RED, TRAP_PURPLE,
    TEXT_WHITE, TEXT_DIM, TEXT_ACCENT,
    FONT_SIZE_TITLE, FONT_SIZE_LABEL, FONT_SIZE_SMALL, FONT_SIZE_BUTTON,
    FONT_SIZE_BIG,
    CELL_SIZE, CELL_RADIUS, CELL_GAP,
    BOARD_ORIGIN_X, BOARD_ORIGIN_Y,
    PULSE_SPEED, GLOW_RADIUS, FLICKER_SPEED, GLOW_ALPHA,
)
from ui.widgets import NeonButton, ToggleSwitch, Label, ConfidenceBar, FPSCounter


class Renderer:
    """Neon-futuristic dashboard for the Connect4 AI assistant."""

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("Connect 4 - Vision AI Assistant")
        self.clock = pygame.time.Clock()

        # Fonts
        self.font_title = pygame.font.SysFont("consolas", FONT_SIZE_TITLE, bold=True)
        self.font_label = pygame.font.SysFont("consolas", FONT_SIZE_LABEL)
        self.font_small = pygame.font.SysFont("consolas", FONT_SIZE_SMALL)
        self.font_button = pygame.font.SysFont("consolas", FONT_SIZE_BUTTON)
        self.font_big = pygame.font.SysFont("consolas", FONT_SIZE_BIG, bold=True)

        # -- Right-panel X base
        rx = BOARD_PANEL_W + PANEL_PADDING
        ry = PANEL_PADDING

        # -- Widgets
        self.btn_calibrate = NeonButton(rx, ry + 50, 200, 36, "Calibrate Board")
        self.btn_ai_mode = NeonButton(rx, ry + 100, 200, 36, "AI: Negamax IDS")
        self.toggle_active = ToggleSwitch(rx, ry + 150, 60, 28, "ACTIVE", "PASSIVE")
        self.toggle_auto_restart = ToggleSwitch(rx, ry + 210, 60, 28, "ON", "OFF")
        self.btn_player_first = NeonButton(rx, ry + 260, 200, 36, "We Go First")
        self.btn_player_color = NeonButton(rx, ry + 308, 200, 36, "Our Color: Teal")
        self.confidence_bar = ConfidenceBar(rx, ry + 368, 220, 18)
        self.fps_counter = FPSCounter(rx, ry + 450)

        self.lbl_best_move = Label(rx, ry + 356, "", TEXT_ACCENT)
        self.lbl_turn = Label(rx, ry + 520, "", TEXT_WHITE)
        self.lbl_game_result = Label(rx, ry + 550, "", BEST_MOVE_GREEN)
        self.lbl_threats = Label(rx, ry + 585, "", DANGER_RED)
        self.lbl_status = Label(rx, ry + 630, "Waiting for calibration...", TEXT_DIM)

        # State mirrors
        self._board: Optional[np.ndarray] = None
        self._best_col: Optional[int] = None
        self._threats: List[Dict[str, Any]] = []
        self._our_turn = False
        self._ai_mode = "negamax_ids"
        self._player_first = True
        self._player_is_teal = True  # True = teal, False = grey/navy
        self._active = False
        self._calibrated = False
        self._game_over = False
        self._game_result = ""
        self._auto_restart = False

        # Animation counter
        self._tick = 0.0

    # -- Public setters

    def update_state(
        self,
        board: Optional[np.ndarray],
        best_col: Optional[int],
        threats: list,
        our_turn: bool,
        confidence: float,
        ai_fps: float,
        vision_fps: float,
        game_over: bool = False,
        game_result: str = "",
        us_counts: dict = {2:0, 3:0},
        them_counts: dict = {2:0, 3:0},
    ):
        self._board = board
        self._best_col = best_col
        self._threats = threats
        self._our_turn = our_turn
        self.confidence_bar.value = confidence
        self.confidence_bar.us_counts = us_counts
        self.confidence_bar.them_counts = them_counts
        self.fps_counter.ai_fps = ai_fps
        self.fps_counter.vision_fps = vision_fps
        self._game_over = game_over
        self._game_result = game_result

    def set_calibrated(self, flag: bool):
        self._calibrated = flag
        if flag:
            self.lbl_status.text = "Board calibrated OK"
            self.lbl_status.color = BEST_MOVE_GREEN
        else:
            self.lbl_status.text = "Waiting for calibration..."
            self.lbl_status.color = TEXT_DIM

    # -- Drawing

    def draw(self):
        self._tick = time.time()
        self.screen.fill(BG_DARK)
        self._draw_left_panel()
        self._draw_right_panel()
        pygame.display.flip()
        self.clock.tick(30)
        self.fps_counter.ui_fps = self.clock.get_fps()

    def _draw_left_panel(self):
        panel = pygame.Rect(0, 0, BOARD_PANEL_W, WINDOW_H)
        pygame.draw.rect(self.screen, BG_PANEL, panel)

        title = self.font_title.render("Board View", True, TEXT_ACCENT)
        self.screen.blit(title, (PANEL_PADDING, 20))

        if self._board is None:
            msg = self.font_label.render("No board detected", True, TEXT_DIM)
            self.screen.blit(msg, (PANEL_PADDING, WINDOW_H // 2))
            return

        self._draw_board()
        self._draw_overlays()

    def _draw_board(self):
        board = self._board
        if board is None:
            return
        for r in range(ROWS):
            for c in range(COLS):
                cx = BOARD_ORIGIN_X + c * (CELL_SIZE + CELL_GAP) + CELL_SIZE // 2
                cy = BOARD_ORIGIN_Y + r * (CELL_SIZE + CELL_GAP) + CELL_SIZE // 2

                pygame.draw.circle(self.screen, EMPTY_CELL, (cx, cy), CELL_RADIUS)

                val = board[r][c]
                if val == PLAYER:
                    glow = pygame.Surface((CELL_RADIUS * 3, CELL_RADIUS * 3), pygame.SRCALPHA)
                    pygame.draw.circle(
                        glow, (*PLAYER_CYAN_DIM, GLOW_ALPHA),
                        (CELL_RADIUS * 3 // 2, CELL_RADIUS * 3 // 2),
                        CELL_RADIUS + GLOW_RADIUS,
                    )
                    self.screen.blit(
                        glow,
                        (cx - CELL_RADIUS * 3 // 2, cy - CELL_RADIUS * 3 // 2),
                    )
                    pygame.draw.circle(self.screen, PLAYER_CYAN, (cx, cy), CELL_RADIUS - 2)
                elif val == OPPONENT:
                    glow = pygame.Surface((CELL_RADIUS * 3, CELL_RADIUS * 3), pygame.SRCALPHA)
                    pygame.draw.circle(
                        glow, (*OPPONENT_PINK_DIM, GLOW_ALPHA),
                        (CELL_RADIUS * 3 // 2, CELL_RADIUS * 3 // 2),
                        CELL_RADIUS + GLOW_RADIUS,
                    )
                    self.screen.blit(
                        glow,
                        (cx - CELL_RADIUS * 3 // 2, cy - CELL_RADIUS * 3 // 2),
                    )
                    pygame.draw.circle(self.screen, OPPONENT_PINK, (cx, cy), CELL_RADIUS - 2)

                pygame.draw.circle(self.screen, GRID_LINE, (cx, cy), CELL_RADIUS, 2)

        for c in range(COLS):
            cx = BOARD_ORIGIN_X + c * (CELL_SIZE + CELL_GAP) + CELL_SIZE // 2
            num = self.font_small.render(str(c), True, TEXT_DIM)
            self.screen.blit(num, (cx - num.get_width() // 2, BOARD_ORIGIN_Y - 22))

    def _draw_overlays(self):
        if self._board is None:
            return

        # Best move -- green pulsing ring
        if self._best_col is not None and not self._game_over:
            pulse = (math.sin(self._tick * PULSE_SPEED * 2 * math.pi) + 1) / 2
            alpha = int(80 + 175 * pulse)
            c = self._best_col
            for r in range(ROWS - 1, -1, -1):
                if self._board[r][c] == EMPTY:
                    cx = BOARD_ORIGIN_X + c * (CELL_SIZE + CELL_GAP) + CELL_SIZE // 2
                    cy = BOARD_ORIGIN_Y + r * (CELL_SIZE + CELL_GAP) + CELL_SIZE // 2
                    glow = pygame.Surface((CELL_SIZE + 16, CELL_SIZE + 16), pygame.SRCALPHA)
                    pygame.draw.circle(
                        glow, (*BEST_MOVE_GREEN, alpha),
                        (CELL_SIZE // 2 + 8, CELL_SIZE // 2 + 8),
                        CELL_RADIUS + 4, 4,
                    )
                    self.screen.blit(glow, (cx - CELL_SIZE // 2 - 8, cy - CELL_SIZE // 2 - 8))
                    break

        # Threat overlays
        for t in self._threats:
            col = t.get("col")
            row = t.get("row")
            ttype = t.get("type", "")
            if col is None or row is None:
                continue

            cx = BOARD_ORIGIN_X + col * (CELL_SIZE + CELL_GAP) + CELL_SIZE // 2
            cy = BOARD_ORIGIN_Y + row * (CELL_SIZE + CELL_GAP) + CELL_SIZE // 2

            if ttype == "must_block":
                glow = pygame.Surface((CELL_SIZE + 16, CELL_SIZE + 16), pygame.SRCALPHA)
                pygame.draw.circle(
                    glow, (*DANGER_RED, 120),
                    (CELL_SIZE // 2 + 8, CELL_SIZE // 2 + 8),
                    CELL_RADIUS + 6, 4,
                )
                self.screen.blit(glow, (cx - CELL_SIZE // 2 - 8, cy - CELL_SIZE // 2 - 8))
            elif ttype in ("fork", "two_step_trap"):
                flicker_on = (math.sin(self._tick * FLICKER_SPEED * 2 * math.pi) > 0)
                if flicker_on:
                    glow = pygame.Surface((CELL_SIZE + 16, CELL_SIZE + 16), pygame.SRCALPHA)
                    pygame.draw.circle(
                        glow, (*TRAP_PURPLE, 100),
                        (CELL_SIZE // 2 + 8, CELL_SIZE // 2 + 8),
                        CELL_RADIUS + 4, 3,
                    )
                    self.screen.blit(glow, (cx - CELL_SIZE // 2 - 8, cy - CELL_SIZE // 2 - 8))

    def _draw_right_panel(self):
        pygame.draw.line(
            self.screen, GRID_NEON_BLUE,
            (BOARD_PANEL_W, 0), (BOARD_PANEL_W, WINDOW_H), 2,
        )

        rx = BOARD_PANEL_W + PANEL_PADDING

        title = self.font_title.render("Controls", True, TEXT_ACCENT)
        self.screen.blit(title, (rx, PANEL_PADDING))

        # Buttons
        self.btn_calibrate.draw(self.screen, self.font_button)

        display_mode = self._ai_mode.replace('_', ' ').title()
        if "Ids" in display_mode:
            display_mode = display_mode.replace("Ids", "IDS")
            
        self.btn_ai_mode.label = f"AI: {display_mode}"
        self.btn_ai_mode.draw(self.screen, self.font_button)

        # Active toggle
        self.toggle_active.state = self._active
        self.toggle_active.draw(self.screen, self.font_label)

        # Auto-restart toggle
        lbl_ar = self.font_small.render("Auto-Restart (F7):", True, TEXT_DIM)
        self.screen.blit(lbl_ar, (rx, self.toggle_auto_restart.rect.y - 16))
        self.toggle_auto_restart.state = self._auto_restart
        self.toggle_auto_restart.draw(self.screen, self.font_label)

        # Player first button
        self.btn_player_first.label = "We Go First" if self._player_first else "They Go First"
        self.btn_player_first.set_active(self._player_first)
        self.btn_player_first.draw(self.screen, self.font_button)

        # Our color button
        self.btn_player_color.label = "Our Color: Teal" if self._player_is_teal else "Our Color: Grey"
        self.btn_player_color.set_active(self._player_is_teal)
        self.btn_player_color.draw(self.screen, self.font_button)

        # Best move label
        if self._game_over:
            self.lbl_best_move.text = ""
        elif self._best_col is not None:
            self.lbl_best_move.text = f"Best move -> Column {self._best_col}"
        else:
            self.lbl_best_move.text = "No move available"
        self.lbl_best_move.draw(self.screen, self.font_label)

        # Confidence
        conf_lbl = self.font_small.render("Confidence:", True, TEXT_DIM)
        self.screen.blit(conf_lbl, (rx, self.confidence_bar.rect.y - 20))
        self.confidence_bar.draw(self.screen, self.font_small)

        # FPS
        fps_lbl = self.font_small.render("Performance:", True, TEXT_DIM)
        self.screen.blit(fps_lbl, (rx, self.fps_counter.y - 20))
        self.fps_counter.draw(self.screen, self.font_small)

        # Turn indicator / Game result
        if self._game_over:
            self.lbl_turn.text = ""
            if self._game_result == "won":
                self.lbl_game_result.text = "* WE WON! *"
                self.lbl_game_result.color = BEST_MOVE_GREEN
            elif self._game_result == "lost":
                self.lbl_game_result.text = "X WE LOST"
                self.lbl_game_result.color = DANGER_RED
            elif self._game_result == "draw":
                self.lbl_game_result.text = "= DRAW"
                self.lbl_game_result.color = TEXT_WHITE
        else:
            self.lbl_game_result.text = ""
            if self._our_turn:
                self.lbl_turn.text = "> YOUR TURN"
                self.lbl_turn.color = BEST_MOVE_GREEN
            else:
                self.lbl_turn.text = "  Opponent's turn"
                self.lbl_turn.color = TEXT_DIM
        self.lbl_turn.draw(self.screen, self.font_label)
        self.lbl_game_result.draw(self.screen, self.font_big)

        # Threat summary
        critical = [t for t in self._threats if t.get("urgency") == 0]
        if critical:
            types = set(t["type"] for t in critical)
            self.lbl_threats.text = f"! {', '.join(types)}"
        else:
            self.lbl_threats.text = ""
        self.lbl_threats.draw(self.screen, self.font_small)

        # Status
        self.lbl_status.draw(self.screen, self.font_small)

        # Toggle key hints
        hint = self.font_small.render("F6 = Active | F7 = Auto-Restart", True, TEXT_DIM)
        self.screen.blit(hint, (rx, WINDOW_H - 40))

    # -- Event handling

    def handle_events(self) -> dict:
        """Process Pygame events and return a dict of actions taken this frame."""
        actions = {
            "quit": False,
            "calibrate": False,
            "toggle_ai": False,
            "toggle_active": False,
            "toggle_first": False,
            "toggle_color": False,
            "toggle_auto_restart": False,
            "f6": False,
            "f7": False,
        }

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                actions["quit"] = True

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_F6:
                    actions["f6"] = True
                elif event.key == pygame.K_F7:
                    actions["f7"] = True
                elif event.key == pygame.K_ESCAPE:
                    actions["quit"] = True

            if self.btn_calibrate.handle_event(event):
                actions["calibrate"] = True
            if self.btn_ai_mode.handle_event(event):
                actions["toggle_ai"] = True
            if self.toggle_active.handle_event(event):
                actions["toggle_active"] = True
            if self.toggle_auto_restart.handle_event(event):
                actions["toggle_auto_restart"] = True
            if self.btn_player_first.handle_event(event):
                actions["toggle_first"] = True
            if self.btn_player_color.handle_event(event):
                actions["toggle_color"] = True

        return actions

    def set_ai_mode(self, mode: str):
        print("AI Set to ", mode)
        self._ai_mode = mode

    def set_active(self, active: bool):
        self._active = active

    def set_player_first(self, first: bool):
        self._player_first = first

    def set_player_color(self, is_teal: bool):
        self._player_is_teal = is_teal

    def set_auto_restart(self, flag: bool):
        self._auto_restart = flag

    def quit(self):
        pygame.quit()
