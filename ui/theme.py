"""
Neon futuristic theme constants for the Pygame UI.
"""

import pygame

# ── Window layout ────────────────────────────────────────────────────────
WINDOW_W = 1100
WINDOW_H = 720
BOARD_PANEL_W = 620
CONTROL_PANEL_W = WINDOW_W - BOARD_PANEL_W
PANEL_PADDING = 24

# ── Colors ───────────────────────────────────────────────────────────────
BG_DARK          = (8,   10,  28)
BG_PANEL         = (14,  18,  42)
GRID_NEON_BLUE   = (30,  120, 255)
GRID_LINE        = (20,  60,  140)

PLAYER_CYAN      = (60,  200, 160)   # teal pieces
PLAYER_CYAN_DIM  = (30,  110, 90)
OPPONENT_PINK    = (45,  65,  85)    # dark navy pieces
OPPONENT_PINK_DIM = (25,  35,  50)
EMPTY_CELL       = (20,  25,  50)

BEST_MOVE_GREEN  = (0,   255, 100)
DANGER_RED       = (255, 40,  40)
TRAP_PURPLE      = (180, 60,  255)

TEXT_WHITE        = (230, 235, 255)
TEXT_DIM          = (120, 130, 160)
TEXT_ACCENT       = (80,  200, 255)

BUTTON_NORMAL    = (30,  50,  100)
BUTTON_HOVER     = (50,  80,  160)
BUTTON_ACTIVE    = (0,   200, 180)
BUTTON_TEXT       = (220, 230, 255)

TOGGLE_ON        = (0,   220, 180)
TOGGLE_OFF       = (60,  70,  100)

CONFIDENCE_LOW   = (255, 80,  60)
CONFIDENCE_MED   = (255, 200, 40)
CONFIDENCE_HIGH  = (0,   255, 120)

GLOW_ALPHA       = 60

# ── Typography ───────────────────────────────────────────────────────────
FONT_FAMILY = None  # Will use system default; swap for a .ttf path if desired
FONT_SIZE_TITLE = 28
FONT_SIZE_LABEL = 18
FONT_SIZE_SMALL = 14
FONT_SIZE_BUTTON = 16
FONT_SIZE_BIG = 36

# ── Grid sizing ──────────────────────────────────────────────────────────
BOARD_ROWS = 6
BOARD_COLS = 7
CELL_SIZE = 72
CELL_RADIUS = 30
CELL_GAP = 4
BOARD_ORIGIN_X = PANEL_PADDING + 20
BOARD_ORIGIN_Y = 90

# ── Animation ────────────────────────────────────────────────────────────
PULSE_SPEED = 4.0       # Hz for overlay pulsing
GLOW_RADIUS = 6         # pixels of glow around cells
FLICKER_SPEED = 8.0     # Hz for trap flicker
