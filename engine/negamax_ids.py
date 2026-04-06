"""
Negamax + Iterative Deepening Search (IDS) on a compact bitboard.

Why this beats standard Minimax at depth 5:
  1. Bitboard win detection = 4 bit-ops vs nested Python loops (~100x faster eval)
  2. Iterative Deepening searches as deep as the time budget allows (depth 8-12 typical)
  3. Principal Variation move ordering + transposition table = aggressive pruning
  4. Score relative to current player (negamax symmetry = no separate max/min branches)

Bitboard layout  (7 columns × 7 rows including 1 sentinel row per column):
  Column c, row r  →  bit index  (c * 7 + r)
  r = 0 = BOTTOM of board,   r = 5 = TOP,   r = 6 = sentinel (always 0)
  
  Example (COLS=7, ROWS=6):
    col 0: bits  0- 6   col 1: bits  7-13   col 2: bits 14-20
    col 3: bits 21-27   col 4: bits 28-34   col 5: bits 35-41   col 6: bits 42-48
"""

import time
from typing import Optional, Tuple, Dict
import numpy as np

from engine.board import ROWS, COLS, PLAYER, OPPONENT, EMPTY

# ── Bitboard constants ────────────────────────────────────────────────────────
COL_STRIDE = ROWS + 1          # 7  (6 playable rows + 1 sentinel)
BOTTOM_MASK = sum(1 << (c * COL_STRIDE) for c in range(COLS))
BOARD_MASK  = sum(((1 << ROWS) - 1) << (c * COL_STRIDE) for c in range(COLS))

# Column order: center-out (better pruning by default)
_CENTER_ORDER = sorted(range(COLS), key=lambda c: abs(c - COLS // 2))

# Transposition table: key → (depth, score, flag)
# flag: 'exact' | 'lower' | 'upper'
_tt: Dict[int, Tuple[int, int, str]] = {}

# Default time budget (seconds)
DEFAULT_BUDGET = 0.45


# ── Bitboard helpers ──────────────────────────────────────────────────────────

def _top_mask(col: int) -> int:
    return 1 << ((ROWS - 1) + col * COL_STRIDE)

def _bottom_mask_col(col: int) -> int:
    return 1 << (col * COL_STRIDE)

def _col_mask(col: int) -> int:
    return ((1 << ROWS) - 1) << (col * COL_STRIDE)

def _connected4(pos: int) -> bool:
    """Return True if bitboard *pos* contains 4 pieces in a row."""
    # Horizontal  (stride = COL_STRIDE = 7)
    m = pos & (pos >> 7)
    if m & (m >> 14):
        return True
    # Vertical    (stride = 1)
    m = pos & (pos >> 1)
    if m & (m >> 2):
        return True
    # Diagonal \\  (stride = COL_STRIDE + 1 = 8)
    m = pos & (pos >> 8)
    if m & (m >> 16):
        return True
    # Diagonal /  (stride = COL_STRIDE - 1 = 6)
    m = pos & (pos >> 6)
    if m & (m >> 12):
        return True
    return False


# ── Position class ────────────────────────────────────────────────────────────

class Position:
    """Compact two-bitboard Connect-4 position (current player's view)."""

    __slots__ = ("current", "mask", "moves")

    def __init__(self, current: int = 0, mask: int = 0, moves: int = 0):
        self.current = current   # pieces belonging to the CURRENT player
        self.mask    = mask      # all pieces on the board
        self.moves   = moves     # total half-moves played

    # ── Structural queries ────────────────────────────────────────────────

    def can_play(self, col: int) -> bool:
        return (self.mask & _top_mask(col)) == 0

    def winning_move(self, col: int) -> bool:
        """True if placing in *col* wins for the current player."""
        pos = self.current | ((self.mask + _bottom_mask_col(col)) & _col_mask(col))
        return _connected4(pos)

    def is_full(self) -> bool:
        return (self.mask & BOARD_MASK) == BOARD_MASK

    def key(self) -> int:
        """Unique hash for transposition table."""
        return self.current + self.mask

    # ── Move execution ────────────────────────────────────────────────────

    def play(self, col: int) -> "Position":
        """Return new Position after placing in *col* (switches player perspective)."""
        new_mask = self.mask | ((self.mask + _bottom_mask_col(col)) & _col_mask(col))
        return Position(
            self.mask ^ new_mask,   # opponent's pieces become 'current'
            new_mask,
            self.moves + 1,
        )

    def valid_cols(self):
        return [c for c in range(COLS) if self.can_play(c)]

    # ── Move ordering ─────────────────────────────────────────────────────

    def ordered_moves(self, pv_col: Optional[int] = None):
        """Return valid columns sorted: PV move first, then center-out, wins boosted."""
        moves = self.valid_cols()
        def score(c):
            if c == pv_col:       return 200
            if self.winning_move(c): return 100
            return COLS // 2 - abs(c - COLS // 2)   # center preference
        return sorted(moves, key=score, reverse=True)

    # ── Heuristic evaluation (used at horizon) ────────────────────────────

    def _threat_mask(self, pos_bits: int) -> int:
        """Bitmask of cells where *pos_bits* player could win."""
        opp_bits = self.mask ^ pos_bits
        empty = BOARD_MASK & ~self.mask
        threats = 0
        # Horizontal
        for shift in (7, 14, 21):
            threats |= (pos_bits >> shift) & (pos_bits >> (shift * 2 // shift)) if shift else 0
        # Simple: just count winning cells for each valid column
        return threats  # simplified — see count_threats below

    def count_threats(self, piece_bits: int) -> int:
        """Count immediate winning moves for *piece_bits* player."""
        n = 0
        for c in range(COLS):
            if not self.can_play(c):
                continue
            pos = piece_bits | ((self.mask + _bottom_mask_col(c)) & _col_mask(c))
            if _connected4(pos):
                n += 1
        return n

    def evaluate(self) -> int:
        """Heuristic: positive = good for current player."""
        opp_bits = self.mask ^ self.current
        my_threats  = self.count_threats(self.current)
        opp_threats = self.count_threats(opp_bits)

        score = my_threats * 12 - opp_threats * 10

        # Center column control bonus
        col_center = COLS // 2
        for r in range(ROWS):
            bit = 1 << (r + col_center * COL_STRIDE)
            if self.current & bit:
                score += 3
            if opp_bits & bit:
                score -= 2

        # Adjacent-to-center columns
        for col_off in (1,):
            for c in (col_center - col_off, col_center + col_off):
                for r in range(ROWS):
                    bit = 1 << (r + c * COL_STRIDE)
                    if self.current & bit:
                        score += 1

        return score


# ── Negamax search ────────────────────────────────────────────────────────────

def _negamax(
    pos: Position,
    alpha: int,
    beta: int,
    depth: int,
    deadline: float,
    pv_col: Optional[int] = None,
) -> int:
    """
    Negamax with alpha-beta pruning and transposition table.
    Score is relative to the CURRENT player (positive = good for them).
    """
    # -- Time check (return heuristic immediately if over budget)
    if time.perf_counter() > deadline:
        return pos.evaluate()

    # -- Check for immediate wins
    for col in pos.valid_cols():
        if pos.winning_move(col):
            # Win in fewest moves = higher score
            return (ROWS * COLS - pos.moves + 1) // 2

    # -- Upper bound: even if we win on every remaining move
    max_score = (ROWS * COLS - pos.moves - 1) // 2
    if beta > max_score:
        beta = max_score
        if alpha >= beta:
            return alpha

    # -- Leaf node
    if depth <= 0 or pos.is_full():
        return pos.evaluate()

    # -- Transposition table lookup
    key = pos.key()
    entry = _tt.get(key)
    if entry is not None:
        e_depth, e_score, e_flag = entry
        if e_depth >= depth:
            if e_flag == "exact":
                return e_score
            elif e_flag == "lower":
                alpha = max(alpha, e_score)
            elif e_flag == "upper":
                beta = min(beta, e_score)
            if alpha >= beta:
                return e_score

    orig_alpha = alpha
    best = -10_000_000

    for col in pos.ordered_moves(pv_col):
        score = -_negamax(pos.play(col), -beta, -alpha, depth - 1, deadline)
        if score > best:
            best = score
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break   # beta cut-off

    # -- Store in transposition table
    if best <= orig_alpha:
        flag = "upper"
    elif best >= beta:
        flag = "lower"
    else:
        flag = "exact"
    _tt[key] = (depth, best, flag)

    return best


# ── Iterative Deepening Search (public API) ───────────────────────────────────

def get_best_move_ids(
    pos: Position,
    time_budget: float = DEFAULT_BUDGET,
) -> Tuple[int, int]:
    """
    Search to increasing depths until time budget is exhausted.
    Returns (best_col, score).  Score is relative to PLAYER whose turn it is.
    """
    deadline = time.perf_counter() + time_budget
    moves = pos.valid_cols()

    if not moves:
        return -1, 0

    # Instant win check
    for col in pos.ordered_moves():
        if pos.winning_move(col):
            return col, 1_000_000

    # Block opponent's sure win
    opp = Position(pos.mask ^ pos.current, pos.mask, pos.moves)
    for col in moves:
        if opp.winning_move(col):
            # Must block — play that column
            return col, -999_000

    best_col = moves[len(moves) // 2]  # default center
    best_score = -10_000_000
    ordered = pos.ordered_moves()

    for depth in range(1, ROWS * COLS + 1):
        if time.perf_counter() >= deadline:
            break

        depth_best_col = best_col
        depth_best_score = -10_000_000
        alpha = -10_000_000
        beta  =  10_000_000

        for col in ordered:
            if time.perf_counter() >= deadline:
                depth_best_col = best_col   # don't update on partial search
                print("[Deadline Breached] Depth: ", depth, "Best Col: ", best_col, "Best Score: ", best_score)
                break
            score = -_negamax(pos.play(col), -beta, -alpha, depth - 1, deadline, pv_col=None)
            if score > depth_best_score:
                depth_best_score = score
                depth_best_col = col
            alpha = max(alpha, score)
        else:
            # Full depth completed — commit result
            best_col = depth_best_col
            best_score = depth_best_score
            # Best-move-first ordering for next iteration (most important optimization)
            ordered = [best_col] + [c for c in ordered if c != best_col]

    return best_col, best_score


# ── Conversion from numpy board ───────────────────────────────────────────────

def numpy_board_to_position(board: np.ndarray) -> Position:
    """
    Convert a 6×7 numpy board (PLAYER=1, OPPONENT=2, EMPTY=0) to a
    bitboard Position from PLAYER's perspective.

    Numpy convention: board[0] = TOP row, board[5] = BOTTOM row.
    Bitboard convention: bit r in column c = row r from BOTTOM.
    """
    current = 0
    mask    = 0
    moves   = 0

    rows = board.shape[0]   # should be 6
    cols = min(board.shape[1], COLS)

    for c in range(cols):
        for numpy_r in range(rows):
            cell = board[numpy_r][c]
            if cell == EMPTY:
                continue
            # Flip row: numpy_r=0(top) → bitboard_r=5(top), numpy_r=5(bottom) → bitboard_r=0(bottom)
            bitboard_r = rows - 1 - numpy_r
            bit = 1 << (c * COL_STRIDE + bitboard_r)
            mask |= bit
            moves += 1
            if cell == PLAYER:
                current |= bit

    return Position(current, mask, moves)


def clear_cache() -> None:
    """Clear transposition table (call at start of each game)."""
    _tt.clear()
