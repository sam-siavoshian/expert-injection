"""Connect Four on a small board with an exact solver.

The board is W columns by H rows.  We solve the whole game by memoised negamax,
so for every reachable position we know the exact game-theoretic score of every
legal move.  That gives ground truth for every experiment.

Score convention (for the player to move):
    win at total ply n   -> +(SCORE_BASE - n)   (faster win = larger)
    draw                 -> 0
    loss at total ply n  -> -(SCORE_BASE - n)   (slower loss = larger)
"""
from __future__ import annotations

import sys
import numpy as np

W, H = 5, 4
N_CELLS = W * H
SCORE_BASE = 50
H1 = H + 1

BOTTOM = [1 << (c * H1) for c in range(W)]
TOP = [1 << (c * H1 + H - 1) for c in range(W)]
COLMASK = [((1 << H) - 1) << (c * H1) for c in range(W)]


def has_four(b: int) -> bool:
    # vertical
    m = b & (b >> 1)
    if m & (m >> 2):
        return True
    # horizontal
    m = b & (b >> H1)
    if m & (m >> (2 * H1)):
        return True
    # diagonal /
    m = b & (b >> (H1 + 1))
    if m & (m >> (2 * (H1 + 1))):
        return True
    # diagonal \
    m = b & (b >> (H1 - 1))
    if m & (m >> (2 * (H1 - 1))):
        return True
    return False


def legal_moves(mask: int):
    return [c for c in range(W) if not (mask & TOP[c])]


def play(pos: int, mask: int, c: int):
    """pos = stones of the player to move.  Returns (new_pos, new_mask, won).

    new_pos is the stones of the next player to move (the opponent of the mover).
    """
    new_mask = mask | (mask + BOTTOM[c])
    mover = pos | (new_mask ^ mask)
    won = has_four(mover)
    return mover ^ new_mask, new_mask, won


def nstones(mask: int) -> int:
    return bin(mask).count("1")


class Solver:
    def __init__(self):
        self.table: dict[tuple[int, int], int] = {}
        sys.setrecursionlimit(10000)

    def solve(self, pos: int, mask: int) -> int:
        key = (pos, mask)
        t = self.table.get(key)
        if t is not None:
            return t
        n = nstones(mask)
        if n == N_CELLS:
            self.table[key] = 0
            return 0
        best = -10**9
        for c in range(W):
            if mask & TOP[c]:
                continue
            npos, nmask, won = play(pos, mask, c)
            if won:
                s = SCORE_BASE - (n + 1)
            else:
                s = -self.solve(npos, nmask)
            if s > best:
                best = s
        self.table[key] = best
        return best

    def move_scores(self, pos: int, mask: int) -> np.ndarray:
        """Exact score of each column for the player to move; illegal = -999."""
        n = nstones(mask)
        out = np.full(W, -999, dtype=np.int16)
        for c in range(W):
            if mask & TOP[c]:
                continue
            npos, nmask, won = play(pos, mask, c)
            if won:
                out[c] = SCORE_BASE - (n + 1)
            else:
                out[c] = -self.solve(npos, nmask)
        return out


def to_planes(pos: int, mask: int) -> np.ndarray:
    """2 x H x W float array: plane 0 = player to move, plane 1 = opponent.
    Row 0 is the bottom row."""
    x = np.zeros((2, H, W), dtype=np.float32)
    opp = pos ^ mask
    for c in range(W):
        for r in range(H):
            bit = 1 << (c * H1 + r)
            if pos & bit:
                x[0, r, c] = 1.0
            elif opp & bit:
                x[1, r, c] = 1.0
    return x


def to_text(pos: int, mask: int) -> str:
    """Text rendering, top row first.  X = player to move, O = opponent."""
    opp = pos ^ mask
    rows = []
    for r in range(H - 1, -1, -1):
        row = []
        for c in range(W):
            bit = 1 << (c * H1 + r)
            row.append("X" if pos & bit else ("O" if opp & bit else "."))
        rows.append(" ".join(row))
    return "\n".join(rows)


def immediate_win_exists(pos: int, mask: int) -> bool:
    for c in legal_moves(mask):
        _, _, won = play(pos, mask, c)
        if won:
            return True
    return False
