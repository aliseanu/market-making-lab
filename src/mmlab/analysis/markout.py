"""Markout: what is a fill worth h steps later?

    markout(h) = sign * (mid(t + h) - fill price),   sign = +1 bought, -1 sold

h = 0 is the spread we seem to earn at the moment of the fill. If the markout
falls with h, the price tends to move against us after we trade: adverse selection.
"""

from __future__ import annotations

import numpy as np

from mmlab.engine.simulator import RunResult


def mean_markouts(result: RunResult, max_steps: int) -> np.ndarray:
    """Average markout per fill for h = 0 .. max_steps.

    Fills too close to the end are left out for ALL h, so every point of the
    curve is an average over the same fills.
    """
    dt = result.t[1] - result.t[0]
    i = np.array([round(f.t / dt) for f in result.fills], dtype=int)
    sign = np.array([f.sign for f in result.fills], dtype=float)
    price = np.array([f.price for f in result.fills], dtype=float)
    keep = i + max_steps < result.mid.size
    if not keep.any():
        return np.full(max_steps + 1, np.nan)
    i, sign, price = i[keep], sign[keep], price[keep]
    return np.array([np.mean(sign * (result.mid[i + h] - price)) for h in range(max_steps + 1)])
