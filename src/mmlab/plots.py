"""Shared plot style for all report figures (static PNGs on a white background).

Colors: a fixed categorical order, assigned by entity and never cycled.
Text uses ink colors, never series colors.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # render to files, no window
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua (CVD-safe in this order)
BLUE = SERIES[0]
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#999999"  # reference lines (diagonal, beta = 1, ...)


def style(ax) -> None:
    """Recessive axes: no top/right frame, light horizontal grid, grey tick labels."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(fig, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=11, color=INK)


__all__ = ["plt", "style", "title", "SERIES", "BLUE", "INK", "INK_SECONDARY", "GRID", "REFERENCE"]
