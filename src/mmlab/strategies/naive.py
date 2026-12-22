"""Naive market maker: a fixed half spread around the fair value."""

from __future__ import annotations

from mmlab.strategies.base import build_quote
from mmlab.types import MarketState, Quote


class NaiveStrategy:
    """Ignores its inventory, except for the hard limit."""

    name = "naive"

    def __init__(self, half_spread: float, size: float = 1.0, max_inventory: float = 20.0):
        if half_spread < 0:
            raise ValueError("half_spread must be >= 0")
        self.half_spread = half_spread
        self.size = size
        self.max_inventory = max_inventory

    def quote(self, state: MarketState, inventory: float, fair_value: float) -> Quote:
        return build_quote(fair_value - self.half_spread, fair_value + self.half_spread,
                           inventory, self.size, self.max_inventory)
