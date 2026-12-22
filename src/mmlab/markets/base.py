"""Market interface."""

from __future__ import annotations

from typing import Protocol

from mmlab.types import Fill, MarketState, Quote


class Market(Protocol):
    name: str

    def reset(self, seed: int, n_steps: int) -> None:
        """Start a new run. The same seed must give the same price path."""

    def state(self) -> MarketState:
        """The visible book right now."""

    def step(self, quote: Quote) -> list[Fill]:
        """Expose `quote` for one time step, return our fills, then move the price."""
