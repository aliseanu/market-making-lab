"""Small immutable objects passed between market, strategy, simulator and ledger.

NamedTuples: immutable like frozen dataclasses, but faster to create, which matters
because every simulated second creates several of them.

Units everywhere in the simulation: prices in ticks, time in seconds, sizes in
units of the asset. PnL is therefore in "ticks x units".
"""

from __future__ import annotations

from typing import Literal, NamedTuple


class MarketState(NamedTuple):
    """What a trader can see: the top of the book. No hidden variables in here."""

    t: float
    best_bid: int
    best_ask: int
    bid_size: float
    ask_size: float

    @property
    def mid(self) -> float:
        return (self.best_bid + self.best_ask) / 2


class Quote(NamedTuple):
    """Our two limit orders. None = do not quote this side."""

    bid: int | None
    ask: int | None
    size: float = 1.0


class Fill(NamedTuple):
    """One execution, seen from OUR side: "buy" = our bid was hit."""

    t: float
    side: Literal["buy", "sell"]
    price: float
    size: float

    @property
    def sign(self) -> int:
        return 1 if self.side == "buy" else -1
