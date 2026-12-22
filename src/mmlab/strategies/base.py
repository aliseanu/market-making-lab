"""Strategy interface and the two rules every strategy shares."""

from __future__ import annotations

import math
from typing import Protocol

from mmlab.types import MarketState, Quote

EPS = 1e-9  # keeps e.g. 101.00000000001 from being rounded up to 102


class Strategy(Protocol):
    name: str

    def quote(self, state: MarketState, inventory: float, fair_value: float) -> Quote: ...


def build_quote(bid: float, ask: float, inventory: float, size: float, max_inventory: float) -> Quote:
    """Turn ideal (real-valued) prices into a valid quote.

    1. Round AWAY from the fair value (bid down, ask up), so rounding never
       gives up part of the margin the strategy asked for.
    2. Stop quoting a side whose fill would push |inventory| above the limit.
    """
    can_buy = inventory + size <= max_inventory
    can_sell = inventory - size >= -max_inventory
    return Quote(
        bid=math.floor(bid + EPS) if can_buy else None,
        ask=math.ceil(ask - EPS) if can_sell else None,
        size=size,
    )
