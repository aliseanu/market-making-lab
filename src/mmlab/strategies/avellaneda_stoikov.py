"""Avellaneda-Stoikov (2008) market maker.

    reservation price  r = fair_value - q * gamma * sigma^2 * tau
    total spread       s = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)
    bid = r - s/2,  ask = r + s/2

q      inventory (units)
gamma  risk aversion, 1 / (tick * unit)
sigma  volatility of the price, ticks per sqrt(second)
tau    risk horizon, seconds
k      how fast the fill rate decays with distance, 1 / tick:  rate = A * exp(-k * distance)

Differences from the paper (all deliberate):
- `tau` is constant (rolling horizon) instead of T - t: crypto never closes, and
  with T - t the inventory control would vanish towards the end of a run.
- The fair value may come from any model (mid, microprice, regression).
- Prices are rounded to whole ticks and inventory has a hard limit.
"""

from __future__ import annotations

import math

from mmlab.strategies.base import build_quote
from mmlab.types import MarketState, Quote


class AvellanedaStoikovStrategy:
    name = "avellaneda-stoikov"

    def __init__(self, gamma: float, sigma: float, k: float, tau: float,
                 size: float = 1.0, max_inventory: float = 20.0, half_spread: float | None = None):
        """`half_spread` overrides the formula (for experiments); the inventory shift stays."""
        if min(gamma, k, tau) <= 0 or sigma < 0:
            raise ValueError("gamma, k, tau must be > 0 and sigma >= 0")
        self.gamma, self.sigma, self.k, self.tau = gamma, sigma, k, tau
        self.size = size
        self.max_inventory = max_inventory
        # Price shift (ticks) per unit of inventory.
        self.risk_per_unit = gamma * sigma ** 2 * tau
        # log1p(z) = ln(1 + z), accurate for small z
        formula = 0.5 * (self.risk_per_unit + 2 / gamma * math.log1p(gamma / k))
        self.half_spread = formula if half_spread is None else half_spread

    def reservation_price(self, fair_value: float, inventory: float) -> float:
        return fair_value - inventory * self.risk_per_unit

    def quote(self, state: MarketState, inventory: float, fair_value: float) -> Quote:
        r = self.reservation_price(fair_value, inventory)
        return build_quote(r - self.half_spread, r + self.half_spread,
                           inventory, self.size, self.max_inventory)
