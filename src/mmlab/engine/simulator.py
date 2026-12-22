"""The simulation loop: connects market, fair-value model, strategy and ledger.

Order of events in every step (this order rules out look-ahead):
  1. observe the book at time t
  2. compute the fair value and the quote from it
  3. the market fills the quote (or not) at the prices of time t
  4. the price moves to t + dt and the inventory is marked to the new mid
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mmlab.engine.ledger import Ledger
from mmlab.fairvalue.models import FairValueModel, fair_value
from mmlab.markets.base import Market
from mmlab.strategies.base import Strategy
from mmlab.types import Fill, MarketState, Quote


@dataclass(frozen=True)
class RunResult:
    """Time series have n_steps + 1 entries (start value included)."""

    t: np.ndarray
    mid: np.ndarray
    inventory: np.ndarray
    equity: np.ndarray
    fills: list[Fill]
    spread_pnl: float
    inventory_pnl: float
    fees: float
    mean_width: float  # average ask - bid of our quotes while both sides were quoted

    @property
    def pnl(self) -> float:
        return float(self.equity[-1])


def make_post_only(quote: Quote, state: MarketState) -> Quote:
    """A market maker must not take liquidity: keep our bid below the best ask and vice versa."""
    bid = None if quote.bid is None else min(quote.bid, state.best_ask - 1)
    ask = None if quote.ask is None else max(quote.ask, state.best_bid + 1)
    return Quote(bid=bid, ask=ask, size=quote.size)


def run_simulation(market: Market, strategy: Strategy, fv_model: FairValueModel,
                   n_steps: int, seed: int, fee_per_unit: float = 0.0) -> RunResult:
    market.reset(seed, n_steps)
    state = market.state()
    ledger = Ledger(initial_mid=state.mid, fee_per_unit=fee_per_unit)

    t, mid = np.empty(n_steps + 1), np.empty(n_steps + 1)
    inventory, equity = np.empty(n_steps + 1), np.empty(n_steps + 1)
    fills: list[Fill] = []
    width_sum, width_count = 0, 0

    def record(i: int) -> None:
        t[i], mid[i], inventory[i], equity[i] = state.t, state.mid, ledger.inventory, ledger.equity

    record(0)
    for i in range(1, n_steps + 1):
        fv = fair_value(fv_model, state.best_bid, state.best_ask, state.bid_size, state.ask_size, tick=1)
        quote = make_post_only(strategy.quote(state, ledger.inventory, fv), state)
        if quote.bid is not None and quote.ask is not None:
            width_sum += quote.ask - quote.bid
            width_count += 1
        for fill in market.step(quote):
            ledger.apply_fill(fill)
            fills.append(fill)
        state = market.state()
        ledger.mark(state.mid)
        record(i)

    return RunResult(t, mid, inventory, equity, fills,
                     ledger.spread_pnl, ledger.inventory_pnl, ledger.fees,
                     width_sum / width_count if width_count else float("nan"))
