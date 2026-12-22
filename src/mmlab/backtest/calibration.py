"""Estimate the simulator's market parameters from recorded data.

Idea: send "probe" orders at many distances through the backtest and ask for each one
    d         distance between fair value and our price when we decided (ticks)
    informed  did the fair value lie beyond our price `horizon` seconds later?
    filled    was it filled within the second?
The simulator's fill probability for one second is

    P(fill) = 1 - exp(-A * [(1 - alpha) * exp(-k * d) + alpha * informed]),

so A, k and alpha are estimated by maximum likelihood with exactly this formula. With
alpha = 0 it is market A (random flow), otherwise market B (informed flow). The hidden price S
of the simulator is replaced by the microprice, its best visible estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from mmlab.backtest.engine import run_backtest
from mmlab.fairvalue.models import MicropriceModel
from mmlab.strategies.naive import NaiveStrategy

PROBE_HALF_SPREADS = (0.0, 0.5, 1.0, 1.3, 2.0, 3.0)


class Probe:
    """Quotes a fixed half spread on both sides without inventory limit and records its quotes."""

    name = "probe"

    def __init__(self, half_spread: float):
        self.strategy = NaiveStrategy(half_spread, max_inventory=float("inf"))
        self.log: list[tuple[float, float, float]] = []

    def quote(self, state, inventory, fair_value):
        quote = self.strategy.quote(state, inventory, fair_value)
        self.log.append((fair_value, quote.bid, quote.ask))
        return quote


def probe_orders(quotes: pd.DataFrame, trades: pd.DataFrame, start_us: int, half_spread: float, lot_size: float,
                 latency_ms: float = 50.0, queue_model: str = "pessimistic",
                 horizons: tuple[int, ...] = (1,)) -> dict[int, pd.DataFrame]:
    """For every horizon a table with one row per side and second: d, informed, filled."""
    probe = Probe(half_spread)
    r = run_backtest(quotes, trades, start_us, probe, MicropriceModel(), lot_size, latency_ms, 1.0, queue_model)
    fv, bid, ask = np.array(probe.log).T
    tables = {horizon: [] for horizon in horizons}
    for side, price, sign in (("buy", bid, 1), ("sell", ask, -1)):
        filled = np.zeros(fv.size, dtype=bool)
        t = np.array([f.t for f in r.fills if f.side == side])
        # the order of decision i is live from its arrival until the next one arrives
        i = np.floor(t - latency_ms / 1000 - r.t[0]).astype(int)
        filled[i[i >= 0]] = True
        for horizon in horizons:
            n = fv.size - horizon               # the last orders have no known future
            tables[horizon].append(pd.DataFrame({"d": sign * (fv - price)[:n], "filled": filled[:n],
                                                 "informed": sign * (price[:n] - fv[horizon:]) > 0}))
    return {horizon: pd.concat(t, ignore_index=True) for horizon, t in tables.items()}


@dataclass(frozen=True)
class FillRateFit:
    arrival_rate: float     # A, per second
    decay: float            # k, per tick
    informed_share: float   # alpha
    log_likelihood: float   # per order


def fill_probability(d, informed, arrival_rate, decay, informed_share, dt=1.0):
    rate = arrival_rate * ((1 - informed_share) * np.exp(-decay * d) + informed_share * informed)
    return 1 - np.exp(-rate * dt)


def fit_fill_rate(orders: pd.DataFrame, with_informed: bool) -> FillRateFit:
    """Maximum likelihood. Orders are grouped by distance (0.05 ticks) to make it fast."""
    g = orders.assign(d=(orders["d"] / 0.05).round() * 0.05).groupby(["d", "informed"])["filled"].agg(["sum", "count"])
    d, informed = (g.index.get_level_values(i).to_numpy(dtype=float) for i in (0, 1))
    hits, n = g["sum"].to_numpy(), g["count"].to_numpy()

    def loss(x):
        share = x[2] if with_informed else 0.0
        p = np.clip(fill_probability(d, informed, np.exp(x[0]), x[1], share), 1e-12, 1 - 1e-12)
        return -(hits * np.log(p) + (n - hits) * np.log(1 - p)).sum() / n.sum()

    bounds = [(-8, 4), (0.01, 10)] + ([(0, 1)] if with_informed else [])
    start = [np.log(0.3), 1.0, 0.3][:len(bounds)]
    best = minimize(loss, start, bounds=bounds, method="L-BFGS-B")
    if not best.success:
        raise RuntimeError(best.message)
    return FillRateFit(float(np.exp(best.x[0])), float(best.x[1]),
                       float(best.x[2]) if with_informed else 0.0, float(-best.fun))


def price_on_grid(quotes: pd.DataFrame) -> np.ndarray:
    """Microprice in ticks, once per second (last known quote)."""
    t = quotes["timestamp"].to_numpy()
    q = quotes.iloc[np.searchsorted(t, np.arange(t[0], t[-1], 1_000_000), side="right") - 1]
    imbalance = q["bid_amount"] / (q["bid_amount"] + q["ask_amount"])
    return (q["bid_ticks"] + imbalance * (q["ask_ticks"] - q["bid_ticks"])).to_numpy()


def volatility(quotes: pd.DataFrame) -> float:
    """sd of one-second mid changes in ticks (= sigma of a random walk per sqrt(second))."""
    t = quotes["timestamp"].to_numpy()
    mid = (quotes["bid_ticks"].to_numpy() + quotes["ask_ticks"].to_numpy()) / 2
    grid = np.arange(t[0], t[-1], 1_000_000)
    return float(np.diff(mid[np.searchsorted(t, grid, side="right") - 1]).std())
