"""Replay one recorded day and let a strategy quote into it.

Timeline of one decision at time t:
    t             the strategy sees the last quote with timestamp <= t and its own inventory
    t + latency   the new order replaces the old one; until then the OLD order can be filled
If the wanted price is unchanged, the order stays and keeps its place in the queue.
Quotes are post-only: they are capped at the best price known at the decision (as in the
simulator), and rejected if the market has moved through them by the time they arrive.

At equal timestamps trades are processed before quotes, because the trade causes the new
quote (checked on the data: trades match the quote just before them).

Units: one "lot" is `lot_size` units of the asset. Inventory and PnL are in lots and
ticks x lots, the same units as in the simulator, so strategies are used unchanged.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mmlab.backtest.fill_model import RestingOrder
from mmlab.engine.ledger import Ledger
from mmlab.engine.simulator import make_post_only
from mmlab.fairvalue.models import FairValueModel, fair_value
from mmlab.strategies.base import Strategy
from mmlab.types import Fill, MarketState

US = 1_000_000


@dataclass(frozen=True)
class BacktestResult:
    """Series are sampled at every decision. Times are seconds since midnight."""

    t: np.ndarray
    mid: np.ndarray
    inventory: np.ndarray
    equity: np.ndarray      # before fees
    fills: list[Fill]
    fill_mid: np.ndarray    # mid just before each fill
    spread_pnl: float
    inventory_pnl: float
    rejected: int           # post-only orders that arrived too late


def merge_events(quotes: pd.DataFrame, trades: pd.DataFrame, start_us: int):
    """One time-ordered stream of (t_us, is_quote, a, b, c, d), t relative to `start_us`.

    quote: a = best bid, b = best ask, c = bid size, d = ask size
    trade: a = price, b = aggressor sign, c = amount
    """
    t = np.concatenate([trades["timestamp"], quotes["timestamp"]]) - start_us
    is_quote = np.repeat([False, True], [len(trades), len(quotes)])
    a = np.concatenate([trades["price_ticks"], quotes["bid_ticks"]])
    b = np.concatenate([trades["sign"].astype(np.int64), quotes["ask_ticks"]])
    c = np.concatenate([trades["amount"], quotes["bid_amount"]])
    d = np.concatenate([np.zeros(len(trades)), quotes["ask_amount"]])
    order = np.lexsort((is_quote, t))   # by time; trades (False) before quotes (True)
    return zip(*(column[order].tolist() for column in (t, is_quote, a, b, c, d)))


def run_backtest(quotes: pd.DataFrame, trades: pd.DataFrame, start_us: int, strategy: Strategy,
                 fv_model: FairValueModel, lot_size: float, latency_ms: float = 50.0,
                 interval_s: float = 1.0, queue_model: str = "pessimistic") -> BacktestResult:
    interval, latency = round(interval_s * US), round(latency_ms * 1000)
    orders: dict[int, RestingOrder | None] = {1: None, -1: None}
    pending: deque = deque()            # (arrival time, wanted bid, wanted ask)
    bid = ask = bid_size = ask_size = None
    ledger: Ledger | None = None
    next_decision = None
    fills, fill_mids, samples, rejected = [], [], [], 0

    def fill(sign: int, t: int) -> None:
        order = orders[sign]
        f = Fill(t / US, "buy" if sign == 1 else "sell", order.price, 1.0)
        fill_mids.append(ledger.mid)
        ledger.apply_fill(f)
        fills.append(f)
        orders[sign] = None

    def decide(t: int) -> None:
        state = MarketState(t / US, bid, ask, bid_size, ask_size)
        fv = fair_value(fv_model, bid, ask, bid_size, ask_size, tick=1)
        quote = make_post_only(strategy.quote(state, ledger.inventory, fv), state)
        pending.append((t + latency, quote.bid, quote.ask))
        samples.append((t / US, ledger.mid, ledger.inventory, ledger.equity))

    def arrive(wanted_bid: int | None, wanted_ask: int | None) -> None:
        nonlocal rejected
        for sign, wanted, own, size, opposite in ((1, wanted_bid, bid, bid_size, ask),
                                                  (-1, wanted_ask, ask, ask_size, bid)):
            live = orders[sign]
            if live is not None and live.price == wanted:
                continue                # unchanged: keep the queue position
            orders[sign] = None
            if wanted is None:
                continue
            if sign * wanted >= sign * opposite:
                rejected += 1
                continue
            order = RestingOrder(sign, wanted, lot_size, queue_model)
            order.on_quote(own, size, opposite)     # set the initial queue position
            orders[sign] = order

    for t, is_quote, a, b, c, d in merge_events(quotes, trades, start_us):
        # First everything that was due strictly before this event.
        while next_decision is not None:
            due = pending[0][0] if pending else None
            if due is not None and due <= next_decision and due < t:
                arrive(*pending.popleft()[1:])
            elif next_decision < t:
                decide(next_decision)
                next_decision += interval
            else:
                break

        if is_quote:
            bid, ask, bid_size, ask_size = a, b, c, d
            if ledger is None:          # first quote of the day
                ledger = Ledger(initial_mid=(bid + ask) / 2)
                next_decision = (t // interval + 1) * interval
                continue
            # A fill caused by this quote is booked at the mid BEFORE it.
            if orders[1] is not None and orders[1].on_quote(bid, bid_size, ask):
                fill(1, t)
            if orders[-1] is not None and orders[-1].on_quote(ask, ask_size, bid):
                fill(-1, t)
            ledger.mark((bid + ask) / 2)
        else:
            order = orders[-b]          # sellers (-1) hit our bid (+1) and vice versa
            if order is not None and order.on_trade(a, c, b):
                fill(-b, t)

    samples.append((t / US, ledger.mid, ledger.inventory, ledger.equity))
    series = np.array(samples).T
    return BacktestResult(*series, fills, np.array(fill_mids), ledger.spread_pnl, ledger.inventory_pnl, rejected)


def all_trades_markout(quotes: pd.DataFrame, trades: pd.DataFrame, horizons_s) -> np.ndarray:
    """Average markout of the passive side over ALL recorded trades, equally weighted.

    Needs no fill model, so it is an independent check of the backtest. The taker's sign is
    `sign`, the maker holds the opposite position: maker markout = sign * (price - later mid).
    """
    mid = (quotes["bid_ticks"].to_numpy() + quotes["ask_ticks"].to_numpy()) / 2
    ts, t = quotes["timestamp"].to_numpy(), trades["timestamp"].to_numpy()
    out = []
    for h in horizons_s:
        i = np.searchsorted(ts, t + round(h * US), side="right") - 1
        ok = (i >= 0) & (t + round(h * US) <= ts[-1])
        out.append((trades["sign"].to_numpy() * (trades["price_ticks"].to_numpy() - mid[i]))[ok].mean())
    return np.array(out)


def markouts(result: BacktestResult, quotes: pd.DataFrame, start_us: int, horizons_s) -> pd.DataFrame:
    """One row per fill: sign * (mid h seconds later - fill price) for every horizon.

    Column 0 uses the mid just BEFORE the fill. NaN if the horizon passes the last quote.
    """
    ts = (quotes["timestamp"].to_numpy() - start_us) / US
    mid = (quotes["bid_ticks"].to_numpy() + quotes["ask_ticks"].to_numpy()) / 2
    t = np.array([f.t for f in result.fills])
    sign = np.array([f.sign for f in result.fills])
    price = np.array([f.price for f in result.fills], dtype=float)
    out = {"t": t, 0: sign * (result.fill_mid - price)}
    for h in horizons_s:
        future = mid[np.searchsorted(ts, t + h, side="right") - 1]
        out[h] = np.where(t + h <= ts[-1], sign * (future - price), np.nan)
    return pd.DataFrame(out)
