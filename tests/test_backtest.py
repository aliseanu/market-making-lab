import numpy as np
import pandas as pd
import pytest

from mmlab.backtest.engine import all_trades_markout, markouts, run_backtest
from mmlab.backtest.fill_model import RestingOrder
from mmlab.fairvalue.models import MidModel
from mmlab.strategies.avellaneda_stoikov import AvellanedaStoikovStrategy
from mmlab.strategies.naive import NaiveStrategy
from mmlab.types import Quote

US = 1_000_000


def bid_at_100(size=10, shown=50, **kwargs):
    order = RestingOrder(1, 100, size, **kwargs)
    order.on_quote(100, shown, 101)
    return order


# ------------------------------------------------------------- fill model

def test_filled_only_after_the_queue_ahead_has_traded():
    o = bid_at_100(size=10, shown=50)
    assert not o.on_trade(100, 50, -1)      # queue ahead used up, nothing left for us
    assert not o.on_trade(100, 9, -1)       # 9 of our 10 units
    assert o.on_trade(100, 1, -1)


def test_trades_on_the_other_side_do_not_matter():
    o = bid_at_100()
    assert not o.on_trade(101, 1_000, 1)
    assert o.ahead == 50


def test_trade_through_our_price_fills():
    assert bid_at_100().on_trade(99, 0.1, -1)


def test_book_crossing_our_price_fills():
    assert bid_at_100().on_quote(99, 5, 100)


def test_ask_side_is_the_mirror_image():
    o = RestingOrder(-1, 101, 10)
    o.on_quote(101, 50, 100)
    assert not o.on_trade(101, 59, 1)
    assert o.on_trade(101, 1, 1)
    assert RestingOrder(-1, 101, 10).on_trade(102, 1, 1)


def test_cancellations_pessimistic_versus_proportional():
    # 50 ahead of us; the level grows to 100 (50 behind us), then 40 of 100 are cancelled.
    pess, prop = bid_at_100(), bid_at_100(queue_model="proportional")
    for o in (pess, prop):
        o.on_quote(100, 100, 101)
        o.on_quote(100, 60, 101)
    assert pess.ahead == 50                       # all cancelled behind us
    assert prop.ahead == pytest.approx(30)        # 40 % cancelled everywhere
    pess.on_quote(100, 20, 101)
    assert pess.ahead == 20                       # cannot exceed what is displayed


def test_front_of_queue_is_filled_by_the_first_sufficient_trade():
    o = bid_at_100(size=10, shown=50, queue_model="front")
    assert o.on_trade(100, 10, -1)


def test_traded_volume_is_not_counted_as_cancelled():
    o = bid_at_100(queue_model="proportional")
    o.on_trade(100, 20, -1)
    o.on_quote(100, 30, 101)                      # 50 - 20 traded = 30: no cancellation
    assert o.ahead == pytest.approx(30)


def test_order_behind_the_best_price_joins_at_the_back():
    o = RestingOrder(1, 99, 10)
    o.on_quote(100, 50, 101)
    assert o.ahead is None
    o.on_quote(99, 70, 100)
    assert o.ahead == 70


def test_alone_after_the_level_disappears():
    o = bid_at_100()
    o.on_quote(99, 80, 101)
    assert o.ahead == 0


# ----------------------------------------------------------------- engine

def quotes(rows):
    """(t in seconds, bid, ask, bid size, ask size)"""
    df = pd.DataFrame(rows, columns=["timestamp", "bid_ticks", "ask_ticks", "bid_amount", "ask_amount"])
    return df.assign(timestamp=(df["timestamp"] * US).round().astype("int64"))


def trades(rows):
    """(t in seconds, price, sign, amount)"""
    df = pd.DataFrame(rows, columns=["timestamp", "price_ticks", "sign", "amount"])
    return df.assign(timestamp=(df["timestamp"] * US).round().astype("int64"))


class AlwaysQuote:
    """Test strategy: wants a fixed list of quotes, one per decision (the last one repeats)."""
    name = "fixed"

    def __init__(self, *wanted):
        self.wanted, self.seen = list(wanted), []

    def quote(self, state, inventory, fair_value):
        self.seen.append((state, inventory))
        return self.wanted[min(len(self.seen), len(self.wanted)) - 1]


BOOK = [(0.5, 100, 101, 50, 50), (10, 100, 101, 50, 50)]


def test_latency_order_does_not_exist_before_it_arrives():
    strategy = lambda: AlwaysQuote(Quote(100, None))
    early, late = trades([(1.04, 99, -1, 5)]), trades([(1.06, 99, -1, 5)])   # decision at 1.0 s, arrival 1.05 s
    args = dict(start_us=0, fv_model=MidModel(), lot_size=10, latency_ms=50)
    assert run_backtest(quotes(BOOK), early, strategy=strategy(), **args).fills == []
    assert len(run_backtest(quotes(BOOK), late, strategy=strategy(), **args).fills) == 1


def test_old_order_can_be_filled_until_the_cancel_arrives():
    strategy = AlwaysQuote(Quote(100, None), Quote(None, None))    # cancel wanted at 2.0 s, arrives 2.05 s
    r = run_backtest(quotes(BOOK), trades([(2.03, 99, -1, 5)]), 0, strategy, MidModel(), 10, latency_ms=50)
    assert [f.t for f in r.fills] == [2.03]


def test_unchanged_price_keeps_queue_position():
    # 30 traded before and 30 after the decision at 2 s: 60 >= 50 ahead + our 10
    tr = trades([(1.5, 100, -1, 30), (2.5, 100, -1, 30)])
    keep = run_backtest(quotes(BOOK), tr, 0, AlwaysQuote(Quote(100, None)), MidModel(), 10)
    moved = run_backtest(quotes(BOOK), tr, 0, AlwaysQuote(Quote(100, None), Quote(99, None), Quote(100, None)),
                         MidModel(), 10)
    assert len(keep.fills) == 1 and len(moved.fills) == 0


def test_post_only_order_that_arrives_too_late_is_rejected():
    q = quotes([(0.5, 100, 101, 50, 50), (1.02, 98, 99, 50, 50), (1.9, 98, 99, 50, 50)])
    r = run_backtest(q, trades([(1.5, 97, -1, 5)]), 0, AlwaysQuote(Quote(100, None)), MidModel(), 10)
    assert r.fills == [] and r.rejected == 1


def test_aggressive_quotes_are_capped_not_rejected():
    # Selling inventory hard: the wanted ask 90 is far below the bid 100 -> it must rest at 101.
    r = run_backtest(quotes(BOOK), trades([(1.5, 102, 1, 5)]), 0, AlwaysQuote(Quote(None, 90)), MidModel(), 10)
    assert [f.price for f in r.fills] == [101] and r.rejected == 0


def test_strategy_sees_only_quotes_up_to_the_decision():
    q = quotes([(0.5, 100, 101, 1, 1), (1.0, 105, 106, 1, 1), (1.000001, 110, 111, 1, 1), (3, 110, 111, 1, 1)])
    s = AlwaysQuote(Quote(None, None))
    run_backtest(q, trades([(0.6, 100, -1, 1)]), 0, s, MidModel(), 1)
    assert s.seen[0][0].best_bid == 105       # quote at exactly t is known, one microsecond later is not


@pytest.fixture(scope="module")
def random_day():
    rng = np.random.default_rng(0)
    n = 20_000
    mid = 10_000 + np.cumsum(rng.choice([-1, 0, 0, 0, 0, 0, 1], n))
    q = pd.DataFrame({"timestamp": np.sort(rng.integers(0, 3_600 * US, n)), "bid_ticks": mid, "ask_ticks": mid + 1,
                      "bid_amount": rng.uniform(1, 100, n), "ask_amount": rng.uniform(1, 100, n)})
    i = np.sort(rng.integers(0, n, n // 2))
    sign = rng.choice([-1, 1], i.size)
    tr = pd.DataFrame({"timestamp": q["timestamp"].to_numpy()[i] + 1, "price_ticks": np.where(sign > 0, mid[i] + 1, mid[i]),
                       "sign": sign, "amount": rng.uniform(1, 50, i.size)})
    return q, tr


def run(day, strategy=None, **kwargs):
    strategy = strategy or AvellanedaStoikovStrategy(0.01, 1.0, 1.0, 60.0, half_spread=0.6)
    return run_backtest(*day, 0, strategy, MidModel(), lot_size=5, **kwargs)


def test_accounting_on_a_random_day(random_day):
    r = run(random_day, NaiveStrategy(0.5, max_inventory=20))
    assert len(r.fills) > 100
    assert r.equity[-1] == pytest.approx(r.spread_pnl + r.inventory_pnl, abs=1e-6)
    cash = -sum(f.sign * f.price for f in r.fills)
    assert r.equity[-1] == pytest.approx(cash + r.inventory[-1] * r.mid[-1], abs=1e-6)
    assert np.abs(r.inventory).max() <= 21     # one lot over the limit is possible because of latency


def test_no_look_ahead_changing_the_future_does_not_change_the_past(random_day):
    q, tr = (df.copy() for df in random_day)
    cut = 1_800 * US
    q.loc[q["timestamp"] > cut, ["bid_ticks", "ask_ticks"]] += 500
    tr.loc[tr["timestamp"] > cut, "amount"] *= 9
    a, b = run(random_day), run((q, tr))
    past = a.t <= 1_800
    np.testing.assert_array_equal(a.equity[past], b.equity[past])
    assert [f for f in a.fills if f.t <= 1_800] == [f for f in b.fills if f.t <= 1_800]
    assert a.fills != b.fills


def test_proportional_cancellations_never_give_fewer_fills_for_one_order(random_day):
    fixed = lambda: NaiveStrategy(0.5, max_inventory=1e9)
    assert len(run(random_day, fixed(), queue_model="proportional").fills) >= len(run(random_day, fixed()).fills)


def test_markout_hand_example():
    q = quotes([(0.5, 100, 101, 50, 50), (3.0, 102, 103, 50, 50), (9.0, 98, 99, 50, 50)])
    r = run_backtest(q, trades([(1.5, 99, -1, 5)]), 0, AlwaysQuote(Quote(100, None), Quote(None, None)), MidModel(), 10)
    m = markouts(r, q, 0, [1, 2, 10])
    # bought at 100: mid before 100.5, after 1 s still 100.5, after 2 s 102.5, 10 s is past the data
    np.testing.assert_allclose(m.loc[0, [0, 1, 2, 10]].astype(float), [0.5, 0.5, 2.5, np.nan])


def test_all_trades_markout_by_hand():
    q = quotes([(0, 100, 101, 1, 1), (2, 102, 103, 1, 1), (9, 102, 103, 1, 1)])
    # taker buys at 101: maker is short, earns 0.5 at once and loses 1.5 after the rise to 102.5
    np.testing.assert_allclose(all_trades_markout(q, trades([(1, 101, 1, 1)]), [0, 1]), [0.5, -1.5])
