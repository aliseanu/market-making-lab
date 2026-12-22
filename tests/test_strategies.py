import math

import pytest

from mmlab.strategies.avellaneda_stoikov import AvellanedaStoikovStrategy
from mmlab.strategies.naive import NaiveStrategy
from mmlab.types import MarketState

STATE = MarketState(t=0, best_bid=100, best_ask=101, bid_size=1, ask_size=1)


def make_as(**changes):
    params = dict(gamma=0.01, sigma=1.0, k=1.0, tau=60.0, max_inventory=20) | changes
    return AvellanedaStoikovStrategy(**params)


def test_naive_rounds_away_from_fair_value():
    q = NaiveStrategy(half_spread=1.0).quote(STATE, 0, fair_value=100.3)
    assert (q.bid, q.ask) == (99, 102)       # ideal prices 99.3 and 101.3


def test_float_noise_does_not_cost_a_tick():
    q = NaiveStrategy(half_spread=0.5).quote(STATE, 0, fair_value=100.5 + 1e-12)
    assert (q.bid, q.ask) == (100, 101)


def test_naive_ignores_inventory_below_the_limit():
    s = NaiveStrategy(half_spread=1.0, max_inventory=10)
    assert s.quote(STATE, 0, 100.3) == s.quote(STATE, 9, 100.3) == s.quote(STATE, -9, 100.3)


@pytest.mark.parametrize("strategy", [NaiveStrategy(1.0, max_inventory=20), make_as()])
def test_limit_switches_off_only_the_side_that_adds_inventory(strategy):
    full_long, full_short = strategy.quote(STATE, 20, 100.5), strategy.quote(STATE, -20, 100.5)
    assert full_long.bid is None and full_long.ask is not None
    assert full_short.ask is None and full_short.bid is not None


def test_as_formulas_by_hand():
    s = make_as()
    # gamma * sigma^2 * tau = 0.01 * 1 * 60 = 0.6 ticks per unit
    assert s.reservation_price(100.5, 0) == 100.5
    assert s.reservation_price(100.5, 5) == pytest.approx(100.5 - 3.0)
    assert s.reservation_price(100.5, -5) == pytest.approx(100.5 + 3.0)
    assert s.half_spread == pytest.approx(0.5 * (0.6 + 200 * math.log(1.01)))


def test_as_half_spread_reacts_as_theory_says():
    base = make_as().half_spread
    assert make_as(sigma=2.0).half_spread > base    # more risk -> wider
    assert make_as(k=2.0).half_spread < base        # fills vanish faster with distance -> tighter


def test_as_without_risk_aversion_approaches_one_over_k():
    # gamma -> 0: maximise distance * exp(-k * distance) -> best distance = 1 / k
    assert make_as(gamma=1e-9, k=0.5).half_spread == pytest.approx(2.0, rel=1e-4)


def test_as_long_inventory_lowers_both_quotes():
    flat, long = make_as().quote(STATE, 0, 100.5), make_as().quote(STATE, 5, 100.5)
    assert long.bid < flat.bid and long.ask < flat.ask
