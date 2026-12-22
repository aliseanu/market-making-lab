import dataclasses

import numpy as np
import pytest

from mmlab.analysis.markout import mean_markouts
from mmlab.engine.simulator import RunResult, run_simulation
from mmlab.fairvalue.models import MicropriceModel
from mmlab.markets.informed_flow import InformedFlowMarket
from mmlab.markets.random_flow import RandomFlowMarket
from mmlab.scenarios import build_scenario, load_simulation_config
from mmlab.types import Fill, Quote

FV = MicropriceModel()
CFG = load_simulation_config("configs/simulation.toml")
SCENARIOS = {key: build_scenario(CFG, key) for key in CFG["scenarios"]}


def hidden_price_moves(market, horizon, n=50_000):
    """Quote at the best prices all the time; return sign * (S(t + horizon) - S(t)) per fill."""
    market.reset(seed=7, n_steps=n)
    moves = []
    for i in range(n - horizon):
        s = market.state()
        for f in market.step(Quote(s.best_bid, s.best_ask)):
            moves.append(f.sign * (market.price_path[i + horizon] - market.price_path[i]))
    return np.array(moves)


def test_market_b_without_informed_traders_is_market_a():
    strategy = SCENARIOS["A"].strategies[1]
    a = run_simulation(RandomFlowMarket(), strategy, FV, 2_000, seed=1)
    b = run_simulation(InformedFlowMarket(informed_share=0.0), strategy, FV, 2_000, seed=1)
    assert a.fills == b.fills
    np.testing.assert_array_equal(a.equity, b.equity)


def test_informed_traders_only_trade_when_it_pays():
    market = InformedFlowMarket(informed_share=1.0, informed_horizon=5)
    market.reset(seed=2, n_steps=5_000)
    n_fills = 0
    for i in range(5_000):
        s = market.state()
        for f in market.step(Quote(s.best_bid, s.best_ask)):
            assert f.sign * (market.price_path[i + 5] - f.price) < 0   # we always lose at their horizon
            n_fills += 1
    assert n_fills > 100


def test_adverse_selection_only_in_market_b():
    a, b = hidden_price_moves(RandomFlowMarket(), 5), hidden_price_moves(InformedFlowMarket(), 5)
    se = lambda v: v.std() / np.sqrt(v.size)
    # Fills one second apart share 4 of 5 price steps; 5x the simple SE is a safe upper bound.
    assert abs(a.mean()) < 5 * se(a)
    assert b.mean() < -5 * se(b)


def test_same_price_path_in_base_ticks_in_a_b_and_c2():
    paths = {}
    for key in ("A", "B", "C2"):
        sc = SCENARIOS[key]
        sc.market.reset(seed=3, n_steps=1_000)
        paths[key] = sc.market.price_path[:1_001] * sc.tick_multiple
    np.testing.assert_allclose(paths["B"], paths["A"])
    np.testing.assert_allclose(paths["C2"], paths["A"])


def test_coarse_tick_keeps_the_same_economics():
    a, c = SCENARIOS["A"], SCENARIOS["C2"]
    m = c.tick_multiple
    assert c.strategies[1].half_spread * m == pytest.approx(a.strategies[1].half_spread)
    assert c.strategies[1].risk_per_unit * m == pytest.approx(a.strategies[1].risk_per_unit)
    for sc in (a, c):   # an order 2 base ticks below the hidden price has the same fill rate
        sc.market.reset(seed=0, n_steps=1)
    price = a.market.price_path[0] - 2
    assert c.market.fill_rate("buy", price / m) == pytest.approx(a.market.fill_rate("buy", price))


def test_strategies_in_a_scenario_share_the_half_spread():
    for sc in SCENARIOS.values():
        assert sc.strategies[0].half_spread == sc.strategies[1].half_spread


def test_markout_hand_example():
    base = SCENARIOS["A"].run(SCENARIOS["A"].strategies[0], FV, seed=0)
    r: RunResult = dataclasses.replace(
        base, t=np.arange(5.0), mid=np.array([10.0, 11.0, 9.0, 9.0, 9.0]),
        fills=[Fill(0, "buy", 9, 1), Fill(1, "sell", 12, 1), Fill(4, "buy", 1, 1)])   # last one: too late
    # buy at 9:   mid 10, 11, 9 ->  1, 2, 0.   sell at 12: mid 11, 9, 9 -> 1, 3, 3
    np.testing.assert_allclose(mean_markouts(r, 2), [1.0, 2.5, 1.5])
