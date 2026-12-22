import copy

import pytest

from mmlab.analysis.montecarlo import run_seed
from mmlab.scenarios import build_scenario, load_simulation_config

CFG = load_simulation_config("configs/simulation.toml")
AS = "avellaneda-stoikov"


def test_half_spread_override_keeps_inventory_shift_and_reaches_both_strategies():
    cfg = copy.deepcopy(CFG)
    cfg["strategy"]["half_spread"] = 2.0
    for key in CFG["scenarios"]:
        new, old = build_scenario(cfg, key), build_scenario(CFG, key)
        assert [s.half_spread * new.tick_multiple for s in new.strategies] == [2.0, 2.0]
        assert new.strategies[1].risk_per_unit == old.strategies[1].risk_per_unit


def test_fair_value_setting_and_strategy_filter():
    cfg = copy.deepcopy(CFG)
    cfg["strategy"]["fair_value"] = "mid"
    (micro,), (mid,) = run_seed((CFG, "A", 1, [AS])), run_seed((cfg, "A", 1, [AS]))
    assert micro["strategy"] == mid["strategy"] == AS
    assert micro["pnl"] != mid["pnl"]
    assert micro["mean_width"] > mid["mean_width"]      # the rounding trap


def test_mean_width_by_hand():
    # mid-based naive quotes: mid -/+ 1.3 = x.5 -/+ 1.3 -> floor/ceil gives always 3 ticks
    cfg = copy.deepcopy(CFG)
    cfg["strategy"] |= {"fair_value": "mid", "half_spread": 1.3}
    (row,) = run_seed((cfg, "A", 1, ["naive"]))
    assert row["mean_width"] == pytest.approx(3.0)
