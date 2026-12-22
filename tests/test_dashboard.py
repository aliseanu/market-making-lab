import json

import pytest

from mmlab.analysis.montecarlo import run_seed
from mmlab.dashboard import REAL, add_calibrated_market, adjust, many_hours, one_hour, quoted_half_spread
from mmlab.scenarios import load_simulation_config

BASE = load_simulation_config("configs/simulation.toml")
with open("reports/calibration.json", encoding="utf-8") as f:
    CFG = add_calibrated_market(BASE, json.load(f))


@pytest.mark.parametrize("key", list(CFG["scenarios"]))
def test_same_numbers_as_the_reports(key):
    result = one_hour(CFG, key, seed=3)
    for row in run_seed((CFG, key, 3)):
        m = result[row["strategy"]]["metrics"]
        assert (m["pnl"], m["fills"], m["max_drawdown"]) == (row["pnl"], row["fills"], row["max_drawdown"])


def test_adjust_changes_only_a_copy():
    new = adjust(CFG, "B", gamma=0.05, half_spread=2.0, informed_share=0.6)
    assert quoted_half_spread(new, "B") == 2.0 and new["scenarios"]["B"]["informed_share"] == 0.6
    assert CFG["strategy"] == BASE["strategy"] and CFG["scenarios"]["B"]["informed_share"] == 0.3
    assert quoted_half_spread(new, "C2") == pytest.approx(2.0)      # base ticks, also on the coarse grid


def test_many_hours_has_one_row_per_seed():
    pnl = many_hours(CFG, "A", range(3))
    assert pnl.shape == (3, 2)
    assert pnl.loc[2, "naive"] == one_hour(CFG, "A", 2)["naive"]["metrics"]["pnl"]


def test_app_runs_for_every_market_and_control():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    app = AppTest.from_file("../app/dashboard.py", default_timeout=60).run()
    assert not app.exception
    for key in (REAL, "B", "C1", "C2"):
        app.selectbox[0].set_value(key).run()
        assert not app.exception
    app.toggle(key="use_formula").set_value(False).run()        # manual half spread
    app.toggle(key="run_many").set_value(True).run()         # many hours
    assert not app.exception
    assert any("Difference" in m.label for m in app.metric)
