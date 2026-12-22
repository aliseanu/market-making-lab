import numpy as np
import pytest
from scipy import stats

from mmlab.analysis.hypothesis import bootstrap_ci, holm, paired_t, paired_test
from mmlab.analysis.montecarlo import run_seed
from mmlab.scenarios import load_simulation_config


def test_paired_t_matches_scipy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=80)
    b = a + rng.normal(0.2, 1, 80)
    _, _, t, p = paired_t(b - a)
    reference = stats.ttest_rel(b, a)
    assert t == pytest.approx(reference.statistic)
    assert p == pytest.approx(reference.pvalue)


def test_false_alarm_rate_is_about_five_percent():
    """No true effect, clearly skewed differences: the test must reject in ~5 % of cases."""
    rng = np.random.default_rng(1)
    diffs = rng.exponential(size=(4_000, 200)) - 1.0
    rate = np.mean([paired_t(d)[3] < 0.05 for d in diffs])
    assert 0.035 < rate < 0.07


def test_bootstrap_close_to_t_interval_for_large_n():
    rng = np.random.default_rng(2)
    a = rng.normal(size=1_000)
    r = paired_test(a, a + rng.normal(0.1, 1, 1_000), n_boot=4_000)
    np.testing.assert_allclose(r.ci_bootstrap, r.ci_t, atol=0.1 * (r.ci_t[1] - r.ci_t[0]))


def test_bootstrap_is_reproducible():
    d = np.random.default_rng(3).normal(size=50)
    assert bootstrap_ci(d, 500) == bootstrap_ci(d, 500)


def test_holm_by_hand():
    # sorted: 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> raised to 0.06
    np.testing.assert_allclose(holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
    np.testing.assert_allclose(holm([0.9, 0.8]), [1.0, 1.0])


def test_run_seed_row_is_consistent():
    cfg = load_simulation_config("configs/simulation.toml")
    rows = run_seed((cfg, "B", 5))
    assert [r["strategy"] for r in rows] == ["naive", "avellaneda-stoikov"]
    for r in rows:
        assert r["pnl"] == pytest.approx(r["spread_pnl"] + r["inventory_pnl"])
        assert r["inventory_share"].sum() == pytest.approx(1.0)
        levels = np.abs(np.arange(-20, 21))
        assert r["inventory_share"] @ levels == pytest.approx(r["mean_abs_q"])
