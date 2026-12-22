import numpy as np
import pytest

from mmlab.fairvalue.regression import ols


def test_ols_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    x = rng.normal(size=20_000)
    y = 0.1 + 0.3 * x + rng.normal(size=x.size)
    r = ols(x, y)
    assert abs(r.beta - 0.3) < 4 * r.se_beta
    assert abs(r.alpha - 0.1) < 4 * r.se_alpha


def test_ols_matches_numpy_polyfit():
    rng = np.random.default_rng(2)
    x = rng.normal(size=500)
    y = -2.0 + 1.5 * x + rng.normal(size=x.size)
    r = ols(x, y)
    beta, alpha = np.polyfit(x, y, deg=1)  # highest power first: [slope, intercept]
    assert r.beta == pytest.approx(beta)
    assert r.alpha == pytest.approx(alpha)
    # Classic SE by the textbook formula: sqrt( s^2 / sum((x - xbar)^2) )
    resid = y - (r.alpha + r.beta * x)
    s2 = resid @ resid / (x.size - 2)
    assert r.se_beta_classic == pytest.approx(np.sqrt(s2 / np.sum((x - x.mean()) ** 2)))


def test_r2_of_perfect_fit_is_one():
    x = np.arange(10.0)
    assert ols(x, 2 * x + 1).r2 == pytest.approx(1.0)


def test_hac_equals_classic_for_independent_equal_variance_errors():
    rng = np.random.default_rng(3)
    x = rng.normal(size=50_000)
    y = 0.5 * x + rng.normal(size=x.size)
    r = ols(x, y, hac_lags=0)
    assert r.se_beta == pytest.approx(r.se_beta_classic, rel=0.05)


def test_newey_west_fixes_overlapping_labels():
    """Simulate our situation and check which SE matches the true sampling error.

    x is persistent (AR(1), like the order book imbalance) and has NO effect on y.
    y_t is the sum of the next h price steps, so labels overlap like y_5s on a 1 s grid.
    Over many repetitions, the real spread of beta-hat is measured directly and
    compared with the average reported SE.
    """
    rng = np.random.default_rng(4)
    reps, n, h, phi = 300, 3_000, 5, 0.9
    x = np.zeros((reps, n))
    shocks = rng.normal(size=(reps, n))
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + shocks[:, t]
    steps = rng.normal(size=(reps, n + h))
    y = sum(steps[:, k:k + n] for k in range(1, h + 1))   # overlapping h-step sums

    fits = [ols(x[i], y[i], hac_lags=2 * h) for i in range(reps)]
    true_sd = np.std([f.beta for f in fits])
    hac_ratio = np.mean([f.se_beta for f in fits]) / true_sd
    classic_ratio = np.mean([f.se_beta_classic for f in fits]) / true_sd

    assert 0.8 < hac_ratio < 1.15        # Newey-West is about right
    assert classic_ratio < 0.6           # classic SE is far too small -> t-stats too large


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        ols(np.arange(3.0), np.arange(4.0))
