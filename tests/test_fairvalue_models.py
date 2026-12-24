import numpy as np
import pytest

from mmlab.fairvalue.evaluation import calibration_table, hit_rate, oos_r2
from mmlab.fairvalue.models import LinearImbalanceModel, MicropriceModel, MidModel, fair_value


def test_mid_and_microprice_models():
    x = np.array([-0.5, 0.0, 0.25])
    assert MidModel().predict(x).tolist() == [0.0, 0.0, 0.0]
    assert MicropriceModel().predict(x).tolist() == [-0.5, 0.0, 0.25]


def test_regression_model_from_saved_parameters():
    model = LinearImbalanceModel.from_parameters(alpha=0.1, beta=2.0)
    # x = 0.8 - 0.5 = 0.3 ticks -> mid 100.5 + 0.1 + 2 * 0.3
    assert fair_value(model, 100, 101, 80, 20, tick=1) == pytest.approx(101.2)


def test_regression_model_must_be_fitted_first():
    with pytest.raises(RuntimeError):
        LinearImbalanceModel().predict(np.array([0.1]))


def test_regression_model_fit_predict():
    x = np.linspace(-0.5, 0.5, 101)
    model = LinearImbalanceModel().fit(x, 0.2 + 0.6 * x)
    assert model.predict(np.array([0.5]))[0] == pytest.approx(0.5)


def test_fair_value_one_tick_spread():
    # bid 100, ask 101, sizes 3 vs 1 -> microprice 100.75
    assert fair_value(MidModel(), 100, 101, 3, 1, tick=1) == pytest.approx(100.5)
    assert fair_value(MicropriceModel(), 100, 101, 3, 1, tick=1) == pytest.approx(100.75)


def test_fair_value_real_prices_two_tick_spread():
    # 11.652 / 11.654, sizes 1 vs 3 -> I = 0.25 -> microprice = 0.25*11.654 + 0.75*11.652
    expected = 0.25 * 11.654 + 0.75 * 11.652
    assert fair_value(MicropriceModel(), 11.652, 11.654, 1, 3, tick=0.001) == pytest.approx(expected)


def test_oos_r2_reference_points():
    y = np.array([1.0, -1.0, 0.0, 2.0])
    assert oos_r2(y, np.zeros_like(y)) == pytest.approx(0.0)   # mid model = benchmark
    assert oos_r2(y, y) == pytest.approx(1.0)                   # perfect forecast
    assert oos_r2(y, -y) < 0                                     # worse than doing nothing


def test_hit_rate_ignores_no_move_and_no_call():
    y = np.array([1, -1, 0, 1, -1])
    y_hat = np.array([0.3, 0.2, 0.5, 0.0, -0.1])
    # counted: (1, .3) right, (-1, .2) wrong, (-1, -.1) right -> 2/3
    assert hit_rate(y, y_hat) == pytest.approx(2 / 3)


def test_calibration_of_perfect_forecast_lies_on_diagonal():
    rng = np.random.default_rng(0)
    y_hat = rng.normal(size=1000)
    table = calibration_table(y_hat, y_hat, n_bins=5)
    assert len(table) == 5
    np.testing.assert_allclose(table["mean_pred"], table["mean_actual"])
    assert table["n"].sum() == 1000
