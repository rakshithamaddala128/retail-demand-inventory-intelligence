import math

from utils.metrics import mape, wape


def test_wape_perfect_forecast_is_zero():
    assert wape([10, 20, 30], [10, 20, 30]) == 0


def test_wape_value():
    # |10-8| + |20-25| + |0-1| = 8 ; total actual = 30
    assert math.isclose(wape([10, 20, 0], [8, 25, 1]), 8 / 30)


def test_wape_zero_actuals_is_nan():
    assert math.isnan(wape([0, 0], [1, 2]))


def test_mape_skips_zero_actuals():
    # only the first two days count: (2/10 + 5/20) / 2 = 0.225
    assert math.isclose(mape([10, 20, 0], [8, 25, 1]), 0.225)
