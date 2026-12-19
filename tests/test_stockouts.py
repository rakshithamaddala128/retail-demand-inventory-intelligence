import math

import numpy as np

from utils.stockouts import (
    detect_stockouts,
    empirical_zero_streak_probability,
    find_zero_streaks,
    zero_streak_probability,
)


def test_find_zero_streaks_basic():
    units = np.array([3, 0, 0, 0, 2, 0, 5, 0, 0])
    assert find_zero_streaks(units) == [(1, 3), (5, 1), (7, 2)]


def test_find_zero_streaks_none():
    assert find_zero_streaks(np.array([1, 2, 3])) == []


def test_invalid_day_breaks_streak():
    units = np.array([0, 0, 0, 0])
    valid = np.array([True, True, False, True])  # e.g. store closed on day 2
    assert find_zero_streaks(units, valid) == [(0, 2), (3, 1)]


def test_poisson_probability():
    assert math.isclose(zero_streak_probability(2.0, 3), math.exp(-6))


def test_detect_flags_unlikely_streak_only():
    # 28 days selling 5/day, then 3 zero days -> P = e^-15, flagged.
    units = np.array([5] * 28 + [0, 0, 0] + [5] * 5)
    prices = np.full(len(units), 2.0)
    valid = np.ones(len(units), dtype=bool)
    flags = detect_stockouts(units, prices, valid, lookback=28, min_avg_units=2, max_prob=0.01)
    assert len(flags) == 1
    f = flags[0]
    assert f["start"] == 28 and f["length"] == 3
    assert math.isclose(f["lost_units"], 15.0)
    assert math.isclose(f["lost_revenue"], 30.0)


def test_flag_confirmed_only_when_item_rarely_has_zero_days():
    steady = np.array([5] * 28 + [0, 0, 0])          # never had a zero day -> confirmed
    lumpy = np.array([0, 10] * 14 + [0, 0, 0])       # half its days were zero -> not confirmed
    for units, expected in ((steady, True), (lumpy, False)):
        prices = np.ones(len(units))
        valid = np.ones(len(units), dtype=bool)
        flags = detect_stockouts(units, prices, valid, 28, 2, 0.01, first_day=28)
        assert len(flags) == 1  # both fail the Poisson test (lambda 5, 3 days -> e^-15)
        assert flags[0]["confirmed"] is expected


def test_empirical_probability():
    # 0 zero days out of 28 -> p = 1/30 ; 2-day streak -> 1/900
    assert math.isclose(empirical_zero_streak_probability(np.array([3] * 28), 2), 1 / 900)


def test_detect_ignores_slow_sellers_and_short_streaks():
    slow = np.array([1] * 28 + [0, 0, 0, 0])  # lambda 1 < 2 -> not checked
    fast_one_day = np.array([3] * 28 + [0] + [3])  # P = e^-3 = 5% -> not unlikely enough
    for units in (slow, fast_one_day):
        prices = np.ones(len(units))
        valid = np.ones(len(units), dtype=bool)
        assert detect_stockouts(units, prices, valid, 28, 2, 0.01) == []
