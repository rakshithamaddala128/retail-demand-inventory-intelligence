import math

import numpy as np
import pandas as pd

from utils.classification import (
    abc_class,
    average_demand_interval,
    coefficient_of_variation,
    is_intermittent,
    sbc_class,
    xyz_class,
)


def test_abc_basic_split():
    # Revenue shares: 50%, 30%, 10%, 6%, 4%
    revenue = pd.Series([50, 30, 10, 6, 4], index=list("abcde"))
    labels = abc_class(revenue)
    # a: share before 0% -> A; b: before 50% -> A; c: before 80% -> B (80% is not < 80%)
    # d: before 90% -> B; e: before 96% -> C
    assert labels.to_dict() == {"a": "A", "b": "A", "c": "B", "d": "B", "e": "C"}


def test_abc_keeps_original_order_and_zero_is_c():
    revenue = pd.Series([0, 10, 90], index=["zero", "small", "big"])
    labels = abc_class(revenue)
    assert list(labels.index) == ["zero", "small", "big"]
    assert labels["big"] == "A"
    assert labels["zero"] == "C"


def test_abc_all_zero_revenue_is_c():
    assert set(abc_class(pd.Series([0, 0, 0]))) == {"C"}


def test_cv_values():
    assert coefficient_of_variation([5, 5, 5, 5]) == 0
    assert math.isclose(coefficient_of_variation([0, 10]), 1.0)  # std 5 / mean 5
    assert coefficient_of_variation([0, 0, 0]) == float("inf")


def test_xyz_thresholds_inclusive():
    cv = pd.Series([0.2, 0.5, 0.51, 1.0, 1.5, float("inf"), float("nan")])
    assert list(xyz_class(cv)) == ["X", "X", "Y", "Y", "Z", "Z", "Z"]


def test_adi():
    assert average_demand_interval([1, 2, 3, 4]) == 1.0
    assert average_demand_interval([0, 0, 3, 0, 0, 1]) == 3.0
    assert average_demand_interval([0, 0]) == float("inf")


def test_syntetos_boylan_flag():
    assert is_intermittent(1.32) is False  # rule is strictly greater than 1.32
    assert is_intermittent(1.33) is True
    assert list(is_intermittent(np.array([1.0, 2.0]))) == [False, True]


def test_sbc_four_classes():
    adi = pd.Series([1.0, 1.0, 2.0, 2.0])
    cv2 = pd.Series([0.1, 0.8, 0.1, 0.8])
    assert list(sbc_class(adi, cv2)) == ["smooth", "erratic", "intermittent", "lumpy"]
