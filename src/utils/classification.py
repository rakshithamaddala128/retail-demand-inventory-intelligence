"""ABC, XYZ and Syntetos-Boylan demand classification (pure functions, unit-tested)."""

import numpy as np
import pandas as pd

from utils import config


def abc_class(
    revenue: pd.Series, a_cutoff: float = config.ABC_A_CUTOFF, b_cutoff: float = config.ABC_B_CUTOFF
) -> pd.Series:
    """Label each SKU A, B or C by its share of total revenue.

    Sort SKUs from highest to lowest revenue and walk down the list adding up revenue share.
    A SKU is 'A' if the share accumulated BEFORE it is still below 80% (so the A group covers at
    least 80% of revenue), 'B' if that share is below 95%, otherwise 'C'.
    SKUs with zero revenue are always 'C'.
    """
    total = revenue.sum()
    if total <= 0:
        return pd.Series("C", index=revenue.index)
    ordered = revenue.sort_values(ascending=False, kind="mergesort")
    share_before = ordered.cumsum().shift(fill_value=0) / total
    labels = np.where(share_before < a_cutoff, "A", np.where(share_before < b_cutoff, "B", "C"))
    labels = pd.Series(labels, index=ordered.index)
    labels[ordered <= 0] = "C"
    return labels.reindex(revenue.index)


def coefficient_of_variation(values: np.ndarray) -> float:
    """CV = standard deviation / mean. Higher CV = less predictable. Mean 0 -> infinity."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if mean == 0:
        return float("inf")
    return float(values.std(ddof=0) / mean)


def xyz_class(
    cv: pd.Series, x_max: float = config.XYZ_X_MAX_CV, y_max: float = config.XYZ_Y_MAX_CV
) -> pd.Series:
    """X = steady (CV <= 0.5), Y = variable (CV <= 1.0), Z = erratic (CV > 1.0 or undefined)."""
    cv = pd.Series(cv, dtype=float)
    labels = np.where(cv <= x_max, "X", np.where(cv <= y_max, "Y", "Z"))
    return pd.Series(labels, index=cv.index)


def average_demand_interval(daily_units: np.ndarray) -> float:
    """ADI = number of periods / number of periods with a sale.

    ADI = 1 means it sells every day; ADI = 3 means on average one selling day in three.
    No sales at all -> infinity.
    """
    daily_units = np.asarray(daily_units)
    return float(adi_from_counts(len(daily_units), np.count_nonzero(daily_units)))


def adi_from_counts(n_periods, n_selling_periods):
    """Same ADI formula from counts (works on whole pandas columns at once)."""
    n_periods = np.asarray(n_periods, dtype=float)
    n_selling = np.asarray(n_selling_periods, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n_selling > 0, n_periods / np.where(n_selling > 0, n_selling, 1), np.inf)


def is_intermittent(adi, cutoff: float = config.SBC_ADI_CUTOFF):
    """Syntetos-Boylan rule: demand is intermittent when ADI > 1.32. Works on numbers or arrays."""
    return np.asarray(adi) > cutoff if np.ndim(adi) else bool(adi > cutoff)


def sbc_class(
    adi: pd.Series,
    cv2: pd.Series,
    adi_cutoff: float = config.SBC_ADI_CUTOFF,
    cv2_cutoff: float = config.SBC_CV2_CUTOFF,
) -> pd.Series:
    """Syntetos-Boylan 4 demand types from ADI (how often it sells) and CV^2 of sale sizes.

    smooth: sells often, similar quantities  | erratic: sells often, quantities jump around
    intermittent: sells rarely, similar sizes | lumpy: sells rarely and sizes jump around
    """
    adi = pd.Series(adi, dtype=float)
    cv2 = pd.Series(cv2, dtype=float).fillna(0.0)
    frequent = adi <= adi_cutoff
    steady = cv2 <= cv2_cutoff
    labels = np.select(
        [frequent & steady, frequent & ~steady, ~frequent & steady],
        ["smooth", "erratic", "intermittent"],
        default="lumpy",
    )
    return pd.Series(labels, index=adi.index)
