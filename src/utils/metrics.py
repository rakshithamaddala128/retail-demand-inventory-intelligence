"""Forecast accuracy metrics (unit-tested)."""

import numpy as np


def wape(actual, forecast) -> float:
    """Weighted Absolute Percentage Error = sum(|actual - forecast|) / sum(actual).

    Reads as "total units we were off by, as a % of total units sold". Big days count more than
    small days, and zero-sales days don't break it (unlike MAPE).
    """
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    total = np.abs(actual).sum()
    if total == 0:
        return float("nan")
    return float(np.abs(actual - forecast).sum() / total)


def mape(actual, forecast) -> float:
    """Mean Absolute Percentage Error = average of |actual - forecast| / actual.

    Days with actual = 0 are skipped because the error would be a division by zero.
    That's why MAPE is only "safe" on aggregated series that rarely hit zero.
    """
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    mask = actual != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(actual[mask] - forecast[mask]) / np.abs(actual[mask])))
