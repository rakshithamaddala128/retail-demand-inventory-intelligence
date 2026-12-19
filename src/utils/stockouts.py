"""Infer likely stock-outs from runs of zero-sales days (unit-tested).

INFERENCE ONLY: M5 has no stock data. A long run of zero sales for an item that normally sells
well is very unlikely to happen by chance, so we treat it as a probable stock-out.
"""

import math

import numpy as np


def find_zero_streaks(units: np.ndarray, valid: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Find runs of consecutive zero-sales days.

    `valid` marks days that count (item on sale, store open). An invalid day breaks a streak.
    Returns a list of (start_index, length).
    """
    units = np.asarray(units)
    valid = np.ones(len(units), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    is_zero = (units == 0) & valid
    # Pad with False on both sides, then find where zero-runs start (+1) and end (-1).
    padded = np.concatenate(([False], is_zero, [False])).astype(int)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(int(s), int(e - s)) for s, e in zip(starts, ends, strict=True)]


def zero_streak_probability(avg_daily_units: float, streak_days: int) -> float:
    """P(k zero days in a row) if daily sales follow a Poisson distribution with mean lambda.

    P(0 sales on one day) = e^(-lambda), so k independent days in a row = e^(-lambda * k).
    """
    return math.exp(-avg_daily_units * streak_days)


def detect_stockouts(
    units: np.ndarray,
    prices: np.ndarray,
    valid: np.ndarray,
    lookback: int,
    min_avg_units: float,
    max_prob: float,
    first_day: int = 0,
) -> list[dict]:
    """Flag zero streaks that are very unlikely under the item's recent Poisson demand.

    For each zero streak starting at day >= first_day:
      lambda = average units over the `lookback` valid days before the streak
      flag if lambda >= min_avg_units and e^(-lambda * length) < max_prob
    Each flag also carries an EMPIRICAL check (see empirical_zero_streak_probability);
    `confirmed` = both the Poisson and the empirical probability are below max_prob.
    Estimated lost units = length x lambda; lost $ = lost units x price at the streak start.
    """
    flags = []
    for start, length in find_zero_streaks(units, valid):
        if start < first_day:
            continue
        history = units[max(0, start - lookback) : start][valid[max(0, start - lookback) : start]]
        if len(history) < lookback // 2:  # not enough recent history to judge
            continue
        lam = float(history.mean())
        if lam < min_avg_units:
            continue
        prob = zero_streak_probability(lam, length)
        if prob >= max_prob:
            continue
        emp_prob = empirical_zero_streak_probability(history, length)
        price = float(prices[start]) if not np.isnan(prices[start]) else float("nan")
        flags.append(
            {
                "start": start,
                "length": length,
                "lambda": lam,
                "probability": prob,
                "empirical_probability": emp_prob,
                "confirmed": emp_prob < max_prob,
                "price": price,
                "lost_units": length * lam,
                "lost_revenue": length * lam * price,
            }
        )
    return flags


def empirical_zero_streak_probability(history: np.ndarray, streak_days: int) -> float:
    """Chance of k zero days in a row, using how often THIS item had zero days recently.

    p(zero day) = (zero days in history + 1) / (days in history + 2)   (the +1/+2 avoids p = 0)
    P(streak) = p ^ k.  Real demand is "lumpier" than Poisson, so this is a stricter, more
    realistic test: an item that often has quiet days won't be flagged for a short gap.
    """
    history = np.asarray(history)
    p_zero = (np.count_nonzero(history == 0) + 1) / (len(history) + 2)
    return float(p_zero**streak_days)
