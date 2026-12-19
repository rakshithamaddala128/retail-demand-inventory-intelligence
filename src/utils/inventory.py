"""Safety stock, reorder point and a simple inventory simulation (unit-tested).

All results of the simulation are SIMULATED: the M5 data has no stock levels.
"""

import numpy as np


def safety_stock(z: float, sigma_daily, lead_time_days: float):
    """Safety stock = z x sigma(daily demand) x sqrt(lead time).

    Extra units held to cover demand being higher than average during the lead time.
    z = 1.65 means we expect to cover the lead-time demand in about 95% of order cycles.
    """
    return z * np.asarray(sigma_daily, dtype=float) * np.sqrt(lead_time_days)


def reorder_point(mean_daily, lead_time_days: float, safety_stock_units):
    """Reorder point = average daily demand x lead time + safety stock.

    When stock on hand + on order falls to this level, place a new order.
    """
    return np.asarray(mean_daily, dtype=float) * lead_time_days + np.asarray(safety_stock_units)


def simulate_reorder_policy(
    demand: np.ndarray,
    reorder_points: np.ndarray,
    order_qty: np.ndarray,
    lead_time_days: int,
    initial_stock: np.ndarray,
) -> dict[str, np.ndarray]:
    """Simulate a reorder-point policy for many SKUs at once (one row per SKU, one column per day).

    Each day, in this order:
      1. Orders placed `lead_time_days` ago arrive and go on the shelf.
      2. Customers buy min(demand, stock). Unmet demand is LOST (customer leaves), not backordered.
      3. If stock on hand + stock on order <= reorder point, order `order_qty` more units.

    Returns per-SKU arrays: fill_rate, avg_on_hand, stockout_days, units_lost, units_demanded.
    """
    demand = np.asarray(demand, dtype=float)
    n_skus, n_days = demand.shape
    on_hand = np.asarray(initial_stock, dtype=float).copy()
    rop = np.asarray(reorder_points, dtype=float)
    qty = np.asarray(order_qty, dtype=float)
    arrivals = np.zeros((n_skus, n_days + lead_time_days + 1))  # units arriving at start of each day
    on_order = np.zeros(n_skus)

    served_total = np.zeros(n_skus)
    lost_total = np.zeros(n_skus)
    stockout_days = np.zeros(n_skus, dtype=int)
    on_hand_sum = np.zeros(n_skus)

    for day in range(n_days):
        # 1. receive deliveries
        on_hand += arrivals[:, day]
        on_order -= arrivals[:, day]
        # 2. serve customers
        served = np.minimum(demand[:, day], on_hand)
        lost = demand[:, day] - served
        on_hand -= served
        served_total += served
        lost_total += lost
        stockout_days += lost > 0
        on_hand_sum += on_hand  # end-of-day stock
        # 3. review and reorder
        need_order = (on_hand + on_order) <= rop
        arrivals[need_order, day + lead_time_days] += qty[need_order]
        on_order[need_order] += qty[need_order]

    demanded = demand.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        fill_rate = np.where(demanded > 0, served_total / demanded, 1.0)
    return {
        "fill_rate": fill_rate,
        "avg_on_hand": on_hand_sum / n_days,
        "stockout_days": stockout_days,
        "units_lost": lost_total,
        "units_demanded": demanded,
    }
