import math

import numpy as np

from utils.inventory import reorder_point, safety_stock, simulate_reorder_policy


def test_safety_stock_formula():
    # 1.65 x 2 x sqrt(4) = 6.6
    assert math.isclose(float(safety_stock(1.65, 2.0, 4)), 6.6)


def test_safety_stock_zero_variability():
    assert float(safety_stock(1.65, 0.0, 7)) == 0.0


def test_reorder_point_formula():
    # 3 units/day x 7 days + 5 safety stock = 26
    assert float(reorder_point(3.0, 7, 5.0)) == 26.0


def test_formulas_work_on_arrays():
    ss = safety_stock(1.65, np.array([1.0, 2.0]), 7)
    rop = reorder_point(np.array([1.0, 2.0]), 7, ss)
    assert rop.shape == (2,)
    assert rop[1] > rop[0]


def test_simulation_steady_demand_never_stocks_out():
    demand = np.full((1, 60), 5.0)
    out = simulate_reorder_policy(
        demand, reorder_points=np.array([40.0]), order_qty=np.array([70.0]),
        lead_time_days=7, initial_stock=np.array([110.0]),
    )
    assert out["fill_rate"][0] == 1.0
    assert out["stockout_days"][0] == 0


def test_simulation_no_stock_loses_sales():
    # Starts empty, reorder point 0 means it orders on day 0; first delivery arrives day 2.
    demand = np.full((1, 4), 1.0)
    out = simulate_reorder_policy(
        demand, reorder_points=np.array([0.0]), order_qty=np.array([10.0]),
        lead_time_days=2, initial_stock=np.array([0.0]),
    )
    # Days 0 and 1 lose 1 unit each; days 2 and 3 are served.
    assert out["units_lost"][0] == 2
    assert out["stockout_days"][0] == 2
    assert math.isclose(out["fill_rate"][0], 0.5)


def test_safety_stock_improves_fill_rate():
    rng = np.random.default_rng(0)
    demand = rng.poisson(5, size=(200, 120)).astype(float)
    mu, sigma, lead = 5.0, math.sqrt(5.0), 7
    qty = np.full(200, mu * 14)
    rop_ss = np.full(200, float(reorder_point(mu, lead, safety_stock(1.65, sigma, lead))))
    rop_no = np.full(200, float(reorder_point(mu, lead, 0)))
    with_ss = simulate_reorder_policy(demand, rop_ss, qty, lead, rop_ss + qty)
    no_ss = simulate_reorder_policy(demand, rop_no, qty, lead, rop_no + qty)
    assert with_ss["fill_rate"].mean() > no_ss["fill_rate"].mean()
