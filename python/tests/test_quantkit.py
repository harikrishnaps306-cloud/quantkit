import math

import numpy as np
import pytest

import quantkit as qk


def test_hull_example():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=0.5.
    assert qk.bs_price(42, 40, 0.10, 0.20, 0.5) == pytest.approx(4.76, abs=0.005)
    assert qk.bs_price(42, 40, 0.10, 0.20, 0.5, is_call=False) == pytest.approx(0.81, abs=0.005)


def test_independent_python_reference():
    def ncdf(x):
        return 0.5 * math.erfc(-x / math.sqrt(2))

    s, k, r, q, v, t = 100.0, 95.0, 0.10, 0.05, 0.20, 0.5
    d1 = (math.log(s / k) + (r - q + v * v / 2) * t) / (v * math.sqrt(t))
    d2 = d1 - v * math.sqrt(t)
    call = s * math.exp(-q * t) * ncdf(d1) - k * math.exp(-r * t) * ncdf(d2)
    assert qk.bs_price(s, k, r, v, t, True, q) == pytest.approx(call, abs=1e-11)


def test_greeks_keys_and_values():
    g = qk.bs_greeks(49, 50, 0.05, 0.20, 20 / 52)
    assert set(g) == {"delta", "gamma", "vega", "theta", "rho"}
    assert g["delta"] == pytest.approx(0.522, abs=5e-4)
    assert g["theta"] == pytest.approx(-4.31, abs=5e-3)


def test_implied_vol_round_trip_and_hull():
    assert qk.implied_vol(1.875, 21, 20, 0.10, 0.25) == pytest.approx(0.235, abs=5e-4)
    price = qk.bs_price(100, 110, 0.03, 0.35, 0.75, False)
    assert qk.implied_vol(price, 100, 110, 0.03, 0.75, False) == pytest.approx(0.35, abs=1e-8)


def test_errors_are_value_errors_not_panics():
    with pytest.raises(qk.QuantError):
        qk.bs_price(100, 100, 0.05, -0.2, 1.0)
    with pytest.raises(ValueError):
        qk.bs_price(100, 100, 0.05, 0.2, 0.0)
    with pytest.raises(qk.QuantError):
        qk.bs_price(float("nan"), 100, 0.05, 0.2, 1.0)
    with pytest.raises(qk.QuantError):
        qk.bs_price(1e300, 100, 0.05, 0.2, 1.0)  # outside the supported domain
    with pytest.raises(qk.QuantError):
        qk.implied_vol(-1.0, 100, 100, 0.05, 1.0)
    with pytest.raises(qk.QuantError):
        qk.historical_var(np.array([]), 0.95)
    with pytest.raises(qk.QuantError):
        qk.binomial_price(100, 100, 0.05, 0.2, 1.0, steps=10**12)


def test_binomial_and_mc_agree_with_bs():
    exact = qk.bs_price(100, 100, 0.05, 0.2, 1.0)
    assert qk.binomial_price(100, 100, 0.05, 0.2, 1.0, american=False, steps=2000) == pytest.approx(exact, abs=5e-3)
    price, se = qk.mc_european(100, 100, 0.05, 0.2, 1.0)
    assert abs(price - exact) < 4 * se
    assert qk.mc_european(100, 100, 0.05, 0.2, 1.0, seed=7) == qk.mc_european(100, 100, 0.05, 0.2, 1.0, seed=7)
    p, se = qk.mc_american(36, 40, 0.06, 0.2, 1.0, paths=50_000)
    tree = qk.binomial_price(36, 40, 0.06, 0.2, 1.0, is_call=False, american=True, steps=2000)
    assert abs(p - tree) < 0.08 and se > 0


def test_mc_golden_value_is_stable_across_python_and_rust():
    # Same configuration as the Rust regression-lock test (seed 42, 50k paths, antithetic).
    price, se = qk.mc_european(100, 100, 0.05, 0.2, 1.0, paths=50_000, seed=42, antithetic=True)
    assert np.float64(price).view(np.uint64) == 4622057817873776051
    assert np.float64(se).view(np.uint64) == 4586848783294312790


def test_mc_american_detailed_separates_training_and_evaluation():
    d = qk.mc_american_detailed(36, 40, 0.06, 0.2, 1.0, steps=25, train_paths=4000, eval_paths=4000)
    assert (d["train_paths"], d["train_samples"]) == (4000, 2000)  # antithetic pairs count once
    assert (d["eval_paths"], d["eval_samples"]) == (4000, 2000)
    assert d["fitted_dates"] > 0 and d["std_error"] > 0 and d["exercise_now"] is False
    assert d["in_sample_price"] != d["continuation_value"]
    with pytest.raises(qk.QuantError):  # two antithetic paths are one observation
        qk.mc_american_detailed(36, 40, 0.06, 0.2, 1.0, steps=2, train_paths=2, eval_paths=100)
    d2 = qk.mc_american_detailed(36, 40, 0.06, 0.2, 1.0, steps=25, train_paths=4000, eval_paths=4000)
    assert d == d2


def test_scalar_in_scalar_out_and_nd_shapes():
    assert isinstance(qk.bs_price_batch(100.0, 100.0, 0.03, 0.2, 1.0), float)
    spots = np.linspace(80, 120, 12).reshape(3, 4)
    out = qk.bs_price_batch(spots, 100.0, 0.03, 0.2, 1.0)
    assert out.shape == (3, 4) and out.dtype == np.float64
    assert out[1, 2] == pytest.approx(qk.bs_price(spots[1, 2], 100, 0.03, 0.2, 1.0), abs=1e-12)
    g = qk.bs_greeks_batch(spots, 100.0, 0.03, 0.2, 1.0, is_call=False)
    assert g["delta"].shape == (3, 4)
    iv = qk.implied_vol_batch(out, spots, 100.0, 0.03, 1.0)
    np.testing.assert_allclose(iv, 0.2, atol=1e-7)
    assert iv.shape == (3, 4)


def test_noncontiguous_fortran_and_empty_inputs():
    base = np.linspace(80, 120, 20)
    strided = base[::2]
    out = qk.bs_price_batch(strided, 100.0, 0.03, 0.2, 1.0)
    np.testing.assert_allclose(out, [qk.bs_price(s, 100, 0.03, 0.2, 1.0) for s in strided], atol=1e-12)
    fortran = np.asfortranarray(base.reshape(4, 5))
    out_f = qk.bs_price_batch(fortran, 100.0, 0.03, 0.2, 1.0)
    np.testing.assert_allclose(out_f.ravel(), qk.bs_price_batch(fortran.ravel(), 100.0, 0.03, 0.2, 1.0))
    empty = qk.bs_price_batch(np.array([]), 100.0, 0.03, 0.2, 1.0)
    assert empty.shape == (0,)
    assert qk.implied_vol_batch(np.array([]), 100.0, 100.0, 0.03, 1.0).shape == (0,)


def test_batch_error_modes():
    vols = np.array([0.2, -0.1, 0.3])
    with pytest.raises(qk.QuantError, match="row 1"):
        qk.bs_price_batch(100.0, 100.0, 0.03, vols, 1.0)
    out = qk.bs_price_batch(100.0, 100.0, 0.03, vols, 1.0, errors="nan")
    assert np.isnan(out[1]) and not np.isnan(out[0]) and not np.isnan(out[2])
    with pytest.raises(ValueError, match="same shape"):
        qk.bs_price_batch(np.ones(3) * 100, np.ones(4) * 100, 0.03, 0.2, 1.0)
    with pytest.raises(ValueError, match="same shape"):
        qk.bs_price_batch(np.ones((2, 2)) * 100, np.ones(4) * 100, 0.03, 0.2, 1.0)
    with pytest.raises(ValueError):
        qk.bs_price_batch(100.0, 100.0, 0.03, 0.2, 1.0, errors="bogus")
    iv = qk.implied_vol_batch(np.array([10.0, -5.0]), 100.0, 100.0, 0.03, 1.0, errors="nan")
    assert not np.isnan(iv[0]) and np.isnan(iv[1])


def test_detailed_price_reports_why_a_row_failed():
    vols = np.array([0.2, -0.1, float("nan"), 0.3])
    d = qk.bs_price_detailed(100.0, 100.0, 0.03, vols, 1.0)
    st = d["status"]
    assert st.dtype == np.uint8
    assert list(st) == [qk.STATUS["Ok"], qk.STATUS["InvalidInput"], qk.STATUS["NonFinite"], qk.STATUS["Ok"]]
    assert np.isnan(d["price"][1]) and np.isnan(d["price"][2])
    assert d["messages"][0] is None and "volatility" in d["messages"][1]
    assert qk.status_name(int(st[2])) == "NonFinite"


def test_detailed_implied_vol_has_diagnostics_and_distinct_failure_kinds():
    base = qk.bs_price(100, 105, 0.03, 0.25, 0.75)
    prices = np.array([base, -1.0, float("nan"), 1e-300])
    strikes = np.array([105.0, 105.0, 105.0, 400.0])
    d = qk.implied_vol_detailed(prices, 100.0, strikes, 0.03, 0.75)
    st = d["status"]
    assert st[0] == qk.STATUS["Ok"] and d["vol"][0] == pytest.approx(0.25, abs=1e-8)
    assert d["residual"][0] <= 1e-9 and d["vega"][0] > 0 and d["iterations"][0] >= d["newton_steps"][0]
    assert d["elasticity"][0] > 0 and np.isnan(d["elasticity"][1])
    assert st[1] == qk.STATUS["PriceOutOfBounds"]
    assert st[2] == qk.STATUS["NonFinite"]
    # A far out-of-the-money price of 1e-300 is solved in the log domain.
    assert st[3] == qk.STATUS["Ok"] and np.isfinite(d["vol"][3]) and d["residual"][3] <= 1e-11 * 1e-300
    # Tightening the iteration budget turns a solvable row into a visible failure.
    tight = qk.implied_vol_detailed(np.array([base]), 100.0, 105.0, 0.03, 0.75, max_iterations=1, tolerance=1e-15)
    assert tight["status"][0] == qk.STATUS["NoConvergence"]
    assert tight["iterations"][0] >= 1 and np.isfinite(tight["residual"][0])


def test_detailed_mc_rows_are_independent_and_reproducible():
    spots = np.array([100.0, 100.0, 100.0])
    a = qk.mc_european_detailed(spots, 100.0, 0.03, 0.2, 1.0, paths=20_000, seed=3)
    assert len(set(a["seed"].tolist())) == 3
    assert np.all(a["std_error"] > 0) and np.all(a["status"] == 0)
    b = qk.mc_european_detailed(spots, 100.0, 0.03, 0.2, 1.0, paths=20_000, seed=3)
    np.testing.assert_array_equal(a["price"], b["price"])
    exact = qk.bs_price(100, 100, 0.03, 0.2, 1.0)
    assert np.all(np.abs(a["price"] - exact) < 5 * a["std_error"])


def test_risk_metrics_hand_computed():
    r = np.arange(-10, 10) / 100.0
    assert qk.historical_var(r, 0.95) == pytest.approx(0.10)
    assert qk.historical_cvar(r, 0.90) == pytest.approx(0.095)
    assert qk.max_drawdown(np.array([0.10, -0.20, 0.05, -0.10])) == pytest.approx(0.244)
    assert qk.sortino_ratio(np.array([0.02, -0.01, 0.03, -0.02]), 0.0, 1.0) == pytest.approx(0.4472135954999579)
    assert qk.historical_var(np.arange(-20, 20)[::2] / 100.0, 0.95) == pytest.approx(0.20)
    with pytest.raises(qk.QuantError):
        qk.max_drawdown(np.array([1e308, 1e308, -0.5]))


def test_svi_fit_recovers_parameters():
    a, b, rho, m, sigma = 0.04, 0.4, -0.4, 0.05, 0.1
    ks = np.linspace(-1, 1, 41)
    ws = a + b * (rho * (ks - m) + np.sqrt((ks - m) ** 2 + sigma**2))
    fit = qk.svi_fit(ks, ws)
    assert fit["rmse"] < 1e-9 and fit["max_abs_residual"] < 1e-8
    for name, truth in zip(("a", "b", "rho", "m", "sigma"), (a, b, rho, m, sigma)):
        assert fit[name] == pytest.approx(truth, abs=1e-4)


def test_vol_surface_and_scoped_arbitrage_reports():
    s = qk.VolSurface(100.0, [(0.5, [100.0], [0.20]), (1.5, [100.0], [0.30])])
    assert s.vol(100.0, 1.0) == pytest.approx(math.sqrt(0.0775), abs=1e-12)
    r = s.check_arbitrage()
    assert (r["calendar"], r["butterfly"], r["scope"]) == (0, 0, "quoted_nodes")
    assert s.check_arbitrage_sampled()["scope"].startswith("sampled_grid")
    bad = qk.VolSurface(100.0, [(0.5, [100.0], [0.40]), (1.0, [100.0], [0.20])])
    assert bad.check_arbitrage()["calendar"] == 1
    with pytest.raises(qk.QuantError):
        qk.VolSurface(100.0, [(1.0, [100.0, 90.0], [0.2, 0.2])])


def test_make_dataset_is_reproducible_and_audited():
    a = qk.make_dataset(rows=300, seed=11)
    b = qk.make_dataset(rows=300, seed=11)
    c = qk.make_dataset(rows=300, seed=12)
    assert a["metadata"]["checksum"] == b["metadata"]["checksum"] != c["metadata"]["checksum"]
    cols = a["columns"]
    n = 300 + a["metadata"]["boundary_rows"]
    assert all(len(v) == n for v in cols.values())
    assert a["metadata"]["invariants"]["all_passed"] is True
    # Labels agree with the scalar API.
    i = 150 + a["metadata"]["boundary_rows"]
    price = qk.bs_price(cols["spot"][i], cols["strike"][i], cols["rate"][i], cols["volatility"][i],
                        cols["expiry"][i], bool(cols["is_call"][i]), cols["dividend_yield"][i])
    assert price == pytest.approx(cols["price"][i], abs=1e-12)
    # Same checksum as the Rust regression-lock test.
    locked = qk.make_dataset(rows=200, seed=123)
    assert locked["metadata"]["checksum"] == 1013679137848296004
    with pytest.raises(qk.QuantError):
        qk.make_dataset(rows=10, volatility=(1e-12, 1.0))


def test_thread_pool_setting():
    with pytest.raises(ValueError):
        qk.set_num_threads(0)
    try:
        qk.set_num_threads(4)
    except RuntimeError:
        pass  # pool was already initialised by an earlier parallel call


def test_mc_european_survives_overflowing_terminal_prices():
    # r=10, q=-10, T=50: terminal prices ~ e^1000 overflow, discounted prices do not.
    price, se = qk.mc_european(100, 100, 10.0, 0.2, 50.0, div_yield=-10.0, paths=100, seed=1)
    exact = qk.bs_price(100, 100, 10.0, 0.2, 50.0, True, -10.0)
    assert np.isfinite(price) and np.isfinite(se) and abs(price - exact) < 4 * se
    d = qk.mc_european_detailed(100.0, 100.0, 10.0, 0.2, 50.0, div_yield=-10.0, paths=100, seed=1)
    assert d["status"] == qk.STATUS["Ok"] and np.isfinite(d["price"])


def test_audit_extreme_risk_and_tree_regressions():
    assert qk.binomial_price(100., 100., 0., 100., 1., american=False, steps=100) == pytest.approx(100., abs=1e-8)
    for scale in (1e-200, 1e200):
        xs = np.array([.02, -.01, .03, -.02]) * scale
        assert qk.sortino_ratio(xs, 0., 1.) == pytest.approx(0.4472135954999579, abs=1e-12)
    maximum = np.finfo(float).max
    assert qk.historical_cvar(np.array([-maximum, maximum, maximum]), .1) / maximum == pytest.approx(-1/3)


def test_audit_surface_forward_overflow():
    surface = qk.VolSurface(100., [(50., [90., 100., 110.], [.2, .3, .4])], rate=10., div_yield=-10.)
    for strike, vol in [(90., .2), (100., .3), (110., .4)]:
        assert surface.vol(strike, 50.) == pytest.approx(vol, abs=1e-12)
    report = surface.check_arbitrage_sampled()
    assert report["evaluation_errors"] == 0
    assert isinstance(report["is_clean"], bool)


def test_dataset_metadata_can_replay_generation():
    dataset = qk.make_dataset(rows=17, seed=88, spot=123., volatility=(.1, .4), kinds="puts", latin_hypercube=False, include_boundary=False)
    replay = qk.make_dataset(**dataset["metadata"]["spec"])
    assert dataset["metadata"]["checksum"] == replay["metadata"]["checksum"]
    for column in dataset["columns"]:
        np.testing.assert_array_equal(dataset["columns"][column], replay["columns"][column])


def test_local_vol_surface_greeks_and_arbitrage_free_svi():
    flat = qk.VolSurface(100.0, [(0.25, [80.0, 100.0, 120.0], [0.22, 0.22, 0.22]), (1.0, [80.0, 100.0, 120.0], [0.22, 0.22, 0.22])], rate=0.03, div_yield=0.01)
    assert flat.local_vol(100.0, 0.5) == pytest.approx(0.22, abs=1e-10)

    skew = qk.VolSurface(100.0, [(1.0, [80.0, 90.0, 100.0, 110.0, 120.0], [0.30, 0.25, 0.20, 0.16, 0.14])])
    gs = skew.surface_greeks(100.0, 1.0, is_call=True, convention="sticky_strike")
    gd = skew.surface_greeks(100.0, 1.0, is_call=True, convention="sticky_delta")
    assert gd["delta"] > gs["delta"] + 0.01

    ks = np.array([-0.5, -0.3, -0.1, 0.0, 0.1, 0.3, 0.5])
    ws = np.array([0.18, 0.08, 0.025, 0.020, 0.026, 0.09, 0.20])
    fit = qk.svi_fit_arbitrage_free(ks, ws)
    assert fit["b"] * (1.0 + abs(fit["rho"])) < 4.0
    assert np.isfinite(fit["rmse"])


def test_black76_and_bachelier_models():
    c76 = qk.black76_price(102.5, 100.0, 0.04, 0.25, 0.75, is_call=True)
    assert qk.black76_implied_vol(c76, 102.5, 100.0, 0.04, 0.75, is_call=True) == pytest.approx(0.25, abs=1e-12)
    g76 = qk.black76_greeks(102.5, 100.0, 0.04, 0.25, 0.75, is_call=True)
    assert g76["rho"] == pytest.approx(-0.75 * c76, abs=1e-12)

    cn = qk.bachelier_price(-0.01, -0.005, 0.02, 0.008, 1.0, is_call=True)
    assert qk.bachelier_implied_vol(cn, -0.01, -0.005, 0.02, 1.0, is_call=True) == pytest.approx(0.008, abs=1e-12)
    gn = qk.bachelier_greeks(-0.01, -0.005, 0.02, 0.008, 1.0, is_call=True)
    assert 0.0 < gn["delta"] < 1.0 and gn["gamma"] > 0.0


def test_second_order_greeks_gex_and_var_backtest():
    g2 = qk.bs_second_order_greeks(105.0, 100.0, 0.04, 0.25, 0.75, is_call=True, div_yield=0.015)
    assert all(np.isfinite(v) for v in g2.values())

    gex = qk.dealer_gex(
        100.0,
        np.array([90.0, 100.0, 110.0]),
        np.array([0.25, 0.20, 0.22]),
        np.array([0.25, 0.25, 0.25]),
        np.array([1000.0, 500.0, 1200.0]),
        np.array([False, True, True]),
        rate=0.02,
    )
    assert gex["put_wall"] == 90.0 and gex["call_wall"] == 110.0
    assert 90.0 < gex["gamma_flip"] < 100.0

    r = np.full(100, 0.005)
    r[[10, 30, 50, 70, 90]] = -0.03
    rep = qk.backtest_var(r, np.full(100, 0.02), confidence=0.95, es_forecasts=np.full(100, 0.025))
    assert rep["exceedances"] == 5
    assert rep["kupiec_p_value"] == pytest.approx(1.0, abs=1e-12)
    assert rep["es_mean_exceedance_residual"] == pytest.approx(0.005, abs=1e-12)


def test_sabr_ssvi_and_exotics():
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    vols = np.array([qk.sabr_implied_vol(100.0, k, 1.0, 0.25, 0.5, -0.35, 0.45) for k in strikes])
    sfit = qk.sabr_fit(100.0, 1.0, strikes, vols, beta=0.5)
    assert sfit["rmse"] < 1e-5

    ks = [-0.4, -0.2, 0.0, 0.2, 0.4]
    ssvi = qk.ssvi_fit_arbitrage_free(
        [0.25, 1.0],
        [ks, ks],
        [[0.015, 0.012, 0.010, 0.011, 0.014], [0.055, 0.045, 0.040, 0.043, 0.052]],
    )
    assert ssvi["is_arbitrage_free"] is True

    van = qk.bs_price(100.0, 105.0, 0.04, 0.25, 1.0, is_call=True, div_yield=0.01)
    c_di = qk.barrier_price(100.0, 105.0, 0.04, 0.25, 1.0, 85.0, "down_and_in", 0.0, True, 0.01)
    c_do = qk.barrier_price(100.0, 105.0, 0.04, 0.25, 1.0, 85.0, "down_and_out", 0.0, True, 0.01)
    assert c_di + c_do == pytest.approx(van, abs=1e-12)

    geom = qk.asian_geometric_price(100.0, 100.0, 0.05, 0.25, 1.0, fixings=12, is_call=True)
    arith, se = qk.asian_arithmetic_mc(100.0, 100.0, 0.05, 0.25, 1.0, fixings=12, is_call=True, paths=10_000, seed=7)
    assert arith >= geom - 3.0 * se and se < 0.02

    lv = qk.ssvi_local_vol(0.0, 0.5, ssvi["rho"], ssvi["eta"], ssvi["gamma"], ssvi["expiries"], ssvi["thetas"])
    assert np.isfinite(lv) and lv > 0.0

    ds_smile = qk.make_smile_dataset(0.04, 0.4, -0.4, 0.0, 0.1, rows=200, seed=3, include_boundary=False)
    assert ds_smile["metadata"]["invariants"]["all_passed"] is True
    assert len(ds_smile["columns"]["price"]) == 200


def test_vectorized_batches_basket_polars_and_local_export(tmp_path):
    fwds = np.array([95.0, 100.0, 105.0])
    p76 = qk.black76_price_batch(fwds, 100.0, 0.03, 0.2, 1.0)
    iv76 = qk.black76_implied_vol_batch(p76, fwds, 100.0, 0.03, 1.0)
    np.testing.assert_allclose(iv76, 0.2, atol=1e-11)

    fn = np.array([-0.01, 0.0, 0.01])
    pn = qk.bachelier_price_batch(fn, 0.0, 0.02, 0.008, 1.0)
    ivn = qk.bachelier_implied_vol_batch(pn, fn, 0.0, 0.02, 1.0)
    np.testing.assert_allclose(ivn, 0.008, atol=1e-11)

    g2 = qk.bs_second_order_greeks_batch(fwds, 100.0, 0.03, 0.2, 1.0)
    assert g2["vanna"].shape == (3,) and np.all(np.isfinite(g2["volga"]))

    bp = qk.barrier_price_batch(fwds, 100.0, 0.03, 0.2, 1.0, 85.0, "down_and_out")
    assert bp.shape == (3,) and np.all(bp >= 0.0)

    mm = qk.basket_moment_matched_price([100.0, 100.0], [0.5, 0.5], [0.2, 0.3], [1.0, 0.4, 0.4, 1.0], 100.0, 0.05, 1.0)
    mc_p, mc_se = qk.basket_mc([100.0, 100.0], [0.5, 0.5], [0.2, 0.3], [1.0, 0.4, 0.4, 1.0], 100.0, 0.05, 1.0, paths=20_000, seed=7)
    assert abs(mc_p - mm) < 0.25 and mc_se > 0.0

    polars = pytest.importorskip("polars")
    from quantkit import export, polars_ext

    df = polars.DataFrame({
        "spot": [100.0, 100.0, 100.0],
        "strike": [90.0, 100.0, 110.0],
        "rate": [0.02, 0.02, 0.02],
        "volatility": [0.25, 0.20, 0.22],
        "expiry": [0.25, 0.25, 0.25],
        "open_interest": [1000.0, 500.0, 1200.0],
        "is_call": [False, True, True],
    })
    df_p = polars_ext.add_bs_price(df)
    assert "bs_price" in df_p.columns
    gex = polars_ext.chain_dealer_gex(df, 100.0, rate=0.02)
    assert gex["put_wall"] == 90.0 and gex["call_wall"] == 110.0

    ds = qk.make_dataset(rows=25, seed=1, include_boundary=False)
    paths = export.save_dataset(ds, tmp_path, name="local_test", fmt="parquet")
    assert paths["data"].exists() and paths["metadata"].exists()
