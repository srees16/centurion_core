"""Varsity Module 5 worked examples (docs/options/CONCEPTS.md, IDs M5.x.y)."""

import numpy as np
import pytest

from kite_connect.options import theory as t
from kite_connect.options.theory import BUY, CALL, PUT, SELL, Greeks

approx = pytest.approx


# ---- ch. 1 to 2: call basics
def test_m5_1_land_deal_and_stock_call():
    assert t.expiry_pnl(CALL, BUY, 500_000, 100_000, 1_000_000) == 400_000           # M5.1.1
    assert t.expiry_pnl(CALL, BUY, 500_000, 100_000, 300_000) == -100_000            # M5.1.2
    assert t.expiry_pnl(CALL, BUY, 500_000, 100_000, 500_000) == -100_000            # M5.1.3
    assert [t.expiry_pnl(CALL, BUY, 75, 5, s) for s in (85, 65, 75)] == [5, -5, -5]  # M5.1.4


def test_m5_2_jp_associates():
    lot = 8000
    assert 1.35 * lot == approx(10_800)                                               # M5.2.1
    cash = t.intrinsic_value(CALL, 32, 25) * lot
    profit = t.expiry_pnl(CALL, BUY, 25, 1.35, 32) * lot
    assert (cash, profit) == (approx(56_000), approx(45_200))                         # M5.2.2
    assert profit / (1.35 * lot) * 100 == approx(418.5, abs=0.05)


# ---- ch. 3 to 6: the four positions
def test_m5_3_long_call_bajaj():
    pnl = lambda s: t.expiry_pnl(CALL, BUY, 2050, 6.35, s)
    assert all(pnl(s) == approx(-6.35) for s in range(1990, 2051, 10))                 # M5.3.1
    assert [pnl(s) for s in (2060, 2070, 2080, 2090, 2100)] == approx([3.65, 13.65, 23.65, 33.65, 43.65])
    assert [pnl(s) for s in range(2051, 2060)] == approx(
        [-5.35, -4.35, -3.35, -2.35, -1.35, -0.35, 0.65, 1.65, 2.65])                   # M5.3.3
    assert [pnl(s) for s in (2023, 2072, 2055)] == approx([-6.35, 15.65, -1.35])       # M5.3.4
    be = t.breakeven(CALL, 2050, 6.35)
    assert be == approx(2056.35) and pnl(be) == approx(0)                               # M5.3.5


def test_m5_4_short_call():
    pnl = lambda s: t.expiry_pnl(CALL, SELL, 2050, 6.35, s)
    assert all(pnl(s) == approx(6.35) for s in range(1990, 2051, 10))                   # M5.4.1
    assert [pnl(s) for s in (2060, 2070, 2080, 2090, 2100)] == approx([-3.65, -13.65, -23.65, -33.65, -43.65])
    assert [pnl(s) for s in (2023, 2072, 2055)] == approx([6.35, -15.65, 1.35])        # M5.4.3 (PDF -15.56)
    assert [pnl(s) for s in range(2050, 2060)] == approx(
        [6.35, 5.35, 4.35, 3.35, 2.35, 1.35, 0.35, -0.65, -1.65, -2.65])                # M5.4.4
    assert t.breakeven(CALL, 2050, 6.35) == approx(2056.35)                             # M5.4.5
    spots = np.arange(1900, 2200, 7.0)                                                  # M5.4.6
    assert t.expiry_pnl(CALL, BUY, 2050, 6.35, spots) + pnl(spots) == approx(np.zeros_like(spots))


BN_SPOTS = (16195, 16510, 16825, 17140, 17455, 17770, 18085)


def test_m5_5_long_put_banknifty():
    assert [t.intrinsic_value(PUT, s, 18400) for s in BN_SPOTS] == [2205, 1890, 1575, 1260, 945, 630, 315]
    assert [t.expiry_pnl(PUT, BUY, 18400, 315, s) for s in BN_SPOTS] == [1890, 1575, 1260, 945, 630, 315, 0]
    assert all(t.expiry_pnl(PUT, BUY, 18400, 315, s) == -315 for s in (18400, 18715, 19030, 19345, 19660))
    assert [t.expiry_pnl(PUT, BUY, 18400, 315, s) for s in (16510, 19660)] == [1575, -315]   # M5.5.3
    assert t.breakeven(PUT, 18400, 315) == 18085                                             # M5.5.4
    assert t.expiry_pnl(PUT, BUY, 18400, 315, 17000) == 1085                                 # M5.5.5


def test_m5_6_short_put_mirrors():
    grid = BN_SPOTS + (18400, 18715, 19030, 19345, 19660)
    for s in grid:                                                                          # M5.6.1
        assert t.expiry_pnl(PUT, SELL, 18400, 315, s) == -t.expiry_pnl(PUT, BUY, 18400, 315, s)
    assert [t.expiry_pnl(PUT, SELL, 18400, 315, s) for s in (16510, 19660)] == [-1575, 315]
    assert t.breakeven(PUT, 18400, 315) == 18085                                            # M5.6.3


def test_m5_7_point_capture():
    assert 2 * 1000 == 2000 and 2 * 2000 == 4000                                            # M5.7.1, M5.7.2


# ---- ch. 8: moneyness
def test_m5_8_moneyness():
    assert t.intrinsic_value(CALL, 8070, 8050) == 20                                        # M5.8.1
    assert [t.intrinsic_value(CALL, 310, 280), t.intrinsic_value(PUT, 980, 1040),
            t.intrinsic_value(CALL, 918, 920), t.intrinsic_value(PUT, 88, 80)] == [30, 60, 0, 0]
    nifty = list(range(7100, 8701, 50))
    assert t.atm_strike(8060, nifty) == 8050                                                # M5.8.3
    assert [t.moneyness(CALL, 8060, k, nifty) for k in (7100, 7500, 8100, 8300)] == \
        ["DEEP ITM", "DEEP ITM", "OTM", "DEEP OTM"]                                         # M5.8.4
    assert t.intrinsic_value(CALL, 8060, 7100) == 960 and t.intrinsic_value(CALL, 8060, 7500) == 560
    assert [t.moneyness(CALL, 8060, k) for k in (7100, 7500, 8100, 8300)] == ["ITM", "ITM", "OTM", "OTM"]
    assert t.atm_strike(8202, nifty) == 8200                                                # M5.8.5
    assert [t.moneyness(PUT, 8200, k) for k in (7500, 8000, 8300, 8500)] == ["OTM", "OTM", "ITM", "ITM"]
    assert [t.intrinsic_value(PUT, 8200, k) for k in (8300, 8500)] == [100, 300]
    assert [t.intrinsic_value(PUT, 8202, k) for k in (8300, 8500)] == [98, 298]
    assert t.atm_strike(68.7, np.arange(60, 77.5, 2.5)) == 67.5                             # M5.8.6
    assert -t.expiry_pnl(CALL, BUY, 920, 15, 918) == 15                                     # M5.8.7


# ---- ch. 9 to 11: delta
@pytest.mark.parametrize("premium,delta,ds,expected", [
    (133, 0.55, 22, 145.1), (133, 0.55, -88, 84.6),                                          # M5.9.1, M5.9.2
    (128, -0.55, 42, 104.9), (128, -0.55, -38, 148.9),                                       # M5.9.4, M5.9.5
    (12, 0.05, 100, 17), (20, 0.25, 100, 45), (60, 0.5, 100, 110),                           # M5.10.1 to 3
    (105, 0.8, 100, 185), (210, 1.0, 100, 310), (450, 1.0, 30, 480),                         # M5.10.4, M5.10.5
])
def test_m5_9_10_delta_first_order(premium, delta, ds, expected):
    assert t.delta_gamma_step(premium, delta, 0.0, ds)[0] == approx(expected)


def test_m5_9_3_and_10_6_delta_effects():
    assert (0.05 * 100, 0.2 * 100) == (5, 20)                                                # M5.9.3
    bajaj = [(0.05, 3), (0.3, 7), (0.5, 12), (0.7, 22), (1.0, 75)]                            # M5.10.6
    new = [t.delta_gamma_step(p, d, 0, 30)[0] for d, p in bajaj]
    assert new == approx([4.5, 16, 27, 43, 105])
    assert [(n - p) / p * 100 for n, (_, p) in zip(new, bajaj)] == approx([50, 128.57, 125, 95.45, 40], abs=0.01)
    assert (17 - 12) / 12 * 100 == approx(41.67, abs=0.01)


def _pos_delta(items):
    return t.position_greeks((q, Greeks(delta=d)) for q, d in items).delta


def test_m5_11_position_delta():
    base = [(1, 0.7), (1, 0.5), (1, 0.05)]
    assert _pos_delta(base) == approx(1.25) and _pos_delta(base) * 50 == approx(62.5)        # M5.11.1
    assert _pos_delta(base + [(1, -1.0)]) == approx(0.25)                                    # M5.11.2
    assert _pos_delta(base + [(1, -1.0)]) * 50 == approx(12.5)
    assert _pos_delta(base + [(2, -1.0)]) == approx(-0.75)                                   # M5.11.3
    assert _pos_delta(base + [(2, -1.0)]) * 50 == approx(-37.5)
    assert _pos_delta([(1, 0.5), (1, -0.5)]) == approx(0)                                    # M5.11.4
    assert _pos_delta([(-1, 0.5), (1, -0.5)]) == approx(-1.0)                                # M5.11.5
    assert _pos_delta([(5, 1.0)]) == 5 and _pos_delta([(-5, -1.0)]) == 5                     # M5.11.6
    assert t.position_greeks([(1, Greeks(price=8000, delta=1.0))]).gamma == 0                # futures: delta 1, gamma 0


def test_m5_11_7_delta_as_probability_is_labelled():
    p = t.probability_itm(CALL, 8000, 8300, 20, 0.0552, 0.15)
    assert set(p) == {"n_d2", "delta_approx"}
    assert 0 < p["n_d2"] < p["delta_approx"] < 1         # N(d2) < N(d1) for a call
    assert t.black_scholes(CALL, 8000, 8300, 20, 0.0552, 0.15).delta == approx(p["delta_approx"])


# ---- ch. 12 to 13: gamma
def test_m5_13_delta_gamma_steps():
    p, d = t.delta_gamma_step(26, 0.3, 0.0025, 70)
    assert (p, d) == (approx(47), approx(0.475))                                             # M5.13.1
    p, d = t.delta_gamma_step(p, d, 0.0025, 70)
    assert (p, d) == (approx(80.25), approx(0.65))                                           # M5.13.2
    p, d = t.delta_gamma_step(p, d, 0.0025, -50)
    assert (p, d) == (approx(47.75), approx(0.525))                                          # M5.13.3
    assert t.delta_gamma_step(0, -0.5, 0.004, 10)[1] == approx(-0.46)                        # M5.13.4
    assert t.delta_gamma_step(0, -0.5, 0.004, -10)[1] == approx(-0.54)
    new_delta = t.delta_gamma_step(0, 0.5, 0.005, 70)[1]                                     # M5.13.5
    assert 10 * 0.5 == 5 and 10 * new_delta == approx(8.5)
    assert t.black_scholes(CALL, 8000, 8000, 10, 0.06, 0.15).gamma == \
        approx(t.black_scholes(PUT, 8000, 8000, 10, 0.06, 0.15).gamma)                       # same for calls and puts


# ---- ch. 14: theta
def test_m5_14_time_value_and_decay():
    assert [t.intrinsic_value(CALL, 8423, 8350), t.intrinsic_value(CALL, 8423, 8450),
            t.intrinsic_value(PUT, 8423, 8400), t.intrinsic_value(PUT, 8423, 8450)] == [73, 0, 0, 27]
    assert t.time_value(99.4, CALL, 8531, 8600) == approx(99.4)                              # M5.14.2
    assert t.time_value(87.9, CALL, 8537.9, 8600) == approx(87.9) and 99.4 - 87.9 == approx(11.5)
    assert (t.intrinsic_value(CALL, 8514.5, 8450), t.time_value(160, CALL, 8514.5, 8450)) == (approx(64.5), approx(95.5))
    assert t.time_value(0.30, CALL, 179.6, 190) == approx(0.30)                              # M5.14.5
    assert 2.75 - 0.05 == approx(2.70)                                                       # M5.14.6
    assert 54 - 3 * 0.75 == approx(51.75) and 54 - 51.75 == approx(2.25)                     # M5.14.7


# ---- ch. 15 to 17: volatility and ranges
def test_m5_15_mean_sd_and_simple_range():
    billy, mike = [20, 23, 21, 24, 19, 23], [45, 13, 18, 12, 26, 19]
    m, sd = t.mean_sd(billy)
    assert (sum(billy), m, sd ** 2, sd) == (130, approx(21.67, abs=0.005), approx(3.22, abs=0.005), approx(1.79, abs=0.01))
    m2, sd2 = t.mean_sd(mike)
    assert (sum(mike), m2, sd2) == (133, approx(22.17, abs=0.005), approx(11.19, abs=0.005))
    assert (21.6 - sd, 21.6 + sd) == (approx(19.81, abs=0.01), approx(23.39, abs=0.01))     # M5.15.3, PDF mean 21.6
    assert (m2 - sd2, m2 + sd2) == (approx(10.98, abs=0.01), approx(33.36, abs=0.01))         # PDF 33.34 from SD 11.18
    assert t.price_range(8547, 0.165, method="simple") == (approx(7136.7, abs=0.05), approx(9957.3, abs=0.05))
    assert t.price_range(2585, 0.27, method="simple") == (approx(1887.05), approx(3282.95))  # M5.15.5


WIPRO = [558.75, 570.9, 576.85, 551.05, 557.05, 550.75, 544.4, 536, 548.65, 549.55, 551.4, 552.65, 548.05, 542.95]


def test_m5_16_log_returns_and_annualisation():
    r = t.log_returns(WIPRO) * 100                                                            # M5.16.1
    assert list(np.round(r, 2)) == approx([2.15, 1.04, -4.58, 1.08, -1.14, -1.16, -1.56, 2.33, 0.16, 0.34, 0.23, -0.84, -0.93])
    assert t.annualize_vol(0.0147, 365) == approx(0.2808, abs=5e-5)                                # M5.16.2
    assert t.deannualize_vol(0.255, 365) == approx(0.0133, abs=5e-5)                              # M5.16.3


def test_m5_17_lognormal_ranges():
    assert t.price_range(8337, 0.1661, 0.0966, 1, "lognormal") == (approx(7777, abs=1), approx(10841, abs=1))
    assert t.price_range(8337, 0.1661, 0.0966, 2, "lognormal") == (approx(6587, abs=1), approx(12800, abs=1))
    assert t.price_range(8337, 0.0573, 0.0115, 1, "lognormal") == (approx(7963, abs=1), approx(8930, abs=1))
    assert t.price_range(8337, 0.0573, 0.0115, 2, "lognormal") == (approx(7520, abs=1), approx(9457, abs=1))
    assert t.annualize_vol(0.01046, 252) == approx(0.1660, abs=1e-4)                         # M5.17.4
    assert t.period_vol(0.01046, 30) == approx(0.0573, abs=1e-4)
    assert [t.sd_coverage(k) for k in (1, 2, 3)] == approx([0.6827, 0.9545, 0.9973], abs=1e-4)


# ---- ch. 18: applications
def test_m5_18_writing_range_and_strikes():
    lo, hi = t.expected_range(8462, 0.0089, 16, 0.0004)[1]
    assert (lo, hi) == (approx(8214, abs=1), approx(8818, abs=1))                             # M5.18.1
    chain = [8600, 8650, 8700, 8750, 8800, 8850, 8900, 8950]
    picks = t.sd_writing_strikes(8462, 0.0089, 16, chain, CALL, k=1, mean_daily=0.0004)
    assert picks[:2] == [8850, 8900] and min(picks) >= 8850                                   # M5.18.2
    assert 7.45 * 25 == approx(186.25) and 186.25 / 12_000 * 100 == approx(1.55, abs=0.01)    # M5.18.3
    cap = 500_000
    assert (0.35 * cap, 0.40 * cap, 0.25 * cap, 0.35 * 0.25 * cap) == (175_000, 200_000, 125_000, 43_750)
    assert t.writing_sd_multiple(16) is None and t.writing_sd_multiple(10) == 2 and t.writing_sd_multiple(4) == 1


def test_m5_18_volatility_stop_and_rrr():
    assert t.period_vol(0.018, 5) == approx(0.0402, abs=5e-5)                                 # M5.18.5
    assert t.volatility_stop_loss(395, 0.018, 5) == approx(379.1, abs=0.05)
    assert t.volatility_stop_loss(395, 0.018, 5, SELL) == approx(410.9, abs=0.05)
    assert 417 - 395 == 22                                                                    # M5.18.6 (PDF 32)
    assert t.risk_reward(395, 417, 385) == approx(2.2) and t.risk_reward(395, 417, 375) == approx(1.1)


# ---- ch. 19 to 20: vega, cone
def test_m5_19_20_vega_and_cone():
    assert 0.15 * 1 == 0.15                                                                   # M5.19.1
    cone = t.cone_stats([41, 38, 33, 28, 28, 41, 26, 22, 56, 19, 13, 34, 17, 41, 21])         # M5.20.1
    assert cone["max"] == 56 and cone["min"] == 13 and cone["mean"] == approx(30.5, abs=0.05)
    assert (cone["plus1"], cone["plus2"], cone["minus1"], cone["minus2"]) == \
        (approx(42.1, abs=0.05), approx(53.7, abs=0.05), approx(19.0, abs=0.05), approx(7.4, abs=0.05))
    assert t.black_scholes(PUT, 7794.05, 6800, 13, 0.0725, 0.4145).price == approx(8.6, abs=0.5)   # M5.20.2


def test_m5_20_3_directional_properties():
    vegas = [t.black_scholes(CALL, 8000, 8000, d, 0.06, 0.15).vega for d in (30, 15, 5)]
    assert vegas[0] > vegas[1] > vegas[2]
    gammas = [t.black_scholes(CALL, 8000, 8000, d, 0.06, 0.15).gamma for d in (30, 15, 5, 1)]
    assert gammas == sorted(gammas)
    assert t.black_scholes(CALL, 8000, 8800, 20, 0.06, 0.40).delta > t.black_scholes(CALL, 8000, 8800, 20, 0.06, 0.10).delta


def test_m5_20_volatility_cone_from_prices():
    rng = np.random.default_rng(7)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    cone = t.volatility_cone(prices, windows=(10, 30, 90), days_per_year=365)
    assert set(cone) == {10, 30, 90}
    for row in cone.values():
        assert row["min"] <= row["mean"] <= row["max"] and row["minus1"] < row["mean"] < row["plus1"]
        assert 0.1 < row["mean"] < 0.3          # 1% daily x sqrt(365) ~ 19%


# ---- ch. 21: Black-Scholes, IV, parity
def test_m5_21_1_icici_calculator():
    c = t.black_scholes(CALL, 272.7, 280, 1, 0.074769, 0.4355)
    p = t.black_scholes(PUT, 272.7, 280, 1, 0.074769, 0.4355)
    assert (c.price, p.price) == (approx(0.39, abs=0.005), approx(7.63, abs=0.005))
    assert (c.delta, p.delta) == (approx(0.127, abs=0.001), approx(-0.873, abs=0.001))
    assert c.gamma == approx(0.0336, abs=1e-4) and c.vega == approx(0.030, abs=0.001)
    assert (c.theta, p.theta) == (approx(-0.656, abs=0.001), approx(-0.598, abs=0.001))
    assert (c.rho, p.rho) == (approx(0.001, abs=0.0005), approx(-0.007, abs=0.0005))


def test_m5_21_2_iv_round_trip_and_bounds():
    price = t.black_scholes(CALL, 272.7, 280, 1, 0.074769, 0.4355).price
    assert t.implied_volatility(CALL, price, 272.7, 280, 1, 0.074769) == approx(0.4355, abs=1e-4)
    for ty in (CALL, PUT):
        px = t.black_scholes(ty, 7485, 7600, 16, 0.0725, 0.18).price
        assert t.implied_volatility(ty, px, 7485, 7600, 16, 0.0725) == approx(0.18, abs=1e-6)
    assert t.implied_volatility(PUT, 80, 7485, 7600, 16, 0.0725) is None      # below K e^-rT - S = 90.9
    assert t.implied_volatility(CALL, 5, 7485, 7600, 0, 0.0725) is None       # no time left


def test_m5_21_3_4_put_call_parity():
    for s in (1100, 1350):                                                   # M5.21.3: put + share = call + cash
        a = t.intrinsic_value(PUT, s, 1200) + s
        b = t.intrinsic_value(CALL, s, 1200) + 1200
        assert a == b == max(s, 1200)
    c = t.black_scholes(CALL, 272.7, 280, 1, 0.074769, 0.4355).price         # M5.21.4
    p = t.black_scholes(PUT, 272.7, 280, 1, 0.074769, 0.4355).price
    assert t.parity_residual(c, p, 272.7, 280, 1, 0.074769) == approx(0, abs=1e-9)
    c2 = t.black_scholes(CALL, 7485, 7400, 16, 0.0725, 0.18, dividend=0.012).price   # any strike, with q
    p2 = t.black_scholes(PUT, 7485, 7400, 16, 0.0725, 0.18, dividend=0.012).price
    assert t.parity_residual(c2, p2, 7485, 7400, 16, 0.0725, 0.012) == approx(0, abs=1e-9)


def test_black_scholes_at_expiry_is_intrinsic():
    g = t.black_scholes(CALL, 8100, 8000, 0, 0.06, 0.2)
    assert (g.price, g.delta, g.gamma) == (100, 1.0, 0.0)
    assert t.black_scholes(PUT, 8100, 8000, 0, 0.06, 0.2).price == 0


# ---- ch. 22 to 23: buying strikes and case studies
def test_m5_23_case_studies():
    assert (52 - 45.75) == approx(6.25) and (52 - 45.75) * 500 == approx(3125)                # M5.23.1 (PDF 7)
    assert (203 + 176) - (191 + 178) == 10                                                     # M5.23.2
    assert (48 + 47) - (55 + 20) == 20                                                         # M5.23.3
    assert 41.5 - 18.9 == approx(22.6) and (41.5 - 18.9) / 18.9 * 100 == approx(119.6, abs=0.05)


# ---- the Greeks transcript (tracker GK1): Part 33's call, S = K = 100, one year, r = 5%, sigma = 20%
PART33 = (100.0, 100.0, 365, 0.05, 0.20)


def test_gk1_part33_greeks_as_the_video_quotes_them():
    """'A $1 rise lifts delta from 0.64 to about 0.66.  One day costs the call about 1.8 cents, and one
    volatility point adds about 38 cents.'  Calendar-day theta: per trading day (252) it would be 2.5 cents."""
    g = t.black_scholes(CALL, *PART33)
    up = t.black_scholes(CALL, PART33[0] + 1, *PART33[1:])
    assert g.price == approx(10.4506, abs=1e-4) and g.delta == approx(0.6368, abs=1e-4)
    assert round(g.delta, 2) == 0.64 and round(up.delta, 2) == 0.66
    assert g.gamma == approx(0.01876, abs=1e-5)                    # delta moves ~0.019 per $1
    assert round(-g.theta, 3) == 0.018                              # 1.757 cents a calendar day
    assert round(g.vega, 2) == 0.38                                 # 37.5 cents a volatility point
    assert g.rho == approx(0.5323, abs=1e-4)                        # not quoted in the video: 53 cents a rate point


def _reprice(option_type, s, k, days, r, v, q):
    """Each Greek by central differences of the price alone ('pricing it again with Black-Scholes')."""
    p = lambda **c: t.black_scholes(option_type, c.get("s", s), k, c.get("days", days), c.get("r", r),
                                    c.get("v", v), q).price
    hs, hd, hv, hr = s * 1e-4, 0.01, 1e-5, 1e-5
    return {"delta": (p(s=s + hs) - p(s=s - hs)) / (2 * hs),
            "gamma": (p(s=s + 10 * hs) - 2 * p() + p(s=s - 10 * hs)) / (10 * hs) ** 2,   # 0.1% of spot
            "theta": (p(days=days - hd) - p(days=days + hd)) / (2 * hd),               # per calendar day
            "vega": (p(v=v + hv) - p(v=v - hv)) / (2 * hv) / 100,                       # per volatility point
            "rho": (p(r=r + hr) - p(r=r - hr)) / (2 * hr) / 100}                        # per rate point


def test_gk1_every_greek_is_confirmed_by_repricing():
    """Seeded grid of calls and puts (spot 70-130% of the strike, 5 days to 2 years, rates 0-10%, volatility
    8-80%, dividend yields 0-3%): each analytic Greek equals the repriced one."""
    rng = np.random.default_rng(33)
    for _ in range(300):
        option_type = CALL if rng.random() < 0.5 else PUT
        k = 100.0
        s, days = k * rng.uniform(0.7, 1.3), int(rng.integers(5, 731))
        r, v, q = rng.uniform(0.0, 0.10), rng.uniform(0.08, 0.80), rng.uniform(0.0, 0.03)
        g, fd = t.black_scholes(option_type, s, k, days, r, v, q), _reprice(option_type, s, k, days, r, v, q)
        for name, value in fd.items():
            assert getattr(g, name) == approx(value, rel=2e-3, abs=2e-6), (name, option_type, s, days, r, v, q)


def test_gk1_signs_the_video_states_and_where_they_stop_holding():
    """Vega is positive for calls and puts; a call's rho is positive ('the strike you pay later is worth less
    today') and a put's negative; theta is a daily loss for a call without dividends, but a deep in-the-money
    European put can gain with time (the video speaks of calls).  Gamma is the same for both."""
    for s in (80.0, 100.0, 120.0):
        c, p = t.black_scholes(CALL, s, 100, 90, 0.065, 0.2), t.black_scholes(PUT, s, 100, 90, 0.065, 0.2)
        assert c.vega > 0 and p.vega > 0 and c.rho > 0 and p.rho < 0 and c.theta < 0
        assert c.gamma == approx(p.gamma) and c.vega == approx(p.vega)
    assert t.black_scholes(PUT, 50, 100, 365, 0.10, 0.15).theta > 0


def test_gk1_large_gamma_means_the_delta_hedge_ages_fast():
    """'A large gamma means a delta hedge goes out of date quickly': the delta drift over a small move is
    gamma x the move, and near expiry at the money gamma (so the drift) is many times larger."""
    for days in (90, 5):
        g = t.black_scholes(CALL, 100, 100, days, 0.065, 0.2)
        moved = t.black_scholes(CALL, 100.5, 100, days, 0.065, 0.2)
        assert moved.delta - g.delta == approx(g.gamma * 0.5, rel=0.02)
    assert t.black_scholes(CALL, 100, 100, 5, 0.065, 0.2).gamma > 4 * t.black_scholes(CALL, 100, 100, 90, 0.065, 0.2).gamma


def test_gk1_zero_volatility_with_time_left_is_the_discounted_forward():
    """With no volatility the outcome is certain: Part 33's call is worth S - K e^-rT = 4.88 (before GK1's fix,
    the intrinsic at spot: 0), with delta 1, theta -r K e^-rT a year and rho K T e^-rT; its put is worth 0."""
    s, k, days, r, _ = PART33
    c, p = t.black_scholes(CALL, s, k, days, r, 0.0), t.black_scholes(PUT, s, k, days, r, 0.0)
    disc = k * np.exp(-r)
    assert c.price == approx(s - disc) and c.price == approx(4.8771, abs=1e-4)
    assert (c.delta, c.gamma, c.vega) == (1.0, 0.0, 0.0)
    assert c.theta == approx(-r * disc / 365) and c.rho == approx(disc / 100)
    assert p == Greeks()
    deep_put = t.black_scholes(PUT, 80, 100, 365, 0.05, 0.0, dividend=0.02)
    assert deep_put.price == approx(100 * np.exp(-0.05) - 80 * np.exp(-0.02)) and deep_put.theta > 0
    assert t.black_scholes(CALL, 100, 100, 365, 0.0, 0.0) == Greeks()               # exactly at the money forward
    assert t.probability_itm(CALL, s, k, days, r, 0.0)["n_d2"] == 1.0              # the forward, 105.13, is above
    assert t.probability_itm(PUT, s, k, days, r, 0.0)["n_d2"] == 0.0
    assert t.black_scholes(CALL, 8100, 8000, 0, 0.06, 0.0).price == 100              # at expiry: still spot


def test_gk1_zero_volatility_is_the_formulas_limit():
    """Seeded: away from the money forward, the zero-volatility branch equals the analytic formulas at a
    vanishing volatility, for calls and puts, with rates and dividends."""
    rng = np.random.default_rng(34)
    checked = 0
    for _ in range(400):
        option_type = CALL if rng.random() < 0.5 else PUT
        s, days = 100 * rng.uniform(0.6, 1.4), int(rng.integers(1, 731))
        r, q = rng.uniform(0.0, 0.10), rng.uniform(0.0, 0.04)
        forward_gap = np.log(s / 100) + (r - q) * days / 365
        if abs(forward_gap) < 1e-3:
            continue
        zero, tiny = t.black_scholes(option_type, s, 100, days, r, 0.0, q), t.black_scholes(option_type, s, 100, days, r, 1e-7, q)
        for name in ("price", "delta", "gamma", "theta", "vega", "rho"):
            assert getattr(zero, name) == approx(getattr(tiny, name), abs=1e-9), (name, option_type, s, days, r, q)
        checked += 1
    assert checked > 350


# ---- Shreve, "Stochastic Calculus and Finance" (Chalasani & Jha notes, 1997; research_inbox/stochastic.pdf)
#      An independent binomial pricer reproduces the notes' worked examples, then converges to black_scholes.

def _risk_neutral(u: float, d: float, growth: float) -> float:
    """p~ = (1 + r - d) / (u - d), eq. (1.8); the model needs d < 1 + r < u, eq. (1.2), or it admits arbitrage."""
    if not 0 < d < growth < u:
        raise ValueError(f"no-arbitrage condition d < 1 + r < u fails: d={d}, 1+r={growth}, u={u}")
    return (growth - d) / (u - d)


def _tree(s0, u, d, r, n, payoff, american=False):
    """Recombining tree, backward induction (ch. 4.1); American: the larger of holding and exercising (ch. 5.1)."""
    p = _risk_neutral(u, d, 1 + r)
    v = payoff(s0 * u ** np.arange(n, -1, -1) * d ** np.arange(0, n + 1))
    for k in range(n - 1, -1, -1):
        v = (p * v[:-1] + (1 - p) * v[1:]) / (1 + r)
        if american:
            v = np.maximum(v, payoff(s0 * u ** np.arange(k, -1, -1) * d ** np.arange(0, k + 1)))
    return float(v[0])


def _paths(s0, u, d, r, n, payoff_of_path, p_market=None):
    """Every coin-toss path (ch. 2): risk-neutral, or with market probabilities and the state price
    zeta_n = (1 + r)^-n Z_n (ch. 9.3)."""
    from itertools import product

    p = _risk_neutral(u, d, 1 + r)
    total = 0.0
    for moves in product((u, d), repeat=n):
        path = s0 * np.cumprod((1.0,) + moves)
        heads = sum(m == u for m in moves)
        q_tilde = p ** heads * (1 - p) ** (n - heads)
        if p_market is None:
            total += q_tilde * payoff_of_path(path) / (1 + r) ** n
        else:
            prob = p_market ** heads * (1 - p_market) ** (n - heads)
            total += prob * (q_tilde / prob) / (1 + r) ** n * payoff_of_path(path)
    return total


def test_shreve_binomial_examples_are_reproduced():
    call, put = (lambda k: (lambda s: np.maximum(s - k, 0.0))), (lambda k: (lambda s: np.maximum(k - s, 0.0)))
    assert _tree(50, 2, 0.5, 0.25, 1, call(50)) == approx(20.0)                       # Ex. 3.1, p. 59
    assert _tree(4, 2, 0.5, 0.25, 2, call(5)) == approx(1.76)                         # Ex. 4.2, p. 68
    assert _tree(8, 2, 0.5, 0.25, 1, call(5)) == approx(4.40)                         # its V1(H)
    assert _tree(4, 2, 0.5, 0.25, 2, put(5), american=True) == approx(1.36)           # Ex. 5.1, p. 78
    assert _tree(2, 2, 0.5, 0.25, 1, put(5), american=True) == approx(3.00)           # v1(2): exercise
    assert _tree(8, 2, 0.5, 0.25, 1, put(5), american=True) == approx(0.40)           # v1(8)
    assert _tree(4, 2, 0.5, 0.25, 2, put(5)) == approx(0.96)                          # the European put, ch. 9.3
    def lookback(path):                                                               # Ex. 4.1, p. 67
        return max(float(np.max(path)) - 5.0, 0.0)
    assert _paths(4, 2, 0.5, 0.25, 2, lookback) == approx(2.24)
    assert _paths(4, 2, 0.5, 0.25, 2, lambda path: max(path[-1] - 5.0, 0.0), p_market=1 / 3) == approx(1.76)
    with pytest.raises(ValueError, match="no-arbitrage"):                             # eq. (1.2) is enforced
        _tree(4, 2, 0.5, 1.5, 2, call(5))


def _crr(option_type, s, k, days, r, sigma, q, n, days_per_year=365):
    """u = e^(sigma sqrt dt), d = 1/u: the binomial model whose limit is the lognormal (ch. 13.10, Thm 10.42)."""
    dt = days / days_per_year / n
    u = np.exp(sigma * np.sqrt(dt))
    p, disc = _risk_neutral(u, 1 / u, np.exp((r - q) * dt)), np.exp(-r * dt)
    st = s * u ** np.arange(n, -n - 1, -2.0)
    v = np.maximum(st - k, 0.0) if option_type == CALL else np.maximum(k - st, 0.0)
    for _ in range(n):
        v = disc * (p * v[:-1] + (1 - p) * v[1:])
    return float(v[0])


@pytest.mark.parametrize("option_type, s, k, days, r, sigma, q", [
    (CALL, 100, 100, 30, 0.065, 0.18, 0.012), (PUT, 100, 110, 90, 0.05, 0.25, 0.0),
    (CALL, 7485, 7400, 16, 0.0725, 0.20, 0.012), (PUT, 272.7, 280, 45, 0.07, 0.35, 0.0)])
def test_the_binomial_limit_is_black_scholes(option_type, s, k, days, r, sigma, q):
    """Thm 10.42: the binomial price converges to the Black-Scholes one; averaging n and n + 1 steps removes
    the odd-even oscillation."""
    bs = t.black_scholes(option_type, s, k, days, r, sigma, q).price
    err = {n: 0.5 * (_crr(option_type, s, k, days, r, sigma, q, n) + _crr(option_type, s, k, days, r, sigma, q, n + 1))
           - bs for n in (50, 2000)}
    assert abs(err[2000]) <= 1e-5 * s
    assert abs(err[2000]) < abs(err[50])


def test_black_scholes_solves_its_pde():
    """Ch. 15.6 / 16.6 with a dividend yield: theta + (r - q) S delta + 1/2 sigma^2 S^2 gamma = r V, from the
    module's own Greeks (theta is per calendar day), on a seeded grid of calls and puts."""
    rng = np.random.default_rng(15)
    for _ in range(500):
        option_type = CALL if rng.random() < 0.5 else PUT
        s, k, days = rng.uniform(50, 150), rng.uniform(60, 140), int(rng.integers(1, 366))
        r, q, sigma = rng.uniform(0.0, 0.10), rng.uniform(0.0, 0.04), rng.uniform(0.05, 0.8)
        g = t.black_scholes(option_type, s, k, days, r, sigma, q)
        residual = g.theta * 365 + (r - q) * s * g.delta + 0.5 * sigma ** 2 * s ** 2 * g.gamma - r * g.price
        assert residual == approx(0.0, abs=1e-9 * max(1.0, s)), (option_type, s, k, days, r, q, sigma)


def test_touch_is_twice_the_finish_without_drift():
    """Reflection principle (ch. 13.14, ch. 25.2): with no drift in the log price (r - q = sigma^2 / 2), the
    chance of touching a level is exactly twice the chance of finishing beyond it."""
    s, sigma, r, q, days = 100.0, 0.2, 0.05, 0.03, 90
    assert t.probability_touch(s, 112, days, r, sigma, q) == approx(
        2 * t.probability_itm(CALL, s, 112, days, r, sigma, q)["n_d2"], rel=1e-12)
    assert t.probability_touch(s, 88, days, r, sigma, q) == approx(
        2 * t.probability_itm(PUT, s, 88, days, r, sigma, q)["n_d2"], rel=1e-12)


@pytest.mark.parametrize("s, barrier, days, r, sigma, q", [
    (100.0, 110.0, 60, 0.065, 0.25, 0.0), (100.0, 90.0, 60, 0.065, 0.25, 0.0),
    (100.0, 105.0, 30, 0.30, 0.15, 0.0), (7400.0, 7000.0, 30, 0.065, 0.14, 0.012)])
def test_touch_with_drift_matches_simulated_daily_closes(s, barrier, days, r, sigma, q):
    """Ch. 25.3's first passage with drift, watched at each daily close (Broadie-Glasserman-Kou), against
    100,000 simulated paths of daily closes; the continuous barrier is touched more often."""
    rng = np.random.default_rng(25)
    dt = 1.0 / 365
    x = np.cumsum((r - q - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((100_000, days)), axis=1)
    level = np.log(barrier / s)
    simulated = float(((x.max(axis=1) >= level) if barrier > s else (x.min(axis=1) <= level)).mean())
    daily = t.probability_touch(s, barrier, days, r, sigma, q, monitor_every_days=1.0)
    assert daily == approx(simulated, abs=0.006)
    assert t.probability_touch(s, barrier, days, r, sigma, q) > daily


def test_touch_limits_and_order():
    rng = np.random.default_rng(13)
    for _ in range(300):
        s, days = 100 * rng.uniform(0.7, 1.3), int(rng.integers(1, 366))
        r, q, sigma = rng.uniform(0.0, 0.10), rng.uniform(0.0, 0.04), rng.uniform(0.05, 0.8)
        for barrier, option_type in ((s * rng.uniform(1.01, 1.5), CALL), (s * rng.uniform(0.5, 0.99), PUT)):
            touch = t.probability_touch(s, barrier, days, r, sigma, q)
            assert 0.0 <= touch <= 1.0
            assert touch >= t.probability_itm(option_type, s, barrier, days, r, sigma, q)["n_d2"] - 1e-12
            assert t.probability_touch(s, barrier, days + 30, r, sigma, q) >= touch          # a distribution in T
    assert t.probability_touch(100, 100, 30, 0.065, 0.2) == 1.0                       # already there
    assert t.probability_touch(100, 110, 0, 0.065, 0.2) == 0.0                        # no time left
    assert t.probability_touch(100, 101, 365, 0.065, 0.0) == 1.0                      # the forward gets there
    assert t.probability_touch(100, 99, 365, 0.065, 0.0) == 0.0                       # and never comes down


@pytest.mark.parametrize("call", [
    lambda: t.black_scholes(CALL, float("nan"), 100, 30, 0.065, 0.2),
    lambda: t.black_scholes(CALL, 100, 100, 30, 0.065, float("nan")),
    lambda: t.black_scholes(CALL, 100, 100, float("nan"), 0.065, 0.2),
    lambda: t.black_scholes(CALL, 100, 100, 30, float("nan"), 0.2),
    lambda: t.black_scholes(CALL, 100, 100, 30, 0.065, float("inf")),
    lambda: t.black_scholes(CALL, float("inf"), 100, 30, 0.065, 0.2),
    lambda: t.black_scholes(CALL, 100, 100, 30, 0.065, -0.2),                           # was priced as sigma 0
    lambda: t.black_scholes(CALL, 100, 100, 30, 6.5, 0.2),                              # a percent for a decimal
    lambda: t.black_scholes(CALL, 100, 100, 30, 0.065, 0.2, dividend=1.2),
    lambda: t.black_scholes(CALL, 100, 100, 30, 0.065, 0.2, days_per_year=0),
    lambda: t.probability_itm(CALL, 100, 100, 30, 0.065, float("nan")),
    lambda: t.implied_volatility(CALL, float("nan"), 100, 100, 30, 0.065),             # was a solver error
    lambda: t.implied_volatility(CALL, float("inf"), 100, 100, 30, 0.065),             # was None
    lambda: t.implied_volatility(CALL, 5.0, float("nan"), 100, 30, 0.065),
    lambda: t.parity_residual(float("nan"), 1.0, 100, 100, 30, 0.065),
    lambda: t.probability_touch(100, float("nan"), 30, 0.065, 0.2),
    lambda: t.probability_touch(100, 110, 30, 0.065, 0.2, monitor_every_days=0.0)])
def test_bad_numbers_are_refused_not_priced(call):
    """Fail loudly: a NaN, an infinity, a negative volatility or a rate as a percent no longer comes back as a
    NaN price or Greek that the next sum spreads."""
    with pytest.raises(ValueError):
        call()


def test_valid_edges_are_still_priced():
    assert t.black_scholes(CALL, 100, 90, 0, 0.065, 0.2).price == 10.0                  # expiry: intrinsic
    assert t.black_scholes(PUT, 100, 120, 30, -0.005, 0.0).price > 0                   # a negative rate, no volatility
    assert t.implied_volatility(CALL, 0.0, 100, 100, 30, 0.065) is None                 # no price: no IV, as before
    assert t.implied_volatility(CALL, 5.0, 100, 100, 0, 0.065) is None                  # no time: no IV, as before


# ---- Taleb, Dynamic Hedging (1997), tracker DH1: the book's tables as known answers

_DH_VOLS = (10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160, 180)
_DH_TABLE_7_4 = {                     # 180 days, spot = forward = 100, no carry; deltas printed to 2 places
    (PUT, 90): (-.06, -.15, -.21, -.27, -.30, -.32, -.32, -.32, -.31, -.29, -.27, -.26, -.24),
    (CALL, 110): (.09, .20, .27, .36, .42, .46, .49, .54, .59, .62, .65, .68, .71),
    (CALL, 90): (.94, .85, .79, .73, .70, .68, .68, .68, .69, .71, .73, .74, .76),
}


@pytest.mark.parametrize("option_type, strike", list(_DH_TABLE_7_4))
def test_dh_table_7_4_deltas_across_volatility(option_type, strike):
    """Table 7.4 (p. 129): the delta of an out-of-the-money option first rises with volatility, then falls back;
    every printed value within its rounding (365-day year)."""
    for vol, printed in zip(_DH_VOLS, _DH_TABLE_7_4[(option_type, strike)]):
        assert t.black_scholes(option_type, 100, strike, 180, 0.0, vol / 100).delta == approx(printed, abs=0.005)


def test_dh_table_7_1_and_chapter_18_bets():
    """Table 7.1 (p. 119, one month, 15.7%): deltas .824 and .198.  Ch. 18: a 105 bet over 100 days at 15.7% is
    worth 26% European (p. 296).  For the American one the book prints 51% (p. 296) and 54.7% (p. 298): our
    daily-watched touch is 50.1%, the continuous one 53.9%; "roughly twice" the European (note 1, p. 487)."""
    assert t.black_scholes(CALL, 100, 96, 30, 0.0, 0.157).delta == approx(0.824, abs=5e-4)
    assert t.black_scholes(CALL, 100, 104, 30, 0.0, 0.157).delta == approx(0.198, abs=5e-4)
    european = t.probability_itm(CALL, 100, 105, 100, 0.0, 0.157)["n_d2"]
    assert european == approx(0.26, abs=0.005)
    daily = t.probability_touch(100, 105, 100, 0.0, 0.157, monitor_every_days=1.0)
    continuous = t.probability_touch(100, 105, 100, 0.0, 0.157)
    assert daily == approx(0.51, abs=0.01) and continuous == approx(0.547, abs=0.01)
    assert 1.8 < continuous / european < 2.1


def test_dh_vega_is_sigma_t_s_squared_gamma():
    """Ch. 9 (p. 150): vega = sigma t S^2 gamma for any option under Black-Scholes, carry or not (our vega is per
    volatility point, so x 100)."""
    rng = np.random.default_rng(9)
    for _ in range(200):
        s, k, days = rng.uniform(50, 150), rng.uniform(50, 150), int(rng.integers(5, 700))
        r, q, sigma = rng.uniform(0, 0.1), rng.uniform(0, 0.05), rng.uniform(0.05, 1.0)
        g = t.black_scholes(CALL, s, k, days, r, sigma, q)
        assert g.vega * 100 == approx(sigma * days / 365 * s * s * g.gamma, rel=1e-9, abs=1e-12)


def test_dh_forward_volatility_reproduces_table_9_3_and_refuses_a_calendar_arbitrage():
    """Ch. 9: 17% (90 days) and 15.5% (180 days) leave 13.84% between them (p. 155); Table 9.3 (p. 156); ch. 19's
    6-to-9-month forward of 12% (p. 344).  A nearer expiry with more total variance is no forward at all."""
    assert t.forward_volatility(0.17, 90, 0.155, 180) == approx(0.1384, abs=5e-5)
    spot = ((30, .16), (60, .153), (90, .147), (180, .136), (360, .1285), (720, .122))
    printed = (.1457, .1342, .1240, .1205, .1151)
    for (d1, v1), (d2, v2), fwd in zip(spot, spot[1:], printed):
        assert t.forward_volatility(v1, d1, v2, d2) == approx(fwd, abs=5e-5)
    assert t.forward_volatility(0.1095, 6, 0.113, 9) == approx(0.12, abs=5e-4)
    assert t.forward_variance(0.40, 10, 0.20, 35) < 0
    with pytest.raises(ValueError, match="calendar arbitrage"):
        t.forward_volatility(0.40, 10, 0.20, 35)
    for bad in ((0.2, 30, 0.2, 30), (0.2, 40, 0.2, 30), (-0.1, 10, 0.2, 30), (0.2, float("nan"), 0.2, 30)):
        with pytest.raises(ValueError):
            t.forward_variance(*bad)
