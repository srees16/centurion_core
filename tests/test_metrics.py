"""Metric formulas: annualisation, drawdown, the deflated Sharpe's trial penalty, and how often the daily
email's expected move holds (RB3), no gate statistic from an infinite return (RB4), and the scorecard's crash
table and metric conventions against Sun's thesis (TH1), and the diversifier gate's crisis record (When Genius
Failed: what a stream did when the book was hurt)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nse_engine.books import MOVE_DAYS, MOVE_FELL, MOVE_INSIDE, expected_move_line, move_coverage
from nse_engine.metrics import compute_metrics, max_drawdown
from nse_engine.validation.dsr import deflated_sharpe, excess_sharpe, performance_summary


def _series(daily: float, n: int = 1260) -> pd.Series:
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(daily, index=idx)


def test_sharpe_of_a_constant_series_is_not_finite_nonsense():
    r = _series(0.0004)
    assert not np.isfinite(excess_sharpe(r, 0.0)) or excess_sharpe(r, 0.0) == 0.0


def test_excess_sharpe_matches_the_definition():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0005, 0.01, 2520), index=pd.bdate_range("2015-01-01", periods=2520))
    rf = 0.065
    rf_daily = rf / 252            # arithmetic, matching the engine's cash accrual
    expected = (r - rf_daily).mean() / (r - rf_daily).std(ddof=1) * np.sqrt(252)
    assert abs(excess_sharpe(r, rf) - expected) < 1e-9


def test_cagr_compounds_over_calendar_years_everywhere():
    """One convention (B2): validation's summary and the engine's metrics agree,
    and both use elapsed calendar time, not sessions / 252."""
    rng = np.random.default_rng(3)
    # 248 sessions a year, as on the NSE: three calendar years of business days minus holidays
    idx = pd.bdate_range("2021-01-01", "2023-12-31")
    idx = idx[rng.random(len(idx)) > 0.05]
    r = pd.Series(rng.normal(0.0006, 0.011, len(idx)), index=idx)
    equity = 500_000 * (1 + r).cumprod()
    p = performance_summary(r, 0.065)
    m = compute_metrics(r, equity, rf_annual=0.065, initial_capital=500_000.0)
    assert p["cagr_convention"] == "calendar"
    assert abs(p["cagr"] - m["cagr"]) < 1e-12
    years = (idx[-1] - idx[0]).days / 365.25
    assert abs(p["cagr"] - (float(equity.iloc[-1]) / 500_000) ** (1 / years) + 1) < 1e-12
    sessions_cagr = (float(equity.iloc[-1]) / 500_000) ** (252 / len(r)) - 1
    assert p["cagr"] != sessions_cagr, "fewer than 252 sessions a year must give a different (lower) figure"


def test_cagr_without_dates_falls_back_to_sessions_and_says_so():
    r = pd.Series([0.001] * 252)          # a RangeIndex: no calendar to measure
    p = performance_summary(r, 0.0)
    assert p["cagr_convention"] == "sessions"
    assert abs(p["cagr"] - ((1.001 ** 252) - 1)) < 1e-9


def test_max_drawdown_is_measured_from_the_peak():
    equity = pd.Series([100, 120, 90, 150], index=pd.bdate_range("2024-01-01", periods=4))
    assert abs(max_drawdown(equity) - (-0.25)) < 1e-12


def test_metrics_are_self_consistent():
    rng = np.random.default_rng(5)
    r = pd.Series(rng.normal(0.0006, 0.012, 756), index=pd.bdate_range("2021-01-01", periods=756))
    equity = 500_000 * (1 + r).cumprod()
    m = compute_metrics(r, equity, rf_annual=0.065, initial_capital=500_000.0)
    assert abs(m["total_return"] - (float(equity.iloc[-1]) / 500_000 - 1)) < 1e-9
    assert m["ann_vol"] > 0 and np.isfinite(m["sharpe"])
    assert -1 < m["max_drawdown"] <= 0
    assert abs(m["calmar"] - m["cagr"] / abs(m["max_drawdown"])) < 1e-9


def test_deflated_sharpe_penalises_more_trials():
    rng = np.random.default_rng(11)
    r = pd.Series(rng.normal(0.0007, 0.011, 2520), index=pd.bdate_range("2015-01-01", periods=2520))
    few = deflated_sharpe(r, n_trials=5, rf_annual=0.0, sr_variance=1e-4)
    many = deflated_sharpe(r, n_trials=5000, rf_annual=0.0, sr_variance=1e-4)
    assert many["sr0_annual"] > few["sr0_annual"], "the hurdle must rise with the number of trials"
    assert many["dsr"] <= few["dsr"]


# ── RB3: the expected move's stated coverage ─────────────────────────────

_DAYS = pd.date_range("2024-01-01", periods=200, freq="D")          # calendar days: the close 30 days on is exact


def _nifty(month_return: float) -> pd.Series:
    """A NIFTY whose every 30-day move is ``month_return``."""
    return pd.Series(20000.0 * (1 + month_return) ** (np.arange(len(_DAYS)) / MOVE_DAYS), index=_DAYS)


def test_move_coverage_known_answers():
    vix = pd.Series(20.0, index=_DAYS)                                 # one SD = 0.20 x sqrt(30/365) = 5.73%
    assert move_coverage(_nifty(0.03), vix) == {"inside": 1.0, "fell": 0.0, "rose": 0.0, "sessions": 170}
    assert move_coverage(_nifty(0.10), vix)["rose"] == 1.0
    assert move_coverage(_nifty(-0.10), vix)["fell"] == 1.0
    edge = 0.20 * np.sqrt(30 / 365)
    assert move_coverage(_nifty(edge * 0.999), vix)["inside"] == 1.0  # on the line counts as inside
    assert move_coverage(_nifty(edge * 1.001), vix)["rose"] == 1.0


def test_move_coverage_refuses_bad_data_and_never_fills():
    vix = pd.Series(20.0, index=_DAYS)
    with pytest.raises(ValueError):
        move_coverage(_nifty(0.03).iloc[:20], vix)                      # no close 30 days later
    with pytest.raises(ValueError):
        move_coverage(_nifty(0.03), vix.where(vix.index != _DAYS[5], 0.0))
    with pytest.raises(ValueError):
        move_coverage(_nifty(0.03).iloc[:0], vix)
    gappy = vix.copy()
    gappy.iloc[10:40] = np.nan                                          # missing VIX sessions are left out
    assert move_coverage(_nifty(0.03), gappy)["sessions"] == 170 - 30


def test_move_coverage_properties():
    """Seeded: the shares add to one, NIFTY's level does not matter, and a wider move never covers less."""
    rng = np.random.default_rng(13)
    for _ in range(50):
        nifty = pd.Series(np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(_DAYS)))) * 18000, index=_DAYS)
        vix = pd.Series(rng.uniform(9, 45, len(_DAYS)), index=_DAYS)
        c = move_coverage(nifty, vix)
        assert abs(c["inside"] + c["fell"] + c["rose"] - 1.0) < 1e-12
        assert move_coverage(nifty * 3.7, vix) == c
        assert move_coverage(nifty, vix * 1.5)["inside"] >= c["inside"]


def test_the_email_states_the_measured_coverage_not_the_normal_curve():
    """RB3: the line said 'about 2 months in 3 stay inside'; since 2014, 74% did and about 1 in 10 fell further."""
    line = expected_move_line([], _nifty(0.0), pd.Series(15.0, index=_DAYS), _DAYS[-1].date())
    assert "2 months in 3" not in line
    assert f"{MOVE_INSIDE:.0%} of such moves stayed inside" in line and f"{MOVE_FELL:.0%} fell further" in line


@pytest.mark.slow
def test_the_stated_coverage_matches_the_store(store_path):
    """If the store gains years and the shares move by 3 points or more, MOVE_INSIDE / MOVE_FELL need re-measuring."""
    import glob

    idx = pd.concat([pd.read_parquet(p) for p in glob.glob(str(store_path / "indices" / "*.parquet"))])
    px = idx.pivot_table(index="date", columns="index_name", values="close").sort_index()
    got = move_coverage(px["NIFTY50"], px["INDIAVIX"])
    assert abs(got["inside"] - MOVE_INSIDE) < 0.03 and abs(got["fell"] - MOVE_FELL) < 0.03, got


# ── RB4: no gate statistic from an infinite return ────────────────────────

def _gate_series(seed: int = 21, n: int = 1500) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0006, 0.01, n), index=pd.bdate_range("2018-01-01", periods=n))


def test_an_infinite_return_is_refused_not_turned_into_a_dsr():
    """Before RB4 one +inf gave DSR 0.24 (the Sharpe dropped it, the skew and kurtosis did not) and t = nan."""
    from nse_engine.validation.significance import mean_test

    rng = np.random.default_rng(5)
    for _ in range(25):
        r = _gate_series(int(rng.integers(1_000_000)))
        r.iloc[int(rng.integers(len(r)))] = float(rng.choice([np.inf, -np.inf]))
        with pytest.raises(ValueError, match="infinite"):
            deflated_sharpe(r, n_trials=10, rf_annual=0.0, sr_variance=1e-4)
        with pytest.raises(ValueError, match="infinite"):
            mean_test(r)


def test_missing_returns_are_still_left_out_as_before():
    """RB4 changes nothing for finite data: a NaN day is dropped exactly as before."""
    from nse_engine.validation.significance import mean_test

    r = _gate_series()
    gappy = r.copy()
    gappy.iloc[[3, 700, 1499]] = np.nan
    kept = r.drop(r.index[[3, 700, 1499]])
    assert deflated_sharpe(gappy, n_trials=10, rf_annual=0.0, sr_variance=1e-4)["dsr"] == \
        deflated_sharpe(kept, n_trials=10, rf_annual=0.0, sr_variance=1e-4)["dsr"]
    assert mean_test(gappy)["t"] == mean_test(kept)["t"]
    assert mean_test(r.iloc[:2])["error"] == "fewer than 3 returns"


# ── TH1: Sun (2024) thesis - crash episodes (sec. 7.3.7) and metric conventions (sec. 2.1.8) ───────

def _index(levels) -> pd.Series:
    return pd.Series(levels, index=pd.bdate_range("2020-01-01", periods=len(levels)), dtype="float64")


_PATH = [100, 110, 120, 108, 96, 110, 125, 120, 112.5, 126, 130, 117, 104]   # -20%, -10%, then -20% still open


def test_crash_episodes_known_answers():
    from nse_engine.scorecard import crash_episodes

    got = crash_episodes(_index(_PATH), 0.15)
    assert [(e["peak"], e["trough"], round(e["fall"], 6), e["open"]) for e in got] == [
        ("2020-01-03", "2020-01-07", -0.2, False), ("2020-01-15", "2020-01-17", -0.2, True)]
    assert len(crash_episodes(_index(_PATH), 0.10)) == 3                      # exactly -10% counts at 10% (float tolerance)
    assert crash_episodes(_index([100.0] * 30), 0.15) == []


def test_crash_episodes_refuse_bad_data_and_never_fill():
    from nse_engine.scorecard import crash_episodes

    for bad in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError):
            crash_episodes(_index(_PATH[:5] + [bad] + _PATH[6:]))
    for share in (0.0, 1.0, -0.2):
        with pytest.raises(ValueError):
            crash_episodes(_index(_PATH), share)
    gappy = _index(_PATH)
    gappy.iloc[[1, 5]] = np.nan                                               # missing closes are left out
    assert crash_episodes(gappy, 0.15) == crash_episodes(_index(_PATH).drop(gappy.index[[1, 5]]), 0.15)
    assert crash_episodes(pd.Series(dtype="float64")) == []


def test_crash_episodes_properties():
    """Seeded: episodes are ordered and disjoint, each falls at least the threshold from peak to trough, the
    index's level does not matter, and a higher threshold never finds an episode a lower one missed."""
    from nse_engine.scorecard import crash_episodes

    rng = np.random.default_rng(17)
    for _ in range(40):
        idx = _index(np.exp(np.cumsum(rng.normal(0.0003, 0.015, 1500))) * 10000)
        lo, hi = crash_episodes(idx, 0.10), crash_episodes(idx, 0.20)
        scaled = crash_episodes(idx * 7.3, 0.10)
        assert [(e["peak"], e["trough"], e["open"]) for e in scaled] == [(e["peak"], e["trough"], e["open"]) for e in lo]
        assert np.allclose([e["fall"] for e in scaled], [e["fall"] for e in lo], rtol=0, atol=1e-12)
        assert all(e["peak"] < e["trough"] and e["fall"] <= -0.10 for e in lo)
        assert all(a["trough"] < b["peak"] for a, b in zip(lo, lo[1:]))
        assert {(e["peak"], e["trough"]) for e in hi} <= {(e["peak"], e["trough"]) for e in lo}


def test_crash_windows_judge_only_what_the_record_spans():
    from nse_engine.scorecard import crash_windows

    idx = _index(_PATH)
    book = pd.Series(-0.01, index=idx.index)                                  # -1% a day throughout
    cw = crash_windows(book, idx, 0.15)
    first = cw["episodes"][0]                                                  # peak 3 Jan, trough 7 Jan: 2 sessions
    assert first["sessions"] == 2 and abs(first["book_return"] - (0.99 ** 2 - 1)) < 1e-12
    assert abs(first["book_max_drawdown"] - (0.99 ** 2 - 1)) < 1e-12 and cw["outside_record"] == 0
    late = crash_windows(book[book.index >= idx.index[6]], idx, 0.15)         # the record starts after the first peak
    assert late["outside_record"] == 1 and [e["peak"] for e in late["episodes"]] == ["2020-01-15"]
    assert crash_windows(pd.Series(dtype="float64"), idx, 0.15)["outside_record"] == 2
    with pytest.raises(ValueError, match="infinite"):
        crash_windows(book.mask(book.index == idx.index[3], np.inf), idx, 0.15)



def _monthly_to_daily(monthly: np.ndarray, start: str = "2010-01-01") -> pd.Series:
    """Daily returns that compound to the given calendar-month returns (constant within each month)."""
    idx = pd.bdate_range(start, periods=len(monthly) * 31)
    months = idx.to_period("M")
    firsts = sorted(set(months))[: len(monthly)]
    idx = idx[months.isin(firsts)]
    months = idx.to_period("M")
    out = pd.Series(0.0, index=idx)
    for m, r in zip(firsts, monthly, strict=True):
        days = months == m
        out[days] = (1.0 + r) ** (1.0 / days.sum()) - 1.0
    return out


def test_crisis_record_follows_the_stream_through_each_crash():
    from nse_engine.diversifier_gate import combine, crisis_record

    monthly = np.r_[np.full(12, 0.02), [-0.08, -0.08, -0.08], np.full(12, 0.03), [-0.10, -0.09], np.full(9, 0.02)]
    book = _monthly_to_daily(monthly)
    level = (1 + book).cumprod() * 100
    falls = book.where(book < 0, 0.0)
    for stream, lost, beat in ((falls * 1.5, 2, 0), (-falls * 0.5, 0, 2)):     # falls harder than the book / hedges it
        rec = crisis_record(book, stream, combine(book, stream, 0.25, "sleeve"), level, min_fall=0.15)
        assert len(rec["episodes"]) == 2 and rec["min_fall"] == 0.15
        assert rec["stream_lost_in"] == lost and rec["combination_beat_book_in"] == beat
        first = rec["episodes"][0]
        assert first["book"] == pytest.approx(0.92 ** 3 - 1, rel=1e-9)            # peak to trough, compounded


def test_crisis_record_shows_what_the_whole_sample_correlation_hides():
    """LTCM's illusion in miniature: a stream unrelated to the book in ordinary months but losing in every one of
    the book's worst months shows a modest correlation over the whole sample; the tail block exposes it."""
    from nse_engine.diversifier_gate import combine, crisis_record

    rng = np.random.default_rng(1998)
    m_book = rng.normal(0.01, 0.04, 120)
    worst = np.argsort(m_book)[:12]
    m_stream = rng.normal(0.005, 0.04, 120)
    m_stream[worst] = m_book[worst] * 0.8                                       # the crash makes them one trade
    book, stream = _monthly_to_daily(m_book), _monthly_to_daily(m_stream)
    rec = crisis_record(book, stream, combine(book, stream, 0.25, "sleeve"), (1 + book).cumprod())
    tail = rec["tail"]
    assert tail["months"] == 12 and tail["of_months"] == 120
    assert tail["stream_lost_share"] == 1.0 and tail["stream_mean"] < -0.03
    assert tail["correlation"] > 0.95 and rec["correlation_all"] < 0.6
    hedge = _monthly_to_daily(np.where(np.isin(np.arange(120), worst), -m_book * 0.8, m_stream))
    tail_h = crisis_record(book, hedge, combine(book, hedge, 0.25, "sleeve"), (1 + book).cumprod())["tail"]
    assert tail_h["stream_lost_share"] == 0.0 and tail_h["stream_mean"] > 0


def test_crisis_record_refuses_bad_data_and_needs_enough_months():
    from nse_engine.diversifier_gate import MIN_TAIL_MONTHS, crisis_record

    book = _monthly_to_daily(np.full(40, 0.01))
    level = (1 + book).cumprod()
    with pytest.raises(ValueError, match="share one index"):
        crisis_record(book, book.iloc[1:], book, level)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="missing or infinite"):
            crisis_record(book, book.mask(book.index == book.index[5], bad), book, level)
    with pytest.raises(ValueError, match="tail_share"):
        crisis_record(book, book, book, level, tail_share=0.0)
    rec = crisis_record(book, book, book, level)                                # 40 months: 4 in the tail
    assert rec["tail"]["months"] < MIN_TAIL_MONTHS and rec["tail"]["stream_mean"] is None
    assert rec["episodes"] == [] and rec["stream_lost_in"] == 0

def test_metric_conventions_against_the_thesis():
    """Sec. 2.1.8 defines SR = E[ret] / sigma[ret] on daily returns with no risk-free rate or annualising, Calmar as
    E[ret] / MDD and downside deviation over the negative returns only.  Ours: Sharpe is the thesis SR x sqrt(252)
    (to 1e-12, rf 0); Sortino's downside is the root mean square of min(r, 0) over every day (Sortino & Price) and
    Calmar is CAGR / |MDD|, so neither equals the thesis's on purpose."""
    r = pd.Series([0.02, -0.01, 0.01, -0.03, 0.015, 0.005], index=pd.bdate_range("2024-01-01", periods=6))
    m = compute_metrics(r, (1 + r).cumprod(), rf_annual=0.0, initial_capital=1.0)
    thesis_sr = r.mean() / r.std(ddof=1)
    assert abs(m["sharpe"] - thesis_sr * np.sqrt(252)) < 1e-12
    ours_down = np.sqrt(np.mean(np.minimum(r.to_numpy(), 0.0) ** 2))         # 0.0129099...
    thesis_down = r[r < 0].std(ddof=1)                                        # 0.0141421...
    assert abs(m["sortino"] - r.mean() / ours_down * np.sqrt(252)) < 1e-12
    assert abs(ours_down - 0.0129099444873581) < 1e-15 and abs(thesis_down - 0.0141421356237310) < 1e-15
    assert abs(m["calmar"] - m["cagr"] / abs(m["max_drawdown"])) < 1e-12


def _panel(close: dict, members: dict):
    from types import SimpleNamespace

    idx = pd.bdate_range("2024-01-01", periods=len(next(iter(close.values()))))
    return SimpleNamespace(close=pd.DataFrame(close, index=idx, dtype="float64")), pd.DataFrame(members, index=idx)


def test_universe_average_known_answers_and_no_look_ahead():
    """Equal weight over yesterday's members; a member that did not trade is marked flat at its last close."""
    from nse_engine.scorecard import universe_average

    data, mask = _panel({"A": [100, 110, 121, 121], "B": [50, 50, np.nan, 45]},
                        {"A": [True, True, True, True], "B": [True, True, True, False]})
    avg = universe_average(data, mask)
    assert np.allclose(avg.to_numpy(), [0.05, 0.05, (0.0 - 0.1) / 2])    # day 3: B flat (no trade); day 4: B's -10%
    later = mask.copy()
    later.iloc[3] = [False, True]                                         # changing today's membership...
    assert np.allclose(universe_average(data, later).iloc[:3], avg.iloc[:3])   # ...cannot move earlier days


def test_universe_average_refuses_an_infinite_day_and_skips_empty_ones():
    from nse_engine.scorecard import universe_average

    data, mask = _panel({"A": [100, 0, 50]}, {"A": [True, True, True]})
    with pytest.raises(ValueError, match="infinite"):
        universe_average(data, mask)
    data, mask = _panel({"A": [100, 101, 102]}, {"A": [False, False, True]})
    assert universe_average(data, mask).empty                             # nobody was a member the day before


def test_market_average_compares_over_common_sessions():
    from nse_engine.scorecard import market_average

    idx = pd.bdate_range("2023-01-02", periods=300)
    wave = np.where(np.arange(len(idx)) % 2 == 0, 2.0, 0.0)              # alternate days, so no moment is degenerate
    book, avg, nifty = (pd.Series(x * wave, index=idx) for x in (0.001, 0.0005, 0.0004))
    out = market_average(book, avg, nifty.iloc[10:], rf=0.0)
    assert out["sessions"] == 290 and out["window"][0] == str(idx[10].date())
    assert out["book"]["cagr"] > out["market_average"]["cagr"] > out["nifty"]["cagr"]
    in_2023 = book.iloc[10:][book.index[10:].year == 2023]
    assert abs(out["by_year"]["2023"]["book"] - (float(np.prod(1 + in_2023.to_numpy())) - 1)) < 1e-12
    assert "error" in market_average(book.iloc[:30], avg, nifty, rf=0.0)


def test_each_scorecard_reads_its_own_paper_book(monkeypatch):
    """SC1b: --book all gave every book the deployed paper record; each now reads its own schema."""
    from nse_engine import scorecard as sc

    seen = {}

    def fake_build(book, run_id=None, paper_schema=None, shared=None):
        seen[book] = paper_schema
        return {"book": book, "pass_rules": []}

    monkeypatch.setattr(sc, "build", fake_build)
    monkeypatch.setattr(sc, "write", lambda report, md_dir, json_dir: (f"{report['book']}.md", None))
    monkeypatch.setattr(sc, "update_readme", lambda report, json_dir: False)
    assert sc.main(["--book", "all"]) == 0 and seen == {"deployed": None, "candidate": "candidate", "e4": "e4"}
    seen.clear()
    sc.main(["--book", "e4"])
    sc.main(["--book", "candidate", "--paper-schema", "elsewhere"])
    assert seen == {"e4": "e4", "candidate": "elsewhere"}
    with pytest.raises(SystemExit):
        sc.main(["--book", "all", "--paper-schema", "candidate"])


@pytest.mark.parametrize("level", [0.0, 0.001])
def test_a_flat_benchmark_has_no_alpha_to_report(level):
    from nse_engine.validation.diagnostics import alpha_beta

    index = pd.bdate_range("2020-01-01", periods=60)
    returns = pd.Series(np.random.default_rng(3).normal(0.0, 0.01, 60), index=index)
    with pytest.raises(ValueError, match="design matrix"):
        alpha_beta(returns, pd.Series(level, index=index))


# ---- market timing (Aiuchi 2008, Ch. 4; tracker MIT1)
def _timing_days(n=2_520, seed=6):
    index = pd.bdate_range("2010-01-01", periods=n)
    return pd.Series(np.random.default_rng(seed).normal(0.0004, 0.01, n), index=index)


def _timing_runs(index, seed=7, mean_run=60):
    rng = np.random.default_rng(seed)
    flips = rng.random(len(index)) < 1.0 / mean_run
    return pd.Series((np.cumsum(flips) % 2).astype("float64"), index=index)


def test_perfect_timing_reaches_the_upper_boundary():
    from nse_engine.validation.timing import timing_skill

    r = _timing_days()
    got = timing_skill(r, (r > r.quantile(0.5)).astype("float64"))
    assert got["capture"] == pytest.approx(1.0)
    assert got["held"] == pytest.approx(got["upper"])
    assert got["rotation_p"] <= 2.0 / got["rotations"]


def test_timing_excess_is_the_theses_identity():
    from nse_engine.validation.timing import timing_skill

    r = _timing_days()
    s = _timing_runs(r.index)
    got = timing_skill(r, s)
    p, r_in = float(s.mean()), float(r[s == 1].mean()) * 252
    assert got["held"] == pytest.approx(p * r_in)                                 # Sect. 4.4, r_L
    assert got["timing_excess"] == pytest.approx(p * r_in - float(r.mean()) * 252)
    assert got["random_days"] + (1 - p) * float(r.mean()) * 252 == pytest.approx(got["buy_hold"])
    assert got["timing_excess"] > 0 or r_in < float(r.mean()) * 252 / p           # beats the market only past r / p


def test_lower_boundary_meets_buy_and_hold_at_full_exposure():
    from nse_engine.validation.timing import lower_boundary

    assert lower_boundary(0.001, 0.01, 1.0, 2_500) == pytest.approx(0.001)         # no choice, no band
    assert lower_boundary(0.001, 0.01, 0.0, 2_500) == pytest.approx(0.0)
    assert lower_boundary(0.0, 0.01, 0.5, 2_500) == pytest.approx(1.6449 * 0.01 * 0.5 / 50, rel=1e-3)


def test_a_rule_with_no_skill_is_not_called_skilled():
    from nse_engine.validation.timing import timing_skill

    r = _timing_days()
    values = [timing_skill(r, _timing_runs(r.index, seed=s))["rotation_p"] for s in range(200)]
    assert 0.02 <= float(np.mean(np.array(values) <= 0.05)) <= 0.10                # about the 5% it claims


def test_rotations_match_a_direct_count():
    from nse_engine.validation.timing import TimingConfig, rotation_pvalue

    r, s = _timing_days(300).to_numpy(), _timing_runs(_timing_days(300).index, mean_run=30).to_numpy()
    cfg = TimingConfig(min_sessions=100)
    got, used = rotation_pvalue(r, s, cfg)
    shifts = range(cfg.min_rotation_gap, len(r) - cfg.min_rotation_gap + 1)
    direct = sum(float(r @ np.roll(s, k)) >= float(r @ s) - cfg.tolerance for k in shifts)
    assert used == len(shifts) and got == pytest.approx((1 + direct) / (1 + used))


@pytest.mark.parametrize("change,why", [("flat", "never changes"), ("nan", "not finite"), ("half", "0 or 1"),
                                        ("short", "aligned sessions"), ("few", "switches")])
def test_a_signal_with_nothing_to_test_is_refused(change, why):
    from nse_engine.validation.timing import timing_skill

    r = _timing_days()
    s = _timing_runs(r.index)
    if change == "flat":
        s = s * 0.0
    elif change == "nan":
        s.iloc[9] = np.nan
    elif change == "half":
        s.iloc[9] = 0.5
    elif change == "short":
        s = s.head(100)
    elif change == "few":
        s = pd.Series((np.arange(len(r)) > 1_000).astype("float64"), index=r.index)
    with pytest.raises(ValueError, match=why):
        timing_skill(r, s)


# ---- cost margin (Lahanis, Liu and Zhou; tracker OPS1)
def _margin_book(n=2_520, daily_cost=0.0001):
    index = pd.bdate_range("2010-01-01", periods=n)
    returns = pd.Series(np.random.default_rng(9).normal(0.0006, 0.008, n), index=index)
    return returns, pd.Series(daily_cost, index=index)


def test_cost_margin_lands_exactly_on_the_hurdle():
    from nse_engine.validation.cost_margin import DAYS_PER_YEAR, _cagr, cost_margin

    returns, costs = _margin_book()
    hurdle = 0.08
    got = cost_margin(returns, costs, hurdle)
    assert got["converged"] and 1.0 < got["multiple"] < 20.0
    at_root = (returns - (got["multiple"] - 1.0) * costs).to_numpy()
    years = (returns.index[-1] - returns.index[0]).days / DAYS_PER_YEAR
    assert _cagr(at_root, years) == pytest.approx(hurdle, abs=1e-6)
    assert got["annual_cost"] == pytest.approx(costs.sum() / years)


def test_cost_margin_rises_as_the_hurdle_falls_and_costs_shrink():
    from nse_engine.validation.cost_margin import cost_margin

    returns, costs = _margin_book()
    high, low = cost_margin(returns, costs, 0.10)["multiple"], cost_margin(returns, costs, 0.05)["multiple"]
    assert low > high
    assert cost_margin(returns, costs * 0.5, 0.10)["multiple"] > high


def test_cost_margin_edge_cases_are_explicit():
    from nse_engine.validation.cost_margin import CostMarginConfig, cost_margin

    returns, costs = _margin_book()
    assert cost_margin(returns, costs, 0.90)["multiple"] == 1.0                      # already below
    assert cost_margin(returns, costs, -0.90)["multiple"] == float("inf")            # no cost gets there
    got = cost_margin(returns, costs, 0.08, 0.03)
    assert got["multiple_within_haircut"] == pytest.approx(1.0 + 0.03 / got["annual_cost"])
    with pytest.raises(ArithmeticError, match="not settled"):
        cost_margin(returns, costs, 0.08, cfg=CostMarginConfig(max_iterations=2))


@pytest.mark.parametrize("change,why", [("nan", "finite"), ("negative", "negative"), ("none", "no costs"),
                                        ("gap", "finite"), ("short", "sessions")])
def test_cost_margin_refuses_bad_input(change, why):
    from nse_engine.validation.cost_margin import cost_margin

    returns, costs = _margin_book()
    if change == "nan":
        costs.iloc[3] = np.nan
    elif change == "negative":
        costs.iloc[3] = -0.1
    elif change == "none":
        costs = costs * 0.0
    elif change == "gap":
        costs = costs.drop(costs.index[3])
    elif change == "short":
        returns, costs = returns.head(100), costs.head(100)
    with pytest.raises(ValueError, match=why):
        cost_margin(returns, costs, 0.08)


# ---- Fama-MacBeth (Fama and French 1992; tracker FF1)
def _fm_panel(months=330, names=200, premium=(-0.11, 0.35), seed=4, sigma=4.0):
    rng = np.random.default_rng(seed)
    panel = {}
    for day in pd.date_range("1963-07-31", periods=months, freq="ME"):
        stocks = [f"S{i}" for i in range(names)]
        x = pd.DataFrame(rng.normal(size=(names, 2)), index=stocks, columns=["ln_me", "ln_bm"])
        monthly = rng.normal(0.0, 1.0)                                  # a common shock, so slopes vary by month
        returns = 1.0 + monthly + premium[0] * x["ln_me"] + premium[1] * x["ln_bm"] + rng.normal(0, sigma, names)
        panel[day] = (returns, x)
    return panel


def test_fama_macbeth_recovers_known_premiums():
    from nse_engine.validation.fama_macbeth import fama_macbeth

    got = fama_macbeth(_fm_panel(), ["ln_me", "ln_bm"])
    assert got["periods"] == 330 and got["skipped"] == 0
    assert got["ln_me"]["mean"] == pytest.approx(-0.11, abs=0.05)       # two standard errors at these sizes
    assert got["ln_bm"]["mean"] == pytest.approx(0.35, abs=0.05)
    assert got["ln_bm"]["t"] > 10.0


def test_fama_macbeth_t_is_the_mean_of_the_slopes_over_its_error():
    from nse_engine.validation.fama_macbeth import fama_macbeth

    got = fama_macbeth(_fm_panel(months=60), ["ln_me", "ln_bm"])
    slopes = got["slopes"]["ln_bm"]
    assert got["ln_bm"]["t"] == pytest.approx(slopes.mean() / (slopes.std(ddof=1) / np.sqrt(60)))


def test_fama_macbeth_is_not_fooled_by_no_premium():
    from nse_engine.validation.fama_macbeth import fama_macbeth

    hits = [abs(fama_macbeth(_fm_panel(months=60, names=60, premium=(0.0, 0.0), seed=s), ["ln_me", "ln_bm"])["ln_bm"]["t"]) > 2.0
            for s in range(120)]
    assert 0.0 <= float(np.mean(hits)) <= 0.12                          # about the 5% a t of 2 claims


def test_fama_macbeth_skips_a_thin_month_and_refuses_too_many():
    from nse_engine.validation.fama_macbeth import FamaMacBethConfig, fama_macbeth

    panel = _fm_panel(months=40)
    days = sorted(panel)
    panel[days[0]] = (panel[days[0]][0].head(5), panel[days[0]][1].head(5))
    assert fama_macbeth(panel, ["ln_me"])["skipped"] == 1
    for day in days[:10]:
        panel[day] = (panel[day][0].head(5), panel[day][1].head(5))
    with pytest.raises(ValueError, match="under 30 names"):
        fama_macbeth(panel, ["ln_me"])
    with pytest.raises(ValueError, match="usable periods"):
        fama_macbeth(_fm_panel(months=10), ["ln_me"], FamaMacBethConfig(min_periods=24))


def test_fama_macbeth_refuses_a_variable_with_no_variation():
    from nse_engine.validation.fama_macbeth import fama_macbeth

    panel = _fm_panel(months=30)
    day = sorted(panel)[3]
    panel[day][1]["ln_me"] = 1.0
    with pytest.raises(ValueError, match="collinear"):
        fama_macbeth(panel, ["ln_me"])


def test_probability_of_ruin_known_answers():
    """RSK1: a book that loses 1% every day is ruined within a year; one that gains 0.1% never is."""
    from nse_engine.mc_bands import ruin

    down = ruin(pd.Series([-0.01] * 1500), horizons=(252,), sims=200)["252"]
    assert down == {"p_drawdown_25": 1.0, "p_drawdown_35": 1.0, "p_drawdown_50": 1.0, "p_ruin_below_half": 1.0,
                    "p_end_below_start": 1.0}
    up = ruin(pd.Series([0.001] * 1500), horizons=(252,), sims=200)["252"]
    assert set(up.values()) == {0.0}
    with pytest.raises(ValueError, match="too few"):
        ruin(pd.Series([0.001] * 100), horizons=(1260,), sims=10)


def test_tail_risk_tells_a_fat_tail_from_a_normal_one():
    """RSK1: a normal sample reads as normal (excess kurtosis near 0, expected shortfall near the normal's); a
    Student t with 3 degrees of freedom reads as fat (high kurtosis, shortfall above the normal's, Hill near 3)."""
    from nse_engine.mc_bands import tail_risk

    rng = np.random.default_rng(11)
    normal = tail_risk(pd.Series(rng.normal(0.0004, 0.01, 50_000)))
    assert abs(normal["excess_kurtosis"]) < 0.2 and 0.93 < normal["es_vs_normal"] < 1.07
    fat = tail_risk(pd.Series(rng.standard_t(3, 50_000) * 0.006))
    assert fat["excess_kurtosis"] > 3 and fat["es_vs_normal"] > 1.2 and 2.0 < fat["hill_tail_index"] < 4.5
    with pytest.raises(ValueError, match="too few"):
        tail_risk(pd.Series(rng.normal(0, 0.01, 100)))


def test_cscv_pbo_known_answers():
    """The core gate had no test: trials that are all noise overfit about half the time (PBO near 0.5); one
    trial with a real edge among noise is picked in sample and holds out of sample (PBO near 0)."""
    from nse_engine.validation.pbo import cscv_pbo

    rng = np.random.default_rng(5)
    noise = pd.DataFrame(rng.normal(0.0, 0.01, (4000, 16)))
    assert 0.3 < cscv_pbo(noise, n_splits=8)["pbo"] < 0.7
    edge = noise.copy()
    edge[0] = rng.normal(0.002, 0.01, 4000)
    assert cscv_pbo(edge, n_splits=8)["pbo"] < 0.05


def test_since_start_shows_the_rupees_it_is():
    """The summary's "Since start": the return and the rupee change on the initial capital, in full under a lakh,
    in lakh or crore above; nothing invented for a book with no value yet."""
    from nse_engine.books import NA, _inr_change, _since_cell

    assert _since_cell({"value": 3_527_881, "initial": 3_500_000, "return": 3_527_881 / 3_500_000 - 1}) == \
        "+0.80% (+₹27,881)"
    assert _since_cell({"value": 22_079_502, "initial": 20_000_000, "return": 0.1039751}) == "+10.40% (+₹20.80 L)"
    assert _inr_change(-29_394) == "-₹29,394" and _inr_change(-2.5e7) == "-₹2.50 Cr" and _inr_change(np.nan) == NA
    assert _since_cell({"value": np.nan, "initial": 3_500_000, "return": np.nan}) == "n/a"


# ── the books report (nse_engine/books.py): each book's numbers, and a trial against the deployed book ──

def _days(n, start="2026-10-01"):
    return pd.bdate_range(start, periods=n)


def test_a_books_window_is_measured_from_its_own_first_session():
    from nse_engine.books import window_metrics

    equity = pd.Series([100.0, 110.0, 99.0, 104.5], index=_days(4))
    nifty = pd.Series([24_000.0, 24_100.0, 24_300.0, 24_480.0], index=_days(4))
    m = window_metrics(equity, nifty)
    assert (m["sessions"], m["start"], m["end"]) == (4, _days(4)[0].date(), _days(4)[-1].date())
    assert m["return"] == pytest.approx(0.045) and m["max_dd"] == pytest.approx(-0.10)
    assert m["benchmark_return"] == pytest.approx(0.02) and m["alpha"] == pytest.approx(0.025)
    assert m["vol"] > 0 and np.isfinite(m["sharpe"])
    empty = window_metrics(pd.Series(dtype="float64"))
    assert empty["sessions"] == 0 and empty["start"] is None and np.isnan(empty["return"])
    one = window_metrics(pd.Series([100.0], index=_days(1)), nifty)
    assert one["return"] == 0.0 and np.isnan(one["sharpe"]) and one["alpha"] == 0.0
    assert np.isnan(window_metrics(equity, pd.Series([24_000.0], index=_days(1, "2020-01-01")))["alpha"])


def test_a_trial_is_compared_with_the_deployed_book_on_their_common_sessions_only():
    from nse_engine.books import T_SIGNIFICANT, pair_comparison

    days = _days(6)
    base = pd.Series([100.0, 101.0, 100.0, 102.0, 101.0, 103.0], index=days)
    trial = pd.Series([200.0, 202.0, 201.0, 207.0, 206.0], index=days[1:])           # started a day later
    c = pair_comparison(trial, base)
    assert (c["sessions"], c["start"], c["end"]) == (5, days[1].date(), days[-1].date())
    assert c["trial"]["return"] == pytest.approx(0.03) and c["base"]["return"] == pytest.approx(103 / 101 - 1)
    assert c["diff_pts"] == pytest.approx(0.03 - (103 / 101 - 1))
    assert c["correlation"] == pytest.approx(trial.pct_change().dropna().corr(base[days[1:]].pct_change().dropna()))
    assert c["correlation"] < 0                                                   # these two move against each other
    assert c["verdict"].startswith("ahead of the deployed book by 1.02% over 5 common sessions (t ")
    assert ("within noise" in c["verdict"]) == (abs(c["t_stat"]) < T_SIGNIFICANT)
    alone = pair_comparison(trial.iloc[-1:], base)
    assert alone["verdict"] == "fewer than 2 common sessions" and np.isnan(alone["diff_pts"])
    same = pair_comparison(base, base)
    assert same["verdict"] == "level with the deployed book by 0.00% over 6 common sessions (too few sessions to judge)"


def test_a_book_with_a_sleeve_is_scored_on_the_whole_book():
    import json

    from nse_engine.books import SLEEVE_LEDGERS, paper_book_from_frames

    snaps = pd.DataFrame({"date": ["2026-11-12", "2026-11-11"], "equity": [302.0, 300.0]})    # the table's date: YYYY-MM-DD
    plain = paper_book_from_frames("deployed", snaps, None, {})
    assert plain.started and plain.equity.tolist() == [300.0, 302.0] and plain.last == pd.Timestamp("2026-11-12")
    ledger = json.dumps({"history": [{"date": "2026-11-11", "nav": 400.0}, {"date": "2026-11-12", "nav": 404.0}]})
    whole = paper_book_from_frames("gilt", snaps, None, {SLEEVE_LEDGERS[0]: ledger})
    assert whole.equity.tolist() == [400.0, 404.0]                              # shares plus the sleeve
    unstarted = paper_book_from_frames("new", None, None, None)
    assert not unstarted.started and unstarted.last is None


def test_the_forward_gate_waits_for_what_time_settles_and_fails_only_on_a_failed_check():
    from nse_engine import forward_gate as fg, paper_gate as pg
    from nse_engine.books import FAIL, PASS, PENDING, PaperBook

    from nse_engine.books import gate_status

    sessions = _days(fg.FORWARD_MIN_SESSIONS)
    equity = pd.Series(100.0, index=sessions)
    young = PaperBook("e4", equity.iloc[:5], sessions[:5], None)
    base = PaperBook("deployed", equity, sessions, None)
    waiting = gate_status(young, base, float("nan"), 1.2)
    assert [c["status"] for c in waiting["checks"]] == [PENDING, PENDING, PENDING] and waiting["cleared"] is False
    assert "no recorded same-window run" in waiting["checks"][2]["detail"]
    failed_gate = {"verdict": pg.FAIL, "sessions": len(sessions), "book_last": str(sessions[-1].date())}
    failing = gate_status(PaperBook("e4", equity, sessions, failed_gate), base, 0.9, 1.2)
    assert failing["checks"][1]["status"] == FAIL and failing["checks"][2]["status"] == FAIL and not failing["cleared"]
    assert failing["checks"][2]["detail"].endswith(", from the recorded runs")
    close = gate_status(PaperBook("e4", equity, sessions, failed_gate), base, 1.2 - fg.WF_SHARPE_TOLERANCE / 2, 1.2)
    assert close["checks"][2]["status"] == PASS


def test_the_nightly_summary_has_a_row_for_every_book_and_says_when_one_is_behind_or_stale():
    from datetime import date
    from types import SimpleNamespace

    from nse_engine.books import DayBook, PaperBook, build_daily, daily_rows

    session = date(2026, 11, 13)
    days = pd.bdate_range(end="2026-11-13", periods=4)
    nifty = pd.Series([24_000.0, 24_100.0, 24_200.0, 24_480.0], index=days)

    from pathlib import Path

    from nse_engine.books import Book

    def book(name, status="approved", start=date(2026, 11, 10)):
        engine = SimpleNamespace(config_hash=lambda: f"{name}0000000"[:16])
        return Book(name, Path(f"config/nse_engine_{name}.json"),
                    SimpleNamespace(paper_start_date=start, status=status, engine=engine))

    def paper(name, values, index):
        return PaperBook(name, pd.Series(values, index=index, dtype="float64"), pd.DatetimeIndex(index), None)

    deployed = DayBook(book("deployed"), paper("deployed", [3_500_000, 3_510_000, 3_520_000, 3_535_000], days), 3_500_000.0,
                       activity={"outcome": "held: not a rebalance day, so no orders were planned"})
    lagging = DayBook(book("e4", "candidate"), paper("e4", [3_500_000, 3_490_000, 3_480_000], days[:3]), 3_500_000.0)
    unstarted = DayBook(book("new", "candidate", date(2026, 11, 20)), paper("new", [], days[:0]), 3_500_000.0)
    rows = {r["book"]: r for r in daily_rows([deployed, lagging, unstarted], nifty, session)}
    assert rows["deployed"]["return"] == pytest.approx(0.01) and rows["deployed"]["nifty"] == pytest.approx(0.02)
    assert rows["deployed"]["alpha"] == pytest.approx(-0.01) and rows["deployed"]["g4"] == "no report yet"
    assert rows["e4"]["asof"] == days[2].date() and rows["e4"]["nifty"] == pytest.approx(24_200 / 24_000 - 1)
    assert (rows["new"]["g4"], rows["new"]["today"], rows["new"]["sessions"]) == ("not started", "starts 20-11-2026", 0)
    out = build_daily([deployed, lagging, unstarted], nifty, session)
    assert out["subject"].startswith("Centurion Paper: Daily summary 13-11-2026: 3 books, 2 behind NIFTY 50")
    assert ("(incomplete)" in out["subject"]) == bool(out["stale"])
    assert len(out["rows"]) == 3 and "deployed" in out["html"] and "| deployed |" in out["text"].replace("  ", " ")


def test_the_nightly_summary_names_a_split_or_dividend_and_counts_only_trades_as_fills():
    """24 Dec 2026: BOSCHLTD's split and bonus row (no side) read "bought BOSCHLTD" in every book, and each such row
    counted as a fill."""
    from datetime import date
    from pathlib import Path
    from types import SimpleNamespace

    from nse_engine.books import Book, DayBook, PaperBook, build_daily

    session = date(2026, 12, 23)
    days = pd.bdate_range(end="2026-12-23", periods=2)
    book = Book("deployed", Path("config/nse_engine_deployed.json"),
                SimpleNamespace(paper_start_date=date(2026, 9, 17), status="approved",
                                engine=SimpleNamespace(config_hash=lambda: "679cbd0c00000000")))
    fills = pd.DataFrame([
        {"symbol": "RATNAVEER", "side": "SELL", "source": "stop", "requested_qty": 369, "quantity": 369,
         "note": "GTT_SL_GAP"},
        {"symbol": "BOSCHLTD", "side": "", "source": "corporate_action", "requested_qty": 4, "quantity": 80,
         "note": "split/bonus factor 0.05: 4 -> 80 shares"},
        {"symbol": "TRENT", "side": "", "source": "corporate_action", "requested_qty": 2, "quantity": 2,
         "note": "dividend Rs 3.2 x 2, paid to the bank account"}])
    day = DayBook(book, PaperBook("deployed", pd.Series([3_800_000.0, 3_809_000.0], index=days), days, None),
                  3_500_000.0, activity={"session_date": "2026-12-23", "stops_triggered": 1}, fills=fills)
    out = build_daily([day], pd.Series([25_465.0, 25_526.0], index=days), session)
    assert out["rows"][0]["today"].startswith(
        "sold RATNAVEER (stop), BOSCHLTD split/bonus 4 -> 80 shares, TRENT dividend")
    assert "bought" not in out["text"] and "Today across the books: 1 fill(s), 1 stop(s) hit" in out["text"]


@pytest.mark.lesson("L-NIFTY-NONE", pattern="F1", date="2026-11-16", source="PL-16",
                    summary="Without NIFTY 50 (Yahoo unreachable) the Saturday summary could not be built: an empty "
                            "series had no dates to compare")
def test_the_market_line_is_left_out_when_nifty_cannot_be_read():
    from datetime import date

    from nse_engine.books import _market_line

    assert _market_line(None, date(2026, 11, 13), week=True) is None
    assert _market_line(None, date(2026, 11, 13)) is None
    nifty = pd.Series([24_000.0, 24_480.0], index=pd.to_datetime(["2026-11-06", "2026-11-13"]))
    assert _market_line(nifty, date(2026, 11, 13), week=True).startswith("Market: NIFTY 50 closed at 24,480 (+2.00% on the week)")


# ---- the golden-target gates (GTR0, GTR6): the yardstick every paper book is read against
def _daily(mean, sd, start="2008-01-01", end="2025-12-31", seed=3):
    idx = pd.bdate_range(start, end)
    return pd.Series(np.random.default_rng(seed).normal(mean, sd, len(idx)), index=idx)


def _small_boot(n, sims=200, seed=1):
    return np.random.default_rng(seed).integers(0, n, (sims, n))


def test_the_gates_pass_only_a_strong_book_over_2008_25_and_only_then_earn_leverage(monkeypatch):
    from nse_engine import diversifier_gate as dg
    from nse_engine import golden_gates as gg

    monkeypatch.setattr(dg, "_boot_indices", _small_boot)
    nifty = _daily(0.0004, 0.012, seed=9)
    strong = _daily(0.0016, 0.007)                                  # excess Sharpe about 3
    a = gg.assess(strong, strong - 0.03 / 252, strong - 0.03 / 252, nifty, 99, None, 0.005)
    assert all(g["pass"] for g in a["gates"].values()) and a["leverage"]["earned"] == 1.5     # half-Kelly, capped
    assert not any(v["veto"] for v in a["vetoes"].values())
    weak = _daily(0.0005, 0.009, seed=4)
    w = gg.assess(weak, weak - 0.03 / 252, weak - 0.03 / 252, nifty, 99, None, 0.005)
    assert not w["gates"]["dsr"]["pass"] and w["leverage"]["earned"] == 1.0
    late = strong["2017-01-01":]                                    # skipping 2008 flatters Sharpe: cannot pass
    l = gg.assess(late, late, late, nifty, 99, None, 0.005)
    assert not (l["gates"]["dsr"]["pass"] or l["gates"]["net_sharpe"]["pass"] or l["gates"]["walk_forward"]["pass"])
    assert l["gates"]["era_2008_12"]["value"] is None and l["leverage"]["earned"] == 1.0


def test_the_tail_vetoes_fire_on_their_own_bars(monkeypatch):
    from nse_engine import diversifier_gate as dg
    from nse_engine import golden_gates as gg

    monkeypatch.setattr(dg, "_boot_indices", _small_boot)
    nifty = _daily(0.0004, 0.010, seed=9)
    r = _daily(0.0006, 0.008)
    r["2008-06-02":"2008-12-31"] = -0.0035                          # a -40% stretch
    v = gg.vetoes(r, nifty, capacity_drop=0.15)
    assert v["maxdd"]["veto"] and v["maxdd"]["value"] < -0.30 and v["capacity_drop"]["veto"]
    lo, hi = v["maxdd"]["range"]
    assert lo <= hi and len(v["calmar"]["range"]) == 2
    calm = gg.vetoes(_daily(0.0008, 0.006), nifty, capacity_drop=0.02)
    assert not calm["maxdd"]["veto"] and not calm["cvar_vs_nifty"]["veto"] and not calm["capacity_drop"]["veto"]


def test_gate_5_waits_for_60_sessions_then_reads_the_band():
    from nse_engine import golden_gates as gg

    assert gg.gate5({"sessions": 40, "return_pct": 69.0}) == {"due": False, "pass": False,
                                                             "text": "not due (40 of 60; now 69th pct)"}
    assert gg.gate5({"sessions": 60, "return_pct": 50.0})["pass"]
    assert not gg.gate5({"sessions": 75, "return_pct": 3.0})["pass"] and not gg.gate5({"sessions": 75, "return_pct": 97.0})["pass"]
    assert gg.gate5(None)["text"] == "no band"


def test_a_book_above_the_cap_is_flagged_unless_the_owner_made_an_exception():
    from nse_engine import golden_gates as gg

    g = {"value": 0.6, "live": 0.4, "from": "2008-01-01", "pass": False}

    def doc(name):
        return {"created_at": "2026-11-16", "n_trials": 99, "books": {name: {
            "gates": {"dsr": dict(g), "net_sharpe": dict(g), "walk_forward": dict(g),
                      "era_2008_12": {"value": -0.2, "walk_forward": None, "pass": False}},
            "vetoes": {}, "leverage": {"earned": 1.0, "book_runs_at": 1.75, "above_cap": True}}}}

    assert "by your exception of 16 Nov 2026" in " ".join(gg.block(doc("futures"), {})["lines"])
    assert "your call" in " ".join(gg.block(doc("levered_trial"), {})["lines"])     # no exception: still asked


def test_the_gates_block_reports_changes_not_repeats():
    """PF1 (owner's call 16 Nov 2026): a quiet week is one line; a change shows the table with the book marked; the
    first Saturday of a month shows the full table whatever happened."""
    from nse_engine import golden_gates as gg

    g = {"value": 0.6, "live": 0.4, "from": "2008-01-01", "pass": False}

    def doc(maxdd_veto):
        book = {"gates": {"dsr": dict(g), "net_sharpe": dict(g), "walk_forward": dict(g),
                          "era_2008_12": {"value": -0.2, "walk_forward": None, "pass": False}},
                "vetoes": {"maxdd": {"value": -0.32, "range": None, "bar": -0.3, "veto": maxdd_veto}},
                "leverage": {"earned": 1.0, "book_runs_at": 1.0, "above_cap": False}}
        return {"created_at": "2026-11-16", "n_trials": 99, "books": {"deployed": book, "e4": dict(book)}}

    first = gg.block(doc(True), {})                                     # no previous: the table
    assert "<table" in first["html"] and not first["compact"]
    previous = {"date": "2026-11-21", "sig": first["signature"]}
    quiet = gg.block(doc(True), {}, previous=previous, full=False)
    assert quiet["compact"] and "<table" not in quiet["html"] and len(quiet["lines"]) == 1
    assert quiet["lines"][0].startswith("No change since 2026-11-21: 0 of 2 books pass every gate; leverage 1.00x")
    assert quiet["leverage"] == {"deployed": 1.0, "e4": 1.0}                 # the funding gate still reads it
    moved = doc(True)
    moved["books"]["e4"] = {**moved["books"]["e4"], "vetoes": {"maxdd": {"value": -0.28, "range": None, "bar": -0.3,
                                                                         "veto": False}}}
    changed = gg.block(moved, {}, previous=previous, full=False)
    assert changed["changed"] == ["e4"] and "e4 (changed)" in changed["html"] and "deployed (changed)" not in changed["html"]
    assert any(l.startswith("CHANGED e4:") for l in changed["lines"])
    monthly = gg.block(doc(True), {}, previous=previous, full=True)
    assert "<table" in monthly["html"] and monthly["changed"] == []


# ---- stock selection against random picks with the same timing (Chan 2013, ch. 1 test 3; Lo, Mamaysky and Wang
#      2000; tracker ALG1)

def _selection_panels(n_rows=260, n_cols=40, hold=20, slots=4, edge=0.0, seed=0, book_random=False):
    """A book of ``slots`` stocks at a time, each held ``hold`` sessions; its own picks earn ``edge`` a day more
    than noise, or (``book_random``) are themselves drawn at random from the same names."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_rows)
    cols = [f"S{i:02d}" for i in range(n_cols)]
    rets = rng.normal(0.0, 0.01, (n_rows, n_cols))
    w = np.zeros((n_rows, n_cols))
    for start in range(1, n_rows - hold, hold):
        names = rng.choice(n_cols, slots, replace=False)
        w[start:start + hold, names] = 1.0 / slots
        if not book_random:
            rets[start + 1:start + hold + 1, names] += edge
    frame = lambda a: pd.DataFrame(a, index=idx, columns=cols)
    return frame(w), frame(rets), frame(np.ones((n_rows, n_cols), dtype=bool))


def test_holdings_are_the_runs_of_positive_weight():
    from nse_engine.validation.selection_skill import Holding, holdings

    w = np.array([[0, 0.2], [0.1, 0.2], [0.1, 0], [0, 0], [0.2, 0.3], [0, 0.3]])
    assert holdings(w, [0, 1]) == [Holding(1, 0, 1), Holding(0, 1, 2), Holding(0, 4, 4), Holding(1, 4, 5)]


def test_a_planted_edge_leaves_random_picks_behind_and_random_picks_do_not():
    from nse_engine.validation.selection_skill import selection_test

    w, r, e = _selection_panels(edge=0.004)
    out = selection_test(w, r, e, draws=200, seed=1)
    assert out["p"] == 1 / 201 and out["book_core_gross_annual"] > out["random_core_gross_annual"]["p95"]
    ps = np.array([selection_test(*_selection_panels(n_rows=220, seed=s, book_random=True), draws=100,
                                  seed=1000 + s)["p"] for s in range(60)])
    assert 0.4 < ps.mean() < 0.6 and (ps <= 0.05).mean() <= 0.15      # under the null p is about uniform


def test_a_draw_picks_free_eligible_stocks_and_never_a_sleeve():
    from nse_engine.validation.selection_skill import _draw, holdings

    w, r, e = _selection_panels(slots=6, seed=3)
    elig = e.to_numpy().copy()
    elig[:, :10] = False                                            # only S10-S39 may be drawn
    plan = holdings(w.to_numpy(), range(40))
    _, picks = _draw(np.random.default_rng(5), w.to_numpy(), r.to_numpy(), elig, plan)
    assert all(p >= 10 for p in picks)
    for a in range(len(plan)):
        for b in range(a + 1, len(plan)):
            overlap = plan[a].start <= plan[b].end and plan[b].start <= plan[a].end
            assert not (overlap and picks[a] == picks[b])               # one holding per stock at a time
    from nse_engine.validation.selection_skill import selection_test

    w2 = w.copy()
    w2["S00"] = 0.5                                                 # a sleeve held all along
    fixed = selection_test(w2, r, e, fixed=["S00"], draws=100, seed=2)
    assert fixed == selection_test(w, r, e, fixed=["S00"], draws=100, seed=2)   # the sleeve is neither drawn nor counted
    assert fixed != selection_test(w, r, e, fixed=["S00"], draws=100, seed=3)


def test_the_selection_test_refuses_panels_it_cannot_test():
    from nse_engine.validation.selection_skill import selection_test

    w, r, e = _selection_panels()
    with pytest.raises(ValueError, match="at least 100"):
        selection_test(w, r, e, draws=99)
    with pytest.raises(ValueError, match="same sessions"):
        selection_test(w.iloc[1:], r, e)
    bad = w.copy()
    bad.iloc[5, 0] = -0.1
    with pytest.raises(ValueError, match="not negative"):
        selection_test(bad, r, e)
    bad.iloc[5, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        selection_test(bad, r, e)
    with pytest.raises(ValueError, match="too few"):
        selection_test(w.iloc[:60], r.iloc[:60], e.iloc[:60])
    tiny = e.copy()
    tiny.iloc[:, 3:] = False                                        # 3 names for a 4-stock book
    with pytest.raises(RuntimeError, match="smaller than the book"):
        selection_test(w, r, tiny, draws=100)


def test_a_recorded_run_finds_renamed_stocks_under_their_new_name():
    from nse_engine.validation.selection_skill import renamed

    changes = pd.DataFrame({"old": ["ICICIPRULI", "A", "B"], "new": ["ICICILIFE", "B", "C"]})
    assert renamed(["ICICIPRULI", "TCS", "A"], {"ICICILIFE", "TCS", "C"}, changes) == {"ICICIPRULI": "ICICILIFE",
                                                                                        "A": "C"}
    with pytest.raises(ValueError, match="one name"):
        renamed(["A", "C"], {"C"}, changes)


def test_a_draw_limited_to_the_books_own_stocks_reproduces_the_book_and_never_draws_a_sleeve():
    from nse_engine.validation.selection_skill import selection_test

    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2020-01-01", periods=241)
    cols = [f"S{i:02d}" for i in range(40)]
    r = pd.DataFrame(rng.normal(0.0, 0.01, (241, 40)), index=idx, columns=cols)
    w = pd.DataFrame(0.0, index=idx, columns=cols)
    e = pd.DataFrame(False, index=idx, columns=cols)
    for k, start in enumerate(range(1, 221, 20)):                   # 11 blocks of 4 names, never repeated back to back
        names = [cols[(4 * k + i) % 36 + 4] for i in range(4)]
        w.iloc[start:start + 20, [cols.index(n) for n in names]] = 0.25
        e.iloc[start - 1, [cols.index(n) for n in names]] = True    # only the book's own names are eligible
    out = selection_test(w, r, e, draws=100, seed=1, min_holdings=30)
    assert out["p"] == 1.0 and out["random_core_gross_annual"]["median"] == pytest.approx(out["book_core_gross_annual"])
    edge = selection_test(*_selection_panels(edge=0.004), draws=200, seed=1)["p"]
    pw, pr, pe = _selection_panels(edge=0.004)
    pr["S00"] = 0.05                                                # a sleeve that gains 5% a day, never redrawn
    pw.loc[:, "S00"] = 0.0
    assert edge == selection_test(pw, pr, pe, fixed=["S00"], draws=200, seed=1)["p"] == 1 / 201


# --- Traits of winners read both ways (O'Neil, How to Make Money in Stocks, pp. 6-8, 344; tracker ONL1)

def _lift_panels(n_dates=120, n_cols=200, p_trait=0.2, p_win=0.05, factor=1.0, seed=0):
    """Trait and winner panels; a trait row is a winner with probability ``factor`` times the others'."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n_dates)
    cols = [f"S{i:03d}" for i in range(n_cols)]
    t = rng.random((n_dates, n_cols)) < p_trait
    base = p_win / (p_trait * factor + 1 - p_trait)
    w = rng.random((n_dates, n_cols)) < np.where(t, base * factor, base)
    frame = lambda a: pd.DataFrame(a.astype("float64"), index=idx, columns=cols)
    return frame(t), frame(w)


def test_trait_lift_counts_a_known_table_both_ways():
    from nse_engine.validation.trait_lift import trait_lift

    idx = pd.bdate_range("2020-01-01", periods=4)
    t = pd.DataFrame([[1, 1, 0, 0, 0], [1, 0, 0, 0, np.nan]] * 2, index=idx, columns=list("ABCDE"), dtype="float64")
    w = pd.DataFrame([[1, 0, 1, 0, 0], [1, 0, 0, 0, 1]] * 2, index=idx, columns=list("ABCDE"), dtype="float64")
    out = trait_lift(t, w, block=1, draws=100)
    # 18 known rows: trait 6, winners 6, both 4 (E's unknown trait drops its winner twice)
    assert (out["rows"], out["rows_unknown"]) == (18, 2)
    assert out["p_trait_given_winner"] == pytest.approx(4 / 6) and out["p_winner_given_trait"] == pytest.approx(4 / 6)
    assert out["p_winner"] == pytest.approx(6 / 18) and out["p_winner_given_not_trait"] == pytest.approx(2 / 12)
    assert out["lift"] == pytest.approx((4 / 6) / (6 / 18)) == pytest.approx(out["p_trait_given_winner"] / out["p_trait"])


def test_trait_lift_finds_a_planted_edge_and_covers_one_under_the_null():
    from nse_engine.validation.trait_lift import trait_lift

    out = trait_lift(*_lift_panels(factor=3.0), block=6, draws=300, seed=1)
    assert out["lift"] == pytest.approx(2.5, rel=0.15) and out["lift_interval"][0] > 1.5
    assert out["p_trait_given_winner"] > out["p_trait"]                   # common among winners, and predictive
    covered = []
    for s in range(60):
        o = trait_lift(*_lift_panels(n_dates=60, factor=1.0, seed=100 + s), block=4, draws=200, seed=s)
        assert o["lift"] == pytest.approx(o["p_trait_given_winner"] / o["p_trait"])     # Bayes, every table
        covered.append(o["lift_interval"][0] <= 1.0 <= o["lift_interval"][1])
    assert 0.8 <= np.mean(covered) <= 0.98                                # a 90% interval, calibrated


def test_trait_lift_refuses_tables_it_cannot_read():
    from nse_engine.validation.trait_lift import trait_lift

    t, w = _lift_panels(n_dates=40)
    with pytest.raises(ValueError, match="same dates"):
        trait_lift(t.iloc[1:], w, block=2)
    bad = t.copy()
    bad.iloc[0, 0] = 2.0
    with pytest.raises(ValueError, match="not 1, 0 or missing"):
        trait_lift(bad, w, block=2)
    with pytest.raises(ValueError, match="no contrast"):
        trait_lift(t * 0.0, w, block=2)
    with pytest.raises(ValueError, match="two blocks"):
        trait_lift(t, w, block=21)
    with pytest.raises(ValueError, match="at least 100"):
        trait_lift(t, w, block=2, draws=99)
    rare = t * 0.0
    rare.iloc[0, :3] = 1.0                                                # the trait on one date only
    out = trait_lift(rare, w, block=2, draws=200)
    assert out["lift_interval"] is None and out["undefined_draws"] > 0.01    # most draws miss it: refused


def test_forward_peak_gain_winners_and_rs_rating_on_known_prices():
    from nse_engine.validation.trait_lift import forward_max_gain, rs_rating, winners

    idx = pd.bdate_range("2020-01-01", periods=6)
    close = pd.DataFrame({"A": [10, 12, 11, 15, 9, 9], "B": [10, 9, 8, np.nan, np.nan, np.nan],
                          "C": [10, 10, 10, 10, 10, 10]}, index=idx, dtype="float64")
    g = forward_max_gain(close, 2)
    assert g["A"].tolist()[:4] == pytest.approx([0.2, 15 / 12 - 1, 15 / 11 - 1, -0.4]) and g.iloc[-2:].isna().all().all()
    assert g["B"].iloc[1] == pytest.approx(8 / 9 - 1) and np.isnan(g["B"].iloc[2])        # delisted: no later close
    elig = pd.DataFrame(True, index=idx, columns=close.columns)
    elig.loc[idx[0], "C"] = False
    win = winners(close, elig, 2, top=0.4)
    assert win.iloc[0].tolist()[:2] == [1.0, 0.0] and np.isnan(win.iloc[0]["C"])          # top 40% of two names
    elig.loc[idx[4], "C"] = False
    rs = rs_rating(close, elig, lookback=3)
    assert rs.iloc[4]["A"] == 99.0 and np.isnan(rs.iloc[4]["C"])                         # C off the universe
    assert rs.iloc[3].tolist()[::2] == [99.0, 50.0] and rs.iloc[:3].isna().all().all()   # A +50% over C flat
    assert np.isnan(rs.iloc[3]["B"])                                                      # no close that day
    with pytest.raises(ValueError, match="non-positive"):
        forward_max_gain(close.replace(9.0, 0.0), 2)
    with pytest.raises(ValueError, match="boolean"):
        winners(close, elig.astype("float64"), 2, top=0.4)


def test_the_rs_study_never_reads_the_sealed_holdout():
    from nse_engine.validation.trait_lift import rs_study

    idx = pd.bdate_range("2025-06-02", "2026-01-30")
    close = pd.DataFrame(100.0, index=idx, columns=["A", "B"])
    with pytest.raises(ValueError, match="sealed holdout"):
        rs_study(close, close > 0, "2025-06-02", "2025-12-31")
