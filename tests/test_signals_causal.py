"""Signals may only use the past: truncating the panel must not change history."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import truncate
from nse_engine.config import SignalConfig
from nse_engine.signals import (centred_rank, compute_signal_panels, daily_returns,
                                low_beta_forecast, near_high_forecast, residual_momentum_raw)
from nse_engine.universe import compute_universe_panel
from nse_engine.config import UniverseConfig

CUT = "2021-06-30"
UNI = UniverseConfig(top_n_liquid=20, min_history_days=60, liquidity_lookback_days=40,
                     refresh_every_n_days=21, min_median_value_inr=0.0, min_price_inr=0.0)


def _mask(data):
    return compute_universe_panel(data, UNI).mask


@pytest.mark.parametrize("group", ["fast_trend", "slow_trend", "low_vol", "delivery",
                                   "residual_momentum", "near_high", "low_beta"])
def test_group_forecast_is_causal(panel, group):
    """Row t of every group forecast depends only on rows <= t."""
    cfg = SignalConfig(group_weights=((group, 1.0),), momentum_lookback=126, momentum_skip=21,
                       low_vol_lookback=60, delivery_lookback=21, residual_momentum_months=12,
                       high_lookback=126, beta_lookback=126, normalizer_min_obs=20)
    full = compute_signal_panels(panel.close, _mask(panel), cfg, delivery_pct=panel.delivery_pct)
    short_panel = truncate(panel, CUT)
    short = compute_signal_panels(short_panel.close, _mask(short_panel), cfg,
                                  delivery_pct=short_panel.delivery_pct)
    a = full.groups[group].loc[:CUT].to_numpy()
    b = short.groups[group].to_numpy()
    assert a.shape == b.shape
    assert np.allclose(np.nan_to_num(a, nan=-7.7), np.nan_to_num(b, nan=-7.7), atol=1e-9), \
        f"{group} forecast changed when later data was removed"


def test_centred_rank_is_within_universe_and_centred(panel):
    mask = _mask(panel)
    ranks = centred_rank(panel.close, mask)
    inside = ranks.where(mask)
    assert float(np.nanmax(np.abs(inside.to_numpy()))) <= 0.5
    row_means = inside.mean(axis=1, skipna=True).dropna()
    assert np.allclose(row_means.to_numpy(), 0.0, atol=1e-12)
    assert ranks.where(~mask).notna().sum().sum() == 0, "ranked a name outside the universe"


def test_residual_momentum_updates_only_at_month_starts(panel):
    raw = residual_momentum_raw(panel.close, _mask(panel), months=12, window=6)
    changed = raw.diff().abs().sum(axis=1) > 0
    change_dates = raw.index[changed]
    months = {(d.year, d.month) for d in change_dates}
    assert len(change_dates) == len(months), "score changed more than once inside a month"


def test_near_high_is_bounded_by_construction(panel):
    cfg = SignalConfig(high_lookback=126, normalizer_min_obs=20)
    out, _ = near_high_forecast(panel.close, _mask(panel), cfg)
    assert np.nanmax(np.abs(out.to_numpy())) <= cfg.forecast_cap + 1e-9


def test_low_beta_prefers_low_beta_names(panel):
    """The forecast must rank a deliberately high-beta name below a low-beta one."""
    close = panel.close.copy()
    rng = np.random.default_rng(3)
    market = pd.Series(np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(close)))), index=close.index)
    close["SYM00"] = 100 * market ** 2.5                      # high beta
    close["SYM01"] = 100 * market ** 0.2                      # low beta
    everything = pd.DataFrame(True, index=close.index, columns=close.columns)
    cfg = SignalConfig(beta_lookback=126, normalizer_min_obs=20)
    out, _ = low_beta_forecast(close, everything, cfg, daily_returns(close))
    last = out.iloc[-1]
    assert last["SYM01"] > last["SYM00"], "low-beta name should score above the high-beta one"


# ---- a group weight no combination can use
@pytest.mark.parametrize("weights", [(("fast_trend", -0.5), ("slow_trend", 1.5)),
                                     (("fast_trend", float("nan")), ("slow_trend", 1.0)),
                                     (("fast_trend", 0.0), ("slow_trend", 0.0))])
def test_bad_group_weights_are_refused(panel, weights):
    with pytest.raises(ValueError, match="group weights"):
        compute_signal_panels(panel.close, _mask(panel), SignalConfig(group_weights=weights))


_SMALL_UNIVERSE = {"universe.top_n_liquid": 40, "universe.min_history_days": 60,
                   "universe.liquidity_lookback_days": 40, "universe.min_median_value_inr": 0.0,
                   "universe.min_price_inr": 0.0}
#: The deployed rules as they are, then with every state path forced to fire on the synthetic panel: the regime's
#: neutral state scales exposure, crash re-entry is on, and the drawdown rule's thresholds sit inside its swings
#: (under 0.6% here).
_PATHS = {"deployed": {},
          "every path": {"regime.scale_neutral": 0.5, "regime.crash_reentry": True, "drawdown.halt_dd": 0.002,
                         "drawdown.half_dd": 0.004, "drawdown.risk_off_dd": 0.006, "drawdown.rearm_sessions": 20}}


@pytest.mark.lesson("L-CAUSAL-WHOLE", pattern="F5", date="2026-12-28", source="BKA1",
                    summary="Look-ahead was tested part by part and at one cut: a one-day leak in the regime gate's "
                            "0/1 vote, or a two-sided smoother (Kalman RTS, filtfilt, a centred window), would pass")
@pytest.mark.parametrize("paths", list(_PATHS))
@pytest.mark.parametrize("cut_at", [560, 760])
def test_the_whole_engine_decides_each_day_only_from_the_past(panel, paths, cut_at):
    """Look-ahead audit (your ask, 28 Dec 2026): the signal and universe tests above check their parts; this runs the
    engine end to end (regime gate, FDM refresh, selection, sizing, stops, the drawdown rule) on the panel and on
    the panel cut at a day.  Every weight, trade and equity value up to that day must be the same: a decision that
    moved when later rows were removed read the future.  The second cut falls after the panel's 10:1 split."""
    from nse_engine.deployment import load_deployment
    from nse_engine.engine import run_backtest

    dates = panel.dates
    cut = str(dates[cut_at].date())
    cfg = load_deployment("config/nse_engine_deployed.json").reference_config().replace(
        start=str(dates[300].date()), end=str(dates[-1].date()), **_SMALL_UNIVERSE, **_PATHS[paths])
    full = run_backtest(panel, cfg, record=False)
    short = run_backtest(truncate(panel, cut), cfg.replace(end=cut), record=False)

    a = full.weights.loc[:cut].fillna(0.0)
    b = short.weights.reindex(columns=a.columns).fillna(0.0)
    assert a.index.equals(b.index) and set(short.weights.columns) <= set(a.columns)
    assert np.allclose(a.to_numpy(), b.to_numpy(), atol=1e-12), "weights before the cut moved with later data"
    assert np.allclose(full.equity.loc[:cut].to_numpy(), short.equity.to_numpy(), rtol=1e-12)
    cols = ["date", "symbol", "side", "quantity", "reason"]
    early = full.trades[full.trades["date"] <= pd.Timestamp(cut)][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(early, short.trades[cols].reset_index(drop=True))
    assert len(early) > 50                                # it traded before the cut, so the check had something to see
    if paths == "every path":                             # the rule's states all happened before the cut
        assert {"normal", "half", "halt"} <= set(short.daily_state["state"].astype(str))


@pytest.mark.lesson("L-CAUSAL-WHOLE")
def test_the_regime_gate_reads_only_the_past(panel):
    """Row t of the regime gate (trend vote, breadth, VIX or its fallback, crash re-entry, hysteresis, scale) depends
    only on rows <= t, checked at a cut every 10 sessions.  Needed beside the end-to-end test: a one-day leak shows
    only where it flips a 0/1 trend vote at the cut, and there the gate's confirm_days and the cut day's orders
    filling after it hide it (drill, 28 Dec 2026).  The universe mask is causal (test_universe_lookahead), so it is
    built once and cut with the panel."""
    import dataclasses

    from nse_engine.deployment import load_deployment
    from nse_engine.regime import compute_regime

    cfg = dataclasses.replace(load_deployment("config/nse_engine_deployed.json").engine.regime, crash_reentry=True)
    mask = _mask(panel)
    full = compute_regime(panel.index_close, panel.close, mask, cfg)
    for day in panel.dates[260::10]:
        short = compute_regime(panel.index_close.loc[:day], panel.close.loc[:day], mask.loc[:day], cfg)
        for name in ("state", "raw_state", "scale", "trend_up", "breadth", "vix", "reentry"):
            pd.testing.assert_series_equal(getattr(full, name).loc[:day], getattr(short, name), check_names=False,
                                           obj=f"regime {name} cut at {day.date()}")
    assert {"risk_on", "neutral"} <= set(full.state.astype(str))                # the gate switched in the panel
