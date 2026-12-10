"""
Traits of winners, read both ways: P(trait | winner) against P(winner | trait).  (tracker ONL1)

O'Neil, *How to Make Money in Stocks* (4th ed., 2009), builds CAN SLIM from what the biggest winners of each year
had in common before their runs (the Model Book, pp. 6-8): "the average RS Rating of the best-performing stocks
before their major run-ups was 87" (p. 344).  That is P(trait | winner).  A buy rule needs the other direction,
P(winner | trait), against the base rate P(winner): a trait can be as common among losers.  Bayes ties the two,
P(W | T) = P(T | W) P(W) / P(T), so

    lift = P(W | T) / P(W) = P(T | W) / P(T).

* **A row** is one stock of the engine's universe on one sample date.  The trait and the outcome are 1, 0 or
  unknown (NaN); unknown rows are left out and counted.
* **Winner**: the stock's largest close in the next ``horizon`` sessions, over the sample date's close, is in the
  top ``top`` share of the universe that date (the Model Book ranks each year's biggest percentage gainers and
  measures them to their peak).  Unknown on the last ``horizon`` sessions of the data and for a stock with no later
  close in the window.
* **RS Rating**: the 12-month price change as a percentile, 1-99, among the universe that date (p. 344).
* **Interval**: forward windows overlap across sample dates, so rows are not independent.  A moving-block bootstrap
  over sample dates, ``block`` dates a block.  A draw with no trait row or no winner has no lift; when more than
  ``max_undefined`` of the draws have none, the interval is refused, not estimated.

Descriptive, not a rule: a threshold read off this table and then traded is a trial, pre-registered first
(docs/research_protocol.md).  The data stops before the sealed 2026 holdout.

    python -m nse_engine.validation.trait_lift [--store ..] [--config ..] [--start 2008-01-01] [--end 2025-12-31]
        [--horizon 252] [--top 0.05] [--rs-min 87] [--step 21] [--draws 1000] [--seed 7]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

HOLDOUT_FROM = pd.Timestamp("2026-01-01")      # the sealed holdout: no session from here on is read
DEFAULT_DRAWS = 1000
MIN_DRAWS = 100
DEFAULT_SEED = 7
DEFAULT_CI = 0.90
MAX_UNDEFINED = 0.01
#: The book's figure (p. 344) and the replication tolerance stated before the run (tracker ONL1).
BOOK_MEAN_RS = 87.0
RS_TOLERANCE = 5.0
#: Sub-periods the lift is reported over: the 2008 crash and recovery, the tuning years, the years since.
PERIODS = (("2008-01-01", "2012-12-31"), ("2013-01-01", "2019-12-31"), ("2020-01-01", "2025-12-31"))


def _as_indicator(name: str, df: pd.DataFrame) -> np.ndarray:
    """A 1 / 0 / NaN panel as floats; anything else is refused."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError(f"{name} must be a non-empty DataFrame")
    try:
        a = df.to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} holds values that are not 1, 0 or missing") from exc
    known = a[np.isfinite(a)]
    if np.isinf(a).any() or not np.isin(known, (0.0, 1.0)).all():
        raise ValueError(f"{name} holds values that are not 1, 0 or missing")
    return a


def trait_lift(trait: pd.DataFrame, winner: pd.DataFrame, block: int, draws: int = DEFAULT_DRAWS,
               seed: int = DEFAULT_SEED, ci: float = DEFAULT_CI,
               max_undefined: float = MAX_UNDEFINED) -> Dict[str, Any]:
    """P(trait | winner), P(winner | trait), the base rate and the lift, with a block-bootstrap interval.

    ``trait`` and ``winner``: sample dates by symbols, 1 / 0 / NaN, the same dates and symbols.  ``block``: dates
    per bootstrap block, at most half the dates.
    """
    if not (trait.index.equals(winner.index) and trait.columns.equals(winner.columns)):
        raise ValueError("trait and winner must have the same dates and symbols")
    if not trait.index.is_unique or not trait.index.is_monotonic_increasing:
        raise ValueError("sample dates must be unique and increasing")
    t, w = _as_indicator("trait", trait), _as_indicator("winner", winner)
    known = np.isfinite(t) & np.isfinite(w)
    has_t, has_w = known & (t == 1.0), known & (w == 1.0)
    per = np.stack([known.sum(1), has_t.sum(1), has_w.sum(1), (has_t & has_w).sum(1)], axis=1).astype("float64")
    n, n_t, n_w, n_tw = per.sum(0)
    if n_t in (0, n) or n_w in (0, n):
        raise ValueError(f"no contrast: {int(n_t)} trait rows and {int(n_w)} winners in {int(n)} known rows")
    dates = len(per)
    if not 1 <= block <= dates // 2:
        raise ValueError(f"block must be 1..{dates // 2} dates (two blocks at least), got {block}")
    if draws < MIN_DRAWS:
        raise ValueError(f"draws must be at least {MIN_DRAWS}, got {draws}")
    if not 0.0 < ci < 1.0 or not 0.0 <= max_undefined < 1.0:
        raise ValueError("ci must be in (0, 1) and max_undefined in [0, 1)")

    lift = (n_tw / n_t) / (n_w / n)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, dates - block + 1, size=(draws, math.ceil(dates / block)))
    rows = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :dates]
    s = per[rows].sum(axis=1)
    defined = (s[:, 1] > 0) & (s[:, 2] > 0)
    boot = (s[defined, 3] / s[defined, 1]) / (s[defined, 2] / s[defined, 0])
    undefined = 1.0 - defined.mean()
    if undefined > max_undefined:
        interval: Optional[list] = None
        logger.warning("%.1f%% of draws have no trait row or no winner: interval refused", 100 * undefined)
    else:
        interval = [float(q) for q in np.quantile(boot, [(1 - ci) / 2, (1 + ci) / 2])]
    return {"rows": int(n), "rows_unknown": int(t.size - n), "dates": dates,
            "p_winner": float(n_w / n), "p_trait": float(n_t / n),
            "p_trait_given_winner": float(n_tw / n_w), "p_winner_given_trait": float(n_tw / n_t),
            "p_winner_given_not_trait": float((n_w - n_tw) / (n - n_t)),
            "lift": float(lift), "lift_interval": interval, "ci": ci, "block_dates": block, "draws": draws,
            "undefined_draws": float(undefined)}


def _require_prices(close: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(close, pd.DataFrame) or close.empty:
        raise ValueError("close must be a non-empty DataFrame")
    if not close.index.is_unique or not close.index.is_monotonic_increasing:
        raise ValueError("close's sessions must be unique and increasing")
    c = close.astype("float64")
    if (c <= 0).to_numpy().any() or np.isinf(c.to_numpy()).any():
        raise ValueError("close holds a non-positive or infinite price")
    return c


def _require_mask(eligible: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    if not (eligible.index.equals(close.index) and eligible.columns.equals(close.columns)):
        raise ValueError("eligible must have close's sessions and symbols")
    if eligible.isna().to_numpy().any() or not all(dt == bool for dt in eligible.dtypes):
        raise ValueError("eligible must be boolean with no missing values")
    return eligible


def forward_max_gain(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """The largest close in the next ``horizon`` sessions over today's close, minus 1.

    Unknown on the last ``horizon`` sessions (the window runs past the data) and where the window has no close.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1 session, got {horizon}")
    c = _require_prices(close)
    if len(c) <= horizon:
        raise ValueError(f"{len(c)} sessions leave no complete {horizon}-session window")
    peak = c[::-1].rolling(horizon, min_periods=1).max()[::-1].shift(-1)
    gain = peak / c - 1.0
    gain.iloc[-horizon:] = np.nan
    return gain


def winners(close: pd.DataFrame, eligible: pd.DataFrame, horizon: int, top: float) -> pd.DataFrame:
    """1 where the forward peak gain is in the top ``top`` share of the eligible names that session, else 0;
    NaN off the universe or where the outcome is unknown."""
    if not 0.0 < top < 0.5:
        raise ValueError(f"top must be a share in (0, 0.5), got {top}")
    gain = forward_max_gain(close, horizon).where(_require_mask(eligible, close))
    pct = gain.rank(axis=1, pct=True)
    return (pct > 1.0 - top).astype("float64").where(gain.notna())


def rs_rating(close: pd.DataFrame, eligible: pd.DataFrame, lookback: int = 252) -> pd.DataFrame:
    """O'Neil's RS Rating (p. 344): the ``lookback``-session price change as a percentile, 1-99, among the
    eligible names that session; NaN off the universe or without the history."""
    from nse_engine.signals import momentum_raw

    c = _require_prices(close)
    change = momentum_raw(c, lookback, 0).where(_require_mask(eligible, close))
    return np.ceil(change.rank(axis=1, pct=True) * 99.0)


def rs_study(close: pd.DataFrame, eligible: pd.DataFrame, start: str, end: str, horizon: int = 252,
             top: float = 0.05, rs_min: float = BOOK_MEAN_RS, step: int = 21, draws: int = DEFAULT_DRAWS,
             seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The book's RS claim replicated on the engine's universe, then read the other way, whole and by period."""
    if pd.Timestamp(end) >= HOLDOUT_FROM or close.index.max() >= HOLDOUT_FROM:
        raise ValueError(f"the data reaches the sealed holdout ({HOLDOUT_FROM.date()} on)")
    if step < 1:
        raise ValueError(f"step must be at least 1 session, got {step}")
    rs = rs_rating(close, eligible)
    win = winners(close, eligible, horizon, top)
    sample = close.loc[start:end].index[::step]
    rs, win = rs.loc[sample], win.loc[sample]
    block = max(1, math.ceil(horizon / step))
    on_win = rs.to_numpy()[(win == 1.0).to_numpy()]
    no_rs = int(np.isnan(on_win).sum())           # no close a year back (a suspension): left out and counted
    on_win = on_win[~np.isnan(on_win)]
    if on_win.size == 0:
        raise ValueError("no winners with an RS Rating in the sample")
    mean_rs = float(on_win.mean())
    out: Dict[str, Any] = {
        "sample_dates": len(sample), "first": str(sample[0].date()), "last": str(sample[-1].date()),
        "horizon_sessions": horizon, "top_share": top, "step_sessions": step,
        "replication": {"book_mean_rs": BOOK_MEAN_RS, "tolerance": RS_TOLERANCE, "winners": int(on_win.size),
                        "winners_without_rs": no_rs,
                        "mean_rs_of_winners": mean_rs, "median_rs_of_winners": float(np.median(on_win)),
                        "winners_with_rs_80_up": float((on_win >= 80).mean()),
                        "replicated": bool(abs(mean_rs - BOOK_MEAN_RS) <= RS_TOLERANCE)},
    }
    high = (rs >= rs_min).astype("float64").where(rs.notna())
    low = (rs <= 100 - rs_min).astype("float64").where(rs.notna())
    out[f"rs_{rs_min:g}_up"] = trait_lift(high, win, block, draws, seed)
    out[f"rs_{100 - rs_min:g}_down"] = trait_lift(low, win, block, draws, seed)
    by_period = {}
    for a, b in PERIODS:
        rows = (high.index >= a) & (high.index <= b)
        if rows.sum() >= 2 * block and win.loc[rows].notna().any().any():
            by_period[f"{a[:4]}-{b[2:4]}"] = trait_lift(high.loc[rows], win.loc[rows], block, draws, seed)
    out["by_period"] = by_period
    return out


def _panels(store: str, config_path: str, data_start: str, end: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The store's adjusted closes and the deployed config's universe, loaded as the engine loads them."""
    from nse_engine.config import EngineConfig
    from nse_engine.data.panel import load_market_data
    from nse_engine.universe import compute_universe_panel

    if pd.Timestamp(end) >= HOLDOUT_FROM:
        raise ValueError(f"--end reaches the sealed holdout ({HOLDOUT_FROM.date()} on)")
    cfg = EngineConfig.from_dict(json.loads(Path(config_path).read_text()))
    data = load_market_data(store, data_start, end, series=cfg.data.series,
                            min_median_value_inr=cfg.data.load_min_median_value_inr,
                            float_dtype=cfg.data.float_dtype, include_symbols=cfg.sleeves.symbols,
                            adjust_dividends=cfg.data.adjust_dividends)
    mask = compute_universe_panel(data, cfg.universe, exclude=tuple(cfg.sleeves.symbols)).mask
    close = data.close.astype("float64")
    eligible = mask.reindex(index=close.index, columns=close.columns, fill_value=False).fillna(False).astype(bool)
    return close, eligible


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nse_engine.validation.trait_lift",
                                 description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--store", default="data/nse_engine/store")
    ap.add_argument("--config", default="config/nse_engine_deployed.json")
    ap.add_argument("--data-start", default="2006-01-02", help="history the universe and RS are computed from")
    ap.add_argument("--start", default="2008-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--horizon", type=int, default=252)
    ap.add_argument("--top", type=float, default=0.05)
    ap.add_argument("--rs-min", type=float, default=BOOK_MEAN_RS)
    ap.add_argument("--step", type=int, default=21)
    ap.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    close, eligible = _panels(args.store, args.config, args.data_start, args.end)
    out = rs_study(close, eligible, args.start, args.end, args.horizon, args.top, args.rs_min, args.step,
                   args.draws, args.seed)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
