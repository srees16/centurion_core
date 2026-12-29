"""
NSE engine: target generation (shared by backtest and live) and the
event-driven backtest simulator with run recording.

Timeline of one backtest day ``u``
----------------------------------
1. Idle cash accrues ``costs.IDLE_CASH_YIELD_ANNUAL / 252``: nothing since cost
   model 4, as in a Kite account (``config.cash_yield_annual`` is ignored).
2. Held symbols with no data after an earlier date (delisted) are liquidated
   at their last close.
3. Gap stops: a stop set at an earlier close triggers at the open when
   ``open_u <= stop`` and fills at the open.
4. Orders decided at close ``u - 1 - lag_days`` fill at ``open_u``: sells
   first, then buys with the available cash (scaled down if insufficient),
   each capped at ``max_participation`` of the median traded value known at
   the decision, with impact and statutory costs.  An ETF's open is held
   within ``ETF_OPEN_BAND`` of the close (:func:`costs.fillable_open`).
5. Intraday stops: ``low_u <= stop`` fills at ``min(open_u, stop)``.
6. Mark to market at the close (last close for suspended symbols).
7. After the close, :func:`generate_targets` produces the next targets; stops
   of current holdings are updated immediately (never lowered).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from nse_engine.allocator import allocate, basket_vol
from nse_engine.config import EngineConfig
from nse_engine.costs import (COST_MODEL_VERSION, IDLE_CASH_YIELD_ANNUAL, circuit_locks, fillable_open, fractional_units,
                               median_traded_value, simulate_fill)
from nse_engine import live_rules as lr
from nse_engine.drawdown import NORMAL as DD_NORMAL, DrawdownDecision, DrawdownTracker, summarise as dd_summarise
from nse_engine.metrics import compute_metrics
from nse_engine.portfolio import (
    EXIT_RANK,
    apply_no_trade_buffer,
    check_book_weights,
    atr_panel,
    core_weights,
    exit_reason,
    select_names,
    stop_fill_price,
    trailing_stop,
)
from nse_engine.data.reference import load_for_cause_exits
from nse_engine.regime import compute_regime, require_index_from
from nse_engine.signals import compute_signal_panels, daily_returns, realised_vol
from nse_engine.sleeves import compute_sleeve_panels, sleeve_weights
from nse_engine.types import DATA_HASH_VERSION, BacktestResult, Holding, MarketData, TargetPortfolio, Trade
from nse_engine.universe import compute_universe_panel
from nse_engine.validation.trials import runtime_stamp

logger = logging.getLogger(__name__)

EXIT_SLEEVE_TREND = "sleeve_trend_exit"
NOTE_REBALANCE = "rebalance_day"
REPO_ROOT = Path(__file__).resolve().parents[1]


# ============================================================================
# cache
# ============================================================================


class EngineCache:
    """Causal indicator panels for one ``MarketData`` + ``EngineConfig``.

    Every panel's row ``t`` depends only on rows ``<= t``, so a cache built on
    the full history gives the same decision at ``t`` as one built on
    ``data.until(t)``.
    """

    def __init__(self, data: MarketData, config: EngineConfig):
        t0 = time.perf_counter()
        self.config = config
        self.dates: pd.DatetimeIndex = pd.DatetimeIndex(data.dates)
        self._dates_i8 = self.dates.as_unit("ns").asi8
        self.columns: pd.Index = data.close.columns
        self.symbols: List[str] = [str(c) for c in self.columns]
        self.sym_index: Dict[str, int] = {s: i for i, s in enumerate(self.symbols)}
        self.name_rank = np.argsort(np.argsort(np.array(self.symbols, dtype=object)))
        # LN-T15: the name each renamed column traded under, by first position (ties break on the name in force)
        self.name_segments: Dict[int, List[Tuple[int, str]]] = {
            self.sym_index[c]: [(int(self.dates.searchsorted(pd.Timestamp(d))), str(n)) for d, n in segs]
            for c, segs in (getattr(data, "trade_names", None) or {}).items() if c in self.sym_index}
        self._data_id = id(data.close)
        self.sectors: Dict[str, str] = dict(data.sectors or {})
        self.sector_history = data.sector_history
        self.data_hash = data.data_hash

        close_df = data.close.astype("float64")
        self.close = close_df.to_numpy()
        self.open = fillable_open(data.open, data.close, data.etfs).to_numpy(dtype="float64")
        self.high = data.high.to_numpy(dtype="float64")
        self.low = data.low.to_numpy(dtype="float64")
        self.close_ffill = close_df.ffill().to_numpy()
        finite = np.isfinite(self.close)
        n = len(self.dates)
        has = finite.any(axis=0)
        self.last_valid_pos = np.where(has, n - 1 - np.argmax(finite[::-1], axis=0), -1)
        self.locked_down, self.locked_up = (circuit_locks(self.high, self.low, self.close)
                                            if config.portfolio.respect_circuit_locks else (None, None))
        # What a holder got for a stock that left for a restricted series (SB3); the US store has its own rule.
        self.exit_ratio = np.ones(len(self.symbols))
        if config.costs.market == "NSE":
            for sym, ratio in load_for_cause_exits().items():
                if sym in self.sym_index:
                    self.exit_ratio[self.sym_index[sym]] = ratio

        returns_df = daily_returns(close_df)
        self.returns = returns_df.to_numpy()
        self.vol_ann = realised_vol(returns_df, config.portfolio.vol_lookback_days).to_numpy()
        self.atr = atr_panel(data.high, data.low, data.close, config.portfolio.atr_lookback).to_numpy()
        self.adv = median_traded_value(data.value, config.costs.adv_lookback_days).to_numpy()

        self.sleeves = compute_sleeve_panels(close_df, config.sleeves, config.allocator.vol_lookback_days)
        self.sleeve_syms = list(self.sleeves.symbols)
        self.sleeve_idx = np.array([self.sym_index[s] for s in self.sleeve_syms], dtype=int)
        self.sleeve_in_trend = self.sleeves.in_trend.to_numpy(dtype=bool)
        self.sleeve_vol = self.sleeves.vol.to_numpy()

        self.universe = compute_universe_panel(data, config.universe, exclude=self.sleeve_syms)
        self.universe_mask = self.universe.mask.to_numpy()

        self.signals = compute_signal_panels(close_df, self.universe.mask, config.signals, returns_df,
                                             delivery_pct=data.delivery_pct)
        self.combined = self.signals.combined.to_numpy()
        self.warmup = self.signals.warmup.to_numpy()

        require_index_from(data.index_close, config.start, config.regime)
        self.regime = compute_regime(data.index_close, close_df, self.universe.mask, config.regime)
        self.regime_state = self.regime.state.to_numpy()
        self.regime_scale = self.regime.scale.to_numpy()
        self.regime_switched = self.regime.switched().to_numpy()
        # Rebalance days: calendar period starts (anchor-independent) or every n rows from row 0 (legacy)
        every = max(int(config.portfolio.rebalance_every_n_days), 1)
        if config.portfolio.calendar_schedule:
            from nse_engine.calendar import period_start_mask
            self.rebalance_day = period_start_mask(data.dates, every)
        else:
            self.rebalance_day = (np.arange(n) % every) == 0
        self.build_seconds = time.perf_counter() - t0
        logger.info("EngineCache built in %.1fs (%d dates x %d symbols)", self.build_seconds, n, len(self.symbols))

    def names_in_force(self, pos: int, cols: np.ndarray) -> np.ndarray:
        """Rank of each column's name in force at ``pos`` among ``cols`` (tracker LN-T15).

        A column renamed later still trades under its old name at ``pos``, so a
        rename never reorders an earlier decision's ties.
        """
        names = []
        for j in cols:
            name = self.symbols[int(j)]
            for p, n in self.name_segments.get(int(j), ()):
                if p > pos:
                    break
                name = n
            names.append(name)
        return np.argsort(np.argsort(np.array(names, dtype=object), kind="stable"), kind="stable")

    def position(self, as_of: pd.Timestamp) -> int:
        """Row of the last trading date <= ``as_of``."""
        return int(np.searchsorted(self._dates_i8, _ts_i8(as_of), side="right")) - 1

    def first_position_on_or_after(self, date: pd.Timestamp) -> int:
        return int(np.searchsorted(self._dates_i8, _ts_i8(date), side="left"))

    def sectors_on(self, pos: int) -> Dict[str, str]:
        """The sector map a decision at row ``pos`` may use: the latest dated snapshot on or before
        that day, none before the first (SB2); without snapshots, ``data.sectors`` for every day."""
        if self.sector_history is None:
            return self.sectors
        found: Dict[str, str] = {}
        for date, sectors in self.sector_history:
            if date > self.dates[pos]:
                break
            found = sectors
        return found

    def matches(self, data: MarketData, config: EngineConfig) -> bool:
        if not (config is self.config or config == self.config):
            return False
        if id(data.close) == self._data_id and len(data.dates) == len(self.dates):
            return True
        return len(data.dates) == len(self.dates) and data.dates.equals(self.dates) and data.close.columns.equals(self.columns)


def _ts_i8(date) -> int:
    ts = pd.Timestamp(date)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return int(ts.as_unit("ns").value)


def _ensure_cache(data: MarketData, config: EngineConfig, cache: Optional[EngineCache]) -> EngineCache:
    if cache is not None and cache.matches(data, config):
        return cache
    if cache is not None:
        logger.warning("EngineCache does not match data/config; rebuilding")
    return EngineCache(data, config)


# ============================================================================
# targets
# ============================================================================


def _stop_for(cache: EngineCache, j: int, pos: int, h: Optional[Holding]) -> Optional[float]:
    k = cache.config.portfolio.stop_atr_multiple
    atr = cache.atr[pos, j]
    if h is None:
        return trailing_stop(cache.close[pos, j], atr, k, None)
    ep = cache.first_position_on_or_after(h.entry_date)
    ep = min(max(ep, 0), pos)
    seg = cache.close[ep : pos + 1, j]
    highest = float(np.nanmax(seg)) if np.isfinite(seg).any() else float("nan")
    return trailing_stop(highest, atr, k, h.stop_price)


def generate_targets(
    data: MarketData,
    config: EngineConfig,
    as_of: pd.Timestamp,
    holdings: Optional[Mapping[str, Holding]] = None,
    cache: Optional[EngineCache] = None,
    *,
    equity: Optional[float] = None,
    stopped_out: Optional[Mapping[str, pd.Timestamp]] = None,
    drawdown: Optional[DrawdownDecision] = None,
) -> TargetPortfolio:
    """Target portfolio after the close of ``as_of`` (uses rows <= as_of only).

    Parameters
    ----------
    holdings : current positions (core stocks and sleeve ETFs).
    equity : total account equity in INR.  Needed for the no-trade buffer,
        the minimum trade value and for keeping drifted weights on
        non-rebalance days; without it targets are pure model weights.
    stopped_out : symbol -> date of its last stop-out, for the stop cooldown.
    drawdown : today's decision of the drawdown rule (``nse_engine.drawdown``),
        when the caller runs it: scales core exposure, blocks new entries and
        adds outside ``normal``, and forces a rebalance when the state changed.
    """
    cache = _ensure_cache(data, config, cache)
    pos = cache.position(as_of)
    if pos < 0:
        raise ValueError(f"as_of {as_of} precedes the data")
    pcfg = config.portfolio
    date = cache.dates[pos]
    holdings = {s: h for s, h in (holdings or {}).items() if h is not None and float(h.quantity) > 0}
    notes: List[str] = []
    if cache.warmup[pos]:
        notes.append("signal_warmup: forecast normalisers have fewer than normalizer_min_obs dates")

    sleeve_set = set(cache.sleeve_syms)
    uni = np.flatnonzero(cache.universe_mask[pos])
    fc = cache.combined[pos]
    cand = uni[np.isfinite(fc[uni]) & (fc[uni] > 0)]
    order = cand[np.lexsort((cache.name_rank[cand], cache.names_in_force(pos, cand), -fc[cand]))]
    rank_syms = [cache.symbols[j] for j in order]
    ranks = pd.Series(np.arange(1, len(order) + 1, dtype="int64"), index=rank_syms)
    rank_map = dict(zip(rank_syms, range(1, len(order) + 1)))

    close_row = cache.close_ffill[pos]
    current_w: Dict[str, float] = {}
    if equity is not None and equity > 0:
        for s, h in holdings.items():
            j = cache.sym_index.get(s)
            px = close_row[j] if j is not None else np.nan
            if np.isfinite(px):
                current_w[s] = float(h.quantity) * float(px) / float(equity)

    exits: Dict[str, str] = {}
    stops: Dict[str, float] = {}
    kept: List[str] = []
    frozen: List[str] = []  # held but not trading today
    for s, h in holdings.items():
        if s in sleeve_set:
            continue
        j = cache.sym_index.get(s)
        if j is None:
            exits[s] = EXIT_RANK
            notes.append(f"{s}: not in market data; exit")
            continue
        if not np.isfinite(cache.close[pos, j]):
            frozen.append(s)
            if h.stop_price is not None:
                stops[s] = float(h.stop_price)
            notes.append(f"{s}: no price on {date.date()}; held without evaluation")
            continue
        reason = exit_reason(rank_map.get(s), float(fc[j]), float(cache.low[pos, j]), h.stop_price, pcfg.exit_rank)
        if reason:
            exits[s] = reason
            continue
        kept.append(s)
        st = _stop_for(cache, j, pos, h)
        if st is not None:
            stops[s] = st

    blocked = set(exits)  # nothing that exits today is re-bought today
    for s, d in (stopped_out or {}).items():
        dp = cache.first_position_on_or_after(d)
        if 0 <= pos - dp < pcfg.stop_cooldown_days:
            blocked.add(s)

    in_trend = {cache.sleeve_syms[k]: bool(cache.sleeve_in_trend[pos, k]) for k in range(len(cache.sleeve_syms))}
    for s in holdings:
        if s in sleeve_set and not in_trend.get(s, False):
            exits[s] = EXIT_SLEEVE_TREND

    core_holdings = [s for s in holdings if s not in sleeve_set]
    rebalance = bool(cache.rebalance_day[pos]) or not core_holdings or bool(cache.regime_switched[pos])
    regime_scale = float(cache.regime_scale[pos])
    state = str(cache.regime_state[pos])
    if cache.regime_switched[pos]:
        notes.append(f"regime_switch:{state}")
    dd_state, dd_scale, entries_ok = DD_NORMAL, 1.0, True
    if drawdown is not None:
        dd_state, dd_scale, entries_ok = drawdown.state, float(drawdown.scale), bool(drawdown.allow_entries)
        if drawdown.changed:
            rebalance = True
            notes.append(f"drawdown_switch:{dd_state}")
    scale = regime_scale * dd_scale

    def allocate_book(core_names: List[str], sleeve_names: List[str]) -> Tuple[Dict[str, float], Dict[str, float]]:
        idx = [cache.sym_index[s] for s in core_names]
        rel = core_weights(
            pd.Series(fc[idx], index=core_names), pd.Series(cache.vol_ann[pos, idx], index=core_names), pcfg,
            cache.sectors_on(pos)
        ) if core_names else pd.Series(dtype="float64")
        s_k = [cache.sleeve_syms.index(s) for s in sleeve_names]
        rel_s = sleeve_weights(
            pd.Series(True, index=sleeve_names), pd.Series(cache.sleeve_vol[pos, s_k], index=sleeve_names)
        ) if sleeve_names else pd.Series(dtype="float64")
        lb = config.allocator.vol_lookback_days
        lo = max(0, pos - lb + 1)
        c_vol = basket_vol(rel.to_numpy(), cache.returns[lo : pos + 1, [cache.sym_index[s] for s in rel.index]]) if len(rel) else float("nan")
        s_vol = basket_vol(rel_s.to_numpy(), cache.returns[lo : pos + 1, [cache.sym_index[s] for s in rel_s.index]]) if len(rel_s) else float("nan")
        alloc = allocate(c_vol, s_vol, bool(len(rel) and rel.sum() > 0), bool(len(rel_s)), scale, config.allocator)
        notes.extend(alloc.notes)
        cw = {s: float(w * alloc.core_capital) for s, w in rel.items() if w * alloc.core_capital > 0}
        sw = {s: float(w * alloc.sleeve_capital) for s, w in rel_s.items() if w * alloc.sleeve_capital > 0}
        return cw, sw

    if rebalance:
        notes.append(NOTE_REBALANCE)
        selected, dropped = select_names(kept, ranks, blocked | set(frozen), pcfg)
        for s in dropped:
            exits[s] = EXIT_RANK
            stops.pop(s, None)
        if not entries_ok:
            selected = [s for s in selected if s in kept]     # no new core names
            notes.append(f"drawdown:{dd_state}: no new entries")
        active_sleeves = [s for s in cache.sleeve_syms if in_trend[s]]
        core_t, sleeve_t = allocate_book(selected, active_sleeves)
        if not entries_ok:                                     # never add to a core name either
            core_t = {s: (min(w, current_w[s]) if s in current_w else w) for s, w in core_t.items()}
        target = {**core_t, **sleeve_t}
        for s in frozen:
            if s in current_w:
                target[s] = current_w[s]
        if current_w:
            buffered = apply_no_trade_buffer(target, current_w, float(equity), pcfg.no_trade_buffer, pcfg.min_trade_value_inr)
            if sum(buffered.values()) > config.allocator.max_gross + 1e-12:
                notes.append("buffer disabled: buffered weights exceeded max_gross")
                buffered = {s: w for s, w in target.items() if w > 0}
            weights = buffered
        else:
            weights = {s: w for s, w in target.items() if w > 0}
        for s in weights:
            if s not in stops and s not in sleeve_set:
                j = cache.sym_index[s]
                st = _stop_for(cache, j, pos, holdings.get(s))
                if st is not None:
                    stops[s] = st
    else:
        if current_w:
            weights = {s: current_w[s] for s in kept + frozen if s in current_w}
            for s in cache.sleeve_syms:
                if s in holdings and s not in exits and s in current_w:
                    weights[s] = current_w[s]
            if pcfg.refill_exits and entries_ok and scale > 0 and equity is not None and equity > 0:
                held_sleeves = [s for s in cache.sleeve_syms if s in weights]
                selected, _ = select_names(kept + frozen, ranks, blocked | set(frozen), pcfg)
                new = [s for s in selected if s not in kept and s not in frozen]
                if new:
                    core_t, sleeve_t = allocate_book(selected, held_sleeves)
                    room = sum(core_t.values()) + sum(sleeve_t.values()) - sum(weights.values())
                    want = {s: core_t.get(s, 0.0) for s in new if core_t.get(s, 0.0) > 0}
                    total = sum(want.values())
                    if room > 1e-9 and total > 0:
                        k = min(1.0, room / total)
                        added = []
                        for s, w in want.items():
                            if w * k * float(equity) >= pcfg.min_trade_value_inr:
                                weights[s] = w * k
                                added.append(s)
                                j = cache.sym_index[s]
                                st = _stop_for(cache, j, pos, None)
                                if st is not None:
                                    stops[s] = st
                        if added:
                            notes.append(f"refill: {len(added)} entr{'y' if len(added) == 1 else 'ies'} "
                                         f"for freed slots ({', '.join(added)})")
        else:
            notes.append("no equity given on a non-rebalance day: model weights over current holdings")
            held_sleeves = [s for s in cache.sleeve_syms if s in holdings and s not in exits]
            core_t, sleeve_t = allocate_book(kept, held_sleeves)
            weights = {**core_t, **sleeve_t}

    gross = sum(weights.values())
    if gross > config.allocator.max_gross + 1e-12:
        k = config.allocator.max_gross / gross
        weights = {s: w * k for s, w in weights.items()}
        notes.append("weights scaled to max_gross")
    check_book_weights(weights, config.allocator.max_gross)
    stops = {s: v for s, v in stops.items() if s in weights and s not in sleeve_set}

    forecasts = {s: float(fc[cache.sym_index[s]]) for s in rank_syms}
    for s in holdings:
        j = cache.sym_index.get(s)
        if j is not None and np.isfinite(fc[j]):
            forecasts[s] = float(fc[j])
    return TargetPortfolio(
        as_of=date,
        weights=weights,
        stops=stops,
        forecasts=forecasts,
        ranks=rank_map,
        core_weights={s: w for s, w in weights.items() if s not in sleeve_set},
        sleeve_weights={s: w for s, w in weights.items() if s in sleeve_set},
        exits=exits,
        regime=state,
        regime_scale=regime_scale,
        universe_size=int(len(uni)),
        notes=notes,
        drawdown_state=dd_state,
        drawdown_scale=dd_scale,
    )


# ============================================================================
# backtest
# ============================================================================


@dataclass
class _Order:
    decision_pos: int
    target_qty: Dict[str, int]
    stops: Dict[str, float]
    reasons: Dict[str, str]


@dataclass
class _Book:
    cash: float
    positions: Dict[str, Holding] = field(default_factory=dict)
    trades: List[Trade] = field(default_factory=list)
    stopped_out: Dict[str, pd.Timestamp] = field(default_factory=dict)
    stopped_pos: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


def _record_trade(book: _Book, date, sym, side, fill, reason, fractional: bool = False) -> None:
    book.trades.append(
        Trade(
            date=date, symbol=sym, side=side, quantity=fill.quantity if fractional else int(fill.quantity),
            price=float(fill.price), value_inr=float(fill.value_inr), cost_inr=float(fill.cost_inr), reason=reason,
            requested_quantity=fill.requested_quantity if fractional else int(fill.requested_quantity),
        )
    )


def _sell(book: _Book, cache: EngineCache, sym: str, qty: int, price: float, adv: float, date, reason: str, cap: bool) -> int:
    frac = cache.config.portfolio.fractional_shares
    fill = simulate_fill("SELL", qty, price, adv, date, cache.config.costs, apply_cap=cap, symbol=sym, fractional=frac)
    if fill.quantity <= 0:
        return 0
    book.cash += fill.value_inr - fill.cost_inr
    h = book.positions[sym]
    h.quantity -= fill.quantity
    if h.quantity <= 1e-9:                                 # whole shares: <= 0; fractions: no float dust left
        del book.positions[sym]
    _record_trade(book, date, sym, "SELL", fill, reason, frac)
    return fill.quantity


FILL_RULES = ("open", "live")
#: How buys are funded at an open.  "model": by the cash after that open's sells, as recorded runs do.  "live"
#: (LN-T11): only by the cash free before the open - Zerodha could not confirm (5 Nov 2026) that a buy AMO may
#: spend a sell AMO filled at the same open - so a sale funds later buys.  "live" is a reference run, outside the
#: config hash and never recorded (FND1, plan 5bt).
FUNDING = ("model", "live")


@dataclass(frozen=True)
class _LiveRules:
    """Live's order rules for ``fill_rule="live"`` (tracker LN-T21), from the live constants."""

    buy_band: float              # a buy's limit above the decision close
    sell_band: float             # a sell's limit below it
    gtt_buffer: float            # a stop GTT's limit below its trigger
    factor: np.ndarray           # close / as-printed close: a change between decision and fill is an ex-date


def _live_rules(data: MarketData) -> _LiveRules:
    from kite_connect.trading.gtt_stops import DEFAULT_LIMIT_BUFFER_PCT
    from kite_connect.trading.nse_engine_executor import EXIT_LIMIT_BAND_BPS, ORDER_LIMIT_BAND_BPS

    close = data.close.astype("float64")
    raw = getattr(data, "close_unadj", None)
    factor = (close / raw.reindex_like(close).astype("float64")).to_numpy() if raw is not None \
        else np.ones(close.shape)
    return _LiveRules(ORDER_LIMIT_BAND_BPS / 1e4, EXIT_LIMIT_BAND_BPS / 1e4, DEFAULT_LIMIT_BUFFER_PCT / 100, factor)


def _live_fill(live: _LiveRules, cache: EngineCache, book: _Book, side: str, sym: str, j: int, u: int,
               dpos: int) -> Optional[float]:
    """The price live's after-market limit order gets at session ``u``, None when it gets none: an ex-date
    between decision and fill holds it back, as live does (LN-T4), and an unmarketable day leaves it unfilled."""
    date = cache.dates[u]
    f0, f1 = live.factor[dpos, j], live.factor[u, j]
    if np.isfinite(f0) and np.isfinite(f1) and abs(f1 / f0 - 1.0) > 1e-5:    # above float32 noise (~1e-7)
        book.notes.append(f"{date.date()} {sym}: live: {side} held back over an ex-date")
        return None
    limit = cache.close[dpos, j] * (1 + live.buy_band if side == "BUY" else 1 - live.sell_band)
    kind, px = lr.limit_fill(side, cache.open[u, j], cache.high[u, j], cache.low[u, j], limit)
    if kind != lr.OPEN:
        book.notes.append(f"{date.date()} {sym}: live: {side} " + ("filled at its limit" if kind == lr.AT_LIMIT
                                                                   else "limit unfilled"))
    return px


def _locked(locks: Optional[np.ndarray], u: int, j: int) -> bool:
    """Whether a circuit lock stops this fill; ``None`` when ``respect_circuit_locks`` is off."""
    return locks is not None and bool(locks[u, j])


def _execute_order(book: _Book, cache: EngineCache, order: _Order, u: int, skip: set,
                   live: Optional[_LiveRules] = None, funding: str = "model",
                   free: Optional[float] = None) -> None:
    cfg = cache.config
    free = book.cash if free is None else free            # funding "live": what the buys may spend
    frac = cfg.portfolio.fractional_shares
    date = cache.dates[u]
    min_val = cfg.portfolio.min_trade_value_inr
    dpos = order.decision_pos
    # sells first
    for sym in list(book.positions):
        h = book.positions[sym]
        tgt = order.target_qty.get(sym, 0) if frac else int(order.target_qty.get(sym, 0))
        if tgt >= h.quantity:
            continue
        j = cache.sym_index[sym]
        o = cache.open[u, j]
        if not np.isfinite(o) or o <= 0:
            book.notes.append(f"{date.date()} {sym}: no open, sell skipped")
            continue
        if _locked(cache.locked_down, u, j):
            book.notes.append(f"{date.date()} {sym}: locked at its lower circuit, sell skipped")
            continue
        diff = h.quantity - tgt
        if tgt > 0 and diff * o < min_val:
            continue
        if live is not None:
            o = _live_fill(live, cache, book, "SELL", sym, j, u, dpos)
            if o is None:
                continue
        got = _sell(book, cache, sym, diff, o, cache.adv[dpos, j], date, order.reasons.get(sym, "rebalance"), True)
        if got < diff:
            book.notes.append(f"{date.date()} {sym}: sell capped {got}/{diff}")
    # buys with available cash
    wanted = []
    for sym, tgt in order.target_qty.items():
        if sym in skip:
            continue
        cur = book.positions[sym].quantity if sym in book.positions else 0
        if tgt <= cur:
            continue
        j = cache.sym_index[sym]
        o = cache.open[u, j]
        if not np.isfinite(o) or o <= 0:
            continue
        diff = fractional_units(tgt - cur) if frac else int(tgt - cur)
        if diff * o < min_val:
            continue
        st = order.stops.get(sym) if sym not in book.positions else book.positions[sym].stop_price
        if st is not None and o <= st:
            book.notes.append(f"{date.date()} {sym}: open at/below stop, buy skipped")
            continue
        if _locked(cache.locked_up, u, j):
            book.notes.append(f"{date.date()} {sym}: locked at its upper circuit, buy skipped")
            continue
        if live is not None:
            o = _live_fill(live, cache, book, "BUY", sym, j, u, dpos)
            if o is None:
                continue
        fill = simulate_fill("BUY", diff, o, cache.adv[dpos, j], date, cfg.costs, symbol=sym, fractional=frac)
        if fill.quantity > 0:
            wanted.append([sym, j, fill])
    need = sum(f.value_inr + f.cost_inr for _, _, f in wanted)
    avail = max(book.cash if funding == "model" else min(book.cash, free), 0.0)
    if need > avail and need > 0:
        factor = avail / need
        for item in wanted:
            sym, j, f = item
            q = fractional_units(f.quantity * factor) if frac else int(math.floor(f.quantity * factor))
            item[2] = simulate_fill("BUY", q, f.price, cache.adv[dpos, j], date, cfg.costs, apply_cap=False, symbol=sym,
                                    fractional=frac)
            item[2] = dataclasses.replace(item[2], requested_quantity=f.requested_quantity)
        # integer rounding plus concave impact can still overshoot by pennies
        wanted.sort(key=lambda it: -it[2].value_inr)
        while sum(f.value_inr + f.cost_inr for _, _, f in wanted) > avail and wanted:
            sym, j, f = wanted[0]
            q = fractional_units(f.quantity * 0.999) if frac else f.quantity - 1
            wanted[0][2] = dataclasses.replace(
                simulate_fill("BUY", q, f.price, cache.adv[dpos, j], date, cfg.costs, apply_cap=False, symbol=sym,
                              fractional=frac),
                requested_quantity=f.requested_quantity,
            )
            if q <= 0:
                wanted.pop(0)
            wanted.sort(key=lambda it: -it[2].value_inr)
    for sym, j, f in wanted:
        if f.quantity <= 0:
            continue
        book.cash -= f.value_inr + f.cost_inr
        if sym in book.positions:
            h = book.positions[sym]
            tot = h.quantity + f.quantity
            h.avg_price = (h.avg_price * h.quantity + f.value_inr) / tot
            h.quantity = tot
        else:
            book.positions[sym] = Holding(
                symbol=sym, quantity=f.quantity if frac else int(f.quantity), avg_price=float(f.price),
                entry_date=date, stop_price=order.stops.get(sym),
            )
        _record_trade(book, date, sym, "BUY", f, order.reasons.get(sym, "rebalance"), frac)


def _projected_holdings(
    book: _Book, pending: Dict[int, _Order], cache: EngineCache, close_row: np.ndarray
) -> Dict[str, Holding]:
    """Holdings as they will be once in-flight orders fill (``lag_days > 0``).

    Each order carries absolute target quantities, so the latest pending order
    defines the projected book.  Deciding against it stops a delayed
    execution from re-sending, or undoing, orders that are already in flight.
    """
    latest_pos = max(pending)
    order = pending[latest_pos]
    frac = cache.config.portfolio.fractional_shares
    out: Dict[str, Holding] = {}
    for sym in sorted(set(book.positions) | set(order.target_qty)):
        qty = order.target_qty.get(sym, 0) if frac else int(order.target_qty.get(sym, 0))
        h = book.positions.get(sym)
        if qty <= 0 or (h is None and book.stopped_pos.get(sym, -1) > order.decision_pos):
            continue
        if h is not None:
            out[sym] = dataclasses.replace(h, quantity=qty)
        else:
            px = float(close_row[cache.sym_index[sym]])
            out[sym] = Holding(sym, qty, px, cache.dates[min(latest_pos, len(cache.dates) - 1)], order.stops.get(sym))
    return out


def run_backtest(
    data: MarketData,
    config: EngineConfig,
    *,
    record: bool = True,
    tag: str = "",
    lag_days: int = 0,
    cache: Optional[EngineCache] = None,
    manifest_extra: Optional[Mapping[str, object]] = None,
    fill_rule: str = "open",
    funding: str = "model",
) -> BacktestResult:
    """Simulate the engine between ``config.start`` and ``config.end``.

    Integer shares, INR accounting, fills at the open of ``t + 1 + lag_days``.
    Pass ``cache`` to reuse precomputed panels across runs with the same
    data and config (e.g. lag sensitivity).  ``manifest_extra`` adds fields to
    the recorded manifest (e.g. ``refresh_of`` for a registry refresh).
    ``fill_rule="live"`` fills as live's orders would (``nse_engine.live_rules``,
    tracker LN-T21): a reference run, outside the config hash and never
    recorded.  No stop fires on a buy's own day (its GTT is placed that
    evening); a top-up is stopped with the rest of its position.
    ``funding="live"`` spends only the cash free before each open on its buys
    (LN-T11, ``FUNDING``): a reference run at lag 0, never recorded.
    """
    if fill_rule not in FILL_RULES:
        raise ValueError(f"fill_rule must be one of {FILL_RULES}, not {fill_rule!r}")
    if fill_rule == "live" and record:
        raise ValueError("fill_rule='live' is a reference run: pass record=False")
    if funding not in FUNDING:
        raise ValueError(f"funding must be one of {FUNDING}, not {funding!r}")
    if funding != "model" and (record or lag_days):
        raise ValueError(f"funding={funding!r} is a reference run at lag 0: pass record=False, lag_days=0")
    t0 = time.perf_counter()
    cache = _ensure_cache(data, config, cache)
    live = _live_rules(data) if fill_rule == "live" else None
    dates = cache.dates
    s0 = int(dates.searchsorted(pd.Timestamp(config.start), side="left"))
    s1 = int(dates.searchsorted(pd.Timestamp(config.end), side="right")) - 1
    if s1 < s0:
        raise ValueError("no trading dates between config.start and config.end")
    lag = max(int(lag_days), 0)
    book = _Book(cash=float(config.initial_capital))
    sleeve_set = set(cache.sleeve_syms)
    pending: Dict[int, _Order] = {}
    daily_yield = IDLE_CASH_YIELD_ANNUAL / 252.0      # cost model 4: config.cash_yield_annual is ignored
    eq_vals: List[float] = []
    w_rows: List[Dict[str, float]] = []
    cfg_costs = config.costs
    frac = config.portfolio.fractional_shares
    tracker = DrawdownTracker(config.drawdown) if config.drawdown.enabled else None
    dd_rows: List[Dict[str, object]] = []

    for u in range(s0, s1 + 1):
        date = dates[u]
        if u > s0 and book.cash > 0:
            book.cash += book.cash * daily_yield
        # delisted symbols: liquidate at last close, less what a stock that left for cause fell after it (SB3)
        for sym in list(book.positions):
            j = cache.sym_index[sym]
            lv = cache.last_valid_pos[j]
            if lv < u:
                h = book.positions[sym]
                px = cache.close[lv, j] * cache.exit_ratio[j] if lv >= 0 else np.nan
                fill = simulate_fill("SELL", h.quantity, px, cache.adv[max(lv, 0), j], date, cfg_costs, apply_cap=False,
                                     symbol=sym, fractional=frac)
                book.cash += fill.value_inr - fill.cost_inr
                del book.positions[sym]
                _record_trade(book, date, sym, "SELL", fill, "delisted", frac)
                book.notes.append(f"{date.date()} {sym}: stopped trading after {dates[lv].date()}; liquidated at {px:.2f}")
        free = book.cash                                  # funding "live": before this open's stop and order sales
        stopped_today: set = set()
        carried: set = set()                              # live: a triggered stop GTT that did not fill today
        # gap stops at the open
        for sym in list(book.positions):
            h = book.positions[sym]
            if h.stop_price is None or sym in sleeve_set:
                continue
            j = cache.sym_index[sym]
            o = cache.open[u, j]
            if live is not None and np.isfinite(o) and o <= h.stop_price:
                kind, o = lr.stop_gtt_fill(o, cache.high[u, j], cache.low[u, j], h.stop_price,
                                           h.stop_price * (1 - live.gtt_buffer))
                if kind == lr.UNFILLED:
                    carried.add(sym)
                    book.notes.append(f"{date.date()} {sym}: live: stop GTT gapped below its limit, carried")
                    continue
                if kind == lr.AT_LIMIT:
                    book.notes.append(f"{date.date()} {sym}: live: stop GTT filled at its limit")
            if np.isfinite(o) and o <= h.stop_price and not _locked(cache.locked_down, u, j):
                _sell(book, cache, sym, h.quantity, o, cache.adv[u - 1, j] if u > 0 else np.nan, date, "stop", False)
                book.stopped_out[sym] = date
                book.stopped_pos[sym] = u
                stopped_today.add(sym)
        order = pending.pop(u, None)
        if order is not None:
            # never re-buy a name stopped out after the order was decided
            skip = stopped_today | {s for s, p in book.stopped_pos.items() if p > order.decision_pos}
            _execute_order(book, cache, order, u, skip, live, funding, free)
        # intraday stops
        for sym in list(book.positions):
            h = book.positions[sym]
            if h.stop_price is None or sym in sleeve_set:
                continue
            if live is not None and (h.entry_date == date or sym in carried):
                continue                                  # live: its GTT is placed tonight, or already failed today
            j = cache.sym_index[sym]
            px = stop_fill_price(cache.open[u, j], cache.low[u, j], h.stop_price, cfg_costs.stop_slippage_bps,
                                 h.stop_price * (1 - live.gtt_buffer) if live is not None else None)
            if px is not None and not _locked(cache.locked_down, u, j):
                _sell(book, cache, sym, h.quantity, px, cache.adv[u - 1, j] if u > 0 else np.nan, date, "stop", False)
                book.stopped_out[sym] = date
                book.stopped_pos[sym] = u
        # mark to market
        close_row = cache.close_ffill[u]
        pos_val = {s: h.quantity * close_row[cache.sym_index[s]] for s, h in book.positions.items()}
        equity = book.cash + float(sum(pos_val.values()))
        eq_vals.append(equity)
        w_rows.append({s: v / equity for s, v in pos_val.items()} if equity > 0 else {})
        dd_decision = tracker.update(equity) if tracker is not None else None
        if dd_decision is not None:
            dd_rows.append({"date": date, "equity": equity, "peak": dd_decision.peak,
                            "drawdown": dd_decision.drawdown, "state": dd_decision.state,
                            "scale": dd_decision.scale, "allow_entries": dd_decision.allow_entries,
                            "changed": dd_decision.changed})
        # decide after the close
        exec_pos = u + 1 + lag
        if exec_pos > s1:
            continue
        cooldown = config.portfolio.stop_cooldown_days
        recent_stops = {k: book.stopped_out[k] for k, p in book.stopped_pos.items() if u - p < cooldown}
        decision_holdings = _projected_holdings(book, pending, cache, close_row) if pending else book.positions
        tp = generate_targets(
            data, config, date, decision_holdings, cache, equity=equity, stopped_out=recent_stops,
            drawdown=dd_decision,
        )
        for s, h in book.positions.items():
            if s in tp.stops:
                h.stop_price = tp.stops[s]
        for o in pending.values():  # in-flight entries carry the latest stop too
            for s in list(o.stops):
                if s in tp.stops:
                    o.stops[s] = max(o.stops[s], tp.stops[s])
        tq: Dict[str, int] = {}
        for s, w in tp.weights.items():
            j = cache.sym_index[s]
            px = close_row[j]
            if np.isfinite(px) and px > 0 and w > 0:
                tq[s] = fractional_units(w * equity / px) if frac else int(math.floor(w * equity / px + 1e-6))
        reasons: Dict[str, str] = {}
        for s in set(tq) | set(book.positions):
            if s in tp.exits:
                reasons[s] = tp.exits[s]
            elif s in sleeve_set:
                reasons[s] = "sleeve"
            elif s not in tq and tp.drawdown_scale <= 0:
                reasons[s] = "drawdown"
            elif s not in tq and tp.regime_scale <= 0:
                reasons[s] = "regime"
            else:
                reasons[s] = "rebalance"
        pending[exec_pos] = _Order(decision_pos=u, target_qty=tq, stops=dict(tp.stops), reasons=reasons)

    idx = dates[s0 : s1 + 1]
    equity_s = pd.Series(eq_vals, index=idx, name="equity")
    prev = equity_s.shift(1)
    prev.iloc[0] = float(config.initial_capital)
    returns_s = (equity_s / prev - 1.0).rename("return")
    weights_df = pd.DataFrame(w_rows, index=idx, dtype="float64").fillna(0.0)
    weights_df.columns = [str(c) for c in weights_df.columns]
    trade_cols = [f.name for f in dataclasses.fields(Trade)]
    trades_df = pd.DataFrame([dataclasses.asdict(t) for t in book.trades], columns=trade_cols)
    metrics = compute_metrics(
        returns_s, equity_s, trades_df, weights_df, config.risk_free_annual, config.initial_capital
    )
    metrics["lag_days"] = float(lag)
    daily_state = None
    if dd_rows:
        daily_state = pd.DataFrame(dd_rows).set_index("date")
        for k, v in dd_summarise(daily_state["state"]).items():
            metrics[f"dd_rule_{k}"] = float(v)
    data_hash = data.data_hash or data.compute_hash()
    result = BacktestResult(
        equity=equity_s, returns=returns_s, weights=weights_df, trades=trades_df, metrics=metrics,
        config=config, data_hash=data_hash, notes=book.notes, daily_state=daily_state,
    )
    logger.info(
        "backtest %s..%s done in %.1fs (cache %.1fs): sharpe=%.2f cagr=%.3f",
        idx[0].date(), idx[-1].date(), time.perf_counter() - t0, cache.build_seconds,
        metrics.get("sharpe", float("nan")), metrics.get("cagr", float("nan")),
    )
    if record:
        record_run(result, config, tag=tag, lag_days=lag, extra=manifest_extra)
    return result


# ============================================================================
# run recording
# ============================================================================


def _git(*args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=15)
        return out.stdout if out.returncode == 0 else None
    except Exception:  # pragma: no cover - git missing
        return None


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def record_run(result: BacktestResult, config: EngineConfig, *, tag: str = "", lag_days: int = 0,
               extra: Optional[Mapping[str, object]] = None) -> Path:
    """Write the run directory and set ``result.run_id`` / ``result.run_dir``.

    ``extra`` fields are added to the manifest; they cannot override the
    standard ones.
    """
    chash = config.config_hash()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{stamp}_{chash[:8]}"
    run_dir = Path(config.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    manifest = {
        "run_id": run_id,
        "tag": tag,
        "config_hash": chash,
        "git_commit": commit.strip() if commit else None,
        "git_dirty": bool(status.strip()) if status is not None else None,
        "data_hash": result.data_hash,
        "data_hash_version": DATA_HASH_VERSION,
        "start": str(result.equity.index[0].date()) if len(result.equity) else None,
        "end": str(result.equity.index[-1].date()) if len(result.equity) else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": _json_safe(result.metrics),
        "lag_days": int(lag_days),
        "cost_model": COST_MODEL_VERSION,
        "runtime": runtime_stamp(),
    }
    for key, value in dict(extra or {}).items():
        manifest.setdefault(str(key), _json_safe(value))
    (run_dir / "config.json").write_text(config.to_json())
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    result.returns.rename("return").rename_axis("date").to_frame().to_csv(run_dir / "returns.csv")
    result.equity.rename("equity").rename_axis("date").to_frame().to_csv(run_dir / "equity.csv")
    result.trades.to_csv(run_dir / "trades.csv", index=False)
    result.weights.rename_axis("date").to_parquet(run_dir / "weights.parquet")
    if getattr(result, "daily_state", None) is not None:
        result.daily_state.rename_axis("date").to_csv(run_dir / "drawdown.csv")
    result.run_id = run_id
    result.run_dir = str(run_dir)
    logger.info("run recorded at %s", run_dir)
    return run_dir
