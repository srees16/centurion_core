"""
NSE engine executor: TargetPortfolio -> CNC orders + GTT stops.

``EngineExecutor.plan()`` has no side effects: it loads market data, asks the
engine for target weights (``nse_engine.engine.generate_targets``) and diffs
them against current holdings x equity.  ``execute(plan)`` sends the orders
through ``order_service`` (live) or ``PaperTrader`` (paper) and arms GTT
stops through ``gtt_stops``.

Real orders are sent only when BOTH ``CENTURION_PAPER_TRADE=false`` and
``CENTURION_NSE_ENGINE_LIVE=true`` AND the deployment file
(``config/nse_engine_deployed.json``, see ``nse_engine.deployment``) is not a
placeholder; otherwise execution is forced to paper and the reason is logged.

The engine config comes from the deployment file (``Deployment.live_config``:
the approved EngineConfig with ``start = paper_start_date``) unless a config
is injected.

Paper execution matches the backtest timeline (decide after close ``S``, fill
at the open of ``S+1``): ``execute(plan)`` stores the orders as PENDING in the
PaperTrader book and arms stops on current holdings; ``run_paper_session()``
at the next EOD run processes that session from the NSE store — gap stops at
the open, pending fills at the open with ``nse_engine.costs`` (participation
cap, impact, statutory charges; sells first, cash-limited buys), intraday
stops at ``min(open, stop)`` — then marks to the close and plans again.

Distribution shift: NEW-risk target weights (entries / increases, never exits
or stops) are scaled by ``position_size_multiplier`` from
``data/distribution_shift_state.json`` when that file was updated within the
last ``SHIFT_STATE_MAX_AGE_SESSIONS`` trading sessions.

Planning rules (see docs/nse_engine.md):
  * market data is always loaded from the SAME anchor (``config.start``
    minus ``WARMUP_YEARS``, as ``runners/run_nse_engine.py``) so rebalance-day
    counting and expanding normalisers match the backtest;
  * ``generate_targets`` receives holdings (with stop prices), ``equity`` and
    ``stopped_out`` — the engine then applies its own no-trade buffer / min
    trade value and keeps drifted weights on non-rebalance days, so only
    exits, stops and regime changes trade between rebalance days;
  * sells first, then buys; ``TargetPortfolio.exits`` ("stop",
    "forecast_exit", "rank_exit", "sleeve_trend_exit") are sold in full as
    reduce-only SELLs (``is_exit=True``);
  * executor-side no-trade buffer (``apply_buffer``) is OFF by default because
    the engine already buffered with ``equity`` — buffering twice would skip
    the engine's trades to the buffer edge; it can be enabled for target
    functions that do not buffer;
  * trades below ``portfolio.min_trade_value_inr`` are skipped (full exits are
    never skipped);
  * integer shares; buys never exceed available cash (cash + expected sell
    proceeds x ``sell_credit``, net of estimated costs: ``SELL_PROCEEDS_CREDIT``
    on paper, ``LIVE_SELL_PROCEEDS_CREDIT`` (none) in the live book).  Every NSE
    share settles T+1, and Zerodha credits a sale in full the same day, except
    a sale of shares still unsettled (bought the session before, T1 holdings):
    that credit comes the next day, so a holding's ``t1_quantity`` is left
    out of the proceeds the buys may spend.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from kite_connect.trading.nse_instruments import env_number
from kite_connect.trading.public_log import book_detail

logger = logging.getLogger(__name__)

_IST = timezone(timedelta(hours=5, minutes=30))


def kite_time(value) -> Optional[str]:
    """A Kite timestamp (a naive IST datetime, or its text) as ISO text in IST; None when absent or unreadable."""
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    ts = ts.tz_localize(_IST) if ts.tzinfo is None else ts.tz_convert(_IST)
    return ts.isoformat(timespec="seconds")


# Limit orders are placed this far through the reference (last close) price.
ORDER_LIMIT_BAND_BPS = env_number("CENTURION_ENGINE_LIMIT_BAND_BPS", 100, 0, 2000)   # NSE bands reach 20%
# Reduce-only SELLs (exits, trims, a disconnect's unwind) sit this far under the close, never below the next
# session's lower circuit (tracker LN-T14: over 2013-25, 500 bp clamped left the fewest sells unfilled, at the
# model's CAGR; 100 bp left all 19 sells of 24 Aug 2015 unfilled).  BUYs keep ORDER_LIMIT_BAND_BPS.
EXIT_LIMIT_BAND_BPS = env_number("CENTURION_ENGINE_EXIT_BAND_BPS", 500, 0, 2000)
# ... and this far when tonight's quotes (the circuit) cannot be read: inside every 2% band.
EXIT_FALLBACK_BAND_BPS = 190.0
#: NSE's price bands; a band read from a quote snaps to the nearest.
PRICE_BANDS = (0.02, 0.05, 0.10, 0.20)
# Reads of today's order book before placing (each failure waits before the next).
ORDER_BOOK_READS, ORDER_BOOK_RETRY_SECONDS = 3, 2.0
# Share of same-day sell proceeds treated as available for buys.
SELL_PROCEEDS_CREDIT = env_number("CENTURION_ENGINE_SELL_CREDIT", 1.0, 0, 1)
# ... and in the live book (LN-T11): none.  Zerodha could not confirm (5 Nov 2026, ZR1) that a buy AMO may use the
# proceeds of a sell AMO filled at the same open, and on 14 Oct the sell AMO filled in the 09:00 pre-open, after
# the buy AMOs' release; so a live night buys from the cash already free, and the sale funds the next night.
LIVE_SELL_PROCEEDS_CREDIT = 0.0
# Cost allowance when checking cash for buys (statutory + slippage).
BUY_COST_ALLOWANCE_BPS = 25.0
# Warm-up years loaded before config.start (same anchor as runners/run_nse_engine.py)
WARMUP_YEARS = 2
# Stop-outs within this many calendar days are passed to the engine (cooldown)
STOPPED_OUT_LOOKBACK_DAYS = 30
EXIT_REASONS = ("stop", "forecast_exit", "rank_exit", "sleeve_trend_exit")
TICK = 0.05
# Shift-state file older than this many trading sessions is ignored
SHIFT_STATE_MAX_AGE_SESSIONS = 5
SHIFT_STATE_FILE = "distribution_shift_state.json"
_REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_FILL_NEXT_OPEN = "next_open"
PAPER_FILL_IMMEDIATE = "immediate"


def _truthy(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("true", "1", "yes")


#: Session cap (golden-target review, "do now"): the gross exposure a session's orders may leave, as a share of
#: max_gross, before every BUY of that session is refused.  The 2% covers the buy limits' band over the close.
SESSION_GROSS_TOLERANCE = 0.02
#: ... and how far a stock's position after a BUY may exceed ``portfolio.max_weight`` (the limit's band, drift).
SESSION_WEIGHT_TOLERANCE = 1.25


def session_cap_breaches(specs: List[dict], equity: float, cash: float, cfg) -> List[str]:
    """Why a session's broker orders exceed what the book can mean to send; empty when they do not.

    A runaway plan (a quantity bug, a loop, a stale book) shows as one of: more BUYs than the book holds names
    (``portfolio.max_positions`` plus the sleeves); a stock whose position after its BUY passes
    ``portfolio.max_weight`` (with ``SESSION_WEIGHT_TOLERANCE``; a metal sleeve, which the allocator may size to
    about half the book, is held to the gross test alone); a SELL of more than is held; or a book whose gross
    exposure after the session would pass ``max_gross`` (with ``SESSION_GROSS_TOLERANCE``).  Not a share-of-book
    turnover cap: a first deployment and a regime re-entry legitimately buy most of the book in one session.
    """
    if not (np.isfinite(equity) and equity > 0 and np.isfinite(cash)):
        return [f"book equity {equity} / cash {cash} unusable: nothing to size the cap on"]
    buys = [s for s in specs if s["transaction_type"] == "BUY"]
    sells = [s for s in specs if s["transaction_type"] == "SELL"]
    value = lambda s: float(s["quantity"]) * float(s["ref_price"])   # noqa: E731
    sleeves = set(cfg.sleeves.symbols)
    out = []
    names = cfg.portfolio.max_positions + len(sleeves)
    if len(buys) > names:
        out.append(f"{len(buys)} BUYs, above the book's {names} names")
    largest = cfg.portfolio.max_weight * SESSION_WEIGHT_TOLERANCE * equity
    for s in buys:
        after = float(s["target_qty"]) * float(s["ref_price"])
        if s["engine_symbol"] not in sleeves and (after > largest or value(s) > largest):
            out.append(f"BUY {s['engine_symbol']}: Rs {max(after, value(s)):,.0f} held after it, above the "
                       f"largest position allowed (Rs {largest:,.0f})")
    for s in sells:
        if int(s["quantity"]) > int(s["current_qty"]):
            out.append(f"SELL {s['engine_symbol']} x{s['quantity']}, more than the {s['current_qty']} held")
    gross = (equity - cash) - sum(value(s) for s in sells) + sum(value(s) for s in buys)
    ceiling = cfg.allocator.max_gross * equity * (1.0 + SESSION_GROSS_TOLERANCE)
    if gross > ceiling:
        out.append(f"gross after the session Rs {gross:,.0f}, above max_gross (Rs {ceiling:,.0f})")
    return out


def live_orders_allowed() -> Tuple[bool, str]:
    """(allowed, reason). Real orders need CENTURION_PAPER_TRADE=false AND
    CENTURION_NSE_ENGINE_LIVE=true."""
    if _truthy("CENTURION_PAPER_TRADE", "true"):
        return False, "CENTURION_PAPER_TRADE is not 'false'"
    if not _truthy("CENTURION_NSE_ENGINE_LIVE", "false"):
        return False, "CENTURION_NSE_ENGINE_LIVE is not 'true'"
    return True, "live trading enabled by CENTURION_PAPER_TRADE=false and CENTURION_NSE_ENGINE_LIVE=true"


def _default_shift_state_path() -> Path:
    env = os.environ.get("CENTURION_SHIFT_STATE_PATH")
    if env:
        return Path(env)
    try:  # the PaperTrader writes the state next to its SQLite book
        from kite_connect.trading import paper_trader
        return Path(paper_trader._DB_PATH).parent / SHIFT_STATE_FILE
    except Exception:
        return _REPO_ROOT / "data" / SHIFT_STATE_FILE


def load_shift_multiplier(as_of, sessions=None, path=None,
                          max_age_sessions: int = SHIFT_STATE_MAX_AGE_SESSIONS) -> Tuple[float, str]:
    """(multiplier, reason) from the distribution-shift state file.

    Returns 1.0 when the file is absent, malformed (warning), stale — updated
    more than ``max_age_sessions`` trading sessions before ``as_of`` (warning)
    — or dated after ``as_of`` (historical replay).  Sessions are counted on
    ``sessions`` (the market-data calendar), extended with weekdays past its
    end.
    """
    p = Path(path) if path is not None else _default_shift_state_path()
    if not p.exists():
        return 1.0, f"no distribution shift state at {p}"
    try:
        state = json.loads(p.read_text())
        mult = float(state["position_size_multiplier"])
        updated = pd.Timestamp(state["updated_at"])
    except Exception as exc:
        logger.warning("Ignoring malformed distribution shift state %s: %s", p, exc)
        return 1.0, f"malformed shift state ({type(exc).__name__})"
    if not math.isfinite(mult) or not 0.0 < mult <= 1.0:
        logger.warning("Ignoring distribution shift state %s: multiplier %r outside (0, 1]", p, mult)
        return 1.0, f"malformed shift state (multiplier {mult!r})"
    if updated.tzinfo is not None:
        updated = updated.tz_convert("Asia/Kolkata").tz_localize(None)
    upd = updated.normalize()
    as_of_d = pd.Timestamp(as_of).normalize()
    if upd > as_of_d:
        return 1.0, f"shift state updated {upd.date()} after as_of {as_of_d.date()} (ignored)"
    if sessions is not None and len(sessions):
        cal = pd.DatetimeIndex(pd.to_datetime(list(sessions))).normalize()
        age = int(((cal > upd) & (cal <= as_of_d)).sum())
        last = cal.max()
        if as_of_d > last:
            age += int(np.busday_count(max(last, upd).date() + timedelta(days=1),
                                       as_of_d.date() + timedelta(days=1)))
    else:
        age = int(np.busday_count(upd.date() + timedelta(days=1), as_of_d.date() + timedelta(days=1)))
    verdict = state.get("verdict", "?")
    if age > max_age_sessions:
        logger.warning("Ignoring stale distribution shift state %s: updated %s, %d sessions before %s (> %d)",
                       p, upd.date(), age, as_of_d.date(), max_age_sessions)
        return 1.0, f"stale shift state (updated {upd.date()}, {age} sessions old)"
    alerts = state.get("reality_gap_alerts") or []
    extra = f"; reality gap: {'; '.join(map(str, alerts))}" if alerts else ""
    return mult, f"verdict={verdict} updated {upd.date()} ({age} sessions ago){extra}"


def kite_book(kite) -> Tuple[Dict[str, object], float]:
    """The broker's view of the book: CNC holdings with their stop GTT triggers, and cash."""
    from kite_connect.trading.gtt_stops import get_held_quantities, list_stop_gtts

    from kite_connect.trading.nse_instruments import to_engine

    qty: Dict[str, int] = {}                             # in engine names: SYM-BE is SYM (LN-T5)
    for sym, q in get_held_quantities(kite).items():
        qty[to_engine(sym)] = qty.get(to_engine(sym), 0) + q
    rows = kite.holdings() or []
    avg = {to_engine(h.get("tradingsymbol")): float(h.get("average_price") or 0.0) for h in rows}
    isin = {to_engine(h.get("tradingsymbol")): h.get("isin") for h in rows if h.get("isin")}
    unknown = False
    try:
        stops = {}
        for g in list_stop_gtts(kite):
            sym = to_engine(g["symbol"])
            stops[sym] = max(stops.get(sym, 0.0), float(g["trigger"]))
    except Exception as exc:
        logger.warning("EngineExecutor: GTT stop lookup failed (%s) — holdings without stop prices", exc)
        stops, unknown = {}, True                       # the live ledger then keeps its last stops (LS1)
    margins = kite.margins("equity") or {}
    cash = float((margins.get("available") or {}).get("live_balance",
                 (margins.get("available") or {}).get("cash", 0.0)) or 0.0)
    return {s: {"quantity": q, "avg_price": avg.get(s, 0.0), "stop_price": stops.get(s), "stops_unknown": unknown,
                "isin": isin.get(s)} for s, q in qty.items()}, cash


def presence_gaps(view, cfg) -> List[str]:
    """What the regime and sleeve trends lack on the view's last session (tracker LN-T19): the index's
    close that day or in its trailing ``trend_ma_days`` sessions, and each enabled sleeve's close."""
    from nse_engine.sleeves import sleeve_symbols

    if not len(view.close):
        return []
    day, gaps = view.close.index[-1], []
    sym, n = cfg.regime.index_symbol, cfg.regime.trend_ma_days
    if sym not in view.index_close.columns:
        gaps.append(f"{sym}: no index closes in the data")
    else:
        tail = view.index_close[sym].reindex(view.close.index).iloc[-n:]
        missing = [d.date().isoformat() for d in tail.index[tail.isna()]]
        if missing:
            gaps.append(f"{sym}: no close on {', '.join(missing[-5:])}"
                        + (f" and {len(missing) - 5} more of the last {n} sessions" if len(missing) > 5 else ""))
    gaps += [f"{s}: no close on {day.date()}" for s in sleeve_symbols(cfg.sleeves, view.close.columns)
             if pd.isna(view.close[s].iloc[-1])]
    return gaps


def warn_if_no_holiday_list(today=None) -> Optional[int]:
    """Email the owner, about once a week (``once=True``) and once for all the books (``shared=True``, PRV1), while
    NSE's holiday list for this year, or from 15 December next year's, is missing from ``nse_engine.nse_calendar``
    (tracker RB7); returns that year."""
    from nse_engine.nse_calendar import holiday_list_missing
    from services.notifications.alerts import WARNING, alert

    year = holiday_list_missing(today or datetime.now(_IST).date())
    if year:
        alert(WARNING, f"holiday_list:{year}", f"Centurion: NSE's {year} holiday list is missing",
              ["Add it to nse_engine/nse_calendar.py (HOLIDAYS and HOLIDAY_YEARS).",
               f"Until then every weekday of {year} counts as a trading day: a holiday reads as stale data, so no "
               "orders are planned on it, and the market ribbon shows open."], once=True, shared=True)
    return year


def live_order_outcomes(kite, as_of) -> List[dict]:
    """What became of the engine's orders for the session decided on ``as_of``.

    Reads the broker order book for tags ``NE<yymmdd>...`` and classifies each
    order: complete, partial (filled < quantity), rejected, cancelled, open.
    This is the live counterpart of the paper book's fill records: without
    it a rejected or half-filled order would go unnoticed until the next
    reconciliation.
    """
    prefix = f"NE{pd.Timestamp(as_of):%y%m%d}"
    out: List[dict] = []
    try:
        orders = kite.orders() or []
    except Exception as exc:                          # noqa: BLE001 - report, do not raise
        return [{"tag": prefix, "status": "unknown", "error": f"order book unavailable: {exc}"}]
    for o in orders:
        tag = str(o.get("tag") or "")
        if not tag.startswith(prefix):
            continue
        qty = int(o.get("quantity") or 0)
        filled = int(o.get("filled_quantity") or 0)
        status = str(o.get("status") or "").upper()
        if status == "COMPLETE" or (filled >= qty and qty > 0):
            kind = "complete"
        elif status in ("REJECTED",):
            kind = "rejected"
        elif status.startswith("CANCELLED"):              # an after-market order cancelled reads CANCELLED AMO
            kind = "partial" if filled > 0 else "cancelled"
        elif filled > 0:
            kind = "partial"
        else:
            kind = "open"
        from kite_connect.trading.nse_instruments import to_engine

        out.append({"tag": tag, "order_id": o.get("order_id"), "symbol": to_engine(o.get("tradingsymbol")),
                    "side": o.get("transaction_type"), "quantity": qty, "filled": filled,
                    "average_price": float(o.get("average_price") or 0.0), "status": status,
                    "outcome": kind, "variety": o.get("variety"),
                    "error": o.get("status_message") or None})
    return out


def cloud_equity_history(cloud=None) -> pd.Series:
    """Dated equity of the current book from its Neon daily snapshots (live default).

    The live runner snapshots the live book into the same table under its own
    epoch, so the drawdown rule reads the same record as the monitor.
    """
    if cloud is None:
        from database.paper_cloud import get_paper_cloud
        cloud = get_paper_cloud()
    if cloud is None:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
    df = cloud.read_snapshots()
    if df is None or len(df) == 0 or "equity" not in df.columns:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
    s = pd.Series(df["equity"].astype("float64").to_numpy(),
                  index=pd.DatetimeIndex(pd.to_datetime(df["date"].astype(str).str[:10])))
    return s[~s.index.duplicated(keep="last")].sort_index()


def _tick(price: float, mode: str) -> float:
    from kite_connect.trading.nse_instruments import round_price

    return round_price(price, TICK, mode)                 # one rounding rule, refusing a price of 0 or below (NTS1)


@dataclass
class PlannedOrder:
    symbol: str
    side: str            # BUY | SELL
    quantity: int
    ref_price: float     # last close used for sizing
    limit_price: float   # LIMIT price (band through ref)
    reason: str          # rebalance | entry | exit:<why>
    current_qty: int = 0
    target_qty: int = 0
    target_weight: float = 0.0

    @property
    def value(self) -> float:
        return self.quantity * self.ref_price


@dataclass
class StopInstruction:
    symbol: str
    quantity: int        # expected post-trade quantity
    trigger: float


@dataclass
class ExecutionPlan:
    as_of: pd.Timestamp
    equity: float
    cash: float
    orders: List[PlannedOrder] = field(default_factory=list)
    stop_instructions: List[StopInstruction] = field(default_factory=list)
    skipped: List[dict] = field(default_factory=list)   # {symbol, reason, ...}
    target: Optional[object] = None                     # TargetPortfolio snapshot
    notes: List[str] = field(default_factory=list)
    shift_multiplier: float = 1.0
    shift_reason: str = ""
    drawdown_state: str = "normal"      # nse_engine.drawdown rule state used for this plan
    drawdown_scale: float = 1.0
    drawdown_pct: float = 0.0           # book drawdown from the episode peak, in %
    drawdown_changed: bool = False      # state differs from the previous session's
    drawdown_peak: float = 0.0

    @property
    def sells(self) -> List[PlannedOrder]:
        return [o for o in self.orders if o.side == "SELL"]

    @property
    def buys(self) -> List[PlannedOrder]:
        return [o for o in self.orders if o.side == "BUY"]

    def to_dict(self) -> dict:
        return {
            "as_of": str(self.as_of), "equity": self.equity, "cash": self.cash,
            "orders": [asdict(o) for o in self.orders],
            "stop_instructions": [asdict(s) for s in self.stop_instructions],
            "skipped": list(self.skipped), "notes": list(self.notes),
            "shift_multiplier": self.shift_multiplier, "shift_reason": self.shift_reason,
            "drawdown_state": self.drawdown_state, "drawdown_scale": self.drawdown_scale,
            "drawdown_pct": self.drawdown_pct, "drawdown_changed": self.drawdown_changed,
            "drawdown_peak": self.drawdown_peak,
        }


class EngineExecutor:
    """Turn engine targets into CNC orders and GTT stops.

    Parameters
    ----------
    kite : KiteConnect | None
    paper : bool
        Paper execution (default).  ``paper=False`` still falls back to paper
        unless :func:`live_orders_allowed` is true AND the deployment is not a
        placeholder.
    config : EngineConfig | None
        Injected config (tests / replays).  Default: the deployment file's
        :meth:`~nse_engine.deployment.Deployment.live_config`.
    deployment : Deployment | None
        Pre-loaded deployment (default: loaded from ``deployment_path``).
    deployment_path : str | None
        Default ``config/nse_engine_deployed.json`` (or env CENTURION_NSE_DEPLOYMENT).
    target_fn : callable
        ``(data, config, as_of, holdings=...) -> TargetPortfolio``
        (default ``nse_engine.engine.generate_targets``).
    data_loader : callable
        ``(store_dir, start, end, **kw) -> MarketData``
        (default ``nse_engine.data.panel.load_market_data``).
    holdings_fn : callable
        ``() -> (holdings: {symbol: Holding | dict}, cash: float)``.
        Default: PaperTrader book when paper, Kite holdings + margins when live.
    paper_trader : PaperTrader | None
        Book used for paper planning/execution (created lazily).
    stopped_out_fn : callable
        ``() -> {symbol: pd.Timestamp}`` of recent stop exits (cooldown).
        Default: the PaperTrader journal when paper, empty when live.
    apply_buffer : bool
        Apply the executor-side no-trade buffer (default False: the engine
        buffers when given ``equity``).
    shift_state_path : str | None
        Distribution-shift state file (default ``data/distribution_shift_state.json``
        next to the paper book, or env CENTURION_SHIFT_STATE_PATH).
    paper_fill : str
        ``"next_open"`` (default): paper orders are queued PENDING and filled
        by :meth:`run_paper_session` at the next open.  ``"immediate"``: fill
        at the last close at once (legacy behaviour, not backtest-consistent).
    """

    def __init__(self, kite=None, paper: bool = True, config=None,
                 target_fn: Optional[Callable] = None, data_loader: Optional[Callable] = None,
                 holdings_fn: Optional[Callable] = None, paper_trader=None,
                 stopped_out_fn: Optional[Callable] = None, apply_buffer: bool = False,
                 deployment=None, deployment_path: Optional[str] = None,
                 shift_state_path: Optional[str] = None, paper_fill: str = PAPER_FILL_NEXT_OPEN,
                 equity_history_fn: Optional[Callable] = None, drawdown_rule=None,
                 dry_run: bool = False, stop_scope_fn: Optional[Callable] = None,
                 sell_credit: float = SELL_PROCEEDS_CREDIT):
        self.kite = kite
        if not (np.isfinite(sell_credit) and 0.0 <= sell_credit <= 1.0):
            raise ValueError(f"sell_credit must be in [0, 1], got {sell_credit}")
        self.sell_credit = float(sell_credit)   # share of tonight's sale proceeds tonight's buys may spend
        self.dry_run = bool(dry_run)      # live mode: build every order, send none
        # live book sharing the account: () -> ({symbol: qty to protect}, symbols it manages)
        self._stop_scope_fn = stop_scope_fn
        self.config = config
        self._deployment = deployment
        self._deployment_path = deployment_path
        self._shift_state_path = shift_state_path
        if paper_fill not in (PAPER_FILL_NEXT_OPEN, PAPER_FILL_IMMEDIATE):
            raise ValueError(f"paper_fill must be {PAPER_FILL_NEXT_OPEN!r} or {PAPER_FILL_IMMEDIATE!r}")
        self.paper_fill = paper_fill
        self._stopped_out_fn = stopped_out_fn
        self.apply_buffer = bool(apply_buffer)
        self._target_fn = target_fn
        self._data_loader = data_loader
        self._holdings_fn = holdings_fn
        self._paper_trader = paper_trader
        self._equity_history_fn = equity_history_fn
        self._drawdown_rule_override = drawdown_rule
        allowed, reason = live_orders_allowed()
        if not paper and not allowed:
            logger.warning("EngineExecutor: live requested but forcing PAPER — %s", reason)
        if not paper and allowed:
            dep_ok, dep_reason = self._deployment_live_check()
            if not dep_ok:
                logger.warning("EngineExecutor: live requested but forcing PAPER — %s", dep_reason)
                allowed, reason = False, dep_reason
        if not paper and allowed and kite is None:
            logger.warning("EngineExecutor: live allowed but no Kite session — forcing PAPER")
            allowed = False
        self.paper = bool(paper or not allowed)
        self.mode_reason = reason if not self.paper else (
            "paper requested" if paper else f"forced paper: {reason}")

    # ── dependencies ───────────────────────────────────────────

    def deployment(self, required: bool = True):
        """The deployment (loaded lazily). Raises DeploymentError when required."""
        if self._deployment is None:
            from nse_engine.deployment import DeploymentError, load_deployment
            try:
                self._deployment = load_deployment(self._deployment_path)
            except DeploymentError:
                if required:
                    raise
                return None
            logger.info("EngineExecutor: deployment %s", self._deployment.summary())
        return self._deployment

    def _deployment_live_check(self) -> Tuple[bool, str]:
        try:
            dep = self.deployment(required=True)
        except Exception as exc:
            return False, f"deployment unavailable: {exc}"
        return dep.live_allowed()

    def _cfg(self):
        if self.config is None:
            dep = self.deployment(required=True)
            if dep.is_placeholder:
                logger.warning("EngineExecutor: deployment %s is a PLACEHOLDER (default EngineConfig) — "
                               "paper trading only, live orders are refused", dep.path)
            self.config = dep.live_config()
        return self.config

    def _targets(self):
        if self._target_fn is None:
            from nse_engine.engine import generate_targets
            self._target_fn = generate_targets
        return self._target_fn

    def _loader(self):
        if self._data_loader is None:
            from nse_engine.data.panel import load_market_data
            self._data_loader = load_market_data
        return self._data_loader

    def _pt(self):
        if self._paper_trader is None:
            from kite_connect.trading.paper_trader import PaperTrader
            self._paper_trader = PaperTrader(kite=self.kite)
        return self._paper_trader

    def _current_book(self) -> Tuple[Dict[str, object], float]:
        if self._holdings_fn is not None:
            return self._holdings_fn()
        if self.paper:
            pt = self._pt()
            return pt.holdings(), float(pt.cash)
        return kite_book(self.kite)

    def _stopped_out(self, as_of: pd.Timestamp) -> Dict[str, pd.Timestamp]:
        if self._stopped_out_fn is not None:
            return dict(self._stopped_out_fn() or {})
        if not self.paper:
            return {}
        try:
            return self._pt().recent_stop_exits(days=STOPPED_OUT_LOOKBACK_DAYS, as_of=as_of)
        except Exception as exc:
            logger.debug("stopped_out lookup failed: %s", exc)
            return {}

    def _load(self, cfg, end) -> object:
        from datetime import date as _date
        start = _date.fromisoformat(cfg.start)
        anchor = _date(start.year - WARMUP_YEARS, 1, 1)
        # Only a deployment already in use (injected, or the source of the config)
        # pins the anchor; an injected config without one keeps the warm-up rule.
        dep = self._deployment
        if dep is not None and getattr(dep, "data_anchor_date", None) is not None:
            anchor = dep.data_anchor_date  # same first row as the validated runs
        return self._loader()(
            cfg.data.store_dir, anchor.isoformat(), pd.Timestamp(end).date().isoformat(),
            series=cfg.data.series, min_median_value_inr=cfg.data.load_min_median_value_inr,
            float_dtype=cfg.data.float_dtype,
            include_symbols=cfg.sleeves.symbols,
            adjust_dividends=cfg.data.adjust_dividends,
        )

    # ── planning ───────────────────────────────────────────────

    def drawdown_rule(self):
        """The drawdown rule to enforce: an explicit override, else the deployment's overlay."""
        if self._drawdown_rule_override is not None:
            return self._drawdown_rule_override if getattr(self._drawdown_rule_override, "enabled", False) else None
        dep = self._deployment
        return getattr(dep, "drawdown_rule", None) if dep is not None else None

    def equity_history(self) -> pd.Series:
        """Dated end-of-session equity of the book before today (empty when unknown).

        Paper: the PaperTrader's daily snapshots, restored from Neon at the start
        of every session.  Live: an injected ``equity_history_fn`` (the live book
        must supply its own record); without one the rule sees today only.
        """
        empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
        fn = self._equity_history_fn
        if fn is None and self.paper:
            pt = self._pt()
            fn = getattr(pt, "equity_history", None)
        if fn is None and not self.paper:
            fn = cloud_equity_history           # the live book's own daily snapshots in Neon
        if fn is None:
            return empty
        try:
            hist = pd.Series(fn(), dtype="float64")
        except Exception as exc:                          # noqa: BLE001 - the rule must not kill a session
            logger.warning("equity history unavailable for the drawdown rule: %s", exc)
            return empty
        if hist.empty:
            return empty
        hist.index = pd.DatetimeIndex(pd.to_datetime(hist.index)).normalize()
        hist = hist[~hist.index.duplicated(keep="last")].sort_index()
        return hist[hist > 0]

    def drawdown_decision(self, as_of: pd.Timestamp, equity: float):
        """Replay the deployment's drawdown rule over the book's history plus today's mark.

        Returns ``(decision, frame)`` or ``(None, None)`` when no rule is set.
        The state machine is replayed from the first snapshot every session, so
        nothing is stored and the live state cannot drift from what a backtest
        of the same equity path would produce.
        """
        rule = self.drawdown_rule()
        if rule is None:
            return None, None
        from nse_engine.drawdown import DrawdownDecision, replay, scale_for

        day = pd.Timestamp(as_of).normalize()
        hist = self.equity_history()
        if len(hist):
            hist = hist[hist.index < day]
        series = pd.concat([hist, pd.Series([float(equity)], index=pd.DatetimeIndex([day]))])
        frame = replay(series, rule)
        row = frame.iloc[-1]
        states = frame["state"].to_numpy()
        run = 0
        for s in states[::-1]:
            if s != row["state"]:
                break
            run += 1
        decision = DrawdownDecision(state=str(row["state"]), scale=float(scale_for(str(row["state"]), rule)),
                                    allow_entries=bool(row["allow_entries"]), drawdown=float(row["drawdown"]),
                                    peak=float(row["peak"]), changed=bool(row["changed"]),
                                    sessions_in_state=run)
        return decision, frame

    def plan(self, as_of=None, data=None, replay: bool = False) -> ExecutionPlan:
        # replay: ``as_of`` is a missed session planned after the fact, so the live-date checks are off
        cfg = self._cfg()
        pcfg = cfg.portfolio
        raw_holdings, cash = self._current_book()
        from nse_engine.types import Holding, holdings_from_mapping
        holdings: Dict[str, Holding] = {}
        plain = {}
        for sym, h in (raw_holdings or {}).items():
            if isinstance(h, Holding):
                holdings[sym] = h
            else:
                h = dict(h)
                if h.get("entry_date"):
                    # session date: an entry timestamp (e.g. 09:15 IST) must map to its own session
                    h["entry_date"] = str(h["entry_date"])[:10]
                plain[sym] = h
        holdings.update(holdings_from_mapping(plain))
        unsettled = {s: int(h.get("t1_quantity") or 0) for s, h in plain.items() if h.get("t1_quantity")}

        end = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(datetime.now(_IST).date())
        if data is None:
            data = self._load(cfg, end)
        if as_of is None:
            as_of = data.dates[-1]
        as_of = pd.Timestamp(as_of)
        plan = ExecutionPlan(as_of=as_of, equity=0.0, cash=float(cash))

        # Session freshness: never trade on stale data
        try:
            from services.execution.carver_pipeline import last_completed_nse_session
            expected = last_completed_nse_session()
            if (as_of is not None and pd.Timestamp(data.dates[-1]).date() < expected and not replay
                    and self._as_of_is_live(as_of)):
                plan.notes.append(f"stale data: last bar {data.dates[-1].date()} < session {expected}")
                logger.warning("EngineExecutor: %s — no orders planned", plan.notes[-1])
                plan.skipped.append({"symbol": "*", "reason": "stale_data"})
                return plan
        except Exception as exc:
            logger.debug("Freshness check unavailable: %s", exc)

        view = data.until(as_of) if hasattr(data, "until") else data
        if not replay and self._as_of_is_live(as_of):
            warn_if_no_holiday_list()
        gaps = presence_gaps(view, cfg) if not replay and self._as_of_is_live(as_of) else []
        if gaps:                                          # LN-T19: still plan; the trends carry the gap
            plan.notes.append("data gap: " + "; ".join(gaps))
            import zlib

            from services.notifications.alerts import WARNING, alert

            # Once per session (backup runs re-plan it, LN-T34) and per set of gaps, not once per book (PRV1): the
            # books share one history, and the key names the gaps, since books differ in their sleeves.
            same = f"{zlib.crc32('|'.join(sorted(gaps)).encode()):08x}"
            alert(WARNING, f"data_gap:{as_of.date()}:{same}", "Centurion: index or sleeve prices missing", gaps,
                  once=True, shared=True)
        # Last available close per symbol (forward-filled, as the engine marks equity)
        closes = view.close.ffill().iloc[-1] if len(view.close) else pd.Series(dtype=float)
        prices: Dict[str, float] = {}
        for sym in closes.index:
            px = closes.get(sym)
            if px is not None and not pd.isna(px) and float(px) > 0:
                prices[sym] = float(px)
        equity = float(cash) + sum(h.quantity * prices.get(s, h.avg_price) for s, h in holdings.items())
        plan.equity = equity

        target_kwargs = dict(holdings=holdings, equity=equity, stopped_out=self._stopped_out(as_of))
        decision, dd_frame = self.drawdown_decision(as_of, equity)
        if decision is not None:
            target_kwargs["drawdown"] = decision
            plan.drawdown_state = decision.state
            plan.drawdown_scale = decision.scale
            plan.drawdown_pct = round(decision.drawdown * 100.0, 3)
            plan.drawdown_changed = decision.changed
            plan.drawdown_peak = decision.peak
            plan.notes.append(f"drawdown rule: {decision.state} ({decision.drawdown:.1%} below the peak "
                              f"{decision.peak:,.0f}; {len(dd_frame)} sessions of history)")
            if decision.changed:
                plan.notes.append(f"DRAWDOWN RULE -> {decision.state.upper()}")
                logger.warning("EngineExecutor: drawdown rule changed to %s at %.1f%% below peak",
                               decision.state, decision.drawdown * 100)
        target = self._targets()(view, cfg, as_of, **target_kwargs)
        plan.target = target
        plan.notes.extend(str(n) for n in (target.notes or []))
        weights = self._apply_shift_multiplier(plan, target, holdings, prices, equity, view)
        symbols = list(dict.fromkeys(list(holdings) + list(weights) + list(target.exits)))

        sells: List[PlannedOrder] = []
        buys: List[PlannedOrder] = []
        post_qty: Dict[str, int] = {s: h.quantity for s, h in holdings.items()}

        for sym in symbols:
            cur = holdings[sym].quantity if sym in holdings else 0
            px = prices.get(sym)
            if px is None:
                plan.skipped.append({"symbol": sym, "reason": "no_price"})
                continue
            exit_reason = target.exits.get(sym)
            w = 0.0 if exit_reason else float(weights.get(sym, 0.0))
            target_value = w * equity
            # small epsilon: drifted weights (w = qty*px/equity) must map back to qty exactly
            tgt_qty = int(math.floor(target_value / px + 1e-6)) if w > 0 else 0
            delta = tgt_qty - cur
            if delta == 0:
                continue
            full_exit = tgt_qty == 0 and cur > 0
            if not full_exit:
                if (self.apply_buffer and cur > 0 and w > 0
                        and abs(tgt_qty * px - cur * px) <= pcfg.no_trade_buffer * target_value):
                    plan.skipped.append({"symbol": sym, "reason": "within_buffer",
                                         "current_qty": cur, "target_qty": tgt_qty})
                    continue
                if abs(delta) * px < pcfg.min_trade_value_inr:
                    plan.skipped.append({"symbol": sym, "reason": "below_min_trade_value",
                                         "value": round(abs(delta) * px, 2)})
                    continue
            if delta < 0:
                reason = f"exit:{exit_reason}" if exit_reason else ("exit:weight_zero" if full_exit else "rebalance")
                sells.append(PlannedOrder(sym, "SELL", -delta, px, _tick(px * (1 - ORDER_LIMIT_BAND_BPS / 1e4), "down"),
                                          reason, cur, tgt_qty, w))
                post_qty[sym] = tgt_qty
            else:
                buys.append(PlannedOrder(sym, "BUY", delta, px, _tick(px * (1 + ORDER_LIMIT_BAND_BPS / 1e4), "up"),
                                         "entry" if cur == 0 else "rebalance", cur, tgt_qty, w))

        # Cash budget: never exceed available cash
        est_sell_costs = sum(o.value * 0.0011 + 16.0 for o in sells)
        # a sale of T1 shares is credited only the day after (Zerodha), so tomorrow's buys cannot use it
        t1_sold = {o.symbol: min(o.quantity, unsettled.get(o.symbol, 0)) for o in sells if unsettled.get(o.symbol)}
        t1_value = sum(q * prices.get(s, 0.0) for s, q in t1_sold.items())
        if t1_value > 0:
            plan.notes.append("unsettled shares sold, their proceeds kept for the next session: "
                              + ", ".join(f"{s} x{q}" for s, q in sorted(t1_sold.items())))
        proceeds = sum(o.value for o in sells) - t1_value - est_sell_costs
        budget = float(cash) + self.sell_credit * proceeds
        if sells and self.sell_credit < 1.0 and proceeds > 0:
            plan.notes.append(f"sale proceeds credited at {self.sell_credit:.0%} tonight (LN-T11): buys spend the "
                              "cash already free, the rest funds the next session")
        buys.sort(key=lambda o: (-o.target_weight, o.symbol))
        kept: List[PlannedOrder] = []
        for o in buys:
            unit = o.limit_price * (1 + BUY_COST_ALLOWANCE_BPS / 1e4)
            affordable = int(math.floor(max(budget, 0.0) / unit)) if unit > 0 else 0
            if affordable < o.quantity:
                if affordable <= 0 or affordable * o.ref_price < pcfg.min_trade_value_inr:
                    plan.skipped.append({"symbol": o.symbol, "reason": "insufficient_cash",
                                         "wanted_qty": o.quantity, "budget": round(budget, 2)})
                    continue
                plan.notes.append(f"{o.symbol}: qty cut {o.quantity}->{affordable} (cash)")
                o.quantity = affordable
            budget -= o.quantity * unit
            post_qty[o.symbol] = o.current_qty + o.quantity
            kept.append(o)

        plan.orders = sells + kept   # sells first
        for sym, trig in (target.stops or {}).items():
            q = int(post_qty.get(sym, 0))
            if q > 0 and trig and trig > 0:
                plan.stop_instructions.append(StopInstruction(sym, q, round(float(trig), 2)))
        logger.info("EngineExecutor plan %s: sells=%d buys=%d stops=%d skipped=%d shift_multiplier=%.2f "
                    "drawdown=%s (amounts in the email: Actions logs are public)",
                    as_of.date(), len(sells), len(kept), len(plan.stop_instructions), len(plan.skipped),
                    plan.shift_multiplier, plan.drawdown_state)
        return plan

    def _apply_shift_multiplier(self, plan: ExecutionPlan, target, holdings, prices, equity, view) -> Dict[str, float]:
        """Scale NEW-risk weights (entries / increases) by the shift multiplier.

        ``w' = max(current_weight, w * multiplier)`` for targets above the
        current weight; exits, reductions, unchanged (drifted) weights and
        stops are untouched.
        """
        weights = dict(target.weights or {})
        mult, reason = load_shift_multiplier(plan.as_of, sessions=getattr(view, "dates", None),
                                             path=self._shift_state_path)
        plan.shift_multiplier, plan.shift_reason = mult, reason
        if mult >= 1.0:
            logger.info("EngineExecutor: position size multiplier 1.00 (%s)", reason)
            return weights
        scaled = {}
        for sym, w in weights.items():
            if sym in (target.exits or {}) or w <= 0:
                continue
            h = holdings.get(sym)
            cur_w = (h.quantity * prices.get(sym, h.avg_price) / equity) if (h is not None and equity > 0) else 0.0
            if w > cur_w + 1e-9:
                new_w = max(cur_w, w * mult)
                scaled[sym] = (w, new_w)
                weights[sym] = new_w
        msg = (f"distribution shift: position size multiplier {mult:.2f} ({reason}) — "
               f"{len(scaled)} new-risk weight(s) scaled")
        plan.notes.append(msg)
        logger.warning("EngineExecutor: %s", msg)
        for sym, (w, nw) in sorted(scaled.items()):
            logger.info("  %s target weight %.4f -> %.4f", sym, w, nw, extra=book_detail())
        return weights

    @staticmethod
    def _as_of_is_live(as_of) -> bool:
        """Freshness applies to live-date planning, not historical replays."""
        return pd.Timestamp(as_of).date() >= (datetime.now(_IST).date() - timedelta(days=7))

    # ── execution ──────────────────────────────────────────────

    def execute(self, plan: ExecutionPlan) -> List[dict]:
        allowed, reason = live_orders_allowed()
        if not self.paper and allowed:
            allowed, dep_reason = self._deployment_live_check()
            reason = reason if allowed else dep_reason
        paper = self.paper or not allowed or self.kite is None
        if not self.paper and paper:
            logger.warning("EngineExecutor.execute: forcing PAPER — %s", reason if not allowed else "no Kite session")
        if not paper:
            return self.dry_run_live(plan) if self.dry_run else self._execute_live(plan)
        if self.paper_fill == PAPER_FILL_IMMEDIATE:
            return self._execute_paper_immediate(plan)
        return self._execute_paper_pending(plan)

    def _execute_paper_pending(self, plan: ExecutionPlan) -> List[dict]:
        """Queue the plan as PENDING next-open orders; arm stops on current holdings."""
        pt = self._pt()
        if any(s.get("reason") == "stale_data" for s in plan.skipped):
            # Never supersede orders queued from fresh data with a stale-data (empty) plan
            logger.warning("EngineExecutor: stale-data plan — pending orders left unchanged")
            return []
        stops = {s.symbol: s.trigger for s in plan.stop_instructions}
        rows = pt.queue_pending_orders(plan.as_of, [
            {"symbol": o.symbol, "side": o.side, "quantity": o.quantity,
             "target_qty": (o.current_qty - o.quantity) if o.side == "SELL" else (o.current_qty + o.quantity),
             "ref_price": o.ref_price, "stop_price": stops.get(o.symbol, 0.0), "reason": o.reason}
            for o in plan.orders
        ])
        results: List[dict] = [{"mode": "paper", "status": "PENDING", "success": True, "id": r["id"],
                                "symbol": r["symbol"], "side": r["side"], "quantity": r["quantity"],
                                "reason": r["reason"]} for r in rows]
        held = pt.holdings()
        for s in plan.stop_instructions:
            if s.symbol not in held:
                continue  # new entries carry their stop on the pending order
            n = pt.set_stop(s.symbol, s.trigger)
            results.append({"mode": "paper", "type": "stop", "symbol": s.symbol,
                            "trigger": s.trigger, "success": n > 0})
        return results

    def _execute_paper_immediate(self, plan: ExecutionPlan) -> List[dict]:
        pt = self._pt()
        results: List[dict] = []
        overrides = getattr(pt, "_price_overrides", {}) or {}
        for o in plan.orders:
            # Live LTP when a Kite session exists, else the latest known close
            px = None if pt.kite else float(overrides.get(o.symbol, o.ref_price))
            if o.side == "SELL":
                res = pt.close_position(o.symbol, quantity=o.quantity, price=px,
                                        reason=o.reason.upper()[:30])
            else:
                res = pt.buy(o.symbol, o.quantity, price=px, reason=o.reason)
            if not res.get("success") and "No price" in str(res.get("error")):
                if o.side == "SELL":
                    res = pt.close_position(o.symbol, quantity=o.quantity, price=o.ref_price,
                                            reason=o.reason.upper()[:30])
                else:
                    res = pt.buy(o.symbol, o.quantity, price=o.ref_price, reason=o.reason)
            results.append({"mode": "paper", "symbol": o.symbol, "side": o.side,
                            "quantity": o.quantity, "reason": o.reason, **res})
        for s in plan.stop_instructions:
            n = pt.set_stop(s.symbol, s.trigger)
            results.append({"mode": "paper", "type": "stop", "symbol": s.symbol,
                            "trigger": s.trigger, "success": n > 0})
        return results

    # ── paper session (EOD) ────────────────────────────────────

    @classmethod
    def _session_bars(cls, view, symbols, adv_lookback: int = 20) -> Dict[str, dict]:
        """{symbol: {date, open, low, close, adv}} for the last session of ``view``
        (``adv``: median traded value at the previous session, as backtest stops)."""
        bars: Dict[str, dict] = {}
        if not len(view.dates):
            return bars
        session = pd.Timestamp(view.dates[-1])
        advs = cls._open_quotes(view, symbols, adv_lookback)
        for sym in symbols:
            if sym not in view.close.columns:
                continue
            o, lo, c = (float(getattr(view, f)[sym].iloc[-1]) for f in ("open", "low", "close"))
            if all(math.isfinite(x) and x > 0 for x in (o, lo, c)):
                bars[sym] = {"date": session, "open": o, "low": lo, "close": c,
                             "adv": (advs.get(sym) or {}).get("adv", float("nan"))}
        return bars

    @staticmethod
    def _open_quotes(view, symbols, adv_lookback: int) -> Dict[str, dict]:
        """{symbol: {open (last session), adv (median traded value at the previous session)}}."""
        from nse_engine.costs import fillable_open, median_traded_value

        cols = [s for s in dict.fromkeys(symbols) if s in view.close.columns]
        if not cols or not len(view.dates):
            return {}
        adv = median_traded_value(view.value[cols], adv_lookback)
        adv_row = adv.iloc[-2] if len(adv) >= 2 else adv.iloc[-1] * np.nan
        opens = fillable_open(view.open[cols].iloc[-1:], view.close[cols].iloc[-1:], view.etfs).iloc[-1]
        return {s: {"open": float(opens[s]), "adv": float(adv_row[s])} for s in cols}

    def run_paper_session(self, as_of=None, replay: bool = False) -> dict:
        """EOD paper run for the latest store session: stops, next-open fills, plan, queue.

        1. gap stops at the session open (lots from earlier sessions);
        2. PENDING orders decided at the previous session fill at this open
           (``PaperTrader.fill_pending_orders``); older ones are cancelled;
        3. intraday stops at ``min(open, stop)`` (including lots just filled);
        4. mark to the session close;
        5. plan from the close (shift multiplier applied) and queue the orders.

        Steps 1-3 run once per session (``engine_last_session``), so a re-run
        on the same day only re-plans (superseding that day's pending orders);
        sessions since the last processed one run steps 1-3 each, in order
        (tracker LN-T7), before the one plan from the latest close.

        ``replay``: ``as_of`` is a session a run missed (an outage), processed
        now as that night's run would have: the plan skips the live-date data
        checks (``cloud_paper_runner`` replays each missed session this way).
        """
        if not self.paper:
            raise RuntimeError("run_paper_session is paper-only")
        cfg = self._cfg()
        pt = self._pt()
        end = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(datetime.now(_IST).date())
        data = self._load(cfg, end)
        view = data.until(end) if hasattr(data, "until") else data
        if not len(view.dates):
            raise RuntimeError(f"no market data up to {end.date()} in {cfg.data.store_dir}")
        session = pd.Timestamp(view.dates[-1])
        report: dict = {"session": session.date().isoformat(), "stops": [], "fills": None,
                        "plan": None, "results": [], "notes": []}

        last = pt.engine_last_session()
        if last is not None and session.date() <= last:
            report["notes"].append(f"session {session.date()} already processed (last {last}); re-planning only")
            logger.info("EngineExecutor: %s", report["notes"][-1])
        else:
            # LN-T7: every store session since the last processed one, in order (a weekend Budget or Muhurat
            # session, or a run that did not happen: their orders are no longer cancelled as stale), then
            # one plan from the latest close
            todo = [pd.Timestamp(d) for d in view.dates if last is None or pd.Timestamp(d).date() > last]
            todo = todo[-1:] if last is None else todo
            report["caught_up"] = [d.date().isoformat() for d in todo]
            fills = {"session": session.date().isoformat(), "filled": [], "cancelled": [], "kept": []}
            prev = last
            for s in todo:
                v = view.until(s) if len(todo) > 1 and hasattr(view, "until") else view
                r = self._paper_one_session(pt, data, v, cfg, prev, s, report)
                for k in ("filled", "cancelled"):
                    fills[k].extend((r or {}).get(k) or [])
                fills["kept"] = (r or {}).get("kept") or []
                pt.set_engine_last_session(s)
                prev = s.date()
            report["fills"] = fills

        # Mark to market at the session close (forward-filled for suspended names)
        closes = view.close.ffill().iloc[-1]
        for sym in {p.symbol for p in pt._positions if p.is_open}:
            px = closes.get(sym) if sym in closes.index else None
            if px is not None and math.isfinite(float(px)) and float(px) > 0:
                pt._price_overrides[sym] = float(px)

        dep = self._deployment
        if dep is not None and session.date() < dep.paper_start_date:
            report["notes"].append(f"session {session.date()} is before paper_start_date "
                                   f"{dep.paper_start_date}: no plan")
            logger.info("EngineExecutor: %s", report["notes"][-1])
            return report
        plan = self.plan(as_of=session, data=data, replay=replay)
        report["plan"] = plan
        report["results"] = self.execute(plan)
        return report

    def _paper_one_session(self, pt, data, view, cfg, last, session, report: dict) -> dict:
        """One session of the paper book: its corporate events, gap stops, the open's fills, intraday stops."""
        pending_syms = [o["symbol"] for o in pt.pending_orders()]
        held_syms = sorted({p.symbol for p in pt._positions if p.is_open})
        if last is not None:                              # LN-T4: the book moves into the session's units first
            report["notes"].extend(self._paper_corporate_events(pt, data, last, session,
                                                                sorted(set(held_syms) | set(pending_syms)),
                                                                store_dir=cfg.data.store_dir))
            pending_syms = [o["symbol"] for o in pt.pending_orders()]          # renames move them
            held_syms = sorted({p.symbol for p in pt._positions if p.is_open})
        bars = self._session_bars(view, list(dict.fromkeys(held_syms + pending_syms)), cfg.costs.adv_lookback_days)
        stops_by_sym: Dict[str, float] = {}
        for p in pt._positions:
            if p.is_open and p.stop_loss:
                stops_by_sym[p.symbol] = max(stops_by_sym.get(p.symbol, 0.0), p.stop_loss)
        gap_bars = {s: b for s, b in bars.items() if s in stops_by_sym and b["open"] <= stops_by_sym[s]}
        report["stops"].extend(pt.simulate_gtt_stops(gap_bars, cost_config=cfg.costs))
        stopped_today = {e["symbol"] for e in report["stops"]}
        quotes = self._open_quotes(view, pending_syms, cfg.costs.adv_lookback_days)
        fills = pt.fill_pending_orders(session, view.dates, quotes, cfg.costs,
                                       min_trade_value_inr=cfg.portfolio.min_trade_value_inr,
                                       skip_buys=stopped_today)
        held_after = sorted({p.symbol for p in pt._positions if p.is_open})
        bars.update(self._session_bars(view, [s for s in held_after if s not in bars], cfg.costs.adv_lookback_days))
        report["stops"].extend(pt.simulate_gtt_stops(bars, cost_config=cfg.costs))
        return fills

    @staticmethod
    def _paper_corporate_events(pt, data, last, session, symbols: List[str], store_dir=None) -> List[str]:
        """Renames, mergers, dividends, splits and bonuses since session ``last`` in the paper book (LN-T4, T5).

        A renamed symbol's lots and PENDING orders move to the new name; a held
        stock whose merger or delisting has gone ex and that no longer trades
        is sold at its last close, as the backtest does.  Dividends are paid on
        the lots held at the last close; a share-count change rebases lots and
        PENDING orders; every held lot's stop moves by the price adjustments
        since ``last`` (as the backtest's prices did), so an ex-date never
        reads as a gap stop.  Each step is applied once.
        """
        from kite_connect.trading.book_events import (events_between, price_factor, renamed, unrecorded_gaps,
                                                      upcoming_mergers)

        notes: List[str] = []
        if store_dir is not None:
            for old, new in sorted(renamed(store_dir, symbols, last, session).items()):
                if pt.rename_symbol(old, new, f"rename:{old}:{new}", session):
                    notes.append(f"{old} renamed to {new}: the paper lots moved to the new name")
            symbols = sorted({p.symbol for p in pt._positions if p.is_open} | {o["symbol"] for o in pt.pending_orders()})
            close = getattr(data, "close", None)
            for sym, what in sorted(upcoming_mergers(store_dir, symbols, session, days=0).items()):
                traded = close is not None and sym in close.columns and pd.notna(close[sym].iloc[-1])
                key = f"merger:{sym}:{what}"
                if traded or key in pt.corporate_actions_applied() or close is None or sym not in close.columns:
                    continue
                last_px = close[sym].dropna()
                if last_px.empty:
                    continue
                for pos in [p for p in pt._positions if p.is_open and p.symbol == sym]:
                    pt._book_close(pos, float(last_px.iloc[-1]), "MERGER",
                                   when=f"{pd.Timestamp(last_px.index[-1]).date()}T15:30:00+05:30")
                pt._mark_applied(key)
                notes.append(f"{sym}: {what}, no longer traded: sold at its last close {float(last_px.iloc[-1]):,.2f}")
        events = events_between(data, symbols, last, session)
        raw = getattr(data, "close_unadj", None)
        for sym, e in sorted(events.items()):
            for day, per_share, key in e["dividends"]:
                r = pt.credit_dividend(sym, per_share, day, key)
                if r:
                    notes.append(f"dividend {sym}: Rs {per_share:g} x {r['quantity']} = Rs {r['amount']:,.2f}")
            if e["share_keys"]:
                px = float(raw[sym].loc[:pd.Timestamp(session)].dropna().iloc[-1]) if raw is not None and sym in raw else 0.0
                r = pt.apply_share_change(sym, e["share_factor"], price_factor(data, sym, last, session), px,
                                          "|".join(e["share_keys"]), session)
                if r:
                    notes.append(f"corporate action {sym}: factor {e['share_factor']:.4g}, {r['before']} -> "
                                 f"{r['after']} shares" + (" (INFERRED by the store: check)" if e["inferred"] else ""))
            if e["other"]:
                notes.append(f"corporate action {sym} with no share change (rights/demerger/price): "
                             + "; ".join(e["other"]))
        key = f"stops:{pd.Timestamp(session).date().isoformat()}"
        if key not in pt.corporate_actions_applied():
            for pos in [p for p in pt._positions if p.is_open and p.stop_loss and not events.get(p.symbol, {}).get("share_keys")]:
                f = price_factor(data, pos.symbol, last, session)
                if abs(f - 1.0) > 1e-6:
                    pos.stop_loss = round(pos.stop_loss * f, 2)
                    pt._update_stop_db(pos)
            pt._mark_applied(key)
        gaps = unrecorded_gaps(data, symbols, last, session, events)
        if gaps:
            notes.append("ALERT as-printed close down 10%+ with no corporate action in the store: " + ", ".join(gaps))
        return notes

    @staticmethod
    def order_tag(as_of, side: str, symbol: str) -> str:
        """Kite tag that makes a day's order idempotent: NE<yymmdd><B|S><symbol>, alphanumeric, max 20."""
        from kite_connect.trading.order_status import kite_tag

        return kite_tag(f"NE{pd.Timestamp(as_of):%y%m%d}{side[0]}{symbol}")

    def live_orders(self, plan: ExecutionPlan, variety: Optional[str] = None) -> List[dict]:
        """The exact broker orders a live session would send for ``plan``, as data.

        Sells first, LIMIT + CNC, the plan's limit prices on each symbol's NSE
        tick from Kite's instruments dump (sells rounded down, buys up, so
        the limit stays inside its band; tracker LN-T1), one idempotent tag
        per order, ``variety`` = ``amo`` when the market is closed (the engine
        decides after the close and wants the next open) else ``regular``.
        Both the real path and the dry run are built from this list.  Without
        a broker (a paper rehearsal) the plan's prices are kept.
        """
        from kite_connect.trading.nse_instruments import round_price, tick_for, ticks_for, to_broker
        from kite_connect.trading.order_service import order_variety_now

        variety = variety or order_variety_now()
        ticks = ticks_for(self.kite) if self.kite is not None else None
        floors = (self.next_lower_circuits([to_broker(o.symbol, ticks, exit_order=True)[0] or o.symbol
                                             for o in plan.sells])
                  if self.kite is not None and plan.sells else {})
        out = []
        for o in plan.sells + plan.buys:
            price, fallback, limit_note = float(o.limit_price), False, ""
            broker, note = to_broker(o.symbol, ticks, exit_order=o.side == "SELL")  # SYM-BE, BE stock (LN-T5)
            if self.kite is not None:
                tick, known = tick_for(broker or o.symbol, price, ticks)
                if o.side == "SELL":                        # LN-T14: the exit band, clamped to the circuit
                    floor = (floors or {}).get(broker or o.symbol)
                    band = EXIT_LIMIT_BAND_BPS if floors is not None else EXIT_FALLBACK_BAND_BPS
                    price = round_price(float(o.ref_price) * (1 - band / 1e4), tick, "down")
                    if floors is None:
                        limit_note = f"{o.symbol}: quotes unavailable, sell limit {band:g} bp under the close"
                    elif floor and price < floor + tick:
                        price = round_price(floor, tick, "up") + tick
                        limit_note = f"{o.symbol}: sell limit clamped to the lower circuit {floor:,.2f} + a tick"
                    price = round(price, 2)
                else:
                    price = round_price(price, tick, "up")
                fallback = not known
            out.append({"symbol": broker or o.symbol, "engine_symbol": o.symbol, "unresolved": None if broker else note,
                        "series_note": note if broker else "", "exchange": "NSE", "transaction_type": o.side,
                        "quantity": int(o.quantity), "order_type": "LIMIT", "product": "CNC",
                        "price": price, "variety": variety, "validity": "DAY",
                        "tag": self.order_tag(plan.as_of, o.side, o.symbol), "is_exit": o.side == "SELL",
                        "reason": o.reason, "ref_price": float(o.ref_price),
                        "current_qty": int(o.current_qty), "target_qty": int(o.target_qty),
                        "tick_fallback": fallback, "limit_note": limit_note})
        return out

    def next_lower_circuits(self, symbols) -> Optional[Dict[str, float]]:
        """{Kite tradingsymbol: the next session's lower circuit} from tonight's quotes; None if unreadable.

        Tonight's band, 1 - lower circuit / previous close, snapped to NSE's
        2 / 5 / 10 / 20%, applied to tonight's price (tracker LN-T14).
        """
        syms = sorted({s for s in symbols if s})
        if self.kite is None or not syms:
            return {}
        quotes: Dict[str, dict] = {}
        try:
            for i in range(0, len(syms), 400):
                quotes.update(self.kite.quote([f"NSE:{x}" for x in syms[i:i + 400]]) or {})
        except Exception as exc:                          # noqa: BLE001 - the caller falls back and says so
            logger.warning("quotes for the circuit limits unavailable: %s", exc)
            return None
        out: Dict[str, float] = {}
        for key, q in quotes.items():
            lower, prev = float(q.get("lower_circuit_limit") or 0.0), float((q.get("ohlc") or {}).get("close") or 0.0)
            last = float(q.get("last_price") or 0.0)
            if lower > 0 and prev > lower and last > 0:
                band = min(PRICE_BANDS, key=lambda b: abs(b - (1.0 - lower / prev)))
                out[key.split(":", 1)[-1]] = last * (1.0 - band)
        return out

    def dry_run_live(self, plan: ExecutionPlan) -> List[dict]:
        """What ``_execute_live`` would do, without touching the broker.

        Usable from paper mode too (the paper book stands in for the live
        one), so the live path can be rehearsed every day before any capital.
        With a broker it is also Kite's preflight (tracker LN-T12): every order
        and stop must name an NSE equity instrument in Kite's dump and sit on
        its tick, so a dry run is clean only when Kite would accept it all; a
        dump that cannot be read leaves the run unclean, without raising.
        """
        from kite_connect.trading.gtt_stops import round_to_tick, stop_limit_price
        from kite_connect.trading.nse_instruments import on_tick, tick_for, ticks_for, to_broker
        from kite_connect.trading.order_service import is_kill_switch_active

        kill = is_kill_switch_active()
        ticks = ticks_for(self.kite) if self.kite is not None else None
        results: List[dict] = self._preflight_notes(ticks)
        specs = self.live_orders(plan)
        capped = self._session_cap(specs, plan, results)
        for spec in specs:
            off_tick = (ticks is not None and spec["symbol"] in ticks
                        and not on_tick(spec["price"], ticks[spec["symbol"]]))
            cap = capped(spec)
            blocked = (kill and not spec["is_exit"]) or bool(spec["unresolved"]) or off_tick or bool(cap)
            error = (spec["unresolved"] or (f"price {spec['price']} is off the {ticks[spec['symbol']]} tick" if off_tick
                                            else cap or "KILL SWITCH active: BUYs are refused"))
            results.append({"mode": "live-dry-run", "status": "WOULD_REJECT" if blocked else "WOULD_PLACE",
                            "success": not blocked, "symbol": spec["engine_symbol"], "tradingsymbol": spec["symbol"],
                            "side": spec["transaction_type"],
                            "quantity": spec["quantity"], "limit_price": spec["price"], "variety": spec["variety"],
                            "tag": spec["tag"], "reason": spec["reason"], "tick_fallback": spec["tick_fallback"],
                            "series_note": spec["series_note"], "limit_note": spec["limit_note"],
                            **({"error": error} if blocked else {})})
        stop_errors = []
        for st in plan.stop_instructions:                   # the GTTs the reconcile would arm
            broker, note = to_broker(st.symbol, ticks)
            if self.kite is not None and broker is None:
                stop_errors.append({"symbol": st.symbol, "error": note})
                continue
            tick, known = tick_for(broker or st.symbol, st.trigger, ticks)
            trig = round_to_tick(st.trigger, tick, mode="up")
            if ticks is not None and known and not (on_tick(trig, tick) and on_tick(stop_limit_price(trig, None, tick), tick)):
                stop_errors.append({"symbol": st.symbol, "error": f"trigger {trig} or its limit is off the {tick} tick"})
        results.append({"mode": "live-dry-run", "type": "gtt_reconcile", "success": not stop_errors,
                        "report": {"errors": stop_errors},
                        "stops": [{"symbol": s.symbol, "quantity": s.quantity, "trigger": s.trigger}
                                  for s in plan.stop_instructions]})
        sent = [r for r in results if "tag" in r]
        logger.info("EngineExecutor DRY RUN %s: %d order(s) would be sent (%s), %d stop(s) reconciled",
                    plan.as_of.date(), len(sent), sent[0]["variety"] if sent else "-", len(plan.stop_instructions))
        return results

    def _session_cap(self, specs: List[dict], plan: ExecutionPlan, results: List[dict]) -> Callable[[dict], str]:
        """Apply :func:`session_cap_breaches`: a breach refuses every BUY of the session and records a preflight
        row naming each reason; an over-sized SELL is refused on its own, the other exits still go.  Returns the
        refusal (or "") for a spec."""
        breaches = session_cap_breaches(specs, plan.equity, plan.cash, self._cfg())
        if not breaches:
            return lambda spec: ""
        logger.error("SESSION CAP %s: BUYs refused: %s", plan.as_of.date(), "; ".join(breaches))
        results.append({"mode": "preflight", "type": "preflight", "success": False,
                        "error": "SESSION CAP: every BUY refused tonight: " + "; ".join(breaches)})
        over = {s["tag"] for s in specs if s["transaction_type"] == "SELL" and int(s["quantity"]) > int(s["current_qty"])}
        return lambda spec: ("SESSION CAP: BUYs refused tonight" if spec["transaction_type"] == "BUY"
                             else "SESSION CAP: SELL above the holding" if spec["tag"] in over else "")

    def _preflight_notes(self, ticks) -> List[dict]:
        """Run-level preflight findings, as result rows of ``type`` preflight (LN-T12)."""
        out = []
        if self.kite is not None and ticks is None:
            out.append({"mode": "preflight", "type": "preflight", "success": False,
                        "error": "Kite's instruments dump could not be read: prices fall back to the coarser NSE "
                                 "slab and symbols are not checked"})
        if ORDER_LIMIT_BAND_BPS >= 200:
            out.append({"mode": "preflight", "type": "preflight", "success": False,
                        "error": f"BUY limit band {ORDER_LIMIT_BAND_BPS:g} bp: names with a 2% price band would "
                                 "reject it (CENTURION_ENGINE_LIMIT_BAND_BPS)"})
        return out

    def _execute_live(self, plan: ExecutionPlan) -> List[dict]:
        from kite_connect.trading.nse_instruments import ticks_for
        from kite_connect.trading.order_service import place_order
        from kite_connect.trading.order_status import order_placed
        from kite_connect.trading import gtt_stops

        results: List[dict] = self._preflight_notes(ticks_for(self.kite))     # advisory: nothing is skipped
        # Today's book decides what is already placed (a re-run must not send the plan twice), so an
        # unreadable book sends nothing (LN-T3); the stops below are still reconciled.
        book, error = None, None
        for attempt in range(ORDER_BOOK_READS):
            try:
                book = self.kite.orders() or []
                break
            except Exception as exc:                      # noqa: BLE001 - retried, then reported
                error = exc
                if attempt + 1 < ORDER_BOOK_READS:
                    time.sleep(ORDER_BOOK_RETRY_SECONDS)
        existing = {o.get("tag"): o for o in (book or []) if order_placed(o.get("status"))}
        existing_tags = set(existing)
        specs = self.live_orders(plan)
        capped = self._session_cap(specs, plan, results)
        for spec in specs:
            base = {"mode": "live", "symbol": spec["engine_symbol"], "tradingsymbol": spec["symbol"],
                    "side": spec["transaction_type"],
                    "quantity": spec["quantity"], "limit_price": spec["price"], "variety": spec["variety"],
                    "tag": spec["tag"], "reason": spec["reason"], "tick_fallback": spec["tick_fallback"],
                    "series_note": spec["series_note"], "limit_note": spec["limit_note"]}
            if capped(spec):                              # golden-target review: nothing a runaway plan sends
                results.append({**base, "status": "NOT_SENT", "success": False, "error": capped(spec)})
                continue
            if spec["unresolved"] and spec["transaction_type"] == "BUY":    # LN-T5: Kite has no instrument
                results.append({**base, "status": "NOT_SENT", "success": False, "error": spec["unresolved"]})
                continue                                  # an exit is still attempted (LN-T12)
            if book is None:
                results.append({**base, "status": "NOT_SENT", "success": False,
                                "error": f"order book unreadable ({error}): nothing sent, to avoid duplicates"})
                continue
            if spec["tag"] in existing_tags:              # an AMO's order_timestamp is its placing until the open
                results.append({**base, "status": "DUPLICATE", "success": False,
                                "error": "duplicate (already placed today)",
                                "placed_at": kite_time(existing[spec["tag"]].get("order_timestamp"))})
                continue
            res = place_order(self.kite, symbol=spec["symbol"], exchange=spec["exchange"],
                              transaction_type=spec["transaction_type"], quantity=spec["quantity"],
                              order_type=spec["order_type"], product=spec["product"], price=spec["price"],
                              validity=spec["validity"], tag=spec["tag"], is_exit=spec["is_exit"],
                              variety=spec["variety"], notify=False)   # the nightly report lists every order
            # the time sent: Kite's order book keeps only an order's last update (tracker LEM3)
            results.append({**base, "status": "PLACED" if res.get("success") else "REJECTED", **res,
                            "placed_at": datetime.now(_IST).isoformat(timespec="seconds")})
        # GTT stops at the quantity actually held now; the reconciliation job
        # re-syncs quantities after pending orders fill.
        # in Kite's names (SYM-BE for series BE, LN-T5); both series stay in scope, so after a series move
        # the new instrument's GTT is placed before the old one is deleted as an orphan
        from kite_connect.trading.nse_instruments import ticks_for, to_broker

        ticks = ticks_for(self.kite)
        name = lambda sym: to_broker(sym, ticks)[0] or sym  # noqa: E731
        stops = {name(s.symbol): s.trigger for s in plan.stop_instructions}
        floors = self.next_lower_circuits(stops)          # LN-T14: no stop limit under tomorrow's circuit
        if floors is None:
            results.append({"mode": "preflight", "type": "preflight", "success": False,
                            "error": "quotes unavailable: stop GTT limits set without the lower-circuit floor"})
        # no email per GTT: the nightly report lists every one placed, modified or deleted (owner's ask 29 Dec 2026)
        if self._stop_scope_fn is not None:
            quantities, scope = self._stop_scope_fn()
            scope = sorted({name(x) for x in scope} | set(scope) | {f"{x}-BE" for x in scope})
            report = gtt_stops.reconcile_stop_gtts(self.kite, stops=stops, scope=scope, ticks=ticks, floors=floors,
                                                   quantities={name(x): q for x, q in quantities.items()},
                                                   notify=False)
        else:
            report = gtt_stops.reconcile_stop_gtts(self.kite, stops=stops, ticks=ticks, floors=floors, notify=False)
        results.append({"mode": "live", "type": "gtt_reconcile", "success": not report.get("errors"),
                        "report": report, "placed_at": datetime.now(_IST).isoformat(timespec="seconds")})
        return results
