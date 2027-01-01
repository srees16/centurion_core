"""
Live session driver (tracker L5): one end-of-day session of the live book.

The live book is recorded in its own Neon schema (``live`` by default, env
``CENTURION_LIVE_SCHEMA``) with the same tables as the paper books, so the
drawdown rule, the paper gate (G4) and later the monitor read it exactly as
they read paper.

**The book is a ledger, not the whole account.**  A Zerodha account usually
holds other investments too.  The planner sells every holding it has no
target for, and GTT reconciliation touches every holding, so the engine must
never see the whole account.  The ledger (state ``live_ledger``) holds the
allocated capital (``--capital`` / ``CENTURION_LIVE_CAPITAL`` on the first
session; the D3 ladder changes it later), the book's cash, and the quantity
it bought of each symbol.  The planner sees only ledger symbols, at
``min(ledger, broker)`` quantity, and ``min(ledger cash, broker cash)`` (a
dry run, which sends nothing, plans the ledger's cash: LN-T35); stops
are reconciled only for ledger symbols.

**Your own shares of a stock the book also holds (tracker HOLD1).**  The broker
pools them, so the ledger also keeps ``personal``: your quantity of each stock,
set at each session's end and moved by the day's trades placed outside the
engine (``split_outside``).  The engine's orders carry its tag; a stop GTT's
sale is the book's; any other sale is yours up to your quantity and only the
rest comes out of the book's shares; a buy is yours.  The broker's quantity
less yours is what the book can hold (``book_view``), so a sale or purchase of
your own never moves the ledger, and a missed session never adopts your
shares.  Not solvable here: the stop GTTs are one per stock (keep your own
stop GTTs off the book's stocks), and the tax department matches a demat
account's sales oldest-first, so the two sets of tax lots still mix.

A session, run after the NSE bhavcopy is in the store:

1. market data up to the latest store session ``S`` (same store and anchor
   as paper);
2. order outcomes: the engine's orders decided at the previous live session
   (tags ``NE<yymmdd>``) and filled at ``S``'s open, read from the broker's
   order book, become ``paper_fills`` rows: ``impact_bps`` against the session
   open (positive = cost) and ``costs_inr`` = that slippage plus statutory
   charges (``nse_engine.costs``), so G4's cost check reads live fills the
   way it reads paper ones.  Completed sells of ledger symbols without an
   engine tag (a triggered GTT stop, or a manual sale) are recorded as
   ``external`` and put the symbol on the stop cooldown.  The fills update
   the ledger, once per session, and Zerodha's own charges for them (Kite's
   charges API) are kept under ``live_charges_log:<date>`` (LX1);
3. snapshot: the ledger marked at ``S``'s close as a ``paper_daily_snapshots``
   row;
4. plan from ``S``'s close, with the deployment's drawdown rule replayed on
   the live snapshots;
5. execute: LIMIT CNC after-market orders with idempotent tags and scoped
   GTT stop reconciliation, or with ``dry_run`` the same orders built and
   none sent;
6. record the session (``paper_sessions``) and the orders just placed (state
   ``live_orders``, read by step 2 tomorrow, with a copy kept for good under
   ``live_orders_log:<date>``), and send the daily email.

Real orders need ALL of: ``CENTURION_PAPER_TRADE=false``,
``CENTURION_NSE_ENGINE_LIVE=true``, an approved deployment (not a placeholder
or candidate) and a Kite session; otherwise the session refuses to start.
It never falls back to the paper book.  A dry run needs only a Kite session
(read-only calls) and records nothing: written to the live book, a rehearsal
would pose as its history and let the first real session skip the go-live
checks (tracker LS2).

    python -m kite_connect.trading.live_session --dry-run --capital 300000
    python -m kite_connect.trading.live_session --capital 300000     # first real session
    python -m kite_connect.trading.live_session                       # later sessions

A connected account (trackers FA2, MU1, ``kite_connect.auth.accounts``) runs
the same session in its own book (schema ``live_<id>``) with its own Kite app,
token, capital and mode: ``--stored-token --account <id>``, and none while
its mode is locked (``accounts.trading_lock``: a dry run needs the holder's
terms, live orders also Centurion's registration).  While it is being
disconnected (FA3) its sessions only sell the ledger's positions
(:func:`unwind_orders`), then it turns off.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Set, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

ENV_LIVE_SCHEMA = "CENTURION_LIVE_SCHEMA"
ENV_LIVE_CAPITAL = "CENTURION_LIVE_CAPITAL"
DEFAULT_LIVE_SCHEMA = "live"
LIVE_LEDGER_KEY = "live_ledger"            # {"capital", "cash", "positions": {sym: qty}, "entries", "stops", "stop_basis", "stops_prev", "symbols", "session"}
#                                            and "personal": {sym: your own qty} (HOLD1)
LIVE_ORDERS_KEY = "live_orders"            # orders placed at the last live session (JSON)
LIVE_ORDERS_PENDING_KEY = "live_orders_pending"   # placed orders the order book has not yet accounted for (LN-T6)
LIVE_ORDERS_LOG_PREFIX = "live_orders_log:"       # + decision date: that session's orders, kept for good (LX1)
LIVE_CHARGES_LOG_PREFIX = "live_charges_log:"     # + session date: Zerodha's charges for its fills (LX1, U51)
LIVE_REFERENCE_LOG_PREFIX = "live_reference_log:"  # + session date: live's reference that session, written once (U51)
CA_CREDIT_SESSIONS = 5                     # sessions to wait for split/bonus shares at the broker before an alert
STOP_COOLDOWN_KEEP_DAYS = 30               # recent stop-outs kept in the ledger; the engine counts its 5 sessions
LIVE_LAST_SESSION_KEY = "live_last_session"
LIVE_DRY_LAST_SESSION_KEY = "live_dry_run_last_session"   # the scheduled dry run's once-per-session marker
LIVE_SKIP_NOTIFIED_KEY = "live_skip_notified"            # session of the last "no login" email (LN-T34)
SOURCE_ENGINE, SOURCE_EXTERNAL = "live_open", "external"


def live_schema() -> str:
    return (os.environ.get(ENV_LIVE_SCHEMA) or DEFAULT_LIVE_SCHEMA).strip()


#: Live books whose tables this process has ensured, by (database manager, schema): ``ensure_tables`` is 15
#: statements, each a pool checkout, ping and transaction, and ran on every call - the Kite page's account list,
#: each account's login status and the login callback paid it per request (tracker KL1).
_LIVE_BOOKS: Dict[Tuple[int, str], Any] = {}
_LIVE_BOOKS_LOCK = threading.Lock()


def live_book(schema: Optional[str] = None):
    """The live book's Neon store; its tables are ensured on the first use in each process, not on every call.
    A book is kept only once a read confirms the store answered, so a first call during an outage is retried."""
    from database.connection import get_db_manager
    from database.paper_cloud import PaperCloudSync

    if not (os.getenv("CENTURION_DATABASE_URL") or os.getenv("DATABASE_URL")):
        raise RuntimeError("CENTURION_DATABASE_URL is not set: the live book is recorded in Neon")
    mgr = get_db_manager()
    key = (id(mgr), schema or live_schema())
    with _LIVE_BOOKS_LOCK:
        book = _LIVE_BOOKS.get(key)
        if book is not None:
            return book
        book = PaperCloudSync(mgr, schema=key[1])
        book.ensure_tables()
        try:
            book.read_state()
        except Exception as exc:                          # noqa: BLE001 - not kept: the next call ensures again
            logger.warning("live book %s not confirmed after ensuring its tables: %s", key[1], exc)
            return book
        _LIVE_BOOKS[key] = book
        return book


def forget_live_book(schema: str) -> None:
    """Drop the cached live book for ``schema`` once the schema itself is dropped (``accounts.erase``): an account
    id comes from the holder's name, so a re-registration reuses the schema, and its tables must be ensured again."""
    with _LIVE_BOOKS_LOCK:
        for key in [k for k in _LIVE_BOOKS if k[1] == schema]:
            del _LIVE_BOOKS[key]


# ── the ledger ──────────────────────────────────────────────────

def load_ledger(state: Dict[str, str], capital: Optional[float]) -> dict:
    """The live book's ledger; created from ``capital`` on the first session."""
    raw = state.get(LIVE_LEDGER_KEY)
    if raw:
        return json.loads(raw)
    if capital is None or not math.isfinite(float(capital)) or float(capital) <= 0:   # NaN and inf too: stored for ever
        raise RuntimeError(f"first live session: give the book's capital (--capital or {ENV_LIVE_CAPITAL}), "
                           f"got {capital!r}; the ladder's first rung is Rs 3,00,000")
    return {"capital": float(capital), "cash": float(capital), "positions": {}, "entries": {}, "stops": {},
            "stop_basis": {}, "symbols": [], "session": ""}


def apply_fills(ledger: dict, fills: List[dict], session, dp_charge_inr: float,
                planned_stops: Optional[Dict[str, Tuple[float, Optional[list]]]] = None, once: bool = True) -> dict:
    """The ledger after ``fills`` (engine and external), applied once per session.

    Keeps what the backtest keeps on each Holding, so live stops follow the
    same rule (tracker LS1): ``entries`` holds the session of a position's first
    BUY fill (kept on adds and partial sells, dropped at zero), and ``stops``
    the book's last stop, seeded for a new position from ``planned_stops``, the
    stop planned with its BUY order the night before: ``{symbol: (stop, basis)}``.
    ``stop_basis`` keeps each stop's ``[date, close]``, the close it was set
    against, so ``rescale_stops`` can follow the data's corporate-action
    adjustments.  ``once=False`` books a correction (``--reconcile``) without
    the once-per-session guard and leaves the ledger's session as it is.
    """
    from nse_engine.costs import statutory_cost

    day = pd.Timestamp(session).date().isoformat()
    if once and str(ledger.get("session") or "") >= day:
        return ledger                                   # this session's fills are already in
    for f in fills:                                     # a fill at 0 booked free shares, at NaN a NaN cash: refuse both
        if f.get("status") == "FILLED" and int(f.get("quantity") or 0) > 0:
            px = float("nan") if f.get("fill_price") is None else float(f["fill_price"])
            if not (math.isfinite(px) and px > 0):
                raise ValueError(f"{f.get('symbol')} {f.get('side')} x{f.get('quantity')} (order "
                                 f"{f.get('order_id') or '-'}) filled at {f.get('fill_price')!r}: nothing is recorded; "
                                 "book it with live_session --reconcile SYM=QTY@PX at the contract note's price")
    led = {**ledger, "positions": dict(ledger.get("positions") or {}), "symbols": list(ledger.get("symbols") or []),
           "entries": dict(ledger.get("entries") or {}), "stops": dict(ledger.get("stops") or {}),
           "stop_basis": dict(ledger.get("stop_basis") or {}), "recent_stops": dict(ledger.get("recent_stops") or {})}
    for f in fills:
        if f.get("status") != "FILLED" or int(f.get("quantity") or 0) <= 0:
            continue
        sym, side, qty, px = str(f["symbol"]), str(f["side"]).upper(), int(f["quantity"]), float(f["fill_price"])
        have = int(led["positions"].get(sym, 0))
        if side == "SELL":
            qty = min(qty, have)
            if qty <= 0:
                continue
            # the backtest's stop cooldown (LN-T9): a GTT or manual sale on its session, the engine's stop
            # exit on the session the stop was hit (its decision date)
            if f.get("source") == SOURCE_EXTERNAL:
                led["recent_stops"][sym] = str(f.get("session_date") or day)[:10]
            elif str(f.get("reason") or "") == "exit:stop" and f.get("decision_date"):
                led["recent_stops"][sym] = str(f["decision_date"])[:10]
            led["positions"][sym] = have - qty
            led["cash"] += qty * px - statutory_cost(qty * px, "SELL", pd.Timestamp(session), dp_charge_inr, symbol=sym)
        else:
            if have <= 0:                               # a new position: its entry, and its planned stop
                led["entries"][sym] = day
                stop, basis = (planned_stops or {}).get(sym) or (None, None)
                led["stops"].pop(sym, None)
                led["stop_basis"].pop(sym, None)
                if stop:
                    led["stops"][sym] = float(stop)
                    if basis and basis[1]:
                        led["stop_basis"][sym] = [str(basis[0])[:10], float(basis[1])]
            led["positions"][sym] = have + qty
            led["cash"] -= qty * px + statutory_cost(qty * px, "BUY", pd.Timestamp(session), dp_charge_inr, symbol=sym)
            if sym not in led["symbols"]:
                led["symbols"].append(sym)
    led["positions"] = {s: q for s, q in led["positions"].items() if q > 0}
    led["entries"] = {s: d for s, d in led["entries"].items() if s in led["positions"]}
    led["stops"] = {s: v for s, v in led["stops"].items() if s in led["positions"]}
    led["stop_basis"] = {s: v for s, v in led["stop_basis"].items() if s in led["stops"]}
    horizon = (pd.Timestamp(day) - pd.Timedelta(days=STOP_COOLDOWN_KEEP_DAYS)).date().isoformat()
    led["recent_stops"] = {s: d for s, d in led["recent_stops"].items() if d >= horizon}
    if once:
        led["session"] = day
    return led


def apply_ledger_events(ledger: dict, data, session) -> Tuple[List[str], float, List[dict]]:
    """Splits, bonuses and dividends since the ledger's last session (tracker LN-T4): (notes, dividend
    income, event rows for ``paper_fills``).

    A share-count change rebases the ledger's quantity once per event (the
    broker credits bonus and split shares a few sessions later, so
    ``ca_pending`` keeps the position whole meanwhile: ``scoped_book``).
    Stops follow through ``rescale_stops``.  Dividends go to the bank
    account, not the trading account, so the ledger's cash does not move: the
    income is returned for the snapshot to book as an equal withdrawal, so
    the ex-date drop is not counted as a loss.
    """
    from kite_connect.trading.book_events import events_between, rebase_quantity

    last, positions = ledger.get("session"), ledger.get("positions") or {}
    if not last or not positions:
        return [], 0.0, []
    applied = list(ledger.get("ca_applied") or [])
    day = pd.Timestamp(session).date().isoformat()
    notes, income, rows = [], 0.0, []

    def row(sym, side, qty_before, qty, ref, px, note, key):
        return {"order_id": key[:60], "session_date": day, "decision_date": "", "source": "corporate_action",
                "symbol": sym, "side": side, "status": "FILLED", "requested_qty": int(qty_before),
                "quantity": int(qty), "ref_price": float(ref), "fill_price": float(px), "impact_bps": 0.0,
                "costs_inr": 0.0, "note": note[:200], "occurred_at": f"{day}T09:15:00+05:30"}

    for sym, e in sorted(events_between(data, positions, last, session).items()):
        q = int(positions.get(sym, 0))
        for when, per_share, key in e["dividends"]:
            if key in applied or q <= 0:
                continue
            income += q * per_share
            rows.append(row(sym, "", q, q, per_share, per_share, f"dividend Rs {per_share:g} x {q}, paid to the "
                            "bank account", key))
            applied.append(key)
        key = "|".join(e["share_keys"])
        if key and key not in applied:
            new, _ = rebase_quantity(q, e["share_factor"])
            positions[sym] = new
            ledger.setdefault("ca_pending", {})[sym] = {"ex_date": day, "quantity": new}
            mine = int((ledger.get("personal") or {}).get(sym, 0))
            if mine:                                      # HOLD1: your shares of it split alike (book_view)
                ledger["personal"][sym] = rebase_quantity(mine, e["share_factor"])[0]
                ledger["ca_pending"][sym]["personal_before"] = mine
            rows.append(row(sym, "", q, new, e["share_factor"], 0.0, f"split/bonus factor {e['share_factor']:.4g}: "
                            f"{q} -> {new} shares", key))
            applied.append(key)
            notes.append(f"corporate action {sym}: factor {e['share_factor']:.4g}, {q} -> {new} shares"
                         + (" (INFERRED by the store: check)" if e["inferred"] else ""))
        if e["other"]:
            notes.append(f"corporate action {sym} with no share change (rights/demerger/price): " + "; ".join(e["other"]))
    ledger["positions"] = {s: v for s, v in positions.items() if v > 0}
    ledger["ca_applied"] = applied[-500:]
    return notes, income, rows


def rekey_ledger(ledger: dict, renames: Dict[str, str]) -> List[str]:
    """Move positions, entries, stops and their bases from an old symbol to its new one, once (LN-T5).

    The old name stays in ``symbols``, so the stop GTT on the old instrument
    stays in the reconcile's scope and is deleted once the new one is armed.
    """
    notes = []
    positions = ledger.get("positions") or {}
    for old, new in sorted(renames.items()):
        if old == new or old not in positions:
            continue
        if new in positions:
            notes.append(f"{old} is now {new}, but the ledger holds both: not merged, check Kite")
            continue
        for key in ("positions", "entries", "stops", "stop_basis", "ca_pending", "isins", "personal"):
            m = ledger.get(key) or {}
            if old in m:
                m[new] = m.pop(old)
                ledger[key] = m
        ledger.setdefault("symbols", [])
        if new not in ledger["symbols"]:
            ledger["symbols"].append(new)
        notes.append(f"{old} is now {new} (NSE rename or series change): the ledger moved to the new name")
    return notes


def rescale_stops(ledger: dict, close: pd.DataFrame) -> Dict[str, float]:
    """Put the ledger's stops on tonight's price scale; returns each moved symbol's factor.

    The store back-adjusts prices for dividends, splits, bonuses and demergers,
    as the backtest's data is adjusted, so a stop set against an older close
    moves with it: factor = the close of the stop's date in ``close`` (tonight's
    forward-filled closes) / the close it was set against.  The basis is moved
    to tonight's scale too, so a second run of the session changes nothing.
    """
    stops, basis = ledger.setdefault("stops", {}), ledger.setdefault("stop_basis", {})
    factors: Dict[str, float] = {}
    for sym, (day, then) in list(basis.items()):
        try:
            now = float(close.at[pd.Timestamp(day), sym])
        except (KeyError, ValueError, TypeError):
            continue
        f = now / float(then) if then and math.isfinite(now) and now > 0 else 1.0
        if sym in stops and abs(f - 1.0) > 1e-6:
            stops[sym] = round(float(stops[sym]) * f, 4)
            basis[sym] = [day, now]
            factors[sym] = f
    return factors


def scoped_book(ledger: dict, broker_holdings: Dict[str, dict], broker_cash: float,
                factors: Optional[Dict[str, float]] = None,
                bought_today: Optional[Dict[str, int]] = None,
                critical: Optional[List[str]] = None,
                stop_failures: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, dict], float, List[str]]:
    """(holdings, cash, alerts): the ledger's symbols as the broker holds them.

    Each holding carries its entry date and its stop, as on the backtest's
    Holding (LS1).  The stop is never lowered: the higher of the broker's GTT
    trigger and the ledger's last stop (a GTT the broker failed to raise keeps
    the book's level), the planned stop for a position filled today (its GTT
    does not exist yet), and the last stop when the GTTs could not be read or
    a GTT is gone (triggered without a sale, expired or deleted), so the engine
    still exits through it.  ``factors`` (from ``rescale_stops``) put the
    broker's triggers on tonight's price scale, as the ledger's stops already
    are.  A quantity that differs from the broker's raises an alert; if the
    data shows no corporate action for it, the broker's GTT is used, or the
    stop is recomputed when there is none.  ``t1_quantity`` is the part bought
    at today's open (``bought_today``): it settles during tomorrow's session,
    so Zerodha credits its sale only the day after, and the planner does not
    spend those proceeds on tomorrow's buys.  ``critical``, when given, also
    collects the alerts that need the owner today (tracker AL3): a quantity
    the broker does not show, a stop GTT it does not have or that could not be
    read.  ``stop_failures`` (``failed_stop_sells``) puts Kite's own reason in
    place of the generic missing-GTT line (tracker AL4).
    """
    from kite_connect.trading.gtt_stops import TICK_SIZE

    alerts, holdings = [], {}
    urgent = critical if critical is not None else []
    failures = stop_failures or {}
    entries, stops = ledger.get("entries") or {}, ledger.get("stops") or {}
    awaiting = ledger.get("ca_pending") or {}
    for sym, q in (ledger.get("positions") or {}).items():
        b = broker_holdings.get(sym) or {}
        bq = int(b.get("quantity") or 0)
        credit = sym in awaiting and bq < q                # LN-T4: split/bonus shares not yet credited
        if credit:
            alerts.append(f"{sym}: awaiting the broker's credit of split/bonus shares (ex {awaiting[sym]['ex_date']}): "
                          f"the broker shows {bq} of {q}")
            bq_eff = q
        else:
            bq_eff = bq
            if bq != q:
                alerts.append(f"{sym}: the ledger holds {q} but the broker {bq} - using {min(q, bq)}; check Kite")
                urgent.append(alerts[-1])
        bq = bq_eff
        if min(q, bq) > 0:
            f = float((factors or {}).get(sym, 1.0))
            stop = None if b.get("stop_price") is None else float(b["stop_price"]) * f
            last = float(stops[sym]) if stops.get(sym) else None
            filled_today = entries.get(sym) == ledger.get("session")
            # the last stop is on tonight's scale unless the quantity moved with no adjustment in the data
            trusted = last is not None and (bq == q or f != 1.0)
            if b.get("stops_unknown"):
                stop = last if trusted else None
                alerts.append(f"{sym}: the broker's stop GTTs could not be read - "
                              + (f"keeping the book's last stop {last:,.2f}" if trusted
                                 else "its stop is recomputed from today's close"))
                urgent.append(alerts[-1])
            elif stop is None and trusted:
                stop = last
                if not filled_today:                     # filled today: its GTT is placed tonight
                    alerts.append(f"{failures[sym]} - keeping the book's last stop {last:,.2f}" if sym in failures
                                  else f"{sym}: no stop GTT at the broker (triggered without a sale, expired or "
                                       f"deleted) - keeping the book's last stop {last:,.2f}; check Kite")
                    urgent.append(alerts[-1])
            elif stop is None and last is not None:
                alerts.append(f"{failures[sym]} - its stop is recomputed from today's close" if sym in failures
                              else f"{sym}: no stop GTT at the broker - its stop is recomputed from today's close")
                urgent.append(alerts[-1])
            elif stop is not None and trusted and last > stop:
                if last - stop > TICK_SIZE / 2 + 1e-9:   # not just the trigger's rounding to the tick
                    alerts.append(f"{sym}: the broker's stop GTT {stop:,.2f} is below the book's last stop "
                                  f"{last:,.2f} - using the book's")
                stop = last                              # never lowered: a GTT the broker did not raise
            if not entries.get(sym):
                alerts.append(f"{sym}: no entry date in the ledger - its stop counts from today")
            holdings[sym] = {"quantity": min(q, bq), "avg_price": b.get("avg_price", 0.0), "stop_price": stop,
                             "entry_date": entries.get(sym),
                             "t1_quantity": min(int((bought_today or {}).get(sym, 0)), min(q, bq))}
    cash = float(ledger.get("cash") or 0.0)
    if broker_cash + 1.0 < cash:
        alerts.append(f"broker cash {broker_cash:,.0f} is below the ledger's {cash:,.0f} - planning with the broker's")
        cash = float(broker_cash)
    return holdings, cash, alerts


# ── step 2: what happened to yesterday's orders ─────────────────

def fills_from_outcomes(outcomes: List[dict], placed: Dict[str, dict], session, decision_date,
                        opens: Dict[str, float], dp_charge_inr: float) -> List[dict]:
    """``paper_fills`` rows for the engine's orders of ``decision_date``."""
    from kite_connect.trading.order_status import rejection_hint
    from nse_engine.costs import statutory_cost

    day = pd.Timestamp(session).date().isoformat()
    rows = []
    for o in outcomes:
        if o.get("status") == "unknown":                 # order book unavailable: nothing to record
            continue
        sym, side = str(o.get("symbol") or ""), str(o.get("side") or "").upper()
        filled, px = int(o.get("filled") or 0), float(o.get("average_price") or 0.0)
        spec = placed.get(str(o.get("tag")), {})
        open_px = float(opens.get(sym) or 0.0)
        impact = 0.0
        if filled > 0 and px > 0 and open_px > 0:
            impact = (1.0 if side == "BUY" else -1.0) * (px - open_px) / open_px * 1e4
        value = filled * px
        cost = (statutory_cost(value, side, pd.Timestamp(session), dp_charge_inr, symbol=sym)
                + value * impact / 1e4) if filled else 0.0
        outcome = str(o.get("outcome") or "")
        status = "FILLED" if filled > 0 else ("REJECTED" if outcome == "rejected" else "CANCELLED")
        note = outcome + (f" {filled}/{o.get('quantity')}" if outcome == "partial" else "")
        if o.get("error"):
            note += f": {o['error']}"
            hint = rejection_hint(o["error"], side)      # tracker AL4: what to do about it
            note += f" ({hint})" if hint else ""
        rows.append({"order_id": str(o.get("order_id") or ""), "session_date": day,
                     "decision_date": pd.Timestamp(decision_date).date().isoformat(),
                     "source": SOURCE_ENGINE, "symbol": sym, "side": side, "status": status,
                     "requested_qty": int(o.get("quantity") or 0), "quantity": filled,
                     "ref_price": float(spec.get("ref_price") or 0.0), "fill_price": px,
                     "impact_bps": round(impact, 3), "costs_inr": round(cost, 2), "reason": spec.get("reason"),
                     "note": (note + (f" ({spec['reason']})" if spec.get("reason") else ""))[:200],
                     "occurred_at": f"{day}T09:15:00+05:30"})
    return rows


def order_details(order_book: List[dict], outcomes: List[dict], placed: Dict[str, dict],
                  pending: List[dict]) -> Dict[str, dict]:
    """The live email's price and time of each order by Kite's order ID (by tag for one adopted after a missed
    session, tracker LEM3).  The engine's orders keep the limit and the time they were sent: Kite's order book holds
    an order's last update only (31 Dec 2026: an AMO sent 22:38 read 09:09).  Another sale (a stop GTT's, a manual
    one) has Kite's price and the exchange's time, near enough the trigger's."""
    from kite_connect.trading.nse_engine_executor import kite_time

    out: Dict[str, dict] = {}
    for o in order_book or []:
        out[str(o.get("order_id") or "")] = {"limit": float(o.get("price") or 0.0) or None,
                                             "placed_at": kite_time(o.get("exchange_timestamp")
                                                                    or o.get("order_timestamp"))}
    for spec in list(pending or []) + list((placed or {}).values()):
        out[str(spec.get("tag") or "")] = {"limit": spec.get("limit_price"), "placed_at": spec.get("placed_at")}
    for o in outcomes or []:
        spec = (placed or {}).get(str(o.get("tag")))
        if spec and o.get("order_id"):
            out[str(o["order_id"])] = {"limit": spec.get("limit_price"), "placed_at": spec.get("placed_at")}
    out.pop("", None)
    return out


def cost_basis(fills: Optional[pd.DataFrame], symbols, before: str) -> Dict[str, float]:
    """The average buy price of each of ``symbols`` the book held before session ``before``, from its fills: a
    sale leaves it, a split or bonus rescales it, a position sold out starts afresh.  The live email's sells show
    it with their P&L (tracker LEM3)."""
    if fills is None or fills.empty or not symbols:
        return {}
    f = fills[fills["symbol"].isin(set(symbols)) & (fills["status"] == "FILLED")].copy()
    f["day"] = f["session_date"].astype(str).str[:10]
    f = f[(f["day"] < before) | ((f["day"] == before) & (f["source"] == "corporate_action"))]
    out: Dict[str, float] = {}
    for sym, g in f.sort_values(["day", "occurred_at"], kind="stable").groupby("symbol"):
        qty, avg = 0.0, 0.0
        for r in g.itertuples(index=False):
            side, q, px = str(r.side or "").upper(), float(r.quantity or 0), float(r.fill_price or 0.0)
            was = float(getattr(r, "requested_qty", 0) or 0)
            if r.source == "corporate_action":
                if not side and was > 0 and q > 0 and q != was and qty > 0:   # a split or bonus, not a dividend
                    qty, avg = qty * q / was, avg * was / q
            elif side == "BUY" and q > 0 and px > 0:
                qty, avg = qty + q, (avg * qty + px * q) / (qty + q)
            elif side == "SELL" and q > 0:
                qty = max(qty - q, 0.0)
                avg = avg if qty > 0 else 0.0
        if qty > 0 and avg > 0:
            out[str(sym)] = avg
    return out


def orders_records(decision_date: str, orders: List[dict], refs: Dict[str, float],
                   stops: Dict[str, float]) -> Tuple[dict, dict]:
    """(``live_orders``, the session's log) for tonight's order results, one per planned order.

    ``live_orders`` is replaced every session; tomorrow's step 2 reads it.  The
    log, kept for good under ``LIVE_ORDERS_LOG_PREFIX`` + the decision date,
    also keeps the executor's own status, Kite's order ID, the error and any
    limit-price note.  LX1 compares each planned order with what was sent and
    how it filled from it, because Kite shows an order book for one day only
    and a fill row has no limit price.
    """
    doc = {"decision_date": decision_date, "orders": [
        {"tag": r.get("tag"), "symbol": r.get("symbol"), "side": r.get("side"), "quantity": r.get("quantity"),
         "reason": r.get("reason"),
         "limit_price": r.get("limit_price"), "ref_price": refs.get(r.get("symbol"), 0.0),
         "stop_price": stops.get(r.get("symbol")) if str(r.get("side")).upper() == "BUY" else None,
         "status": "PLACED" if r.get("status") == "DUPLICATE" else r.get("status"),
         "placed_at": r.get("placed_at")} for r in orders]}           # tomorrow's email shows it (LEM3)
    log = {**doc, "orders": [{**o, "status": r.get("status"), "order_id": r.get("order_id"), "error": r.get("error"),
                              "limit_note": r.get("limit_note")} for o, r in zip(doc["orders"], orders)]}
    return doc, log


def external_sells(order_book: List[dict], symbols, session, dp_charge_inr: float,
                   book_share: Optional[Dict[str, int]] = None) -> List[dict]:
    """CNC sells today of ledger ``symbols`` the engine did not place (GTT stop, manual), with what they
    filled: complete, or cancelled after a part fill.  ``book_share`` (``split_outside``), when given, books
    each sale only for its part that came out of the book's shares, by order id; None books it whole."""
    from kite_connect.trading.nse_instruments import to_engine
    from kite_connect.trading.order_status import order_terminal
    from nse_engine.costs import statutory_cost

    day = pd.Timestamp(session).date().isoformat()
    rows = []
    for o in order_book or []:
        sym = to_engine(o.get("tradingsymbol"))         # a GTT sale of SYM-BE belongs to SYM (LN-T5)
        if sym not in symbols or str(o.get("tag") or "").startswith("NE"):
            continue
        if str(o.get("transaction_type") or "").upper() != "SELL" or str(o.get("product") or "CNC").upper() != "CNC":
            continue
        filled = int(o.get("filled_quantity") or 0)
        if not order_terminal(o.get("status")) or filled <= 0:    # LS2: one cancelled part-filled sold what it filled
            continue
        qty = filled if book_share is None else int(book_share.get(str(o.get("order_id") or ""), 0))
        if qty <= 0:                                     # HOLD1: your own shares only
            continue
        px = float(o.get("average_price") or 0.0)
        rows.append({"order_id": str(o.get("order_id") or ""), "session_date": day, "decision_date": "",
                     "source": SOURCE_EXTERNAL, "symbol": sym, "side": "SELL", "status": "FILLED",
                     "requested_qty": int(o.get("quantity") or filled), "quantity": qty,
                     "ref_price": float(o.get("trigger_price") or 0.0), "fill_price": px, "impact_bps": 0.0,
                     "costs_inr": round(statutory_cost(qty * px, "SELL", pd.Timestamp(session), dp_charge_inr,
                                                       symbol=sym), 2),
                     "note": f"not placed by the engine (tag {o.get('tag') or '-'}): GTT stop or manual"
                             + (f"; {filled - qty} of the {filled} sold were yours" if qty < filled else ""),
                     "occurred_at": f"{day}T09:15:00+05:30"})
    return rows


def broker_charges(kite, order_book: List[dict], fills: List[dict]) -> Optional[dict]:
    """Zerodha's own charges for the filled orders among ``fills``, for LX1's fill test (U51); None if none filled.

    One call to Kite's charges API (``/charges/orders``, the virtual contract note) for those orders' rows in
    ``order_book``, in the order book's terms: the quantity filled, at its average price.  The engine's orders
    and the sales outside it (stops) alike; the API leaves out the DP charge, which the month's contract note
    has.  Kite shows an order book for one day only, so this is asked the night the orders fill, and the request
    is kept beside the answer for a failed call to be asked again.  Never raises: a record never stops a session.
    """
    by_id = {str(o.get("order_id")): o for o in order_book or []}
    ids = dict.fromkeys(str(f.get("order_id") or "") for f in fills
                        if f.get("status") == "FILLED" and int(f.get("quantity") or 0) > 0)
    rows = [by_id[i] for i in ids if i in by_id and int(by_id[i].get("filled_quantity") or 0) > 0]
    if not rows:
        return None
    request = [{"order_id": str(o["order_id"]), "exchange": o.get("exchange") or "NSE",
                "tradingsymbol": o.get("tradingsymbol"), "transaction_type": o.get("transaction_type"),
                "variety": o.get("variety") or "regular", "product": o.get("product") or "CNC",
                "order_type": o.get("order_type") or "LIMIT", "quantity": int(o["filled_quantity"]),
                "average_price": float(o.get("average_price") or 0.0)} for o in rows]
    doc: Dict[str, Any] = {"asked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "request": request}
    try:
        answer = list(kite.get_virtual_contract_note(request) or [])
    except Exception as exc:                              # noqa: BLE001 - the month's contract note still has them
        logger.warning("Kite's charges API unavailable: %s", exc)
        doc["error"] = f"{type(exc).__name__}: {exc}"[:300]
        return doc
    doc["answer"] = answer                                # in the request's order; Kite's answer has no order id
    if len(answer) != len(request):
        doc["error"] = f"{len(answer)} answers for {len(request)} orders: not matched by position"
        return doc
    try:
        off = [q["order_id"] for q, a in zip(request, answer)
               if any(k in a and str(a[k]).upper() != str(q[k]).upper() for k in ("tradingsymbol", "transaction_type"))
               or ("quantity" in a and int(a["quantity"] or 0) != q["quantity"])]
    except (TypeError, ValueError) as exc:                # an answer in another shape: kept as it came
        doc["error"] = f"answer not checked: {type(exc).__name__}: {exc}"[:300]
        return doc
    if off:
        doc["mismatch"] = off
    return doc


def reference_log(ref, state: Mapping[str, str], config_hash: str, capital: float) -> Dict[str, str]:
    """``LIVE_REFERENCE_LOG_PREFIX`` records for the sessions of live's reference not kept yet (LX1, U51).

    Each night re-runs the reference over the whole window, so a store fix or a new cost model (January's
    RF1 re-baseline) would change what live is judged against after the fact.  Each session's record is
    written once, by the first night whose reference covers it: its return and the trades it filled, with
    the configuration, cost model and capital that reference ran on.
    """
    from nse_engine.costs import COST_MODEL_VERSION

    trades = ref.trades if isinstance(ref.trades, pd.DataFrame) else pd.DataFrame()
    by_day = ({pd.Timestamp(d).date().isoformat(): g for d, g in trades.groupby("date")}
              if not trades.empty and "date" in trades.columns else {})
    written = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out: Dict[str, str] = {}
    for day, r in ref.returns.items():
        d = pd.Timestamp(day).date().isoformat()
        if LIVE_REFERENCE_LOG_PREFIX + d in state:
            continue
        g = by_day.get(d)
        out[LIVE_REFERENCE_LOG_PREFIX + d] = json.dumps({
            "return": None if pd.isna(r) else float(r), "config_hash": config_hash,
            "cost_model": COST_MODEL_VERSION, "capital": float(capital), "written": written,
            "trades": [] if g is None else [
                {"symbol": str(t.symbol), "side": str(t.side), "quantity": int(t.quantity),
                 "price": round(float(t.price), 4), "cost_inr": round(float(t.cost_inr), 2), "reason": str(t.reason)}
                for t in g.itertuples()]})
    return out


def personal_start(ledger: dict, tonight: str) -> Dict[str, int]:
    """Your own shares as tonight's session starts (HOLD1), kept in the ledger (``personal_prev``) for a re-run.

    A re-run (LS2) starts where the first run started: from the same figures, and with the owner's reconcile
    mark (``personal_check``) the first run used up.  Without the mark a re-run took yours of that stock as 0,
    so the book counted your shares as its own (30 Dec 2026 re-run; found 1 Jan 2027, tracker RER1)."""
    prev = ledger.get("personal_prev") or {}
    if prev.get("session") == tonight:
        if prev.get("check"):
            ledger["personal_check"] = sorted(set(ledger.get("personal_check") or []) | set(prev["check"]))
        return dict(prev.get("personal") or {})
    base = dict(ledger["personal"])
    ledger["personal_prev"] = {"session": tonight, "personal": base}
    if ledger.get("personal_check"):
        ledger["personal_prev"]["check"] = sorted(ledger["personal_check"])
    return base


def split_outside(order_book: List[dict], symbols, personal: Mapping[str, int],
                  gtt_orders: Optional[Set[str]]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Today's filled CNC trades placed outside the engine, split between you and the book (tracker HOLD1).

    Returns (yours, book): your quantity of each stock after them, from ``personal`` (yours at the last session),
    and by order id the part of a sale of a ledger ``symbols`` stock that came out of the book's shares.  A stop
    GTT's sale (its order in ``gtt_orders``) is the book's whole; any other sale is yours up to your quantity, the
    rest the book's; a buy is yours.  ``gtt_orders`` None (the GTT history unread): every sale of a ledger stock is
    the book's, as before HOLD1, so the book never counts on shares that may be gone.  In the order book's order.
    """
    from kite_connect.trading.nse_instruments import to_engine
    from kite_connect.trading.order_status import order_terminal

    yours = {str(s): int(q) for s, q in (personal or {}).items() if int(q) > 0}
    book: Dict[str, int] = {}
    for o in order_book or []:
        if str(o.get("tag") or "").startswith("NE") or str(o.get("product") or "CNC").upper() != "CNC":
            continue
        filled = int(o.get("filled_quantity") or 0)
        if not order_terminal(o.get("status")) or filled <= 0:
            continue
        sym, oid = to_engine(str(o.get("tradingsymbol") or "")), str(o.get("order_id") or "")
        if str(o.get("transaction_type") or "").upper() == "BUY":
            yours[sym] = yours.get(sym, 0) + filled
            continue
        if sym in symbols and (gtt_orders is None or oid in gtt_orders):
            book[oid] = filled
            continue
        own = min(filled, yours.get(sym, 0))
        yours[sym] = yours.get(sym, 0) - own
        if filled > own and sym in symbols:
            book[oid] = filled - own                     # sold past your own shares: out of the book's
    return {s: q for s, q in yours.items() if q > 0}, book


def book_view(broker_holdings: Mapping[str, Any], personal: Mapping[str, int],
              ca_pending: Optional[Mapping[str, dict]] = None) -> Dict[str, dict]:
    """The broker's holdings less your own shares (tracker HOLD1): what the book can hold of each stock.

    After a split or bonus (``ca_pending``) the broker shows the old count until it credits the new shares, and
    a sale or a missed session on the way can hide which it shows; until the credit the larger of your counts
    before (``personal_before``) and after it comes off, so the book never counts your shares as its own (it may
    sell a little less of that stock for a session or two)."""
    out: Dict[str, dict] = {}
    for sym, h in broker_holdings.items():
        raw = int(h.get("quantity") or 0)
        mine = int((personal or {}).get(sym, 0))
        before = ((ca_pending or {}).get(sym) or {}).get("personal_before")
        if before is not None:                           # until the credit: never yours as the book's
            mine = max(mine, int(before))
        out[sym] = {**h, "quantity": max(0, raw - mine)} if mine > 0 else h
    return out


def failed_stop_sells(gtts: List[dict], order_book: List[dict], symbols, held: Dict[str, int],
                      session, personal: Optional[Mapping[str, int]] = None) -> Dict[str, str]:
    """{symbol: alert line} for today's sells of ledger ``symbols`` that did not go through (tracker AL4, LN-T17).

    A stop GTT that changed today (triggered, rejected or disabled) whose order
    failed at Kite, was rejected, or was cancelled short of its quantity; and a
    CNC sell placed outside the engine that was rejected, unless it was within
    your own shares (``personal``, HOLD1).  Only names the book still ``held``
    after today's fills count: a GTT that fired after the engine's exit had
    sold the name is not a failure.  Each line carries Kite's own text and a
    fix hint (``order_status.rejection_hint``).
    """
    from kite_connect.trading.nse_instruments import to_engine
    from kite_connect.trading.order_status import rejection_hint

    day = pd.Timestamp(session).date().isoformat()
    book = {str(o.get("order_id")): o for o in order_book or []}

    def line(head: str, status: str, msg: str) -> str:
        hint = rejection_hint(msg, "SELL")
        return f"{head} - Kite {status}: {msg or 'no reason given'}" + (f" ({hint})" if hint else "")

    def result(g) -> dict:
        return g.get("order_result") if isinstance(g.get("order_result"), dict) else {}

    out: Dict[str, str] = {}
    gtt_orders = {str(result(g).get("order_id") or "") for g in gtts}     # never a "manual" sell below
    for g in gtts:
        sym = to_engine(g.get("symbol"))
        changed = str((g.get("raw") or {}).get("updated_at") or "")[:10]
        if sym not in symbols or g.get("status") not in ("triggered", "rejected", "disabled") or changed != day:
            continue
        r = result(g)
        o = book.get(str(r.get("order_id") or ""))
        o_status = str((o or {}).get("status") or "").upper()
        if str(r.get("status") or "").lower() == "failed":
            status, msg = "FAILED", str(r.get("rejection_reason") or "")
        elif o_status == "REJECTED":
            status, msg = "REJECTED", str(o.get("status_message") or "")
        elif o_status == "CANCELLED" and int(o.get("filled_quantity") or 0) < int(o.get("quantity") or 0):
            status, msg = "CANCELLED", str(o.get("status_message") or "")
        elif g.get("status") in ("rejected", "disabled"):
            status, msg = g["status"].upper(), ""
        else:
            continue
        if held.get(sym, 0) > 0:
            out[sym] = line(f"STOP SELL NOT DONE: {sym} x{g.get('quantity')} trigger {float(g.get('trigger') or 0):,.2f}",
                            status, msg)
    for o in order_book or []:                           # a sell placed outside the engine, rejected
        sym = to_engine(o.get("tradingsymbol"))
        if (sym in symbols and sym not in out and held.get(sym, 0) > 0 and str(o.get("order_id")) not in gtt_orders
                and int(o.get("quantity") or 0) > int((personal or {}).get(sym, 0))
                and not str(o.get("tag") or "").startswith("NE")
                and str(o.get("transaction_type") or "").upper() == "SELL"
                and str(o.get("product") or "CNC").upper() == "CNC" and str(o.get("status") or "").upper() == "REJECTED"):
            out[sym] = line(f"SELL REJECTED (placed outside the engine): {sym} x{o.get('quantity')}", "REJECTED",
                            str(o.get("status_message") or ""))
    return out


def _next_session(dates, day) -> Optional[pd.Timestamp]:
    later = pd.DatetimeIndex(dates)[pd.DatetimeIndex(dates) > pd.Timestamp(day)]
    return pd.Timestamp(later[0]).normalize() if len(later) else None


def reconcile_missed(ledger: dict, pending: List[dict], broker_qty: Dict[str, int], broker_avg: Dict[str, float],
                     triggered_gtts: List[dict], view, session, dp_charge_inr: float
                     ) -> Tuple[List[dict], Dict[str, str], Dict[str, pd.Timestamp], List[str]]:
    """Explain the broker's quantities after a missed or failed session (tracker LN-T6).

    Kite's order book lasts one day, so the fills of a session nobody ran are
    never read; the ledger would miss them, the next plan would re-send a
    filled BUY (a doubled position) and a sale's cash would never come back.
    For the ledger's symbols and the ``pending`` orders' symbols, broker
    quantity minus ledger quantity (after today's fills) is explained in
    order: a pending BUY adopts an excess (at the broker's average price for
    a new symbol, else the fill session's open capped at the limit), a
    pending SELL a shortfall (the open floored at the limit), a triggered
    stop GTT the rest of a shortfall (an external sale at its trigger, or the
    open on a gap below it, never under its limit).  Returns (fill rows dated
    their fill session, entry dates of adopted positions, stop cooldowns,
    what stays unexplained).
    """
    from nse_engine.costs import statutory_cost

    positions = ledger.get("positions") or {}
    rows, entries, cooldown, unexplained = [], {}, {}, []

    def open_at(day, sym) -> float:
        try:
            return float(view.open.at[day, sym])
        except (KeyError, ValueError, TypeError):
            return float("nan")

    def row(o, sym, side, qty, px, day, source, note):
        return {"order_id": str(o.get("order_id") or o.get("tag") or ""), "session_date": day.date().isoformat(),
                "decision_date": str(o.get("decision_date") or ""), "source": source, "symbol": sym, "side": side,
                "status": "FILLED", "requested_qty": int(o.get("quantity") or qty), "quantity": int(qty),
                "ref_price": float(o.get("ref_price") or o.get("trigger") or 0.0), "fill_price": float(px),
                "impact_bps": 0.0, "costs_inr": round(statutory_cost(qty * px, side, day, dp_charge_inr, symbol=sym), 2),
                "reason": o.get("reason"), "note": note, "occurred_at": f"{day.date().isoformat()}T09:15:00+05:30"}

    for sym in sorted(set(positions) | {str(o.get("symbol")) for o in pending}):
        delta = int(broker_qty.get(sym, 0)) - int(positions.get(sym, 0))
        for o in (o for o in pending if str(o.get("symbol")) == sym):
            day = _next_session(view.dates, o.get("decision_date"))
            side, qty, limit = str(o.get("side")).upper(), int(o.get("quantity") or 0), float(o.get("limit_price") or 0.0)
            if day is None or day > pd.Timestamp(session) or qty <= 0:
                continue
            op = open_at(day, sym)
            if side == "BUY" and delta > 0:
                q = min(delta, qty)
                px = (float(broker_avg[sym]) if sym not in positions and broker_avg.get(sym)
                      else min(op, limit) if limit > 0 and op == op else limit or op)
                rows.append(row(o, sym, "BUY", q, px, day, SOURCE_ENGINE, "adopted after a missed session"))
                entries[sym] = day.date().isoformat()
                delta -= q
            elif side == "SELL" and delta < 0:
                q = min(-delta, qty)
                px = max(op, limit) if op == op else limit
                rows.append(row(o, sym, "SELL", q, px, day, SOURCE_ENGINE, "adopted after a missed session"))
                delta += q
        if delta < 0:
            for g in (g for g in triggered_gtts if g.get("symbol") == sym):
                day = pd.Timestamp(str(g.get("updated_at") or session)[:10]).normalize()
                trig, limit = float(g.get("trigger") or 0.0), float(g.get("limit") or 0.0)
                op = open_at(day, sym)
                px = max(min(trig, op) if op == op else trig, limit)
                q = min(-delta, int(g.get("quantity") or 0))
                if q > 0:
                    rows.append(row(g, sym, "SELL", q, px, day, SOURCE_EXTERNAL,
                                    f"GTT stop {g.get('id')} triggered on a missed session"))
                    cooldown[sym] = day
                    delta += q
                if delta >= 0:
                    break
        if delta < 0:                                     # sold with no record: on cooldown from today (LN-T9)
            cooldown.setdefault(sym, pd.Timestamp(session).normalize())
        if delta != 0:
            unexplained.append(f"{sym}: the ledger holds {positions.get(sym, 0)}, the broker "
                               f"{broker_qty.get(sym, 0)} ({delta:+d} unexplained)")
    return rows, entries, cooldown, unexplained


def manual_reconcile(ledger: dict, items: Dict[str, Tuple[int, float]], session, dp_charge_inr: float
                     ) -> Tuple[dict, List[dict]]:
    """``--reconcile SYM=QTY@PX``: set the ledger's SYM to QTY, booking the difference at PX (LN-T6).

    With your own shares tracked (``personal``), the next session takes yours of SYM as the broker's quantity less
    the book's (``personal_check``): the owner's figure for the book settles both."""
    day = pd.Timestamp(session).normalize()
    rows = []
    if "personal" in ledger:
        ledger = {**ledger, "personal_check": sorted(set(ledger.get("personal_check") or []) | set(items))}
    for sym, (qty, px) in items.items():
        delta = int(qty) - int((ledger.get("positions") or {}).get(sym, 0))
        if delta:
            side = "BUY" if delta > 0 else "SELL"
            rows.append({"order_id": f"manual-{sym}-{day.date()}", "session_date": day.date().isoformat(),
                         "decision_date": "", "source": SOURCE_EXTERNAL, "symbol": sym, "side": side,
                         "status": "FILLED", "requested_qty": abs(delta), "quantity": abs(delta),
                         "ref_price": float(px), "fill_price": float(px), "impact_bps": 0.0, "costs_inr": 0.0,
                         "note": "manual reconcile", "occurred_at": f"{day.date().isoformat()}T15:30:00+05:30"})
    return apply_fills(ledger, rows, day, dp_charge_inr, once=False), rows


# ── step 3: the book at the close ───────────────────────────────

def mark_book(holdings: Dict[str, dict], cash: float, closes: pd.Series) -> dict:
    """Equity at the session close (average price when a symbol has no close)."""
    value, marks = 0.0, {}
    for sym, h in holdings.items():
        qty = int(h.get("quantity") or 0)
        px = closes.get(sym) if sym in closes.index else None
        px = float(px) if px is not None and math.isfinite(float(px)) and float(px) > 0 else float(h.get("avg_price") or 0.0)
        marks[sym] = {"quantity": qty, "close": px, "value": round(qty * px, 2), "stop": h.get("stop_price")}
        value += qty * px
    return {"equity": float(cash) + value, "cash": float(cash), "invested": value, "positions": marks}


def unwind_orders(holdings: Dict[str, dict], closes: pd.Series, sessions_left: int) -> Tuple[list, List[str]]:
    """(sell orders, symbols without a price) for a session of a disconnect (FA3).

    Each held position sells ``ceil(quantity / sessions_left)``, everything
    on the last session, as the engine's exits are placed (LIMIT inside the
    order band below the close).
    """
    from kite_connect.trading.nse_engine_executor import ORDER_LIMIT_BAND_BPS, PlannedOrder, _tick

    orders, unpriced = [], []
    for sym, h in sorted(holdings.items()):
        qty, px = int(h["quantity"]), float(closes.get(sym, 0.0) or 0.0)
        if px <= 0 or math.isnan(px):
            unpriced.append(sym)
            continue
        sell = qty if sessions_left <= 1 else math.ceil(qty / sessions_left)
        orders.append(PlannedOrder(sym, "SELL", sell, px, _tick(px * (1 - ORDER_LIMIT_BAND_BPS / 1e4), "down"),
                                   "exit:disconnect", qty, qty - sell))
    return orders, unpriced


def snapshot_row(session, marked: dict, history: pd.Series, capital: float, closed_today: int) -> dict:
    """A ``paper_daily_snapshots`` row for the live book."""
    day = pd.Timestamp(session).normalize()
    hist = history[history.index < day] if len(history) else history
    prev = float(hist.iloc[-1]) if len(hist) else float(capital)
    eq = float(marked["equity"])
    path = pd.concat([hist, pd.Series([eq], index=pd.DatetimeIndex([day]))])
    max_dd = float((1.0 - path / path.cummax()).max()) if len(path) else 0.0
    return {"date": day.date().isoformat(), "equity": round(eq, 2), "cash": round(marked["cash"], 2),
            "open_positions": len(marked["positions"]), "closed_today": int(closed_today),
            "day_pnl": round(eq - prev, 2), "cumulative_pnl": round(eq - capital, 2),
            "cumulative_pnl_pct": round((eq / capital - 1.0) * 100.0, 3) if capital else 0.0,
            "max_drawdown_pct": round(max_dd * 100.0, 2), "signals_generated": 0, "signals_traded": 0,
            "snapshot_json": json.dumps({"mode": "live", "invested": round(marked["invested"], 2),
                                         "positions": marked["positions"]}, default=str)}


def _series(df: Optional[pd.DataFrame], col: str) -> pd.Series:
    if df is None or df.empty or col not in df.columns:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
    s = pd.Series(df[col].astype("float64").to_numpy(),
                  index=pd.DatetimeIndex(pd.to_datetime(df["date"].astype(str).str[:10])))
    return s[~s.index.duplicated(keep="last")].sort_index()


# ── the session ─────────────────────────────────────────────────

def run_live_session(kite, *, dry_run: bool = False, capital: Optional[float] = None, as_of=None,
                     book=None, deployment=None, record: Optional[bool] = None, email: bool = True,
                     executor_factory: Optional[Callable] = None, extra_notes: Optional[List[str]] = None,
                     once_per_session: bool = False, paper_book=None,
                     trial_gates: Optional[Dict[str, dict]] = None, requested_capital: Optional[float] = None,
                     label: str = "", unwind_sessions: int = 0) -> dict:
    """One live session end to end (see the module docstring).  Returns a report dict.

    ``requested_capital`` is the ladder request (default ``CENTURION_LIVE_CAPITAL``);
    ``label`` names a connected account in the email; ``unwind_sessions`` > 0 is a
    disconnect (FA3): tonight's orders only sell, over that many sessions.
    """
    from kite_connect.trading.nse_engine_executor import (LIVE_SELL_PROCEEDS_CREDIT, EngineExecutor, kite_book,
                                                          live_order_outcomes, live_orders_allowed)
    from nse_engine.deployment import load_deployment

    if kite is None:
        raise RuntimeError("no Kite session: a live session needs the broker, even for a dry run")
    record = (not dry_run) if record is None else bool(record)
    if dry_run and record:
        raise ValueError("a dry run is never recorded: it would write the live book's ledger and history (LS2)")
    dep = deployment or load_deployment()
    if not dry_run:
        allowed, reason = live_orders_allowed()
        if not allowed:
            raise RuntimeError(f"real orders refused: {reason} (use --dry-run to rehearse)")
        ok, why = dep.live_allowed()
        if not ok:
            raise RuntimeError(f"real orders refused: {why}")
    book = book if book is not None else live_book()
    state = book.read_state()
    capital = capital if capital is not None else (float(os.environ[ENV_LIVE_CAPITAL]) if os.environ.get(ENV_LIVE_CAPITAL) else None)
    first_real = not dry_run and not state.get(LIVE_LEDGER_KEY)
    ledger = load_ledger(state, capital)
    go_live_notes: List[str] = []
    if first_real:                                        # D3 go-live rule
        from nse_engine import capital_ladder as cl
        pstate = _paper_state(paper_book)
        try:
            own_gate = json.loads(pstate.get("paper_gate") or "null")
        except ValueError:
            own_gate = None
        pgate, source = cl.go_live_evidence(own_gate, dep.engine.config_hash(),
                                            trial_gates if trial_gates is not None else _trial_gates(dep))
        try:
            user_id = (kite.profile() or {}).get("user_id")
        except Exception:                                 # noqa: BLE001 - an unknown user fails the check
            user_id = None
        sell_path = cl.sell_path_check(json.loads(state.get(cl.SELL_PATH_KEY) or "null"), user_id)
        mc = None
        try:                                              # rule D on the paper record go-live rests on
            from nse_engine import mc_bands
            pb = paper_book if paper_book is not None else _deployed_paper_book()
            mc = cl.mc_breach_streak(_equity_and_flows(pb.read_snapshots())[0], mc_bands.load(), "deployed")
        except Exception as exc:                          # noqa: BLE001 - then not checked, and said so
            logger.warning("rule D on the paper book unavailable: %s", exc)
        dry_log = json.loads(state.get(cl.DRY_RUNS_KEY) or "[]")
        checks = cl.readiness(pgate, dry_log, source=source, sell_path=sell_path, capital=ledger["capital"], mc=mc,
                              sessions=_dry_run_sessions(dry_log, pd.Timestamp(as_of).date() if as_of is not None else None))
        missing = [f"{n}: {d}" for n, ok, d in checks if not ok]
        if cl.rung_of(ledger["capital"]) is None:
            raise RuntimeError(f"live capital {ledger['capital']:,.0f} is not a ladder rung "
                               f"{[f'{c:,.0f}' for c in cl.RUNGS]}")
        if missing and os.environ.get("CENTURION_GO_LIVE_OVERRIDE", "").lower() != "true":
            raise RuntimeError("go-live refused: " + "; ".join(missing)
                               + " (CENTURION_GO_LIVE_OVERRIDE=true overrides)")
        go_live_notes = ["GO-LIVE " + ("OVERRIDDEN: " + "; ".join(missing) if missing else "checks passed: "
                                       + "; ".join(d for _, _, d in checks))]

    # the live book's own drift state (never the paper book's file)
    from database.paper_cloud import SHIFT_STATE_KEY
    shift_path = Path(tempfile.gettempdir()) / f"centurion_live_shift_{os.getpid()}.json"
    if state.get(SHIFT_STATE_KEY):
        shift_path.write_text(state[SHIFT_STATE_KEY])
    elif shift_path.exists():
        shift_path.unlink()

    strict = bool(record) and not dry_run                 # LN-T10: a real session fails closed on its book
    raw_equity, flows = _equity_and_flows(_book_read(book, "read_snapshots", strict))
    from nse_engine.capital_ladder import flow_adjusted
    history = flow_adjusted(raw_equity, flows)
    cooldown: Dict[str, pd.Timestamp] = {}
    scope: Dict[str, object] = {"holdings": {}, "cash": 0.0}
    factory = executor_factory or EngineExecutor
    ex = factory(kite=kite, paper=dry_run, deployment=dep, dry_run=dry_run,
                 holdings_fn=lambda: (scope["holdings"], scope["cash"]), stopped_out_fn=lambda: dict(cooldown),
                 equity_history_fn=lambda: history, shift_state_path=str(shift_path),
                 stop_scope_fn=lambda: ({s: h["quantity"] for s, h in scope["holdings"].items()},
                                        list(ledger.get("symbols") or [])),
                 sell_credit=LIVE_SELL_PROCEEDS_CREDIT)          # LN-T11: the dry run rehearses it too
    if not dry_run and ex.paper:
        raise RuntimeError(f"real orders refused by the executor: {ex.mode_reason}")
    cfg = ex._cfg()
    dp = cfg.costs.dp_charge_inr

    # 1. market data
    end = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(datetime.now(timezone.utc).date())
    data = ex._load(cfg, end)
    view = data.until(end) if hasattr(data, "until") else data
    if not len(view.dates):
        raise RuntimeError(f"no market data up to {end.date()} in {cfg.data.store_dir}")
    session = pd.Timestamp(view.dates[-1]).normalize()
    marker = LIVE_DRY_LAST_SESSION_KEY if dry_run else LIVE_LAST_SESSION_KEY
    if once_per_session and state.get(marker) == session.date().isoformat():
        logger.info("LIVE session %s (%s) already ran: nothing to do", session.date(), "dry run" if dry_run else "live")
        return {"session": session.date().isoformat(), "skipped": "already ran", "alerts": [], "notes": []}
    report: dict = {"session": session.date().isoformat(), "mode": "live dry run" if dry_run else "live",
                    "fills": [], "external": [], "alerts": [], "notes": list(extra_notes or []) + go_live_notes,
                    "results": [], "plan": None}
    critical: List[str] = []                              # tracker AL3: the alerts that need the owner today
    missed_buys: List[str] = []                           # tracker AL4: buys that did not fill (they can wait)
    # LS2: the stops this session starts from, kept with the ledger; a re-run of the same session starts from
    # them again instead of from the stops its first run wrote, so it can correct that run
    tonight = session.date().isoformat()
    prior = ledger.get("stops_prev") or {}
    if prior.get("session") == tonight:
        ledger["stops"], ledger["stop_basis"] = dict(prior.get("stops") or {}), dict(prior.get("stop_basis") or {})
        report["notes"].append("a re-run of this session: it starts from the stops the last session left")
    else:
        ledger["stops_prev"] = {"session": tonight, "stops": dict(ledger.get("stops") or {}),
                                "stop_basis": dict(ledger.get("stop_basis") or {})}

    # LN-T4: the ledger moves into tonight's units (splits, bonuses) before today's fills, which are in them
    from kite_connect.trading.book_events import events_between, unrecorded_gaps, upcoming_share_actions

    prev_session = ledger.get("session")
    broker_holdings, broker_cash = kite_book(kite)
    # LN-T5: a renamed stock moves to its new name first (the store's change table, then the broker's ISIN)
    from kite_connect.trading.book_events import renamed, upcoming_mergers

    renames = renamed(cfg.data.store_dir, ledger.get("positions") or {}, prev_session, session)
    by_isin = {h.get("isin"): s for s, h in broker_holdings.items() if h.get("isin")}
    for old, isin in (ledger.get("isins") or {}).items():
        new = by_isin.get(isin)
        if new and new != old and old in (ledger.get("positions") or {}) and old not in broker_holdings:
            renames.setdefault(old, new)
    report["alerts"].extend(rekey_ledger(ledger, renames))
    ca_notes, dividend_income, report["events"] = apply_ledger_events(ledger, data, session)
    report["notes"].extend(ca_notes)
    gaps = (unrecorded_gaps(data, ledger.get("positions") or {}, prev_session, session,
                            events_between(data, ledger.get("positions") or {}, prev_session, session))
            if prev_session else [])
    if gaps:
        report["alerts"].append("as-printed close down 10%+ with no corporate action in the store, buys of it held "
                                "back: " + ", ".join(gaps))

    # 2. outcomes of the previous live session's orders, then the ledger
    placed_doc = json.loads(state.get(LIVE_ORDERS_KEY) or "{}")
    decision = placed_doc.get("decision_date")
    pending = list(json.loads(state.get(LIVE_ORDERS_PENDING_KEY) or "[]"))    # LN-T6: carried from earlier nights
    book_unknown = False
    outcomes: List[dict] = []
    placed: Dict[str, dict] = {}
    if decision and pd.Timestamp(decision) < session:
        opens_row = view.open.iloc[-1]
        placed = {o["tag"]: o for o in placed_doc.get("orders", []) if o.get("tag")}
        opens = {s: float(opens_row[s]) for s in {o.get("symbol") for o in placed.values()} if s in opens_row.index}
        outcomes = live_order_outcomes(kite, decision)
        if outcomes and outcomes[0].get("status") == "unknown":
            report["alerts"].append(f"order book unavailable: {outcomes[0].get('error')}")
        report["fills"] = fills_from_outcomes(outcomes, placed, session, decision, opens, dp)
        seen = {o.get("tag") for o in outcomes}
        book_unknown = bool(outcomes and outcomes[0].get("status") == "unknown")
        # orders the book does not account for (a missed session's, or an UNKNOWN placement) wait for the
        # broker's quantities to explain them
        pending += [{**o, "decision_date": decision} for t, o in placed.items()
                    if (book_unknown or t not in seen) and o.get("status") in ("PLACED", "UNKNOWN", "INTENDED")]
        intended = [f"{o.get('side')} {o.get('symbol')}" for t, o in placed.items()
                    if o.get("status") == "INTENDED" and t not in seen and not book_unknown]
        if intended:                                      # LN-T10: the run stopped between write-ahead and send
            report["alerts"].append("intended last night but not in the order book: " + ", ".join(intended))
        bad = [f for f in report["fills"] if f["status"] != "FILLED" or f["note"].startswith("partial")]
        if bad:
            report["alerts"].append("not (fully) filled: " + "; ".join(f"{f['side']} {f['symbol']} {f['note']}" for f in bad))
            for f in bad:                                 # AL4: an exit not done needs the owner today
                (critical if str(f["side"]).upper() == "SELL" else missed_buys).append(
                    f"{f['side']} {f['symbol']} not (fully) filled: {f['note']}")
    elif decision:
        report["notes"].append(f"orders decided {decision}: outcomes already read")
    waiting = {str(o.get("symbol")) for o in pending}    # orders whose fills the broker's quantities must explain
    try:
        order_book = kite.orders() or []
    except Exception as exc:                             # noqa: BLE001
        order_book = []
        report["alerts"].append(f"order book unavailable: {exc}")
    try:                                                  # the email's price and time columns (LEM3)
        report["order_info"] = order_details(order_book, outcomes, placed, pending)
    except Exception as exc:                             # noqa: BLE001 - reporting only
        logger.warning("live email's order details not built: %s", exc)
    from kite_connect.trading.gtt_stops import list_stop_gtts

    gtt_error = None                                      # AL4: today's stop sells that did not go through
    try:
        gtt_history = list_stop_gtts(kite, active_only=False)
    except Exception as exc:                              # noqa: BLE001 - the GTT book's own alert covers it
        logger.warning("GTT history unavailable for the failed-sell check: %s", exc)
        gtt_history, gtt_error = [], exc
    # HOLD1: your own shares of the book's stocks.  Untracked until a session has recorded them (the first live
    # session, or a ledger from before HOLD1): then every outside sale of a ledger stock is the book's, as before.
    ledger_syms = set(ledger.get("positions") or {})
    tracked = isinstance(ledger.get("personal"), dict)
    personal: Dict[str, int] = {}
    book_share: Optional[Dict[str, int]] = None
    if tracked:
        base = personal_start(ledger, tonight)            # a re-run (LS2): from where this session started
        gtt_orders = None if gtt_error is not None else {
            str(g["order_result"].get("order_id")) for g in gtt_history
            if isinstance(g.get("order_result"), dict) and g["order_result"].get("order_id")}
        personal, book_share = split_outside(order_book, ledger_syms, base, gtt_orders)
    report["external"] = external_sells(order_book, ledger_syms, session, dp, book_share)
    if tracked and ledger.get("personal_check"):          # after a --reconcile: the owner's figure for the book decides
        expected = apply_fills(ledger, report["fills"] + report["external"], session, dp).get("positions") or {}
        for s in ledger["personal_check"]:
            raw = int((broker_holdings.get(s) or {}).get("quantity") or 0)
            personal[s] = max(0, raw - int(expected.get(s, 0)))
        personal = {s: q for s, q in personal.items() if q > 0}
    book_held = book_view(broker_holdings, personal, ledger.get("ca_pending"))   # untracked: the broker's own
    for e in report["external"]:
        cooldown[str(e["symbol"])] = session
    if report["external"]:
        report["alerts"].append("sold outside the engine today (GTT stop or manual): "
                                + ", ".join(f"{e['symbol']} x{e['quantity']}" for e in report["external"]))
    stop_failures = failed_stop_sells(gtt_history, order_book, ledger_syms,
                                      {s: int(h.get("quantity") or 0) for s, h in book_held.items()}, session,
                                      personal if tracked else None)
    planned_stops = ({o["symbol"]: (o["stop_price"], [decision, o.get("ref_price")]) for o in placed_doc.get("orders", [])
                      if str(o.get("side")).upper() == "BUY" and o.get("stop_price")}
                     if decision and pd.Timestamp(decision) < session else {})
    planned_stops.update({o["symbol"]: (o["stop_price"], [o["decision_date"], o.get("ref_price")]) for o in pending
                          if str(o.get("side")).upper() == "BUY" and o.get("stop_price")})

    # LN-T6: after a missed session (its fills left the order book) or with orders unaccounted for, the
    # broker's quantities decide; what they cannot explain blocks new buys until it is cleared
    fill_day = _next_session(view.dates, decision) if decision else None
    skipped = bool(fill_day is not None and fill_day < session and pd.Timestamp(decision) < session
                   and str(ledger.get("session") or "") < fill_day.date().isoformat())
    block_buys: List[str] = []
    adopted_entries: Dict[str, str] = {}
    if book_unknown:
        block_buys.append("the order book could not be read, so last night's fills are unknown")
    from nse_engine.capital_ladder import MC_STEP_DOWN_KEY
    if state.get(MC_STEP_DOWN_KEY):                       # rule D latched: exits only until the owner clears it
        block_buys.append("RULE D: stepped down to paper (" + str(json.loads(state[MC_STEP_DOWN_KEY]).get("session"))
                          + "); clear with live_session --clear-mc-step-down")
    elif pending or skipped:
        provisional = apply_fills(ledger, report["fills"] + report["external"], session, dp)
        since = str(ledger.get("session") or "")

        def sold(g) -> bool:                             # triggered since the last session, its order not refused
            r, when = g.get("order_result"), str((g.get("raw") or {}).get("updated_at") or "")[:10]
            ok = not isinstance(r, dict) or str(r.get("status") or "success").lower() == "success"
            return g.get("status") == "triggered" and ok and since < when <= session.date().isoformat()

        triggered = [{**g, "updated_at": (g.get("raw") or {}).get("updated_at")} for g in gtt_history if sold(g)]
        if gtt_error is not None:                         # then a shortfall stays unexplained
            report["alerts"].append(f"GTT history unavailable for the reconcile: {gtt_error}")
        awaiting = ledger.get("ca_pending") or {}
        seen_qty = {s: int(h["quantity"]) for s, h in book_held.items()}
        # split/bonus shares on their way (LN-T4) count as held, unless an order of that name is unaccounted for:
        # then the broker's own quantity decides, and a gap it cannot explain blocks buys (game day GD1)
        ordered = {str(o.get("symbol")) for o in pending}
        seen_qty.update({s: max(seen_qty.get(s, 0), int((provisional.get("positions") or {}).get(s, 0)))
                         for s in awaiting if s not in ordered})
        rows, adopted_entries, gtt_cooldown, unexplained = reconcile_missed(
            provisional, pending, seen_qty,
            {s: float(h.get("avg_price") or 0.0) for s, h in broker_holdings.items()
             if not personal.get(s)},                     # with yours in it, the broker's average is not the book's
            triggered, view, session, dp)
        if rows:
            report["fills"] += [r for r in rows if r["source"] == SOURCE_ENGINE]
            report["external"] += [r for r in rows if r["source"] == SOURCE_EXTERNAL]
            cooldown.update(gtt_cooldown)
            report["alerts"].append("reconciled after a missed session: "
                                    + ", ".join(f"{r['side']} {r['symbol']} x{r['quantity']} ({r['session_date']})"
                                                for r in rows))
        if unexplained:
            block_buys.append("RECONCILE NEEDED: " + "; ".join(unexplained)
                              + " (fix: live_session --reconcile SYM=QTY@PX)")
        used = {r["order_id"] for r in rows}
        unfilled = [f"{o.get('side')} {o.get('symbol')}" for o in pending if str(o.get("tag")) not in used]
        if unfilled:
            report["alerts"].append("placed, but neither the order book nor the broker shows a fill: "
                                    + ", ".join(unfilled))
        pending = []
    ledger = apply_fills(ledger, report["fills"] + report["external"], session, dp, planned_stops=planned_stops)
    for sym, day in adopted_entries.items():
        if sym in (ledger.get("positions") or {}):
            ledger.setdefault("entries", {})[sym] = day          # the fill session, as the backtest dates it
    for sym, day in cooldown.items():                     # LN-T9: kept across sessions, as the backtest does
        ledger.setdefault("recent_stops", {})[sym] = max(str(ledger["recent_stops"].get(sym) or ""),
                                                         pd.Timestamp(day).date().isoformat())
    cooldown.update({s: pd.Timestamp(d) for s, d in (ledger.get("recent_stops") or {}).items()})
    report["alerts"].extend(block_buys)
    close_ff = view.close.ffill()
    factors = rescale_stops(ledger, close_ff)            # stops onto tonight's adjusted prices
    if factors:
        report["notes"].append("stops rescaled for corporate actions: "
                               + ", ".join(f"{s} x{f:.4f}" for s, f in sorted(factors.items())))

    # 3. the book at the close (broker_holdings read in step 2)
    bought_today: Dict[str, int] = {}                     # unsettled at tomorrow's open (T+1)
    for f in report["fills"]:
        if f.get("status") == "FILLED" and str(f.get("side")).upper() == "BUY":
            bought_today[str(f["symbol"])] = bought_today.get(str(f["symbol"]), 0) + int(f.get("quantity") or 0)
    # LN-T35: a dry run sends nothing, so it plans the book's cash when the account holds less (a real session
    # plans the account's, with an alert); capped, it built no buys and never finished clean for go-live (D3)
    plan_cash = broker_cash
    if dry_run and broker_cash + 1.0 < float(ledger.get("cash") or 0.0):
        plan_cash = float(ledger["cash"])
        report["notes"].append(f"dry run: planned with the book's cash {plan_cash:,.0f}; the account holds "
                               f"{broker_cash:,.0f}, which a live session would plan with")
    holdings, cash, scope_alerts = scoped_book(ledger, book_held, plan_cash, factors, bought_today,
                                               critical=critical, stop_failures=stop_failures)
    report["alerts"].extend(scope_alerts)
    for fail in stop_failures.values():                   # AL4: a failure scoped_book had no line to replace
        if not any(a.startswith(fail) for a in scope_alerts):
            report["alerts"].append(fail)
            critical.append(fail)
    ledger["isins"] = {s: v for s, v in {**(ledger.get("isins") or {}),        # LN-T5: to follow a rename by ISIN
                                         **{x: h["isin"] for x, h in broker_holdings.items() if h.get("isin")}}.items()
                       if s in (ledger.get("positions") or {})}
    for sym, w in list((ledger.get("ca_pending") or {}).items()):     # LN-T4: credited, or overdue
        bq = int((book_held.get(sym) or {}).get("quantity") or 0)
        waited = int(((view.dates > pd.Timestamp(w["ex_date"])) & (view.dates <= session)).sum())
        if bq >= int((ledger.get("positions") or {}).get(sym, 0)) or sym not in (ledger.get("positions") or {}):
            ledger["ca_pending"].pop(sym)
        elif waited >= CA_CREDIT_SESSIONS:
            report["alerts"].append(f"{sym}: split/bonus shares still not credited {waited} sessions after the "
                                    f"ex-date {w['ex_date']}: check Kite and Console")
    scope["holdings"], scope["cash"] = holdings, cash
    outside = sorted(set(broker_holdings) - set(ledger.get("positions") or {}))
    if outside:
        report["notes"].append(f"{len(outside)} holding(s) outside the book, left alone: {', '.join(outside[:10])}")
    positions_now = ledger.get("positions") or {}
    shared = sorted(s for s in positions_now if personal.get(s, 0) > 0)
    if shared:
        report["notes"].append(f"{len(shared)} of the book's stock(s) also held by you, kept apart: "
                               + ", ".join(f"{s} (book {positions_now[s]}, yours {personal[s]})" for s in shared[:10]))
    # HOLD1: yours of each stock tonight, for tomorrow.  A stock the book holds or has orders in keeps the
    # tracked figure, so a fill the book has not read is never counted as yours; any other stock is all yours.
    raw_qty = {s: int(h.get("quantity") or 0) for s, h in broker_holdings.items()}
    if tracked:
        followed = set(positions_now) | waiting | {str(o.get("symbol")) for o in placed_doc.get("orders", [])}
        mine = {**{s: q for s, q in raw_qty.items() if s not in followed},
                **{s: int(personal.get(s, 0)) for s in followed}}
    else:
        mine = {s: q - int(positions_now.get(s, 0)) for s, q in raw_qty.items()}
    ledger["personal"] = {s: q for s, q in sorted(mine.items()) if q > 0}
    ledger.pop("personal_check", None)
    closes = close_ff.iloc[-1]
    marked = mark_book(holdings, float(ledger["cash"]), closes)
    closed_today = sum(1 for f in report["fills"] + report["external"] if f["side"] == "SELL" and f["status"] == "FILLED")
    prior, prior_flows = raw_equity[raw_equity.index < session], flows[flows.index < session]
    div_flow = -float(dividend_income)        # LN-T4: paid to the bank account, booked as income withdrawn
    if div_flow:
        prior_flows = pd.concat([prior_flows, pd.Series([div_flow], index=pd.DatetimeIndex([session]))])
    history = flow_adjusted(pd.concat([prior, pd.Series([marked["equity"]], index=pd.DatetimeIndex([session]))]),
                            prior_flows)                  # today's equity before any ladder flow
    today_flow = 0.0
    ahead: Dict[str, str] = {}                           # written with the ledger, in one transaction (LN-T10)
    if record:                                            # LX1 (U51): Zerodha's charges for today's fills
        charges = broker_charges(kite, order_book, report["fills"] + report["external"])
        if charges:
            ahead[LIVE_CHARGES_LOG_PREFIX + tonight] = json.dumps(charges, default=str)
    if record and not dry_run and session.date() >= dep.paper_start_date:
        from nse_engine import capital_ladder as cl
        since, marker, replaced = cl.config_since(state.get(cl.LIVE_CONFIG_KEY), dep.engine.config_hash(),
                                                  history.index[0].date().isoformat(), session.date().isoformat())
        if marker:
            ahead[cl.LIVE_CONFIG_KEY] = marker
        if replaced:
            report["notes"].append(f"configuration {replaced[:8]} -> {dep.engine.config_hash()[:8]} from {since}: "
                                   "the live G4 window restarts here (V5)")
        decision, gate, lstate = _ladder_step(ex, data, view, dep, ledger, state, book, session, history, marked,
                                              since, requested_capital, label, strict=strict, keep=ahead)
        ahead[cl.STATE_KEY] = lstate.dump()
        report["ladder"] = decision.line()
        report["alerts"].extend(decision.alerts)
        critical.extend(decision.critical)
        mc_alert = _mc_rule_d(state, history, ahead, report)
        if mc_alert:
            critical.append(mc_alert)
        try:                                              # MON1 (plan 5bu): monthly universe rank IC
            from nse_engine import live_monitor as lm

            ics = json.loads(state.get(lm.IC_STATE_KEY) or "{}")
            new = lm.score_due_ics(data, cfg, history.index[0], ics)
            if new:
                ics.update(new)
                ahead[lm.IC_STATE_KEY] = json.dumps(ics)
                report["notes"].append(lm.ic_summary(ics)["line"])
        except Exception as exc:                          # noqa: BLE001 - a monitor never stops a session
            report["alerts"].append(f"rank IC (MON1) not scored tonight: {exc}")
        if gate is not None:
            from nse_engine import paper_gate as pg
            report["gate"] = (pg.one_line(gate) + " (vs live's order rules; vs the model, for information: "
                              + f"{gate.get('model_reference') or 'n/a'})")
            ahead[pg.STATE_KEY] = pg.summary_json(gate, updated_at=datetime.now(timezone.utc).isoformat(),
                                                  config_hash=dep.engine.config_hash(),
                                                  model_reference=gate.get("model_reference"),
                                                  gap_band=gate.get("gap_band"))
        if decision.flow:
            today_flow = float(decision.flow)
            ledger["capital"] = float(decision.capital)
            ledger["cash"] = float(ledger["cash"]) + today_flow
            holdings, cash, _ = scoped_book(ledger, book_held, broker_cash, factors, bought_today)
            scope["holdings"], scope["cash"] = holdings, cash
            marked = mark_book(holdings, float(ledger["cash"]), closes)
    all_flows = pd.concat([prior_flows[prior_flows.index < session],
                           pd.Series([today_flow + div_flow], index=pd.DatetimeIndex([session]))])
    history = flow_adjusted(pd.concat([prior, pd.Series([marked["equity"]], index=pd.DatetimeIndex([session]))]),
                            all_flows)                    # in tonight's capital base, flows removed
    snap = snapshot_row(session, marked, history, float(ledger["capital"]), closed_today)
    if today_flow or div_flow:
        js = json.loads(snap["snapshot_json"]); js["flow"] = today_flow + div_flow
        if div_flow:
            js["dividends"] = -div_flow
        snap["snapshot_json"] = json.dumps(js, default=str)
    report["snapshot"], report["ledger"] = snap, ledger
    if record:
        if not state.get("epoch"):                       # the book begins at this session
            start = (session.tz_localize("Asia/Kolkata")).tz_convert("UTC").isoformat()
            book.sync_state({"epoch": start, "book_start": start, "book_owner": "live_engine",
                             "initial_capital": ledger["capital"]})
        _book_write(book.sync_fills(report["fills"] + report["external"] + report.get("events", [])), "fills", strict)
        _book_write(book.sync_snapshot(snap), "snapshot", strict)
        _book_write(book.sync_state({LIVE_LEDGER_KEY: json.dumps(ledger), **ahead}), "ledger and ladder state", strict)

    # 4-5. plan and execute
    plan = None
    if session.date() < dep.paper_start_date:
        report["notes"].append(f"session {session.date()} is before the deployment's start {dep.paper_start_date}: no plan")
    else:
        plan = ex.plan(as_of=session, data=data)
        if unwind_sessions:                              # FA3: sell out; the engine's stops stay on the rest
            plan.orders, unpriced = unwind_orders(holdings, closes, unwind_sessions)
            report["unwound"] = not holdings
            report["notes"].append(
                f"DISCONNECTING: selling {len(plan.orders)} position(s), "
                f"{'all at the next open' if unwind_sessions <= 1 else f'1/{unwind_sessions} of each'}"
                if holdings else "DISCONNECTED: the account holds none of the book's positions; Centurion "
                                 "stops trading it")
            if unpriced:
                report["alerts"].append("disconnect: no price, not sold tonight: " + ", ".join(unpriced))
        from kite_connect.trading.nse_engine_executor import ORDER_LIMIT_BAND_BPS, PlannedOrder, _tick

        carry: Dict[str, int] = {}                       # LN-T14: last night's sells that did not (fully) fill
        for f in report["fills"]:
            if str(f.get("side")).upper() == "SELL" and int(f.get("requested_qty") or 0) > int(f.get("quantity") or 0):
                carry[str(f["symbol"])] = carry.get(str(f["symbol"]), 0) + int(f["requested_qty"]) - int(f["quantity"])
        weights = getattr(getattr(plan, "target", None), "weights", None) or {}
        equity_now = float(getattr(plan, "equity", 0.0) or 0.0)
        for sym, residual in sorted(carry.items()):
            held, px = int((holdings.get(sym) or {}).get("quantity") or 0), float(closes.get(sym, 0.0) or 0.0)
            if sym in {o.symbol for o in plan.orders} or held <= 0 or px <= 0:
                continue                                  # tonight's plan decides it, or nothing is left
            keep = int(math.floor(float(weights.get(sym, 0.0)) * equity_now / px + 1e-6)) if equity_now > 0 else 0
            q = min(residual, held - keep)
            if q > 0:
                plan.orders.insert(0, PlannedOrder(sym, "SELL", q, px, _tick(px * (1 - ORDER_LIMIT_BAND_BPS / 1e4), "down"),
                                                   "exit:carry", held, held - q))
                report["notes"].append(f"{sym}: {q} share(s) of last night's sell did not fill, sent again")
        mergers = upcoming_mergers(cfg.data.store_dir, holdings, session)
        if mergers:                                       # LN-T5: exit before the stock stops trading

            report["alerts"].append("merger/delisting announced, selling the position: "
                                    + "; ".join(f"{s} ({w})" for s, w in sorted(mergers.items())))
            selling = {o.symbol for o in plan.orders if o.side == "SELL"}
            plan.orders = [o for o in plan.orders if not (o.side == "BUY" and o.symbol in mergers)]
            for sym in sorted(set(mergers) - selling):
                px, q = float(closes.get(sym, 0.0) or 0.0), int(holdings[sym]["quantity"])
                if px > 0 and q > 0:
                    plan.orders.insert(0, PlannedOrder(sym, "SELL", q, px, _tick(px * (1 - ORDER_LIMIT_BAND_BPS / 1e4),
                                                                                "down"), "exit:merger", q, 0))
        ex_next = upcoming_share_actions(cfg.data.store_dir, {o.symbol for o in plan.orders}, session)
        if ex_next:                                      # LN-T4: tonight's prices and quantities are stale tomorrow
            report["notes"].append("held back, ex-date at the next open: "
                                   + "; ".join(f"{s} ({w})" for s, w in sorted(ex_next.items())))
            plan.orders = [o for o in plan.orders if o.symbol not in ex_next]
        gap_syms = {g.split(" ")[0] for g in gaps}
        if gap_syms:
            plan.orders = [o for o in plan.orders if not (o.side == "BUY" and o.symbol in gap_syms)]
        for o in plan.orders:                            # LN-T4: sell only what the broker can deliver
            if o.side == "SELL" and o.symbol in (ledger.get("ca_pending") or {}):
                sellable = int((book_held.get(o.symbol) or {}).get("quantity") or 0)   # the book's, not yours
                if o.quantity > sellable:
                    report["notes"].append(f"{o.symbol}: sell cut {o.quantity} -> {sellable} (split/bonus shares "
                                           "not yet credited)")
                    o.quantity = sellable
        plan.orders = [o for o in plan.orders if o.quantity > 0]
        if block_buys and plan.buys:                    # LN-T6: exits only until the ledger balances
            report["notes"].append(f"buys held back: {', '.join(o.symbol for o in plan.buys)}")
            plan.orders = [o for o in plan.orders if o.side == "SELL"]
        report["plan"] = plan
        stale = any(s.get("reason") == "stale_data" for s in plan.skipped)
        if stale:
            report["alerts"].append("stale market data: no orders planned")
        if strict and not stale and plan.orders:         # LN-T10: what is about to be sent is saved first
            from kite_connect.trading.nse_engine_executor import EngineExecutor as _EE

            stops_planned = {x.symbol: x.trigger for x in plan.stop_instructions}
            intended = {"decision_date": session.date().isoformat(), "orders": [
                {"tag": _EE.order_tag(session, o.side, o.symbol), "symbol": o.symbol, "side": o.side,
                 "quantity": int(o.quantity), "reason": getattr(o, "reason", None), "ref_price": float(o.ref_price),
                 "limit_price": float(getattr(o, "limit_price", 0.0) or 0.0),
                 "stop_price": stops_planned.get(o.symbol) if o.side == "BUY" else None, "status": "INTENDED"}
                for o in plan.orders]}
            _book_write(book.sync_state({LIVE_ORDERS_KEY: json.dumps(intended),
                                         LIVE_ORDERS_LOG_PREFIX + session.date().isoformat(): json.dumps(intended),
                                         LIVE_ORDERS_PENDING_KEY: json.dumps(pending if book_unknown else [])}),
                        "intended orders (nothing sent)", strict)
        report["results"] = ex.dry_run_live(plan) if dry_run else ([] if stale else ex.execute(plan))
    preflight = [r["error"] for r in report["results"] if r.get("type") == "preflight"]
    if preflight:                                        # LN-T12: Kite would not accept everything
        report["alerts"].append("preflight: " + "; ".join(preflight))
    orders = [r for r in report["results"] if r.get("type") not in ("gtt_reconcile", "preflight")]
    series = sorted({r["series_note"] for r in orders if r.get("series_note")})
    if series:
        report["notes"].append("; ".join(series))
    clamps = [r["limit_note"] for r in orders if r.get("limit_note")]
    if clamps:                                           # LN-T14: limits set by the circuit or a fallback
        report["notes"].append("; ".join(clamps))
    refused = [r for r in orders if not r.get("success") and r.get("status") != "DUPLICATE"]
    if refused:
        report["alerts"].append("orders refused: " + "; ".join(
            f"{r.get('side')} {r.get('symbol')}: {r.get('error') or r.get('status')}" for r in refused))
    gtt = [r for r in report["results"] if r.get("type") == "gtt_reconcile"]
    if gtt and not gtt[0].get("success"):
        report["alerts"].append(f"GTT stop reconciliation errors: {(gtt[0].get('report') or {}).get('errors')}")
    off_grid = sorted({str(r["symbol"]) for r in orders if r.get("tick_fallback")}
                      | set((gtt[0].get("report") or {}).get("tick_fallback") or [] if gtt else []))
    if off_grid:                                         # LN-T1: priced on the coarser slab's tick
        report["alerts"].append("Kite's instrument list lacked a tick, priced on the coarser NSE slab: "
                                + ", ".join(off_grid))
    breached = (gtt[0].get("report") or {}).get("breached") if gtt else None
    if breached:                                         # no GTT placed; the book's stop exits it next session
        report["alerts"].append("stop already above the price, no GTT placed: "
                                + ", ".join(f"{b['symbol']} {b['trigger']:,.2f}" for b in breached))
    if plan is not None and plan.drawdown_changed:
        report["alerts"].append(f"DRAWDOWN RULE now {plan.drawdown_state.upper()} at {plan.drawdown_pct:.1f}% below the peak")

    # 6. record the session and today's orders for tomorrow
    if record:
        values = {LIVE_LAST_SESSION_KEY: session.date().isoformat()}
        if not dry_run:
            values[LIVE_ORDERS_PENDING_KEY] = json.dumps(pending if book_unknown else [])
        if plan is not None and not dry_run:
            refs = {o.symbol: o.ref_price for o in plan.orders}
            planned = {s.symbol: s.trigger for s in plan.stop_instructions}
            doc, log = orders_records(session.date().isoformat(), orders, refs, planned)
            values[LIVE_ORDERS_KEY] = json.dumps(doc)
            values[LIVE_ORDERS_LOG_PREFIX + session.date().isoformat()] = json.dumps(log)   # LX1: replaces the intended
            # tonight's stops become the book's last stops (LS1), kept if a GTT is later missing,
            # with tonight's close as their basis for later corporate-action adjustments
            held = {s: v for s, v in planned.items() if s in (ledger.get("positions") or {})}
            ledger["stops"] = {**(ledger.get("stops") or {}), **held}
            basis = dict(ledger.get("stop_basis") or {})
            for s in held:
                c = closes.get(s)
                if c is not None and pd.notna(c) and float(c) > 0:
                    basis[s] = [session.date().isoformat(), float(c)]
                else:
                    basis.pop(s, None)
            ledger["stop_basis"] = basis
            values[LIVE_LEDGER_KEY] = json.dumps(ledger)
        _book_write(book.sync_state(values), "the session's orders and ledger (orders were sent)", strict)
        _book_write(book.sync_session(_session_row(report, plan, marked, snap, orders)), "session record", strict)
    if once_per_session and dry_run:                     # the marker and the log only; a dry run records no book
        from nse_engine.capital_ladder import DRY_RUNS_KEY
        log = [r for r in json.loads(state.get(DRY_RUNS_KEY) or "[]") if r.get("session") != session.date().isoformat()]
        log.append({"session": session.date().isoformat(), "orders": len(orders), "alerts": len(report["alerts"]),
                    "clean": not report["alerts"]})
        book.sync_state({LIVE_DRY_LAST_SESSION_KEY: session.date().isoformat(), DRY_RUNS_KEY: json.dumps(log[-30:])})
    if shift_path.exists():
        shift_path.unlink()
    if email:
        from services.notifications.alerts import CRITICAL, WARNING, alert

        if critical:                                      # AL3: one email for what needs the owner today
            alert(CRITICAL, f"live_risk:{label or 'own'}",
                  f"Centurion live{f' [{label}]' if label else ''}: {len(critical)} item(s) need your check today",
                  critical, book=label or None)
        if missed_buys:                                   # AL4: buys that did not fill
            alert(WARNING, f"live_buys:{label or 'own'}",
                  f"Centurion live{f' [{label}]' if label else ''}: {len(missed_buys)} buy(s) not filled", missed_buys,
                  book=label or None)
        try:                                              # the email goes out even if its funds line cannot be built
            report["funds"] = funds_line(orders, float(snap["equity"]), float(snap["cash"]), broker_cash,
                                         _traded_since_start(book))
        except Exception as exc:                         # noqa: BLE001 - reporting only
            logger.warning("live email's funds line not built: %s", exc)
        report["bought_at"] = _bought_at(book, [f["symbol"] for f in report["fills"] + report["external"]
                                                if str(f.get("side")).upper() == "SELL"], report["session"])
        _email(report, dep, snap, float(ledger["capital"]), getattr(book, "schema", None) or live_schema(), label)
    logger.info("LIVE session %s (%s): %d fills, %d external, %d orders %s, %d alert(s) (detail in the email)",
                report["session"], report["mode"], len(report["fills"]), len(report["external"]), len(orders),
                "built" if dry_run else "sent", len(report["alerts"]))
    return report


def record_sell_path(kite, book, ddpi_confirmed_on: str, amo_order_id: str, gtt_id) -> dict:
    """Verify the supervised sell test against Kite and keep it in the book (tracker LN-T2).

    The test, run once by hand: DDPI confirmed in Console, then two shares of
    a cheap liquid name outside the book sold by an AMO SELL (CNC) and by a
    single-leg SELL GTT with its trigger near the price.  Kite is read for
    both, so the record holds what the broker says, not what was typed.
    """
    from nse_engine.capital_ladder import SELL_PATH_KEY

    amo = (kite.order_history(amo_order_id) or [{}])[-1]
    g = kite.get_gtt(gtt_id) or {}
    result = (((g.get("orders") or [{}])[0].get("result") or {}).get("order_result") or {})
    gtt_order_id = result.get("order_id")
    gtt_order = (kite.order_history(gtt_order_id) or [{}])[-1] if gtt_order_id else {}
    rec = {"ddpi_confirmed_on": str(ddpi_confirmed_on)[:10], "user_id": (kite.profile() or {}).get("user_id"),
           "amo_order_id": str(amo_order_id), "amo_side": str(amo.get("transaction_type") or "").upper(),
           "amo_product": amo.get("product"), "amo_status": str(amo.get("status") or "").upper(),
           "amo_status_message": amo.get("status_message"), "gtt_id": str(gtt_id),
           "gtt_status": str(g.get("status") or "").lower(), "gtt_order_id": gtt_order_id,
           "gtt_order_status": str(gtt_order.get("status") or "").upper(),
           "gtt_rejection": result.get("rejection_reason"), "verified_at": datetime.now(timezone.utc).isoformat()}
    book.sync_state({SELL_PATH_KEY: json.dumps(rec)})
    return rec


def _book_read(book, name: str, strict: bool):
    """``book.<name>()``; with ``strict``, a store error raises instead of reading as empty (LN-T10)."""
    import inspect

    fn = getattr(book, name)
    return fn(strict=True) if strict and "strict" in inspect.signature(fn).parameters else fn()


def _book_write(ok, what: str, strict: bool) -> None:
    """A real session refuses to go on when its book could not be saved (LN-T10)."""
    if strict and ok is False:
        raise RuntimeError(f"live book write failed: {what}; nothing more is sent, the backup run retries")


def _mc_rule_d(state: Dict[str, str], history: pd.Series, ahead: Dict[str, str], report: dict) -> Optional[str]:
    """Rule D (tracker OF1): 60 consecutive sessions below the MC1 5th percentile steps the live book down to paper.

    On the first trip it latches ``MC_STEP_DOWN_KEY`` and turns the kill switch on, so new buys are refused on every
    order path while exits and stop GTTs still go; it returns the critical alert.  Only the owner clears it
    (``live_session --clear-mc-step-down``, then the kill switch off).  Never raises: the book still runs."""
    from nse_engine import capital_ladder as cl
    from nse_engine import mc_bands

    try:
        res = cl.mc_breach_streak(history, mc_bands.load(), "deployed")
    except Exception as exc:                              # noqa: BLE001 - reported, the ladder still guards
        report["notes"].append(f"rule D (MC floor) unavailable: {exc}")
        return None
    report["notes"].append(cl.mc_line(res))
    if not res["tripped"] or state.get(cl.MC_STEP_DOWN_KEY):
        return None
    detail = cl.mc_line(res)
    ahead[cl.MC_STEP_DOWN_KEY] = json.dumps({"session": report["session"], "streak": res["streak"], "detail": detail})
    msg = (f"RULE D STEP DOWN TO PAPER: {detail}. The kill switch is on: new buys refused, exits and stops still go. "
           "Only you clear it (live_session --clear-mc-step-down, then the kill switch off).")
    try:
        from kite_connect.trading import kill_switch
        kill_switch.set_switch(True, f"rule D: {detail}", by="rule D (capital ladder)")
    except Exception as exc:                              # noqa: BLE001 - the alert says to do it by hand
        msg += f" The kill switch could NOT be set ({exc}): turn it on by hand now."
    report["alerts"].append(msg)
    return msg


def _equity_and_flows(snaps: Optional[pd.DataFrame]) -> Tuple[pd.Series, pd.Series]:
    """Snapshot equity and the ladder's flows (``snapshot_json.flow``) by date."""
    eq = _series(snaps, "equity")
    flows = pd.Series(0.0, index=eq.index)
    if snaps is not None and not snaps.empty and "snapshot_json" in snaps.columns:
        for d, raw in zip(pd.to_datetime(snaps["date"].astype(str).str[:10]), snaps["snapshot_json"]):
            try:
                f = float(json.loads(raw or "{}").get("flow") or 0.0)
            except (TypeError, ValueError):
                f = 0.0
            if f and d in flows.index:
                flows.loc[d] = f
    return eq, flows


def _dry_run_sessions(dry_log: List[dict], tonight=None) -> List[str]:
    """DRY5: the scheduled sessions whose dry runs go-live reads, the five before the session the next live run
    decides: ``tonight`` when given, else the last completed one, or the one after it once its dry run is logged.
    The session and the web page share it, so the page cannot call ready what the session would refuse."""
    from datetime import timedelta

    from nse_engine import capital_ladder as cl
    from services.execution.carver_pipeline import last_completed_nse_session

    day = tonight
    if day is None:
        day = last_completed_nse_session()
        if any(r.get("session") == day.isoformat() for r in dry_log):
            day += timedelta(days=1)
    return cl.last_sessions(day)


def go_live_status(book=None, paper_book=None, trial_gates: Optional[Dict[str, dict]] = None) -> Dict[str, Any]:
    """What stands between the book and its first real session, and where it stands on the ladder once live.  Read
    only, for the web page: the same checks the first real session runs (``capital_ladder.readiness``), so the page
    cannot call a book ready that the session would refuse.  The sell path is checked against the Kite user it was
    recorded for: the session checks it against whoever is logged in.  The capital check appears only where
    ``CENTURION_LIVE_CAPITAL`` is set; on the web server it may not be, and the check still runs at the session."""
    from nse_engine import capital_ladder as cl
    from nse_engine.deployment import load_deployment

    dep = load_deployment()
    book = book if book is not None else live_book()
    state = book.read_state()
    try:
        own_gate = json.loads(_paper_state(paper_book).get("paper_gate") or "null")
    except ValueError:
        own_gate = None
    gates = trial_gates if trial_gates is not None else _trial_gates(dep)
    gate, source = cl.go_live_evidence(own_gate, dep.engine.config_hash(), gates)
    record = json.loads(state.get(cl.SELL_PATH_KEY) or "null")
    sell_path = cl.sell_path_check(record, (record or {}).get("user_id"))
    capital = os.environ.get(ENV_LIVE_CAPITAL)
    dry_log = json.loads(state.get(cl.DRY_RUNS_KEY) or "[]")
    checks = cl.readiness(gate, dry_log, source=source, sell_path=sell_path,
                          capital=float(capital) if capital else None, sessions=_dry_run_sessions(dry_log))
    ladder = None
    if state.get(cl.STATE_KEY):
        lstate = cl.LadderState.load(state[cl.STATE_KEY], 0.0, "")
        ladder = {"rung": lstate.rung + 1, "rungs": len(cl.RUNGS), "capital": lstate.capital,
                  "sessions": lstate.sessions, "sessions_needed": cl.sessions_needed(lstate.rung),
                  "since": lstate.since}
    return {"ready": all(ok for _, ok, _ in checks), "live": bool(state.get(LIVE_LEDGER_KEY)), "ladder": ladder,
            "canary_capital": cl.RUNGS[0], "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
            "coverage": _control_coverage(paper_book), "monitors": _monitors(state)}


def _monitors(state: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """MON1 (plan 5bu) as the last live session left them in the live book's state: the gap band and the monthly
    rank IC.  None before the first live session; a field is None until that monitor has a reading."""
    from nse_engine import live_monitor as lm
    from nse_engine import paper_gate as pg

    if not state.get(LIVE_LEDGER_KEY):
        return None
    try:
        band = (json.loads(state.get(pg.STATE_KEY) or "null") or {}).get("gap_band")
    except ValueError:
        band = None
    try:
        ics = json.loads(state.get(lm.IC_STATE_KEY) or "{}")
    except ValueError:
        ics = {}
    gap = ({k: band.get(k) for k in ("status", "line", "hold", "checkpoint", "sessions")} if isinstance(band, dict)
           else None)
    ic = {k: v for k, v in lm.ic_summary(ics).items() if k in ("months", "mean", "t", "verdict", "line")} if ics else None
    if ic is not None:
        ic = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in ic.items()}
    return {"gap_band": gap, "rank_ic": ic}


def _trial_gates(dep) -> Dict[str, dict]:
    """Stored G4 reports of the trial books that paper-trade the deployed configuration (tracker V5)."""
    try:
        from database.connection import get_db_manager
        from database.paper_cloud import PaperCloudSync
        from nse_engine import forward_gate as fg
        from nse_engine.books import discover_books

        mgr, out = get_db_manager(), {}
        for b in discover_books():
            if b.is_deployed or b.config_hash != dep.engine.config_hash():
                continue
            gate = fg.stored_gate(PaperCloudSync(mgr, schema=b.schema).read_state())
            if gate:
                out[b.name] = gate
        return out
    except Exception as exc:                              # noqa: BLE001 - go-live then reads the deployed book only
        logger.warning("trial books unavailable: %s", exc)
        return {}


def _deployed_paper_book():
    from database.connection import get_db_manager
    from database.paper_cloud import PaperCloudSync
    return PaperCloudSync(get_db_manager(), schema=None)


def _paper_state(paper_book=None) -> Dict[str, str]:
    """State of the deployed paper book (default schema): its G4 report."""
    try:
        return (paper_book if paper_book is not None else _deployed_paper_book()).read_state()
    except Exception as exc:                              # noqa: BLE001
        logger.warning("paper book state unavailable: %s", exc)
        return {}


def _control_coverage(paper_book=None) -> Optional[List[Dict[str, Any]]]:
    """Which controls the deployed paper book's record has run, or None when no record can be read: an unread
    record must not read as every control at 0."""
    from nse_engine.capital_ladder import control_coverage

    try:
        book = paper_book if paper_book is not None else _deployed_paper_book()
        positions, sessions = book.read_positions(), book.read_sessions()
    except Exception as exc:                              # noqa: BLE001 - the page then says nothing
        logger.warning("paper record unavailable: %s", exc)
        return None
    if "exit_reason" not in positions or "drawdown_state" not in sessions:
        return None
    return control_coverage(positions["exit_reason"], sessions["drawdown_state"])


def _ladder_step(ex, data, view, dep, ledger: dict, state: Dict[str, str], book, session, history: pd.Series,
                 marked: dict, since: Optional[str] = None, requested: Optional[float] = None, label: str = "",
                 strict: bool = False, keep: Optional[Dict[str, str]] = None):
    """G4 on the live book, then tonight's capital-ladder decision (``nse_engine.capital_ladder``).

    G4 compares the sessions since ``since`` (the first on the current
    configuration, ``capital_ladder.config_since``) with a backtest of that
    configuration that fills as live's orders do (``fill_rule="live"``,
    tracker LN-T21; G4ref, the owner's call of 10 Oct 2026, before the first
    live session) and funds as live does (``funding="live"``, LN-T11: a sale
    funds the next session's buys, never the same open's; SCT1, U45); the
    model's fills at the open are scored beside it, for information only
    (``gate["model_reference"]``).  Drawdown and the kill criteria still read
    the whole book.  ``keep``, when given, takes the reference's records for
    sessions not kept yet (``reference_log``), saved with the ledger.
    """
    from nse_engine import capital_ladder as cl
    from nse_engine import paper_gate as pg
    from nse_engine.engine import run_backtest

    gate, ramp = None, None
    lstate = cl.LadderState.load(state.get(cl.STATE_KEY), float(ledger["capital"]), session.date().isoformat())
    window = history[history.index >= pd.Timestamp(since)] if since else history
    if len(window) >= 3:
        try:
            cfg = dep.reference_config().replace(start=window.index[0].date().isoformat(),
                                                 end=session.date().isoformat(),
                                                 initial_capital=float(ledger["capital"]))
            fills, sessions = _book_read(book, "read_fills", strict), _book_read(book, "read_sessions", strict)
            ref = run_backtest(data, cfg, record=False, tag="live-reference", fill_rule="live", funding="live")
            if keep is not None:                          # LX1 (U51): what live is judged against, as it was
                try:
                    keep.update(reference_log(ref, state, dep.engine.config_hash(), float(ledger["capital"])))
                except Exception as exc:                  # noqa: BLE001 - a record never changes the ladder
                    logger.warning("live reference not kept tonight: %s", exc)
            gate = pg.evaluate(window, ref.returns, fills=fills, reference_trades=ref.trades, sessions=sessions)
            model = run_backtest(data, cfg, record=False, tag="live-reference")
            gate["model_reference"] = pg.one_line(pg.evaluate(window, model.returns, fills=fills,
                                                              reference_trades=model.trades, sessions=sessions))
            ramp = cl.ramp_checks(window[window.index >= pd.Timestamp(lstate.since)], ref.returns, fills, ref.trades)
            from nse_engine import live_monitor as lm      # MON1 (plan 5bu): the cumulative gap band

            both = pd.concat({"live": pg._dated(window).pct_change(), "ref": pg._dated(ref.returns)},
                             axis=1, join="inner").dropna()
            ramp["gap_band"] = lm.gap_band(both["live"] - both["ref"], lm.load_sigma(), os.environ.get(lm.ACK_ENV))
            gate["gap_band"] = ramp["gap_band"]           # kept with the live G4 summary, for the web page
        except Exception as exc:                          # noqa: BLE001 - the ladder then holds
            logger.warning("live G4 unavailable: %s", exc)
    dd, _ = ex.drawdown_decision(session, marked["equity"])
    nifty = view.index_close["NIFTY50"] if "NIFTY50" in view.index_close.columns else pd.Series(dtype="float64")
    nifty = nifty[(nifty.index >= history.index[0]) & (nifty.index <= session)] if len(history) else nifty
    sessions = _book_read(book, "read_sessions", strict)
    mults = (pd.to_numeric(sessions.sort_values("session_date")["shift_multiplier"], errors="coerce").fillna(1.0).tolist()
             if sessions is not None and not sessions.empty and "shift_multiplier" in sessions.columns else [])
    req = requested if requested is not None else os.environ.get(ENV_LIVE_CAPITAL)
    decision = cl.evaluate(lstate, session.date().isoformat(), gate=gate,
                           drawdown_state=getattr(dd, "state", "normal") if dd is not None else "normal",
                           book_dd=cl.current_drawdown(history), nifty_dd=cl.current_drawdown(nifty),
                           shift_multipliers=mults, requested_capital=float(req) if req else None,
                           backtest_maxdd=cl.backtest_maxdd_for(dep.engine.config_hash()),
                           capital_setting=f"{label}'s capital on Fly Kite" if label else ENV_LIVE_CAPITAL,
                           ramp=ramp)
    return decision, gate, lstate                     # saved by the caller with the ledger (LN-T10)


def _session_row(report: dict, plan, marked: dict, snap: dict, orders: List[dict]) -> dict:
    filled = [f for f in report["fills"] if f["status"] == "FILLED"]
    missed = [f for f in report["fills"] if f["status"] != "FILLED"]
    verb = "would place" if report["mode"] == "live dry run" else "placed"
    outcome = (f"{len(filled)} filled at the open, {len(missed)} not filled; {verb} {len(orders)} order(s)"
               if plan is not None else "no plan")
    return {"session_date": report["session"], "ran_at": datetime.now(timezone.utc).isoformat(),
            "equity": snap["equity"], "cash": marked["cash"], "open_positions": snap["open_positions"],
            "rebalance_day": bool(plan is not None and "rebalance_day" in (plan.notes or [])),
            "planned_buys": len(plan.buys) if plan is not None else 0,
            "planned_sells": len(plan.sells) if plan is not None else 0,
            "queued": len(orders), "filled": len(filled), "cancelled": len(missed),
            "stops_triggered": len(report["external"]),
            "stops_armed": len(plan.stop_instructions) if plan is not None else 0,
            "skipped": len(plan.skipped) if plan is not None else 0,
            "shift_multiplier": float(plan.shift_multiplier) if plan is not None else 1.0,
            "outcome": f"[{report['mode']}] {outcome}"[:200],
            "notes": "; ".join(report["notes"] + report["alerts"]),   # in full: a 500 cut hid alerts (RER1)
            "drawdown_state": str(getattr(plan, "drawdown_state", "normal") or "normal") if plan is not None else "normal",
            "drawdown_pct": float(getattr(plan, "drawdown_pct", 0.0) or 0.0) if plan is not None else 0.0}


def funds_line(orders: List[dict], equity: float, cash: float, broker_cash: Optional[float],
               traded: Optional[float]) -> str:
    """The live email's funds, merged into its capital line (owner's ask 28 Dec 2026; U50).

    Tonight's orders Kite accepted (a dry run: would accept), at their limits; the value filled since go-live;
    what the book uses and has left once tonight's orders fill (utilised + available = equity); and Zerodha's
    cash (the book is a ledger, not the whole account) split into the book's cash and yours beyond it, free for
    your own trades, which you fund on top of the book's (U56, 29 Dec 2026), or the book's shortfall.  Kite's
    live balance and the book's cash both count today's fills, and an AMO blocks no funds until it fills, so
    your buys up to "yours" leave the book's orders their cash.  ``traded`` or ``broker_cash`` None leaves its
    part out."""
    sent = [r for r in orders if r.get("success")]

    def value(side: str) -> float:
        return math.fsum(float(r.get("quantity") or 0) * float(r.get("limit_price") or 0.0)
                         for r in sent if str(r.get("side")).upper() == side)

    buy, sell = value("BUY"), value("SELL")
    available = cash - buy + sell
    parts = [f"tonight's orders buy {buy:,.0f} / sell {sell:,.0f}"]
    if traded is not None:
        parts.append(f"traded since go-live {traded:,.0f}")
    parts += [f"funds utilised {equity - available:,.0f}", f"available {available:,.0f}"]
    if broker_cash is not None:
        yours = broker_cash - cash
        split = (f"yours {max(yours, 0.0):,.0f}" if yours >= -1.0 else f"shortfall {-yours:,.0f}")   # alert's Rs 1
        parts.append(f"Zerodha cash {broker_cash:,.0f} (book {cash:,.0f}, {split})")
    return " · ".join(parts)


def _traded_since_start(book) -> Optional[float]:
    """Buys and sells filled since the book's epoch, at their fill prices; None when the fills cannot be read."""
    try:
        f = book.read_fills(strict=True)
    except Exception as exc:                             # noqa: BLE001 - reporting only
        logger.warning("live fills unreadable for the email's funds line: %s", exc)
        return None
    if f is None or f.empty:
        return 0.0
    done = f[f["status"] == "FILLED"]
    return float((done["quantity"].astype(float) * done["fill_price"].astype(float)).abs().sum())


def _bought_at(book, symbols: List[str], session: str) -> Dict[str, float]:
    """``cost_basis`` of tonight's sells from the book's fills; empty when they cannot be read (reporting only)."""
    if not symbols:
        return {}
    try:
        return cost_basis(book.read_fills(strict=True), symbols, session)
    except Exception as exc:                             # noqa: BLE001 - reporting only
        logger.warning("live fills unreadable for the email's buy prices: %s", exc)
        return {}


def _when(value) -> str:
    """An order's time for the live email, in IST ("30 Dec 22:38"); blank when unknown."""
    from kite_connect.trading.nse_engine_executor import kite_time

    iso = kite_time(value)
    return pd.Timestamp(iso).strftime("%d %b %H:%M") if iso else ""


def gtt_rows(results: List[dict]) -> List[dict]:
    """Tonight's stop GTT changes as rows of the live email's order table, one per GTT placed, modified or deleted
    (owner's ask 29 Dec 2026: the first night's 18 stops came as 18 emails; one email, as LEM1 did for orders)."""
    rec = next((r for r in results if r.get("type") == "gtt_reconcile"), {})
    rep, at = rec.get("report") or {}, _when(rec.get("placed_at"))
    return [{"symbol": g.get("symbol"), "side": "SELL", "quantity": g.get("quantity"), "limit": g.get("limit"),
             "stop": g.get("trigger"), "status": f"GTT {action.upper()}", "reason": "stop" if action != "deleted"
             else "no longer held", "order_id": f"GTT {g['trigger_id']}" if g.get("trigger_id") else "",
             "placed_at": at}
            for action in ("placed", "modified", "deleted") for g in rep.get(action) or []]


def _fill_status(f: dict) -> str:
    """A fill's status for the live email: filled or part-filled, and whose order it was when not the engine's."""
    note = str(f.get("note") or "")
    if note.startswith("partial"):
        return f"PARTIAL {f.get('quantity')} of {f.get('requested_qty')}"
    if f.get("source") == SOURCE_EXTERNAL:
        return "FILLED · stop GTT or manual" if note.startswith("not placed") else f"FILLED · {note[:60]}"
    return "FILLED · adopted after a missed session" if note.startswith("adopted") else "FILLED"


def email_order_rows(report: dict) -> Tuple[List[dict], List[dict]]:
    """(filled, not filled) rows of the live email (tracker LEM3, owner's ask 31 Dec 2026): each with its order ID,
    the price it was sent at (a buy's entry, a sell's exit), the time it was sent and its status, and a sell its
    P&L against the book's average buy price, before charges (in the costs column)."""
    info, bought = report.get("order_info") or {}, report.get("bought_at") or {}

    def sent(f: dict) -> dict:
        i = info.get(str(f.get("order_id") or "")) or {}
        return {"order_id": str(f.get("order_id") or ""), "limit": i.get("limit"), "placed_at": _when(i.get("placed_at"))}

    filled = []
    for f in report["fills"] + report["external"]:
        if f["status"] != "FILLED":
            continue
        basis = bought.get(f["symbol"]) if str(f["side"]).upper() == "SELL" else None
        px, qty = float(f["fill_price"]), int(f["quantity"])
        filled.append({"symbol": f["symbol"], "side": f["side"], "quantity": qty, "fill_price": px,
                       "costs": f["costs_inr"], **sent(f), "status": _fill_status(f), "bought_at": basis,
                       "pnl": (px - basis) * qty if basis else None,
                       "pnl_pct": (px / basis - 1.0) * 100.0 if basis else None})
    missed = [{"symbol": f["symbol"], "side": f["side"], "quantity": f.get("requested_qty"), **sent(f),
               "status": f["status"], "note": f["note"]} for f in report["fills"] if f["status"] != "FILLED"]
    return filled, missed


def _email(report: dict, dep, snap: dict, capital: float, schema: str, label: str = "") -> None:
    try:
        from services.notifications.manager import NotificationManager
        plan = report.get("plan")
        orders = [r for r in report["results"] if r.get("type") not in ("gtt_reconcile", "preflight")]
        stops = {s.symbol: s.trigger for s in plan.stop_instructions} if plan is not None else {}
        filled, missed = email_order_rows(report)
        sent = NotificationManager().email_engine_daily_report({
            "mode": report["mode"], "session": report["session"],
            "deployment": f"{dep.status} {dep.engine.config_hash()[:8]} · live book, schema {schema}, "
                          f"capital {capital:,.0f}" + (f" · {report['funds']}" if report.get("funds") else ""),
            "equity": snap["equity"], "initial_capital": capital, "cash": snap["cash"],
            "pnl": snap["cumulative_pnl"], "pnl_pct": snap["cumulative_pnl_pct"],
            "max_drawdown_pct": snap["max_drawdown_pct"], "open_positions": snap["open_positions"],
            "filled": filled, "cancelled": missed,
            # LN-T35: every order as Kite gets it: its limit, the stop planned with a BUY, and Kite's answer
            # (a dry run's preflight: WOULD_PLACE or WOULD_REJECT with the reason); LEM3: its order ID and time
            "stops": [], "queued": [{"symbol": r.get("symbol"), "side": r.get("side"), "quantity": r.get("quantity"),
                                     "limit": r.get("limit_price"),
                                     "stop": stops.get(r.get("symbol")) if str(r.get("side")).upper() == "BUY" else None,
                                     "status": f"{r.get('status')}: {r['error']}" if r.get("error") else r.get("status"),
                                     "reason": r.get("reason") or "", "order_id": str(r.get("order_id") or ""),
                                     "placed_at": _when(r.get("placed_at"))} for r in orders]
                                   + gtt_rows(report["results"]),
            "notes": list(report["notes"]), "alerts": list(report["alerts"]),
            "drawdown_rule": (f"{plan.drawdown_state} · {plan.drawdown_pct:.1f}% below the episode peak"
                              if plan is not None and dep.drawdown_rule is not None else None),
            "drawdown_state": getattr(plan, "drawdown_state", "normal") if plan is not None else "normal",
            "paper_gate": report.get("gate"),
            "ladder": report.get("ladder"),
            "book_label": label or None,
        })
    except Exception as exc:                             # noqa: BLE001 - reporting only
        logger.warning("Live daily email failed: %s", exc)
        return
    if not sent:      # the mailer returns False quietly when its settings are empty or the send fails (28 Dec 2026)
        logger.warning("Live daily email not sent: email unavailable (check the CENTURION_EMAIL_* secrets)")


def _login_accepted(kite) -> bool:
    """Does Kite still accept the stored login?  One issued before the app's API secret was
    regenerated, or logged out since, is refused (TokenException): the session then skips as it
    does without a login, rather than failing."""
    from kiteconnect.exceptions import TokenException

    try:
        kite.profile()
    except TokenException:
        return False
    return True


def _store_session(as_of=None) -> Optional[str]:
    """The session a run works on: the live store's latest, on or before ``as_of`` (UTC today by default)."""
    from nse_engine.data.store import latest_session
    from nse_engine.deployment import load_deployment

    return latest_session(load_deployment().live_config().data.store_dir,
                          as_of if as_of is not None else datetime.now(timezone.utc).date())


def _already_ran(book, dry_run: bool, session: Optional[str]) -> bool:
    """Does the book's once-per-session marker already hold ``session``?

    Checked before the Kite login: a backup run after the session must not test a token that was logged
    out (or flushed) since, and report a skipped session that in fact ran (13 Oct 2026, LN-T33).
    """
    marker = LIVE_DRY_LAST_SESSION_KEY if dry_run else LIVE_LAST_SESSION_KEY
    return session is not None and book.read_state().get(marker) == session


def _email_skip(message: str, label: str = "") -> None:
    """CRITICAL (tracker AL2): no live session today, so no exits or rebalances (GTT stops still hold)."""
    from services.notifications.alerts import CRITICAL, alert

    alert(CRITICAL, f"live_no_login:{label or 'own'}",
          f"Centurion live{f' [{label}]' if label else ''}: no valid Kite login today, session skipped", [message],
          book=label or None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run one live session of the NSE engine book (tracker L5)")
    ap.add_argument("--dry-run", action="store_true", help="build every order, send none")
    ap.add_argument("--capital", type=float, default=None,
                    help=f"the book's capital, needed on the first session (or {ENV_LIVE_CAPITAL})")
    ap.add_argument("--as-of", default=None, help="session date (default: the latest store session)")
    ap.add_argument("--no-email", action="store_true")
    ap.add_argument("--stored-token", action="store_true",
                    help="the scheduled run: today's token from the Kite login callback, calls through "
                         "CENTURION_KITE_PROXY (U23)")
    ap.add_argument("--account", default="",
                    help="a connected account's id (kite_connect.auth.accounts, FA2): its own book, Kite app, "
                         "capital and mode; needs --stored-token")
    ap.add_argument("--reconcile", nargs="+", metavar="SYM=QTY@PX",
                    help="set the ledger's SYM to QTY (what the broker holds), booking the difference at PX, "
                         "to clear a RECONCILE NEEDED alert (LN-T6); no Kite login needed")
    ap.add_argument("--record-sell-path", nargs=3, metavar=("DDPI_CONFIRMED_ON", "AMO_ORDER_ID", "GTT_ID"),
                    help="verify the supervised sell test against Kite and record it (go-live check, LN-T2)")
    ap.add_argument("--clear-mc-step-down", metavar="REASON",
                    help="clear rule D's step-down to paper (tracker OF1); turn the kill switch off separately")
    ap.add_argument("--restore-ledger", metavar="WRITTEN_AT",
                    help="put back a kept copy of the ledger, named by when it was written (its updated_at, or the "
                         "start of it naming one copy); the ledger it replaces is kept in turn (NTS1)")
    ap.add_argument("--rerun-session", metavar="DATE",
                    help="let the next run do the last live session (DATE) again, after a fix: it starts from the "
                         "stops and your shares that session started from (LS2) and rewrites its snapshot (HX1); "
                         "cancel that session's open orders in Kite first")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from kite_connect.trading.public_log import install_public_log_filter

    install_public_log_filter()                           # the executor's per-symbol lines: counts only on Actions
    notes: List[str] = []
    acct, book, dry_run, capital = None, None, args.dry_run, args.capital
    if args.account:
        from kite_connect.auth import accounts
        acct = accounts.get(args.account)
        if acct.is_primary or not args.stored_token:
            ap.error("--account names a connected account (your own is the default) and needs --stored-token")
        if acct.mode == "off":
            print(f"{acct.id}: Centurion does not manage this account (mode off)")
            return 0
        dry_run = dry_run or acct.mode == "dry_run"      # never above the master switch (--dry-run)
        lock = accounts.trading_lock(acct, "dry_run" if dry_run else "live")
        if lock:
            print(f"{acct.id}: session skipped: {lock}")
            return 0
        capital = capital if capital is not None else acct.capital
    if args.clear_mc_step_down:
        from nse_engine.capital_ladder import MC_STEP_DOWN_KEY
        if not args.clear_mc_step_down.strip():
            ap.error("--clear-mc-step-down needs a reason")
        cbook = live_book(acct.schema if acct else None)
        was = cbook.read_state().get(MC_STEP_DOWN_KEY)
        if not cbook.sync_state({MC_STEP_DOWN_KEY: ""}):     # a refused write only logs a warning (as RC1's reconcile)
            print("STEP-DOWN NOT CLEARED: the write was refused, so rule D still blocks new buys. "
                  "Run it again with CENTURION_DATABASE_URL set to the owner's (write) URL.", file=sys.stderr)
            return 1
        print(json.dumps({"cleared": bool(was), "reason": args.clear_mc_step_down.strip()[:200]}))
        return 0
    if args.restore_ledger is not None:
        when = args.restore_ledger.strip()
        if not when:
            ap.error("--restore-ledger needs the kept copy's updated_at")
        rbook = live_book(acct.schema if acct else None)
        kept = [h for h in rbook.read_state_history(LIVE_LEDGER_KEY) if h["updated_at"].startswith(when)]
        if len(kept) != 1:
            print(f"RESTORE NOT DONE: {len(kept)} kept ledgers were written at {when!r}; name exactly one "
                  "(the updated_at of a kept copy).", file=sys.stderr)
            return 1
        led = load_ledger({LIVE_LEDGER_KEY: kept[0]["value"]}, None)
        if not rbook.sync_state({LIVE_LEDGER_KEY: kept[0]["value"]}):
            print("RESTORE NOT SAVED: the ledger could not be written, so it was left as it was. Run it again with "
                  "CENTURION_DATABASE_URL set to the owner's (write) URL.", file=sys.stderr)
            return 1
        print(json.dumps({"restored": kept[0]["updated_at"], "session": led.get("session"),
                          "positions": len(led.get("positions") or {}), "cash": led.get("cash")}))
        return 0
    if args.rerun_session is not None:
        # HX1 (30 Dec 2026): a session that ran on a wrong broker view left a false drawdown in its snapshot; only
        # running it again rewrites the snapshot, the session row and the stops.  Only the last session: an older
        # one would replay over nights the ledger has already moved past.
        day = args.rerun_session.strip()
        rbook = live_book(acct.schema if acct else None)
        state = rbook.read_state()
        last = str(state.get(LIVE_LAST_SESSION_KEY) or "")
        if not day or day != last:
            print(f"RE-RUN NOT SET: the last live session is {last or 'none'}; only that one can run again.",
                  file=sys.stderr)
            return 1
        placed = json.loads(state.get(LIVE_ORDERS_KEY) or "{}")
        sent = [f"{o.get('side')} {o.get('symbol')} x{o.get('quantity')}" for o in placed.get("orders") or []
                if placed.get("decision_date") == day and o.get("status") in ("PLACED", "UNKNOWN")]
        if not rbook.sync_state({LIVE_LAST_SESSION_KEY: ""}):
            print(f"RE-RUN NOT SET: the write was refused, so the next run still skips {day}. Run it again with "
                  "CENTURION_DATABASE_URL set to the owner's (write) URL.", file=sys.stderr)
            return 1
        print(json.dumps({"rerun": day, "cancel_in_kite_first": sent}))
        return 0
    if args.reconcile:
        from nse_engine.deployment import load_deployment

        items = {}
        for item in args.reconcile:
            try:
                sym, rest = item.split("=", 1)
                qty, px = rest.split("@", 1)
                items[sym.strip().upper()] = (int(qty), float(px))
                if int(qty) < 0 or not (math.isfinite(float(px)) and float(px) > 0):
                    raise ValueError(item)
            except ValueError:
                ap.error(f"--reconcile {item!r}: expected SYM=QTY@PX with QTY 0 or more and PX a positive price, e.g. INFY=40@1512.5")
        rbook = live_book(acct.schema if acct else None)
        led = load_ledger(rbook.read_state(), None)
        led, rows = manual_reconcile(led, items, pd.Timestamp(datetime.now(timezone.utc).date()),
                                     load_deployment().engine.costs.dp_charge_inr)
        # a refused write only logs a warning (database.paper_cloud), so the answer below looked like a save
        # (29 Dec 2026: a reconcile run with the read-only role printed it, and the alert came back)
        if not rbook.sync_fills(rows):
            print("RECONCILE NOT SAVED: the fill rows could not be written, so the ledger was left as it was. "
                  "Run it again with CENTURION_DATABASE_URL set to the owner's (write) URL.", file=sys.stderr)
            return 1
        if not rbook.sync_state({LIVE_LEDGER_KEY: json.dumps(led)}):
            print("RECONCILE NOT SAVED: the ledger could not be written"
                  + (" (its fill rows were; a re-run skips them)" if rows else "")
                  + ". Run it again with CENTURION_DATABASE_URL set to the owner's (write) URL.", file=sys.stderr)
            return 1
        print(json.dumps({"reconciled": [f"{r['side']} {r['symbol']} x{r['quantity']} @ {r['fill_price']}" for r in rows],
                          "positions": {s: led["positions"].get(s, 0) for s in items}}))
        return 0
    if args.stored_token:
        from kite_connect.auth import daily_login as dl
        book = live_book(acct.schema if acct else None)
        session = _store_session(args.as_of)
        if not args.record_sell_path and _already_ran(book, dry_run, session):
            logger.info("LIVE session %s (%s) already ran: nothing to do", session, "dry run" if dry_run else "live")
            print(json.dumps({"session": session, "skipped": "already ran"}))
            return 0
        kite = dl.kite_from_stored_token(book, key=acct.api_key if acct else None)
        rejected = kite is not None and not _login_accepted(kite)
        if kite is None or rejected:
            whose = f" for {acct.name}" if acct else ""
            msg = (f"Kite rejected today's login{whose} (made before the API secret was regenerated, or logged out "
                   "since), so the live session was skipped: no orders were placed. GTT stops stay active at "
                   "Zerodha. Log in again from the reminder email or Fly Kite." if rejected else
                   f"No Kite login today{whose}, so the live session was skipped: no orders were placed. "
                   "GTT stops stay active at Zerodha. Log in tomorrow from the reminder email.")
            logger.warning(msg)
            notified = session or datetime.now(dl.IST).date().isoformat()
            if not args.no_email and book.read_state().get(LIVE_SKIP_NOTIFIED_KEY) != notified:
                _email_skip(msg, acct.name if acct else "")   # once per session, not once per backup run
                book.sync_state({LIVE_SKIP_NOTIFIED_KEY: notified})
            print(msg)
            return 0
        proxy = os.environ.get(dl.ENV_PROXY, "")
        if not dry_run and not proxy:
            raise SystemExit(f"real orders need {dl.ENV_PROXY}: Zerodha accepts API orders only from the "
                             "registered static IP")
        if proxy:
            ip, ok = dl.check_egress(proxy)
            notes.append(f"Kite calls through the static-IP proxy, egress IP {ip or 'unknown'}")
            if not ok:
                msg = (f"egress IP {ip or 'unknown'} is not the IP registered with Zerodha "
                       f"({os.environ.get(dl.ENV_STATIC_IP)}): orders would be rejected")
                if not dry_run:
                    raise SystemExit(f"real orders refused: {msg}")
                notes.append("WARNING: " + msg)
    else:
        from kite_connect.auth.kite_session import create_kite_session
        kite = create_kite_session()
    if args.record_sell_path:
        from nse_engine.capital_ladder import sell_path_check

        rec = record_sell_path(kite, book if book is not None else live_book(), *args.record_sell_path)
        ok, detail = sell_path_check(rec, rec.get("user_id"))
        print(f"sell path {'PASS' if ok else 'FAIL'}: {detail}")
        return 0 if ok else 1
    report = run_live_session(kite, dry_run=dry_run, capital=capital, as_of=args.as_of, book=book,
                              email=not args.no_email, extra_notes=notes,
                              once_per_session=args.stored_token, requested_capital=acct.capital if acct else None,
                              label=acct.name if acct else "", unwind_sessions=acct.unwind_sessions if acct else 0)
    if acct is not None and acct.unwind_sessions and not report.get("skipped"):
        accounts.unwind_step(acct.id, report, dry_run)
    # Counts only: Actions logs of the public repo are public; the detail is in the email
    print(json.dumps({"session": report.get("session"), "mode": report.get("mode"), "skipped": report.get("skipped"),
                      **{k: len(report.get(k) or []) for k in ("fills", "external", "results", "alerts")}}))
    return 0          # alerts are in the email; only an exception fails the run


if __name__ == "__main__":
    raise SystemExit(main())
