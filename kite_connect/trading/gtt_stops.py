"""
GTT stop-losses for CNC (delivery) holdings on Zerodha Kite.

Plain ``SL`` orders are DAY orders: they expire at the close, so a swing
position is only protected on the day it was opened.  A single-leg SELL GTT
(Good Till Triggered) persists for up to a year and is the only broker-side
stop that survives overnight for CNC equity.

Rules implemented here:

* one active stop GTT per (exchange, symbol) - repeated calls modify the
  existing trigger instead of creating a duplicate;
* prices on the symbol's NSE tick from Kite's instruments dump
  (:mod:`nse_instruments`, tracker LN-T1): the trigger rounded up, so a
  stop is never lowered by rounding; the limit price sits
  ``limit_buffer_pct`` below the trigger, rounded down, at least one tick;
  a GTT off the current tick is modified onto it (NSE re-tiers monthly);
* a stop above the last traded price cannot be placed (Kite rejects it);
  callers get ``error="stop_breached"`` and should exit instead;
* every placement / modification / deletion is persisted and e-mailed with
  the same hooks as regular orders (``order_service``); ``notify=False`` keeps
  the record and skips the email, for a caller that reports them all in one
  (the live session's nightly email, owner's ask 29 Dec 2026);
* on GitHub Actions (public logs) a line naming a holding prints as counts
  or not at all (``public_log.book_detail``, tracker LOG1);
* GTT stops protect existing holdings, so they are allowed while the kill
  switch is active (quantity is checked against holdings in that case);
* :func:`reconcile_stop_gtts` makes sure every CNC holding carries exactly
  one stop at the held quantity and deletes orphan stop GTTs.

Only stop-style GTTs (single-leg, SELL, CNC) are managed; OCO or BUY GTTs a
user creates manually on Kite are never modified or deleted.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Mapping, Optional, Iterable

from kite_connect.trading.nse_instruments import env_number
from kite_connect.trading.public_log import book_detail

logger = logging.getLogger(__name__)

TICK_SIZE = 0.05
# 2% below the trigger (tracker LN-T14: over 2013-25 a 1% limit left 3 gap stops that were not locked at the
# lower circuit unsold, 2% none); never below the next session's lower circuit (``limit_floor``)
DEFAULT_LIMIT_BUFFER_PCT = env_number("CENTURION_GTT_LIMIT_BUFFER_PCT", 2.0, 0, 20)
GTT_ORDER_TYPE_LABEL = "GTT-SL"

_ACTIVE = "active"
_TERMINAL = ("triggered", "cancelled", "deleted", "expired", "rejected", "disabled")


# ── Price helpers ──────────────────────────────────────────────

def round_to_tick(price: float, tick: float = TICK_SIZE, mode: str = "nearest") -> float:
    """Round ``price`` to the exchange tick (``mode``: nearest | down | up)."""
    if price is None:
        return 0.0
    ticks = float(price) / tick
    if mode == "down":
        n = math.floor(ticks + 1e-9)
    elif mode == "up":
        n = math.ceil(ticks - 1e-9)
    else:
        n = math.floor(ticks + 0.5)
    return round(n * tick, 2)


def stop_limit_price(trigger: float, limit_buffer_pct: Optional[float] = None, tick: float = TICK_SIZE,
                     floor: Optional[float] = None) -> float:
    """Limit price for a SELL stop: ``limit_buffer_pct`` % below the trigger, on ``tick``.

    ``floor`` is the next session's lower circuit: a limit below it would be
    rejected by the exchange, so the limit is raised to it when the trigger
    is above it (tracker LN-T14).
    """
    pct = DEFAULT_LIMIT_BUFFER_PCT if limit_buffer_pct is None else float(limit_buffer_pct)
    limit = round_to_tick(float(trigger) * (1.0 - pct / 100.0), tick, mode="down")
    if floor and float(trigger) > float(floor):
        limit = max(limit, round_to_tick(float(floor), tick, mode="up"))
    return max(limit, tick)


def _tick_of(kite, symbol: str, price: float) -> tuple:
    """(tick, from Kite's dump) for ``symbol`` (tracker LN-T1)."""
    from kite_connect.trading.nse_instruments import tick_for, ticks_for

    return tick_for(symbol, price, ticks_for(kite))


def _kill_switch_active() -> bool:
    """``order_service.is_kill_switch_active``: one reading of the switch, the latched Neon one included (DM2)."""
    from kite_connect.trading.order_service import is_kill_switch_active

    return is_kill_switch_active()


def _order_hooks():
    """Return (persist, email) hooks from order_service (import-path agnostic)."""
    try:
        from . import order_service as _os_mod
    except Exception:  # pragma: no cover - loaded outside the package
        try:
            from kite_connect.trading import order_service as _os_mod
        except Exception:
            return None, None
    return _os_mod._persist_to_db, _os_mod._send_order_email


def _notify(symbol, exchange, quantity, trigger, gtt_id, status, error=None, notify=True):
    """Persist the GTT event; email it too unless ``notify`` is False (its caller reports it)."""
    persist, email = _order_hooks()
    if persist:
        try:
            persist(symbol, exchange, "SELL", int(quantity), GTT_ORDER_TYPE_LABEL, "CNC",
                    trigger, order_id=gtt_id, success=error is None, error_msg=error,
                    status_text=status)
        except Exception as exc:
            logger.debug("GTT persist failed (non-fatal): %s", exc)
    if email and notify:
        try:
            email(symbol, exchange, "SELL", int(quantity), trigger or 0,
                  str(gtt_id or "-"), status, error=error)
        except Exception as exc:
            logger.debug("GTT email failed (non-fatal): %s", exc)


# ── Broker data helpers ────────────────────────────────────────

def _normalise_gtt(g: Mapping) -> Optional[dict]:
    """Flatten a Kite GTT payload; return None for non-stop GTTs."""
    try:
        cond = g.get("condition") or {}
        orders = g.get("orders") or []
        if str(g.get("type", "")).lower() != "single" or len(orders) != 1:
            return None
        o = orders[0]
        if str(o.get("transaction_type", "")).upper() != "SELL":
            return None
        if str(o.get("product", "")).upper() != "CNC":
            return None
        triggers = cond.get("trigger_values") or []
        return {
            "id": g.get("id"),
            "status": str(g.get("status", "")).lower(),
            "symbol": cond.get("tradingsymbol") or o.get("tradingsymbol"),
            "exchange": cond.get("exchange") or o.get("exchange") or "NSE",
            "trigger": float(triggers[0]) if triggers else 0.0,
            "limit": float(o.get("price") or 0.0),
            "quantity": int(o.get("quantity") or 0),
            "order_result": (o.get("result") or {}).get("order_result") if isinstance(o.get("result"), dict) else None,
            "raw": g,
        }
    except Exception:
        return None


def list_stop_gtts(kite, symbol: Optional[str] = None, exchange: str = "NSE",
                   active_only: bool = True) -> List[dict]:
    """Return stop-style GTTs (single-leg SELL CNC), optionally for one symbol."""
    try:
        raw = kite.get_gtts() or []
    except Exception as exc:
        logger.warning("get_gtts failed: %s", exc)
        raise
    out = []
    for g in raw:
        n = _normalise_gtt(g)
        if n is None:
            continue
        if active_only and n["status"] != _ACTIVE:
            continue
        if symbol and (n["symbol"] != symbol or n["exchange"] != exchange):
            continue
        out.append(n)
    return out


def get_held_quantities(kite, exchange: str = "NSE") -> Dict[str, int]:
    """CNC quantity owned per symbol: holdings (incl. T1 and short-delivered) + today's net CNC trades on ``exchange``.

    A holding counts whatever exchange Kite names on it: demat shares belong to no exchange, and Kite labels a
    stock listed on both with either.  On 30 Dec 2026 six of the live book's NSE buys came back as BSE holdings;
    read as gone, their stops were deleted and the drawdown rule halted on a false 25% fall (tracker HX1).
    Short-delivered shares count too: paid for and awaiting the exchange's auction, Kite moves them from T1 to
    ``short_quantity`` (31 Dec 2026: 7 of the book's 18 stocks, about 30% of it).  Until the auction credits them
    Kite refuses a sell of them (the next session plans it again); their stop GTTs stay in place (tracker SD1).
    """
    held: Dict[str, int] = {}
    for h in (kite.holdings() or []):
        sym = h.get("tradingsymbol")
        qty = (int(h.get("quantity", 0) or 0) + int(h.get("t1_quantity", 0) or 0)
               + int(h.get("short_quantity", 0) or 0))
        if sym:
            held[sym] = held.get(sym, 0) + qty
    try:
        positions = kite.positions() or {}
        for p in positions.get("net", []) or []:
            if str(p.get("product", "")).upper() != "CNC" or p.get("exchange", exchange) != exchange:
                continue
            sym = p.get("tradingsymbol")
            if sym:
                held[sym] = held.get(sym, 0) + int(p.get("quantity", 0) or 0)
    except Exception as exc:
        logger.debug("positions() failed while computing held quantities: %s", exc)
    return {s: q for s, q in held.items() if q > 0}


def _last_price(kite, symbol: str, exchange: str) -> Optional[float]:
    key = f"{exchange}:{symbol}"
    try:
        data = kite.ltp([key]) or {}
        lp = (data.get(key) or {}).get("last_price")
        return float(lp) if lp else None
    except Exception as exc:
        logger.debug("LTP fetch failed for %s: %s", key, exc)
        return None


# ── Place / modify / delete ────────────────────────────────────

def _payload(symbol, exchange, quantity, trigger, limit_buffer_pct, tick: float = TICK_SIZE, floor=None):
    limit = stop_limit_price(trigger, limit_buffer_pct, tick, floor)
    orders = [{
        "exchange": exchange,
        "tradingsymbol": symbol,
        "transaction_type": "SELL",
        "quantity": int(quantity),
        "order_type": "LIMIT",
        "product": "CNC",
        "price": limit,
    }]
    return limit, orders


def place_or_update_stop_gtt(
    kite,
    symbol: str,
    quantity: int,
    trigger_price: float,
    last_price: Optional[float] = None,
    exchange: str = "NSE",
    limit_buffer_pct: Optional[float] = None,
    existing: Optional[List[dict]] = None,
    tick: Optional[float] = None,
    limit_floor: Optional[float] = None,
    notify: bool = True,
) -> dict:
    """Ensure exactly one active stop GTT for ``symbol`` at ``trigger_price``.

    Returns ``{"success", "action", "trigger_id", "trigger", "limit",
    "quantity", "error", "tick", "tick_fallback"}`` where action is placed |
    modified | unchanged | rejected.  ``existing`` lets a caller pass a
    pre-fetched GTT list; ``tick`` the symbol's tick (default: Kite's dump,
    else the coarser slab's, flagged ``tick_fallback``); ``notify`` False
    persists each change without its own email.
    """
    from kite_connect.trading.nse_instruments import on_tick
    from kite_connect.trading.order_service import whole_share_refusal

    fraction = whole_share_refusal(quantity) if quantity else None
    if fraction and "whole shares" in fraction:      # a fraction is a bug upstream: never round a stop away
        return {"symbol": symbol, "exchange": exchange, "quantity": quantity, "trigger": None, "trigger_id": None,
                "limit": None, "tick": tick, "tick_fallback": False, "success": False, "action": "rejected",
                "error": fraction}
    quantity = int(quantity or 0)
    fallback = False
    if tick is None:
        tick, known = _tick_of(kite, symbol, float(trigger_price or 0.0))
        fallback = not known
    trigger = round_to_tick(float(trigger_price or 0.0), tick, mode="up")
    base = {"symbol": symbol, "exchange": exchange, "quantity": quantity,
            "trigger": trigger, "trigger_id": None, "limit": None, "tick": tick, "tick_fallback": fallback}
    if quantity <= 0 or trigger <= 0:
        return {**base, "success": False, "action": "rejected",
                "error": "quantity and trigger must be positive"}

    if _kill_switch_active():
        # Reduce-only protection is allowed, but never for more than is held.
        try:
            held = get_held_quantities(kite, exchange).get(symbol, 0)
        except Exception as exc:
            return {**base, "success": False, "action": "rejected",
                    "error": f"KILL SWITCH active and holdings check failed: {exc}"}
        if held <= 0:
            return {**base, "success": False, "action": "rejected",
                    "error": "KILL SWITCH active: no holding to protect"}
        if quantity > held:
            logger.warning("Kill switch: capping GTT qty for %s from %d to held %d",
                           symbol, quantity, held, extra=book_detail("Kill switch: a GTT capped at the held quantity"))
            quantity = held
            base["quantity"] = quantity

    if last_price is None:
        last_price = _last_price(kite, symbol, exchange)
    if last_price is not None and trigger >= float(last_price):
        msg = f"stop_breached: trigger {trigger:.2f} >= LTP {float(last_price):.2f}"
        logger.warning("GTT stop for %s not placed — %s", symbol, msg, extra=book_detail("GTT stop not placed: breached"))
        return {**base, "success": False, "action": "rejected", "error": "stop_breached",
                "detail": msg, "last_price": last_price}
    lp_for_api = float(last_price) if last_price else trigger

    limit, orders = _payload(symbol, exchange, quantity, trigger, limit_buffer_pct, tick, limit_floor)
    base["limit"] = limit

    try:
        if existing is None:
            current = list_stop_gtts(kite, symbol=symbol, exchange=exchange)
        else:
            current = [g for g in existing
                       if g["symbol"] == symbol and g["exchange"] == exchange and g["status"] == _ACTIVE]
    except Exception as exc:
        return {**base, "success": False, "action": "rejected", "error": f"get_gtts failed: {exc}"}

    # Dedupe: keep the first, delete the rest.
    for extra in current[1:]:
        delete_stop_gtt(kite, extra["id"], symbol=symbol, exchange=exchange,
                        quantity=extra["quantity"], reason="duplicate", notify=notify)
    keep = current[0] if current else None

    try:
        if keep is not None:
            if (keep["quantity"] == quantity and abs(keep["trigger"] - trigger) < tick / 2
                    and abs(keep["limit"] - limit) < tick / 2
                    and on_tick(keep["trigger"], tick) and on_tick(keep["limit"], tick)):
                return {**base, "success": True, "action": "unchanged", "trigger_id": keep["id"],
                        "error": None}
            kite.modify_gtt(
                trigger_id=keep["id"], trigger_type="single", tradingsymbol=symbol,
                exchange=exchange, trigger_values=[trigger], last_price=lp_for_api,
                orders=orders,
            )
            logger.info("GTT stop modified: %s qty=%d trigger %.2f -> %.2f (id=%s)",
                        symbol, quantity, keep["trigger"], trigger, keep["id"], extra=book_detail())
            _notify(symbol, exchange, quantity, trigger, keep["id"], "GTT MODIFIED", notify=notify)
            return {**base, "success": True, "action": "modified", "trigger_id": keep["id"],
                    "previous_trigger": keep["trigger"], "error": None}

        resp = kite.place_gtt(
            trigger_type="single", tradingsymbol=symbol, exchange=exchange,
            trigger_values=[trigger], last_price=lp_for_api, orders=orders,
        )
        trigger_id = (resp or {}).get("trigger_id") if isinstance(resp, dict) else resp
        logger.info("GTT stop placed: %s qty=%d trigger=%.2f limit=%.2f (id=%s)",
                    symbol, quantity, trigger, limit, trigger_id, extra=book_detail())
        _notify(symbol, exchange, quantity, trigger, trigger_id, "GTT PLACED", notify=notify)
        return {**base, "success": True, "action": "placed", "trigger_id": trigger_id, "error": None}
    except Exception as exc:
        logger.error("GTT stop placement failed for %s: %s", symbol, exc,
                     extra=book_detail(f"GTT stop placement failed ({type(exc).__name__})"))
        _notify(symbol, exchange, quantity, trigger, None, "GTT FAILED", error=str(exc), notify=notify)
        return {**base, "success": False, "action": "rejected", "error": str(exc)}


def delete_stop_gtt(kite, trigger_id, symbol: str = "", exchange: str = "NSE",
                    quantity: int = 0, reason: str = "", notify: bool = True) -> dict:
    """Delete one GTT by id (best-effort persist; email unless ``notify`` is False)."""
    try:
        kite.delete_gtt(trigger_id)
        logger.info("GTT stop deleted: %s id=%s (%s)", symbol, trigger_id, reason or "requested", extra=book_detail())
        _notify(symbol, exchange, quantity, 0.0, trigger_id, f"GTT DELETED {reason}".strip(), notify=notify)
        return {"success": True, "trigger_id": trigger_id}
    except Exception as exc:
        logger.warning("GTT delete failed for %s id=%s: %s", symbol, trigger_id, exc,
                       extra=book_detail(f"GTT delete failed ({type(exc).__name__})"))
        return {"success": False, "trigger_id": trigger_id, "error": str(exc)}


def delete_stop_gtts_for_symbol(kite, symbol: str, exchange: str = "NSE", reason: str = "") -> int:
    """Delete every active stop GTT for ``symbol``. Returns the count deleted."""
    try:
        gtts = list_stop_gtts(kite, symbol=symbol, exchange=exchange)
    except Exception:
        return 0
    return sum(1 for g in gtts
               if delete_stop_gtt(kite, g["id"], symbol, exchange, g["quantity"], reason)["success"])


def get_stop_gtt_status(kite, trigger_id) -> Optional[dict]:
    """Return the normalised GTT (any status) for ``trigger_id`` or None."""
    try:
        g = kite.get_gtt(trigger_id)
    except Exception as exc:
        logger.debug("get_gtt(%s) failed: %s", trigger_id, exc)
        return None
    return _normalise_gtt(g or {})


# ── Reconciliation ─────────────────────────────────────────────

def reconcile_stop_gtts(
    kite,
    stops: Optional[Mapping[str, float]] = None,
    exchange: str = "NSE",
    default_stop_pct: Optional[float] = None,
    limit_buffer_pct: Optional[float] = None,
    delete_orphans: bool = True,
    quantities: Optional[Mapping[str, int]] = None,
    scope: Optional[Iterable[str]] = None,
    ticks: Optional[Mapping[str, float]] = None,
    floors: Optional[Mapping[str, float]] = None,
    notify: bool = True,
) -> dict:
    """Make every CNC holding carry exactly one stop GTT at the held quantity.

    Parameters
    ----------
    stops : {symbol: trigger}
        Desired triggers.  Holdings without an entry keep the trigger of
        their existing GTT; if they have none, ``default_stop_pct`` (percent
        below LTP) is used, otherwise they are reported in ``missing_stop``.
    delete_orphans : bool
        Delete active stop GTTs for symbols that are no longer held.
    quantities : {symbol: quantity}
        Reconcile only these symbols, each at this quantity (capped at what
        the broker holds), instead of every holding.  For a book that shares
        the account with other holdings (the live engine book, tracker L5).
    scope : symbols
        Delete orphans only among these symbols (default: any symbol), so
        stops the caller does not manage are never touched.
    ticks : {symbol: tick}
        Each symbol's NSE tick (default: Kite's instruments dump).
    floors : {symbol: price}
        The next session's lower circuit per symbol: no stop limit below it.
    notify : bool
        False: no email per GTT placed, modified or deleted (each is still
        persisted); the caller reports them (the live session's email).

    Returns a report dict with lists: placed, modified, unchanged, deleted,
    missing_stop, breached, errors, tick_fallback (symbols priced on the
    coarser slab's tick because Kite's dump lacked them).
    """
    from kite_connect.trading.nse_instruments import tick_for, ticks_for

    stops = dict(stops or {})
    report = {k: [] for k in ("placed", "modified", "unchanged", "deleted",
                              "missing_stop", "breached", "errors", "tick_fallback")}
    if ticks is None:
        ticks = ticks_for(kite)
    try:
        held = get_held_quantities(kite, exchange)
        gtts = list_stop_gtts(kite, exchange=exchange)
        if quantities is not None:
            held = {s: min(int(q), held[s]) for s, q in quantities.items() if int(q) > 0 and held.get(s, 0) > 0}
    except Exception as exc:
        report["errors"].append({"symbol": "*", "error": f"broker fetch failed: {exc}"})
        return report

    by_symbol: Dict[str, List[dict]] = {}
    for g in gtts:
        if g["exchange"] == exchange:
            by_symbol.setdefault(g["symbol"], []).append(g)

    ltps: Dict[str, float] = {}
    if held:
        keys = [f"{exchange}:{s}" for s in held]
        try:
            data = kite.ltp(keys) or {}
            ltps = {k.split(":", 1)[1]: float(v.get("last_price") or 0) for k, v in data.items()}
        except Exception as exc:
            logger.debug("Bulk LTP failed during reconciliation: %s", exc)

    for sym, qty in sorted(held.items()):
        existing = by_symbol.get(sym, [])
        trigger = stops.get(sym)
        if trigger is None and existing:
            trigger = existing[0]["trigger"]
        if trigger is None and default_stop_pct and ltps.get(sym):
            trigger = ltps[sym] * (1.0 - float(default_stop_pct) / 100.0)
        if trigger is None or trigger <= 0:
            report["missing_stop"].append(sym)
            logger.warning("GTT reconcile: %s (qty=%d) has no stop and no stop level known", sym, qty,
                           extra=book_detail("GTT reconcile: a holding has no stop and no stop level known"))
            continue
        tick, known = tick_for(sym, trigger, ticks)
        if not known:
            report["tick_fallback"].append(sym)
        res = place_or_update_stop_gtt(
            kite, sym, qty, trigger, last_price=ltps.get(sym) or None, exchange=exchange,
            limit_buffer_pct=limit_buffer_pct, existing=existing, tick=tick,
            limit_floor=(floors or {}).get(sym), notify=notify,
        )
        if res["success"]:
            report[res["action"]].append({"symbol": sym, "quantity": qty, "trigger": res["trigger"],
                                          "limit": res["limit"], "trigger_id": res["trigger_id"]})
        elif res.get("error") == "stop_breached":
            report["breached"].append({"symbol": sym, "quantity": qty, "trigger": res["trigger"],
                                       "last_price": res.get("last_price")})
        else:
            report["errors"].append({"symbol": sym, "error": res.get("error")})

    managed = set(scope) if scope is not None else None
    if delete_orphans:
        for sym, glist in by_symbol.items():
            if sym in held or (managed is not None and sym not in managed):
                continue
            for g in glist:
                if delete_stop_gtt(kite, g["id"], sym, exchange, g["quantity"], "orphan", notify=notify)["success"]:
                    report["deleted"].append({"symbol": sym, "quantity": g["quantity"], "trigger": g["trigger"],
                                              "limit": g["limit"], "trigger_id": g["id"]})

    logger.info(
        "GTT reconcile: placed=%d modified=%d unchanged=%d deleted=%d missing=%d breached=%d errors=%d "
        "tick_fallback=%d",
        *(len(report[k]) for k in ("placed", "modified", "unchanged", "deleted",
                                   "missing_stop", "breached", "errors", "tick_fallback")),
    )
    return report
