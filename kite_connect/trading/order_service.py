"""
Order placement service for Zerodha Kite Connect.

Provides functions to place, modify, and cancel orders, as well as
retrieve order book and position data.

Features:
  - Idempotent retry with exponential backoff (max 3 attempts)
  - Circuit breaker: holds back new risk after consecutive failures; an exit is always tried
  - Slippage tracking: logs expected vs actual fill price
  - Uses Kite's ``tag`` field for order idempotency
"""

import hashlib
import logging
import math
import os
import re
import threading
import time
import types
from collections import deque
from typing import Optional

from kite_connect.trading.public_log import book_detail

logger = logging.getLogger(__name__)


def _fallback_kite_exceptions() -> types.SimpleNamespace:
    """Stand-ins with kiteconnect's exception names, for environments without it.

    The paper runner and CI install only requirements-core.txt, which has no
    broker client.  Without kiteconnect there is no Kite session, so no real
    order can be sent; the stand-ins keep this module importable (dry runs,
    CI) and keep the error classification identical.
    """
    class KiteException(Exception):
        def __init__(self, message="", code=500):
            super().__init__(message)
            self.code = code

    names = ("GeneralException", "TokenException", "PermissionException", "OrderException",
             "InputException", "DataException", "NetworkException")
    classes = {n: type(n, (KiteException,), {"__module__": __name__}) for n in names}
    return types.SimpleNamespace(KiteException=KiteException, **classes)


try:
    from kiteconnect import exceptions as kite_exceptions
except ImportError:  # core-only environment: see _fallback_kite_exceptions
    kite_exceptions = _fallback_kite_exceptions()

# Retry configuration
_MAX_RETRIES = 3
#: SEBI's retail algo rule (in force 1 Apr 2026): above 10 orders a second an algo needs exchange registration.
ORDERS_PER_SECOND = 10
_order_times: deque = deque(maxlen=ORDERS_PER_SECOND)
_order_pace_lock = threading.Lock()
_BACKOFF_SECONDS = [1, 2, 4]  # 1s, 2s, 4s

# ── Circuit breaker (3 consecutive failures → halt for 10 min) ──
try:
    from infrastructure.fault_isolation import CircuitBreaker, CircuitOpenError
    _order_circuit = CircuitBreaker(
        "kite_orders",
        failure_threshold=3,
        reset_timeout=600.0,  # 10 minutes before half-open test (G16 fix)
    )
except ImportError:
    _order_circuit = None
    CircuitOpenError = RuntimeError


def _is_nse_market_open(now=None) -> bool:
    """Check if NSE is within trading hours (9:15 AM – 3:30 PM IST) on a trading day of ``nse_engine.nse_calendar``.

    A special session counts, except Muhurat, whose hour is in the evening.  ``now`` (aware) pins the clock.
    """
    from datetime import datetime, timezone, timedelta
    from nse_engine.nse_calendar import SPECIAL_SESSIONS, is_trading_day

    _IST = timezone(timedelta(hours=5, minutes=30))
    now = now or datetime.now(_IST)
    if not is_trading_day(now.date()) or SPECIAL_SESSIONS.get(now.date().isoformat(), ("",))[0] == "muhurat":
        return False
    market_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
    market_close = now.replace(hour=15, minute=30, second=0, microsecond=0)
    return market_open <= now <= market_close


# ── Order Placement ────────────────────────────────────────────

def is_kill_switch_active() -> bool:
    """True when the kill switch is on: env ``CENTURION_KILL_SWITCH``, Config, or the latched switch in Neon
    (``kill_switch``, tracker DM2).  A configured but unreadable Neon counts as on: a halt is never missed."""
    kill_switch = os.environ.get("CENTURION_KILL_SWITCH", "").lower() in ("true", "1", "yes")
    if not kill_switch:
        try:
            from config import Config
            kill_switch = bool(getattr(Config, "KILL_SWITCH", False))
        except Exception:
            pass
    if kill_switch:
        return True
    try:
        from kite_connect.trading.kill_switch import state
        return bool(state().get("on"))
    except Exception as exc:                              # noqa: BLE001 - fail closed
        logger.error("kill switch state unreadable (%s): treated as ON", exc)
        return True


def _pace_orders(clock=time.monotonic, sleep=time.sleep) -> None:
    """Hold a send until it is at most the ``ORDERS_PER_SECOND``-th in any second (one process, GT2H)."""
    with _order_pace_lock:
        if len(_order_times) == ORDERS_PER_SECOND:
            wait = _order_times[0] + 1.0 - clock()
            if wait > 0:
                sleep(wait)
        _order_times.append(clock())


def _long_quantity(kite, symbol, exchange, product):
    """Quantity currently held long for ``symbol`` (holdings + net positions)."""
    qty = 0
    if str(product).upper() == "CNC":
        for h in (kite.holdings() or []):
            if h.get("tradingsymbol") == symbol and (h.get("exchange") or exchange) == exchange:
                qty += int(h.get("quantity", 0) or 0) + int(h.get("t1_quantity", 0) or 0)
    for p in ((kite.positions() or {}).get("net", []) or []):
        if (p.get("tradingsymbol") == symbol and p.get("exchange", exchange) == exchange
                and str(p.get("product", "")).upper() == str(product).upper()):
            qty += int(p.get("quantity", 0) or 0)
    return qty


def _kill_switch_allows(kite, symbol, exchange, transaction_type, quantity, product, is_exit):
    """Kill-switch policy: only reduce-only exits (SELL with is_exit=True) pass.

    CNC sells cannot open a short on NSE cash, so they are allowed without a
    broker round-trip.  For other products the long quantity is verified so
    an "exit" can never flip the book short.
    """
    if not is_exit or str(transaction_type).upper() != "SELL":
        return False, "KILL SWITCH active: only reduce-only exits (SELL, is_exit=True) are allowed"
    if str(product).upper() == "CNC":
        return True, ""
    try:
        held = _long_quantity(kite, symbol, exchange, product)
    except Exception as exc:
        return False, f"KILL SWITCH active: cannot verify {product} long quantity ({exc})"
    if int(quantity) > held:
        return False, f"KILL SWITCH active: exit qty {quantity} exceeds long qty {held}"
    return True, ""


def kill_switch_refusal(kite, symbol, exchange, transaction_type, quantity, product) -> Optional[str]:
    """Why an order placed by hand is refused while the kill switch is on, or None (tracker DM0).

    The paths outside ``place_order`` (the web app's direct route) treat a
    sell as an exit, reduce-only as G2 allows; a buy is refused.
    """
    if not is_kill_switch_active():
        return None
    allowed, reason = _kill_switch_allows(kite, symbol, exchange, transaction_type, quantity, product,
                                          is_exit=str(transaction_type or "").upper() == "SELL")
    return None if allowed else reason


#: The largest cash order placed by hand that adds risk (your decision, 31 Oct 2026).  Exits have no limit.
MANUAL_ORDER_MAX_VALUE_INR = 200_000.0
#: F&O placed by hand scales with live capital: the stress loss stays within this share of it (MO2).
MANUAL_FO_MAX_LOSS_SHARE = 0.15
#: One-day stress on a contract's value: index futures' worst settle-to-settle day (BANKNIFTY, 23 Mar 2020,
#: -16.8%), and stock futures' 1-in-10,000 day (-25.9%, 2013-25).
MANUAL_INDEX_STRESS, MANUAL_STOCK_STRESS = 0.17, 0.26
FO_EXCHANGES = frozenset({"NFO", "BFO", "MCX", "CDS", "BCD"})
INDEX_UNDERLYINGS = ("BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTY", "SENSEX", "BANKEX")


def manual_fo_capital() -> float:
    """The live capital the F&O limit reads: ``CENTURION_LIVE_CAPITAL``, else the ladder's first rung.  A host
    without the setting, or a bad value, can only make the limit tighter."""
    from nse_engine.capital_ladder import RUNGS

    raw = os.environ.get("CENTURION_LIVE_CAPITAL", "")
    try:
        capital = float(raw)
    except ValueError:
        capital = 0.0
    if not math.isfinite(capital) or capital <= 0:
        if raw:
            logger.warning("CENTURION_LIVE_CAPITAL %r is not a capital; using the first rung", raw)
        return RUNGS[0]
    return capital


def _manual_fo_refusal(symbol, side, value) -> Optional[str]:
    """Why new F&O risk of ``value`` rupees is too large for live capital, or None."""
    name = str(symbol or "").upper()
    capital = manual_fo_capital()
    budget = MANUAL_FO_MAX_LOSS_SHARE * capital
    if name.endswith(("CE", "PE")):
        if side != "BUY":
            return f"{name}: a new short option has no defined loss, so it cannot be placed by hand"
        loss = value                                      # a bought option can lose its premium, no more
    elif name.endswith("FUT"):
        loss = value * (MANUAL_INDEX_STRESS if name.startswith(INDEX_UNDERLYINGS) else MANUAL_STOCK_STRESS)
    else:
        return f"{name}: not a known F&O contract, so its risk cannot be measured"
    if loss > budget:
        return (f"{name}: a stress loss of Rs {loss:,.0f} is above {MANUAL_FO_MAX_LOSS_SHARE:.0%} of live capital "
                f"Rs {capital:,.0f} (Rs {budget:,.0f})")
    return None


def manual_value_refusal(kite, symbol, exchange, transaction_type, quantity, order_type, price, trigger_price,
                         product) -> Optional[str]:
    """Why a hand-placed order is too large, or None.  Only new risk is limited: a CNC sell cannot open a short,
    and a sell within a verified long is an exit, which is always tried.  Cash has a rupee limit; F&O a stress
    loss against live capital.  A MARKET order is valued at the last price; if that cannot be read, new risk is
    refused rather than guessed.  So is any order whose price is missing, 0 or not a number: valued at 0 it would
    pass any limit (tracker OR3)."""
    side, kind = str(transaction_type or "").upper(), str(order_type or "").upper()
    if side == "SELL" and str(product).upper() == "CNC":
        return None
    if side == "SELL":
        try:
            if int(quantity) <= _long_quantity(kite, symbol, exchange, product):
                return None
        except Exception as exc:
            logger.warning("manual order: cannot read the long quantity of %s (%s); limited as new risk", symbol, exc)
    if kind == "MARKET":
        try:
            key = f"{exchange}:{symbol}"
            unit = float(kite.ltp([key])[key]["last_price"])
        except Exception as exc:
            return f"cannot value this MARKET order against the manual limit ({exc})"
    else:
        given = trigger_price if kind == "SL-M" else price
        try:
            unit = float(given) if given is not None else math.nan
        except (TypeError, ValueError):
            unit = math.nan
    if not (math.isfinite(unit) and unit > 0):
        return f"cannot value this {kind or 'order'} order against the manual limit (no usable price: {unit:g})"
    value = unit * float(quantity)
    if str(exchange or "").upper() in FO_EXCHANGES:
        return _manual_fo_refusal(symbol, side, value)
    if value > MANUAL_ORDER_MAX_VALUE_INR:
        return f"order value Rs {value:,.0f} is above the manual limit of Rs {MANUAL_ORDER_MAX_VALUE_INR:,.0f}"
    return None


AMO_VARIETY = "amo"          # after-market order: accepted while the market is closed, sent at the next open
REGULAR_VARIETY = "regular"


def order_variety_now() -> str:
    """``regular`` during NSE hours, ``amo`` otherwise (the engine decides after the close)."""
    return REGULAR_VARIETY if _is_nse_market_open() else AMO_VARIETY


#: Centurion places swing and positional trades only (owner's rule, 10 Oct 2026): Zerodha's
#: intraday product and its intraday-only varieties (cover, bracket) are refused on every path.
INTRADAY_PRODUCTS = frozenset({"MIS"})
INTRADAY_VARIETIES = frozenset({"co", "bo"})


def whole_share_refusal(quantity) -> Optional[str]:
    """Why ``quantity`` is not a positive whole number of shares, or None.

    NSE and BSE trade whole shares only.  Fractional shares exist for US
    stocks, which Centurion only advises on and never orders, so a fraction
    here is a bug upstream: refuse it rather than round it away.
    """
    try:
        q = float(quantity)
    except (TypeError, ValueError):
        return f"quantity {quantity!r} is not a number"
    if not math.isfinite(q) or not q.is_integer():
        return f"quantity {quantity!r}: NSE and BSE trade whole shares only"
    if q <= 0:
        return f"quantity {quantity!r} must be positive"
    return None


ORDER_TYPES = frozenset({"MARKET", "LIMIT", "SL", "SL-M"})


#: Kite Connect's ``market_protection`` on every MARKET and SL-M order: -1 is the automatic protection the system
#: applies under the exchanges' guidelines (kiteconnect's ``MARKET_PROTECTION_AUTO``).  Zerodha, 5 Nov 2026: API
#: MARKET and SL-M orders with protection 0 are rejected by the exchanges, as all algo orders must carry it.
MARKET_PROTECTION = -1
PROTECTED_ORDER_TYPES = frozenset({"MARKET", "SL-M"})


def amo_market_refusal(symbol, exchange, order_type, variety) -> Optional[str]:
    """Why an after-market order cannot be MARKET, or None: Zerodha blocks AMO MARKET orders on index options
    (5 Nov 2026), so one is refused here rather than at the broker."""
    name = str(symbol or "").upper()
    if (str(variety or "").lower() == AMO_VARIETY and str(order_type).upper() == "MARKET"
            and str(exchange or "").upper() in FO_EXCHANGES and name.startswith(INDEX_UNDERLYINGS)
            and name.endswith(("CE", "PE"))):
        return f"{name}: Zerodha blocks after-market MARKET orders on index options; send a LIMIT order"
    return None


def order_refusal(order_type, price=None, trigger_price=None) -> Optional[str]:
    """Why the order's type or prices cannot be sent, or None (tracker RB5): LIMIT and SL need a price, SL and SL-M a
    trigger, each a positive finite number.  Refused here rather than left for Kite to reject."""
    if order_type not in ORDER_TYPES:
        return f"order type {order_type!r} is not one of {sorted(ORDER_TYPES)}"
    needed = ((("price", price),) if order_type in ("LIMIT", "SL") else ()) + \
             ((("trigger price", trigger_price),) if order_type in ("SL", "SL-M") else ())
    for name, value in needed:
        try:
            ok = value is not None and math.isfinite(float(value)) and float(value) > 0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            return f"a {order_type} order needs a positive {name}, got {value!r}"
    return None


def _placed_with_tag(orders, tag) -> Optional[dict]:
    """The order in the book carrying ``tag`` at any stage short of rejection or cancellation, or None."""
    from kite_connect.trading.order_status import order_placed

    return next((o for o in orders if o.get("tag") == tag and order_placed(o.get("status"))), None)


def intraday_refusal(product, variety=REGULAR_VARIETY) -> Optional[str]:
    """Why an order is refused as intraday, or None when it may go (CNC delivery, NRML for F&O)."""
    if str(product or "").upper() in INTRADAY_PRODUCTS:
        return f"product {product} is intraday: Centurion places swing and positional trades only (CNC, or NRML for F&O)"
    if str(variety or "").lower() in INTRADAY_VARIETIES:
        return f"variety {variety} (cover/bracket) is intraday only: Centurion places swing and positional trades only"
    return None


def same_day_refusal(kite, symbol, exchange, transaction_type, product, variety=REGULAR_VARIETY) -> Optional[str]:
    """Why a delivery order would close or reverse a trade made today in the same stock, or None.

    Zerodha counts a buy and a sell of one stock on the same day as an intraday
    trade, whichever lots they touch.  Only a regular CNC order executes today
    (an after-market order executes at the next session; F&O legs are left to
    their own unwind rules).  Fails closed when today's positions cannot be
    read.  Kite itself still accepts such an order: the owner sells there.
    """
    if str(product or "").upper() != "CNC" or str(variety or "").lower() != REGULAR_VARIETY:
        return None
    side = str(transaction_type).upper()
    opposite = "buy_quantity" if side == "SELL" else "sell_quantity"
    try:
        day = (kite.positions() or {}).get("day", []) or []
    except Exception as exc:                              # noqa: BLE001 - refuse rather than guess
        return f"today's trades in {symbol} could not be read ({exc}): the order is refused; use Kite directly"
    done = sum(int(p.get(opposite) or 0) for p in day
               if p.get("tradingsymbol") == symbol and (p.get("exchange") or exchange) == exchange)
    if done:
        return (f"{symbol} was {'bought' if side == 'SELL' else 'sold'} today ({done} shares): this {side} would "
                "make an intraday trade. Centurion places swing and positional trades only; use Kite directly "
                "if it must happen today")
    return None


def place_order(kite, symbol, exchange, transaction_type, quantity,
                order_type="MARKET", product="CNC", price=None,
                trigger_price=None, validity="DAY", tag=None, is_exit=False,
                variety=REGULAR_VARIETY, dedupe=False, notify=True):
    """
    Place an order on Zerodha via Kite Connect.

    Parameters
    ----------
    kite : KiteConnect
        Authenticated Kite instance.
    symbol : str
        Trading symbol (e.g. ``"RELIANCE"``).
    exchange : str
        ``"NSE"`` or ``"BSE"``.
    transaction_type : str
        ``"BUY"`` or ``"SELL"``.
    quantity : int
        Number of shares.
    order_type : str
        ``"MARKET"``, ``"LIMIT"``, ``"SL"``, or ``"SL-M"``.
    product : str
        ``"CNC"`` (delivery) or ``"NRML"`` (F&O, carried overnight); ``"MIS"``
        (intraday) is refused, as are cover and bracket varieties
        (``intraday_refusal``) and a regular CNC order that would close or
        reverse today's trade in the same stock (``same_day_refusal``).
    price : float | None
        Required for LIMIT / SL orders.
    trigger_price : float | None
        Required for SL / SL-M orders.
    validity : str
        ``"DAY"`` or ``"IOC"``.
    is_exit : bool
        Marks a reduce-only exit (stop, rank exit, liquidation).  While the
        kill switch is active only ``SELL`` orders with ``is_exit=True`` are
        accepted; BUYs are always rejected.
    variety : str
        ``"regular"`` (market hours only) or ``"amo"``: an after-market order,
        accepted while the market is closed and released at the next open -
        what the engine's end-of-day session needs.  The market-hours guard
        applies to regular orders only.
    dedupe : bool
        Read the order book before the first send and return the order already
        carrying this tag instead of placing another (tracker RB5).  For callers
        that can repeat a request; the engine checks its own tags, so it stays
        off by default.  An unreadable book sends nothing (status ``UNKNOWN``).
    notify : bool
        Email this order's confirmation or failure.  The engine's batch passes
        False: its nightly report lists every order in one table (owner's ask,
        28 Dec 2026: 18 buys had sent 18 emails).

    Returns
    -------
    dict
        ``{"success": True, "order_id": "..."}`` on success, or
        ``{"success": False, "error": "..."}`` on failure.
    """
    send_email = _send_order_email if notify else (lambda *a, **k: None)
    # ── Whole shares only (no fractional shares on Indian exchanges) ──
    refusal = whole_share_refusal(quantity)
    if refusal:
        logger.error("Order refused for %s: %s", symbol, refusal)
        return {"success": False, "error": refusal}
    quantity = int(float(quantity))
    refusal = order_refusal(order_type, price, trigger_price)
    if refusal:
        logger.error("Order refused for %s: %s", symbol, refusal)
        return {"success": False, "error": refusal}

    # ── Swing and positional only: no intraday product, variety or same-day round trip ──
    refusal = (intraday_refusal(product, variety)
               or same_day_refusal(kite, symbol, exchange, transaction_type, product, variety))
    if refusal:
        logger.error("Order refused for %s: %s", symbol, refusal)
        return {"success": False, "error": refusal}

    # ── G2: KILL SWITCH — halt new risk, but never block reduce-only exits ──
    if is_kill_switch_active():
        allowed, reason = _kill_switch_allows(kite, symbol, exchange, transaction_type,
                                              quantity, product, is_exit)
        if not allowed:
            logger.critical("KILL SWITCH ACTIVE — rejecting %s %s x %s (%s)",
                            transaction_type, symbol, quantity, reason)
            return {"success": False, "error": reason}
        logger.warning("KILL SWITCH ACTIVE — allowing reduce-only exit SELL %s x %s",
                       symbol, quantity)

    # ── Circuit breaker check: new risk waits; an exit is always tried, as under the kill switch (RB7) ──
    if _order_circuit and not is_exit:
        state = _order_circuit.state
        if state == "OPEN":
            logger.error("Circuit breaker OPEN — rejecting order for %s", symbol)
            return {"success": False, "error": "Circuit breaker OPEN: Kite API consecutive failures detected. Halting orders for safety."}

    # ── Gap E fix: market hours guard ──
    # Block regular orders outside NSE hours (9:15 AM – 3:30 PM IST on trading days).
    # SL and SL-M orders placed by TradeMonitor are exempt (trigger-based), and
    # so are after-market orders, which exist for exactly this window.
    variety = str(variety or REGULAR_VARIETY).lower()
    if variety not in (REGULAR_VARIETY, AMO_VARIETY):
        return {"success": False, "error": f"unsupported order variety {variety!r}"}
    refusal = amo_market_refusal(symbol, exchange, order_type, variety)
    if refusal:
        logger.error("Order refused for %s: %s", symbol, refusal)
        return {"success": False, "error": refusal}
    if order_type not in ("SL", "SL-M") and variety != AMO_VARIETY:
        if not _is_nse_market_open():
            logger.warning("Order blocked for %s — NSE market is closed", symbol)
            return {"success": False, "error": "NSE market closed (9:15 AM – 3:30 PM IST on trading days); "
                                               "use variety='amo' after hours"}

    # Generate idempotency tag from order parameters (caller tag takes precedence)
    from kite_connect.trading.order_status import kite_tag

    if tag:
        idempotency_tag = kite_tag(tag)  # Kite: alphanumeric, max 20 chars (LN-T3)
    else:
        tag_seed = f"{symbol}:{exchange}:{transaction_type}:{quantity}:{order_type}:{price}:{int(time.time()//60)}"
        idempotency_tag = hashlib.sha256(tag_seed.encode()).hexdigest()[:20]

    expected_price = price  # Track for slippage measurement

    if dedupe:
        try:
            existing = _placed_with_tag(kite.orders() or [], idempotency_tag)
        except Exception as exc:
            msg = f"order status unknown: the order book could not be read before sending ({exc}); nothing was sent"
            logger.error("%s %s x %s (tag=%s): %s", transaction_type, symbol, quantity, idempotency_tag, msg)
            return {"success": False, "status": "UNKNOWN", "error": msg}
        if existing:
            logger.warning("Duplicate request for %s (tag=%s): the order already placed stands", symbol, idempotency_tag)
            return {"success": True, "order_id": existing.get("order_id"), "duplicate": True}

    for attempt in range(_MAX_RETRIES):
        try:
            # Before retry, check if previous attempt silently succeeded: an order at
            # any stage short of rejection counts, AMO REQ RECEIVED included (LN-T3).
            # If the book cannot be read the order may exist, so it is not re-sent.
            if attempt > 0:
                try:
                    orders = kite.orders() or []
                except Exception as exc:
                    msg = f"order status unknown: the order book could not be read before a retry ({exc}); check Kite"
                    logger.error("%s %s x %s (tag=%s): %s", transaction_type, symbol, quantity, idempotency_tag, msg)
                    _persist_to_db(symbol, exchange, transaction_type, int(quantity), order_type, product, price,
                                   success=False, error_msg=msg, status_text="UNKNOWN")
                    send_email(symbol, exchange, transaction_type, int(quantity), price or 0, "-",
                               "UNKNOWN", error=msg)
                    return {"success": False, "status": "UNKNOWN", "error": msg}
                existing = _placed_with_tag(orders, idempotency_tag)
                if existing:
                    logger.info("Idempotent duplicate detected for %s (tag=%s) — skipping retry", symbol, idempotency_tag)
                    return {"success": True, "order_id": existing.get("order_id")}

            params = dict(
                tradingsymbol=symbol,
                exchange=exchange,
                transaction_type=transaction_type,
                quantity=int(quantity),
                order_type=order_type,
                product=product,
                validity=validity,
                variety=variety,
                tag=idempotency_tag,
            )
            if order_type in ("LIMIT", "SL") and price is not None:
                params["price"] = float(price)
            if order_type in ("SL", "SL-M") and trigger_price is not None:
                params["trigger_price"] = float(trigger_price)
            if order_type in PROTECTED_ORDER_TYPES:
                params["market_protection"] = MARKET_PROTECTION

            _pace_orders()
            order_id = kite.place_order(**params)
            result = {"success": True, "order_id": order_id, "variety": variety}

            # For MARKET orders, try to get fill price from order history
            fill_price = price
            status_text = None
            filled_qty = None
            if order_type == "MARKET":
                try:
                    time.sleep(0.5)
                    history = kite.order_history(order_id)
                    if history:
                        last = history[-1]
                        fill_price = last.get("average_price") or price
                        status_text = last.get("status")
                        filled_qty = last.get("filled_quantity")
                except Exception:
                    pass

            # ── Slippage tracking ──
            slippage_bps = 0.0
            if expected_price and fill_price and expected_price > 0:
                slippage_bps = abs(fill_price - expected_price) / expected_price * 10000
                if slippage_bps > 5:  # > 5 bps slippage
                    logger.info(
                        "SLIPPAGE: %s %s expected=%.2f filled=%.2f slip=%.1f bps",
                        transaction_type, symbol, expected_price, fill_price, slippage_bps,
                    )
            result["slippage_bps"] = round(slippage_bps, 2)
            result["expected_price"] = expected_price
            result["fill_price"] = fill_price

            _persist_to_db(symbol, exchange, transaction_type, int(quantity),
                           order_type, product, fill_price, order_id=order_id,
                           success=True, fill_price=fill_price, filled_qty=filled_qty,
                           status_text=status_text, slippage_bps=slippage_bps)
            send_email(symbol, exchange, transaction_type, int(quantity),
                       fill_price or price or 0, str(order_id),
                       status_text or "PLACED")
            if _order_circuit:
                _order_circuit._on_success()
            return result

        except kite_exceptions.InputException as e:
            # Non-retryable: bad input
            result = {"success": False, "error": f"Invalid input: {e}"}
            _persist_to_db(symbol, exchange, transaction_type, int(quantity),
                           order_type, product, price, success=False, error_msg=str(e))
            send_email(symbol, exchange, transaction_type, int(quantity),
                       price or 0, "-", "FAILED", error=str(e))
            return result
        except kite_exceptions.TokenException as e:
            # Non-retryable: session expired
            return {"success": False, "error": f"Session expired: {e}"}
        except kite_exceptions.OrderException as e:
            # Non-retryable: exchange rejection
            result = {"success": False, "error": f"Order rejected: {e}"}
            _persist_to_db(symbol, exchange, transaction_type, int(quantity),
                           order_type, product, price, success=False, error_msg=str(e))
            send_email(symbol, exchange, transaction_type, int(quantity),
                       price or 0, "-", "REJECTED", error=str(e))
            return result
        except Exception as e:
            # Retryable: network/transient errors
            if _order_circuit:
                _order_circuit._on_failure()
            if attempt < _MAX_RETRIES - 1:
                wait = _BACKOFF_SECONDS[attempt]
                logger.warning(
                    "Order attempt %d/%d failed for %s: %s — retrying in %ds",
                    attempt + 1, _MAX_RETRIES, symbol, e, wait,
                )
                time.sleep(wait)
                continue
            # The last attempt failed too, but it may have reached the exchange: its answer is what got lost (RB5)
            time.sleep(_BACKOFF_SECONDS[attempt])
            try:
                existing = _placed_with_tag(kite.orders() or [], idempotency_tag)
            except Exception as exc:
                msg = f"order status unknown: the last attempt failed ({e}) and the book could not be read ({exc}); check Kite"
                logger.error("%s %s x %s (tag=%s): %s", transaction_type, symbol, quantity, idempotency_tag, msg)
                _persist_to_db(symbol, exchange, transaction_type, int(quantity), order_type, product, price,
                               success=False, error_msg=msg, status_text="UNKNOWN")
                send_email(symbol, exchange, transaction_type, int(quantity), price or 0, "-",
                           "UNKNOWN", error=msg)
                return {"success": False, "status": "UNKNOWN", "error": msg}
            if existing:
                logger.warning("The last attempt for %s failed but the order is in the book (tag=%s)", symbol, idempotency_tag)
                return {"success": True, "order_id": existing.get("order_id")}
            result = {"success": False, "error": str(e)}
            _persist_to_db(symbol, exchange, transaction_type, int(quantity),
                           order_type, product, price, success=False, error_msg=str(e))
            send_email(symbol, exchange, transaction_type, int(quantity),
                       price or 0, "-", "FAILED", error=str(e))
            return result

    return {"success": False, "error": "Max retries exhausted"}


def _persist_to_db(symbol, exchange, side, quantity, order_type, product,
                   price, order_id=None, success=True, error_msg=None,
                   fill_price=None, filled_qty=None, status_text=None,
                   slippage_bps=0.0):
    """Best-effort persist of every order to the database."""
    try:
        import sys, os
        _root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from database.service import DatabaseService
        db = DatabaseService()
        db.save_single_order(
            symbol=symbol, exchange=exchange, side=side,
            quantity=quantity, order_type=order_type, product=product,
            price=price or 0, order_id=str(order_id) if order_id else None,
            success=success, error_msg=error_msg,
            fill_price=fill_price, filled_qty=filled_qty,
            status_text=status_text,
        )
    except Exception as exc:                              # RB5: the audit record of a real order was lost: say so
        logger.warning("Order DB persist failed (non-fatal): %s", exc,
                       extra=book_detail(f"Order DB persist failed ({type(exc).__name__})"))

    # T3-4: Persist slippage to analytics log for aggregate tracking
    if slippage_bps > 0 and success:
        try:
            import json, os
            from datetime import datetime
            _data_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "data",
            )
            os.makedirs(_data_dir, exist_ok=True)
            slip_path = os.path.join(_data_dir, "slippage_log.jsonl")
            entry = {
                "ts": datetime.now().isoformat(),
                "symbol": symbol,
                "side": side,
                "qty": quantity,
                "expected": price,
                "filled": fill_price,
                "slippage_bps": round(slippage_bps, 2),
            }
            with open(slip_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass  # Non-critical


def _send_order_email(symbol, exchange, side, quantity, price, order_id,
                      status, error=None):
    """Best-effort email notification for every order."""
    try:
        import sys, os
        _root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from services.notifications.manager import NotificationManager
        NotificationManager().email_order_confirmation(
            symbol=symbol, side=side, quantity=quantity,
            entry_price=price, fill_price=price,
            order_id=order_id, status=status,
            exchange=exchange, error=error,
        )
    except Exception as exc:
        logger.debug("Order email failed (non-fatal): %s", exc)


# ── Order Book & Positions ─────────────────────────────────────

def get_order_book(kite):
    """Return the full order book for the current session."""
    try:
        return kite.orders() or []
    except Exception:
        return []


def get_positions(kite):
    """Return net positions dict with 'net' and 'day' keys."""
    try:
        return kite.positions()
    except Exception:
        return {"net": [], "day": []}


def get_holdings(kite):
    """Return current portfolio holdings."""
    try:
        return kite.holdings() or []
    except Exception:
        return []


def get_account_equity(kite, fallback=None):
    """Return ``(equity_inr, source)`` from the live Kite account.

    equity = equity-segment net margin (cash + collateral) + market value of
    CNC holdings.  Falls back to ``fallback`` (e.g. the configured capital)
    with a logged warning when Kite data is unavailable.
    """
    if kite is not None:
        try:
            margins = kite.margins("equity") or {}
            net = margins.get("net")
            if net is None:
                net = (margins.get("available") or {}).get("cash", 0.0)
            holdings_value = 0.0
            for h in (kite.holdings() or []):
                qty = int(h.get("quantity", 0) or 0) + int(h.get("t1_quantity", 0) or 0)
                price = float(h.get("last_price") or h.get("close_price") or 0.0)
                holdings_value += qty * price
            equity = float(net or 0.0) + holdings_value
            if equity > 0:
                return equity, "kite"
            logger.warning("Kite account equity computed as %.0f — using fallback", equity)
        except Exception as exc:
            logger.warning("Kite account equity unavailable (%s) — using fallback", exc)
    if fallback is None:
        return 0.0, "unavailable"
    logger.warning("Using configured capital ₹%.0f as equity fallback", float(fallback))
    return float(fallback), "config_fallback"


def cancel_order(kite, order_id, variety="regular"):
    """Cancel a pending order."""
    try:
        _pace_orders()
        kite.cancel_order(variety=variety, order_id=order_id)
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}


#: The tags Centurion's own BUYs carry: the engine's (NE<yymmdd>B<symbol>), the web app's (m + 19 hex), a TWAP or VWAP
#: slice's and ``place_order``'s default (20 hex).  An order placed on Kite itself carries none of them.
_OWN_BUY_TAG = re.compile(r"NE\d{6}B\w+|m[0-9a-f]{19}|[TV]WAP\d+|[0-9a-f]{20}")


def _drainable(order) -> bool:
    """A cash-equity BUY of Centurion's still working at the broker.  An option leg stays: it may be a hedge."""
    from kite_connect.trading.order_status import order_terminal

    return (str(order.get("transaction_type") or "").upper() == "BUY"
            and str(order.get("exchange") or "").upper() in ("NSE", "BSE")
            and not order_terminal(order.get("status"))
            and _OWN_BUY_TAG.fullmatch(str(order.get("tag") or "")) is not None)


def drain_buys(kite, dry_run=False) -> dict:
    """Cancel Centurion's BUYs still working at the broker, then read the book back until none is left (tracker RB6).

    The kill switch refuses new buys, but a BUY already queued for the open would still execute.  Sells (exits), GTT
    stops and orders placed on Kite itself are left alone.  The last read decides the result, never a cancel's reply:
    ``status`` is CLEAR (nothing left), LEFT (``left`` names the symbols), UNKNOWN (the book could not be read, so a
    buy may still execute) or CHECKED (``dry_run``: nothing sent, ``left`` is what a drain would cancel).  ``filled``
    names the orders that executed, wholly or partly, before the cancel reached them: those shares are held.
    """
    from kite_connect.trading.order_status import order_failed

    seen, error = {}, None
    for attempt in range(_MAX_RETRIES + 1):               # the last pass only reads the book back
        try:
            book = kite.orders() or []
        except Exception as exc:
            return {"status": "UNKNOWN", "found": len(seen), "cancelled": 0, "left": [], "filled": [],
                    "error": f"the order book could not be read ({exc})"}
        working = [o for o in book if _drainable(o)]
        seen.update({o.get("order_id"): o for o in working})
        if dry_run or not working or attempt == _MAX_RETRIES:
            break
        for o in working:
            error = cancel_order(kite, o.get("order_id"), o.get("variety") or REGULAR_VARIETY).get("error") or error
        time.sleep(_BACKOFF_SECONDS[attempt])
    latest = {i: next((o for o in book if o.get("order_id") == i), row) for i, row in seen.items()}
    return {"status": "CHECKED" if dry_run else "LEFT" if working else "CLEAR", "found": len(seen),
            "cancelled": sum(order_failed(o.get("status")) for o in latest.values()),
            "left": sorted(str(o.get("tradingsymbol")) for o in working),
            "filled": sorted(str(o.get("tradingsymbol")) for o in latest.values() if int(o.get("filled_quantity") or 0)),
            "error": error}


def modify_order(kite, order_id, trigger_price=None, price=None, variety="regular"):
    """Modify an existing order (SL price update, etc.)."""
    try:
        params = {"variety": variety, "order_id": order_id}
        if trigger_price is not None:
            params["trigger_price"] = float(trigger_price)
        if price is not None:
            params["price"] = float(price)
        _pace_orders()
        kite.modify_order(**params)
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}


def get_circuit_breaker_status() -> dict:
    """Return current state of the Kite API circuit breaker."""
    if not _order_circuit:
        return {"enabled": False}
    return {
        "enabled": True,
        "state": _order_circuit.state,
        "failures": _order_circuit._failures,
        "threshold": _order_circuit.failure_threshold,
        "reset_timeout_s": _order_circuit.reset_timeout,
    }


def reset_circuit_breaker():
    """Manually reset the circuit breaker to CLOSED state."""
    if _order_circuit:
        _order_circuit.reset()
        logger.info("Kite order circuit breaker manually reset")
