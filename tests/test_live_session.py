"""The live session (kite_connect/trading/live_session.py): the book the session plans from, its stops, what
happened to yesterday's orders, and the checks that run before any order."""
from __future__ import annotations

import pandas as pd
import pytest


DAY, EVE, DP = "2026-11-13", "2026-11-12", 15.93
BUY = {"symbol": "INFY", "side": "BUY", "status": "FILLED", "quantity": 10, "fill_price": 1000.0}


def _ledger(**over) -> dict:
    return {"capital": 300_000.0, "cash": 100_000.0, "positions": {}, "entries": {}, "stops": {}, "stop_basis": {},
            "symbols": [], "session": EVE, **over}


def _cost(value: float, side: str, day: str = DAY, symbol: str = "INFY") -> float:
    from nse_engine.costs import statutory_cost

    return statutory_cost(value, side, pd.Timestamp(day), DP, symbol=symbol)


# ── step 1: the ledger and its fills ────────────────────────────

def test_the_ledger_follows_its_fills_and_books_a_session_once():
    from kite_connect.trading.live_session import SOURCE_EXTERNAL, apply_fills

    led = apply_fills(_ledger(), [BUY], DAY, DP, planned_stops={"INFY": (900.0, [EVE, 1010.0])})
    assert led["positions"] == {"INFY": 10} and led["entries"] == {"INFY": DAY} and led["stops"] == {"INFY": 900.0}
    assert led["stop_basis"] == {"INFY": [EVE, 1010.0]} and led["symbols"] == ["INFY"] and led["session"] == DAY
    assert led["cash"] == pytest.approx(100_000 - 10_000 - _cost(10_000, "BUY"))
    assert apply_fills(led, [BUY], DAY, DP) is led                        # the same session: its fills are already in
    part = apply_fills(led, [{**BUY, "side": "SELL", "quantity": 4, "fill_price": 1100.0}], "2026-11-16", DP)
    assert part["positions"] == {"INFY": 6} and part["entries"] == {"INFY": DAY} and part["stops"] == {"INFY": 900.0}
    assert part["cash"] == pytest.approx(led["cash"] + 4_400 - _cost(4_400, "SELL", "2026-11-16"))
    by_hand = {**BUY, "side": "SELL", "quantity": 50, "fill_price": 1100.0, "source": SOURCE_EXTERNAL}
    out = apply_fills(part, [by_hand], "2026-11-17", DP)                  # a sale is capped at the six held
    assert out["positions"] == out["entries"] == out["stops"] == out["stop_basis"] == {}
    assert out["cash"] == pytest.approx(part["cash"] + 6_600 - _cost(6_600, "SELL", "2026-11-17"))
    assert out["recent_stops"] == {"INFY": "2026-11-17"} and out["symbols"] == ["INFY"]


def test_a_stop_out_starts_its_cooldown_and_old_ones_are_dropped():
    from kite_connect.trading.live_session import apply_fills

    held = _ledger(positions={"INFY": 6}, entries={"INFY": EVE}, stops={"INFY": 900.0})
    stop = {**BUY, "side": "SELL", "quantity": 6, "fill_price": 890.0, "reason": "exit:stop", "decision_date": DAY}
    led = apply_fills(held, [stop], "2026-11-16", DP)
    assert led["recent_stops"] == {"INFY": DAY}                           # from the session the stop was hit
    assert apply_fills(led, [], "2026-12-13", DP)["recent_stops"] == {"INFY": DAY}
    assert apply_fills(led, [], "2026-12-14", DP)["recent_stops"] == {}   # past the thirty days kept
    ignored = [{**BUY, "status": "REJECTED"}, {**BUY, "quantity": 0}, {**BUY, "side": "SELL", "symbol": "TCS"}]
    same = apply_fills(_ledger(), ignored, DAY, DP)
    assert same["positions"] == {} and same["cash"] == 100_000.0
    kept = apply_fills(_ledger(), [BUY], DAY, DP, once=False)             # a correction: the session marker stays
    assert kept["session"] == EVE and kept["positions"] == {"INFY": 10}


def test_a_split_or_bonus_rebases_the_ledger_once_and_a_dividend_is_income(monkeypatch):
    from kite_connect.trading import book_events
    from kite_connect.trading.live_session import apply_ledger_events

    events = {"INFY": {"share_factor": 0.5, "share_keys": ["INFY|bonus|2026-11-13"], "inferred": [], "other": [],
                       "dividends": [(DAY, 8.0, "INFY|div|2026-11-13")]},
              "TCS": {"share_factor": 1.0, "share_keys": [], "inferred": [], "other": ["rights 1:10"], "dividends": []}}
    monkeypatch.setattr(book_events, "events_between", lambda data, symbols, after, upto: events)
    led = _ledger(positions={"INFY": 10, "TCS": 3}, personal={"INFY": 7, "TCS": 2})
    notes, income, rows = apply_ledger_events(led, None, DAY)
    assert income == 80.0 and led["positions"] == {"INFY": 20, "TCS": 3} and led["cash"] == 100_000.0
    assert led["personal"] == {"INFY": 14, "TCS": 2}                      # your shares split alike (HOLD1)
    assert led["ca_pending"] == {"INFY": {"ex_date": DAY, "quantity": 20, "personal_before": 7}}
    assert notes == ["corporate action INFY: factor 0.5, 10 -> 20 shares",
                     "corporate action TCS with no share change (rights/demerger/price): rights 1:10"]
    assert [(r["symbol"], r["requested_qty"], r["quantity"], r["source"]) for r in rows] == [
        ("INFY", 10, 10, "corporate_action"), ("INFY", 10, 20, "corporate_action")]
    again = apply_ledger_events(led, None, DAY)                           # each event once
    assert again[1] == 0.0 and again[2] == [] and led["positions"] == {"INFY": 20, "TCS": 3}
    assert apply_ledger_events(_ledger(), None, DAY) == ([], 0.0, [])     # nothing held
    assert apply_ledger_events(_ledger(positions={"INFY": 1}, session=""), None, DAY) == ([], 0.0, [])


def test_a_close_down_10_percent_says_whether_it_traded_down_or_may_be_an_unrecorded_split():
    """24 Dec 2026: RATNAVEER fell to its lower circuit on 22 Dec and was locked there on 23 Dec, and the alert read
    it as an unrecorded split.  An action takes effect at the open; a fall during the session, or a session locked
    at a lower-circuit band, is trading.  Prices as NSE printed them (BOSCHLTD's 20:1 split and bonus, 23 Dec)."""
    from types import SimpleNamespace

    from kite_connect.trading.book_events import unrecorded_gaps

    days = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23"])
    bars = {"RATNAVEER": [(514.55, 514.55, 514.55), (516.70, 411.65, 411.65), (329.35, 329.35, 329.35)],
            "BOSCHLTD": [(59_350.0, 56_165.0, 56_600.0), (57_540.0, 54_735.0, 54_735.0), (3_275.0, 2_765.0, 3_270.0)]}

    def frame(i):
        return pd.DataFrame({s: [b[i] for b in v] for s, v in bars.items()}, index=days)

    close = frame(2)
    data = SimpleNamespace(close_unadj=close, close=close / 2, high=frame(0) / 2, low=frame(1) / 2)   # any adjustment
    held = ["RATNAVEER", "BOSCHLTD"]
    assert unrecorded_gaps(data, held, "2026-12-22", "2026-12-23", {}) == [
        "RATNAVEER 411.65 -> 329.35 (a real fall: locked at the lower circuit)",
        "BOSCHLTD 54,735.00 -> 3,270.00 (an unrecorded split?)"]
    assert unrecorded_gaps(data, held, "2026-12-21", "2026-12-23", {"BOSCHLTD": {}}) == [
        "RATNAVEER 514.55 -> 329.35 (a real fall: fell during the session and locked at the lower circuit)"]
    assert unrecorded_gaps(SimpleNamespace(close_unadj=close), ["RATNAVEER"], "2026-12-22", "2026-12-23", {}) == [
        "RATNAVEER 411.65 -> 329.35 (an unrecorded split?)"]                # no session prices: it cannot tell


def test_a_renamed_stock_moves_in_the_ledger_once_and_two_names_are_never_merged():
    from kite_connect.trading.live_session import rekey_ledger

    led = {"positions": {"OLD": 10, "A": 5, "B": 5}, "entries": {"OLD": "2026-11-02"}, "stops": {"OLD": 90.0},
           "stop_basis": {"OLD": ["2026-11-02", 100.0]}, "symbols": ["OLD", "A", "B"], "personal": {"OLD": 3}}
    notes = rekey_ledger(led, {"OLD": "NEW", "A": "B", "GONE": "X", "B": "B"})
    assert led["positions"] == {"NEW": 10, "A": 5, "B": 5} and led["entries"] == {"NEW": "2026-11-02"}
    assert led["personal"] == {"NEW": 3}                                  # yours move with it (HOLD1)
    assert led["stops"] == {"NEW": 90.0} and led["stop_basis"] == {"NEW": ["2026-11-02", 100.0]}
    assert led["symbols"] == ["OLD", "A", "B", "NEW"]                     # the old name stays in scope for its GTT
    assert len(notes) == 2 and notes[0].startswith("A is now B, but the ledger holds both: not merged")
    assert notes[1].startswith("OLD is now NEW")
    assert rekey_ledger(led, {"OLD": "NEW"}) == []


def test_a_stop_follows_the_datas_adjustment_and_a_second_run_changes_nothing():
    from kite_connect.trading.live_session import rescale_stops

    close = pd.DataFrame({"INFY": [500.0, 505.0], "TCS": [3000.0, 3010.0]}, index=pd.to_datetime([EVE, DAY]))
    led = {"stops": {"INFY": 900.0, "TCS": 2700.0, "GONE": 10.0},
           "stop_basis": {"INFY": [EVE, 1000.0], "TCS": [EVE, 3000.0], "GONE": [EVE, 10.0], "TCS2": ["2020-01-01", 5.0]}}
    assert rescale_stops(led, close) == {"INFY": 0.5}                     # a 1:1 bonus since the stop was set
    assert led["stops"] == {"INFY": 450.0, "TCS": 2700.0, "GONE": 10.0} and led["stop_basis"]["INFY"] == [EVE, 500.0]
    assert rescale_stops(led, close) == {}


# ── step 2: what happened to yesterday's orders ─────────────────

def test_fill_rows_carry_the_cost_against_the_open_and_kites_reason():
    from kite_connect.trading.live_session import SOURCE_ENGINE, fills_from_outcomes

    outcomes = [
        {"symbol": "INFY", "side": "BUY", "filled": 10, "average_price": 1010.0, "tag": "T1", "order_id": "1",
         "quantity": 10, "outcome": "complete"},
        {"symbol": "TCS", "side": "SELL", "filled": 2, "average_price": 2970.0, "tag": "T2", "order_id": "2",
         "quantity": 5, "outcome": "partial"},
        {"symbol": "HDFCBANK", "side": "BUY", "filled": 0, "tag": "T3", "order_id": "3", "quantity": 4,
         "outcome": "rejected", "error": "Insufficient funds. Required margin is 5000"},
        {"symbol": "ITC", "side": "BUY", "filled": 0, "tag": "T4", "order_id": "4", "quantity": 1, "outcome": "cancelled"},
        {"status": "unknown", "symbol": "SBIN"}]
    placed = {"T1": {"ref_price": 1000.0, "reason": "entry"}, "T2": {"ref_price": 3000.0, "reason": "exit:stop"}}
    rows = fills_from_outcomes(outcomes, placed, DAY, EVE, {"INFY": 1000.0, "TCS": 3000.0}, DP)
    assert [(r["symbol"], r["status"], r["quantity"], r["requested_qty"]) for r in rows] == [
        ("INFY", "FILLED", 10, 10), ("TCS", "FILLED", 2, 5), ("HDFCBANK", "REJECTED", 0, 4), ("ITC", "CANCELLED", 0, 1)]
    assert all(r["source"] == SOURCE_ENGINE and r["session_date"] == DAY and r["decision_date"] == EVE for r in rows)
    assert rows[0]["impact_bps"] == 100.0 and rows[1]["impact_bps"] == 100.0       # paid above, sold below, the open
    assert rows[0]["costs_inr"] == round(_cost(10_100, "BUY") + 101.0, 2)
    assert rows[1]["costs_inr"] == round(_cost(5_940, "SELL", symbol="TCS") + 59.4, 2)
    assert rows[0]["note"] == "complete (entry)" and rows[1]["note"] == "partial 2/5 (exit:stop)"
    assert rows[1]["reason"] == "exit:stop" and rows[2]["costs_inr"] == 0.0
    assert rows[2]["note"].startswith("rejected: Insufficient funds. Required margin is 5000 (")


def test_a_sale_the_engine_did_not_place_is_booked_with_what_it_filled():
    from kite_connect.trading.live_session import SOURCE_EXTERNAL, external_sells

    def order(**over):
        return {"order_id": "1", "tradingsymbol": "INFY", "transaction_type": "SELL", "product": "CNC", "quantity": 10,
                "filled_quantity": 10, "average_price": 1100.0, "status": "COMPLETE", "tag": "", "trigger_price": 1105.0,
                **over}

    book = [order(),
            order(order_id="2", tradingsymbol="HFCL-BE", filled_quantity=4, status="CANCELLED", average_price=80.0),
            order(order_id="3", tag="NE261113SINFY"), order(order_id="4", transaction_type="BUY"),
            order(order_id="5", product="MIS"), order(order_id="6", status="OPEN"),
            order(order_id="7", filled_quantity=0, status="CANCELLED"), order(order_id="8", tradingsymbol="TCS")]
    rows = external_sells(book, {"INFY", "HFCL"}, DAY, DP)
    assert [(r["order_id"], r["symbol"], r["quantity"], r["fill_price"]) for r in rows] == [
        ("1", "INFY", 10, 1100.0), ("2", "HFCL", 4, 80.0)]                # a part fill sold what it filled (LS2)
    assert all(r["source"] == SOURCE_EXTERNAL and r["side"] == "SELL" and r["status"] == "FILLED" for r in rows)
    assert rows[0]["costs_inr"] == round(_cost(11_000, "SELL"), 2) and rows[0]["ref_price"] == 1105.0
    assert external_sells(None, {"INFY"}, DAY, DP) == []


@pytest.mark.lesson("L-HOLD1", pattern="F1", date="2026-11-30", source="HOLD1",
                    summary="The live book shares the owner's Kite account, and an outside sale of a stock both held "
                            "was booked as the book's: the owner's shares are now tracked apart")
def test_your_own_trades_are_kept_apart_from_the_books_by_order_and_quantity():
    """HOLD1: your shares of a stock the book also holds.  The engine's tagged orders are not here; a stop GTT's
    sale is the book's; any other sale is yours up to your quantity, only the rest the book's; a buy is yours.
    With the GTT history unread every outside sale of a book stock is the book's, as before HOLD1."""
    from kite_connect.trading.live_session import book_view, external_sells, split_outside

    def order(oid, sym, side, qty, **over):
        return {"order_id": oid, "tradingsymbol": sym, "transaction_type": side, "product": "CNC", "quantity": qty,
                "filled_quantity": qty, "average_price": 100.0, "status": "COMPLETE", "tag": "", **over}

    book = [order("1", "INFY", "SELL", 4),                               # within your 7: yours
            order("2", "INFY", "SELL", 5),                               # 3 of yours left: 2 out of the book's
            order("3", "TCS", "SELL", 6),                                # its stop GTT's order: the book's
            order("4", "TCS", "BUY", 2),                                 # yours
            order("5", "INFY", "SELL", 10, tag="NE261113SINFY"),         # the engine's own
            order("6", "SBIN", "SELL", 3),                               # not a book stock: yours
            order("7", "HFCL", "BUY", 5, product="MIS"),                 # intraday: never held
            order("8", "INFY", "BUY", 1, status="REJECTED", filled_quantity=0)]
    yours, share = split_outside(book, {"INFY", "TCS"}, {"INFY": 7, "SBIN": 5}, {"3"})
    assert yours == {"TCS": 2, "SBIN": 2} and share == {"2": 2, "3": 6}
    rows = external_sells(book, {"INFY", "TCS"}, DAY, DP, share)
    assert [(r["order_id"], r["symbol"], r["quantity"]) for r in rows] == [("2", "INFY", 2), ("3", "TCS", 6)]
    assert rows[0]["note"].endswith("; 3 of the 5 sold were yours")
    assert rows[0]["costs_inr"] == round(_cost(200, "SELL"), 2)
    assert split_outside(book, {"INFY", "TCS"}, {"INFY": 7}, None) == ({"INFY": 7, "TCS": 2}, {"1": 4, "2": 5, "3": 6})
    assert len(external_sells(book, {"INFY", "TCS"}, DAY, DP)) == 3      # untracked: every outside sale whole
    view = book_view({"INFY": {"quantity": 12, "avg_price": 90.0}, "TCS": {"quantity": 4}}, {"INFY": 2, "TCS": 9})
    assert view == {"INFY": {"quantity": 10, "avg_price": 90.0}, "TCS": {"quantity": 0}}
    # a 1:1 bonus, the book's 10 -> 20 and yours 2 -> 4: until the credit the book never counts yours as its own
    bonus = {"INFY": {"quantity": 20, "personal_before": 2}}
    assert book_view({"INFY": {"quantity": 12}}, {"INFY": 4}, bonus) == {"INFY": {"quantity": 8}}    # not credited
    assert book_view({"INFY": {"quantity": 24}}, {"INFY": 4}, bonus) == {"INFY": {"quantity": 20}}   # credited
    merge = {"INFY": {"quantity": 5, "personal_before": 4}}                     # a 2:1 consolidation: yours 4 -> 2
    assert book_view({"INFY": {"quantity": 14}}, {"INFY": 2}, merge) == {"INFY": {"quantity": 10}}


def test_a_missed_session_is_explained_from_the_pending_orders_and_the_stops():
    """LN-T6: Kite's order book lasts a day, so after a session nobody ran the broker's quantities are explained
    by the orders left pending and the stop GTTs that triggered; what is left is named, never guessed."""
    from types import SimpleNamespace

    from kite_connect.trading.live_session import SOURCE_ENGINE, SOURCE_EXTERNAL, reconcile_missed

    dates = pd.to_datetime([EVE, DAY, "2026-11-16"])
    view = SimpleNamespace(dates=dates, open=pd.DataFrame(
        {"NEW": [100.0, 102.0, 104.0], "ADD": [200.0, 198.0, 210.0], "OUT": [50.0, 49.0, 48.0],
         "STOP": [300.0, 280.0, 290.0], "LOST": [10.0, 10.0, 10.0]}, index=dates))
    led = _ledger(positions={"ADD": 10, "OUT": 20, "STOP": 5, "LOST": 7})
    pending = [{"symbol": "NEW", "side": "BUY", "quantity": 8, "limit_price": 101.0, "decision_date": EVE, "tag": "T1"},
               {"symbol": "ADD", "side": "BUY", "quantity": 5, "limit_price": 199.0, "decision_date": EVE, "tag": "T2"},
               {"symbol": "OUT", "side": "SELL", "quantity": 20, "limit_price": 47.0, "decision_date": EVE, "tag": "T3"},
               {"symbol": "LATE", "side": "BUY", "quantity": 3, "limit_price": 9.0, "decision_date": "2026-11-16"}]
    gtts = [{"symbol": "STOP", "updated_at": f"{DAY} 10:00:00", "trigger": 285.0, "limit": 279.0, "quantity": 5, "id": 77}]
    broker = {"NEW": 8, "ADD": 15, "OUT": 0, "STOP": 0, "LOST": 4}
    rows, entries, cooldown, unexplained = reconcile_missed(led, pending, broker, {"NEW": 101.5}, gtts, view,
                                                            "2026-11-16", DP)
    assert [(r["symbol"], r["side"], r["quantity"], r["fill_price"], r["session_date"], r["source"]) for r in rows] == [
        ("ADD", "BUY", 5, 198.0, DAY, SOURCE_ENGINE),                     # the open, under its limit
        ("NEW", "BUY", 8, 101.5, DAY, SOURCE_ENGINE),                     # a new name: the broker's average price
        ("OUT", "SELL", 20, 49.0, DAY, SOURCE_ENGINE),                    # the open, above its limit
        ("STOP", "SELL", 5, 280.0, DAY, SOURCE_EXTERNAL)]                 # a gap under the trigger: the open
    assert entries == {"ADD": DAY, "NEW": DAY}
    assert cooldown == {"STOP": pd.Timestamp(DAY), "LOST": pd.Timestamp("2026-11-16")}
    assert unexplained == ["LOST: the ledger holds 7, the broker 4 (-3 unexplained)"]
    assert rows[3]["note"] == "GTT stop 77 triggered on a missed session"
    assert rows[2]["costs_inr"] == round(_cost(980.0, "SELL", symbol="OUT"), 2)
    quiet = reconcile_missed(_ledger(positions={"ADD": 10}), [], {"ADD": 10}, {}, [], view, "2026-11-16", DP)
    assert quiet == ([], {}, {}, [])


def test_a_manual_reconcile_sets_the_quantity_and_books_the_difference():
    from kite_connect.trading.live_session import manual_reconcile

    led = _ledger(positions={"INFY": 10}, entries={"INFY": "2026-11-02"}, cash=1_000.0)
    out, rows = manual_reconcile(led, {"INFY": (6, 1100.0), "TCS": (2, 3000.0), "SAME": (0, 5.0)}, DAY, DP)
    assert out["positions"] == {"INFY": 6, "TCS": 2} and out["session"] == EVE and led["positions"] == {"INFY": 10}
    assert [(r["symbol"], r["side"], r["quantity"], r["fill_price"]) for r in rows] == [
        ("INFY", "SELL", 4, 1100.0), ("TCS", "BUY", 2, 3000.0)]
    assert out["cash"] == pytest.approx(1_000 + 4_400 - _cost(4_400, "SELL") - 6_000 - _cost(6_000, "BUY", symbol="TCS"))
    assert out["entries"] == {"INFY": "2026-11-02", "TCS": DAY} and "personal_check" not in out
    tracked, _ = manual_reconcile({**led, "personal": {"INFY": 2}}, {"INFY": (6, 1100.0)}, DAY, DP)
    assert tracked["personal_check"] == ["INFY"] and tracked["personal"] == {"INFY": 2}   # re-read next session


def test_a_rerun_starts_with_the_reconciles_mark_the_first_run_used_up():
    """RER1 (1 Jan 2027): the 30 Dec re-run restarted from yours before the first run, but the first run had used up
    the 29 Dec reconcile's mark: a stock you also hold lost your share, and the book counted it as its own."""
    from kite_connect.trading.live_session import manual_reconcile, personal_start

    led, _ = manual_reconcile(_ledger(positions={"INFY": 3}, personal={"TCS": 5}), {"INFY": (3, 1500.0)}, EVE, DP)
    assert personal_start(led, DAY) == {"TCS": 5} and led["personal_check"] == ["INFY"]       # the first run
    led["personal"] = {"TCS": 5, "INFY": 24}
    led.pop("personal_check")                                          # as the first run leaves the ledger
    assert personal_start(led, DAY) == {"TCS": 5}                      # the re-run: where the first run started,
    assert led["personal_check"] == ["INFY"]                           # and INFY read from the broker again
    led.pop("personal_check")
    assert personal_start(led, "2026-11-16") == {"TCS": 5, "INFY": 24} and "personal_check" not in led   # next night
    assert led["personal_prev"] == {"session": "2026-11-16", "personal": {"TCS": 5, "INFY": 24}}


# ── step 3: the book at the close ───────────────────────────────

def test_the_book_is_marked_at_the_close_or_at_cost_when_there_is_none():
    from kite_connect.trading.live_session import mark_book

    holdings = {"INFY": {"quantity": 10, "avg_price": 1000.0, "stop_price": 900.0},
                "NOBAR": {"quantity": 2, "avg_price": 50.0}, "NAN": {"quantity": 1, "avg_price": 20.0}}
    marked = mark_book(holdings, 500.0, pd.Series({"INFY": 1100.0, "NAN": float("nan")}))
    assert marked["equity"] == 11_620.0 and marked["cash"] == 500.0 and marked["invested"] == 11_120.0
    assert marked["positions"]["INFY"] == {"quantity": 10, "close": 1100.0, "value": 11_000.0, "stop": 900.0}
    assert marked["positions"]["NOBAR"]["close"] == 50.0 and marked["positions"]["NAN"]["close"] == 20.0
    assert mark_book({}, 500.0, pd.Series(dtype=float)) == {"equity": 500.0, "cash": 500.0, "invested": 0.0, "positions": {}}


def test_the_snapshot_row_measures_the_day_against_the_last_session_only():
    from kite_connect.trading.live_session import snapshot_row

    marked = {"equity": 294_500.0, "cash": 500.0, "invested": 294_000.0, "positions": {"INFY": {"quantity": 1}}}
    history = pd.Series([300_000.0, 310_000.0], index=pd.to_datetime(["2026-11-11", EVE]))
    row = snapshot_row(DAY, marked, history, 300_000.0, 2)
    assert (row["date"], row["equity"], row["cash"], row["open_positions"], row["closed_today"]) == (
        DAY, 294_500.0, 500.0, 1, 2)
    assert (row["day_pnl"], row["cumulative_pnl"], row["cumulative_pnl_pct"], row["max_drawdown_pct"]) == (
        -15_500.0, -5_500.0, -1.833, 5.0)
    rerun = pd.concat([history, pd.Series([1.0], index=pd.to_datetime([DAY]))])      # the day's own earlier row
    assert snapshot_row(DAY, marked, rerun, 300_000.0, 2) == row
    first = snapshot_row(DAY, marked, pd.Series(dtype="float64", index=pd.DatetimeIndex([])), 300_000.0, 0)
    assert first["day_pnl"] == -5_500.0 and first["max_drawdown_pct"] == 0.0


@pytest.mark.parametrize("sessions_left,sold", [(3, [4, 1]), (2, [5, 2]), (1, [10, 3]), (0, [10, 3])])
def test_a_disconnect_sells_in_equal_parts_and_everything_on_the_last_session(sessions_left, sold):
    from kite_connect.trading.live_session import unwind_orders

    holdings = {"TCS": {"quantity": 3}, "INFY": {"quantity": 10}, "NOBAR": {"quantity": 5}, "NAN": {"quantity": 5}}
    orders, unpriced = unwind_orders(holdings, pd.Series({"INFY": 1000.0, "TCS": 3000.0, "NAN": float("nan")}),
                                     sessions_left)
    assert [(o.symbol, o.side, o.quantity, o.reason) for o in orders] == [
        ("INFY", "SELL", sold[0], "exit:disconnect"), ("TCS", "SELL", sold[1], "exit:disconnect")]
    assert unpriced == ["NAN", "NOBAR"] and all(o.limit_price < o.ref_price for o in orders)
    assert [(o.current_qty, o.target_qty) for o in orders] == [(10, 10 - sold[0]), (3, 3 - sold[1])]


# ── the checks before any order ─────────────────────────────────

@pytest.mark.lesson("L-LS2", pattern="F1", date="2026-10-10", source="LS2",
                    summary="A recorded dry run wrote the live book's ledger and its session marker")
def test_a_dry_run_is_never_recorded():
    from kite_connect.trading.live_session import run_live_session

    with pytest.raises(ValueError, match="never recorded"):
        run_live_session(object(), dry_run=True, record=True)


@pytest.mark.lesson("L-AL4", pattern="F1", date="2026-10-10", source="AL4",
                    summary="A stop sell that Kite rejected was reported as a missing GTT, without Kite's reason")
def test_a_stop_sell_that_failed_is_named_while_the_broker_still_holds_the_stock():
    from kite_connect.trading.live_session import failed_stop_sells

    day = "2026-11-13"
    gtt = {"symbol": "INFY", "status": "triggered", "quantity": 4, "trigger": 1100.0,
           "raw": {"updated_at": f"{day} 10:02:00"}, "order_result": {"order_id": "1", "status": "success"}}
    sell = {"order_id": "1", "tradingsymbol": "INFY", "transaction_type": "SELL", "product": "CNC", "quantity": 4,
            "status": "REJECTED", "status_message": "Insufficient holdings", "tag": ""}
    line = failed_stop_sells([gtt], [sell], {"INFY"}, {"INFY": 4}, day)["INFY"]
    assert line.startswith("STOP SELL NOT DONE: INFY x4 trigger 1,100.00 - Kite REJECTED: Insufficient holdings")
    assert failed_stop_sells([gtt], [sell], {"INFY"}, {"INFY": 0}, day) == {}      # the engine's exit sold it first
    assert failed_stop_sells([gtt], [sell], {"INFY"}, {"INFY": 4}, "2026-11-16") == {}   # another day's
    assert failed_stop_sells([gtt], [sell], {"TCS"}, {"INFY": 4}, day) == {}       # not the ledger's stock
    by_hand = {**sell, "order_id": "9"}
    assert "placed outside the engine" in failed_stop_sells([], [by_hand], {"INFY"}, {"INFY": 4}, day)["INFY"]
    assert failed_stop_sells([], [{**by_hand, "tag": "NE261113SINFY"}], {"INFY"}, {"INFY": 4}, day) == {}
    assert failed_stop_sells([], [by_hand], {"INFY"}, {"INFY": 4}, day, {"INFY": 4}) == {}     # within yours (HOLD1)
    assert "outside the engine" in failed_stop_sells([], [by_hand], {"INFY"}, {"INFY": 4}, day, {"INFY": 3})["INFY"]


@pytest.mark.lesson("L-LNT33", pattern="F2", date="2026-10-13", source="LN-T33",
                    summary="A late backup run tested an expired Kite login before asking whether the session had run")
def test_a_backup_run_asks_whether_the_session_ran_before_it_tests_the_login():
    import inspect

    from kite_connect.trading import live_session as ls

    class Book:
        def read_state(self):
            return {ls.LIVE_DRY_LAST_SESSION_KEY: "2026-10-12"}

    assert ls._already_ran(Book(), True, "2026-10-12")
    assert not ls._already_ran(Book(), False, "2026-10-12") and not ls._already_ran(Book(), True, "2026-10-13")
    assert not ls._already_ran(Book(), True, None)
    source = inspect.getsource(ls.main)
    assert 0 < source.index("_already_ran(") < source.index("kite_from_stored_token(")


@pytest.mark.lesson("L-LS1", pattern="F1", date="2026-10-10", source="LS1",
                    summary="A live position whose stop GTT was gone, unreadable or left low was never stopped out")
def test_a_live_stop_is_never_lowered_and_never_dropped():
    from kite_connect.trading.live_session import scoped_book

    names = ("LOW", "GONE", "UNREAD", "HIGHER")
    ledger = {"positions": dict.fromkeys(names, 10), "entries": dict.fromkeys(names, "2026-11-02"),
              "stops": dict.fromkeys(names, 100.0), "cash": 1_000.0, "session": "2026-11-13"}
    held = {"quantity": 10, "avg_price": 120.0}
    broker = {"LOW": {**held, "stop_price": 95.0},                        # a GTT the broker did not raise
              "GONE": {**held, "stop_price": None},                       # triggered without a sale, expired or deleted
              "UNREAD": {**held, "stop_price": None, "stops_unknown": True},
              "HIGHER": {**held, "stop_price": 104.0}}
    critical = []
    holdings, cash, alerts = scoped_book(ledger, broker, 5_000.0, critical=critical)
    assert {s: h["stop_price"] for s, h in holdings.items()} == {"LOW": 100.0, "GONE": 100.0, "UNREAD": 100.0, "HIGHER": 104.0}
    assert all(h["entry_date"] == "2026-11-02" and h["quantity"] == 10 for h in holdings.values()) and cash == 1_000.0
    assert any(a.startswith("LOW: the broker's stop GTT 95.00 is below the book's last stop 100.00") for a in alerts)
    assert [a.split(":")[0] for a in critical] == ["GONE", "UNREAD"]      # the two that need the owner today


# ── the scheduled run: live_session.main ────────────────────────

class _StateBook:
    """The live book's state and fills, in memory."""

    def __init__(self, **state):
        self.state, self.fills = dict(state), []

    def read_state(self):
        return dict(self.state)

    def sync_state(self, values):
        self.state.update(values)
        return True

    def sync_fills(self, rows):
        self.fills += list(rows)
        return True


@pytest.fixture
def night(monkeypatch):
    """The 19:00 job's surroundings: a book, the store's session, a Kite login, and what main() would start."""
    from types import SimpleNamespace

    from kite_connect.auth import daily_login as dl
    from kite_connect.trading import live_session as ls, public_log

    n = SimpleNamespace(ls=ls, book=_StateBook(), kite=object(), accepted=True, sessions=[], skips=[], logins=0,
                        egress=("140.238.1.1", True))

    def stored_login(book, key=None):
        n.logins += 1
        return n.kite

    def run(kite, **kw):
        n.sessions.append(kw)
        return {"session": DAY, "mode": "dry_run" if kw["dry_run"] else "live", "fills": [1, 2], "results": [1],
                "alerts": ["INFY: something private"]}

    monkeypatch.setattr(public_log, "install_public_log_filter", lambda: None)
    monkeypatch.setattr(ls, "live_book", lambda schema=None: n.book)
    monkeypatch.setattr(ls, "_store_session", lambda as_of=None: DAY)
    monkeypatch.setattr(ls, "_login_accepted", lambda kite: n.accepted)
    monkeypatch.setattr(ls, "_email_skip", lambda message, label="": n.skips.append(message))
    monkeypatch.setattr(ls, "run_live_session", run)
    monkeypatch.setattr(dl, "kite_from_stored_token", stored_login)
    monkeypatch.setattr(dl, "check_egress", lambda proxy: n.egress)
    monkeypatch.delenv(dl.ENV_PROXY, raising=False)
    return n


def test_a_session_that_already_ran_starts_nothing_and_asks_kite_nothing(night, capsys):
    night.book.state[night.ls.LIVE_DRY_LAST_SESSION_KEY] = DAY
    assert night.ls.main(["--stored-token", "--dry-run"]) == 0
    assert night.logins == 0 and night.sessions == [] and night.skips == []
    assert '"skipped": "already ran"' in capsys.readouterr().out


def test_the_dry_run_and_the_live_run_keep_separate_markers(night, monkeypatch):
    from kite_connect.auth import daily_login as dl

    night.book.state[night.ls.LIVE_DRY_LAST_SESSION_KEY] = DAY            # tonight's dry run is done
    monkeypatch.setenv(dl.ENV_PROXY, "http://10.0.0.1:3128")
    assert night.ls.main(["--stored-token"]) == 0                         # the live session has not run
    assert len(night.sessions) == 1 and night.sessions[0]["dry_run"] is False


def test_no_login_skips_the_session_and_emails_once_however_many_backups_run(night, capsys):
    night.kite = None
    for _ in range(3):                                                    # the 19:00 run and two backup crons
        assert night.ls.main(["--stored-token", "--dry-run"]) == 0
    assert night.sessions == [] and len(night.skips) == 1
    assert night.skips[0].startswith("No Kite login today, so the live session was skipped: no orders were placed.")
    assert night.book.state[night.ls.LIVE_SKIP_NOTIFIED_KEY] == DAY
    assert capsys.readouterr().out.count("GTT stops stay active at Zerodha") == 3
    quiet = _StateBook()
    night.book = quiet
    assert night.ls.main(["--stored-token", "--dry-run", "--no-email"]) == 0
    assert len(night.skips) == 1 and quiet.state == {}                    # --no-email: nothing sent, nothing marked


def test_a_login_kite_no_longer_accepts_is_a_skip_with_its_own_words(night):
    night.accepted = False
    assert night.ls.main(["--stored-token", "--dry-run"]) == 0
    assert night.sessions == [] and night.skips[0].startswith("Kite rejected today's login")


def test_real_orders_need_the_registered_static_ip(night, monkeypatch):
    from kite_connect.auth import daily_login as dl

    with pytest.raises(SystemExit, match="real orders need CENTURION_KITE_PROXY"):
        night.ls.main(["--stored-token"])                                 # live, no proxy
    monkeypatch.setenv(dl.ENV_PROXY, "http://10.0.0.1:3128")
    monkeypatch.setenv(dl.ENV_STATIC_IP, "140.238.1.1")
    night.egress = ("8.8.8.8", False)
    with pytest.raises(SystemExit, match="real orders refused: egress IP 8.8.8.8 is not the IP registered"):
        night.ls.main(["--stored-token"])
    assert night.sessions == []
    assert night.ls.main(["--stored-token", "--dry-run"]) == 0            # a dry run goes on and says so
    notes = night.sessions[0]["extra_notes"]
    assert notes[0] == "Kite calls through the static-IP proxy, egress IP 8.8.8.8" and notes[1].startswith("WARNING: egress IP")


def test_the_scheduled_run_starts_one_session_and_prints_counts_only(night, capsys, monkeypatch):
    from kite_connect.auth import daily_login as dl

    monkeypatch.setenv(dl.ENV_PROXY, "http://10.0.0.1:3128")
    assert night.ls.main(["--stored-token", "--capital", "300000"]) == 0
    (kw,) = night.sessions
    assert kw["dry_run"] is False and kw["once_per_session"] is True and kw["book"] is night.book
    assert kw["capital"] == 300_000.0 and kw["email"] is True and kw["label"] == "" and kw["unwind_sessions"] == 0
    out = capsys.readouterr().out
    assert '"fills": 2' in out and '"alerts": 1' in out and "INFY" not in out     # the Actions log is public


def test_a_manual_reconcile_from_the_command_line_books_the_difference(night, capsys):
    import json

    night.book.state[night.ls.LIVE_LEDGER_KEY] = json.dumps(_ledger(positions={"INFY": 10}, entries={"INFY": EVE}))
    assert night.ls.main(["--reconcile", "INFY=6@1100", "tcs=2@3000"]) == 0
    led = json.loads(night.book.state[night.ls.LIVE_LEDGER_KEY])
    assert led["positions"] == {"INFY": 6, "TCS": 2} and len(night.book.fills) == 2 and night.logins == 0
    assert '"positions": {"INFY": 6, "TCS": 2}' in capsys.readouterr().out
    for bad in ("INFY", "INFY=x@5", "INFY=-1@5", "INFY=5@0", "INFY=5@nan", "INFY=5@inf"):
        with pytest.raises(SystemExit):
            night.ls.main(["--reconcile", bad])
    assert json.loads(night.book.state[night.ls.LIVE_LEDGER_KEY])["positions"] == {"INFY": 6, "TCS": 2}


def test_a_manual_reconcile_that_could_not_save_fails_and_says_so(night, capsys, monkeypatch):
    """29 Dec 2026: the owner's reconcile printed its usual answer while Neon refused the write (the book only logs
    a warning), so it looked saved and the alert came back the next night.  A refused write now fails the command,
    with no answer on stdout; refused fill rows leave the ledger untouched."""
    import json

    before = json.dumps(_ledger(positions={"INFY": 10, "SAILIFE": 3}, entries={"INFY": EVE}, personal={}))
    night.book.state[night.ls.LIVE_LEDGER_KEY] = before
    monkeypatch.setattr(night.book, "sync_state", lambda values: False)
    assert night.ls.main(["--reconcile", "SAILIFE=3@2229.6"]) == 1         # nothing to book: only the ledger write
    out, err = capsys.readouterr()
    assert out == "" and "RECONCILE NOT SAVED: the ledger could not be written." in err
    monkeypatch.setattr(night.book, "sync_fills", lambda rows: False)
    assert night.ls.main(["--reconcile", "INFY=6@1100"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "fill rows could not be written" in err
    assert night.book.state[night.ls.LIVE_LEDGER_KEY] == before and night.book.fills == []


def test_a_kept_ledger_is_put_back_by_when_it_was_written_and_the_one_it_replaces_is_kept(night, capsys,
                                                                                            monkeypatch, tmp_path):
    """NTS1: a bad ledger write (a bug, a wrong reconcile) is undone from the kept copies, never by hand in SQL."""
    import json

    from conftest import _sqlite_book

    book = _sqlite_book(tmp_path)
    monkeypatch.setattr(night.ls, "live_book", lambda schema=None: book)
    key = night.ls.LIVE_LEDGER_KEY
    older, good, bad = (json.dumps(_ledger(positions={"INFY": q})) for q in (5, 10, 99))
    assert book.sync_state({key: older}) and book.sync_state({key: good}) and book.sync_state({key: bad})
    written = book.read_state_history(key)[0]["updated_at"]
    assert night.ls.main(["--restore-ledger", "1999-01-01"]) == 1                   # names no kept copy
    assert "RESTORE NOT DONE: 0 kept ledgers" in capsys.readouterr().err
    assert night.ls.main(["--restore-ledger", written[:4]]) == 1                    # the year names both copies
    assert "RESTORE NOT DONE: 2 kept ledgers" in capsys.readouterr().err and book.read_state()[key] == bad
    with pytest.raises(SystemExit):
        night.ls.main(["--restore-ledger", "  "])
    assert night.ls.main(["--restore-ledger", written]) == 0
    assert book.read_state()[key] == good and json.loads(capsys.readouterr().out)["positions"] == 1
    assert [h["value"] for h in book.read_state_history(key)][:2] == [bad, good]   # the undone one is kept in turn
    monkeypatch.setattr(book, "sync_state", lambda values: False)
    assert night.ls.main(["--restore-ledger", written]) == 1
    assert "RESTORE NOT SAVED" in capsys.readouterr().err and book.read_state()[key] == good


def test_only_the_last_live_session_can_be_set_to_run_again_and_its_open_orders_are_named(night, capsys,
                                                                                            monkeypatch):
    """HX1 (30 Dec 2026): a session run on a wrong broker view is run again after the fix, which rewrites its
    snapshot; the orders it sent are named, to cancel in Kite first, since the re-run's own replace them."""
    import json

    ls, state = night.ls, night.book.state
    state[ls.LIVE_LAST_SESSION_KEY] = DAY
    state[ls.LIVE_ORDERS_KEY] = json.dumps({"decision_date": DAY, "orders": [
        {"tag": "NE1", "symbol": "NYKAA", "side": "SELL", "quantity": 16, "status": "PLACED"},
        {"tag": "NE2", "symbol": "INFY", "side": "BUY", "quantity": 3, "status": "FAILED"}]})
    assert ls.main(["--rerun-session", "1999-01-01"]) == 1                     # not the last session
    assert "RE-RUN NOT SET: the last live session is " + DAY in capsys.readouterr().err
    write = night.book.sync_state
    monkeypatch.setattr(night.book, "sync_state", lambda values: False)
    assert ls.main(["--rerun-session", DAY]) == 1 and state[ls.LIVE_LAST_SESSION_KEY] == DAY
    out, err = capsys.readouterr()
    assert out == "" and "the next run still skips" in err
    monkeypatch.setattr(night.book, "sync_state", write)
    assert ls.main(["--rerun-session", f" {DAY} "]) == 0 and state[ls.LIVE_LAST_SESSION_KEY] == ""
    assert json.loads(capsys.readouterr().out) == {"rerun": DAY, "cancel_in_kite_first": ["SELL NYKAA x16"]}
    assert ls.main(["--rerun-session", DAY]) == 1                              # set once: nothing left to re-run


def test_clearing_the_step_down_needs_a_reason(night, capsys):
    from nse_engine.capital_ladder import MC_STEP_DOWN_KEY

    night.book.state[MC_STEP_DOWN_KEY] = "2026-11-12"
    with pytest.raises(SystemExit):
        night.ls.main(["--clear-mc-step-down", "  "])
    assert night.book.state[MC_STEP_DOWN_KEY] == "2026-11-12"
    assert night.ls.main(["--clear-mc-step-down", "reviewed with the owner"]) == 0
    assert night.book.state[MC_STEP_DOWN_KEY] == "" and '"cleared": true' in capsys.readouterr().out


def test_a_step_down_clear_that_could_not_save_fails_and_says_so(night, capsys, monkeypatch):
    """Same silent write as the reconcile's (RC1, 29 Dec 2026): a refused clear printed "cleared", and rule D kept
    blocking buys.  It now fails, with no answer on stdout."""
    from nse_engine.capital_ladder import MC_STEP_DOWN_KEY

    night.book.state[MC_STEP_DOWN_KEY] = "2026-11-12"
    monkeypatch.setattr(night.book, "sync_state", lambda values: False)
    assert night.ls.main(["--clear-mc-step-down", "reviewed with the owner"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "STEP-DOWN NOT CLEARED" in err
    assert night.book.state[MC_STEP_DOWN_KEY] == "2026-11-12"


# ── the ladder, rule D and the session's record ─────────────────

@pytest.fixture
def rule_d(monkeypatch):
    """Rule D's surroundings: the breach streak it reads and the kill switch it sets."""
    from types import SimpleNamespace

    from kite_connect.trading import kill_switch
    from nse_engine import capital_ladder as cl, mc_bands

    n = SimpleNamespace(streak={"tripped": False, "streak": 12}, switched=[], switch_error=None, cl=cl)

    def set_switch(on, reason, by=""):
        if n.switch_error:
            raise n.switch_error
        n.switched.append((on, reason, by))

    def streak(history, bands, book):
        if isinstance(n.streak, Exception):
            raise n.streak
        return n.streak

    monkeypatch.setattr(mc_bands, "load", lambda: {})
    monkeypatch.setattr(cl, "mc_breach_streak", streak)
    monkeypatch.setattr(cl, "mc_line", lambda res: f"MC floor: {res['streak']} sessions below the 5th percentile")
    monkeypatch.setattr(kill_switch, "set_switch", set_switch)
    return n


def _report():
    return {"session": DAY, "notes": [], "alerts": []}


def test_rule_d_steps_the_book_down_once_and_only_the_owner_clears_it(rule_d):
    from kite_connect.trading.live_session import _mc_rule_d

    history, ahead, report = pd.Series(dtype="float64"), {}, _report()
    assert _mc_rule_d({}, history, ahead, report) is None and ahead == {} and rule_d.switched == []
    assert report["notes"] == ["MC floor: 12 sessions below the 5th percentile"] and report["alerts"] == []
    rule_d.streak = {"tripped": True, "streak": 60}
    report = _report()
    msg = _mc_rule_d({}, history, ahead, report)
    assert msg.startswith("RULE D STEP DOWN TO PAPER: MC floor: 60 sessions") and report["alerts"] == [msg]
    assert "new buys refused, exits and stops still go" in msg
    assert rule_d.switched == [(True, "rule D: MC floor: 60 sessions below the 5th percentile", "rule D (capital ladder)")]
    import json

    latch = json.loads(ahead[rule_d.cl.MC_STEP_DOWN_KEY])
    assert (latch["session"], latch["streak"]) == (DAY, 60)
    again, report = {}, _report()                                         # the next night: latched, said once
    assert _mc_rule_d({rule_d.cl.MC_STEP_DOWN_KEY: ahead[rule_d.cl.MC_STEP_DOWN_KEY]}, history, again, report) is None
    assert again == {} and report["alerts"] == [] and len(rule_d.switched) == 1


def test_rule_d_never_stops_a_session_and_says_when_the_switch_could_not_be_set(rule_d):
    from kite_connect.trading.live_session import _mc_rule_d

    rule_d.streak, rule_d.switch_error = {"tripped": True, "streak": 61}, ConnectionError("neon down")
    ahead, report = {}, _report()
    msg = _mc_rule_d({}, pd.Series(dtype="float64"), ahead, report)
    assert "The kill switch could NOT be set (neon down): turn it on by hand now." in msg
    assert rule_d.cl.MC_STEP_DOWN_KEY in ahead                            # the latch still holds the book in paper
    rule_d.streak = FileNotFoundError("config/mc_bands.json")
    ahead, report = {}, _report()
    assert _mc_rule_d({}, pd.Series(dtype="float64"), ahead, report) is None and ahead == {}
    assert report["notes"] == ["rule D (MC floor) unavailable: config/mc_bands.json"]


def test_the_ladders_flows_are_read_from_the_snapshots_and_bad_rows_count_as_none():
    from kite_connect.trading.live_session import _equity_and_flows

    snaps = pd.DataFrame({"date": ["2026-11-11", "2026-11-12T19:05:00", "2026-11-13"],
                          "equity": [300_000.0, 301_000.0, 603_000.0],
                          "snapshot_json": ['{"mode": "live"}', "not json", '{"flow": 300000}']})
    eq, flows = _equity_and_flows(snaps)
    assert eq.tolist() == [300_000.0, 301_000.0, 603_000.0] and flows.tolist() == [0.0, 0.0, 300_000.0]
    for empty in (None, snaps.iloc[:0]):
        eq, flows = _equity_and_flows(empty)
        assert eq.empty and flows.empty


def test_the_sessions_row_says_what_was_done_and_what_would_have_been():
    from types import SimpleNamespace

    from kite_connect.trading.live_session import _session_row

    plan = SimpleNamespace(notes=["rebalance_day"], buys=[1, 2], sells=[1], stop_instructions=[1, 2, 3], skipped=[1],
                           shift_multiplier=0.5, drawdown_state="halt", drawdown_pct=0.16)
    report = {"session": DAY, "mode": "live dry run", "notes": ["n1"], "alerts": ["a1"], "external": [{"x": 1}],
              "fills": [{"status": "FILLED"}, {"status": "CANCELLED"}, {"status": "REJECTED"}]}
    row = _session_row(report, plan, {"cash": 500.0}, {"equity": 294_500.0, "open_positions": 4}, [1, 2, 3])
    assert row["outcome"] == "[live dry run] 1 filled at the open, 2 not filled; would place 3 order(s)"
    assert (row["planned_buys"], row["planned_sells"], row["queued"], row["filled"], row["cancelled"]) == (2, 1, 3, 1, 2)
    assert (row["stops_triggered"], row["stops_armed"], row["skipped"], row["rebalance_day"]) == (1, 3, 1, True)
    assert (row["shift_multiplier"], row["drawdown_state"], row["drawdown_pct"], row["notes"]) == (0.5, "halt", 0.16, "n1; a1")
    idle = _session_row({**report, "mode": "live"}, None, {"cash": 500.0}, {"equity": 1.0, "open_positions": 0}, [])
    assert idle["outcome"] == "[live] no plan" and idle["planned_buys"] == 0 and idle["shift_multiplier"] == 1.0
    long = _session_row({**report, "notes": ["x" * 600]}, plan, {"cash": 500.0}, {"equity": 1.0, "open_positions": 0}, [])
    assert long["notes"] == "x" * 600 + "; a1"                         # alerts in full, never cut (RER1)


def test_each_sessions_orders_are_kept_for_good_with_the_limit_sent_and_kites_answer():
    """``live_orders`` is replaced every session and Kite's order book lasts a day; LX1 reads the log (28 Nov)."""
    from kite_connect.trading.live_session import LIVE_ORDERS_LOG_PREFIX, orders_records

    sent = [
        {"tag": "NE261228BINFY", "symbol": "INFY", "side": "BUY", "quantity": 10, "reason": "entry",
         "limit_price": 1010.0, "status": "PLACED", "success": True, "order_id": "261228000001", "limit_note": ""},
        {"tag": "NE261228STCS", "symbol": "TCS", "side": "SELL", "quantity": 3, "reason": "exit",
         "limit_price": 3402.5, "status": "NOT_SENT", "success": False, "error": "SESSION CAP: SELL above the holding",
         "limit_note": "TCS sell limit set at the lower circuit"},
        {"tag": "NE261228BITC", "symbol": "ITC", "side": "BUY", "quantity": 4, "reason": "entry", "limit_price": 404.0,
         "status": "DUPLICATE", "success": False, "error": "duplicate (already placed today)"}]
    doc, log = orders_records("2026-12-28", sent, {"INFY": 1000.0, "TCS": 3580.0, "ITC": 400.0},
                              {"INFY": 920.0, "ITC": 370.0})
    assert list(doc["orders"][0]) == ["tag", "symbol", "side", "quantity", "reason", "limit_price", "ref_price",
                                      "stop_price", "status", "placed_at"]   # what step 2 reads; the time for LEM3
    assert [(o["status"], o["ref_price"], o["stop_price"]) for o in doc["orders"]] == [
        ("PLACED", 1000.0, 920.0), ("NOT_SENT", 3580.0, None), ("PLACED", 400.0, 370.0)]
    assert log["decision_date"] == doc["decision_date"] == "2026-12-28"
    assert [(o["limit_price"], o["status"], o["order_id"], o["error"]) for o in log["orders"]] == [
        (1010.0, "PLACED", "261228000001", None), (3402.5, "NOT_SENT", None, "SESSION CAP: SELL above the holding"),
        (404.0, "DUPLICATE", None, "duplicate (already placed today)")]
    assert log["orders"][1]["limit_note"] == "TCS sell limit set at the lower circuit"
    assert len(LIVE_ORDERS_LOG_PREFIX + "2026-12-28") <= 64                       # the state table's key column


def test_each_nights_fills_are_priced_by_kites_charges_api_and_kept_with_the_request():
    """LX1 (U51): Zerodha's own charges for the night's filled orders, asked once in the order book's terms (the
    quantity filled, at its average price) and kept, request beside answer, whatever Kite says."""
    import json

    from kite_connect.trading.live_session import LIVE_CHARGES_LOG_PREFIX, broker_charges

    def order(**over):
        return {"order_id": "1", "exchange": "NSE", "tradingsymbol": "INFY", "transaction_type": "BUY",
                "variety": "amo", "product": "CNC", "order_type": "LIMIT", "quantity": 10, "filled_quantity": 10,
                "average_price": 1001.5, "status": "COMPLETE", **over}

    book = [order(), order(order_id="2", tradingsymbol="HFCL-BE", transaction_type="SELL", variety="regular",
                           quantity=8, filled_quantity=6, average_price=80.0, status="CANCELLED"),
            order(order_id="3", filled_quantity=0, status="REJECTED"), order(order_id="4", tradingsymbol="TCS")]
    fills = [{"order_id": "1", "status": "FILLED", "quantity": 10},
             {"order_id": "2", "status": "FILLED", "quantity": 4},               # 2 of the 6 sold were yours (HOLD1)
             {"order_id": "3", "status": "REJECTED", "quantity": 0}, {"order_id": "9", "status": "FILLED", "quantity": 5}]

    class Kite:
        def __init__(self, answer):
            self.answer, self.asked = answer, []

        def get_virtual_contract_note(self, params):
            self.asked.append(params)
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer(params)

    def echo(params):
        return [{"tradingsymbol": p["tradingsymbol"], "transaction_type": p["transaction_type"],
                 "quantity": p["quantity"], "charges": {"total": 1.25}} for p in params]

    kite = Kite(echo)
    doc = broker_charges(kite, book, fills)
    assert len(kite.asked) == 1 and json.loads(json.dumps(doc)) == doc
    assert [(q["order_id"], q["tradingsymbol"], q["transaction_type"], q["variety"], q["quantity"], q["average_price"])
            for q in doc["request"]] == [("1", "INFY", "BUY", "amo", 10, 1001.5), ("2", "HFCL-BE", "SELL", "regular", 6, 80.0)]
    assert doc["answer"] == echo(doc["request"]) and "error" not in doc and "mismatch" not in doc
    assert broker_charges(Kite(lambda ps: echo(ps)[::-1]), book, fills)["mismatch"] == ["1", "2"]
    assert broker_charges(Kite(lambda ps: echo(ps)[:1]), book, fills)["error"].startswith("1 answers for 2 orders")
    odd = broker_charges(Kite(lambda ps: [{"quantity": "ten"}, {}]), book, fills)        # another shape: kept, never raised
    assert odd["error"].startswith("answer not checked") and odd["answer"] == [{"quantity": "ten"}, {}]
    down = broker_charges(Kite(RuntimeError("Kite unreachable")), book, fills)
    assert down["error"] == "RuntimeError: Kite unreachable" and down["request"] == doc["request"] and "answer" not in down
    nothing = Kite(echo)
    assert broker_charges(nothing, book, fills[2:3]) is None and broker_charges(nothing, None, fills) is None
    assert nothing.asked == [] and len(LIVE_CHARGES_LOG_PREFIX + "2026-12-29") <= 64


def test_the_nightly_reference_is_kept_per_session_and_never_rewritten():
    """LX1 (U51): each night re-runs live's reference over the whole window; a store fix or RF1's new cost model
    must not change what live was judged against, so each session's record is written once."""
    import json
    from types import SimpleNamespace

    from kite_connect.trading.live_session import LIVE_REFERENCE_LOG_PREFIX, reference_log
    from nse_engine.costs import COST_MODEL_VERSION

    days = pd.to_datetime(["2026-12-28", "2026-12-29", "2026-12-30"])
    trades = pd.DataFrame([{"date": days[1], "symbol": "INFY", "side": "BUY", "quantity": 10, "price": 1001.23456,
                            "value_inr": 10_012.3456, "cost_inr": 12.5, "reason": "rebalance", "requested_quantity": 10}])
    kept = reference_log(SimpleNamespace(returns=pd.Series([0.0, -0.002, 0.004], index=days), trades=trades), {},
                         "679cbd0c", 300_000.0)
    assert sorted(kept) == [LIVE_REFERENCE_LOG_PREFIX + d for d in ("2026-12-28", "2026-12-29", "2026-12-30")]
    rec = json.loads(kept[LIVE_REFERENCE_LOG_PREFIX + "2026-12-29"])
    assert (rec["return"], rec["config_hash"], rec["cost_model"], rec["capital"]) == (
        -0.002, "679cbd0c", COST_MODEL_VERSION, 300_000.0)
    assert rec["trades"] == [{"symbol": "INFY", "side": "BUY", "quantity": 10, "price": 1001.2346, "cost_inr": 12.5,
                              "reason": "rebalance"}]
    assert json.loads(kept[LIVE_REFERENCE_LOG_PREFIX + "2026-12-30"])["trades"] == []
    rerun = SimpleNamespace(returns=pd.Series([0.0, -0.003, 0.005, 0.001], index=days.append(pd.DatetimeIndex(["2026-12-31"]))),
                            trades=trades.iloc[:0])                              # the same window, re-priced
    assert list(reference_log(rerun, kept, "679cbd0c", 300_000.0)) == [LIVE_REFERENCE_LOG_PREFIX + "2026-12-31"]


def test_the_ladder_decides_every_night_with_or_without_a_gate(panel, monkeypatch):
    """The live G4 needs a reference backtest; when it cannot be made the ladder still decides, and holds."""
    from types import SimpleNamespace

    from kite_connect.trading.live_session import ENV_LIVE_CAPITAL, LIVE_REFERENCE_LOG_PREFIX, _ladder_step
    from nse_engine.config import EngineConfig

    monkeypatch.delenv(ENV_LIVE_CAPITAL, raising=False)
    dates = panel.dates
    cfg = EngineConfig().replace(start=str(dates[300].date()), end=str(dates[-1].date()),
                                 **{"universe.top_n_liquid": 40, "universe.min_history_days": 60,
                                    "universe.liquidity_lookback_days": 40, "universe.min_median_value_inr": 0.0,
                                    "universe.min_price_inr": 0.0})
    session = dates[-1]
    history = pd.Series([300_000.0, 300_600.0, 299_900.0, 301_200.0, 302_000.0], index=dates[-6:-1])
    empty = pd.DataFrame()
    book = SimpleNamespace(read_fills=lambda since_epoch=True, strict=False: empty,
                           read_sessions=lambda since_epoch=True, strict=False: empty)
    ex = SimpleNamespace(drawdown_decision=lambda day, equity: (None, None))
    ledger, marked = {"capital": 300_000.0}, {"equity": 302_500.0}
    dep = SimpleNamespace(reference_config=lambda: cfg, engine=cfg)
    kept: dict = {}
    decision, gate, lstate = _ladder_step(ex, panel, panel, dep, ledger, {}, book, session, history, marked, keep=kept)
    assert gate is not None and "model_reference" in gate and "gap_band" in gate
    assert lstate.since == session.date().isoformat() and decision is not None
    assert sorted(kept) == [LIVE_REFERENCE_LOG_PREFIX + d.date().isoformat() for d in dates[-6:]]   # LX1: the reference kept
    again: dict = {}
    _ladder_step(ex, panel, panel, dep, ledger, kept, book, session, history, marked, keep=again)
    assert again == {}                                                    # written once

    def no_reference():
        raise RuntimeError("no reference configuration")

    held, no_gate, _ = _ladder_step(ex, panel, panel, SimpleNamespace(reference_config=no_reference, engine=cfg),
                                    ledger, {}, book, session, history, marked)
    assert no_gate is None and held is not None
    short, no_gate, _ = _ladder_step(ex, panel, panel, dep, ledger, {}, book, session, history.iloc[-2:], marked)
    assert no_gate is None and short is not None                          # under three sessions: nothing to compare


def test_the_live_reference_funds_as_live_does(panel, monkeypatch):
    """U45 / LN-T11: the reference the live book is judged on (G4, ramp, MON1's band) spends only the cash free
    before each open, as live does (no same-open sale credit, SCT1); the model's reference beside it is unchanged."""
    from types import SimpleNamespace

    from kite_connect.trading.live_session import ENV_LIVE_CAPITAL, _ladder_step
    from nse_engine import engine
    from nse_engine.config import EngineConfig

    monkeypatch.delenv(ENV_LIVE_CAPITAL, raising=False)
    real, calls = engine.run_backtest, []

    def spy(data, cfg, **kw):
        calls.append((kw.get("fill_rule", "open"), kw.get("funding", "model")))
        return real(data, cfg, **kw)

    monkeypatch.setattr(engine, "run_backtest", spy)
    dates = panel.dates
    cfg = EngineConfig().replace(start=str(dates[300].date()), end=str(dates[-1].date()),
                                 **{"universe.top_n_liquid": 40, "universe.min_history_days": 60,
                                    "universe.liquidity_lookback_days": 40, "universe.min_median_value_inr": 0.0,
                                    "universe.min_price_inr": 0.0})
    history = pd.Series([300_000.0, 300_600.0, 299_900.0, 301_200.0, 302_000.0], index=dates[-6:-1])
    empty = pd.DataFrame()
    book = SimpleNamespace(read_fills=lambda since_epoch=True, strict=False: empty,
                           read_sessions=lambda since_epoch=True, strict=False: empty)
    _, gate, _ = _ladder_step(SimpleNamespace(drawdown_decision=lambda day, equity: (None, None)), panel, panel,
                              SimpleNamespace(reference_config=lambda: cfg, engine=cfg), {"capital": 300_000.0}, {},
                              book, dates[-1], history, {"equity": 302_500.0})
    assert gate is not None and calls == [("live", "live"), ("open", "model")]


def test_the_live_email_shows_tonights_orders_and_the_funds_they_use():
    """Owner's ask 28 Dec 2026, merged into the email's capital line (U50): tonight's accepted orders at their
    limits, the value filled since go-live, funds utilised and available once they fill (the two add up to
    equity), and Zerodha's cash split into the book's and yours beyond it, free for your own trades (U56, 29 Dec,
    labelled numbers at your ask), or the book's shortfall; a part that cannot be read is left out."""
    from types import SimpleNamespace

    from kite_connect.trading.live_session import _traded_since_start, funds_line

    orders = [{"side": "BUY", "quantity": 10, "limit_price": 101.0, "success": True},
              {"side": "SELL", "quantity": 5, "limit_price": 200.0, "success": True},
              {"side": "BUY", "quantity": 7, "limit_price": 50.0, "success": False}]      # refused: not counted
    assert funds_line(orders, 300_000.0, 20_000.0, 21_500.0, 290_000.0) == (
        "tonight's orders buy 1,010 / sell 1,000 · traded since go-live 290,000 · funds utilised 280,010 · "
        "available 19,990 · Zerodha cash 21,500 (book 20,000, yours 1,500)")
    tail = lambda broker: funds_line([], 0.0, 20_000.0, broker, None).split(" · ")[-1]
    assert tail(19_999.4) == "Zerodha cash 19,999 (book 20,000, yours 0)"            # within the alert's Rs 1
    assert tail(18_000.0) == "Zerodha cash 18,000 (book 20,000, shortfall 2,000)"
    assert funds_line([], 300_000.0, 300_000.0, None, None) == (
        "tonight's orders buy 0 / sell 0 · funds utilised 0 · available 300,000")
    fills = pd.DataFrame({"status": ["FILLED", "FILLED", "CANCELLED"], "quantity": [10, 4, 9],
                          "fill_price": [100.0, 250.0, 80.0]})
    assert _traded_since_start(SimpleNamespace(read_fills=lambda strict: fills)) == 2_000.0

    def down(strict):
        raise ConnectionError("Neon down")

    assert _traded_since_start(SimpleNamespace(read_fills=down)) is None


def test_the_live_email_shows_each_orders_id_price_time_and_a_sells_pnl():
    """Owner's ask 31 Dec 2026 (LEM3): each order with its Kite order ID, the price it was sent at (a buy's entry,
    a sell's exit), when it was sent, its status and fill, and a sell its P&L against the book's average buy price.
    Kite's order book has only an order's last update (an AMO sent 22:38 read 09:09), so the engine's own time
    wins; paper books keep their table, and Kite's text is escaped."""
    import re

    from kite_connect.trading.live_session import cost_basis, email_order_rows, order_details, orders_records
    from services.notifications.manager import NotificationManager

    fills = pd.DataFrame({
        "symbol": ["C", "C", "S", "S", "S", "S", "C"], "side": ["BUY", "BUY", "BUY", "SELL", "BUY", "", "SELL"],
        "status": ["FILLED"] * 7, "quantity": [10, 30, 5, 5, 8, 16, 33], "requested_qty": [10, 30, 5, 5, 8, 8, 33],
        "fill_price": [400.0, 360.0, 50.0, 60.0, 100.0, 0.0, 292.0],
        "source": ["engine", "engine", "engine", "engine", "engine", "corporate_action", "engine"],
        "session_date": ["2026-12-22", "2026-12-23", "2026-12-01", "2026-12-02", "2026-12-10", "2026-12-31",
                         "2026-12-31"], "occurred_at": ["t"] * 7})
    # C: 10 @ 400 + 30 @ 360 = 370 (tonight's sale left out); S: sold out, then 8 @ 100 split 1:2 today = 50
    assert cost_basis(fills, ["C", "S"], "2026-12-31") == pytest.approx({"C": 370.0, "S": 50.0})

    sent = {"tag": "NE1", "symbol": "C", "side": "SELL", "quantity": 33, "limit_price": 277.4,
            "status": "PLACED", "order_id": "26123000001", "placed_at": "2026-12-30T22:38:22+05:30"}
    doc, _ = orders_records("2026-12-30", [sent], {"C": 292.0}, {})
    assert doc["orders"][0]["placed_at"] == "2026-12-30T22:38:22+05:30"
    book = [{"order_id": "26123000001", "price": 277.4, "order_timestamp": "2026-12-31 09:09:19"},
            {"order_id": "26123100009", "price": 1500.0, "exchange_timestamp": "2026-12-31 11:02:00"}]
    info = order_details(book, [{"tag": "NE1", "order_id": "26123000001"}], {"NE1": doc["orders"][0]}, [])
    assert info["26123000001"]["placed_at"] == "2026-12-30T22:38:22+05:30"          # not Kite's 09:09
    assert info["26123100009"] == {"limit": 1500.0, "placed_at": "2026-12-31T11:02:00+05:30"}

    report = {"order_info": info, "bought_at": {"C": 370.0},
              "fills": [{"order_id": "26123000001", "symbol": "C", "side": "SELL", "status": "FILLED",
                         "quantity": 33, "requested_qty": 33, "fill_price": 292.0, "costs_inr": 12.5,
                         "source": "engine", "note": "complete"},
                        {"order_id": "26123000002", "symbol": "B", "side": "BUY", "status": "REJECTED",
                         "quantity": 0, "requested_qty": 4, "fill_price": 0.0, "costs_inr": 0.0,
                         "source": "engine", "note": "rejected: price <band>"}],
              "external": [{"order_id": "26123100009", "symbol": "G", "side": "SELL", "status": "FILLED",
                            "quantity": 3, "requested_qty": 3, "fill_price": 1490.0, "costs_inr": 2.0,
                            "source": "external", "note": "not placed by the engine (tag -): GTT stop or manual"}]}
    filled, missed = email_order_rows(report)
    c = filled[0]
    assert (c["limit"], c["placed_at"], c["status"]) == (277.4, "30 Dec 22:38", "FILLED")
    assert (round(c["pnl"], 2), round(c["pnl_pct"], 1)) == (-2574.0, -21.1)
    assert filled[1]["status"] == "FILLED · stop GTT or manual" and filled[1]["pnl"] is None   # no buy price known
    assert missed[0]["quantity"] == 4 and missed[0]["status"] == "REJECTED"

    def tables(rep):
        _, html = NotificationManager.__new__(NotificationManager).render_engine_daily_report(
            {"session": "2026-12-31", "deployment": "x", "equity": 1, "initial_capital": 1, "cash": 1, "pnl": 0,
             "pnl_pct": 0, "max_drawdown_pct": 0, "open_positions": 1, "stops": [], "queued": [], "notes": [],
             "alerts": ["Kite: qty <0>"], **rep})
        return html, [[re.sub("<[^>]+>", "", h) for h in re.findall(r"<th[^>]*>(.*?)</th>", t)]
                      for t in re.findall(r"<table.*?</table>", html, re.DOTALL) if "<th" in t]

    html, heads = tables({"filled": filled, "cancelled": missed})
    assert heads[0] == ["Symbol", "Side", "Qty", "Entry / exit price", "Fill price", "P&amp;L (sells)", "Costs",
                        "Status", "Order ID", "Placed at"]
    assert "26123000001" in html and "30 Dec 22:38" in html and "bought ₹370.00" in html and "₹-2,574.00" in html
    assert "price &lt;band&gt;" in html and "qty &lt;0&gt;" in html and "<band>" not in html
    _, paper = tables({"filled": [{"symbol": "C", "side": "BUY", "quantity": 1, "fill_price": 1.0, "costs": 0.1}],
                       "cancelled": []})
    assert paper[0] == ["Symbol", "Side", "Qty", "Price", "Costs"]


@pytest.mark.lesson("L-EMAIL-SILENT", pattern="F4", date="2026-12-28", source="LEM1",
                    summary="A test email was reported sent when the mailer had skipped: empty settings return False "
                            "with no error, and the live email dropped it")
@pytest.mark.parametrize("sent", [True, False])
def test_a_live_email_that_went_nowhere_is_logged(monkeypatch, caplog, sent):
    """With its settings empty, or the send refused, the mailer skips quietly and returns False; the live email
    used to drop that, so a night with no email looked clean (owner's ask 28 Dec 2026, after a Mac test email that
    never left).  The real renderer runs; only the send is stubbed."""
    import logging

    from kite_connect.trading.live_session import _email
    from nse_engine.deployment import load_deployment
    from services.notifications.manager import NotificationManager

    subjects = []
    monkeypatch.setattr(NotificationManager, "_send_html_email",
                        staticmethod(lambda subject, html: subjects.append(subject) or sent))
    report = {"mode": "live", "session": DAY, "results": [{"symbol": "INFY", "side": "BUY", "quantity": 3,
                                                           "limit_price": 1500.0, "status": "PLACED"}],
              "fills": [], "external": [], "plan": None, "notes": [], "alerts": [], "funds": "funds utilised 4,500"}
    snap = {"equity": 300_000.0, "cash": 300_000.0, "cumulative_pnl": 0.0, "cumulative_pnl_pct": 0.0,
            "max_drawdown_pct": 0.0, "open_positions": 0}
    with caplog.at_level(logging.WARNING, logger="kite_connect.trading.live_session"):
        _email(report, load_deployment("config/nse_engine_deployed.json"), snap, 300_000.0, "live")
    assert len(subjects) == 1
    assert ["Live daily email not sent" in r.getMessage() for r in caplog.records] == ([] if sent else [True])
