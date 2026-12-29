"""Options toolkit on Kite (O1 step 3): every Kite call mocked, no network."""

import io
import json
import math
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from kite_connect.options import cli
from kite_connect.options.basket_executor import FILLED, NOT_FILLED, NOT_SENT, BasketExecutor, ExecutionReport, LegResult
from kite_connect.options.broker import Broker
from kite_connect.options.instruments import InstrumentResolver, spot_key
from kite_connect.options.live_chain import IST, build_chain, chain_summary, days_to_expiry
from kite_connect.options.options_config import LimitsConfig, OptionsConfig
from kite_connect.options.position_monitor import OptionsPosition, PositionLedger, PositionLeg, evaluate
from kite_connect.options.pretrade import check_limits, limit_price, parse_legs
from kite_connect.options.selector import MarketContext, select
from kite_connect.options.theory import black_scholes

approx = pytest.approx
EXPIRY, NEXT = date(2026, 10, 13), date(2026, 10, 20)
NOW = datetime(2026, 10, 7, 14, 0, tzinfo=IST)
SPOT, IV, RATE, LOT, FREEZE = 25010.0, 0.12, 0.0552, 65, 1800


class FakeKite:
    """The KiteConnect methods the toolkit uses, with orders recorded and fills scripted."""

    def __init__(self, reject=(), stuck=()):
        self.reject, self.stuck = set(reject), set(stuck)
        self.placed, self.cancelled, self.quote_calls = [], [], 0
        self.instruments_dump = []
        for e in (EXPIRY, NEXT):
            for k in range(24700, 25351, 50):
                for t in ("CE", "PE"):
                    self.instruments_dump.append({
                        "instrument_token": len(self.instruments_dump) + 1, "tradingsymbol": f"NIFTY{e:%y%m%d}{k}{t}",
                        "name": "NIFTY", "expiry": e, "strike": float(k), "tick_size": 0.05, "lot_size": LOT,
                        "instrument_type": t, "segment": "NFO-OPT", "exchange": "NFO"})
        self.by_symbol = {i["tradingsymbol"]: i for i in self.instruments_dump}

    def instruments(self, exchange):
        return self.instruments_dump

    def quote(self, keys):
        self.quote_calls += 1
        out = {}
        for key in keys:
            if key == "NSE:NIFTY 50":
                out[key] = {"last_price": SPOT}
                continue
            i = self.by_symbol[key.split(":", 1)[1]]
            px = black_scholes(i["instrument_type"], SPOT, i["strike"], days_to_expiry(i["expiry"], NOW), RATE, IV).price
            px = round(max(px, 0.1) / 0.05) * 0.05
            out[key] = {"last_price": px, "oi": 100000 + i["strike"], "volume": 5000,
                        "depth": {"buy": [{"price": round(px - 0.5, 2)}], "sell": [{"price": round(px + 0.5, 2)}]}}
        return out

    def basket_order_margins(self, orders, consider_positions=True):
        charge = {"transaction_tax": 1.0, "exchange_turnover_charge": 2.0, "sebi_turnover_charge": 0.1,
                  "brokerage": 20.0, "stamp_duty": 0.5, "gst": {"total": 4.0}, "total": 27.6}
        return {"initial": {"total": 90000.0}, "final": {"total": 12000.0}, "orders": [{"charges": charge}] * len(orders)}

    def _post(self, route, url_args=None, params=None):
        assert route == "order.place" and url_args == {"variety": "regular"} and params["autoslice"] == "true"
        if params["tradingsymbol"] in self.reject:
            raise RuntimeError("InputException: rejected by the fake")
        slices, qty = [], params["quantity"]
        while qty > 0:
            q = min(qty, FREEZE)
            oid = f"o{len(self.placed) + 1}"
            self.placed.append({**params, "quantity": q, "order_id": oid})
            slices.append({"order_id": oid})
            qty -= q
        return slices if len(slices) > 1 else slices[0]

    def order_history(self, order_id):
        o = next(p for p in self.placed if p["order_id"] == order_id)
        if order_id in self.cancelled:
            return [{"status": "CANCELLED", "filled_quantity": 0, "average_price": 0, "status_message": "cancelled"}]
        if o["tradingsymbol"] in self.stuck:
            return [{"status": "OPEN", "filled_quantity": 0, "average_price": 0}]
        return [{"status": "COMPLETE", "filled_quantity": o["quantity"], "average_price": o["price"]}]

    def cancel_order(self, variety, order_id):
        self.cancelled.append(order_id)
        return {"order_id": order_id}

    def positions(self):
        return {"net": []}


class Clock:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def _broker(tmp_path, kite=None, clock=None):
    clock = clock or Clock()
    return Broker(kite or FakeKite(), order_log=tmp_path / "orders.jsonl", clock=clock, sleep=clock.sleep)


def _report(broker, legs="BUY CE 25000, SELL CE 25150", lots=1, cfg=OptionsConfig()):
    resolver = InstrumentResolver(broker.instruments())
    return cli.prepare(broker, resolver, "NIFTY", EXPIRY, parse_legs(legs), lots, cfg, NOW)


# ---- instruments, chain
def test_resolver_reads_runtime_facts():
    r = InstrumentResolver(__import__("pandas").DataFrame(FakeKite().instruments("NFO")))
    c = r.resolve("NIFTY", EXPIRY, 25000, "CE")
    assert (c.tradingsymbol, c.lot_size, c.tick_size, c.quote_key) == ("NIFTY26101325000CE", LOT, 0.05, "NFO:NIFTY26101325000CE")
    assert r.expiries("NIFTY") == [EXPIRY, NEXT] and r.nearest_expiry("NIFTY", date(2026, 10, 13), min_days=1) == NEXT
    assert r.strikes("NIFTY", EXPIRY)[:2] == [24700.0, 24750.0] and len(r.chain("NIFTY", EXPIRY)) == 28
    with pytest.raises(KeyError):
        r.resolve("NIFTY", EXPIRY, 25025, "CE")
    assert spot_key("NIFTY") == "NSE:NIFTY 50" and spot_key("INFY") == "NSE:INFY"


def test_chain_solves_iv_from_quotes(tmp_path):
    broker = _broker(tmp_path)
    resolver = InstrumentResolver(broker.instruments())
    contracts = resolver.chain("NIFTY", EXPIRY, [24950, 25000, 25050])
    chain = build_chain(contracts, broker.quotes([c.quote_key for c in contracts]), SPOT, NOW, RATE)
    assert chain["iv"].tolist() == approx([IV] * 6, abs=0.01)        # mid = the fake's price
    calls = chain[chain["option_type"] == "CE"].set_index("strike")
    assert 0 < calls.loc[25000, "delta"] < 1 and calls.loc[25000, "theta"] < 0
    s = chain_summary(chain, SPOT)
    assert s["atm_strike"] == 25000 and s["atm_iv"] == approx(IV, abs=0.01) and s["pcr"] > 0
    assert days_to_expiry(EXPIRY, NOW) == approx(6 + 1.5 / 24)


def test_quotes_are_batched_and_throttled(tmp_path):
    clock = Clock()
    broker = _broker(tmp_path, clock=clock)
    keys = [f"NFO:{i['tradingsymbol']}" for i in broker.kite.instruments_dump][:52] * 1
    broker.quotes(keys)
    broker.quotes(keys[:1])
    assert broker.kite.quote_calls == 2 and clock.slept == approx([1.0])  # one request a second


def test_a_quote_batch_stays_a_url_kites_gateway_accepts(tmp_path):
    from urllib.parse import urlencode

    from kite_connect.options.broker import Broker

    class Recorder:
        batches = []

        def quote(self, keys):
            self.batches.append(keys)
            return {k: {} for k in keys}

    kite = Recorder()
    keys = [f"NFO:BAJAJ-AUTO26NOV{10000 + i}CE" for i in range(450)]        # about the longest key there is
    got = Broker(kite, order_log=tmp_path / "orders.jsonl", sleep=lambda s: None).quotes(keys)
    assert len(got) == 450 and len(kite.batches) == 3
    assert max(len(urlencode({"i": b}, doseq=True)) for b in kite.batches) < 8000    # 500 keys answered an HTML 400


# ---- pre-trade report
def test_legs_and_limit_prices():
    assert parse_legs("BUY CE 25000, SELL 2 CE 25150") == [("BUY", "CE", 25000.0, 1), ("SELL", "CE", 25150.0, 2)]
    with pytest.raises(ValueError):
        parse_legs("HOLD CE 25000")
    assert limit_price(100.0, "BUY", 0.02, 0.05) == 102.0 and limit_price(100.03, "BUY", 0.0, 0.05) == 100.05
    assert limit_price(100.0, "SELL", 0.02, 0.05) == 98.0 and limit_price(0.04, "SELL", 0.02, 0.05) == 0.05


def test_pre_trade_report(tmp_path):
    rep = _report(_broker(tmp_path))
    buy, sell = rep.legs
    assert (buy.side, buy.quantity, sell.side, sell.quantity) == ("BUY", LOT, "SELL", LOT)
    q = FakeKite().quote([buy.contract.quote_key, sell.contract.quote_key])
    assert buy.reference == q[buy.contract.quote_key]["depth"]["sell"][0]["price"]       # ask for a buy
    assert sell.reference == q[sell.contract.quote_key]["depth"]["buy"][0]["price"]      # bid for a sell
    debit = buy.reference - sell.reference
    assert rep.net_premium_inr == approx(debit * LOT)
    assert rep.max_loss_inr == approx(debit * LOT) and rep.max_profit_inr == approx((150 - debit) * LOT)
    assert rep.strategy.breakevens() == approx([25000 + debit])
    g = rep.greeks()
    assert g and 0 < g["delta"] < LOT
    assert set(rep.ranges()) == {1, 2, 3} and rep.ranges()[1][0] < SPOT < rep.ranges()[1][1]
    assert rep.kite_charges().total == approx(2 * 27.6) and rep.cost_model["charges"].total > 0
    assert rep.ok
    text = rep.text()
    for needle in ("PRE-TRADE REPORT", "max loss", "Breakevens", "Net Greeks", "Expected range", "Kite basket margin",
                   "Entry costs (model)", "Entry charges (Kite)", "Limits: all within"):
        assert needle in text, needle


def test_hard_limits(tmp_path):
    broker = _broker(tmp_path)
    naked = _report(broker, "SELL CE 25000")
    assert any("unlimited" in v for v in naked.violations)
    big = _report(broker, lots=11)
    assert any("11 lots" in v for v in big.violations)
    tight = OptionsConfig(limits=LimitsConfig(max_loss_per_trade_inr=1000.0, allowed_underlyings=("BANKNIFTY",)))
    rep = _report(broker, cfg=tight)
    assert len(check_limits(rep, tight.limits)) == 2


# ---- execution
def test_live_buys_first_waits_for_every_slice(tmp_path):
    clock = Clock()
    broker = _broker(tmp_path, clock=clock)
    rep = _report(broker, "SELL CE 25150, BUY CE 25000", lots=30)              # 1,950 units: 2 slices a leg
    out = BasketExecutor(broker, "live", clock=clock, sleep=clock.sleep).execute(rep.legs, tag="t")
    sides = [p["transaction_type"] for p in broker.kite.placed]
    assert sides == ["BUY", "BUY", "SELL", "SELL"]                             # the hedge before the short
    assert [p["quantity"] for p in broker.kite.placed] == [1800, 150, 1800, 150]
    assert out.completed and all(r.status == FILLED and r.filled == 1950 for r in out.results)
    assert len(out.results[0].order_ids) == 2 and not out.naked_shorts()
    log = [json.loads(l) for l in (tmp_path / "orders.jsonl").read_text().splitlines()]
    assert [r["action"] for r in log] == ["place", "place"] and log[0]["response"] == [{"order_id": "o1"}, {"order_id": "o2"}]


def test_live_stops_when_the_hedge_fails(tmp_path):
    kite = FakeKite(reject={"NIFTY26101325000CE"})
    broker = _broker(tmp_path, kite)
    rep = _report(broker)
    out = BasketExecutor(broker, "live").execute(rep.legs)
    assert not out.completed and "BUY NIFTY26101325000CE" in out.stopped
    assert kite.placed == [] and len(out.results) == 1                          # the short was never sent
    assert not out.naked_shorts()


def test_live_cancels_an_unfilled_slice_and_stops(tmp_path):
    clock = Clock()
    kite = FakeKite(stuck={"NIFTY26101325000CE"})
    broker = _broker(tmp_path, kite, clock)
    rep = _report(broker)
    out = BasketExecutor(broker, "live", LimitsConfig(fill_timeout_seconds=5), clock=clock, sleep=clock.sleep).execute(rep.legs)
    assert kite.cancelled == ["o1"] and out.results[0].status == NOT_FILLED and len(out.results) == 1
    assert "cancelled" in out.results[0].message and "STOPPED" in out.text()


def test_naked_short_is_reported():
    class L:
        def __init__(self, side, t):
            self.side, self.quantity = side, 65
            self.contract = type("C", (), {"option_type": t, "tradingsymbol": f"X{t}"})()
    rep = ExecutionReport("live", [LegResult(L("BUY", "CE"), FILLED, 65), LegResult(L("SELL", "PE"), FILLED, 65)])
    assert rep.naked_shorts() == ["65 PE units short without a long PE to cover them"]
    assert "WARNING NAKED SHORT" in rep.text()


def test_paper_and_dry_run_send_nothing(tmp_path):
    broker = _broker(tmp_path)
    rep = _report(broker)
    paper = BasketExecutor(broker, "paper").execute(rep.legs)
    assert paper.completed and paper.results[0].average_price == rep.legs[0].reference   # the touch, inside the limit
    dry = BasketExecutor(broker, "dry_run").execute(rep.legs)
    assert [r.status for r in dry.results] == [NOT_SENT, NOT_SENT] and broker.kite.placed == []
    modes = [json.loads(l)["mode"] for l in (tmp_path / "orders.jsonl").read_text().splitlines()]
    assert modes == ["paper", "paper", "dry_run", "dry_run"]


def test_live_needs_a_terminal_and_the_exact_phrase(tmp_path):
    rep = _report(_broker(tmp_path))

    class TTY(io.StringIO):
        def isatty(self):
            return True
    assert cli.confirm_live(rep, stdin=io.StringIO(), ask=lambda _: "PLACE 2 ORDERS") is False   # CI: no terminal
    assert cli.confirm_live(rep, stdin=TTY(), ask=lambda _: "yes") is False
    assert cli.confirm_live(rep, stdin=TTY(), ask=lambda _: "PLACE 2 ORDERS") is True


def test_a_breach_is_refused_in_every_mode(tmp_path):
    broker = _broker(tmp_path)
    rep = _report(broker, "SELL CE 25000")
    ledger = PositionLedger(tmp_path / "positions.json")
    for mode in ("paper", "live"):
        assert cli.run_trade(broker, rep, mode, OptionsConfig(), NOW, ledger) is None
    assert broker.kite.placed == [] and ledger.positions == []


# ---- ledger and monitor
def test_monitor_alerts(tmp_path):
    broker = _broker(tmp_path)
    rep = _report(broker)
    ledger = PositionLedger(tmp_path / "positions.json")
    out = cli.run_trade(broker, rep, "paper", OptionsConfig(), NOW, ledger)
    pos = PositionLedger(tmp_path / "positions.json").open_positions()[0]           # survives a reload
    assert out.completed and pos.mode == "paper" and [l.quantity for l in pos.legs] == [LOT, LOT]
    entry = {l.tradingsymbol: l.price for l in pos.legs}
    calm = evaluate(pos, entry, SPOT, NOW, RATE)
    assert calm.pnl_inr == 0 and calm.greeks and not any("stop-loss" in a for a in calm.alerts)
    assert not any("breakeven" in a for a in calm.alerts)       # a debit spread starts below its breakeven: no alarm
    later = datetime(2026, 10, 9, 14, 0, tzinfo=IST)
    crash = evaluate(pos, {k: 0.5 for k in entry}, 24600.0, later, RATE)
    assert any("volatility stop-loss" in a for a in crash.alerts)
    assert any("of the maximum" in a for a in crash.alerts) and crash.pnl_inr < 0
    credit = cli.run_trade(broker, _report(broker, "SELL CE 25100, BUY CE 25250"), "paper", OptionsConfig(), NOW, ledger)
    bear = PositionLedger(tmp_path / "positions.json").open_positions()[1]
    assert credit.completed and bear.strategy().payoff(SPOT) > 0                # entered on the profit side
    prices = {l.tradingsymbol: l.price for l in bear.legs}
    assert any("near" not in a and "crossed a breakeven" in a for a in evaluate(bear, prices, 25300.0, NOW, RATE).alerts)
    near = bear.strategy().breakevens()[0] - 50
    assert any("within" in a for a in evaluate(bear, prices, near, NOW, RATE).alerts)


def test_demo_spread_from_the_selector():
    bull = select(MarketContext(view="moderate_bull", days_to_expiry=6))[0]
    strikes = [float(k) for k in range(24700, 25351, 50)]
    assert bull.strategy == "Bull Call Spread"
    assert cli.vertical_spec(bull, SPOT, strikes, OptionsConfig().selector) == [("BUY", "CE", 25000.0, 1), ("SELL", "CE", 25150.0, 1)]
    bear = next(c for c in select(MarketContext(view="moderate_bear", days_to_expiry=6)) if c.strategy == "Bear Put Spread")
    (b_side, _, hi, _), (s_side, _, lo, _) = cli.vertical_spec(bear, SPOT, strikes, OptionsConfig().selector)
    assert (b_side, s_side) == ("BUY", "SELL") and hi > lo


# ---- the app's Options page (chain adapter, overlay scan)
class ScanKite(FakeKite):
    """FakeKite with a month-out expiry, a stock with options, an account and India VIX."""

    MONTH, FAR, RELIANCE = date(2026, 11, 3), date(2026, 12, 1), 1400.0

    def __init__(self, vix=14.0, wide=(), thin=()):
        super().__init__()
        self.vix, self.wide, self.thin = vix, set(wide), set(thin)
        for name, spot, step, lot in (("NIFTY", SPOT, 50, LOT), ("RELIANCE", self.RELIANCE, 20, 500)):
            for expiry in (self.MONTH, self.FAR):
                for i in range(-140, 141):
                    k = round(spot / step) * step + i * step
                    for t in ("CE", "PE"):
                        sym = f"{name}{expiry:%y%m%d}{k}{t}"
                        row = {"instrument_token": len(self.instruments_dump) + 1, "tradingsymbol": sym, "name": name,
                               "expiry": expiry, "strike": float(k), "tick_size": 0.05, "lot_size": lot,
                               "instrument_type": t, "segment": "NFO-OPT", "exchange": "NFO"}
                        self.instruments_dump.append(row)
                        self.by_symbol[sym] = row

    def quote(self, keys):
        out = {}
        for key in keys:
            if key in ("NSE:NIFTY 50", "NSE:RELIANCE", "NSE:INDIA VIX"):
                out[key] = {"last_price": {"NSE:NIFTY 50": SPOT, "NSE:RELIANCE": self.RELIANCE}.get(key, self.vix)}
                continue
            i = self.by_symbol[key.split(":", 1)[1]]
            spot = SPOT if i["name"] == "NIFTY" else self.RELIANCE
            px = black_scholes(i["instrument_type"], spot, i["strike"], days_to_expiry(i["expiry"], NOW), RATE, 0.40).price
            half = px * 0.4 if i["name"] in self.wide else min(0.25, px * 0.02)
            out[key] = {"last_price": px, "oi": 499.0 if i["name"] in self.thin else 5000.0, "volume": 10.0,
                        "depth": {"buy": [{"price": px - half}], "sell": [{"price": px + half}]}}
        return out

    def basket_order_margins(self, orders, consider_positions=True):
        return {"final": {"total": 90000.0}}


def _scan(kite, held=None, wanted=(), capital=1_000_000.0, ranks=60.0, cfg=None, tmp=None):
    import pandas as pd

    from kite_connect.options.overlay_scan import scan

    cfg = cfg or OptionsConfig()
    dates = pd.bdate_range(end=NOW.date(), periods=252)
    # a two-level history around today's 40% IV puts its rank where ``ranks`` says
    history = pd.concat([pd.DataFrame({"date": dates, "symbol": s,
                                       "iv30": 0.40 + 0.10 * (0.5 - ranks / 100.0) + 0.10 * (dates.dayofyear % 2 - 0.5)})
                         for s in ("NIFTY", "BANKNIFTY", "RELIANCE")])
    return scan(Broker(kite, clock=Clock(), sleep=lambda s: None, order_log=tmp / "o.jsonl"),
                InstrumentResolver(pd.DataFrame(kite.instruments("NFO"))), held or {}, wanted, capital, history, NOW, cfg)


def test_chain_rows_are_one_per_strike_for_the_page(tmp_path):
    from kite_connect.options.chain import chain_rows
    from kite_connect.options.live_chain import fetch_chain

    kite = FakeKite()
    broker = _broker(tmp_path, kite)
    chain, spot = fetch_chain(broker, InstrumentResolver(broker.instruments()), "NIFTY", EXPIRY, NOW, RATE, 3)
    rows = chain_rows(chain, spot, days_to_expiry(EXPIRY, NOW), RATE)
    assert [r["strike"] for r in rows] == [24850.0, 24900.0, 24950.0, 25000.0, 25050.0, 25100.0, 25150.0]
    by = {r["strike"]: r for r in rows}
    assert by[25000.0]["moneyness"] == "ATM" and by[24900.0]["moneyness"] == "ITM" and by[25100.0]["moneyness"] == "OTM"
    assert by[25000.0]["ce_iv"] == approx(IV * 100, abs=1.0) and by[25000.0]["ce_iv"] == by[25000.0]["pe_iv"]
    assert by[25000.0]["ce_delta"] > 0 > by[25000.0]["pe_delta"]
    json.dumps(rows, allow_nan=False)                     # the API's JSON has no NaN


def test_chain_rows_show_none_for_a_contract_with_no_quote(tmp_path):
    from kite_connect.options.chain import chain_rows
    from kite_connect.options.live_chain import fetch_chain

    class Silent(FakeKite):
        def quote(self, keys):
            out = super().quote(keys)
            return {k: ({} if k.endswith("24950CE") or k.endswith("24950PE") else v) for k, v in out.items()}

    broker = _broker(tmp_path, Silent())
    chain, spot = fetch_chain(broker, InstrumentResolver(broker.instruments()), "NIFTY", EXPIRY, NOW, RATE, 3)
    row = next(r for r in chain_rows(chain, spot, 6.0, RATE) if r["strike"] == 24950.0)
    assert row["ce_iv"] is None and row["pe_delta"] is None and row["ce_ltp"] is None
    json.dumps(row, allow_nan=False)


def test_expiries_are_iso_and_an_unknown_expiry_is_refused(monkeypatch):
    import kite_connect.options.chain as ch

    monkeypatch.setattr(ch, "_cached", None)
    kite = FakeKite()
    assert set(ch.get_expiry_dates(kite, "NIFTY")) <= {EXPIRY.isoformat(), NEXT.isoformat()}
    with pytest.raises(KeyError, match="no 2026-10-14 expiry"):
        ch.get_option_chain(kite, "NIFTY", "2026-10-14")
    with pytest.raises(ValueError):
        ch.get_option_chain(kite, "NIFTY", "26OCT")


def test_a_covered_call_is_a_listed_contract_at_the_bid_on_shares_really_held(tmp_path):
    out = _scan(ScanKite(), held={"RELIANCE": 1000, "INFY": 500}, tmp=tmp_path)
    calls = out["covered_calls"]
    assert [c["symbol"] for c in calls] == ["RELIANCE"]    # INFY has no options in the dump, so it is not scanned
    c = calls[0]
    assert c["lots"] == 2 and c["lot_size"] == 500 and c["expiry"] == ScanKite.MONTH.isoformat()
    assert (c["strike"] - 1400) % 20 == 0 and c["tradingsymbol"].endswith("CE")
    assert abs(c["delta"] - 0.20) < 0.05
    q = ScanKite().quote([f"NFO:{c['tradingsymbol']}"])[f"NFO:{c['tradingsymbol']}"]
    assert c["premium"] == approx(q["depth"]["buy"][0]["price"], abs=0.01)
    assert c["total_premium"] == approx(c["premium"] * 1000, abs=0.01)


def test_shares_below_a_lot_write_nothing_and_say_why(tmp_path):
    out = _scan(ScanKite(), held={"RELIANCE": 499}, tmp=tmp_path)
    assert out["covered_calls"] == [] and any("below one lot" in x for x in out["log"])


def test_a_symbol_with_no_history_is_left_out_and_named_never_defaulted(tmp_path):
    import pandas as pd

    from kite_connect.options.overlay_scan import scan

    kite = ScanKite()
    empty = pd.DataFrame({"date": pd.to_datetime([]), "symbol": [], "iv30": []})
    out = scan(Broker(kite, clock=Clock(), sleep=lambda s: None, order_log=tmp_path / "o.jsonl"),
               InstrumentResolver(pd.DataFrame(kite.instruments("NFO"))), {"RELIANCE": 1000}, ["RELIANCE"], 1e7, empty, NOW)
    assert out["covered_calls"] == [] == out["cash_secured_puts"] == out["iron_condors"]
    assert "RELIANCE: no IV history" in out["log"]


def test_stale_history_gives_no_rank():
    import pandas as pd

    from kite_connect.options.overlay_scan import iv_rank_of

    h = pd.DataFrame({"date": pd.to_datetime(["2026-01-01"]), "symbol": ["NIFTY"], "iv30": [0.2]})
    rank, why = iv_rank_of(h, "NIFTY", 0.2, date(2026, 10, 7), OptionsConfig())
    assert math.isnan(rank) and "days old" in why


def test_low_iv_rank_stands_down(tmp_path):
    out = _scan(ScanKite(), held={"RELIANCE": 1000}, wanted=["RELIANCE"], ranks=-200.0, tmp=tmp_path)
    assert out["covered_calls"] == [] and any("no covered call" in x for x in out["log"])


def test_a_wide_spread_is_not_offered(tmp_path):
    out = _scan(ScanKite(wide=["RELIANCE"]), held={"RELIANCE": 1000}, tmp=tmp_path)
    assert out["covered_calls"] == [] and any("two-sided" in x for x in out["log"])


def test_thin_open_interest_is_not_offered(tmp_path):
    out = _scan(ScanKite(thin=["RELIANCE"]), held={"RELIANCE": 1000}, tmp=tmp_path)
    assert out["covered_calls"] == [] and any("OI 500+" in x for x in out["log"])


def test_the_target_is_about_a_month_and_monthlies_always_have_one():
    from kite_connect.options.overlay_scan import target_expiry

    dtes = {date(2026, 10, 13): 6.0, date(2026, 10, 27): 20.0, date(2026, 11, 3): 27.0, date(2026, 11, 24): 48.0}
    assert target_expiry(dtes, OptionsConfig()) == date(2026, 11, 3)
    assert target_expiry({date(2026, 11, 24): 48.0, date(2026, 12, 29): 83.0}, OptionsConfig()) == date(2026, 11, 24)
    assert target_expiry({date(2026, 10, 13): 6.0}, OptionsConfig()) is None


def test_puts_and_condors_share_the_fifty_percent(tmp_path):
    from dataclasses import replace

    cfg = replace(OptionsConfig(), limits=LimitsConfig(max_loss_per_trade_inr=1e9))
    alone = _scan(ScanKite(), capital=1_400_000.0, cfg=cfg, tmp=tmp_path)
    assert alone["iron_condors"]                          # the 90,000 margin fits 15% of the capital on its own
    both = _scan(ScanKite(), wanted=["RELIANCE"], capital=1_400_000.0, cfg=cfg, tmp=tmp_path)
    assert both["cash_secured_puts"] and both["iron_condors"] == []
    assert any("left" in x and "condor margin" in x for x in both["log"])


def test_cash_secured_puts_are_fully_secured_and_held_names_are_not_doubled(tmp_path):
    kite = ScanKite()
    assert _scan(kite, wanted=["RELIANCE"], capital=100_000.0, tmp=tmp_path)["cash_secured_puts"] == []
    puts = _scan(kite, wanted=["RELIANCE"], capital=2_000_000.0, tmp=tmp_path)["cash_secured_puts"]
    assert len(puts) == 1 and puts[0]["lots"] == 1 and puts[0]["strike"] < ScanKite.RELIANCE
    assert puts[0]["strike"] * 500 <= 2_000_000.0 * 0.5
    assert _scan(kite, held={"RELIANCE": 500}, wanted=["RELIANCE"], capital=2e6, tmp=tmp_path)["cash_secured_puts"] == []


def test_a_condor_has_ordered_strikes_and_a_limited_loss(tmp_path):
    from dataclasses import replace

    cfg = replace(OptionsConfig(), limits=LimitsConfig(max_loss_per_trade_inr=1e9))
    out = _scan(ScanKite(), capital=1e7, cfg=cfg, tmp=tmp_path)
    ic = next(c for c in out["iron_condors"] if c["underlying"] == "NIFTY")
    k = {(l["type"], l["side"]): l["strike"] for l in ic["legs"]}
    assert k[("PE", "BUY")] < k[("PE", "SELL")] < SPOT < k[("CE", "SELL")] < k[("CE", "BUY")]
    assert ic["max_loss"] > 0 and ic["net_credit"] > 0 and 0 < ic["pop"] < 100 and ic["margin_required"] == 90000.0
    assert 100 - ic["pop"] <= ic["touch_pct"] <= 100           # touched at least as often as finished beyond
    assert out["measured_odds"].startswith("Measured on NIFTY's monthly expiries 2008-25 (207 cycles")
    assert _scan(ScanKite(), capital=1e7, tmp=tmp_path)["iron_condors"] == []     # above the real limit, Rs 25,000


@pytest.mark.parametrize("vix", [35.0, 60.0, 0.0])
def test_condors_stand_down_at_extreme_or_unreadable_vix(tmp_path, vix):
    from dataclasses import replace

    cfg = replace(OptionsConfig(), limits=LimitsConfig(max_loss_per_trade_inr=1e9))
    out = _scan(ScanKite(vix=vix), capital=1e7, cfg=cfg, tmp=tmp_path)
    assert out["iron_condors"] == [] and any("stand down" in x for x in out["log"])


# ---- the page's measured odds (WGF1b): the calibration on a store whose outcomes are known
ODDS_SPOT, ODDS_IV = 10_000.0, 0.15
ODDS_EXPIRIES = ("2024-01-25", "2024-03-28", "2024-05-30")      # each decision day is a Tuesday 30 days before


def _formula_delta_d2(option_type, k, sigma, days=30.0):
    """Black-Scholes delta and d2 from the textbook formula, not the toolkit's code."""
    from scipy.stats import norm

    rate, tau = OptionsConfig().market.risk_free_rate, days / 365.0
    d1 = (math.log(ODDS_SPOT / k) + (rate + sigma ** 2 / 2.0) * tau) / (sigma * math.sqrt(tau))
    return (norm.cdf(d1) if option_type == "CE" else norm.cdf(d1) - 1.0), d1 - sigma * math.sqrt(tau)


def _odds_store(root):
    """Three monthly NIFTY cycles, spot 10,000 on each decision day and every strike at 15% IV.  The index rallies
    through the short call in the first, stays flat in the second, and dips through the short put in the third before
    closing back at 10,000.  The IV rank is 100, 0, 100.  A weekly expiry, and an untraded call priced so its delta is
    exactly the target, must both be ignored."""
    import numpy as np
    from scipy.optimize import brentq

    from kite_connect.options.iv_history import IV_VERSION
    from nse_engine.data.fo_store import OPTION_COLUMNS

    rate = OptionsConfig().market.risk_free_rate
    sessions = pd.bdate_range("2023-01-02", "2024-06-28")
    spot = pd.Series(ODDS_SPOT, index=sessions)
    iv30 = pd.Series(0.14 + 0.02 * (np.arange(len(sessions)) % 2), index=sessions)
    expiries = pd.to_datetime(ODDS_EXPIRIES)
    for i, e in enumerate(expiries):
        inside = (sessions > e - pd.Timedelta(days=30)) & (sessions <= e)
        n = int(inside.sum())
        if i == 0:
            spot[inside] = np.linspace(ODDS_SPOT, 11_000.0, n + 1)[1:]
        elif i == 2:
            half = n // 2
            spot[inside] = np.concatenate([np.linspace(ODDS_SPOT, 9_000.0, half + 1)[1:],
                                           np.linspace(9_000.0, ODDS_SPOT, n - half + 1)[1:]])
        iv30[e - pd.Timedelta(days=30)] = 0.10 if i == 1 else 0.20

    def row(d0, e, k, kind, close, traded=True):
        return {"date": d0, "symbol": "NIFTY", "expiry": e, "strike": float(k), "option_type": kind, "open": close,
                "high": close, "low": close, "close": close, "settle": close, "contracts": 100 if traded else 0,
                "oi": 1000 if traded else 0, "lot_size": 50}

    rows = []
    for e, iv in [*((x, ODDS_IV) for x in expiries), (pd.Timestamp("2024-01-18"), 0.30)]:    # January's weekly
        d0 = e - pd.Timedelta(days=30)
        rows += [row(d0, e, k, kind, black_scholes(kind, ODDS_SPOT, k, 30, rate, iv).price)
                 for k in range(9_000, 11_001, 100) for kind in ("CE", "PE")]
    stale_iv = brentq(lambda s: _formula_delta_d2("CE", 10_450.0, s)[0] - 0.15, 0.01, 1.0)
    rows.append(row(expiries[0] - pd.Timedelta(days=30), expiries[0], 10_450.0, "CE",
                    black_scholes("CE", ODDS_SPOT, 10_450.0, 30, rate, stale_iv).price, traded=False))
    opts = pd.DataFrame(rows)[OPTION_COLUMNS]
    for folder in ("options", "iv"):
        (root / folder).mkdir(parents=True)
    for year, part in opts.groupby(opts["date"].dt.year):
        part.to_parquet(root / "options" / f"{year}.parquet", index=False)
    pd.DataFrame({"date": sessions, "index_name": "NIFTY50", "close": spot.to_numpy()}).to_parquet(
        root / "underlying.parquet", index=False)
    pd.DataFrame({"date": sessions, "iv30": iv30.to_numpy()}).to_parquet(root / "iv" / f"NIFTY_v{IV_VERSION}.parquet",
                                                                        index=False)


def test_the_measured_odds_follow_the_index_through_known_cycles(tmp_path):
    from dataclasses import replace

    from kite_connect.options.iv_history import IV_VERSION
    from kite_connect.options.odds_calibration import condor_calibration, measured_note
    from kite_connect.options.theory import probability_touch

    _odds_store(tmp_path)
    cfg = replace(OptionsConfig(), data=replace(OptionsConfig().data, fo_store=str(tmp_path)))
    res = condor_calibration(cfg, start="2023-01-01", end="2024-12-31", min_cycles=3)
    # the shorts are the traded strikes nearest 0.15 delta: 10,500 and 9,600 (the untraded 10,450 would be nearer)
    deltas = {k: _formula_delta_d2("CE", k, ODDS_IV)[0] for k in range(10_100, 11_001, 100)}
    call_k = min(deltas, key=lambda k: abs(deltas[k] - 0.15))
    put_deltas = {k: _formula_delta_d2("PE", k, ODDS_IV)[0] for k in range(9_000, 10_000, 100)}
    put_k = min(put_deltas, key=lambda k: abs(abs(put_deltas[k]) - 0.15))
    assert (call_k, put_k) == (10_500, 9_600) and abs(deltas[call_k] - 0.15) > 1e-3
    from scipy.stats import norm

    call_p = norm.cdf(_formula_delta_d2("CE", call_k, ODDS_IV)[1])
    put_p = norm.cdf(-_formula_delta_d2("PE", put_k, ODDS_IV)[1])
    rate = cfg.market.risk_free_rate
    touch = sum(probability_touch(ODDS_SPOT, k, 30, rate, ODDS_IV, monitor_every_days=1.0) for k in (call_k, put_k))
    assert (res.cycles, res.span, res.rank_cycles) == (3, "2024", 2)
    assert (res.call_beyond_realised, res.put_beyond_realised) == (approx(1 / 3, abs=1e-3), 0.0)
    assert (res.pop_realised, res.touch_realised, res.rank_pop_realised) == (approx(2 / 3, abs=1e-3),) * 2 + (0.5,)
    assert res.call_beyond_predicted == approx(call_p, abs=1e-3) and res.put_beyond_predicted == approx(put_p, abs=1e-3)
    assert res.pop_predicted == approx(1 - call_p - put_p, abs=1e-3) == res.rank_pop_predicted
    assert res.touch_predicted == approx(min(touch, 1.0), abs=1e-3)
    assert "(3 cycles," in measured_note(res) and "67% realised" in measured_note(res)
    assert "not the one measured" not in measured_note(cfg=OptionsConfig())
    wider = replace(OptionsConfig(), overlay=replace(OptionsConfig().overlay, condor_short_delta=0.20))
    assert "This config's condor (0.20 delta, 30 days, IV rank 50) is not the one measured" in measured_note(cfg=wider)
    with pytest.raises(ValueError, match="fewer than the 4"):
        condor_calibration(cfg, start="2023-01-01", end="2024-12-31", min_cycles=4)
    (tmp_path / "iv" / f"NIFTY_v{IV_VERSION}.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        condor_calibration(cfg, start="2023-01-01", end="2024-12-31", min_cycles=3)


def test_the_scan_offers_no_naked_short_and_places_nothing(tmp_path):
    kite = ScanKite()
    out = _scan(kite, held={"RELIANCE": 1000}, wanted=["RELIANCE"], tmp=tmp_path)
    assert "strangles" not in out and kite.placed == []


def test_only_the_owner_can_scan_and_kite_must_be_connected(monkeypatch):
    import asyncio

    HTTPException = pytest.importorskip("fastapi").HTTPException   # CI installs the core only
    from api.routers.v1 import kite_accounts, options

    monkeypatch.setattr(kite_accounts, "_owner", lambda user: "someone")
    with pytest.raises(HTTPException) as e:
        asyncio.run(options.options_overlay_scan(user={"r": "user", "u": "x"}))
    assert e.value.status_code == 403

    monkeypatch.setattr(kite_accounts, "_owner", lambda user: "")
    monkeypatch.setattr(options, "get_kite_session", lambda: None)
    with pytest.raises(HTTPException) as e:
        asyncio.run(options.options_overlay_scan(user={"r": "admin", "u": "me"}))
    assert e.value.status_code == 503
    with pytest.raises(HTTPException) as e:
        asyncio.run(options.options_chain("NIFTY", "2026-11-27"))
    assert e.value.status_code == 503


def test_snapshot_round_trip_and_a_short_history_is_left_out(tmp_path, monkeypatch):
    from dataclasses import replace

    import pandas as pd

    from kite_connect.options import iv_history as ivh
    from kite_connect.options.options_config import OverlayConfig

    path = tmp_path / "iv.csv"
    cfg = replace(OptionsConfig(), overlay=OverlayConfig(history_path=str(path)))
    dates = pd.bdate_range(end="2026-10-30", periods=300)
    long = pd.DataFrame({"date": dates, "iv30": 0.2})
    monkeypatch.setattr(ivh, "underlying_prices", lambda s, c, start: (pd.Series(dtype=float), None))
    monkeypatch.setattr(ivh, "compute_history", lambda s, c, y, spot: long if s == "NIFTY" else long.tail(10))
    ivh.write_snapshot(["NIFTY", "NEWLY"], cfg)
    back = ivh.load_snapshot(cfg)
    assert set(back["symbol"]) == {"NIFTY"} and len(back) == cfg.data.lookback_sessions
    assert path.read_text().startswith("date,symbol,iv30")          # text: the Space refuses a pushed binary file


@pytest.mark.lesson("L-B6", pattern="F10", date="2026-11-02", source="B6",
                    summary="A deploy failed because a tracked data file was binary, which the Space refuses")
def test_the_deployed_iv_snapshot_is_tracked_text_the_scan_can_read():
    from pathlib import Path

    from kite_connect.options import iv_history as ivh

    cfg = OptionsConfig()
    assert Path(cfg.overlay.history_path).read_text().startswith("date,symbol,iv30")
    assert len(ivh.load_snapshot(cfg)) > 0


# ---- position alerts: the 200% and 10% rules (Cordier & Gross ch. 12)
def _credit_position():
    return OptionsPosition("p1", "paper", NOW.isoformat(), "NIFTY", EXPIRY.isoformat(),
                           [PositionLeg("S", "CE", 25100.0, "SELL", LOT, 60.0), PositionLeg("L", "CE", 25250.0, "BUY", LOT, 20.0)],
                           SPOT, IV, 70000.0)


@pytest.mark.parametrize("short,wing,rule", [
    (100.0, 20.0, "200% rule"),      # 80 to close, double the 40 credit
    (130.0, 45.0, "200% rule"),      # past it
    (24.0, 20.0, "10% rule"),        # 4 to close, a tenth of the credit
    (10.0, 12.0, "10% rule"),        # worth less than nothing to close
])
def test_a_credit_basket_alerts_on_the_two_rules(short, wing, rule):
    out = evaluate(_credit_position(), {"S": short, "L": wing}, SPOT, NOW, RATE)
    assert sum(a.startswith(rule) for a in out.alerts) == 1


def test_between_the_rules_is_quiet_and_an_unpriced_leg_says_nothing():
    calm = evaluate(_credit_position(), {"S": 60.0, "L": 20.0}, SPOT, NOW, RATE)
    assert not any("% rule" in a for a in calm.alerts)
    just = evaluate(_credit_position(), {"S": 99.0, "L": 20.0}, SPOT, NOW, RATE)      # 79 to close: not yet double
    assert not any("% rule" in a for a in just.alerts)
    assert not any("% rule" in a for a in evaluate(_credit_position(), {"S": 500.0}, SPOT, NOW, RATE).alerts)


def test_a_debit_basket_has_no_credit_rules(tmp_path):
    pos = _credit_position()
    pos.legs[0].price, pos.legs[1].price = 20.0, 60.0
    assert not any("% rule" in a for a in evaluate(pos, {"S": 200.0, "L": 60.0}, SPOT, NOW, RATE).alerts)


# ---- the legacy executor: real lot sizes, no market orders
class ExecKite:
    def __init__(self, lot=75, bid=99.0, ask=101.0, statuses=("OPEN", "COMPLETE")):
        self.lot, self.bid, self.ask, self.statuses, self.cancelled = lot, bid, ask, list(statuses), []

    def instruments(self, exchange):
        return [{"tradingsymbol": "NIFTY26NOV24000PE", "name": "NIFTY", "strike": 24000.0, "expiry": "2026-11-24",
                 "lot_size": self.lot, "tick_size": 0.05, "instrument_type": "PE", "instrument_token": 1}]

    def quote(self, keys):
        buy = [{"price": self.bid}] if self.bid else []
        sell = [{"price": self.ask}] if self.ask else []
        return {k: {"last_price": 100.0, "depth": {"buy": buy, "sell": sell}} for k in keys}

    def order_history(self, order_id):
        status = self.statuses.pop(0) if self.statuses else "OPEN"
        return [{"status": status, "average_price": 100.5}]

    def cancel_order(self, variety, order_id):
        self.cancelled.append(order_id)


@pytest.fixture
def executor(tmp_path, monkeypatch):
    import kite_connect.options.options_executor as ex
    import kite_connect.trading.order_service as os_

    monkeypatch.setattr(ex, "_JOURNAL_DB", str(tmp_path / "journal.db"))
    monkeypatch.setattr(ex, "_NFO_CACHE", {})
    monkeypatch.setattr(ex, "CLOSE_POLL_SECONDS", 0.0001, raising=True)
    monkeypatch.setattr(ex, "CLOSE_WAIT_SECONDS", 0.0005, raising=True)
    placed = []

    def fake(kite, **kw):
        placed.append(kw)
        return {"success": True, "order_id": "1"}

    monkeypatch.setattr(os_, "place_order", lambda kite, symbol, exchange, transaction_type, quantity, **kw:
                        fake(kite, symbol=symbol, side=transaction_type, quantity=quantity, **kw))
    return ex, placed


def _hedge(lots=6, lot_size=25):
    from services.risk.tail_risk_hedge import HedgeRecommendation

    return HedgeRecommendation(action="BUY_HEDGE", strike=24000.0, lots=lots, lot_size=lot_size, premium_per_lot=100.0)


def test_a_tail_hedge_keeps_its_notional_on_the_real_lot_with_a_limit(executor):
    ex, placed = executor
    out = ex.OptionsExecutor(ExecKite(lot=75)).execute_tail_hedge(_hedge(6, 25), dry_run=True)
    assert out["qty"] == 150 and placed == []             # 6 x 25 units is 2 real lots, not 6 x 75
    assert ex.OptionsExecutor(ExecKite(lot=75)).execute_tail_hedge(_hedge(1, 25), dry_run=True)["qty"] == 75
    ex.OptionsExecutor(ExecKite(lot=75)).execute_tail_hedge(_hedge(6, 25))
    assert placed[0]["quantity"] == 150 and placed[0]["order_type"] == "LIMIT"
    assert placed[0]["price"] == approx(103.05, abs=0.001)    # ask 101 + 2%, on the tick


def test_no_ask_means_no_hedge_order(executor):
    ex, placed = executor
    out = ex.OptionsExecutor(ExecKite(ask=0)).execute_tail_hedge(_hedge())
    assert out["success"] is False and "no ask" in out["error"] and placed == []


def test_a_close_is_a_limit_and_the_journal_records_the_fill(executor, monkeypatch):
    ex, placed = executor
    closed = []
    monkeypatch.setattr(ex, "close_position", lambda jid, px, close_order_id="": closed.append((jid, px)))
    monkeypatch.setattr(ex, "CLOSE_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(ex, "CLOSE_POLL_SECONDS", 0.001)
    out = ex.OptionsExecutor(ExecKite()).close_option_position(7, "NIFTY26NOV24000PE", "SELL", 75)
    assert placed[0]["order_type"] == "LIMIT" and placed[0]["side"] == "BUY" and placed[0]["is_exit"] is True
    assert out["success"] and closed == [(7, 100.5)]


def test_an_unfilled_close_is_cancelled_and_the_journal_stays_open(executor, monkeypatch):
    ex, placed = executor
    closed = []
    monkeypatch.setattr(ex, "close_position", lambda *a, **k: closed.append(a))
    monkeypatch.setattr(ex, "CLOSE_WAIT_SECONDS", 0.002)
    monkeypatch.setattr(ex, "CLOSE_POLL_SECONDS", 0.001)
    kite = ExecKite(statuses=("OPEN",) * 10)
    out = ex.OptionsExecutor(kite).close_option_position(7, "NIFTY26NOV24000PE", "SELL", 75)
    assert out["success"] is False and kite.cancelled == ["1"] and closed == []


def test_no_quote_means_no_close_order(executor):
    ex, placed = executor
    out = ex.OptionsExecutor(ExecKite(ask=0)).close_option_position(7, "NIFTY26NOV24000PE", "SELL", 75)
    assert out["success"] is False and placed == []


# ---- events: the near-month IV skew and the hand-kept event list
@pytest.mark.parametrize("points,warns", [
    ([(13.0, 0.20), (41.0, 0.16)], True),         # 4 points above: something is expected
    ([(13.0, 0.19), (41.0, 0.16)], True),         # exactly the 3-point limit
    ([(13.0, 0.18), (41.0, 0.16)], False),
    ([(13.0, 0.16), (41.0, 0.20)], False),        # an upward curve is normal
    ([(13.0, 0.30)], False),                      # one expiry compares with nothing
    ([(13.0, None), (41.0, 0.20)], False),
])
def test_skew_warning(points, warns):
    from kite_connect.options.iv_history import skew_warning

    out = skew_warning("NIFTY", points, OptionsConfig())
    assert bool(out) is warns
    if warns:
        assert out.startswith("NIFTY: 13-day IV") and "check for an event" in out


def test_the_scan_logs_the_skew(tmp_path):
    class Skewed(ScanKite):
        def quote(self, keys):
            out = super().quote(keys)
            for k, v in out.items():
                sym = k.split(":", 1)[1]
                if sym.startswith(f"NIFTY{ScanKite.MONTH:%y%m%d}") and "depth" in v:   # the near expiry is rich
                    i = self.by_symbol[sym]
                    px = black_scholes(i["instrument_type"], SPOT, i["strike"], days_to_expiry(i["expiry"], NOW), RATE, 0.60).price
                    v.update(last_price=px, depth={"buy": [{"price": px - 0.25}], "sell": [{"price": px + 0.25}]})
            return out

    assert any("check for an event" in x for x in _scan(Skewed(), tmp=tmp_path)["log"])
    assert not any("check for an event" in x for x in _scan(ScanKite(), tmp=tmp_path)["log"])


def test_the_pre_trade_report_prints_the_skew(tmp_path):
    report = _report(_broker(tmp_path))
    assert "IV skew" not in report.text()
    report.event_skew = "NIFTY: 13-day IV 20.0% stands above 41-day 16.0%: check for an event before that expiry"
    assert "IV skew: NIFTY: 13-day" in report.text()


def test_the_event_list_says_when_it_has_run_out():
    from kite_connect.options.sleeves import EVENT_DATES, events_ahead

    assert events_ahead(EVENT_DATES[-1]) and not events_ahead(pd.Timestamp(EVENT_DATES[-1]) + pd.Timedelta(days=1))


# ---- the chain recorder (OX1, plan 5cg): what A1's legs really cost, read from a recorded chain

REC_NOW = datetime(2026, 12, 10, 11, 0, tzinfo=IST)
REC_SPOT, REC_VIX = 26000.0, 13.0
REC_EXPIRIES = (date(2026, 12, 22), date(2026, 12, 29), date(2027, 1, 5), date(2027, 1, 12), date(2027, 1, 19),
                date(2027, 1, 25), date(2027, 2, 23))


class ChainKite:
    """NIFTY's weeklies and monthlies around December 2026, priced at Black-Scholes, two-sided, and India VIX."""

    def __init__(self, empty=False, spot=REC_SPOT):
        self.empty, self.spot, self.dump, self.by_symbol = empty, spot, [], {}
        for e in REC_EXPIRIES:
            for k in range(18000, 34001, 100):
                for t in ("CE", "PE"):
                    row = {"instrument_token": len(self.dump) + 1, "tradingsymbol": f"NIFTY{e:%y%m%d}{k}{t}",
                           "name": "NIFTY", "expiry": e, "strike": float(k), "tick_size": 0.05, "lot_size": LOT,
                           "instrument_type": t, "segment": "NFO-OPT", "exchange": "NFO"}
                    self.dump.append(row)
                    self.by_symbol[row["tradingsymbol"]] = row

    def instruments(self, exchange):
        return self.dump

    def quote(self, keys):
        out = {}
        for key in keys:
            if key in ("NSE:NIFTY 50", "NSE:INDIA VIX"):
                if self.spot:
                    out[key] = {"last_price": self.spot if key == "NSE:NIFTY 50" else REC_VIX}
                continue
            if self.empty:
                continue
            i = self.by_symbol[key.split(":", 1)[1]]
            px = black_scholes(i["instrument_type"], REC_SPOT, i["strike"], days_to_expiry(i["expiry"], REC_NOW),
                               RATE, 0.13).price
            out[key] = {"last_price": px, "oi": 5000.0, "volume": 10.0,
                        "depth": {"buy": [{"price": round(px * 0.98, 2), "quantity": 650, "orders": 3},
                                          {"price": 0, "quantity": 0, "orders": 0}],
                                  "sell": [{"price": round(px * 1.02 + 0.05, 2), "quantity": 1300, "orders": 2}]}}
        return out


class StateBook:
    """A Neon book's key-value state."""

    def __init__(self, state=None):
        self.state = dict(state or {})

    def sync_state(self, values):
        self.state.update(values)
        return True

    def read_state(self):
        return dict(self.state)


def _closes(last, n=300, a=0.01):
    """NIFTY 50 closes to ``last`` whose daily log returns alternate -a, +a: A1's sigma a sqrt(252 / 251), mu 0."""
    days = pd.bdate_range(end=pd.Timestamp(last), periods=n)
    return pd.Series(REC_SPOT * np.exp(np.cumsum([a if i % 2 else -a for i in range(n)])), index=days)


def _q(bid, ask, bid_qty=650, ask_qty=1300, oi=5000.0):
    return {"b": [[bid, bid_qty]] if bid else [], "a": [[ask, ask_qty]] if ask else [], "l": ask, "oi": oi, "v": 10.0}


def _a1_snap(at, nearer, calls, target=None, target_side=None):
    e = {nearer: {"lot": LOT, "CE": calls, "PE": {}}}
    if target:
        e[target] = target_side
    return {"at": at, "spot": REC_SPOT, "vix": REC_VIX, "monthly": [nearer, "2027-01-25"], "target": target, "e": e}


def test_the_recorder_keeps_out_of_the_money_strikes_inside_its_bands_on_three_expiries(tmp_path):
    from kite_connect.options import chain_recorder as cr

    book = StateBook()
    out = cr.snapshot(now=REC_NOW, book=book, broker=_broker(tmp_path, ChainKite()))
    assert out["stored"] == "option_chain_2026-12-10T1100"
    snap = json.loads(book.state[out["stored"]])
    # the next two monthly expiries (each month's latest, not the 22 Dec weekly) and the scan's target, the expiry
    # nearest 30 days inside 21-56 (12 Jan at 33 days, against 5 Jan at 26)
    assert snap["monthly"] == ["2026-12-29", "2027-01-25"] and snap["target"] == "2027-01-12"
    assert sorted(snap["e"]) == ["2026-12-29", "2027-01-12", "2027-01-25"]
    for expiry, calls_sd in (("2026-12-29", 7.0), ("2027-01-12", 4.0), ("2027-01-25", 4.0)):
        sd = REC_SPOT * REC_VIX / 100 * math.sqrt(days_to_expiry(date.fromisoformat(expiry), REC_NOW) / 365)
        calls = sorted(float(k) for k in snap["e"][expiry]["CE"])
        puts = sorted(float(k) for k in snap["e"][expiry]["PE"])
        assert calls[0] == REC_SPOT and puts[-1] == REC_SPOT                 # out of the money only, spot both sides
        assert calls[-1] == math.floor((REC_SPOT + calls_sd * sd) / 100) * 100   # the nearer monthly's calls to 7 SD
        assert puts[0] == math.ceil((REC_SPOT - 4.0 * sd) / 100) * 100
    q = snap["e"]["2026-12-29"]["CE"]["27000"]
    assert len(q["b"]) == 1 and q["b"][0][1] == 650 and q["a"][0][1] == 1300   # the empty level dropped
    assert snap["e"]["2026-12-29"]["lot"] == LOT and snap["vix"] == REC_VIX


def test_the_recorder_stores_nothing_out_of_hours_or_without_a_login_and_refuses_a_chain_without_prices(
        tmp_path, monkeypatch):
    from kite_connect.auth import daily_login
    from kite_connect.options import chain_recorder as cr

    def no_neon():
        raise AssertionError("Neon touched")

    monkeypatch.setattr(cr, "_book", no_neon)
    for at in (datetime(2026, 12, 10, 15, 29, tzinfo=IST), datetime(2026, 12, 10, 9, 19, tzinfo=IST),
               datetime(2026, 12, 12, 11, 0, tzinfo=IST), datetime(2026, 12, 25, 11, 0, tzinfo=IST)):   # Sat, holiday
        assert "outside market hours" in cr.snapshot(now=at)["skipped"]
    monkeypatch.setattr(daily_login, "kite_from_stored_token", lambda book=None: None)
    assert cr.snapshot(now=REC_NOW) == {"skipped": "no Kite login today"}
    with pytest.raises(RuntimeError, match="no quotes"):
        cr.snapshot(now=REC_NOW, book=StateBook(), broker=_broker(tmp_path, ChainKite(empty=True)))
    with pytest.raises(RuntimeError, match="India VIX"):
        cr.snapshot(now=REC_NOW, book=StateBook(), broker=_broker(tmp_path, ChainKite(spot=None)))


def test_a1_sells_and_buys_the_first_quoted_calls_above_its_levels_and_costs_the_excess_over_one_tick():
    from kite_connect.options import chain_recorder as cr

    sigma = 0.01 * math.sqrt(252 / 251)
    short_level = REC_SPOT * (1 + 2 * sigma * math.sqrt(15))       # 28,018: 28,100 has no bid, so A1 sells 28,200
    wing_level = REC_SPOT * (1 + 3 * sigma * math.sqrt(15))        # 29,027: it buys 29,100
    assert 28000 < short_level < 28100 and 29000 < wing_level < 29100
    calls = {str(k): _q(1.0, 1.6) for k in range(26000, 30001, 100)}
    calls["28100"] = _q(0, 1.5)
    calls["29100"] = _q(0.20, 0.40, ask_qty=195)
    rows = cr.a1_rows([_a1_snap("2026-12-14T15:10:00+05:30", "2026-12-29", calls)],
                      _closes(date(2026, 12, 11))).set_index("leg")
    assert rows.loc["short", "strike"] == 28200 and rows.loc["short", "unquoted_passed"] == 1
    assert rows.loc["wing", "strike"] == 29100 and rows.loc["wing", "unquoted_passed"] == 0
    assert rows.loc["short", "excess"] == approx(0.30 - 0.05) and rows.loc["wing", "excess"] == approx(0.10 - 0.05)
    assert rows.loc["short", "lots_best"] == approx(650 / LOT) and rows.loc["wing", "lots_best"] == approx(195 / LOT)
    with pytest.raises(ValueError, match="refresh the F&O store"):                # stale closes would move sigma
        cr.a1_rows([_a1_snap("2026-12-14T15:10:00+05:30", "2026-12-29", calls)], _closes(date(2026, 12, 4)))


def test_the_rule_waits_for_ten_sessions_then_sets_the_median_excess_against_037():
    from kite_connect.options import chain_recorder as cr

    def state(bid, ask, sessions):
        calls = {str(k): _q(bid, ask) for k in range(26000, 34001, 100)}
        days = list(pd.bdate_range("2026-12-07", periods=sessions)) + [pd.Timestamp("2026-12-02"),
                                                                       pd.Timestamp("2026-12-21")]
        return {f"option_chain_{d:%Y-%m-%d}T1500": json.dumps(_a1_snap(f"{d:%Y-%m-%d}T15:00:00+05:30", "2026-12-27",
                                                                         calls)) for d in days}

    closes = _closes(date(2026, 12, 18))
    early = cr.a1_spread(state=state(1.0, 2.0, 9), closes=closes)
    assert early["sessions"] == 9 and early["rule"].startswith("not yet decidable")   # 2 and 21 Dec: 25 and 6 days
    wide = cr.a1_spread(state=state(1.0, 2.0, 10), closes=closes)
    assert wide["median_excess_points"] == 0.45 and wide["rule"].startswith("above 0.37: A1 does not go live")
    edge = cr.a1_spread(state=state(1.0, 1.84, 10), closes=closes)            # exactly 0.37: not above it
    assert edge["median_excess_points"] == 0.37 and edge["rule"].startswith("0.37 or below")
    assert cr.a1_spread(state=state(1.0, 2.0, 10), closes=closes, until="2026-12-17")["sessions"] == 9


def test_the_condor_columns_are_the_scans_own_legs_from_the_recorded_mid():
    from kite_connect.options import chain_recorder as cr

    expiry = date(2027, 1, 12)
    dte = days_to_expiry(expiry, REC_NOW)
    side, deltas = {"lot": LOT, "CE": {}, "PE": {}}, {"CE": {}, "PE": {}}
    for k in range(20000, 32001, 100):
        for t in ("CE", "PE"):
            if (t == "CE" and k < REC_SPOT) or (t == "PE" and k > REC_SPOT):
                continue
            g = black_scholes(t, REC_SPOT, float(k), dte, RATE, 0.13)
            half = max(0.05, 0.02 * g.price)
            side[t][str(k)] = _q(round(g.price - half, 6), round(g.price + half, 6))
            if k != REC_SPOT and g.price - half > 0:
                deltas[t][float(k)] = abs(g.delta)
    snap = _a1_snap(REC_NOW.isoformat(), "2026-12-29", {}, target=expiry.isoformat(), target_side=side)
    rows = cr.condor_rows([snap]).set_index("leg")
    for t in ("CE", "PE"):
        for leg, d in (("short", 0.15), ("wing", 0.05)):
            want = min(deltas[t], key=lambda k: abs(deltas[t][k] - d))
            assert rows.loc[f"{t} {leg}", "strike"] == want
            assert rows.loc[f"{t} {leg}", "half_spread"] == approx(max(0.05, 0.02 * black_scholes(
                t, REC_SPOT, want, dte, RATE, 0.13).price))


def test_the_record_status_counts_sessions_and_stops_at_its_cap(monkeypatch):
    from kite_connect.options import chain_recorder as cr

    state = {"option_chain_2026-12-10T1100": "x" * 40, "option_chain_2026-12-10T1500": "x" * 40,
             "option_chain_2026-12-11T1100": "x" * 40, "unrelated": "y" * 1000}
    out = cr.status(state=state)
    assert (out["snapshots"], out["sessions"], out["first"], out["last"]) == (3, 2, "2026-12-10T1100", "2026-12-11T1100")
    assert not out["cap_reached"]
    monkeypatch.setattr(cr, "CAP_BYTES", 120)
    assert cr.status(state=state)["cap_reached"] and "stop the recorder" in cr.status(state=state)["action"]


def test_iv30_calendar_check_is_off_by_default_and_refuses_an_arbitraged_pair():
    """DH1 (Taleb, Dynamic Hedging ch. 9): a near expiry carrying more total variance than the far one is a stale
    or wrong quote.  Off, the IV is interpolated as every recorded history was; on, the session has no IV."""
    from kite_connect.options.iv_history import calendar_arbitrage, constant_maturity
    from kite_connect.options.options_config import OptionsConfig

    assert OptionsConfig().data.iv_calendar_check is False
    clean, bad = [(20, 0.25), (48, 0.22)], [(20, 0.40), (48, 0.20)]
    for pts in (clean, bad):
        assert constant_maturity(pts, 30) == constant_maturity(pts, 30, calendar_check=False)
    assert calendar_arbitrage(clean, 30) is None
    assert constant_maturity(clean, 30, calendar_check=True) == constant_maturity(clean, 30)
    assert "calendar arbitrage" in calendar_arbitrage(bad, 30)
    assert constant_maturity(bad, 30) is not None
    assert constant_maturity(bad, 30, calendar_check=True) is None
    assert constant_maturity([(48, 0.22)], 30, calendar_check=True) == 0.22          # one side only: as before
