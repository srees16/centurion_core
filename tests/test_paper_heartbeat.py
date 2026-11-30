"""The alarm for a day that silently did not trade (18 Sep 2026)."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from tools.paper_heartbeat import check, sessions_behind

IST = timezone(timedelta(hours=5, minutes=30))
FRI, SAT, SUN, MON, TUE = (date(2026, 9, 18), date(2026, 9, 19), date(2026, 9, 20),
                           date(2026, 9, 21), date(2026, 9, 22))


def _ist(d: date, hh: int = 0, mm: int = 0) -> datetime:
    return datetime(d.year, d.month, d.day, hh, mm, tzinfo=IST)


@pytest.mark.parametrize("latest,now,expected,why", [
    (FRI, _ist(FRI, 20), 0, "traded today, after the close"),
    (date(2026, 9, 17), _ist(FRI, 12), 0, "Friday's session is not over at noon"),
    (FRI, _ist(SAT, 0, 15), 0, "Saturday: nothing was due"),
    (FRI, _ist(MON, 0, 15), 0, "Monday after midnight: Monday's session is not due yet"),
    (FRI, _ist(TUE, 0, 15), 1, "Monday's night run is still due (late or retried)"),
    (FRI, _ist(date(2026, 9, 23), 0, 15), 2, "Monday and Tuesday were lost"),
    (date(2026, 9, 11), _ist(FRI, 22), 4, "a whole week missed; Mon 14 Sep was a holiday, not a session"),
    (date(2026, 11, 9), _ist(date(2026, 11, 11), 5, 13), 0,
     "11 Nov 2026's false alarm: Tue 10 Nov an NSE holiday, Wednesday's session not yet due"),
    (date(2026, 11, 9), _ist(date(2026, 11, 12), 5, 13), 1, "Wednesday 11 Nov's run is due by Thursday morning"),
    (None, _ist(FRI, 20), 0, "no book yet"),
])
@pytest.mark.lesson('L-HB2',
                    pattern='F2',
                    date='2026-11-11',
                    source='HB2',
                    summary="The heartbeat counted weekdays, so a holiday raised a false 'has not traded' alarm")
def test_sessions_behind(latest, now, expected, why):
    assert sessions_behind(latest, now) == expected, why


class _Cloud:
    def __init__(self, latest): self._latest = latest
    def read_state(self): return {"epoch": "2026-09-17T05:16:25+00:00", "last_run_at": "x",
                                  "book_writer": "github_actions"}
    def read_snapshots(self, since_epoch=True):
        return pd.DataFrame({"date": [self._latest], "equity": [3_577_634.0]})


def _at(monkeypatch, latest, today):
    import tools.paper_heartbeat as hb
    monkeypatch.setattr("database.paper_cloud.get_paper_cloud", lambda: _Cloud(latest))

    class FrozenDatetime(hb.datetime):
        @classmethod
        def now(cls, tz=None): return hb.datetime.combine(today, hb.datetime.min.time(), tz)

    monkeypatch.setattr(hb, "datetime", FrozenDatetime)
    return hb.check()


def test_a_book_that_traded_today_is_healthy(monkeypatch):
    result = _at(monkeypatch, "2026-09-18", FRI)
    assert result["ok"] and not result["stale"] and result["sessions_behind"] == 0


def test_one_session_still_due_is_tolerated(monkeypatch):
    result = _at(monkeypatch, "2026-09-18", TUE)        # Tuesday 00:00: Monday's night run still due
    assert result["ok"] and not result["stale"]
    assert "one NSE session behind" in result["reason"]


def test_a_holiday_before_today_is_not_a_missed_session(monkeypatch):
    result = _at(monkeypatch, "2026-11-09", date(2026, 11, 11))   # the 11 Nov 2026 false alarm
    assert result["ok"] and not result["stale"] and result["sessions_behind"] == 0


def test_two_missed_sessions_raise_the_alarm(monkeypatch):
    result = _at(monkeypatch, "2026-09-18", date(2026, 9, 23))
    assert result["stale"] and not result["ok"]
    assert "missed" in result["reason"]


def test_no_database_is_treated_as_stale(monkeypatch):
    monkeypatch.setattr("database.paper_cloud.get_paper_cloud", lambda: None)
    assert check()["stale"] is True


def test_a_database_error_is_reported_not_raised(monkeypatch):
    """A blip must fail the run with a readable reason, not a traceback."""
    def boom():
        raise RuntimeError("could not connect to server")

    monkeypatch.setattr("database.paper_cloud.get_paper_cloud", boom)
    result = check()
    assert result["stale"] is True
    assert "database unreachable" in result["reason"]


FRI_NIGHT = datetime(2026, 10, 30, 20, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
FRI_SESSION = "2026-10-30"


def _finished(monkeypatch, *, deployed=None, other=None, live=None, mode="dry_run", started_later=False):
    """The gate on a Friday night, with Neon holding the given state per schema."""
    from types import SimpleNamespace as Book

    from kite_connect.trading.live_session import LIVE_DRY_LAST_SESSION_KEY, live_schema
    from nse_engine.books import DAILY_STATE_KEY
    from tools.paper_heartbeat import session_finished

    done = {"engine_last_session": FRI_SESSION}
    states = {None: {**done, DAILY_STATE_KEY: FRI_SESSION, **(deployed or {})},
              "e4": {**done, **(other or {})},
              live_schema(): {LIVE_DRY_LAST_SESSION_KEY: FRI_SESSION, **(live or {})}}

    class Cloud:
        def __init__(self, mgr, schema=None): self.schema = schema
        def read_state(self): return states[self.schema]

    def book(name, schema, start="2026-10-01"):
        return Book(name=name, schema=schema, deployment=Book(paper_start_date=date.fromisoformat(start)))

    books = [book("deployed", None), book("e4", "e4", "2027-01-01" if started_later else "2026-10-01")]
    monkeypatch.setenv("CENTURION_LIVE_MODE", mode)
    monkeypatch.setattr("database.connection.get_db_manager", lambda: object())
    monkeypatch.setattr("database.paper_cloud.PaperCloudSync", Cloud)
    monkeypatch.setattr("nse_engine.books.discover_books", lambda: books)
    return session_finished(FRI_NIGHT)


def test_a_finished_night_stops_the_backup_runs(monkeypatch):
    assert _finished(monkeypatch) == (True, f"session {FRI_SESSION} finished")


@pytest.mark.parametrize("state,why", [
    ({"deployed": {"engine_last_session": "2026-10-29"}}, "1 of 2 books behind"),
    ({"other": {"engine_last_session": "2026-10-29"}}, "1 of 2 books behind"),
    ({"other": {"engine_last_session": None}}, "1 of 2 books behind"),
    ({"live": {"live_dry_run_last_session": "2026-10-29"}}, "live session has not run"),
    ({"deployed": {"daily_summary_sent": "2026-10-29"}}, "nightly email"),
])
def test_anything_left_undone_lets_the_backup_run_go(monkeypatch, state, why):
    finished, reason = _finished(monkeypatch, **state)
    assert not finished and why in reason


def _finished_with_a_futures_book(monkeypatch, ledger):
    """Friday night with a levered book whose share book is done and whose futures ledger is ``ledger``."""
    from types import SimpleNamespace as Book

    from kite_connect.trading.futures_overlay import STATE_KEY
    from kite_connect.trading.live_session import LIVE_DRY_LAST_SESSION_KEY, live_schema
    from nse_engine.books import DAILY_STATE_KEY
    from tools.paper_heartbeat import session_finished

    done = {"engine_last_session": FRI_SESSION}
    states = {None: {**done, DAILY_STATE_KEY: FRI_SESSION},
              "futures": {**done, **({} if ledger is None else {STATE_KEY: ledger})},
              live_schema(): {LIVE_DRY_LAST_SESSION_KEY: FRI_SESSION}}

    class Cloud:
        def __init__(self, mgr, schema=None): self.schema = schema
        def read_state(self): return states[self.schema]

    start = date(2026, 10, 1)
    books = [Book(name="deployed", schema=None, deployment=Book(paper_start_date=start)),
             Book(name="futures", schema="futures",
                  deployment=Book(paper_start_date=start, futures_overlay={"leverage": 1.75}))]
    monkeypatch.setenv("CENTURION_LIVE_MODE", "dry_run")
    monkeypatch.setattr("database.connection.get_db_manager", lambda: object())
    monkeypatch.setattr("database.paper_cloud.PaperCloudSync", Cloud)
    monkeypatch.setattr("nse_engine.books.discover_books", lambda: books)
    return session_finished(FRI_NIGHT)


@pytest.mark.parametrize("ledger", [
    '{"last_session": "2026-10-29", "history": []}',      # the F&O file came late: the leg was deferred
    None,                                                 # its first night, deferred: no ledger yet
    '{"history": []}',                                    # a ledger that never marked a session
    "not json",                                           # unreadable is not finished
])
@pytest.mark.lesson('L-FL1',
                    pattern='F1',
                    date='2026-11-14',
                    source='FL1',
                    summary='The backup-run gate called a night finished with the futures leg still waiting; five sessions were lost')
def test_a_futures_leg_not_marked_tonight_keeps_the_backup_runs_on(monkeypatch, ledger):
    """FL1 (14 Nov 2026): the backups were stopped with the futures leg deferred, and the futures book lost
    five sessions (2-4 and 12-13 Nov)."""
    finished, why = _finished_with_a_futures_book(monkeypatch, ledger)
    assert not finished and why == f"1 futures leg(s) not marked at {FRI_SESSION} (NSE's F&O file was late)"


def test_a_futures_leg_marked_tonight_lets_the_night_finish(monkeypatch):
    ledger = '{"last_session": "%s", "history": [{"date": "%s"}]}' % (FRI_SESSION, FRI_SESSION)
    assert _finished_with_a_futures_book(monkeypatch, ledger) == (True, f"session {FRI_SESSION} finished")


def test_a_no_login_skip_is_not_finished(monkeypatch):
    """A later Kite login can still run the session, so the backups stay on (unlike ``nightly_health``)."""
    from kite_connect.trading.live_session import LIVE_DRY_LAST_SESSION_KEY, LIVE_SKIP_NOTIFIED_KEY

    finished, _ = _finished(monkeypatch, live={LIVE_DRY_LAST_SESSION_KEY: "2026-10-29",
                                               LIVE_SKIP_NOTIFIED_KEY: FRI_SESSION})
    assert not finished


def test_the_live_key_is_ignored_with_the_live_book_off(monkeypatch):
    assert _finished(monkeypatch, mode="", live={"live_dry_run_last_session": "2026-10-29"})[0]


def test_a_book_not_started_is_not_waited_for(monkeypatch):
    assert _finished(monkeypatch, other={"engine_last_session": None}, started_later=True)[0]


def test_unreadable_neon_lets_the_backup_run_go_and_names_no_host(monkeypatch):
    from tools.paper_heartbeat import session_finished

    def boom():
        raise RuntimeError("could not connect to secret-host.neon.tech")

    monkeypatch.setattr("database.connection.get_db_manager", boom)
    finished, why = session_finished(FRI_NIGHT)
    assert not finished and why == "Neon unreadable: RuntimeError"


def test_the_gate_writes_its_output_only_when_finished(monkeypatch, tmp_path):
    import tools.paper_heartbeat as hb

    out = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr("sys.argv", ["paper_heartbeat", "--session-finished"])
    monkeypatch.setattr(hb, "session_finished", lambda: (False, "behind"))
    assert hb.main() == 0 and not out.exists()
    monkeypatch.setattr(hb, "session_finished", lambda: (True, "done"))
    assert hb.main() == 0 and out.read_text() == "session_finished=true\n"


class TestSmtpCredentials:
    """Gmail App Passwords are shown in groups of four; copying brings spaces."""

    @pytest.mark.parametrize("raw,why", [
        ("abcd efgh ijkl mnop", "as Google displays it"),
        ("abcd efgh ijkl mnop", "copied with non-breaking spaces"),
        ("abcdefghijklmnop\n", "trailing newline from a paste"),
        ("  abcdefghijklmnop  ", "padded"),
        ("abcdefghijklmnop", "already clean"),
    ])
    def test_credentials_are_stripped_to_something_smtplib_can_send(self, raw, why, monkeypatch):
        from services.notifications.manager import _smtp_settings

        monkeypatch.setenv("CENTURION_EMAIL_USER", " bot@example.com ")
        monkeypatch.setenv("CENTURION_EMAIL_PASS", raw)
        host, port, user, password = _smtp_settings()
        assert password == "abcdefghijklmnop", why
        assert user == "bot@example.com"
        password.encode("ascii")        # smtplib does this; a stray NBSP used to raise here
        assert port == 587 and host == "smtp.gmail.com"


@pytest.mark.parametrize("late,expected", [
    (1, "hf scheduler retry: 1 futures leg(s) not marked"),      # FL1: the leg is waiting for NSE's late file
    (0, None),                                                   # all done: the retry stays quiet, as before
    (RuntimeError("neon down"), None),                           # unknown: left to the backup crons
])
def test_the_evening_retry_starts_a_run_only_for_a_futures_leg_still_waiting(monkeypatch, late, expected):
    """The share books are done at 19:00; the 20:30 retry used to do nothing whatever the futures leg's state."""
    pytest.importorskip("apscheduler")                           # the scheduler module is the app's, not the core's
    import scheduler
    import tools.paper_heartbeat as hb

    class Cloud:
        def read_state(self): return {"engine_last_session": "9999-12-31"}
        def sync_state(self, state): return True

    def behind():
        if isinstance(late, Exception):
            raise late
        return late

    sent = []
    monkeypatch.setenv("CENTURION_GH_DISPATCH_TOKEN", "t")
    monkeypatch.setattr("database.paper_cloud.get_paper_cloud", lambda: Cloud())
    monkeypatch.setattr(hb, "futures_behind_tonight", behind)
    monkeypatch.setattr(scheduler, "_github_dispatch", lambda wf, inputs, token: sent.append(inputs["reason"]) or 204)
    monkeypatch.setattr(scheduler, "_save_run", lambda *a, **k: None)
    scheduler._dispatch_nse_paper_workflow()
    assert sent == ([expected] if expected else [])


def test_the_space_sends_the_newsletter_on_saturdays_only_with_the_users_key(monkeypatch):
    """NL1: the newsletter's jobs run where the users' data key is, and a failure never stops the scheduler."""
    pytest.importorskip("apscheduler")
    import scheduler
    from api import newsletter

    jobs = []

    class Scheduler:
        def __init__(self, **_): pass
        def add_job(self, fn, trigger, id, **_): jobs.append((id, str(trigger)))
        def start(self): pass

    monkeypatch.setattr("apscheduler.schedulers.blocking.BlockingScheduler", Scheduler)
    monkeypatch.setattr(scheduler, "_init_cache_db", lambda: None)
    monkeypatch.delenv("CENTURION_GH_DISPATCH_TOKEN", raising=False)
    monkeypatch.setenv("CENTURION_USER_DATA_KEY", "key")
    scheduler.start_scheduler()
    assert [j for j, _ in jobs] == ["newsletter", "newsletter_retry"]
    assert all("day_of_week='sat'" in t for _, t in jobs) and ["10", "13"] == [t.split("hour='")[1][:2] for _, t in jobs]
    jobs.clear()
    monkeypatch.delenv("CENTURION_USER_DATA_KEY")
    scheduler.start_scheduler()
    assert jobs == []

    def down(*a, **k):
        raise RuntimeError("neon down")

    monkeypatch.setattr(newsletter, "send_week", down)
    scheduler._send_newsletter()                          # logged; the 13:00 retry tries again


def test_futures_behind_tonight_counts_only_started_levered_books(monkeypatch):
    from types import SimpleNamespace as Book

    from kite_connect.trading.futures_overlay import STATE_KEY
    import tools.paper_heartbeat as hb

    states = {None: {}, "futures": {STATE_KEY: '{"last_session": "2026-10-29"}'}, "later": {}}

    class Cloud:
        def __init__(self, mgr, schema=None): self.schema = schema
        def read_state(self): return states[self.schema]

    dep = lambda start, fut: Book(paper_start_date=date.fromisoformat(start), futures_overlay=fut)
    books = [Book(name="deployed", schema=None, deployment=dep("2026-10-01", None)),
             Book(name="futures", schema="futures", deployment=dep("2026-10-01", {"leverage": 1.75})),
             Book(name="later", schema="later", deployment=dep("2027-01-01", {"leverage": 1.75}))]
    monkeypatch.setattr("database.connection.get_db_manager", lambda: object())
    monkeypatch.setattr("database.paper_cloud.PaperCloudSync", Cloud)
    monkeypatch.setattr("nse_engine.books.discover_books", lambda: books)
    assert hb.futures_behind_tonight(FRI_NIGHT) == 1
    states["futures"] = {STATE_KEY: '{"last_session": "%s"}' % FRI_SESSION}
    assert hb.futures_behind_tonight(FRI_NIGHT) == 0


# ---------------------------------------------------------------- RS1: the outside trigger's evening rescue

THU_1945 = datetime(2026, 10, 29, 19, 45, tzinfo=timezone(timedelta(hours=5, minutes=30)))


def _decide(monkeypatch, status, now=THU_1945, kite_login=None):
    import tools.paper_heartbeat as hb

    monkeypatch.setattr(hb, "night_status", lambda n=None: status)
    return hb.rescue_decision(now, kite_login=kite_login)


@pytest.mark.parametrize("status,login,start,needle", [
    (("books", "7 of 7 books behind 2026-10-29"), None, True, "books behind"),          # the 19:00 start never ran
    (("email", "the nightly email for 2026-10-29 has not gone"), None, True, "email"),
    (("unreadable", "Neon unreadable: OperationalError"), None, True, "Neon unreadable"),  # let a run find out
    (("live", "the live session has not run for 2026-10-29"), True, True, "live session"),  # a late Kite login
    (("live", "the live session has not run for 2026-10-29"), False, False, "no Kite login today"),
    (("futures", "1 futures leg(s) not marked at 2026-10-29"), None, False, "20:30 retry"),
    (("finished", "session 2026-10-29 finished"), None, False, "finished"),
])
@pytest.mark.lesson('L-RS1',
                    pattern='F2',
                    date='2026-11-14',
                    source='RS1',
                    summary='The nightly run had one on-time trigger; the documented second one was not firing')
def test_the_rescue_starts_a_run_only_for_what_a_run_can_still_do(monkeypatch, status, login, start, needle):
    decided, why = _decide(monkeypatch, status, kite_login=login)
    assert decided is start and needle in why


@pytest.mark.parametrize("now,why", [
    (datetime(2026, 10, 31, 19, 45, tzinfo=timezone(timedelta(hours=5, minutes=30))), "a Saturday"),
    (datetime(2026, 11, 10, 19, 45, tzinfo=timezone(timedelta(hours=5, minutes=30))), "an NSE holiday"),
    (datetime(2026, 10, 29, 14, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))), "the market is still open"),
])
def test_the_rescue_does_nothing_when_no_session_closed_today(monkeypatch, now, why):
    decided, reason = _decide(monkeypatch, ("books", "7 of 7 books behind"), now=now)
    assert decided is False and "nothing is due" in reason, why


def test_night_status_and_session_finished_agree(monkeypatch):
    """The gate's answer is unchanged by the split: finished only when nothing is left."""
    import tools.paper_heartbeat as hb

    assert _finished(monkeypatch) == (True, f"session {FRI_SESSION} finished")
    assert hb.night_status(FRI_NIGHT) == (hb.FINISHED, f"session {FRI_SESSION} finished")


class _Api:
    """GitHub's Actions API as the rescue calls it: every call recorded."""

    def __init__(self, running=0, queued=0, dispatch=204, fail=()):
        self.counts, self.dispatch, self.fail, self.calls = {"in_progress": running, "queued": queued}, dispatch, set(fail), []

    def __call__(self, method, path, token, body=None):
        self.calls.append((method, path, body))
        if method in self.fail:
            raise OSError("api down")
        if method == "GET":
            return 200, {"total_count": self.counts[path.split("status=")[1].split("&")[0]]}
        return self.dispatch, None


def test_the_rescue_starts_the_nightly_workflow_with_its_reason(monkeypatch):
    import tools.paper_heartbeat as hb

    monkeypatch.setattr(hb, "night_status", lambda n=None: ("books", "7 of 7 books behind 2026-10-29"))
    api = _Api()
    assert hb.rescue(THU_1945, token="t", api=api) == ("started", "7 of 7 books behind 2026-10-29")
    method, path, body = api.calls[-1]
    assert (method, path) == ("POST", "workflows/nse-paper-trading.yml/dispatches")
    assert body == {"ref": "main", "inputs": {"reason": "rescue: 7 of 7 books behind 2026-10-29"}}


@pytest.mark.parametrize("api,token,outcome,needle", [
    (_Api(running=1), "t", "skipped", "a nightly run is in progress"),          # the 19:00 run is still going
    (_Api(queued=1), "t", "skipped", "a nightly run is queued"),
    (_Api(fail={"GET"}), "t", "started", "books behind"),                      # the run list unreadable: start it
    (_Api(dispatch=422), "t", "failed", "HTTP 422"),
    (_Api(fail={"POST"}), "t", "failed", "the dispatch failed: OSError"),
    (_Api(), "", "failed", "no GITHUB_TOKEN"),
])
def test_the_rescue_leaves_a_running_night_alone_and_reports_a_failed_start(monkeypatch, api, token, outcome, needle):
    import tools.paper_heartbeat as hb

    monkeypatch.setattr(hb, "night_status", lambda n=None: ("books", "7 of 7 books behind 2026-10-29"))
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    got, why = hb.rescue(THU_1945, token=token, api=api)
    assert got == outcome and needle in why
    if outcome == "skipped":
        assert not any(c[0] == "POST" for c in api.calls)


@pytest.mark.parametrize("outcome,exit_code,alert_key", [
    (("skipped", "session finished"), 0, None),
    (("started", "7 of 7 books behind"), 0, "nightly_rescued"),
    (("failed", "the dispatch answered HTTP 422"), 1, "nightly_rescue_failed"),
])
def test_the_rescue_command_alerts_when_it_acts_and_fails_the_job_only_when_it_could_not(monkeypatch, outcome,
                                                                                         exit_code, alert_key):
    import tools.paper_heartbeat as hb
    from services.notifications import alerts

    sent = []
    monkeypatch.setattr(hb, "rescue", lambda: outcome)
    monkeypatch.setattr(alerts, "alert", lambda sev, key, title, lines=(), **k: sent.append(key) or True)
    monkeypatch.setattr("sys.argv", ["paper_heartbeat", "--rescue"])
    assert hb.main() == exit_code and sent == ([alert_key] if alert_key else [])


def test_the_heartbeat_workflow_runs_the_rescue_only_when_asked():
    """Read as text: PyYAML is not in the core install the tests run on in CI."""
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / ".github/workflows/paper-heartbeat.yml").read_text()
    assert re.search(r"\n      rescue:\n(?:\s+#.*\n)*\s+description: .*\n\s+required: false\n\s+type: boolean\n\s+default: false", text)
    assert re.search(r"\npermissions:\n  contents: read\n  actions: write", text)   # to read the nightly's runs, start one
    assert ("      - name: Check when the book last traded\n        if: ${{ !inputs.rescue }}\n"
            "        run: python -m tools.paper_heartbeat\n") in text
    assert ("      - name: Rescue - start tonight's run if it is needed\n        if: ${{ inputs.rescue }}\n"
            "        env:\n          GITHUB_TOKEN: ${{ github.token }}\n"
            "        run: python -m tools.paper_heartbeat --rescue") in text


@pytest.mark.parametrize("argv,env,severity,key,title,line", [
    (["123 (live book)"], {}, "CRITICAL", "session_failed:live book", "Centurion live book FAILED",
     "Open the failed run to see why: https://github.com/o/r/actions/runs/123"),
    (["123 (live book fam1)"], {}, "CRITICAL", "session_failed:live book fam1", "Centurion live book fam1 FAILED",
     "The paper books run in their own steps and email their own results."),
    (["123 (e4 book)"], {}, "WARNING", "session_failed:e4 book", "Centurion paper session FAILED (e4 book)",
     "Open the failed run to see why: https://github.com/o/r/actions/runs/123"),
    (["123"], {"CENTURION_LIVE_SKIPPED": "true"}, "CRITICAL", "session_failed:paper",
     "Centurion paper session FAILED, live book not run",
     "The live book did not run either: its step comes after the one that failed."),
    ([], {"GITHUB_RUN_ID": "77"}, "WARNING", "session_failed:paper", "Centurion paper session FAILED",
     "Open the failed run to see why: https://github.com/o/r/actions/runs/77"),
    (["https://example.org/run/9"], {}, "WARNING", "session_failed:paper", "Centurion paper session FAILED",
     "Open the failed run to see why: https://example.org/run/9"),
])
def test_a_failed_session_alerts_by_what_failed_and_never_masks_the_failure(monkeypatch, argv, env, severity, key,
                                                                              title, line):
    """25 Sep 2026: every run died before reaching the book and no mail went out.  A live failure is CRITICAL, a
    paper one a warning unless it also kept the live book from running; the tool itself always exits 0."""
    from services.notifications import alerts
    from tools import session_failed

    sent = []
    monkeypatch.setattr(alerts, "alert", lambda sev, k, t, lines, **kw: sent.append((sev, k, t, lines)) or False)
    monkeypatch.setattr("sys.argv", ["session_failed", *argv])
    for name in ("CENTURION_LIVE_SKIPPED", "GITHUB_RUN_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert session_failed.main() == 0                                     # even when the alert was not sent
    ((sev, k, t, lines),) = sent
    assert (sev, k, t) == (getattr(alerts, severity), key, title) and line in lines


# ── the week's operations (tools/ops_report.py, PL-16): incidents against the lessons that guard them ──

def _run(workflow, conclusion, created="2026-11-11T18:30:00Z", branch="main"):
    return {"workflow": workflow, "branch": branch, "event": "schedule", "conclusion": conclusion, "created": created,
            "url": f"https://github.com/o/r/actions/runs/{abs(hash(workflow + created)) % 1000}"}


def test_the_weeks_incidents_name_the_lesson_that_guards_each_and_flag_the_rest():
    from datetime import date

    from tools import ops_report as o

    runs = [_run("nse-paper-trading.yml", "failure"), _run("paper-heartbeat.yml", "failure", "2026-11-10T23:43:00Z"),
            _run("tests.yml", "failure"), _run("nse-paper-trading.yml", "failure", branch="feature/x"),
            _run("deploy.yml", "success"), _run("nse-paper-trading.yml", "cancelled")]
    books = {"deployed": {"alerts": {"heartbeat_stale": "2026-11-11", "session_failed:paper": "2026-11-12",
                                     "paper_g4_fail:deployed": "2026-11-12", "live_no_login:own": "2026-11-01"},
                          "sessions": [{"session_date": "2026-11-09", "notes": "REPLAYED 1 missed session(s), ..."},
                                       {"session_date": "2026-11-12", "notes": "CAUGHT UP 2 session(s) since ..."},
                                       {"session_date": "2026-11-02", "notes": "CAUGHT UP 1 session(s)"}]},
             "futures": {"alerts": {}, "sessions": [{"session_date": "2026-11-13",
                                                     "notes": "futures deferred (F&O bhavcopy not published yet)"}]}}
    found = o.incidents(runs, books, date(2026, 11, 9))
    kinds = sorted((i["type"], i["day"]) for i in found["incidents"])
    assert kinds == [("caught_up", "2026-11-12"), ("futures_deferred", "2026-11-13"), ("heartbeat_stale", "2026-11-11"),
                     ("replayed", "2026-11-09"), ("run_failed:nse-paper-trading.yml", "2026-11-12"),   # 18:30 UTC: IST next day
                     ("run_failed:paper-heartbeat.yml", "2026-11-11"), ("session_failed", "2026-11-12")]
    assert [r["type"] for r in found["risk_events"]] == ["paper_g4_fail"]        # a signal, not a fault
    out = o.summarise(found, [], {})
    assert out["head"] == "Operations, week from 2026-11-09: 2 item(s) need action; 7 incident(s); 1 risk event(s), in the books' reports"
    assert out["lines"] == [
        "a nse-paper-trading.yml run failed: 1x (2026-11-12; nse-paper-trading.yml): NO LESSON: decide whether it needs a guard",
        "a nightly session failed: 1x (2026-11-12; deployed): NO LESSON: decide whether it needs a guard"]
    assert out["info"] == ["guarded, no action: sessions caught up after a missed night 1x (L-NEO6); the futures leg was "
                           "deferred 1x (L-FL1); heartbeat: a paper book did not trade or could not be read 1x (L-HB2); "
                           "missed sessions replayed 1x (L-NEO6); a paper-heartbeat.yml run failed 1x (L-HB2)"]
    assert "<li style='margin-bottom:4px;'>a nse-paper-trading.yml run failed" in out["html"]


def test_a_quiet_week_is_one_line_and_an_unreadable_source_is_named_never_raised(monkeypatch, tmp_path):
    from datetime import date, datetime

    from tools import ops_report as o

    quiet = o.summarise(o.incidents([], {}, date(2026, 11, 9)), [{"text": "lessons: 42 of 50", "action": False}], {})
    assert quiet["head"] == "Operations, week from 2026-11-09: no incidents; nothing in the loop needs action"
    assert quiet["lines"] == [] and quiet["info"] == [] and "<ul" not in quiet["html"]
    guarded = o.summarise(o.incidents([], {"b": {"alerts": {"heartbeat_stale": "2026-11-11"}}}, date(2026, 11, 9)), [], {})
    assert guarded["head"] == "Operations, week from 2026-11-09: 1 incident(s), all guarded; nothing needs action"

    def down(*args, **kwargs):
        raise ConnectionError("no route")

    monkeypatch.setattr(o, "github_runs", down)
    monkeypatch.setattr(o, "neon_books", down)
    monkeypatch.setattr(o, "loop_health", lambda root, today: [{"text": "x", "action": False}])
    out = o.block(now=datetime(2026, 11, 16, 9, 0, tzinfo=o.IST))
    assert out["lines"] == ["GitHub's run history could not be read (ConnectionError): its incidents are not in this list",
                            "Neon could not be read (ConnectionError): its incidents are not in this list"]
    offline = o.block(now=datetime(2026, 11, 16, 9, 0, tzinfo=o.IST), offline=True)
    assert offline["head"].startswith("Operations (records only; GitHub and Neon not read), week from 2026-11-09")
    monkeypatch.setattr(o, "loop_health", lambda root, today: 1 / 0)
    assert "loop health could not be computed (ZeroDivisionError" in o.block(offline=True)["lines"][0]


def test_the_run_history_is_read_page_by_page_with_the_token_when_there_is_one():
    import json
    from datetime import date

    from tools import ops_report as o

    asked = []

    class Reply:
        def __init__(self, runs):
            self.body = json.dumps({"workflow_runs": runs}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self.body

    run = {"path": ".github/workflows/nse-paper-trading.yml", "head_branch": "main", "event": "schedule",
           "conclusion": "failure", "created_at": "2026-11-12T14:00:00Z", "html_url": "u"}

    def opener(req, timeout):
        asked.append((req.full_url, req.headers.get("Authorization")))
        return Reply([run] * (100 if len(asked) == 1 else 3))

    runs = o.github_runs(date(2026, 11, 9), token="t0k", repo="o/r", opener=opener)
    assert len(runs) == 103 and runs[0] == {"workflow": "nse-paper-trading.yml", "branch": "main", "event": "schedule",
                                            "conclusion": "failure", "created": "2026-11-12T14:00:00Z", "url": "u"}
    import re

    assert [re.search(r"[?&]page=(\d+)", u).group(1) for u, _ in asked] == ["1", "2"] and asked[0][1] == "Bearer t0k"
    assert "created=%3E%3D2026-11-09" in asked[0][0]
    asked.clear()
    o.github_runs(date(2026, 11, 9), repo="o/r", opener=opener)
    assert asked[0][1] is None                                                   # a public repository: no token needed


def test_the_saturday_job_may_read_its_run_history_and_hands_the_report_a_token():
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / ".github/workflows/nse-paper-trading.yml").read_text()
    job = text.split("\n  paper-trade:\n", 1)[1].split("\n  engine-window:\n", 1)[0]
    assert "permissions:" in job and "actions: read" in job and "contents: read" in job
    step = job.split("- name: Paper books - one Saturday email", 1)[1]
    assert "GITHUB_TOKEN: ${{ github.token }}" in step and "continue-on-error: true" in step


# ── the weekly backup of the books (tools/export_books.py, JR2): every paper table copied, no secret kept ──
# Characterisation tests (RF0 T1, 18 Nov 2026): they pin what the export does today, before it is refactored.

def _neon_stand_in(tmp_path, monkeypatch):
    """A real SQLAlchemy engine shaped like Neon: each attached SQLite file is a schema."""
    from types import SimpleNamespace

    from sqlalchemy import create_engine, event, text

    import database.connection as dbc

    files = {name: tmp_path / f"{name}.db" for name in ("public", "live", "e4")}
    engine = create_engine(f"sqlite:///{tmp_path / 'main.db'}")

    @event.listens_for(engine, "connect")
    def _attach(conn, _):
        for name, path in files.items():
            conn.execute(f"ATTACH DATABASE '{path}' AS {name}")

    with engine.begin() as conn:
        conn.execute(text('CREATE TABLE "public".paper_fills (symbol TEXT, qty INTEGER)'))
        conn.execute(text("""INSERT INTO "public".paper_fills VALUES ('INFY', 10), ('TCS', 5)"""))
        conn.execute(text('CREATE TABLE "public".paper_cloud_state (key TEXT, value TEXT)'))
        for key in ("futures_ledger", "last_session", "kite_access_token", "client_SECRET", "password_hash",
                    "api_key", "kite_accounts"):
            conn.execute(text('INSERT INTO "public".paper_cloud_state VALUES (:k, :v)'), {"k": key, "v": "x"})
        conn.execute(text('CREATE TABLE "public".users (email TEXT)'))          # not a paper table
        conn.execute(text('CREATE TABLE "live".paper_cloud_state (key TEXT, value TEXT)'))
        conn.execute(text("""INSERT INTO "live".paper_cloud_state VALUES ('kite_accounts', '{}'), ('mode', 'dry_run')"""))
        conn.execute(text('CREATE TABLE "e4".other (x INTEGER)'))
    monkeypatch.setattr(dbc, "get_db_manager", lambda: SimpleNamespace(engine=engine))


def test_the_book_export_copies_every_paper_table_and_drops_secrets_and_accounts(tmp_path, monkeypatch):
    import json

    from tools import export_books

    _neon_stand_in(tmp_path, monkeypatch)
    monkeypatch.setattr(export_books, "schemas", lambda: {"deployed": "public", "live": "live", "e4": "e4",
                                                          "us_advisory": "us_advisory"})
    out = tmp_path / "exports"
    manifest = export_books.export(out)

    assert manifest["books"] == {
        "deployed": {"schema": "public", "tables": {"paper_fills": 2, "paper_cloud_state": 2}},
        "live": {"schema": "live", "tables": {"paper_cloud_state": 1}},
        "e4": {"schema": "e4", "tables": {}},
        "us_advisory": {"schema": "us_advisory", "tables": {}, "note": "no such schema yet"}}
    state = pd.read_csv(out / "deployed" / "paper_cloud_state.csv.gz")
    assert sorted(state["key"]) == ["futures_ledger", "last_session"]                    # no token, secret, account
    assert list(pd.read_csv(out / "live" / "paper_cloud_state.csv.gz")["key"]) == ["mode"]
    assert sorted(p.name for p in (out / "deployed").iterdir()) == ["paper_cloud_state.csv.gz", "paper_fills.csv.gz"]
    assert not (out / "us_advisory").exists() and not any((out / "e4").iterdir())
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert datetime.fromisoformat(manifest["exported_at"]).utcoffset() == timedelta(0)


def test_the_book_export_lists_every_book_and_its_schema(monkeypatch):
    from types import SimpleNamespace

    import nse_engine.books as books
    from tools import export_books

    monkeypatch.setattr(books, "discover_books", lambda: [SimpleNamespace(name="deployed", schema=None),
                                                          SimpleNamespace(name="e4", schema="e4"),
                                                          SimpleNamespace(name="live", schema="live_cfg")])
    assert export_books.schemas() == {"deployed": "public", "e4": "e4", "live": "live_cfg",   # a config book wins
                                      "us_advisory": "us_advisory", "etf_depth": "etf_depth",
                                      "option_chain": "option_chain"}


def test_the_book_export_needs_the_database_and_writes_under_the_repository(monkeypatch, capsys):
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from tools import export_books

    monkeypatch.setitem(sys.modules, "dotenv", SimpleNamespace(load_dotenv=lambda: None))   # never the real .env
    monkeypatch.delenv("CENTURION_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert export_books.main([]) == 2 and "CENTURION_DATABASE_URL is not set" in capsys.readouterr().err

    seen = []
    monkeypatch.setenv("DATABASE_URL", "postgresql://stand-in")
    monkeypatch.setattr(export_books, "export", lambda out: seen.append(out) or {"books": {}})
    assert export_books.main([]) == 0 and '"books": {}' in capsys.readouterr().out
    root = Path(__file__).resolve().parent.parent
    default = export_books.OUT if export_books.OUT.is_absolute() else root / export_books.OUT  # run from the root
    assert seen == [Path(str(export_books.OUT))] and default == root / "data" / "nse_engine" / "book_exports"


# ── the off-machine backup (cloud/backup.py): which files go to which private dataset, and what is left out ──
# Characterisation tests (RF0 CL1, 20 Nov 2026), pinning today's layout before any refactor.

def _backup_tree(tmp_path, monkeypatch):
    from cloud import backup

    data = tmp_path / "data" / "nse_engine"
    for d in ("runs/20261102T101010_a", "runs/20261110T090000_b", "runs/not_a_run", "archive/equity/2025",
              "archive/fo/2026", "archive/filings/docs/2025", "archive/filings/lists/ann/2026", "archive/manifest",
              "archive/reference", "store", "mcx_store", "runs_options", "scorecard", "book_exports/deployed",
              "kaggle_out", "some_task"):
        (data / d).mkdir(parents=True, exist_ok=True)
    for f, text in {"runs/20261102T101010_a/metrics.json": "{}", "runs/20261102T101010_a/.hidden": "x",
                    "runs/20261102T101010_a/run.pid": "1", "runs/runtime_index.json": "{}",
                    "archive/equity/2025/a.csv": "1", "store/prices.parquet": "123", "mcx_store/m.parquet": "1",
                    "wf_core.json": "{}", "x_results.csv": "1", "holdout.lock": "", "refresh_status.json": "{}",
                    "notes.txt": "not backed up", "kaggle_out/out.json": "{}", "some_task/run.sh": "#!/bin/sh",
                    "backup_state.json": "{}"}.items():
        (data / f).write_text(text)
    memory = tmp_path / "memory"
    memory.mkdir()
    books = tmp_path / "ingest_docs"
    books.mkdir()
    (books / "a.pdf").write_text("%PDF book")
    monkeypatch.setattr(backup, "BOOKS", books)
    monkeypatch.setattr(backup, "machine_files", lambda: {})
    monkeypatch.setattr(backup, "memory_dir", lambda root=None: memory)
    monkeypatch.setattr(backup, "STATE_FILE", data / "backup_state.json")
    return backup, data


def test_the_backup_puts_each_kind_of_file_in_its_own_dataset(tmp_path, monkeypatch):
    backup, data = _backup_tree(tmp_path, monkeypatch)
    out = {slug: [arc for _, arc in items] for slug, items in backup.pieces(data).items()}
    assert out["centurion-backup-runs-2026w45"] == ["runs/20261102T101010_a"]          # one ISO week each
    assert out["centurion-backup-runs-2026w46"] == ["runs/20261110T090000_b"]
    assert out["centurion-backup-archive-2025"] == ["archive/equity/2025", "archive/filings/docs/2025"]
    assert out["centurion-backup-archive-2026"] == ["archive/fo/2026", "archive/filings/lists/ann/2026"]
    assert out["centurion-backup-store"] == ["store"] and out["centurion-backup-mcx-store"] == ["mcx_store"]
    assert out["centurion-backup-books"] == ["machine/rag_books"]                   # CPY1: off git, so backed up
    assert out["centurion-backup-state"] == [
        "runs_options", "wf_core.json", "x_results.csv", "refresh_status.json", "holdout.lock",
        "runs/runtime_index.json", "scorecard", "book_exports", "archive/reference", "archive/manifest",
        "tasks/some_task/run.sh", "machine/claude_memory", "backup_state.json"]
    everything = " ".join(arc for arcs in out.values() for arc in arcs)
    assert "kaggle_out" not in everything and "notes.txt" not in everything and "not_a_run" not in everything


def test_the_backup_skips_hidden_and_live_task_files_and_uploads_only_what_changed(tmp_path, monkeypatch):
    backup, data = _backup_tree(tmp_path, monkeypatch)
    real_pieces = backup.pieces
    monkeypatch.setattr(backup, "pieces", lambda: real_pieces(data))
    run = data / "runs" / "20261102T101010_a"
    assert [arc for _, arc in backup._files([(run, "runs/r")])] == ["runs/r/metrics.json"]   # no .hidden, no run.pid
    todo = backup.plan()
    assert set(todo) == {"centurion-backup-runs-2026w45", "centurion-backup-archive-2025",   # nothing pushed yet:
                         "centurion-backup-store", "centurion-backup-mcx-store",            # every piece with files;
                         "centurion-backup-books", "centurion-backup-state"}                # empty ones wait
    backup.STATE_FILE.write_text(__import__("json").dumps({s: {"fingerprint": fp} for s, fp in todo.items()}))
    assert set(backup.plan()) == {"centurion-backup-state"}                         # unchanged: the state only
    (data / "store" / "prices.parquet").write_text("1234")                           # a size change
    assert set(backup.plan()) == {"centurion-backup-state", "centurion-backup-store"}
    assert set(backup.plan(push_all=True)) == set(todo)


def test_the_books_come_back_beside_the_rag_engine_not_into_data(tmp_path, monkeypatch):
    """CPY1: the books left git, so a new laptop gets them only from the backup, back in rag_pipeline/ingest_docs."""
    import shutil

    backup, data = _backup_tree(tmp_path, monkeypatch)
    monkeypatch.setattr(backup, "STAGE", tmp_path / "stage")
    stage = backup._stage("centurion-backup-books", backup.pieces(data)["centurion-backup-books"])
    shutil.rmtree(backup.BOOKS)                                                      # a new laptop: no books yet
    monkeypatch.setattr(backup, "backup_refs", lambda: ["me/centurion-backup-books"])
    monkeypatch.setattr(backup, "_download", lambda ref, into: shutil.copytree(stage, into, dirs_exist_ok=True))
    dest = tmp_path / "restored"
    assert backup.restore(dest) == {"me/centurion-backup-books": "restored"}
    assert (backup.BOOKS / "a.pdf").read_text() == "%PDF book" and not (dest / "machine" / "rag_books").exists()


# ── the Space's scheduler (scheduler.py): the GitHub dispatches and the newsletter, at their times ──
# Characterisation test (RF0 I1, 20 Nov 2026).

@pytest.mark.parametrize("secrets,expected", [
    ({"CENTURION_GH_DISPATCH_TOKEN": "t", "CENTURION_USER_DATA_KEY": "k"}, {
        "nse_engine_dispatch": ("_dispatch_nse_paper_workflow", 19, 0, "mon-fri", 3600),
        "nse_engine_dispatch_retry": ("_dispatch_nse_paper_workflow", 20, 30, "mon-fri", 3600),
        "kite_login_reminder": ("_dispatch_kite_login_reminder", 9, 0, "mon-fri", 1800),
        "kite_login_reminder_evening": ("_dispatch_kite_login_reminder", 17, 30, "mon-fri", 1800),
        "option_chain_1100": ("_dispatch_option_chain", 11, 0, "mon-fri", 1800),
        "option_chain_1330": ("_dispatch_option_chain", 13, 30, "mon-fri", 1800),
        "option_chain_1500": ("_dispatch_option_chain", 15, 0, "mon-fri", 1800),
        "option_chain_1515": ("_dispatch_option_chain", 15, 15, "mon-fri", 1800),
        "newsletter": ("_send_newsletter", 10, 0, "sat", 3600),
        "newsletter_retry": ("_send_newsletter", 13, 0, "sat", 3600)}),
    ({}, {}),
])
def test_the_space_scheduler_registers_its_jobs_at_their_ist_times(monkeypatch, secrets, expected):
    pytest.importorskip("apscheduler")
    import apscheduler.schedulers.blocking as blocking
    import apscheduler.triggers.cron as cron

    import scheduler

    jobs, started = {}, []

    class Scheduler:
        def __init__(self, timezone):
            assert timezone == "Asia/Kolkata"

        def add_job(self, func, trigger, id, name, misfire_grace_time):
            jobs[id] = (func.__name__, trigger["hour"], trigger["minute"], trigger["day_of_week"], misfire_grace_time)
            assert trigger["timezone"] == "Asia/Kolkata"

        def start(self):
            started.append(True)

    monkeypatch.setattr(blocking, "BlockingScheduler", Scheduler)
    monkeypatch.setattr(cron, "CronTrigger", lambda **kw: kw)
    monkeypatch.setattr(scheduler, "_init_cache_db", lambda: None)
    for name in ("CENTURION_GH_DISPATCH_TOKEN", "CENTURION_USER_DATA_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    scheduler.start_scheduler()
    assert jobs == expected and started == [True]


@pytest.mark.lesson("L-CHAIN-CRON", pattern="F2", date="2026-11-30", source="OX1",
                    summary="The option-chain recorder relied on GitHub's crons alone, and none of its four fired on "
                            "its first day; a timed job is dispatched by the Space's scheduler, the crons a backup")
def test_the_space_starts_the_option_chain_snapshot_at_the_workflows_own_times():
    """OX1 (30 Nov 2026): GitHub started none of the snapshot's four crons on its first day, so the Space dispatches it
    on time; its times stay those of the workflow's crons (UTC there), which remain the backup."""
    import re
    from pathlib import Path

    import scheduler

    text = (Path(__file__).resolve().parent.parent / ".github/workflows/option-chain.yml").read_text()
    utc = [(int(h), int(m)) for m, h in re.findall(r'- cron: "(\d+) (\d+) \* \* 1-5"', text)]
    ist = sorted(divmod(h * 60 + m + 330, 60) for h, m in utc)                    # IST is UTC + 5:30
    assert len(utc) == 4 and ist == sorted(scheduler.OPTION_CHAIN_TIMES)


@pytest.mark.parametrize("job,workflow,record", [
    ("_dispatch_option_chain", "option-chain.yml", "option_chain_dispatch"),
    ("_dispatch_kite_login_reminder", "kite-login-reminder.yml", "kite_login_reminder_dispatch"),
])
def test_a_quiet_dispatch_starts_its_workflow_and_records_a_failure_without_raising(monkeypatch, tmp_path, job,
                                                                                     workflow, record):
    import io
    import urllib.error

    import scheduler

    monkeypatch.setattr("scheduling.cache._DB_PATH", tmp_path / "cache.sqlite3")   # the job log: never the real one
    sent, saved = [], []
    answer = [204]

    def dispatch(wf, inputs, token):
        sent.append((wf, inputs, token))
        if isinstance(answer[0], Exception):
            raise answer[0]
        return answer[0]

    monkeypatch.setattr(scheduler, "_github_dispatch", dispatch)
    monkeypatch.setattr(scheduler, "_save_run",
                        lambda job_id, rec: saved.append((job_id, rec["status"], rec.get("http"))))
    monkeypatch.delenv("CENTURION_GH_DISPATCH_TOKEN", raising=False)
    getattr(scheduler, job)()
    assert sent == [] and saved == []                                               # no secret: the Space stays quiet
    monkeypatch.setenv("CENTURION_GH_DISPATCH_TOKEN", "t")
    for answer[0], expected in ((204, ("success", 204)), (500, ("error", 500)),
                                (urllib.error.HTTPError("u", 403, "no", {}, io.BytesIO(b"not accessible")),
                                 ("error", 403)),
                                (OSError("network down"), ("error", None))):
        getattr(scheduler, job)()
        assert sent[-1] == (workflow, {}, "t") and saved[-1] == (record, *expected)
    assert len(sent) == len(saved) == 4


@pytest.mark.lesson("L-SPACE-SLEEP", pattern="F2", date="2026-11-23", source="KLR1",
                    summary="The 09:00 IST Kite login reminder was never dispatched: the free Space, whose in-process "
                            "scheduler holds the job, sleeps after 48 h without a visit, and GitHub's crons run hours late")
def test_the_space_is_visited_every_six_hours_every_day_and_a_failed_visit_never_fails_the_run():
    """KLR1: every job the Space's scheduler holds (the 09:00 and 17:30 reminder dispatches, the 19:00 nightly and its
    retry, the option-chain snapshots, the newsletter) is skipped while the Space sleeps.  A visit every 6 hours,
    weekends included, keeps it awake even when GitHub starts the run hours late; a failed visit is logged, never a
    failed run (PF1: no new alerts)."""
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / ".github/workflows/space-keepalive.yml").read_text()
    assert '- cron: "17 */6 * * *"' in text                         # every 6 hours, every day of the week
    run = text.split("run: |", 1)[1]
    assert "https://srees16-centurion-core.hf.space/health" in run
    assert "exit 1" not in run and run.rstrip().endswith("exit 0")
