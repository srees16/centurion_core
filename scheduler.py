"""
Background scheduler for the HF Space (``deployment/start.sh``).

Its live jobs dispatch GitHub Actions on time: the nightly paper/live
workflow (19:00 IST, retry 20:30), the Kite login reminder (09:00 and
17:30 IST) and the NIFTY option-chain snapshot (11:00, 13:30, 15:00 and
15:15 IST).  It also sends the weekly newsletter to the signed-up users who
chose it (Saturday 10:00 IST, retry 13:00; ``api.newsletter``, tracker NL1),
here because the users' data key lives on the Space.  The legacy pipeline jobs are removed (tracker H1/H3,
docs/scheduler_audit.md); the strategy-maintenance and options/futures job
functions are kept, unregistered, for later use.  The cache, the job log, the
walk-forward audit and those job functions live in ``scheduling/`` (tracker H4).

Usage::

    # Activate virtualenv first, then:
    python scheduler.py

    # Or, detached (PowerShell):
    # Start-Process python -ArgumentList "scheduler.py" -WindowStyle Hidden

Requires: ``pip install apscheduler``

The SQLite cache and job log here are also read by the REST API, which runs
the walk-forward audit on demand.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from scheduling.cache import (_IST, _init_cache_db, _save_run, _tracked_job, get_cached_verdict, get_job_log,
                              get_latest_run)
from scheduling.walk_forward import run_walk_forward_audit

# Other code imports these from here: api/routers (health, pipeline, v1/verdict) and tests.
__all__ = ["start_scheduler", "get_cached_verdict", "get_job_log", "get_latest_run", "run_walk_forward_audit"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
)
logger = logging.getLogger("centurion.scheduler")

# ── Ensure project root is on sys.path ─────────────────────────
_ROOT = str(Path(__file__).parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# ═══════════════════════════════════════════════════════════════
# GitHub Actions dispatch (the scheduler's live jobs)
# ═══════════════════════════════════════════════════════════════

def _github_dispatch(workflow: str, inputs: dict, token: str) -> int:
    """Start a GitHub Actions workflow by ``workflow_dispatch``; returns the HTTP status (204 = started)."""
    import urllib.request

    repo = os.environ.get("CENTURION_GH_REPO", "srees16/centurion_core")
    url = f"https://api.github.com/repos/{repo}/actions/workflows/{workflow}/dispatches"
    body = json.dumps({"ref": os.environ.get("CENTURION_GH_REF", "main"), "inputs": inputs}).encode()
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
    })
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status


def _dispatch_quietly(job_id: str, workflow: str, label: str) -> None:
    """Start a workflow that decides for itself whether there is anything to do.  The outcome goes to the log and the
    job's run record; a failure is never raised (the workflow's own GitHub crons are its backup)."""
    import urllib.error

    token = os.environ.get("CENTURION_GH_DISPATCH_TOKEN", "")
    if not token:
        return
    try:
        http = _github_dispatch(workflow, {}, token)
        logger.info("%s dispatch: HTTP %s", label, http)
        _save_run(job_id, {"status": "success" if http == 204 else "error", "http": http})
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:200].decode("utf-8", "replace")
        logger.error("%s dispatch failed: HTTP %s %s", label, exc.code, detail)
        _save_run(job_id, {"status": "error", "http": exc.code, "detail": detail})
    except Exception as exc:                              # noqa: BLE001 - never kill the scheduler
        logger.error("%s dispatch failed: %s", label, exc)
        _save_run(job_id, {"status": "error", "detail": str(exc)})


@_tracked_job("kite_login_reminder_dispatch", "Kite Login Reminder Dispatch")
def _dispatch_kite_login_reminder():
    """Start the Kite login reminder workflow at 09:00 / 17:30 IST, on time (U23).

    GitHub's cron delivered it 5-7 hours late (29-30 Sep 2026: 15:30 and 23:15
    IST), after the 19:00 session.  The workflow decides whether to email: live
    mode on, an NSE trading day, and no token for today yet.
    """
    _dispatch_quietly("kite_login_reminder_dispatch", "kite-login-reminder.yml", "Kite login reminder")


# The NIFTY option-chain snapshot's times (IST), the same as option-chain.yml's crons.
OPTION_CHAIN_TIMES = ((11, 0), (13, 30), (15, 0), (15, 15))


@_tracked_job("option_chain_dispatch", "Option Chain Dispatch")
def _dispatch_option_chain():
    """Start the NIFTY option-chain snapshot (tracker OX1, plan 5cg) at 11:00, 13:30, 15:00 and 15:15 IST, on time.

    GitHub's crons started none of the four on 30 Nov 2026, the recorder's first
    day.  The workflow skips outside 09:20-15:28 IST, on NSE holidays and
    without today's Kite login.
    """
    _dispatch_quietly("option_chain_dispatch", "option-chain.yml", "Option-chain snapshot")


@_tracked_job("nse_engine_dispatch", "NSE Engine Dispatch")
def _dispatch_nse_paper_workflow():
    """Start the GitHub Actions paper session at 19:00 IST, on time.

    GitHub's own cron delivers 1-4 hours late and sometimes not at all (18 Sep
    2026: no scheduled run arrived, and the session had to be started by hand),
    so the punctual trigger lives here, where APScheduler fires to the minute.
    The Actions crons stay as backups.

    Needs ``CENTURION_GH_DISPATCH_TOKEN`` (a fine-grained token with Actions:
    read and write on the repository). Without it the job does nothing, so a
    Space without the secret is simply quiet.
    """
    import urllib.error

    def report(status: str, detail: str = "") -> None:
        """Leave a breadcrumb in Neon: the Space's own logs are not reachable
        from outside, so without this a silent day cannot be told apart from a
        day the Space never tried.  A failed dispatch also warns the owner
        (tracker AL2)."""
        try:
            from database.paper_cloud import get_paper_cloud
            cloud = get_paper_cloud()
            if cloud:
                cloud.sync_state({"nse_dispatch_at": datetime.now(timezone.utc).isoformat(),
                                  "nse_dispatch_status": status,
                                  "nse_dispatch_detail": str(detail)[:200]})
        except Exception as exc:                          # noqa: BLE001 - reporting only
            logger.debug("dispatch breadcrumb failed: %s", exc)
        if status not in ("dispatched", "no_token"):
            from services.notifications.alerts import WARNING, alert

            alert(WARNING, "nse_dispatch_failed", "Centurion: the HF Space could not start the nightly job",
                  [f"{status}: {str(detail)[:200]}", "GitHub's own crons (20:05, 21:05, 22:05 IST) are the backup; "
                   "the healthchecks.io switch emails you if no run finishes by 23:00 IST."])

    token = os.environ.get("CENTURION_GH_DISPATCH_TOKEN", "")
    if not token:
        logger.debug("NSE paper dispatch: no CENTURION_GH_DISPATCH_TOKEN, skipping")
        report("no_token")
        return
    # The retry at 20:30 IST does nothing when the 19:00 attempt already worked.
    try:
        from database.paper_cloud import get_paper_cloud
        cloud = get_paper_cloud()
        done = str((cloud.read_state() or {}).get("engine_last_session") or "") if cloud else ""
    except Exception:                                     # noqa: BLE001 - attempt anyway
        done = ""
    today_ist = datetime.now(_IST).date().isoformat()
    reason = "hf scheduler 19:00 IST"
    if done and done >= today_ist:
        # FL1 (14 Nov 2026): the share books are done, but on a night NSE's F&O file came after 19:00 a levered
        # book's futures leg is still waiting.  The retry then starts the run again (it only does what is left),
        # so the leg is marked the same evening instead of depending on GitHub's crons, which arrive hours late.
        try:
            from tools.paper_heartbeat import futures_behind_tonight
            late = futures_behind_tonight()
        except Exception as exc:                          # noqa: BLE001 - unknown: leave it to the backup crons
            logger.warning("NSE paper dispatch: futures legs unreadable (%s)", exc)
            late = 0
        if not late:
            logger.info("NSE paper dispatch: session %s already processed, skipping", done)
            return
        reason = f"hf scheduler retry: {late} futures leg(s) not marked"
        logger.info("NSE paper dispatch: session %s processed but %s", done, reason)
    workflow = os.environ.get("CENTURION_GH_WORKFLOW", "nse-paper-trading.yml")
    try:
        http = _github_dispatch(workflow, {"reason": reason}, token)
        ok = http == 204
        logger.info("NSE paper dispatch: %s (HTTP %s)", "started" if ok else "unexpected status", http)
        _save_run("nse_engine_dispatch", {"status": "success" if ok else "error", "http": http})
        report("dispatched" if ok else "unexpected_status", f"HTTP {http}")
    except urllib.error.HTTPError as exc:                 # 401 token, 403 scope, 404 path, 422 body
        detail = exc.read()[:200].decode("utf-8", "replace")
        logger.error("NSE paper dispatch failed: HTTP %s %s", exc.code, detail)
        _save_run("nse_engine_dispatch", {"status": "error", "http": exc.code, "detail": detail})
        report(f"http_{exc.code}", detail)
    except Exception as exc:                              # noqa: BLE001 - never kill the scheduler
        logger.error("NSE paper dispatch failed: %s", exc)
        _save_run("nse_engine_dispatch", {"status": "error", "detail": str(exc)})
        report("error", str(exc))


# ═══════════════════════════════════════════════════════════════
# Scheduler setup
# ═══════════════════════════════════════════════════════════════

def _send_newsletter():
    """The weekly newsletter (tracker NL1): each opted-in user not yet sent this week; a failure waits for the
    retry, and never stops the scheduler."""
    try:
        from api import newsletter

        logger.info("Newsletter: %s", newsletter.send_week())
    except Exception as exc:                              # noqa: BLE001
        logger.exception("Newsletter not sent: %s", exc)


def start_scheduler():
    """Start the APScheduler background scheduler on the HF Space.

    GitHub Actions dispatches, behind ``CENTURION_GH_DISPATCH_TOKEN``: the
    nightly paper/live workflow at 19:00 IST (retry 20:30), the Kite login
    reminder at 09:00 and 17:30 IST, and the NIFTY option-chain snapshot at
    11:00, 13:30, 15:00 and 15:15 IST (OX1).  The weekly newsletter, behind
    ``CENTURION_USER_DATA_KEY``: Saturday 10:00 IST, retry 13:00 (NL1).  The
    trading runs in GitHub Actions; the legacy jobs, several of which logged
    in to Kite headlessly, are retired (tracker H1, docs/scheduler_audit.md).
    """
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
    except ImportError:
        logger.error("APScheduler not installed. Run: pip install apscheduler")
        return

    _init_cache_db()

    scheduler = BlockingScheduler(timezone="Asia/Kolkata")

    # ── NSE paper session: dispatch GitHub Actions at 19:00 IST, on time ──
    if os.environ.get("CENTURION_GH_DISPATCH_TOKEN"):
        scheduler.add_job(
            _dispatch_nse_paper_workflow,
            CronTrigger(hour=19, minute=0, day_of_week="mon-fri", timezone="Asia/Kolkata"),
            id="nse_engine_dispatch",
            name="NSE Engine Dispatch",
            misfire_grace_time=3600,          # a Space restart near 19:00 still fires
        )
        scheduler.add_job(
            _dispatch_nse_paper_workflow,
            CronTrigger(hour=20, minute=30, day_of_week="mon-fri", timezone="Asia/Kolkata"),
            id="nse_engine_dispatch_retry",
            name="NSE Engine Dispatch (retry)",
            misfire_grace_time=3600,
        )
        logger.info("  NSE paper start : 19:00 IST + retry 20:30 IST, Mon-Fri (GitHub Actions dispatch)")
        for _job_id, _hour, _minute in (("kite_login_reminder", 9, 0), ("kite_login_reminder_evening", 17, 30)):
            scheduler.add_job(
                _dispatch_kite_login_reminder,
                CronTrigger(hour=_hour, minute=_minute, day_of_week="mon-fri", timezone="Asia/Kolkata"),
                id=_job_id,
                name="Kite Login Reminder Dispatch",
                misfire_grace_time=1800,
            )
        logger.info("  Kite login mail : 09:00 + 17:30 IST, Mon-Fri (GitHub Actions dispatch)")
        for _hour, _minute in OPTION_CHAIN_TIMES:
            scheduler.add_job(
                _dispatch_option_chain,
                CronTrigger(hour=_hour, minute=_minute, day_of_week="mon-fri", timezone="Asia/Kolkata"),
                id=f"option_chain_{_hour:02d}{_minute:02d}",
                name="Option Chain Dispatch",
                misfire_grace_time=1800,      # the workflow itself skips a start after 15:28 IST
            )
        logger.info("  Option chain    : 11:00, 13:30, 15:00 + 15:15 IST, Mon-Fri (GitHub Actions dispatch)")
    else:
        logger.warning("CENTURION_GH_DISPATCH_TOKEN is not set: no GitHub Actions dispatch jobs")

    # ── The weekly newsletter (NL1): the users who chose it, Saturday 10:00 IST, retry 13:00 ──
    if os.environ.get("CENTURION_USER_DATA_KEY"):
        for _job_id, _hour in (("newsletter", 10), ("newsletter_retry", 13)):
            scheduler.add_job(
                _send_newsletter,
                CronTrigger(hour=_hour, minute=0, day_of_week="sat", timezone="Asia/Kolkata"),
                id=_job_id,
                name="Weekly newsletter",
                misfire_grace_time=3600,
            )
        logger.info("  Newsletter      : Sat 10:00 IST + retry 13:00 IST (signed-up users who chose it)")
    else:
        logger.warning("CENTURION_USER_DATA_KEY is not set: no weekly newsletter")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped")


# ═══════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    start_scheduler()
