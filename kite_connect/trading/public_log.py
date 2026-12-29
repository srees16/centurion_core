"""Counts only in the public Actions logs (the owner's call, 26 Oct 2026).

This repository is public, and so are its GitHub Actions logs.  A log line holding book detail (symbols,
quantities, prices, amounts) is logged with ``extra=book_detail(public)``: on Actions the root handlers print
``public``, its counts, instead (nothing when it is empty), as the live session prints counts only.  Run locally,
every line prints in full.  The detail is in the emails and Neon.

    logger.info("PAPER BUY %s x %d", sym, qty, extra=book_detail())                  # dropped on Actions
    logger.info("Daily snapshot: equity=%.0f open=%d", eq, n, extra=book_detail(f"Daily snapshot: open={n}"))

No email address prints on Actions either (LOG1, 29 Dec 2026): the root handlers' filter masks any address in any
line, and the notification loggers mask theirs at the source (``mask_addresses_on_actions``, run when
``services.notifications`` loads), because not every run that sends email installs the handlers' filter.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable
from typing import Dict

ADDRESS_MASK = "<address>"
_ADDRESS = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
NOTIFICATION_LOGGERS = ("services.notifications.manager", "services.notifications.alerts")   # they name recipients


def _on_actions() -> bool:
    return os.getenv("GITHUB_ACTIONS") == "true"


def book_detail(public: str = "") -> Dict[str, str]:
    """``extra=`` for a log line holding book detail: ``public`` is what Actions prints instead ('' drops it)."""
    return {"public_log": public}


def mask_addresses(text: str) -> str:
    """``text`` with every email address replaced by ``ADDRESS_MASK``."""
    return _ADDRESS.sub(ADDRESS_MASK, text)


def _mask_record(record: logging.LogRecord) -> None:
    """Masks the email addresses in a record's message and traceback, in place; a record with none is untouched."""
    try:
        message = record.getMessage()
    except Exception:  # noqa: BLE001 - a malformed call: the handler reports it, as logging does
        return
    if _ADDRESS.search(message):
        record.msg, record.args = mask_addresses(message), ()
    if record.exc_info or record.exc_text:
        text = record.exc_text or logging.Formatter().formatException(record.exc_info)
        if _ADDRESS.search(text):
            record.exc_text = mask_addresses(text)


class PublicLogFilter(logging.Filter):
    """Prints a ``book_detail`` line as its counts, or drops it; masks email addresses in every line."""

    def filter(self, record: logging.LogRecord) -> bool:
        public = getattr(record, "public_log", None)
        if public is None:
            _mask_record(record)
            return True
        if not public:
            return False
        record.msg, record.args = mask_addresses(public), ()
        return True


class AddressMaskFilter(logging.Filter):
    """Masks the email addresses in one logger's own lines, whichever handlers print them."""

    def filter(self, record: logging.LogRecord) -> bool:
        _mask_record(record)
        return True


def install_public_log_filter() -> bool:
    """On Actions, the root handlers print ``book_detail`` lines as counts; True when installed."""
    if not _on_actions():
        return False
    for handler in logging.getLogger().handlers:
        handler.addFilter(PublicLogFilter())
    return True


def mask_addresses_on_actions(names: Iterable[str] = NOTIFICATION_LOGGERS) -> bool:
    """On Actions, the named loggers' lines print no email address; True when on.  Safe to call again."""
    if not _on_actions():
        return False
    for name in names:
        log = logging.getLogger(name)
        if not any(isinstance(f, AddressMaskFilter) for f in log.filters):
            log.addFilter(AddressMaskFilter())
    return True
