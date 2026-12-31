"""
Notification system for popup alerts and email reports.
"""

import logging
import os
import smtplib
from datetime import datetime
from html import escape as html_escape
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List, Optional, Tuple

from config import Config
from kite_connect.trading.public_log import book_detail
from models import NewsItem

logger = logging.getLogger(__name__)

try:
    from plyer import notification
    PLYER_AVAILABLE = True
except ImportError:
    PLYER_AVAILABLE = False
    print("Warning: plyer not available. Notifications will be printed to console.")


def _smtp_settings() -> tuple:
    """(host, port, user, password) from the environment, whitespace removed.

    Gmail shows an App Password as four groups of four, and copying it brings
    real spaces or non-breaking ones (U+00A0). ``smtplib`` encodes credentials
    as ASCII, so a stray NBSP fails the login with "'ascii' codec can't encode
    character '\xa0'" - which looks nothing like a password problem. Google
    ignores the spaces, so strip every kind here.
    """
    def clean(value: str) -> str:
        return "".join(str(value or "").split())         # drops spaces, tabs, NBSP, newlines

    return (clean(os.getenv("CENTURION_EMAIL_HOST")) or "smtp.gmail.com",   # a set-but-empty secret: the default
            int(clean(os.getenv("CENTURION_EMAIL_PORT")) or 587),
            clean(os.getenv("CENTURION_EMAIL_USER", "")),
            clean(os.getenv("CENTURION_EMAIL_PASS", "")))


class NotificationManager:
    """Manages popup notifications for significant news."""
    
    def __init__(self):
        """Initialize the notification manager."""
        self.enabled = PLYER_AVAILABLE
    
    def send_notification(
        self, 
        title: str, 
        message: str, 
        duration: int = Config.NOTIFICATION_DURATION
    ):
        """
        Send a popup notification.
        
        Args:
            title: Notification title
            message: Notification message
            duration: Duration in seconds
        """
        if self.enabled:
            try:
                # Windows NOTIFYICONDATAW limits: title 64 chars, message 256 chars
                safe_title = title[:63] if len(title) > 63 else title
                safe_message = message[:255] if len(message) > 255 else message
                notification.notify(
                    title=safe_title,
                    message=safe_message,
                    app_name="Algo Trading Alert",
                    timeout=duration
                )
            except Exception as e:
                print(f"Error sending notification: {e}")
                self._console_notification(title, message)
        else:
            self._console_notification(title, message)
    
    def _console_notification(self, title: str, message: str):
        """Print notification to console as fallback."""
        print("\n" + "="*60)
        print(f"ALERT: {title}")
        print("-"*60)
        print(message)
        print("="*60 + "\n")
    
    def notify_high_sentiment_news(self, news_item: NewsItem):
        """
        Send notification for highly positive or negative news.
        
        Args:
            news_item: NewsItem with high sentiment confidence
        """
        if news_item.is_highly_positive():
            title = f" STRONG BUY SIGNAL: {news_item.ticker}"
            message = (
                f"Highly positive news detected!\n\n"
                f"Title: {news_item.title[:100]}...\n"
                f"Sentiment: {news_item.sentiment_confidence:.1%} confidence\n"
                f"Source: {news_item.source}\n"
                f"URL: {news_item.url}"
            )
            self.send_notification(title, message)
        
        elif news_item.is_highly_negative():
            title = f" STRONG SELL SIGNAL: {news_item.ticker}"
            message = (
                f"Highly negative news detected!\n\n"
                f"Title: {news_item.title[:100]}...\n"
                f"Sentiment: {news_item.sentiment_confidence:.1%} confidence\n"
                f"Source: {news_item.source}\n"
                f"URL: {news_item.url}"
            )
            self.send_notification(title, message)
    
    def notify_multiple_news(self, news_items: List[NewsItem]):
        """
        Send notifications for multiple high-sentiment news items.
        
        Args:
            news_items: List of NewsItem objects
        """
        high_sentiment_items = [
            item for item in news_items 
            if item.is_highly_positive() or item.is_highly_negative()
        ]
        
        if high_sentiment_items:
            print(f"\nFound {len(high_sentiment_items)} high-confidence news items.")
            for item in high_sentiment_items:
                self.notify_high_sentiment_news(item)
    
    def notify_trading_signal(self, signal):
        """
        Send notification for a trading signal.
        
        Args:
            signal: TradingSignal object
        """
        if signal.decision.value in ['STRONG_BUY', 'STRONG_SELL']:
            emoji = "" if signal.decision.value == 'STRONG_BUY' else ""
            title = f"{emoji} {signal.decision.value}: {signal.news_item.ticker}"
            message = (
                f"Decision: {signal.decision.value}\n"
                f"Score: {signal.decision_score:.2f}\n"
                f"News: {signal.news_item.title[:80]}...\n"
                f"Reasoning: {signal.reasoning[:150]}..."
            )
            self.send_notification(title, message)

    # ── Pipeline / Order event notifications ─────────────────────────

    def notify_pipeline_signals(self, buy_verdicts: list, sell_verdicts: list):
        """Notify when the screener/scorer pipeline finds actionable signals."""
        parts = []
        if buy_verdicts:
            syms = ", ".join(
                getattr(v, "ticker", str(v)).replace(".NS", "")
                for v in buy_verdicts[:5]
            )
            parts.append(f"{len(buy_verdicts)} BUY: {syms}")
        if sell_verdicts:
            syms = ", ".join(
                getattr(v, "ticker", str(v)).replace(".NS", "")
                for v in sell_verdicts[:5]
            )
            parts.append(f"{len(sell_verdicts)} SELL: {syms}")
        if parts:
            self.send_notification(
                "Centurion — Signals Detected",
                " | ".join(parts),
                duration=15,
            )

    def notify_order_placed(self, symbol: str, side: str, qty: int,
                            price: float, order_id: str):
        """Notify after a Kite order is successfully placed."""
        self.send_notification(
            f"{side} Order Placed: {symbol}",
            f"{side} {symbol} × {qty} @ ₹{price:.2f}\nOrder ID: {order_id}",
        )
        # Also send email
        self.email_order_confirmation(
            symbol=symbol, side=side, quantity=qty,
            entry_price=price, fill_price=price,
            order_id=str(order_id), status="PLACED",
        )

    def notify_order_failed(self, symbol: str, side: str, error: str):
        """Notify when an order fails."""
        self.send_notification(
            f"Order FAILED: {symbol}",
            f"{side} {symbol} — {error}",
        )
        self.email_order_confirmation(
            symbol=symbol, side=side, quantity=0,
            entry_price=0, fill_price=0,
            order_id="-", status="FAILED", error=error,
        )

    def notify_sl_tp_event(self, event_type: str, symbol: str,
                           exit_price: float = 0):
        """Notify on SL trigger, TP fill, or trailing SL update."""
        labels = {
            "SL_TRIGGERED": "Stop-Loss Hit",
            "TP_FILLED": "Target Reached",
            "TRAILING_SL_UPDATED": "Trailing SL Moved Up",
        }
        label = labels.get(event_type, event_type)
        msg = f"{label}: {symbol}"
        if exit_price > 0:
            msg += f" @ ₹{exit_price:.2f}"
        self.send_notification(f"Trade {label}", msg)

    def notify_session_expired(self):
        """Notify when Kite session has expired."""
        self.send_notification(
            "Kite Session Expired",
            "Re-authenticate to continue placing orders.",
            duration=30,
        )

    # ── Email helpers ────────────────────────────────────────────────

    def email_order_confirmation(
        self,
        symbol: str, side: str, quantity: int,
        entry_price: float, fill_price: float,
        order_id: str, status: str,
        exchange: str = "NSE", error: str = None,
        recipients: Optional[List[str]] = None,
    ) -> bool:
        """Send an HTML email with order details after placement.

        Uses the same SMTP credentials as ``send_wsb_email``.
        Defaults to s.srees@live.com if no recipients specified.
        """
        if recipients is None:
            recipients = ["s.srees@live.com"]

        smtp_host, smtp_port, smtp_user, smtp_pass = _smtp_settings()

        if not smtp_user or not smtp_pass:
            logger.debug("Email not configured — skipping order email")
            return False

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        side_color = "#15803d" if side == "BUY" else "#dc2626"
        status_color = "#15803d" if status in ("PLACED", "FILLED", "COMPLETE") else "#dc2626"
        error_row = ""
        if error:
            error_row = (
                f'<tr><td style="padding:8px 14px;border:1px solid #e5e7eb;color:#666;">'
                f'Error</td><td style="padding:8px 14px;border:1px solid #e5e7eb;color:#dc2626;">'
                f'{error}</td></tr>'
            )

        html = f"""\
<html><body style="font-family:Segoe UI,Arial,sans-serif;background:#f9fafb;padding:20px;">
<div style="max-width:520px;margin:0 auto;background:#fff;border-radius:10px;
            box-shadow:0 2px 8px rgba(0,0,0,0.08);overflow:hidden;">
  <div style="background:#1a1a2e;padding:16px 24px;">
    <h2 style="margin:0;color:#fff;font-size:18px;">
      Centurion &mdash; Order {status}
    </h2>
  </div>
  <div style="padding:20px 24px;">
    <table style="border-collapse:collapse;width:100%;font-size:14px;">
      <tr>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;color:#666;">Symbol</td>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;font-weight:bold;">
          {exchange}:{symbol}</td>
      </tr>
      <tr>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;color:#666;">Side</td>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;font-weight:bold;color:{side_color};">
          {side}</td>
      </tr>
      <tr>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;color:#666;">Quantity</td>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;">{quantity}</td>
      </tr>
      <tr>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;color:#666;">Entry Price</td>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;">
          &#8377; {entry_price:,.2f}</td>
      </tr>
      <tr>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;color:#666;">Fill Price</td>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;">
          &#8377; {fill_price:,.2f}</td>
      </tr>
      <tr>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;color:#666;">Order ID</td>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;font-family:monospace;">
          {order_id}</td>
      </tr>
      <tr>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;color:#666;">Status</td>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;font-weight:bold;color:{status_color};">
          {status}</td>
      </tr>
      <tr>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;color:#666;">Placed At</td>
        <td style="padding:8px 14px;border:1px solid #e5e7eb;">{now}</td>
      </tr>
      {error_row}
    </table>
  </div>
  <div style="padding:12px 24px;background:#f3f4f6;font-size:12px;color:#9ca3af;text-align:center;">
    &copy; 2026 Centurion Capital LLC &mdash; Automated Trading System
  </div>
</div>
</body></html>"""

        subject = f"{side} {symbol} x{quantity} @ ₹{fill_price:,.2f} — {status}"

        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = smtp_user
        msg["To"] = ", ".join(recipients)
        msg.attach(MIMEText(html, "html"))

        try:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
                server.starttls()
                server.login(smtp_user, smtp_pass)
                server.sendmail(smtp_user, recipients, msg.as_string())
            logger.info("Order email sent to %s for %s %s", ", ".join(recipients), side, symbol)
            return True
        except Exception as exc:
            logger.error("Failed to send order email: %s", exc)
            return False

    @staticmethod
    def send_wsb_email(
        news_items: List[NewsItem],
        tickers: List[str],
        recipients: Optional[List[str]] = None,
    ) -> bool:
        """
        Send an email summary of WallStreetBets mentions for the
        analysed tickers.

        Uses SMTP with credentials from environment variables:
            CENTURION_EMAIL_HOST   (default: smtp.gmail.com)
            CENTURION_EMAIL_PORT   (default: 587)
            CENTURION_EMAIL_USER   (sender address)
            CENTURION_EMAIL_PASS   (sender password / app-password)

        Args:
            news_items: List of all NewsItem objects from analysis
            tickers: Tickers that were analysed
            recipients: Override list; defaults to ["s.srees@live.com"]

        Returns:
            True on success, False on failure or missing config
        """
        if recipients is None:
            recipients = ["s.srees@live.com"]

        smtp_host, smtp_port, smtp_user, smtp_pass = _smtp_settings()

        if not smtp_user or not smtp_pass:
            logger.warning(
                "Email not configured (set CENTURION_EMAIL_USER / "
                "CENTURION_EMAIL_PASS). Skipping WSB email."
            )
            return False

        # ── Build HTML body ──────────────────────────────────────────
        wsb_items = [n for n in news_items if n.source == "WallStreetBets"]
        by_ticker: dict[str, list[NewsItem]] = {}
        for item in wsb_items:
            by_ticker.setdefault(item.ticker, []).append(item)

        now = datetime.now().strftime("%Y-%m-%d %H:%M")

        rows = ""
        for t in tickers:
            items = by_ticker.get(t, [])
            if not items:
                rows += (
                    f"<tr><td style='padding:6px 12px;border:1px solid #ddd;'>"
                    f"<b>{t}</b></td>"
                    f"<td style='padding:6px 12px;border:1px solid #ddd;' "
                    f"colspan='3'><em>No WSB mentions</em></td></tr>\n"
                )
                continue
            for item in items:
                sentiment = (
                    item.sentiment_label.value.title()
                    if item.sentiment_label
                    else "N/A"
                )
                title = html_escape(item.title[:80])          # scraped text: data, never markup
                link = (
                    f"<a href='{html_escape(item.url)}'>{title}</a>"
                    if item.url and item.url.startswith(("https://", "http://"))
                    else title
                )
                rows += (
                    f"<tr>"
                    f"<td style='padding:6px 12px;border:1px solid #ddd;'><b>{t}</b></td>"
                    f"<td style='padding:6px 12px;border:1px solid #ddd;'>{link}</td>"
                    f"<td style='padding:6px 12px;border:1px solid #ddd;'>{sentiment}</td>"
                    f"<td style='padding:6px 12px;border:1px solid #ddd;'>"
                    f"{item.timestamp.strftime('%H:%M') if item.timestamp else ''}</td>"
                    f"</tr>\n"
                )

        html = f"""\
<html><body style="font-family:Segoe UI,Arial,sans-serif;">
<h2 style="color:#1a1a2e;">Centurion Capital &mdash; WallStreetBets Report</h2>
<p>Generated: {now} &nbsp;|&nbsp; Tickers analysed: {', '.join(tickers)}</p>
<table style="border-collapse:collapse;width:100%;">
<thead>
<tr style="background:#1a1a2e;color:#fff;">
  <th style="padding:8px 12px;text-align:left;">Ticker</th>
  <th style="padding:8px 12px;text-align:left;">Post</th>
  <th style="padding:8px 12px;text-align:left;">Sentiment</th>
  <th style="padding:8px 12px;text-align:left;">Time</th>
</tr>
</thead>
<tbody>
{rows}
</tbody>
</table>
<br>
<p style="font-size:0.85rem;color:#999;">&copy; 2026 Centurion Capital LLC</p>
</body></html>"""

        # ── Send ─────────────────────────────────────────────────────
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f" WSB Mentions — {', '.join(tickers)} — {now}"
        msg["From"] = smtp_user
        msg["To"] = ", ".join(recipients)
        msg.attach(MIMEText(html, "html"))

        try:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
                server.starttls()
                server.login(smtp_user, smtp_pass)
                server.sendmail(smtp_user, recipients, msg.as_string())
            logger.info("WSB email sent to %s", ", ".join(recipients))
            return True
        except Exception as exc:
            logger.error("Failed to send WSB email: %s", exc)
            return False

    # ── Generic HTML email sender ────────────────────────────────────

    @staticmethod
    def _send_html_email(
        subject: str,
        html_body: str,
        recipients: Optional[List[str]] = None,
        attachments: Optional[List[Tuple[str, bytes]]] = None,
    ) -> bool:
        """Send a generic HTML email via configured SMTP, or Gmail's HTTPS API where SMTP is blocked.

        ``attachments`` are (file name, bytes) pairs, e.g. the books register
        CSV (tracker V4).  Returns True on success, False on failure or
        missing config.  With the CENTURION_GMAIL_* settings (the HF Space,
        whose outbound SMTP Hugging Face blocks: MU2, 20 Oct 2026) the message
        goes through ``gmail_api``; otherwise over SMTP as before.
        """
        from services.notifications import gmail_api

        if recipients is None:
            recipients = ["s.srees@live.com"]

        smtp_host, smtp_port, smtp_user, smtp_pass = _smtp_settings()
        use_api = gmail_api.configured()

        if not smtp_user or not (smtp_pass or use_api):
            logger.debug("Email not configured — skipping")
            return False

        msg = MIMEMultipart("mixed" if attachments else "alternative")
        msg["Subject"] = subject
        msg["From"] = smtp_user
        msg["To"] = ", ".join(recipients)
        msg.attach(MIMEText(html_body, "html"))
        for name, payload in attachments or []:
            part = MIMEApplication(payload, Name=name)
            part["Content-Disposition"] = f'attachment; filename="{name}"'
            msg.attach(part)

        try:
            if use_api:
                gmail_api.send(msg)
            else:
                with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
                    server.starttls()
                    server.login(smtp_user, smtp_pass)
                    server.sendmail(smtp_user, recipients, msg.as_string())
            via = " (Gmail API)" if use_api else ""
            logger.info("Email sent%s: %s → %s", via, subject[:60], ", ".join(recipients),   # the subject has amounts
                        extra=book_detail(f"Email sent{via} → {len(recipients)} recipient(s)"))
            return True
        except Exception as exc:
            logger.error("Failed to send email '%s': %s", subject[:60], exc,
                         extra=book_detail(f"Failed to send an email: {type(exc).__name__}"))
            return False

    # ── Daily Pipeline Report Email ──────────────────────────────────

    def email_daily_pipeline_report(self, summary: dict) -> bool:
        """Send daily pipeline run summary + paper dashboard via email."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        buy_count = summary.get("buy_signals", 0)
        sell_count = summary.get("sell_signals", 0)
        universe = summary.get("universe_size", 0)
        screened = summary.get("screened_count", 0)
        status = summary.get("status", "unknown")

        # Paper trading dashboard
        dash_html = ""
        try:
            from kite_connect.trading.paper_trader import PaperTrader
            pt = PaperTrader()
            dash = pt.dashboard()
            pnl_color = "#15803d" if dash.total_pnl >= 0 else "#dc2626"
            dash_html = f"""
            <h3 style="margin-top:24px;color:#1a1a2e;">Paper Trading Dashboard</h3>
            <table style="border-collapse:collapse;width:100%;font-size:14px;">
              <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">Capital</td>
                  <td style="padding:6px 12px;border:1px solid #e5e7eb;">
                    ₹{dash.initial_capital:,.0f} → ₹{dash.current_capital:,.0f}</td></tr>
              <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">Total P&amp;L</td>
                  <td style="padding:6px 12px;border:1px solid #e5e7eb;font-weight:bold;color:{pnl_color};">
                    ₹{dash.total_pnl:,.0f} ({dash.total_pnl_pct:+.1f}%)</td></tr>
              <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">Win Rate</td>
                  <td style="padding:6px 12px;border:1px solid #e5e7eb;">{dash.win_rate:.0%}</td></tr>
              <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">Sharpe Ratio</td>
                  <td style="padding:6px 12px;border:1px solid #e5e7eb;">{dash.sharpe_ratio:.2f}</td></tr>
              <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">Max Drawdown</td>
                  <td style="padding:6px 12px;border:1px solid #e5e7eb;">{dash.max_drawdown_pct:.1f}%</td></tr>
              <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">Sortino / Calmar</td>
                  <td style="padding:6px 12px;border:1px solid #e5e7eb;">{dash.sortino_ratio:.2f} / {dash.calmar_ratio:.2f}</td></tr>
              <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">Open / Closed</td>
                  <td style="padding:6px 12px;border:1px solid #e5e7eb;">{dash.open_positions} open, {dash.closed_trades} closed</td></tr>
              <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">Profit Factor</td>
                  <td style="padding:6px 12px;border:1px solid #e5e7eb;">{dash.profit_factor:.2f}</td></tr>
            </table>"""
        except Exception as exc:
            dash_html = f"<p><em>Paper dashboard unavailable: {exc}</em></p>"

        # Verdict table
        verdicts = summary.get("verdicts", [])
        v_rows = ""
        for v in verdicts[:20]:
            cls = v.get("classification", "")
            color = "#15803d" if "BUY" in cls else "#dc2626" if "SELL" in cls else "#666"
            v_rows += (
                f"<tr><td style='padding:4px 10px;border:1px solid #e5e7eb;'>{v.get('ticker','')}</td>"
                f"<td style='padding:4px 10px;border:1px solid #e5e7eb;font-weight:bold;color:{color};'>{cls}</td>"
                f"<td style='padding:4px 10px;border:1px solid #e5e7eb;'>{v.get('score',0):.3f}</td>"
                f"<td style='padding:4px 10px;border:1px solid #e5e7eb;'>{v.get('confidence',0):.0%}</td></tr>"
            )

        html = f"""\
<html><body style="font-family:Segoe UI,Arial,sans-serif;background:#f9fafb;padding:20px;">
<div style="max-width:640px;margin:0 auto;background:#fff;border-radius:10px;
            box-shadow:0 2px 8px rgba(0,0,0,0.08);overflow:hidden;">
  <div style="background:#1a1a2e;padding:16px 24px;">
    <h2 style="margin:0;color:#fff;font-size:18px;">
      Centurion &mdash; Daily Pipeline Report
    </h2>
    <p style="margin:4px 0 0;color:#9ca3af;font-size:13px;">{now}</p>
  </div>
  <div style="padding:20px 24px;">
    <table style="border-collapse:collapse;width:100%;font-size:14px;">
      <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">Status</td>
          <td style="padding:6px 12px;border:1px solid #e5e7eb;font-weight:bold;">{status}</td></tr>
      <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">Universe → Screened</td>
          <td style="padding:6px 12px;border:1px solid #e5e7eb;">{universe} → {screened}</td></tr>
      <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">BUY Signals</td>
          <td style="padding:6px 12px;border:1px solid #e5e7eb;color:#15803d;font-weight:bold;">{buy_count}</td></tr>
      <tr><td style="padding:6px 12px;border:1px solid #e5e7eb;color:#666;">SELL Signals</td>
          <td style="padding:6px 12px;border:1px solid #e5e7eb;color:#dc2626;font-weight:bold;">{sell_count}</td></tr>
    </table>

    {dash_html}

    {"<h3 style='margin-top:24px;color:#1a1a2e;'>Top Signals</h3>" if v_rows else ""}
    {"<table style='border-collapse:collapse;width:100%;font-size:13px;'>" if v_rows else ""}
    {"<tr style='background:#f3f4f6;'><th style='padding:6px 10px;text-align:left;'>Ticker</th><th style='padding:6px 10px;text-align:left;'>Signal</th><th style='padding:6px 10px;text-align:left;'>Score</th><th style='padding:6px 10px;text-align:left;'>Conf</th></tr>" if v_rows else ""}
    {v_rows}
    {"</table>" if v_rows else ""}
  </div>
  <div style="padding:12px 24px;background:#f3f4f6;font-size:12px;color:#9ca3af;text-align:center;">
    &copy; 2026 Centurion Capital LLC &mdash; Paper Trading Mode
  </div>
</div></body></html>"""

        subject = f"Centurion Daily — {buy_count} BUY, {sell_count} SELL — {now}"
        return self._send_html_email(subject, html)

    # ── NSE Engine Daily Paper Email ─────────────────────────────────

    def send_alert(self, subject: str, body: str) -> bool:
        """Email an urgent plain-text alert (drift, regime break, reality gap).

        Returns True when the email was sent.  Callers log a WARNING on False,
        so a missing SMTP secret is visible instead of silently dropping it.
        """
        from html import escape

        html = (
            "<html><body style=\"font-family:Segoe UI,Arial,sans-serif;background:#f9fafb;padding:20px;\">"
            "<div style=\"max-width:680px;margin:0 auto;background:#fff;border-radius:10px;"
            "box-shadow:0 2px 8px rgba(0,0,0,0.08);overflow:hidden;\">"
            f"<div style=\"background:#dc2626;padding:14px 24px;color:#fff;font-size:17px;font-weight:600;\">"
            f"{escape(subject)}</div>"
            f"<pre style=\"margin:0;padding:18px 24px;font-size:13px;white-space:pre-wrap;\">{escape(body)}</pre>"
            "<div style=\"padding:10px 24px;background:#f3f4f6;font-size:12px;color:#6b7280;\">"
            "Centurion paper book &mdash; automatic alert</div></div></body></html>"
        )
        return self._send_html_email(f"Centurion alert — {subject}", html)

    def email_engine_daily_report(self, report: dict) -> bool:
        """Send the NSE engine's EOD paper session (``render_engine_daily_report``)."""
        return self._send_html_email(*self.render_engine_daily_report(report))

    def render_engine_daily_report(self, report: dict) -> Tuple[str, str]:
        """(subject, html) of the NSE engine's EOD paper session: book, fills, stops, queued orders.  A paper book's
        report can be kept for the one nightly email (tracker DS1) instead of sent on its own.

        ``report`` keys: session, deployment, equity, initial_capital, cash,
        pnl, pnl_pct, max_drawdown_pct, open_positions, filled, cancelled,
        stops, queued, notes, alerts.  The live session's queued rows also
        carry limit, stop and status (Kite's answer).  ``pnl`` is the equity
        change since the start; optional ``realised_pnl`` / ``closed_trades``
        split it.  Optional ``book_label`` tags the subject; ``objective`` is a
        note at the foot.
        """
        td = "padding:5px 10px;border:1px solid #e5e7eb;"
        th = "padding:6px 10px;text-align:left;background:#f3f4f6;"

        def inr(v) -> str:
            try:
                return f"₹{float(v):,.2f}"
            except (TypeError, ValueError):
                return "—"

        def table(title: str, headers: List[str], rows: List[List[str]]) -> str:
            if not rows:
                return ""
            head = "".join(f"<th style='{th}'>{h}</th>" for h in headers)
            body = "".join("<tr>" + "".join(f"<td style='{td}'>{c}</td>" for c in r) + "</tr>" for r in rows)
            return (f"<h3 style='margin:22px 0 8px;color:#1a1a2e;font-size:15px;'>{title}</h3>"
                    f"<table style='border-collapse:collapse;width:100%;font-size:13px;'>"
                    f"<tr>{head}</tr>{body}</table>")

        filled = report.get("filled") or []
        stops = report.get("stops") or []
        queued = report.get("queued") or []
        cancelled = report.get("cancelled") or []
        pnl = float(report.get("pnl") or 0.0)
        pnl_pct = float(report.get("pnl_pct") or 0.0)
        pnl_color = "#15803d" if pnl >= 0 else "#dc2626"
        # A book with a futures leg, gilt or MCX sleeve or options overlay: its whole value is the book's result;
        # ``pnl`` is the shares alone and is labelled so (the summary table's "Since start" is the whole book).
        whole = next(((label, s) for key, label in (("futures", "futures"), ("bonds", "gilts"), ("mcx", "MCX trend"),
                                                     ("options", "options overlay"))
                      for s in [report.get(key) or {}] if s and not s.get("error") and s.get("nav") is not None), None)
        book_row = []
        if whole is not None:
            label, s = whole
            start = float(s.get("initial") or 0.0)
            if start > 0:
                gain, color = float(s["nav"]) - start, "#15803d" if float(s["nav"]) >= start else "#dc2626"
                book_row = [(f"Book P&amp;L (shares + {label})",
                             f"<b style='color:{color};'>{inr(gain)} ({float(s['nav']) / start - 1:+.2%})</b>")]

        def text(v) -> str:                               # Kite's words and IDs, escaped; blank shows as a dash
            return html_escape(str(v), quote=False) if v not in (None, "") else "—"

        def sale(f) -> str:                               # a sell's P&L against the book's average buy price
            if f.get("pnl") is None:
                return "—"
            color = "#15803d" if float(f["pnl"]) >= 0 else "#dc2626"
            return (f"<span style='color:{color};'>{inr(f['pnl'])} ({float(f.get('pnl_pct') or 0):+.1f}%)</span>"
                    f"<br><span style='color:#9ca3af;'>bought {inr(f.get('bought_at'))}</span>")

        # the live book's rows carry Kite's order ID, the price sent (a buy's entry, a sell's exit) and when (LEM3)
        if any("order_id" in f for f in filled):
            fills_html = table(
                f"Filled at the open ({len(filled)})",
                ["Symbol", "Side", "Qty", "Entry / exit price", "Fill price", "P&amp;L (sells)", "Costs", "Status",
                 "Order ID", "Placed at"],
                [[f.get("symbol", ""), f.get("side", ""), str(f.get("quantity", "")), inr(f.get("limit")),
                  inr(f.get("fill_price")), sale(f), inr(f.get("costs")), text(f.get("status")),
                  text(f.get("order_id")), text(f.get("placed_at"))] for f in filled])
        else:
            fills_html = table(
                f"Filled at the open ({len(filled)})", ["Symbol", "Side", "Qty", "Price", "Costs"],
                [[f.get("symbol", ""), f.get("side") or "SELL", str(f.get("quantity", "")),
                  inr(f.get("fill_price") or f.get("exit")), inr(f.get("costs"))] for f in filled])
        stops_html = table(
            f"Stops triggered ({len(stops)})", ["Symbol", "Qty", "Entry", "Exit", "P&amp;L"],
            [[s.get("symbol", ""), str(s.get("quantity", "")), inr(s.get("entry")), inr(s.get("exit")),
              f"<span style='color:{'#15803d' if float(s.get('pnl') or 0) >= 0 else '#dc2626'};'>"
              f"{inr(s.get('pnl'))} ({float(s.get('pnl_pct') or 0):+.1f}%)</span>"] for s in stops])
        priced = any("limit" in q for q in queued)       # live rows: limit, stop and Kite's answer (LN-T35)
        queued_html = table(
            f"Queued for the next open ({len(queued)})",
            ["Symbol", "Side", "Qty"]
            + (["Entry / exit price", "Stop", "Status", "Order ID", "Placed at"] if priced else []) + ["Reason"],
            [[q.get("symbol", ""), q.get("side", ""), str(q.get("quantity", ""))]
             + ([inr(q.get("limit")), inr(q.get("stop")), text(q.get("status")), text(q.get("order_id")),
                 text(q.get("placed_at"))] if priced else [])
             + [text(q.get("reason")) if priced else q.get("reason", "")] for q in queued])
        if any("order_id" in c for c in cancelled):
            cancelled_html = table(
                f"Cancelled ({len(cancelled)})",
                ["Symbol", "Side", "Qty", "Entry / exit price", "Status", "Order ID", "Placed at", "Why"],
                [[c.get("symbol", ""), c.get("side", ""), str(c.get("quantity", "")), inr(c.get("limit")),
                  text(c.get("status")), text(c.get("order_id")), text(c.get("placed_at")), text(c.get("note"))]
                 for c in cancelled])
        else:
            cancelled_html = table(
                f"Cancelled ({len(cancelled)})", ["Symbol", "Side", "Why"],
                [[c.get("symbol", ""), c.get("side", ""), c.get("note", "")] for c in cancelled])
        # alerts and notes are text (Kite's messages among them): escaped, so a "<" never breaks the email
        alerts = [html_escape(str(a), quote=False) for a in (report.get("alerts") or []) if a]
        alerts_html = "".join(
            f"<p style='margin:8px 0;padding:8px 12px;background:#fef2f2;border-left:4px solid #dc2626;"
            f"font-size:13px;'>{a}</p>" for a in alerts)
        notes = [html_escape(str(n), quote=False) for n in (report.get("notes") or []) if n]
        notes_html = ("<p style='margin-top:18px;font-size:12px;color:#6b7280;'>"
                      + "<br>".join(notes) + "</p>") if notes else ""
        activity = "" if (filled or stops or queued or cancelled) else (
            "<p style='margin-top:18px;font-size:13px;color:#6b7280;'>No fills, stops or new orders this session.</p>")

        rows = book_row + [
            ("Equity" if whole is None else "Shares equity",
             f"{inr(report.get('equity'))} <span style='color:#9ca3af;'>(start "
             f"{inr(report.get('initial_capital'))})</span>"),
            ("Total P&amp;L" if whole is None else "Shares P&amp;L",
             (f"<b style='color:{pnl_color};'>{inr(pnl)} ({pnl_pct:+.2f}%)</b>" if whole is None
              else f"{inr(pnl)} ({pnl_pct:+.2f}%)") + (
                f" <span style='color:#9ca3af;'>· closed trades {inr(report['realised_pnl'])} "
                f"({report.get('closed_trades', 0)}), open positions {inr(pnl - float(report['realised_pnl']))}</span>"
                if report.get("realised_pnl") is not None else "")),
            ("Cash", inr(report.get("cash"))),
            ("Open positions", str(report.get("open_positions", 0))),
            ("Max drawdown", f"{float(report.get('max_drawdown_pct') or 0):.1f}%"),
        ] + ([("Drift check", str(report["drift_check"]))] if report.get("drift_check") else []) + (
            [("Paper gate (G4)", str(report["paper_gate"]))] if report.get("paper_gate") else []) + (
            [("Capital ladder (D3)", str(report["ladder"]))] if report.get("ladder") else []) + ([("Drawdown rule", (f"<b style='color:#dc2626;'>{report['drawdown_rule']}</b>"
                                 if str(report.get("drawdown_state", "normal")) != "normal"
                                 else str(report["drawdown_rule"])))]
             if report.get("drawdown_rule") else []) + [
            ("Deployment", str(report.get("deployment", ""))),
        ]
        summary = "".join(f"<tr><td style='{td}color:#666;width:38%;'>{k}</td><td style='{td}'>{v}</td></tr>"
                          for k, v in rows)
        futures_html, fut = "", report.get("futures") or {}
        if fut and not fut.get("error"):                  # a book levered with stock futures (tracker L9)
            m = fut.get("metrics") or {}
            since = fut["nav"] / float(fut.get("initial") or fut["nav"]) - 1.0
            frows = [
                ("Book (shares + futures)", f"<b>{inr(fut['nav'])}</b> <span style='color:#9ca3af;'>(start "
                                            f"{inr(fut.get('initial'))}; {since:+.2%} since; today {inr(fut['day_pnl'])})</span>"),
                ("Exposure", f"{fut['exposure']:.2f}x of the book; futures {inr(fut['notional'])} in {fut['legs']} contracts, "
                             f"largest {fut['biggest_pct']:.0%} of the book"),
                ("Futures cash / margin", f"{inr(fut['futures_cash'])} / {inr(fut['margin'])} ({fut['margin_pct']:.0%} of the book)"),
                ("Futures today", f"P&amp;L {inr(fut['futures_pnl'])}, costs {inr(fut['costs'])} (rolls {inr(fut['roll_costs'])}); "
                                  f"premium held over spot {inr(fut.get('premium', 0))} ({fut.get('premium_pct', 0):.2%})"),
                ("Since start", f"{m.get('sessions', 0)} sessions, max drawdown {m.get('max_drawdown', 0):.1%}, average exposure "
                                f"{m.get('exposure_mean', 0):.2f}x, costs {inr(m.get('costs_total', 0))}, margin calls "
                                f"{m.get('margin_calls', 0)}" + (f", Sharpe {m['sharpe']:.2f}" if m.get("sharpe") == m.get("sharpe")
                                                                 and m.get("sharpe") is not None else "")),
            ]
            futures_html = ("<h3 style='margin:22px 0 8px;color:#1a1a2e;font-size:15px;'>Futures leg (paper, L9)</h3>"
                            "<table style='border-collapse:collapse;width:100%;font-size:14px;'>"
                            + "".join(f"<tr><td style='{td}color:#666;width:38%;'>{k}</td><td style='{td}'>{v}</td></tr>"
                                      for k, v in frows) + "</table>")
            futures_html += table("Futures filled at today's open", ["Contract", "Side", "Lots", "Price", "Value", "Costs"],
                                  [[f"{f['symbol']} {f['expiry']}", f["side"], f"{f['lots']:g}", f"{f['price']:,.2f}",
                                    inr(f["value"]), inr(f["costs"])] for f in fut.get("fills", [])])
            futures_html += table("Rolled at today's settle", ["Symbol", "From", "To", "Lots"],
                                  [[r["symbol"], r["from"], r["to"], f"{r['lots']:g}"] for r in fut.get("rolls", [])])
            futures_html += table("Futures queued for the next open", ["Contract", "Target lots"],
                                  [[f"{q['symbol']} {q['expiry']}", f"{q['lots']:g}"] for q in fut.get("queued", [])])
            futures_html += table("Futures held", ["Contract", "Lots", "Notional"],
                                  [[f"{h['symbol']} {h['expiry']}", f"{h['lots']:g}", inr(h["notional"])]
                                   for h in fut.get("holdings", [])])
        bond = report.get("bonds") or {}
        if bond and not bond.get("error"):                # a book with a gilt sleeve (tracker BD3)
            m = bond.get("metrics") or {}
            since = bond["nav"] / float(bond.get("initial") or bond["nav"]) - 1.0
            brows = [
                ("Book (shares + gilts)", f"<b>{inr(bond['nav'])}</b> <span style='color:#9ca3af;'>(start "
                                          f"{inr(bond.get('initial'))}; {since:+.2%} since; today {inr(bond['day_pnl'])})</span>"),
                ("Gilt sleeve", f"{bond['units']:,} {bond['symbol']} at {bond['price']:,.2f} = {inr(bond['value'])}, "
                                f"{bond['weight']:.1%} of the book (target {bond['target_weight']:.0%}); cash {inr(bond['cash'])}"),
                ("Since start", f"{m.get('sessions', 0)} sessions, max drawdown {m.get('max_drawdown', 0):.1%}, costs "
                                f"{inr(m.get('costs_total', 0))}" + (f", Sharpe {m['sharpe']:.2f}" if m.get("sharpe") == m.get("sharpe")
                                                                     and m.get("sharpe") is not None else "")),
            ]
            futures_html += ("<h3 style='margin:22px 0 8px;color:#1a1a2e;font-size:15px;'>Gilt sleeve (paper, BD3)</h3>"
                             "<table style='border-collapse:collapse;width:100%;font-size:14px;'>"
                             + "".join(f"<tr><td style='{td}color:#666;width:38%;'>{k}</td><td style='{td}'>{v}</td></tr>"
                                       for k, v in brows) + "</table>")
            futures_html += table("Gilts filled at today's open", ["Symbol", "Side", "Units", "Price", "Value", "Costs"],
                                  [[bond["symbol"], f["side"], f"{f['units']:,}", f"{f['price']:,.2f}", inr(f["value"]),
                                    inr(f["costs"])] for f in bond.get("fills", [])])
            futures_html += table("Gilts queued for the next open", ["Symbol", "Side", "Value"],
                                  [[bond["symbol"], q["side"], inr(q["value"])] for q in bond.get("queued", [])])
        mcx = report.get("mcx") or {}
        if mcx and not mcx.get("error"):                  # a book with an MCX trend sleeve (tracker DL1)
            m = mcx.get("metrics") or {}
            since = mcx["nav"] / float(mcx.get("initial") or mcx["nav"]) - 1.0
            mrows = [
                ("Book (shares + MCX trend)", f"<b>{inr(mcx['nav'])}</b> <span style='color:#9ca3af;'>(start "
                                              f"{inr(mcx.get('initial'))}; {since:+.2%} since; today {inr(mcx['day_pnl'])})</span>"),
                ("MCX sleeve", f"{inr(mcx['sleeve'])} ({mcx['sleeve'] / float(mcx['capital']) - 1:+.2%} on {inr(mcx['capital'])}), "
                               f"{mcx['weight']:.1%} of the book (target {mcx['target_weight']:.0%}); gross exposure "
                               f"{mcx['gross']:.2f}x; marked at the MCX close of {mcx['mcx_asof']}"),
                ("Since start", f"{m.get('sessions', 0)} sessions, {m.get('decisions', 0)} monthly decisions, max drawdown "
                                f"{m.get('max_drawdown', 0):.1%}, costs {inr(m.get('costs_total', 0))}"
                                + (f", Sharpe {m['sharpe']:.2f}" if m.get("sharpe") == m.get("sharpe") and m.get("sharpe") is not None else "")),
            ]
            futures_html += ("<h3 style='margin:22px 0 8px;color:#1a1a2e;font-size:15px;'>MCX trend sleeve (paper, DL1)</h3>"
                             "<table style='border-collapse:collapse;width:100%;font-size:14px;'>"
                             + "".join(f"<tr><td style='{td}color:#666;width:38%;'>{k}</td><td style='{td}'>{v}</td></tr>"
                                       for k, v in mrows) + "</table>")
            futures_html += table("MCX filled (model fills at the close)", ["Date", "Contract", "Side", "Lots", "Price", "Costs", "Why"],
                                  [[f["date"], f["contract"], f["side"], str(f["lots"]), f"{f['price']:,.2f}",
                                    inr(f["fee"] + f["slippage"]), f["reason"]] for f in mcx.get("fills", [])])
            futures_html += table("MCX held", ["Contract", "Lots", "Notional"],
                                  [[h["contract"], f"{h['lots']:+d}", inr(h["notional"])] for h in mcx.get("holdings", [])])
            if mcx.get("signals"):
                futures_html += table(f"Last monthly decision ({mcx.get('decision_date')})", ["Instrument", "Signal", "Volatility", "Lots"],
                                      [[s["instrument"], f"{s['signal']:+.2f}", f"{(s['vol'] or 0):.0%}", f"{s['lots']:+d}"]
                                       for s in mcx["signals"]])
        opt = report.get("options") or {}
        if opt and not opt.get("error"):                  # a book with an options overlay (tracker A1P)
            m = opt.get("metrics") or {}
            since = opt["nav"] / float(opt.get("initial") or opt["nav"]) - 1.0
            pos, dec = opt.get("position"), opt.get("decided")
            hit = f"{m['hit_rate']:.0%}" if m.get("hit_rate") is not None else "—"
            sizing = opt.get("sizing") or f"{opt['weight']:g}x"     # A1C: "max loss ≤ 10% of the book"
            orows = [
                (f"Book (shares + {opt['candidate']}, {sizing})",
                 f"<b>{inr(opt['nav'])}</b> <span style='color:#9ca3af;'>(start {inr(opt.get('initial'))}; "
                 f"{since:+.2%} since; today {inr(opt['day_pnl'])})</span>"),
                ("Overlay", f"{inr(opt['overlay'])} since start, {inr(opt['overlay_pnl'])} today; marked at the F&O "
                            f"close of {opt['a1_asof'] or '—'}"),
                ("Open spread", (f"NIFTY {pos['expiry']} {pos['short']:,.0f} / {pos['wing']:,.0f} CE, {pos['book_lots']} "
                                 f"lots at {pos.get('weight', opt['weight']):.2f}x, credit {pos['credit']:.2f}; max loss "
                                 f"{pos['max_loss_share']:.1%} of the book (the margin it pledges)") if pos else "none open"),
            ]
            if dec:
                orows.append(("Decided tonight", f"sell NIFTY {dec['expiry']} {dec['short']:,.0f} / buy {dec['wing']:,.0f} CE "
                                                 f"at the next session's close"))
            orows.append(("Since start", f"{m.get('sessions', 0)} sessions, {m.get('cycles', 0)} cycles decided, "
                                         f"{m.get('traded', 0)} traded, {m.get('closed', 0)} closed (hit rate {hit}), "
                                         f"max drawdown {m.get('max_drawdown', 0):.1%}"
                                         + (f", Sharpe {m['sharpe']:.2f}" if m.get("sharpe") == m.get("sharpe")
                                            and m.get("sharpe") is not None else "")))
            futures_html += (f"<h3 style='margin:22px 0 8px;color:#1a1a2e;font-size:15px;'>{opt['candidate']} options "
                             "overlay (paper, A1P)</h3><table style='border-collapse:collapse;width:100%;font-size:14px;'>"
                             + "".join(f"<tr><td style='{td}color:#666;width:38%;'>{k}</td><td style='{td}'>{v}</td></tr>"
                                       for k, v in orows) + "</table>")
            futures_html += table("Recent cycles (A1's own lots and P&L, on its Rs 7.5 lakh)",
                                  ["Decision", "Expiry", "Action", "Short", "Wing", "Lots", "Exit", "P&L"],
                                  [[c["decision_date"] or "", c["expiry"] or "", c["action"] or "",
                                    f"{c['short']:,.0f}" if c.get("short") else "", f"{c['wing']:,.0f}" if c.get("wing") else "",
                                    str(c["lots"] or ""), c["exit"] or "",
                                    inr(c["pnl_inr"]) if c.get("pnl_inr") is not None else ""]
                                   for c in opt.get("recent_cycles", [])])
        session = report.get("session", "")
        # paper (default) | live | live dry run - never let a live session read as paper
        mode = str(report.get("mode") or "paper")
        mode_title = {"paper": "Paper", "live": "LIVE", "live dry run": "Live Dry-Run"}.get(mode, mode.title())
        footer = {"paper": "Paper trading &mdash; no real orders placed",
                  "live": "LIVE &mdash; real orders sent to Zerodha",
                  "live dry run": "Live dry run &mdash; orders built from the broker book, none sent"}.get(
                      mode, "Paper trading &mdash; no real orders placed")
        mode = {"live": "LIVE", "live dry run": "live dry run"}.get(mode, "paper")
        session = report.get("session", "")
        from nse_engine.books import OBJECTIVE_CLASS      # the daily summary lifts the trials' paragraph out by it

        objective_html = (f"<p class='{OBJECTIVE_CLASS}' style='margin-top:18px;padding:10px 12px;background:#f9fafb;"
                          f"border-left:3px solid #387ed1;font-size:13px;color:#374151;'>{report['objective']}</p>"
                          if report.get("objective") else "")
        html = f"""\
<html><body style="font-family:Segoe UI,Arial,sans-serif;background:#f9fafb;padding:20px;">
<div style="max-width:680px;margin:0 auto;background:#fff;border-radius:10px;
            box-shadow:0 2px 8px rgba(0,0,0,0.08);overflow:hidden;">
  <div style="background:#1a1a2e;padding:16px 24px;">
    <h2 style="margin:0;color:#fff;font-size:18px;">Centurion &mdash; NSE Engine {mode_title} Session</h2>
    <p style="margin:4px 0 0;color:#9ca3af;font-size:13px;">Session {session}</p>
  </div>
  <div style="padding:20px 24px;">
    {alerts_html}
    <table style="border-collapse:collapse;width:100%;font-size:14px;">{summary}</table>
    {futures_html}{fills_html}{stops_html}{queued_html}{cancelled_html}{activity}{notes_html}{objective_html}
  </div>
  <div style="padding:12px 24px;background:#f3f4f6;font-size:12px;color:#9ca3af;text-align:center;">
    {footer}
  </div>
</div></body></html>"""

        dd_state = str(report.get("drawdown_state", "normal") or "normal")
        dd_tag = f" [drawdown {dd_state}]" if dd_state != "normal" else ""
        alert_tag = " [alerts]" if alerts else ""
        book = f" [{report['book_label']}]" if report.get("book_label") else ""
        if fut and not fut.get("error"):                  # a levered book is named by its whole value
            since = fut["nav"] / float(fut.get("initial") or fut["nav"]) - 1.0
            subject = (f"Centurion {mode}{book} {session}{dd_tag}{alert_tag} — book {inr(fut['nav'])[:-3]} "
                       f"({since:+.2%}) at {fut['exposure']:.2f}x — {len(filled)} filled, {len(fut.get('fills', []))} futures, "
                       f"{len(queued) + len(fut.get('queued', []))} queued")
        elif mcx and not mcx.get("error"):                # a book with an MCX trend sleeve, named by its whole value
            since = mcx["nav"] / float(mcx.get("initial") or mcx["nav"]) - 1.0
            subject = (f"Centurion {mode}{book} {session}{dd_tag}{alert_tag} — book {inr(mcx['nav'])[:-3]} "
                       f"({since:+.2%}) with {mcx['weight']:.0%} MCX trend — {len(filled)} filled, "
                       f"{len(mcx.get('fills', []))} MCX, {len(queued)} queued")
        elif opt and not opt.get("error"):                # a book with an options overlay, named by its whole value
            since = opt["nav"] / float(opt.get("initial") or opt["nav"]) - 1.0
            sizing = opt.get("sizing") or f"{opt['weight']:g}x"
            subject = (f"Centurion {mode}{book} {session}{dd_tag}{alert_tag} — book {inr(opt['nav'])[:-3]} "
                       f"({since:+.2%}) with {opt['candidate']} ({sizing}) — {len(filled)} filled, "
                       f"{len(stops)} stops, {len(queued)} queued" + (", spread open" if opt.get("position") else ""))
        elif bond and not bond.get("error"):              # a book with a gilt sleeve, named by its whole value
            since = bond["nav"] / float(bond.get("initial") or bond["nav"]) - 1.0
            subject = (f"Centurion {mode}{book} {session}{dd_tag}{alert_tag} — book {inr(bond['nav'])[:-3]} "
                       f"({since:+.2%}) with {bond['weight']:.0%} gilts — {len(filled)} filled, {len(stops)} stops, "
                       f"{len(queued)} queued")
        else:
            subject = (f"Centurion {mode}{book} {session}{dd_tag}{alert_tag} — equity {inr(report.get('equity'))[:-3]} "
                       f"({pnl_pct:+.2f}%) — {len(filled)} filled, {len(stops)} stops, {len(queued)} queued")
        return subject, html

    # ── R22: Bull-Run Capital Infusion Alert ─────────────────────────

    def email_bull_run_alert(
        self,
        date_str: str,
        equity: float,
        sma200: float,
        suggested_amount: float = 50_000.0,
        recipients: list = None,
    ) -> bool:
        """Send email alert when a bear→bull regime transition is confirmed.

        Called when equity crosses above SMA200+2% for N consecutive days
        after being in bear territory, signalling an opportunity to infuse
        fresh capital into Centurion Compounder.
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        pct_above = ((equity / sma200) - 1) * 100 if sma200 > 0 else 0

        html = f"""\
<html><body style="font-family:Segoe UI,Arial,sans-serif;background:#f9fafb;padding:20px;">
<div style="max-width:640px;margin:0 auto;background:#fff;border-radius:10px;
            box-shadow:0 2px 8px rgba(0,0,0,0.08);overflow:hidden;">
  <div style="background:linear-gradient(135deg,#064e3b,#059669);padding:16px 24px;">
    <h2 style="margin:0;color:#fff;font-size:18px;">
      &#x2605; Bull Run Confirmed — Capital Infusion Opportunity
    </h2>
    <p style="margin:4px 0 0;color:#a7f3d0;font-size:13px;">{now}</p>
  </div>
  <div style="padding:20px 24px;">
    <div style="background:#dcfce7;border:2px solid #15803d;border-radius:8px;
                padding:16px;margin:0 0 16px;text-align:center;">
      <h3 style="margin:0;color:#15803d;">Bear &rarr; Bull Transition Detected</h3>
      <p style="margin:8px 0 0;color:#166534;">
        Equity has crossed above the 200-day SMA and held for multiple consecutive
        sessions, confirming a new bull phase.
      </p>
    </div>
    <table style="border-collapse:collapse;width:100%;font-size:14px;">
      <tr><td style="padding:8px 12px;border:1px solid #e5e7eb;color:#666;">Date</td>
          <td style="padding:8px 12px;border:1px solid #e5e7eb;font-weight:bold;">{date_str}</td></tr>
      <tr><td style="padding:8px 12px;border:1px solid #e5e7eb;color:#666;">Current Equity</td>
          <td style="padding:8px 12px;border:1px solid #e5e7eb;font-weight:bold;color:#15803d;">
            &#8377;{equity:,.0f}</td></tr>
      <tr><td style="padding:8px 12px;border:1px solid #e5e7eb;color:#666;">Equity SMA200</td>
          <td style="padding:8px 12px;border:1px solid #e5e7eb;">&#8377;{sma200:,.0f}</td></tr>
      <tr><td style="padding:8px 12px;border:1px solid #e5e7eb;color:#666;">Above SMA200</td>
          <td style="padding:8px 12px;border:1px solid #e5e7eb;color:#15803d;">{pct_above:+.1f}%</td></tr>
      <tr><td style="padding:8px 12px;border:1px solid #e5e7eb;color:#666;">Suggested Infusion</td>
          <td style="padding:8px 12px;border:1px solid #e5e7eb;font-weight:bold;">
            &#8377;{suggested_amount:,.0f}</td></tr>
    </table>
    <div style="margin:16px 0;padding:12px;background:#f0fdf4;border-radius:6px;
                border-left:4px solid #15803d;">
      <p style="margin:0;font-size:13px;color:#166534;">
        <strong>Action:</strong> Consider infusing &#8377;{suggested_amount:,.0f} into your
        Centurion Compounder portfolio to capitalize on the new bull phase.
        This is optional — your existing positions will continue to compound normally.
      </p>
    </div>
  </div>
  <div style="padding:12px 24px;background:#f3f4f6;font-size:12px;color:#9ca3af;text-align:center;">
    &copy; 2026 Centurion Capital LLC &mdash; R22 Bull-Run Capital Infusion
  </div>
</div></body></html>"""

        subject = f"Bull Run Alert — Infuse ₹{suggested_amount:,.0f} into Compounder ({date_str})"
        return self._send_html_email(subject, html, recipients=recipients)