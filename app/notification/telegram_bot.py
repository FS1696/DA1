"""Telegram notifications: message formatting and sending (deployment spec sections 9.3 and 10).

Responsibility (spec section 11): format and send Telegram messages with timeout and retry, and
report the outcome (status and message_id). It never touches the database and never decides
*whether* to alert; the pipeline owns that: it creates or reads the alert as PENDING through the
repository, calls ``TelegramClient.send_message`` and then records the ``SendResult`` with
``mark_alert_sent`` or ``mark_alert_failed``::

    key = stock_alert_key(ticker, trading_date, rule_version)
    alert = repo.get_or_create_pending_alert(conn, ..., dedup_key=key, message=text)
    if not alert.is_sent:
        result = client.send_message(alert.message)
        if result.ok:
            repo.mark_alert_sent(conn, alert.id, result.message_id, result.attempts)
        else:
            repo.mark_alert_failed(conn, alert.id, result.error, result.attempts)

Sending rules (spec 6.1 and 10.2):

* a message counts as sent only when Telegram answers HTTP 200 and the payload has ``ok`` true;
* network errors, timeouts and HTTP 5xx are retried at most ``max_retries`` times with an
  exponential backoff; HTTP 429 waits for the ``retry_after`` Telegram asks for, which takes
  priority over the backoff and has no upper limit of its own (the number of retries is what
  is bounded, so a run never retries forever);
* any other 4xx (wrong token, chat not found, ...) is final and is not retried;
* consecutive sends are at least ``min_interval_seconds`` apart;
* delivery problems are returned in ``SendResult``, never raised.

The bot token is never written to a log or to an error text: ``requests`` puts the full URL
(with the token) in many of its exception messages, so every text is scrubbed first.

Telegram's API has no idempotency key for ``sendMessage``: if the app stops after Telegram accepted
a message but before the database says SENT, a retry can send a duplicate (spec 9.3).
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Final

import pandas as pd
import requests

from app.analysis.signal_engine import COMPONENTS, LABELS
from app.analysis.wyckoff import SOS, SOW, SPRING, UTAD
from app.config import ConfigError, Settings, TelegramSettings, get_settings

__all__ = [
    "ALERT_TYPE_DAILY_SUMMARY",
    "ALERT_TYPE_STOCK_SIGNAL",
    "DISCLAIMER",
    "MAX_MESSAGE_LENGTH",
    "SendResult",
    "StockAlert",
    "TelegramClient",
    "TickerSummary",
    "WyckoffNote",
    "build_stock_alert",
    "daily_summary_key",
    "format_daily_summary",
    "format_stock_alert",
    "format_test_message",
    "stock_alert_key",
]

logger = logging.getLogger(__name__)

API_BASE_URL: Final[str] = "https://api.telegram.org"
# Giới hạn cứng của Telegram Bot API cho một tin nhắn văn bản.
MAX_MESSAGE_LENGTH: Final[int] = 4096
MAX_ERROR_LENGTH: Final[int] = 500

ALERT_TYPE_STOCK_SIGNAL: Final[str] = "STOCK_SIGNAL"
ALERT_TYPE_DAILY_SUMMARY: Final[str] = "DAILY_SUMMARY"

# Mẫu tin nhắn mục 10.3. Câu "Các số liệu trong mẫu chỉ minh họa..." là chú thích của tài liệu
# về cái mẫu, không thuộc tin nhắn thật nên không đưa vào đây.
DISCLAIMER: Final[str] = (
    "Lưu ý: Đây là tín hiệu hỗ trợ quan sát, không phải khuyến nghị đầu tư."
)
COMPONENT_NAMES: Final[Mapping[str, str]] = {
    "trend": "Trend MA", "macd": "MACD", "rsi": "RSI", "wyckoff": "Wyckoff", "volume": "Volume",
}
SENDABLE_LABELS: Final[frozenset[str]] = frozenset({"BULLISH_WATCH", "BEARISH_RISK", "NEUTRAL"})
BULLISH_EVENTS: Final[frozenset[str]] = frozenset({SPRING, SOS})
BEARISH_EVENTS: Final[frozenset[str]] = frozenset({UTAD, SOW})
FLAG_PREFIX: Final[str] = "Cờ "
# Hậu tố giải thích trong dòng cờ của signal_engine; tin nhắn chỉ cần phần số liệu.
_FLAG_NOTE: Final = re.compile(r"\s*\(chỉ để theo dõi[^)]*\)\s*$")
_TOKEN_PATTERN: Final = re.compile(r"(?:bot)?\d{6,}:[A-Za-z0-9_-]{20,}")
_REDACTED: Final[str] = "<token-đã-ẩn>"


# ---------------------------------------------------------------------------
# Khóa chống gửi lặp (mục 9.3)
# ---------------------------------------------------------------------------


def stock_alert_key(ticker: str, trading_date: date, rule_version: str) -> str:
    """Dedup key of an individual alert: ``ticker|trading_date|STOCK_SIGNAL|rule_version``."""
    return f"{ticker}|{trading_date.isoformat()}|{ALERT_TYPE_STOCK_SIGNAL}|{rule_version}"


def daily_summary_key(session_date: date, rule_version: str) -> str:
    """Dedup key of the end-of-day summary: ``DAILY_SUMMARY|session_date|rule_version``."""
    return f"{ALERT_TYPE_DAILY_SUMMARY}|{session_date.isoformat()}|{rule_version}"


# ---------------------------------------------------------------------------
# Dữ liệu đầu vào của tin nhắn
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WyckoffNote:
    """One Wyckoff candidate of the session, as shown in the message."""

    event_type: str
    support: float
    resistance: float
    volume_ratio: float | None


@dataclass(frozen=True)
class StockAlert:
    """Everything an individual alert message shows for one ticker and one session."""

    ticker: str
    trading_date: date
    label: str
    total_score: int
    max_score: int
    open_price: float
    close: float
    volume: float
    ma20: float
    ma50: float
    rsi14: float
    macd: float
    macd_signal: float
    component_scores: Mapping[str, int]
    events: tuple[WyckoffNote, ...] = ()
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class TickerSummary:
    """One ticker line of the end-of-day summary."""

    ticker: str
    label: str
    total_score: int | None
    events: tuple[str, ...] = ()


@dataclass(frozen=True)
class SendResult:
    """Outcome of ``TelegramClient.send_message``, ready for the repository.

    ok: Telegram accepted the message (HTTP 200 and ``ok`` true).
    attempts: HTTP calls made, to be added to ``alerts.attempt_count``.
    message_id: Telegram message id when ok (may be None if Telegram did not return one).
    status_code: last HTTP status, None if no response arrived (timeout, connection error).
    error: when not ok, a short text without the bot token.
    """

    ok: bool
    attempts: int
    message_id: int | None = None
    status_code: int | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Định dạng tin nhắn
# ---------------------------------------------------------------------------


def _signed(score: int) -> str:
    return f"{score:+d}" if score else "0"


def _fit(text: str) -> str:
    """Cut ``text`` to Telegram's length limit (an over-long message is rejected for good)."""
    if len(text) <= MAX_MESSAGE_LENGTH:
        return text
    return text[: MAX_MESSAGE_LENGTH - 1].rstrip() + "…"


def _evidence(note: WyckoffNote) -> str:
    ratio = (
        f"; Volume / VMA20 = {note.volume_ratio:.2f}"
        if note.volume_ratio is not None and math.isfinite(note.volume_ratio)
        else ""
    )
    if note.event_type == SPRING:
        return "Low xuyên support nhưng Close trở lại trên support"
    if note.event_type == SOS:
        return f"Close vượt resistance{ratio}"
    if note.event_type == UTAD:
        return "High vượt resistance nhưng Close dưới resistance"
    return f"Close thủng support{ratio}"


def format_stock_alert(alert: StockAlert) -> str:
    """Return the individual alert message of spec 10.3 (plain text, one message per ticker).

    All Wyckoff candidates of the session are listed in the same message (spec 9.3). The
    sample's closing sentence about example numbers belongs to the document, not to the message.
    """
    lines = [
        f"[BANK STOCK ALERT] {alert.ticker} | {alert.trading_date.isoformat()}",
        "",
        f"Signal: {alert.label} | Score: {_signed(alert.total_score)} / +{alert.max_score}",
        f"Open: {alert.open_price:.2f} | Close: {alert.close:.2f} nghìn đồng"
        f" | Volume: {alert.volume:,.0f} cp",
        f"MA20: {alert.ma20:.2f} | MA50: {alert.ma50:.2f}",
        f"RSI14: {alert.rsi14:.1f} | MACD: {alert.macd:.2f} | Signal: {alert.macd_signal:.2f}",
    ]
    if alert.events:
        lines.append("Wyckoff: " + ", ".join(note.event_type for note in alert.events))
        if len(alert.events) == 1:
            lines.append(f"Evidence: {_evidence(alert.events[0])}")
        else:
            lines.append("Evidence: " + " | ".join(
                f"{note.event_type}: {_evidence(note)}" for note in alert.events))
    else:
        lines.append("Wyckoff: không có candidate")
    lines.append("Reason: " + "; ".join(
        f"{COMPONENT_NAMES[name]} {_signed(alert.component_scores[name])}" for name in COMPONENTS))
    if alert.flags:
        lines.append("Cờ: " + "; ".join(alert.flags))
    lines += ["", DISCLAIMER]
    return _fit("\n".join(lines))


def format_daily_summary(
    session_date: date,
    summaries: Sequence[TickerSummary],
    problems: Mapping[str, str] | None = None,
) -> str:
    """Return the end-of-day summary: one independent message per session (spec 9.3).

    summaries: the tickers that have a signal for ``session_date`` (any label).
    problems: ticker -> reason for the tickers without a candle for the session or that failed
        (spec 3.3: the summary names them).
    """
    problems = problems or {}
    lines = [
        f"[BANK STOCK DAILY SUMMARY] {session_date.isoformat()}",
        "",
        f"Phiên: {session_date.isoformat()} | Theo dõi: {len(summaries) + len(problems)} mã",
    ]
    for label in LABELS:
        members = [item for item in summaries if item.label == label]
        if not members:
            continue
        shown = ", ".join(
            item.ticker
            if item.total_score is None
            else f"{item.ticker} {_signed(item.total_score)}"
            for item in members
        )
        lines.append(f"{label} ({len(members)}): {shown}")
    candidates = [f"{item.ticker} {', '.join(item.events)}" for item in summaries if item.events]
    if candidates:
        lines.append("Wyckoff candidate: " + "; ".join(candidates))
    if problems:
        shown_problems = "; ".join(
            f"{ticker} - {reason[:120]}" for ticker, reason in problems.items()
        )
        lines.append(f"Thiếu nến hoặc lỗi ({len(problems)}): {shown_problems}")
    lines += ["", DISCLAIMER]
    return _fit("\n".join(lines))


def format_test_message(moment: datetime) -> str:
    """Return the sample message for the first connection test (spec 10.1, step 4)."""
    return _fit("\n".join([
        f"[BANK STOCK ALERT] TEST | {moment:%Y-%m-%d %H:%M}",
        "",
        "Đây là tin nhắn kiểm thử kết nối Telegram, không phải tín hiệu thị trường.",
    ]))


# ---------------------------------------------------------------------------
# Dựng StockAlert từ kết quả của các module phân tích
# ---------------------------------------------------------------------------


def _finite(row: Mapping[str, object], names: Sequence[str]) -> dict[str, float]:
    values: dict[str, float] = {}
    for name in names:
        number = pd.to_numeric(pd.Series([row[name]]), errors="coerce").iloc[0]
        if not math.isfinite(float(number)):
            raise ValueError(f"giá trị {name} thiếu hoặc không hữu hạn: không thể lập tin nhắn.")
        values[name] = float(number)
    return values


def build_stock_alert(
    ticker: str,
    trading_date: date,
    indicators_row: Mapping[str, object],
    signal_row: Mapping[str, object],
    events: pd.DataFrame,
    settings: Settings,
) -> StockAlert:
    """Build the alert of one ticker and session from the analysis results.

    indicators_row: the session's row of ``calculate_indicators`` (open, close, volume, ma20, ma50,
        rsi14, macd, macd_signal).
    signal_row: the session's row of ``evaluate_signals`` (signal_label, total_score,
        component_scores, reasons).
    events: output of ``detect_wyckoff_events`` (any dates; only those dated ``trading_date`` are
        used). May be empty.
    settings: gives the maximum score (the sum of the five weights).
    Raises ValueError for an INSUFFICIENT_DATA session (no alert is sent for it), a missing
    score, or a missing or non-finite number.
    """
    label = str(signal_row["signal_label"])
    if label not in SENDABLE_LABELS:
        raise ValueError(f"không lập cảnh báo cho nhãn {label}.")
    if pd.isna(signal_row["total_score"]):
        raise ValueError("total_score bị thiếu: không thể lập tin nhắn.")
    values = _finite(
        indicators_row,
        ("open", "close", "volume", "ma20", "ma50", "rsi14", "macd", "macd_signal"),
    )

    notes: list[WyckoffNote] = []
    if not events.empty:
        for event in events.itertuples(index=False):
            if event.event_date != trading_date:
                continue
            ratio = float(event.volume_ratio)
            notes.append(WyckoffNote(
                event_type=str(event.event_type), support=float(event.support),
                resistance=float(event.resistance),
                volume_ratio=ratio if math.isfinite(ratio) else None))
    types = {note.event_type for note in notes}
    flags = [
        _FLAG_NOTE.sub("", str(line)[len(FLAG_PREFIX):])
        for line in signal_row["reasons"] if str(line).startswith(FLAG_PREFIX)
    ]
    if types & BULLISH_EVENTS and types & BEARISH_EVENTS:
        flags.append("xung đột Wyckoff giữa các candidate trái chiều (điểm Wyckoff = 0)")

    weights = settings.signals
    return StockAlert(
        ticker=ticker, trading_date=trading_date, label=label,
        total_score=int(signal_row["total_score"]),
        max_score=sum(int(getattr(weights, f"{name}_weight")) for name in COMPONENTS),
        open_price=values["open"], close=values["close"], volume=values["volume"],
        ma20=values["ma20"], ma50=values["ma50"], rsi14=values["rsi14"],
        macd=values["macd"], macd_signal=values["macd_signal"],
        component_scores=dict(signal_row["component_scores"]),
        events=tuple(sorted(notes, key=lambda note: note.event_type)), flags=tuple(flags),
    )


# ---------------------------------------------------------------------------
# Gửi tin
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Attempt:
    """Result of one HTTP call: success, or a failure that may be retried after ``delay``."""

    success: bool
    retryable: bool = False
    message_id: int | None = None
    status_code: int | None = None
    error: str | None = None
    delay: float | None = None


class TelegramClient:
    """Send plain-text messages to one Telegram chat with timeout, retry and spacing.

    settings: token, chat id, timeout, retries, backoff and spacing (``TelegramSettings``).
    session: object with ``post(url, json=..., timeout=...)``; a ``requests.Session`` by default.
    sleep, monotonic: injected so tests run without real waiting.
    """

    def __init__(
        self,
        settings: TelegramSettings,
        session: object | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not settings.bot_token.strip() or not settings.chat_id.strip():
            raise ValueError("TELEGRAM_BOT_TOKEN và TELEGRAM_CHAT_ID phải được cấu hình.")
        self._settings = settings
        self._token = settings.bot_token.strip()
        self._chat_id = settings.chat_id.strip()
        self._session = session if session is not None else requests.Session()
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_attempt_at: float | None = None

    def send_message(self, text: str) -> SendResult:
        """Send ``text``; return the outcome instead of raising on delivery problems.

        Raises ValueError only for an empty text. A text over Telegram's limit is cut first.
        """
        body = text.strip()
        if not body:
            raise ValueError("Nội dung tin nhắn rỗng.")
        body = _fit(body)
        max_attempts = self._settings.max_retries + 1
        attempts = 0
        while True:
            attempts += 1
            self._wait_for_interval()
            attempt = self._post_once(body)
            if attempt.success:
                logger.info("Telegram: gửi thành công (message_id=%s, %d lần gọi).",
                            attempt.message_id, attempts)
                return SendResult(True, attempts, attempt.message_id, attempt.status_code)
            if not attempt.retryable or attempts >= max_attempts:
                logger.error("Telegram: gửi thất bại sau %d lần gọi: %s", attempts, attempt.error)
                return SendResult(False, attempts, None, attempt.status_code, attempt.error)
            delay = (
                attempt.delay
                if attempt.delay is not None
                else self._settings.retry_backoff_seconds * 2 ** (attempts - 1)
            )
            logger.warning("Telegram: lỗi tạm thời (%s), thử lại lần %d/%d sau %.1f giây.",
                           attempt.error, attempts, max_attempts, delay)
            self._sleep(delay)

    # -- một lần gọi HTTP -------------------------------------------------------

    def _wait_for_interval(self) -> None:
        """Keep ``min_interval_seconds`` between the end of one call and the start of the next."""
        if self._last_attempt_at is None:
            return
        wait = self._settings.min_interval_seconds - (self._monotonic() - self._last_attempt_at)
        if wait > 0:
            self._sleep(wait)

    def _clean(self, message: object) -> str:
        """Return ``message`` without the bot token, cut to a safe length."""
        cleaned = str(message).replace(self._token, _REDACTED)
        return _TOKEN_PATTERN.sub(_REDACTED, cleaned)[:MAX_ERROR_LENGTH]

    def _post_once(self, body: str) -> _Attempt:
        url = f"{API_BASE_URL}/bot{self._token}/sendMessage"
        try:
            response = self._session.post(
                url,
                json={"chat_id": self._chat_id, "text": body},
                timeout=self._settings.timeout_seconds,
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            error = f"{type(exc).__name__}: {self._clean(exc)}"
            return _Attempt(False, retryable=True, error=error)
        except requests.exceptions.RequestException as exc:
            error = f"{type(exc).__name__}: {self._clean(exc)}"
            return _Attempt(False, error=error)
        finally:
            self._last_attempt_at = self._monotonic()
        return self._interpret(response)

    def _interpret(self, response: object) -> _Attempt:
        status = int(response.status_code)  # type: ignore[attr-defined]
        try:
            payload = response.json()  # type: ignore[attr-defined]
        except ValueError:
            payload = {}
        payload = payload if isinstance(payload, dict) else {}
        description = self._clean(payload.get("description") or "")
        detail = f"HTTP {status}" + (f": {description}" if description else "")

        if status == 200:
            if payload.get("ok") is True:
                result = payload.get("result")
                message_id = result.get("message_id") if isinstance(result, dict) else None
                return _Attempt(True, message_id=message_id, status_code=status)
            error = f"{detail} nhưng payload không có ok=true"
            return _Attempt(False, status_code=status, error=error)
        if status == 429:
            # Mục 10.2: tuân thủ retry_after và ưu tiên nó hơn backoff. Đặc tả không đặt mức chờ tối
            # đa, chỉ giới hạn số lần retry (max_retries), nên không tự thêm giới hạn thời gian chờ.
            retry_after = self._retry_after(payload, getattr(response, "headers", {}) or {})
            return _Attempt(
                False, retryable=True, status_code=status, error=detail, delay=retry_after
            )
        if status >= 500:
            return _Attempt(False, retryable=True, status_code=status, error=detail)
        return _Attempt(False, status_code=status, error=detail)

    @staticmethod
    def _retry_after(payload: dict, headers: Mapping[str, str]) -> float | None:
        """Seconds Telegram asks to wait: JSON ``parameters.retry_after`` first, then the header."""
        parameters = payload.get("parameters")
        candidates = [parameters.get("retry_after") if isinstance(parameters, dict) else None,
                      headers.get("Retry-After")]
        for candidate in candidates:
            try:
                value = float(candidate)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value >= 0:
                return value
        return None


# ---------------------------------------------------------------------------
# Gửi tin thử với cấu hình thật
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Send one test message to the configured chat (spec 10.1, step 4)."""
    parser = argparse.ArgumentParser(description="Gửi tin nhắn thử tới nhóm Telegram đã cấu hình.")
    parser.parse_args(argv)
    try:
        settings = get_settings()
        settings.validate()
    except ConfigError as exc:
        print(exc)
        return 2
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    client = TelegramClient(settings.telegram)
    result = client.send_message(format_test_message(datetime.now(settings.tzinfo)))
    if result.ok:
        print(f"Đã gửi tin thử (message_id={result.message_id}, {result.attempts} lần gọi).")
        return 0
    print(f"Gửi tin thử thất bại sau {result.attempts} lần gọi: {result.error}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
