from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Final

import pandas as pd

from app.analysis.indicators import calculate_indicators
from app.analysis.signal_engine import evaluate_signals
from app.analysis.wyckoff import detect_wyckoff_events
from app.config import Settings
from app.data.collector import StockCollector, backfill_start, resolve_fetch_range
from app.data.preprocessing import CollectionPreprocessingResult, preprocess_collection
from app.data.repository import AlertRecord, StockRepository
from app.notification.telegram_bot import (
    ALERT_TYPE_DAILY_SUMMARY,
    ALERT_TYPE_STOCK_SIGNAL,
    TelegramClient,
    TickerSummary,
    build_stock_alert,
    daily_summary_key,
    format_daily_summary,
    format_stock_alert,
    stock_alert_key,
)

__all__ = [
    "MODE_BACKFILL",
    "MODE_DAILY",
    "PipelineResult",
    "STATUS_FAILED",
    "STATUS_NO_NEW_SESSION",
    "STATUS_PARTIAL",
    "STATUS_SUCCESS",
    "StockPipeline",
    "decide_run_status",
    "run_backfill_pipeline",
    "run_daily_pipeline",
    "should_send_alert",
]

logger = logging.getLogger(__name__)

STATUS_SUCCESS: Final[str] = "SUCCESS"
STATUS_PARTIAL: Final[str] = "PARTIAL"
STATUS_FAILED: Final[str] = "FAILED"
STATUS_NO_NEW_SESSION: Final[str] = "NO_NEW_SESSION"

MODE_DAILY: Final[str] = "daily"
MODE_BACKFILL: Final[str] = "backfill"

DELIVERY_SENT: Final[str] = "SENT"
DELIVERY_FAILED: Final[str] = "FAILED"
DELIVERY_ALREADY_SENT: Final[str] = "ALREADY_SENT"
DELIVERY_ALREADY_ATTEMPTED: Final[str] = "ALREADY_ATTEMPTED"

LABEL_INSUFFICIENT: Final[str] = "INSUFFICIENT_DATA"
ALERT_LABELS: Final[frozenset[str]] = frozenset({"BULLISH_WATCH", "BEARISH_RISK"})
MAX_REASON_LENGTH: Final[int] = 300
MAX_CRASH_REASON_LENGTH: Final[int] = 1000


# ---------------------------------------------------------------------------
# Quy tắc thuần (không phụ thuộc DB hay mạng)
# ---------------------------------------------------------------------------


def decide_run_status(
    ticker_count: int, errors: int, missing: int, session_date: date | None
) -> str:
    
    if ticker_count > 0 and errors >= ticker_count:
        return STATUS_FAILED
    if session_date is None:
        return STATUS_PARTIAL if errors else STATUS_NO_NEW_SESSION
    return STATUS_PARTIAL if errors or missing else STATUS_SUCCESS


def should_send_alert(previous_label: str | None, label: str, has_new_event: bool) -> bool:
    
    if label == LABEL_INSUFFICIENT:
        return False
    return (label in ALERT_LABELS and label != previous_label) or has_new_event


# ---------------------------------------------------------------------------
# Kết quả và trạng thái nội bộ
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineResult:
    

    run_id: int
    mode: str
    status: str
    session_date: date | None
    tickers_ok: int
    tickers_failed: int
    rows_saved: int
    alerts_sent: int
    alerts_failed: int
    summary: str | None
    problems: Mapping[str, str]
    error_summary: str | None


@dataclass
class _TickerState:
    

    ticker: str
    previous_last: date | None
    last_date: date | None
    error: str | None = None
    rows_saved: int = 0
    latest_new: date | None = None
    indicators: pd.DataFrame | None = None
    signals: pd.DataFrame | None = None
    events: pd.DataFrame | None = None


@dataclass
class _Deliveries:
    

    sent: int = 0
    failed: int = 0
    summary: str | None = None
    notes: list[str] | None = None
    attempted_keys: set[str] = field(default_factory=set)

    def add_note(self, note: str) -> None:
        if self.notes is None:
            self.notes = []
        self.notes.append(note)


def _reason(exc: BaseException, limit: int = MAX_REASON_LENGTH) -> str:
    
    detail = " ".join(line.strip() for line in str(exc).splitlines() if line.strip())
    return f"{type(exc).__name__}: {detail}"[:limit]


def _row_at(frame: pd.DataFrame | None, when: date) -> pd.Series | None:
    """Return the row of ``frame`` dated ``when``, or None."""
    if frame is None or frame.empty:
        return None
    match = frame[frame["trading_date"] == when]
    return None if match.empty else match.iloc[0]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class StockPipeline:
   

    def __init__(
        self,
        settings: Settings,
        repository: StockRepository,
        collector: StockCollector,
        notifier: TelegramClient | None = None,
    ) -> None:
        self._settings = settings
        self._repo = repository
        self._collector = collector
        self._notifier = notifier
        self._rule = settings.signals.rule_version

    # -- điểm vào ------------------------------------------------------------

    def run_daily(self) -> PipelineResult:
        
        return self._run(MODE_DAILY, tuple(self._settings.tickers))

    def run_backfill(self, tickers: Sequence[str] | None = None) -> PipelineResult:
        
        chosen = self._choose_tickers(tickers)
        return self._run(MODE_BACKFILL, chosen)

    def _choose_tickers(self, tickers: Sequence[str] | None) -> tuple[str, ...]:
        if tickers is None:
            return tuple(self._settings.tickers)
        chosen = tuple(dict.fromkeys(item.strip().upper() for item in tickers if item.strip()))
        if not chosen:
            raise ValueError("Danh sách mã backfill rỗng.")
        unknown = [item for item in chosen if item not in self._settings.tickers]
        if unknown:
            raise ValueError(f"Mã không có trong cấu hình TICKERS: {unknown}")
        return chosen

    # -- khung một lượt chạy ----------------------------------------------------

    def _run(self, mode: str, tickers: tuple[str, ...]) -> PipelineResult:
        self._repo.check_connection()
        with self._repo.transaction() as conn:
            run_id = self._repo.start_pipeline_run(conn)
        logger.info("Pipeline %s: bắt đầu lượt chạy %d (%d mã).", mode, run_id, len(tickers))
        try:
            return self._execute(run_id, mode, tickers)
        except Exception as exc:
            self._record_crash(run_id, len(tickers), exc)
            raise

    def _record_crash(self, run_id: int, ticker_count: int, exc: Exception) -> None:
        
        logger.error("Pipeline: lượt chạy %d dừng vì lỗi: %s", run_id, _reason(exc))
        try:
            with self._repo.transaction() as conn:
                self._repo.finish_pipeline_run(
                    conn, run_id, status=STATUS_FAILED, session_date=None, tickers_ok=0,
                    tickers_failed=ticker_count,
                    error_summary=_reason(exc, MAX_CRASH_REASON_LENGTH),
                )
        except Exception:
            logger.exception("Pipeline: không ghi được trạng thái FAILED cho lượt chạy %d.", run_id)

    def _execute(self, run_id: int, mode: str, tickers: tuple[str, ...]) -> PipelineResult:
        daily = mode == MODE_DAILY
        notify = daily and self._notifier is not None
        if daily and self._notifier is None:
            logger.warning("Pipeline: không có Telegram client, chỉ phân tích và lưu.")
        self._settings.validate(require_telegram=notify)
        with self._repo.transaction() as conn:
            self._repo.sync_stocks(conn)

        today = self._collector.market_today()
        with self._repo.connect() as conn:
            stored = self._repo.get_last_trading_dates(conn, tickers)
        ranges = {
            ticker: (
                resolve_fetch_range(stored.get(ticker), today, self._settings.data)
                if daily
                else (backfill_start(today, self._settings.data.backfill_years), today)
            )
            for ticker in tickers
        }
        prepared = preprocess_collection(self._collector.collect(ranges), self._settings)
        self._log_rejections(prepared)

        states = {
            ticker: self._process_ticker(ticker, prepared, stored.get(ticker), ranges[ticker][0])
            for ticker in tickers
        }
        return self._finish(run_id, mode, tickers, states, notify)

    # -- một mã: một giao dịch --------------------------------------------------

    def _process_ticker(
        self,
        ticker: str,
        prepared: CollectionPreprocessingResult,
        previous_last: date | None,
        window_start: date,
    ) -> _TickerState:
        state = _TickerState(ticker, previous_last, last_date=previous_last)
        if ticker in prepared.failures:
            state.error = str(prepared.failures[ticker])
            return state
        frame = prepared.frames.get(ticker)
        report = prepared.reports.get(ticker)
        if frame is None:
            state.error = "nguồn không trả dữ liệu cho mã này"
            return state
        if frame.empty:
            if report is not None and report.rejected_rows > 0:
                state.error = f"toàn bộ {report.rejected_rows} dòng bị loại ở bước chuẩn hóa"
            return state  # không có phiên nào trong khoảng: không có gì để lưu

        try:
            self._save_and_analyse(state, frame, window_start)
        except Exception as exc:
            logger.exception("Pipeline: %s lỗi, đã rollback giao dịch của mã này.", ticker)
            state.error = _reason(exc)
            state.last_date, state.latest_new, state.rows_saved = previous_last, None, 0
            state.indicators = state.signals = state.events = None
        return state

    def _save_and_analyse(
        self, state: _TickerState, frame: pd.DataFrame, window_start: date
    ) -> None:
        
        ticker, settings = state.ticker, self._settings
        with self._repo.transaction() as conn:
            saved = self._repo.upsert_prices(conn, frame)
            history = self._repo.get_price_history(conn, ticker)
            if history.empty:
                raise ValueError("không đọc lại được lịch sử giá vừa lưu")
            last = history["trading_date"].iloc[-1]
            start = min(window_start, last)

            indicators = calculate_indicators(history, settings.indicators)
            events = detect_wyckoff_events(
                history, settings.wyckoff, settings.indicators, start_date=start
            )
            signals = evaluate_signals(indicators, events, settings, start_date=start)
            window = indicators[indicators["trading_date"] >= start]
            self._repo.upsert_indicators(conn, ticker, window, self._rule)
            self._repo.replace_wyckoff_events(conn, ticker, start, last, self._rule, events)
            self._repo.upsert_signal_results(conn, ticker, signals, self._rule)

        previous = state.previous_last
        fresh = [day for day in frame["trading_date"] if previous is None or day > previous]
        state.rows_saved, state.last_date = saved, last
        state.latest_new = max(fresh) if fresh else None
        state.indicators, state.signals, state.events = window, signals, events
        logger.info("Pipeline: %s lưu %d dòng, phiên cuối %s.", ticker, saved, last)

    def _log_rejections(self, prepared: CollectionPreprocessingResult) -> None:
        for ticker, report in prepared.reports.items():
            if report.rejected_rows:
                logger.warning("Pipeline: %s có %d dòng bị loại ở bước chuẩn hóa.",
                               ticker, report.rejected_rows)

    # -- kết thúc lượt chạy -----------------------------------------------------

    def _finish(
        self,
        run_id: int,
        mode: str,
        tickers: tuple[str, ...],
        states: dict[str, _TickerState],
        notify: bool,
    ) -> PipelineResult:
        errors = {t: s.error for t, s in states.items() if s.error is not None}
        deliveries = _Deliveries()
        missing: dict[str, str] = {}

        if mode == MODE_DAILY:
            advanced = [s.latest_new for s in states.values() if s.latest_new is not None]
            session_date = max(advanced) if advanced else None
            if session_date is not None:
                missing = {
                    t: f"không có nến phiên {session_date.isoformat()}"
                    for t, s in states.items() if s.error is None and s.last_date != session_date
                }
            status = decide_run_status(len(tickers), len(errors), len(missing), session_date)
            if notify:
                # Retry persisted alerts first. This snapshot contains only alerts from earlier
                # runs; _Deliveries prevents a key from being attempted twice in this run.
                self._retry_pending_alerts(deliveries)
                if session_date is not None:
                    self._notify(session_date, states, {**errors, **missing}, deliveries)
        else:
            stored = [s.last_date for s in states.values() if s.error is None and s.last_date]
            session_date = max(stored) if stored else None
            status = (
                STATUS_FAILED if errors and len(errors) >= len(tickers)
                else STATUS_PARTIAL if errors else STATUS_SUCCESS
            )

        problems = {**errors, **missing}
        notes = [f"{ticker}: {reason}" for ticker, reason in problems.items()]
        notes += deliveries.notes or []
        error_summary = "; ".join(notes) if notes else None
        tickers_failed = len(problems)
        with self._repo.transaction() as conn:
            self._repo.finish_pipeline_run(
                conn, run_id, status=status, session_date=session_date,
                tickers_ok=len(tickers) - tickers_failed, tickers_failed=tickers_failed,
                error_summary=error_summary,
            )
        logger.info("Pipeline %s: lượt chạy %d kết thúc %s (phiên %s, %d mã lỗi/thiếu).",
                    mode, run_id, status, session_date, tickers_failed)
        return PipelineResult(
            run_id=run_id, mode=mode, status=status, session_date=session_date,
            tickers_ok=len(tickers) - tickers_failed, tickers_failed=tickers_failed,
            rows_saved=sum(s.rows_saved for s in states.values()),
            alerts_sent=deliveries.sent, alerts_failed=deliveries.failed,
            summary=deliveries.summary, problems=problems, error_summary=error_summary,
        )

    # -- Telegram ---------------------------------------------------------------

    def _notify(
        self,
        session_date: date,
        states: dict[str, _TickerState],
        problems: Mapping[str, str],
        deliveries: _Deliveries,
    ) -> None:
        """Send the individual alerts of the session, then the summary (spec 9.3)."""
        summaries: list[TickerSummary] = []
        for ticker in self._settings.tickers:
            state = states.get(ticker)
            if state is None or state.error is not None or state.last_date != session_date:
                continue
            signal = _row_at(state.signals, session_date)
            if signal is None:
                continue
            events_today = self._events_on(state, session_date)
            score = None if pd.isna(signal["total_score"]) else int(signal["total_score"])
            summaries.append(TickerSummary(
                ticker, str(signal["signal_label"]), score,
                tuple(sorted(events_today["event_type"])),
            ))
            self._alert_ticker(ticker, state, signal, events_today, session_date, deliveries)

        if self._settings.telegram.send_daily_summary:
            text = format_daily_summary(session_date, summaries, problems)
            outcome = self._deliver(
                None, session_date, ALERT_TYPE_DAILY_SUMMARY,
                daily_summary_key(session_date, self._rule), text, deliveries,
            )
            if outcome != DELIVERY_ALREADY_ATTEMPTED:
                deliveries.summary = outcome
                if outcome == DELIVERY_FAILED:
                    deliveries.add_note("Telegram: bản tin tổng hợp gửi thất bại")

    @staticmethod
    def _events_on(state: _TickerState, when: date) -> pd.DataFrame:
        events = state.events
        if events is None or events.empty:
            return pd.DataFrame(columns=["event_type", "event_date", "support", "resistance",
                                         "volume_ratio", "evidence"])
        return events[events["event_date"] == when]

    def _alert_ticker(
        self,
        ticker: str,
        state: _TickerState,
        signal: pd.Series,
        events_today: pd.DataFrame,
        session_date: date,
        deliveries: _Deliveries,
    ) -> None:
        label = str(signal["signal_label"])
        with self._repo.connect() as conn:
            previous = self._repo.get_previous_signal_label(conn, ticker, session_date, self._rule)
        if not should_send_alert(previous, label, not events_today.empty):
            return
        try:
            row = _row_at(state.indicators, session_date)
            alert = build_stock_alert(ticker, session_date, row, signal, events_today, self._settings)
            text = format_stock_alert(alert)
        except Exception as exc:
            logger.exception("Pipeline: %s không lập được cảnh báo.", ticker)
            deliveries.failed += 1
            deliveries.add_note(f"{ticker}: không lập được cảnh báo ({_reason(exc)})")
            return
        outcome = self._deliver(
            ticker, session_date, ALERT_TYPE_STOCK_SIGNAL,
            stock_alert_key(ticker, session_date, self._rule), text, deliveries,
        )
        self._count(outcome, ticker, deliveries)

    def _retry_pending_alerts(self, deliveries: _Deliveries) -> None:
        
        with self._repo.connect() as conn:
            alerts = self._repo.get_pending_alerts(conn)

        for alert in alerts:
            if alert.dedup_key in deliveries.attempted_keys:
                continue
            deliveries.attempted_keys.add(alert.dedup_key)
            try:
                outcome = self._send(alert)
            except Exception as exc:
                logger.exception("Pipeline: lỗi khi gửi lại cảnh báo %s.", alert.dedup_key)
                outcome = DELIVERY_FAILED
                deliveries.add_note(f"{alert.dedup_key}: {_reason(exc)}")

            if alert.ticker is None:
                deliveries.summary = outcome
                if outcome == DELIVERY_FAILED:
                    deliveries.add_note("Telegram: bản tin tổng hợp gửi thất bại")
            else:
                self._count(outcome, alert.ticker, deliveries)

    @staticmethod
    def _count(outcome: str, ticker: str, deliveries: _Deliveries) -> None:
        if outcome == DELIVERY_SENT:
            deliveries.sent += 1
        elif outcome == DELIVERY_FAILED:
            deliveries.failed += 1
            deliveries.add_note(f"Telegram: cảnh báo {ticker} gửi thất bại")

    def _deliver(
        self,
        ticker: str | None,
        when: date,
        alert_type: str,
        key: str,
        text: str,
        deliveries: _Deliveries,
    ) -> str:
        
        if key in deliveries.attempted_keys:
            return DELIVERY_ALREADY_ATTEMPTED
        deliveries.attempted_keys.add(key)
        try:
            with self._repo.transaction() as conn:
                alert = self._repo.get_or_create_pending_alert(
                    conn, ticker=ticker, trading_date=when, alert_type=alert_type,
                    dedup_key=key, message=text,
                )
            if alert.is_sent:
                return DELIVERY_ALREADY_SENT
            return self._send(alert)
        except Exception:
            logger.exception("Pipeline: lỗi khi xử lý cảnh báo %s.", key)
            return DELIVERY_FAILED

    def _send(self, alert: AlertRecord) -> str:
        """Send a stored alert and record SENT or FAILED with the attempts used."""
        assert self._notifier is not None
        result = self._notifier.send_message(alert.message)
        with self._repo.transaction() as conn:
            if result.ok:
                self._repo.mark_alert_sent(conn, alert.id, result.message_id, result.attempts)
            else:
                self._repo.mark_alert_failed(
                    conn, alert.id, result.error or "không rõ lỗi", result.attempts
                )
        return DELIVERY_SENT if result.ok else DELIVERY_FAILED


# ---------------------------------------------------------------------------
# Điểm vào cho scheduler và dòng lệnh
# ---------------------------------------------------------------------------


def run_daily_pipeline(settings: Settings) -> PipelineResult:
    
    repository = StockRepository(settings)
    try:
        pipeline = StockPipeline(
            settings, repository, StockCollector(settings), TelegramClient(settings.telegram)
        )
        return pipeline.run_daily()
    finally:
        repository.close()


def run_backfill_pipeline(
    settings: Settings, tickers: Sequence[str] | None = None
) -> PipelineResult:
    
    repository = StockRepository(settings)
    try:
        return StockPipeline(settings, repository, StockCollector(settings)).run_backfill(tickers)
    finally:
        repository.close()
