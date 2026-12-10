from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.config import TICKER_PROFILES, Settings
from app.data.collector import OUTPUT_COLUMNS, PRICE_COLUMNS

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection, Engine

__all__ = [
    "ALERT_STATUS_FAILED",
    "ALERT_STATUS_PENDING",
    "ALERT_STATUS_SENT",
    "EVENT_COLUMNS",
    "FINAL_RUN_STATUSES",
    "INDICATOR_COLUMNS",
    "PRICE_HISTORY_COLUMNS",
    "RUN_STATUS_RUNNING",
    "SIGNAL_COLUMNS",
    "AlertRecord",
    "RepositoryError",
    "StockRepository",
]

logger = logging.getLogger(__name__)

# Cột nghiệp vụ của lịch sử giá mà các module phân tích dùng (spec 11.1).
PRICE_HISTORY_COLUMNS: Final[tuple[str, ...]] = (
    "trading_date", "open", "high", "low", "close", "volume",
)
INDICATOR_COLUMNS: Final[tuple[str, ...]] = (
    "ma20", "ma50", "rsi14", "macd", "macd_signal", "macd_histogram", "volume_ma20",
)
EVENT_COLUMNS: Final[tuple[str, ...]] = (
    "event_type", "event_date", "support", "resistance", "volume_ratio", "evidence",
)
SIGNAL_COLUMNS: Final[tuple[str, ...]] = (
    "trading_date", "total_score", "component_scores", "signal_label", "reasons",
)

ALERT_STATUS_PENDING: Final[str] = "PENDING"
ALERT_STATUS_SENT: Final[str] = "SENT"
ALERT_STATUS_FAILED: Final[str] = "FAILED"

RUN_STATUS_RUNNING: Final[str] = "RUNNING"
# Bốn trạng thái kết thúc của một lượt chạy (spec 3.2).
FINAL_RUN_STATUSES: Final[frozenset[str]] = frozenset(
    {"SUCCESS", "PARTIAL", "FAILED", "NO_NEW_SESSION"}
)

CONNECT_TIMEOUT_SECONDS: Final[int] = 10
MAX_ERROR_TEXT_LENGTH: Final[int] = 2000
# Token bot Telegram có dạng <số>:<chuỗi>; thông báo lỗi của requests thường chứa URL có token.
_TELEGRAM_TOKEN_PATTERN: Final = re.compile(r"\d{6,}:[A-Za-z0-9_-]{30,}")

# ---------------------------------------------------------------------------
# Câu lệnh SQL. Chỉ dùng cú pháp chuẩn + ON CONFLICT/RETURNING của PostgreSQL;
# các tham số truyền bằng :name, không nối giá trị vào chuỗi SQL.
# ---------------------------------------------------------------------------

_SQL_UPSERT_STOCKS: Final = """
INSERT INTO stocks (ticker, company_name, exchange, industry, is_active)
VALUES (:ticker, :company_name, :exchange, :industry, :is_active)
ON CONFLICT (ticker) DO UPDATE SET
    company_name = EXCLUDED.company_name,
    exchange = EXCLUDED.exchange,
    industry = EXCLUDED.industry,
    is_active = EXCLUDED.is_active
"""

_SQL_UPSERT_PRICES: Final = """
INSERT INTO stock_prices
    (ticker, trading_date, open, high, low, close, volume, source, fetched_at)
VALUES
    (:ticker, :trading_date, :open, :high, :low, :close, :volume, :source, :fetched_at)
ON CONFLICT (ticker, trading_date) DO UPDATE SET
    open = EXCLUDED.open,
    high = EXCLUDED.high,
    low = EXCLUDED.low,
    close = EXCLUDED.close,
    volume = EXCLUDED.volume,
    source = EXCLUDED.source,
    fetched_at = EXCLUDED.fetched_at
"""

_SQL_UPSERT_INDICATORS: Final = """
INSERT INTO technical_indicators
    (ticker, trading_date, ma20, ma50, rsi14, macd, macd_signal, macd_histogram,
     volume_ma20, rule_version)
VALUES
    (:ticker, :trading_date, :ma20, :ma50, :rsi14, :macd, :macd_signal, :macd_histogram,
     :volume_ma20, :rule_version)
ON CONFLICT (ticker, trading_date, rule_version) DO UPDATE SET
    ma20 = EXCLUDED.ma20,
    ma50 = EXCLUDED.ma50,
    rsi14 = EXCLUDED.rsi14,
    macd = EXCLUDED.macd,
    macd_signal = EXCLUDED.macd_signal,
    macd_histogram = EXCLUDED.macd_histogram,
    volume_ma20 = EXCLUDED.volume_ma20
"""

_SQL_DELETE_EVENTS: Final = """
DELETE FROM wyckoff_events
WHERE ticker = :ticker AND rule_version = :rule_version
  AND event_date BETWEEN :start_date AND :end_date
"""

_SQL_INSERT_EVENTS: Final = """
INSERT INTO wyckoff_events
    (ticker, event_date, event_type, support, resistance, volume_ratio, evidence,
     rule_version)
VALUES
    (:ticker, :event_date, :event_type, :support, :resistance, :volume_ratio,
     CAST(:evidence AS jsonb), :rule_version)
"""

_SQL_SELECT_EVENTS: Final = """
SELECT event_type, event_date, support, resistance, volume_ratio, evidence
FROM wyckoff_events
WHERE ticker = :ticker AND rule_version = :rule_version
  AND event_date BETWEEN :start_date AND :end_date
ORDER BY event_date, event_type
"""

_SQL_UPSERT_SIGNALS: Final = """
INSERT INTO signal_results
    (ticker, trading_date, total_score, component_scores, signal_label, reasons,
     rule_version)
VALUES
    (:ticker, :trading_date, :total_score, CAST(:component_scores AS jsonb),
     :signal_label, CAST(:reasons AS jsonb), :rule_version)
ON CONFLICT (ticker, trading_date, rule_version) DO UPDATE SET
    total_score = EXCLUDED.total_score,
    component_scores = EXCLUDED.component_scores,
    signal_label = EXCLUDED.signal_label,
    reasons = EXCLUDED.reasons
"""

_SQL_PREVIOUS_SIGNAL_LABEL: Final = """
SELECT signal_label
FROM signal_results
WHERE ticker = :ticker AND rule_version = :rule_version AND trading_date < :before_date
ORDER BY trading_date DESC
LIMIT 1
"""

_ALERT_COLUMNS: Final = (
    "id, ticker, trading_date, alert_type, dedup_key, status, message, attempt_count, "
    "telegram_message_id, sent_at, error_message"
)

_SQL_CREATE_PENDING_ALERT: Final = """
INSERT INTO alerts (ticker, trading_date, alert_type, dedup_key, status, message)
VALUES (:ticker, :trading_date, :alert_type, :dedup_key, 'PENDING', :message)
ON CONFLICT (dedup_key) DO NOTHING
"""

_SQL_SELECT_ALERT: Final = f"SELECT {_ALERT_COLUMNS} FROM alerts WHERE dedup_key = :dedup_key"

_SQL_MARK_ALERT_SENT: Final = """
UPDATE alerts
SET status = 'SENT', sent_at = CURRENT_TIMESTAMP, telegram_message_id = :telegram_message_id,
    attempt_count = attempt_count + :attempts, error_message = NULL
WHERE id = :alert_id AND status <> 'SENT'
"""

_SQL_MARK_ALERT_FAILED: Final = """
UPDATE alerts
SET status = 'FAILED', attempt_count = attempt_count + :attempts,
    error_message = :error_message
WHERE id = :alert_id AND status <> 'SENT'
"""

_SQL_START_RUN: Final = "INSERT INTO pipeline_runs (status) VALUES (:status) RETURNING id"

_SQL_FINISH_RUN: Final = """
UPDATE pipeline_runs
SET finished_at = CURRENT_TIMESTAMP, status = :status, session_date = :session_date,
    tickers_ok = :tickers_ok, tickers_failed = :tickers_failed,
    error_summary = :error_summary
WHERE id = :run_id
"""


class RepositoryError(RuntimeError):
    """A database operation failed (wraps SQLAlchemy errors) or a state check failed."""


@dataclass(frozen=True)
class AlertRecord:
    """One row of ``alerts``."""

    id: int
    ticker: str | None
    trading_date: date
    alert_type: str
    dedup_key: str
    status: str
    message: str
    attempt_count: int
    telegram_message_id: int | None
    sent_at: datetime | None
    error_message: str | None

    @property
    def is_sent(self) -> bool:
        
        return self.status == ALERT_STATUS_SENT


# ---------------------------------------------------------------------------
# Hàm hỗ trợ chuyển kiểu
# ---------------------------------------------------------------------------


def _native(value: object) -> object:
    
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    return value


def _as_date(value: object) -> date:
    
    if value is None or value is pd.NA or value is pd.NaT:
        raise ValueError("ngày bị thiếu.")
    if isinstance(value, datetime):  # gồm cả pd.Timestamp
        return value.date()
    if isinstance(value, date):
        return value
    raise ValueError(f"giá trị {value!r} không phải ngày.")


def _records(
    frame: pd.DataFrame, columns: Sequence[str], date_columns: Collection[str] = ()
) -> list[dict[str, object]]:
    
    records = frame.loc[:, list(columns)].to_dict("records")
    for record in records:
        for key, value in record.items():
            record[key] = _as_date(value) if key in date_columns else _native(value)
    return records


def _jsonable(value: object) -> object:
    
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Decimal):
        value = float(value)
    value = _native(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return value


def _to_json(value: object, default: str) -> str:
    
    if value is None or value is pd.NA:
        return default
    return json.dumps(_jsonable(value), ensure_ascii=False, allow_nan=False)


def _scrub(message: object, limit: int = MAX_ERROR_TEXT_LENGTH) -> str:
   
    cleaned = _TELEGRAM_TOKEN_PATTERN.sub("<token-đã-ẩn>", str(message))
    return cleaned[:limit]


def _repository_error(exc: SQLAlchemyError) -> RepositoryError:
    
    original = getattr(exc, "orig", None) or exc
    lines = str(original).strip().splitlines()
    detail = lines[0] if lines else type(original).__name__
    return RepositoryError(f"Lỗi CSDL ({type(exc).__name__}): {_scrub(detail, 400)}")


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], what: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{what} thiếu cột {missing}; cột hiện có: {list(frame.columns)}")


def _require_text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} không được để trống.")
    return value.strip()


def _frame_of(
    data: pd.DataFrame | Sequence[Mapping[str, object]], columns: Sequence[str]
) -> pd.DataFrame:
  
    if isinstance(data, pd.DataFrame):
        return data
    records = list(data)
    for index, record in enumerate(records):
        missing = [column for column in columns if column not in record]
        if missing:
            raise ValueError(f"bản ghi #{index} thiếu khóa {missing}.")
    return pd.DataFrame(records, columns=list(columns))


# ---------------------------------------------------------------------------
# Repository
# ---------------------------------------------------------------------------


class StockRepository:
   
    def __init__(self, settings: Settings, engine: Engine | None = None) -> None:
        self._settings = settings
        self._engine = (
            engine
            if engine is not None
            else create_engine(
                settings.database_url,
                pool_pre_ping=True,
                connect_args={"connect_timeout": CONNECT_TIMEOUT_SECONDS},
            )
        )

    # -- kết nối và giao dịch ------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[Connection]:
        
        try:
            with self._engine.begin() as conn:
                yield conn
        except SQLAlchemyError as exc:
            raise _repository_error(exc) from exc

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        
        try:
            with self._engine.connect() as conn:
                yield conn
        except SQLAlchemyError as exc:
            raise _repository_error(exc) from exc

    def check_connection(self) -> None:
        
        with self.connect() as conn:
            conn.execute(text("SELECT 1"))

    def close(self) -> None:
        
        self._engine.dispose()

    # -- stocks ---------------------------------------------------------------

    def sync_stocks(self, conn: Connection) -> int:
        
        records: list[dict[str, object]] = []
        for ticker in self._settings.tickers:
            profile = TICKER_PROFILES.get(ticker)
            records.append(
                {
                    "ticker": ticker,
                    "company_name": profile.company_name if profile else None,
                    "exchange": profile.exchange if profile else None,
                    "industry": profile.industry if profile else None,
                    "is_active": True,
                }
            )
        if records:
            conn.execute(text(_SQL_UPSERT_STOCKS), records)
        return len(records)

    # -- stock_prices -----------------------------------------------------------

    def upsert_prices(self, conn: Connection, frame: pd.DataFrame) -> int:
        
        _require_columns(frame, OUTPUT_COLUMNS, "DataFrame giá")
        if frame.empty:
            return 0
        if frame.duplicated(["ticker", "trading_date"]).any():
            raise ValueError(
                "DataFrame giá có (ticker, trading_date) trùng; chạy preprocessing trước."
            )
        records = _records(frame, OUTPUT_COLUMNS, date_columns=("trading_date",))
        conn.execute(text(_SQL_UPSERT_PRICES), records)
        return len(records)

    def get_last_trading_dates(
        self, conn: Connection, tickers: Iterable[str] | None = None
    ) -> dict[str, date]:
        
        sql = "SELECT ticker, MAX(trading_date) AS last_date FROM stock_prices"
        params: dict[str, object] = {}
        if tickers is not None:
            names = list(tickers)
            if not names:
                return {}
            params = {f"t{index}": name for index, name in enumerate(names)}
            sql += " WHERE ticker IN (" + ", ".join(f":{key}" for key in params) + ")"
        sql += " GROUP BY ticker"
        rows = conn.execute(text(sql), params).mappings().all()
        return {row["ticker"]: _as_date(row["last_date"]) for row in rows}

    def get_price_history(
        self,
        conn: Connection,
        ticker: str,
        *,
        end_date: date | None = None,
        last_n: int | None = None,
    ) -> pd.DataFrame:
        
        if last_n is not None and last_n < 1:
            raise ValueError("last_n phải >= 1.")
        params: dict[str, object] = {"ticker": _require_text(ticker, "ticker")}
        where = "WHERE ticker = :ticker"
        if end_date is not None:
            where += " AND trading_date <= :end_date"
            params["end_date"] = _as_date(end_date)
        columns = ", ".join(PRICE_HISTORY_COLUMNS)
        if last_n is None:
            sql = f"SELECT {columns} FROM stock_prices {where} ORDER BY trading_date"
        else:
            params["last_n"] = int(last_n)
            sql = (
                f"SELECT {columns} FROM ("
                f"SELECT {columns} FROM stock_prices {where} "
                "ORDER BY trading_date DESC LIMIT :last_n"
                ") AS recent ORDER BY trading_date"
            )
        rows = conn.execute(text(sql), params).mappings().all()
        frame = pd.DataFrame([dict(row) for row in rows], columns=list(PRICE_HISTORY_COLUMNS))
        for column in PRICE_COLUMNS:
            frame[column] = frame[column].astype("float64")
        frame["volume"] = frame["volume"].astype("Int64")
        frame["trading_date"] = frame["trading_date"].astype("object")
        return frame

    # -- technical_indicators ---------------------------------------------------

    def upsert_indicators(
        self, conn: Connection, ticker: str, frame: pd.DataFrame, rule_version: str
    ) -> int:
        
        symbol = _require_text(ticker, "ticker")
        version = _require_text(rule_version, "rule_version")
        _require_columns(frame, ("trading_date", *INDICATOR_COLUMNS), "DataFrame chỉ báo")
        if frame.empty:
            return 0
        if frame["trading_date"].duplicated().any():
            raise ValueError("DataFrame chỉ báo có trading_date trùng.")
        records = _records(
            frame, ("trading_date", *INDICATOR_COLUMNS), date_columns=("trading_date",)
        )
        for record in records:
            record["ticker"] = symbol
            record["rule_version"] = version
        conn.execute(text(_SQL_UPSERT_INDICATORS), records)
        return len(records)

    # -- wyckoff_events ---------------------------------------------------------

    def replace_wyckoff_events(
        self,
        conn: Connection,
        ticker: str,
        start_date: date,
        end_date: date,
        rule_version: str,
        events: pd.DataFrame | Sequence[Mapping[str, object]],
    ) -> int:
        
        symbol = _require_text(ticker, "ticker")
        version = _require_text(rule_version, "rule_version")
        start, end = _as_date(start_date), _as_date(end_date)
        if start > end:
            raise ValueError(f"start_date ({start}) đứng sau end_date ({end}).")

        frame = _frame_of(events, EVENT_COLUMNS)
        records: list[dict[str, object]] = []
        if not frame.empty:
            _require_columns(frame, EVENT_COLUMNS, "DataFrame sự kiện Wyckoff")
            records = _records(frame, EVENT_COLUMNS, date_columns=("event_date",))
            seen: set[tuple[date, object]] = set()
            for record in records:
                event_date = record["event_date"]
                if not start <= event_date <= end:  # type: ignore[operator]
                    raise ValueError(f"event_date {event_date} nằm ngoài khoảng {start}..{end}.")
                key = (event_date, record["event_type"])
                if key in seen:
                    raise ValueError(f"sự kiện trùng (event_date, event_type): {key}.")
                seen.add(key)  # type: ignore[arg-type]
                record["evidence"] = _to_json(record["evidence"], "{}")
                record["ticker"] = symbol
                record["rule_version"] = version

        conn.execute(
            text(_SQL_DELETE_EVENTS),
            {"ticker": symbol, "rule_version": version, "start_date": start, "end_date": end},
        )
        if records:
            conn.execute(text(_SQL_INSERT_EVENTS), records)
        return len(records)

    def get_wyckoff_events(
        self,
        conn: Connection,
        ticker: str,
        rule_version: str,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        
        params = {
            "ticker": _require_text(ticker, "ticker"),
            "rule_version": _require_text(rule_version, "rule_version"),
            "start_date": _as_date(start_date),
            "end_date": _as_date(end_date),
        }
        rows = conn.execute(text(_SQL_SELECT_EVENTS), params).mappings().all()
        frame = pd.DataFrame([dict(row) for row in rows], columns=list(EVENT_COLUMNS))
        for column in ("support", "resistance", "volume_ratio"):
            frame[column] = frame[column].astype("float64")
        return frame

    # -- signal_results ---------------------------------------------------------

    def upsert_signal_results(
        self,
        conn: Connection,
        ticker: str,
        results: pd.DataFrame | Sequence[Mapping[str, object]],
        rule_version: str,
    ) -> int:
        
        symbol = _require_text(ticker, "ticker")
        version = _require_text(rule_version, "rule_version")
        frame = _frame_of(results, SIGNAL_COLUMNS)
        if frame.empty:
            return 0
        _require_columns(frame, SIGNAL_COLUMNS, "DataFrame tín hiệu")
        if frame["trading_date"].duplicated().any():
            raise ValueError("DataFrame tín hiệu có trading_date trùng.")
        records = _records(frame, SIGNAL_COLUMNS, date_columns=("trading_date",))
        for record in records:
            record["total_score"] = self._whole_score(record["total_score"])
            record["component_scores"] = _to_json(record["component_scores"], "{}")
            record["reasons"] = _to_json(record["reasons"], "[]")
            record["ticker"] = symbol
            record["rule_version"] = version
        conn.execute(text(_SQL_UPSERT_SIGNALS), records)
        return len(records)

    @staticmethod
    def _whole_score(value: object) -> int | None:
        
        if value is None:
            return None
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError(f"total_score phải là số nguyên, nhận {value!r}.")
        return int(value)  # type: ignore[call-overload]

    def get_previous_signal_label(
        self, conn: Connection, ticker: str, before_date: date, rule_version: str
    ) -> str | None:
        
        params = {
            "ticker": _require_text(ticker, "ticker"),
            "rule_version": _require_text(rule_version, "rule_version"),
            "before_date": _as_date(before_date),
        }
        row = conn.execute(text(_SQL_PREVIOUS_SIGNAL_LABEL), params).mappings().first()
        return None if row is None else str(row["signal_label"])

    # -- alerts -----------------------------------------------------------------

    def get_or_create_pending_alert(
        self,
        conn: Connection,
        *,
        ticker: str | None,
        trading_date: date,
        alert_type: str,
        dedup_key: str,
        message: str,
    ) -> AlertRecord:
        
        key = _require_text(dedup_key, "dedup_key")
        params = {
            "ticker": ticker,
            "trading_date": _as_date(trading_date),
            "alert_type": _require_text(alert_type, "alert_type"),
            "dedup_key": key,
            "message": _require_text(message, "message"),
        }
        conn.execute(text(_SQL_CREATE_PENDING_ALERT), params)
        return self._read_alert(conn, key)

    def mark_alert_sent(
        self, conn: Connection, alert_id: int, telegram_message_id: int | None, attempts: int = 1
    ) -> None:
        
        self._require_attempts(attempts)
        result = conn.execute(
            text(_SQL_MARK_ALERT_SENT),
            {
                "alert_id": alert_id,
                "telegram_message_id": telegram_message_id,
                "attempts": attempts,
            },
        )
        self._require_one_row(result.rowcount, f"đánh dấu SENT cho alert id={alert_id}")

    def mark_alert_failed(
        self, conn: Connection, alert_id: int, error_message: str, attempts: int = 1
    ) -> None:
        
        self._require_attempts(attempts)
        result = conn.execute(
            text(_SQL_MARK_ALERT_FAILED),
            {"alert_id": alert_id, "error_message": _scrub(error_message), "attempts": attempts},
        )
        self._require_one_row(result.rowcount, f"đánh dấu FAILED cho alert id={alert_id}")

    def _read_alert(self, conn: Connection, dedup_key: str) -> AlertRecord:
        row = conn.execute(text(_SQL_SELECT_ALERT), {"dedup_key": dedup_key}).mappings().first()
        if row is None:
            raise RepositoryError(f"Không đọc lại được alert dedup_key={dedup_key!r}.")
        return AlertRecord(
            id=int(row["id"]),
            ticker=row["ticker"],
            trading_date=_as_date(row["trading_date"]),
            alert_type=row["alert_type"],
            dedup_key=row["dedup_key"],
            status=row["status"],
            message=row["message"],
            attempt_count=int(row["attempt_count"]),
            telegram_message_id=row["telegram_message_id"],
            sent_at=row["sent_at"],
            error_message=row["error_message"],
        )

    @staticmethod
    def _require_attempts(attempts: int) -> None:
        if attempts < 1:
            raise ValueError("attempts phải >= 1.")

    @staticmethod
    def _require_one_row(rowcount: int, action: str) -> None:
        if rowcount != 1:
            raise RepositoryError(f"Không thể {action}: alert không tồn tại hoặc đã SENT.")

    # -- pipeline_runs ----------------------------------------------------------

    def start_pipeline_run(self, conn: Connection) -> int:
       
        return int(conn.execute(text(_SQL_START_RUN), {"status": RUN_STATUS_RUNNING}).scalar_one())

    def finish_pipeline_run(
        self,
        conn: Connection,
        run_id: int,
        *,
        status: str,
        session_date: date | None,
        tickers_ok: int,
        tickers_failed: int,
        error_summary: str | None = None,
    ) -> None:
        
        if status not in FINAL_RUN_STATUSES:
            raise ValueError(
                f"status {status!r} không hợp lệ; chọn một trong {sorted(FINAL_RUN_STATUSES)}."
            )
        if tickers_ok < 0 or tickers_failed < 0:
            raise ValueError("tickers_ok và tickers_failed không được âm.")
        result = conn.execute(
            text(_SQL_FINISH_RUN),
            {
                "run_id": run_id,
                "status": status,
                "session_date": None if session_date is None else _as_date(session_date),
                "tickers_ok": tickers_ok,
                "tickers_failed": tickers_failed,
                "error_summary": None if error_summary is None else _scrub(error_summary, 4000),
            },
        )
        self._require_one_row(result.rowcount, f"đóng pipeline_runs id={run_id}")
