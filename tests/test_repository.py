from __future__ import annotations

import dataclasses
import json
import os
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.config import TICKER_PROFILES, load_settings
from app.data.collector import OUTPUT_COLUMNS
from app.data.repository import (
    EVENT_COLUMNS,
    PRICE_HISTORY_COLUMNS,
    RepositoryError,
    StockRepository,
)

TEST_URL = os.environ.get("TEST_DATABASE_URL", "")
TICKERS = ("ZT1", "ZT2", "ZT3")
RULE = "vtest"
START = date(2026, 2, 2)
A_KEY = "ZT1|2026-02-05|STOCK_SIGNAL|vtest"
S_KEY = "DAILY_SUMMARY|2026-02-05|vtest"
ALERT_KEYS = (A_KEY, S_KEY)


def day(offset: int) -> date:
    return START + timedelta(days=offset)


def make_settings():
    url = TEST_URL or "postgresql+psycopg://user:password@localhost:5432/unused"
    base = load_settings({"DATABASE_URL": url, "FHSC_API_KEY": "unused"})
    return dataclasses.replace(base, tickers=TICKERS)


def price_frame(ticker: str, n: int = 5, start: date = START, base: float = 25.0) -> pd.DataFrame:
    
    rows = []
    for i in range(n):
        close = round(base + i * 0.1, 2)
        rows.append(
            {
                "ticker": ticker,
                "trading_date": start + timedelta(days=i),
                "open": round(close - 0.1, 2),
                "high": round(close + 0.3, 2),
                "low": round(close - 0.3, 2),
                "close": close,
                "volume": 1000 + i,
                "source": "vnstock:fhsc",
                "fetched_at": pd.Timestamp("2026-02-20T09:00:00Z"),
            }
        )
    frame = pd.DataFrame(rows, columns=list(OUTPUT_COLUMNS))
    frame["volume"] = frame["volume"].astype("Int64")
    return frame


def event(when: date, kind: str = "SOS_CANDIDATE", support: float = 24.0,
          resistance: float = 26.0, ratio: float | None = 1.6) -> dict[str, object]:
    return {
        "event_type": kind, "event_date": when, "support": support, "resistance": resistance,
        "volume_ratio": ratio, "evidence": {"close": 26.4, "window": 50},
    }


class Recorder:
    

    def __init__(self, rowcount: int = 1) -> None:
        self.calls: list[tuple[str, object]] = []
        self.rowcount = rowcount

    def execute(self, clause, params=None):
        self.calls.append((str(clause), params))
        return SimpleNamespace(rowcount=self.rowcount)


class BrokenEngine:
    

    def connect(self):
        raise SQLAlchemyError("connection refused")

    def begin(self):
        raise SQLAlchemyError("connection refused")

    def dispose(self):
        pass


def offline_repo() -> StockRepository:
    return StockRepository(make_settings(), engine=BrokenEngine())


# ===========================================================================
# Không cần cơ sở dữ liệu
# ===========================================================================


def test_database_errors_become_repository_errors():
    repo = offline_repo()
    with pytest.raises(RepositoryError, match="connection refused"):
        repo.check_connection()
    with pytest.raises(RepositoryError, match="Lỗi CSDL"):
        with repo.transaction():
            pass


def test_price_parameters_are_plain_python_types():
    rec = Recorder()
    assert offline_repo().upsert_prices(rec, price_frame("ZT1", 2)) == 2
    sql, params = rec.calls[0]
    assert "ON CONFLICT (ticker, trading_date) DO UPDATE" in sql
    for record in params:
        assert type(record["ticker"]) is str
        assert type(record["trading_date"]) is date
        assert all(type(record[c]) is float for c in ("open", "high", "low", "close"))
        assert type(record["volume"]) is int
        assert type(record["fetched_at"]) is datetime and record["fetched_at"].tzinfo is not None


def test_nan_and_inf_are_written_as_null():
    frame = pd.DataFrame(
        {
            "trading_date": [day(0), day(1), day(2)],
            "ma20": [np.nan, 25.0, np.inf],
            "ma50": [np.nan, np.nan, np.nan],
            "rsi14": [np.nan, 50.0, 60.0],
            "macd": [np.nan, 0.1, -np.inf],
            "macd_signal": [np.nan, np.nan, 0.2],
            "macd_histogram": [np.nan, np.nan, 0.1],
            "volume_ma20": [np.nan, np.nan, 1000.5],
        }
    )
    rec = Recorder()
    assert offline_repo().upsert_indicators(rec, "ZT1", frame, RULE) == 3
    first, second, third = rec.calls[0][1]
    assert first["ma20"] is None and first["rsi14"] is None
    assert second["ma20"] == 25.0 and type(second["ma20"]) is float
    assert third["ma20"] is None and third["macd"] is None
    assert first["ticker"] == "ZT1" and first["rule_version"] == RULE


def test_signal_parameters_are_json_and_whole_scores():
    rows = [
        {"trading_date": day(0), "total_score": 5, "signal_label": "BULLISH_WATCH",
         "component_scores": {"trend": np.int64(2), "macd": 1.0, "rsi": float("nan")},
         "reasons": ["MA20 > MA50", np.str_("Spring")]},
        {"trading_date": day(1), "total_score": None, "signal_label": "INSUFFICIENT_DATA",
         "component_scores": None, "reasons": None},
    ]
    rec = Recorder()
    assert offline_repo().upsert_signal_results(rec, "ZT1", rows, RULE) == 2
    first, second = rec.calls[0][1]
    assert first["total_score"] == 5 and type(first["total_score"]) is int
    assert json.loads(first["component_scores"]) == {"trend": 2, "macd": 1.0, "rsi": None}
    assert json.loads(first["reasons"]) == ["MA20 > MA50", "Spring"]
    assert second["total_score"] is None
    assert second["component_scores"] == "{}" and second["reasons"] == "[]"
    rows[0]["total_score"] = 5.5
    with pytest.raises(ValueError, match="số nguyên"):
        offline_repo().upsert_signal_results(Recorder(), "ZT1", rows[:1], RULE)


def test_invalid_input_is_rejected_before_touching_the_database():
    repo, rec = offline_repo(), Recorder()
    frame = price_frame("ZT1", 2)
    with pytest.raises(ValueError, match="source"):
        repo.upsert_prices(rec, frame.drop(columns=["source"]))
    with pytest.raises(ValueError, match="trùng"):
        repo.upsert_prices(rec, pd.concat([frame, frame.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError, match="trading_date"):
        repo.upsert_indicators(rec, "ZT1", pd.DataFrame({"ma20": [1.0]}), RULE)
    with pytest.raises(ValueError):
        repo.get_price_history(rec, "ZT1", last_n=0)
    with pytest.raises(ValueError):
        repo.get_price_history(rec, "  ")
    with pytest.raises(ValueError, match="đứng sau"):
        repo.replace_wyckoff_events(rec, "ZT1", day(5), day(1), RULE, [])
    with pytest.raises(ValueError, match="ngoài khoảng"):
        repo.replace_wyckoff_events(rec, "ZT1", day(0), day(5), RULE, [event(day(9))])
    with pytest.raises(ValueError, match="trùng"):
        repo.replace_wyckoff_events(rec, "ZT1", day(0), day(5), RULE, [event(day(1)), event(day(1))])
    with pytest.raises(ValueError, match="evidence"):
        bare = [{k: v for k, v in event(day(1)).items() if k != "evidence"}]
        repo.replace_wyckoff_events(rec, "ZT1", day(0), day(5), RULE, bare)
    with pytest.raises(ValueError, match="không hợp lệ"):
        repo.finish_pipeline_run(rec, 1, status="DONE", session_date=None, tickers_ok=1, tickers_failed=0)
    with pytest.raises(ValueError):
        repo.finish_pipeline_run(rec, 1, status="SUCCESS", session_date=None, tickers_ok=-1, tickers_failed=0)
    with pytest.raises(ValueError):
        repo.mark_alert_sent(rec, 1, 1, attempts=0)
    with pytest.raises(ValueError):
        repo.get_or_create_pending_alert(rec, ticker="ZT1", trading_date=day(0), alert_type="STOCK_SIGNAL",
                                         dedup_key=" ", message="m")
    assert rec.calls == [], "dữ liệu sai không được chạm tới CSDL"
    assert repo.upsert_prices(rec, frame.iloc[0:0]) == 0 and rec.calls == []


def test_replacing_with_no_events_only_clears_the_window():
    rec = Recorder()
    assert offline_repo().replace_wyckoff_events(rec, "ZT1", day(0), day(9), RULE, []) == 0
    assert len(rec.calls) == 1 and rec.calls[0][0].lstrip().startswith("DELETE FROM wyckoff_events")
    assert rec.calls[0][1] == {"ticker": "ZT1", "rule_version": RULE, "start_date": day(0), "end_date": day(9)}


def test_sync_stocks_uses_config_profiles():
    settings = dataclasses.replace(make_settings(), tickers=("ACB", "ZT1"))
    rec = Recorder()
    assert StockRepository(settings, engine=BrokenEngine()).sync_stocks(rec) == 2
    by_ticker = {record["ticker"]: record for record in rec.calls[0][1]}
    assert by_ticker["ACB"]["company_name"] == TICKER_PROFILES["ACB"].company_name
    assert by_ticker["ACB"]["exchange"] == TICKER_PROFILES["ACB"].exchange
    assert by_ticker["ZT1"]["company_name"] is None and by_ticker["ZT1"]["is_active"] is True
    assert "DELETE" not in rec.calls[0][0] and len(rec.calls) == 1, "chỉ upsert, không động tới mã khác"


def test_error_text_has_no_bot_token_and_is_truncated():
    token = "123456789:" + "A" * 35
    error = f"HTTPSConnectionPool(host='api.telegram.org'): url: /bot{token}/sendMessage " + "x" * 5000
    rec = Recorder()
    offline_repo().mark_alert_failed(rec, 7, error, attempts=3)
    params = rec.calls[0][1]
    assert token not in params["error_message"] and "<token-đã-ẩn>" in params["error_message"]
    assert "api.telegram.org" in params["error_message"] and len(params["error_message"]) <= 2000
    assert params["attempts"] == 3 and params["alert_id"] == 7
    rec = Recorder()
    offline_repo().finish_pipeline_run(rec, 1, status="FAILED", session_date=None, tickers_ok=0,
                                       tickers_failed=1, error_summary=f"lỗi bot{token}")
    assert token not in rec.calls[0][1]["error_summary"]


def test_state_changes_that_hit_no_row_are_errors():
    repo = offline_repo()
    missing = Recorder(rowcount=0)
    with pytest.raises(RepositoryError, match="SENT"):
        repo.mark_alert_sent(missing, 1, 123)
    with pytest.raises(RepositoryError, match="FAILED"):
        repo.mark_alert_failed(missing, 1, "lỗi")
    with pytest.raises(RepositoryError, match="pipeline_runs"):
        repo.finish_pipeline_run(missing, 1, status="SUCCESS", session_date=day(0), tickers_ok=12, tickers_failed=0)


# ===========================================================================
# Integration: cần PostgreSQL/TimescaleDB đã chạy db/init.sql
# ===========================================================================


def cleanup(repo: StockRepository) -> None:
    names = ", ".join(f"'{ticker}'" for ticker in TICKERS)
    keys = ", ".join(f"'{key}'" for key in ALERT_KEYS)
    with repo.transaction() as conn:
        for table in ("stock_prices", "technical_indicators", "wyckoff_events", "signal_results", "stocks"):
            conn.execute(text(f"DELETE FROM {table} WHERE ticker IN ({names})"))
        conn.execute(text(f"DELETE FROM alerts WHERE dedup_key IN ({keys})"))


@pytest.fixture
def db():
    if not TEST_URL:
        pytest.skip("đặt TEST_DATABASE_URL để chạy integration test với CSDL thật")
    repo = StockRepository(make_settings())
    cleanup(repo)
    yield repo
    cleanup(repo)
    repo.close()


def count(repo: StockRepository, sql: str, **params) -> int:
    with repo.connect() as conn:
        return int(conn.execute(text(sql), params).scalar_one())


def test_check_connection(db):
    db.check_connection()


def test_upsert_prices_is_idempotent_and_refreshes_rows(db):
    frame = price_frame("ZT1", 5)
    for _ in range(2):  # chạy hai lần: không tạo bản ghi trùng
        with db.transaction() as conn:
            assert db.upsert_prices(conn, frame) == 5
    assert count(db, "SELECT COUNT(*) FROM stock_prices WHERE ticker = :t", t="ZT1") == 5

    refetch = frame.copy()
    refetch.loc[4, "close"], refetch.loc[4, "high"] = 27.5, 27.6  # giá được điều chỉnh ở lần tải sau
    refetch["fetched_at"] = pd.Timestamp("2026-02-21T09:00:00Z")
    with db.transaction() as conn:
        db.upsert_prices(conn, refetch)
    assert count(db, "SELECT COUNT(*) FROM stock_prices WHERE ticker = :t", t="ZT1") == 5
    with db.connect() as conn:
        row = conn.execute(
            text("SELECT close, fetched_at FROM stock_prices WHERE ticker = :t AND trading_date = :d"),
            {"t": "ZT1", "d": day(4)},
        ).mappings().first()
    assert float(row["close"]) == 27.5
    assert row["fetched_at"] == datetime(2026, 2, 21, 9, 0, tzinfo=timezone.utc)


def test_last_trading_dates(db):
    with db.transaction() as conn:
        db.upsert_prices(conn, price_frame("ZT1", 5))
        db.upsert_prices(conn, price_frame("ZT2", 3, start=day(10)))
    with db.connect() as conn:
        assert db.get_last_trading_dates(conn, TICKERS) == {"ZT1": day(4), "ZT2": day(12)}
        assert db.get_last_trading_dates(conn, ["ZT2"]) == {"ZT2": day(12)}
        assert db.get_last_trading_dates(conn, []) == {}
        everyone = db.get_last_trading_dates(conn)
    assert everyone["ZT1"] == day(4) and "ZT3" not in everyone


def test_price_history_order_dtypes_and_limits(db):
    expected = price_frame("ZT1", 6)
    with db.transaction() as conn:
        db.upsert_prices(conn, expected)
    with db.connect() as conn:
        history = db.get_price_history(conn, "ZT1")
        last3 = db.get_price_history(conn, "ZT1", last_n=3)
        upto = db.get_price_history(conn, "ZT1", end_date=day(3))
        both = db.get_price_history(conn, "ZT1", end_date=day(3), last_n=2)
        nothing = db.get_price_history(conn, "ZT3")
    assert list(history.columns) == list(PRICE_HISTORY_COLUMNS) and len(history) == 6
    assert history["trading_date"].iloc[0] == day(0) and type(history["trading_date"].iloc[0]) is date
    assert history["trading_date"].is_monotonic_increasing
    assert [str(history[c].dtype) for c in ("open", "high", "low", "close")] == ["float64"] * 4
    assert str(history["volume"].dtype) == "Int64"
    for column in ("open", "high", "low", "close"):
        assert list(history[column]) == list(expected[column])
    assert list(history["volume"]) == list(expected["volume"])
    assert list(last3["trading_date"]) == [day(3), day(4), day(5)]
    assert list(upto["trading_date"]) == [day(i) for i in range(4)]
    assert list(both["trading_date"]) == [day(2), day(3)]
    assert nothing.empty and list(nothing.columns) == list(PRICE_HISTORY_COLUMNS)
    assert str(nothing["close"].dtype) == "float64" and str(nothing["volume"].dtype) == "Int64"


def test_transaction_commits_rolls_back_and_passes_other_errors_through(db):
    class Boom(Exception):
        pass

    with pytest.raises(Boom):
        with db.transaction() as conn:
            db.upsert_prices(conn, price_frame("ZT1", 3))
            assert len(db.get_price_history(conn, "ZT1")) == 3, "đọc lại được dòng vừa ghi trong cùng transaction"
            assert count(db, "SELECT COUNT(*) FROM stock_prices WHERE ticker = :t", t="ZT1") == 0, \
                "kết nối khác chưa thấy dữ liệu chưa commit"
            raise Boom()
    assert count(db, "SELECT COUNT(*) FROM stock_prices WHERE ticker = :t", t="ZT1") == 0
    with db.transaction() as conn:
        db.upsert_prices(conn, price_frame("ZT1", 3))
    assert count(db, "SELECT COUNT(*) FROM stock_prices WHERE ticker = :t", t="ZT1") == 3


def test_failed_ticker_rolls_back_only_that_ticker(db):
    with db.transaction() as conn:
        db.upsert_prices(conn, price_frame("ZT1", 3))
    bad = price_frame("ZT2", 3)
    bad.loc[2, "high"] = 1.0  # high thấp hơn low: vi phạm CHECK của CSDL
    with pytest.raises(RepositoryError, match="Lỗi CSDL"):
        with db.transaction() as conn:
            db.upsert_prices(conn, price_frame("ZT2", 2, start=day(10)))  # ghi được
            db.upsert_prices(conn, bad)  # lỗi giữa chừng: cả transaction của ZT2 bị hủy
    with db.transaction() as conn:
        db.upsert_prices(conn, price_frame("ZT3", 3))
    per_ticker = {
        t: count(db, "SELECT COUNT(*) FROM stock_prices WHERE ticker = :t", t=t) for t in TICKERS
    }
    assert per_ticker == {"ZT1": 3, "ZT2": 0, "ZT3": 3}


def test_indicators_store_nan_as_null_and_keep_rule_versions_apart(db):
    dates = [day(i) for i in range(4)]
    nan = np.nan
    frame = pd.DataFrame(
        {
            "trading_date": dates,
            "ma20": [nan, nan, 25.1, 25.2], "ma50": [nan] * 4,
            "rsi14": [nan, 50.0, 55.5, 60.0], "macd": [nan, 0.1, 0.2, 0.3],
            "macd_signal": [nan, nan, 0.15, 0.25], "macd_histogram": [nan, nan, 0.05, 0.05],
            "volume_ma20": [nan, nan, 1000.5, 1010.25],
        }
    )
    with db.transaction() as conn:
        assert db.upsert_indicators(conn, "ZT1", frame, RULE) == 4
        assert db.upsert_indicators(conn, "ZT1", frame, RULE) == 4
        assert db.upsert_indicators(conn, "ZT1", frame, RULE + "2") == 4
    assert count(db, "SELECT COUNT(*) FROM technical_indicators WHERE ticker = :t", t="ZT1") == 8
    assert count(db, "SELECT COUNT(*) FROM technical_indicators WHERE ticker = :t AND rule_version = :r "
                     "AND ma20 IS NULL", t="ZT1", r=RULE) == 2, "NaN phải được lưu là NULL"
    frame.loc[3, "rsi14"] = 70.0
    with db.transaction() as conn:
        db.upsert_indicators(conn, "ZT1", frame, RULE)
    assert count(db, "SELECT COUNT(*) FROM technical_indicators WHERE ticker = :t AND rule_version = :r "
                     "AND rsi14 = 70", t="ZT1", r=RULE) == 1


def test_wyckoff_events_are_replaced_inside_the_window_only(db):
    with db.transaction() as conn:
        db.replace_wyckoff_events(conn, "ZT1", day(0), day(30), RULE,
                                  [event(day(2)), event(day(5), "UTAD_CANDIDATE"), event(day(20), "SOW_CANDIDATE")])
        db.replace_wyckoff_events(conn, "ZT1", day(0), day(30), "v-other", [event(day(5), "UTAD_CANDIDATE")])
        db.replace_wyckoff_events(conn, "ZT2", day(0), day(30), RULE, [event(day(5), "UTAD_CANDIDATE")])
    with db.transaction() as conn:  # tính lại day(0)..day(10)
        assert db.replace_wyckoff_events(conn, "ZT1", day(0), day(10), RULE,
                                         [event(day(7), "SPRING_CANDIDATE", ratio=None)]) == 1
    with db.connect() as conn:
        got = db.get_wyckoff_events(conn, "ZT1", RULE, day(0), day(30))
    assert list(got.columns) == list(EVENT_COLUMNS)
    assert list(zip(got["event_date"], got["event_type"])) == [(day(7), "SPRING_CANDIDATE"), (day(20), "SOW_CANDIDATE")]
    assert pd.isna(got["volume_ratio"].iloc[0]) and got["volume_ratio"].iloc[1] == 1.6
    assert got["evidence"].iloc[1] == {"close": 26.4, "window": 50}
    assert [str(got[c].dtype) for c in ("support", "resistance", "volume_ratio")] == ["float64"] * 3
    where = "SELECT COUNT(*) FROM wyckoff_events WHERE ticker = :t AND rule_version = :r"
    assert count(db, where, t="ZT1", r="v-other") == 1 and count(db, where, t="ZT2", r=RULE) == 1

    with db.transaction() as conn:  # không còn sự kiện nào: chỉ xóa vùng tính lại
        assert db.replace_wyckoff_events(conn, "ZT1", day(0), day(30), RULE, []) == 0
    assert count(db, where, t="ZT1", r=RULE) == 0 and count(db, where, t="ZT1", r="v-other") == 1

    with db.transaction() as conn:
        db.replace_wyckoff_events(conn, "ZT1", day(0), day(30), RULE, [event(day(3))])
    with pytest.raises(RepositoryError):  # support > resistance vi phạm CHECK
        with db.transaction() as conn:
            db.replace_wyckoff_events(conn, "ZT1", day(0), day(30), RULE,
                                      [event(day(4), support=30.0, resistance=26.0)])
    with db.connect() as conn:
        survivors = db.get_wyckoff_events(conn, "ZT1", RULE, day(0), day(30))
    assert list(survivors["event_date"]) == [day(3)], "lần thay thế lỗi phải rollback cả lệnh xóa"


def test_signal_results_and_previous_label(db):
    rows = [
        {"trading_date": day(0), "total_score": None, "component_scores": {}, "signal_label": "INSUFFICIENT_DATA",
         "reasons": ["Chưa đủ dữ liệu"]},
        {"trading_date": day(1), "total_score": 2, "component_scores": {"trend": 2, "macd": 0},
         "signal_label": "NEUTRAL", "reasons": []},
        {"trading_date": day(2), "total_score": 5, "component_scores": {"trend": 2, "macd": 1, "wyckoff": 2},
         "signal_label": "BULLISH_WATCH", "reasons": ["MA20 > MA50"]},
    ]
    with db.transaction() as conn:
        assert db.upsert_signal_results(conn, "ZT1", rows, RULE) == 3
        assert db.upsert_signal_results(conn, "ZT1", rows[2:], "v-other") == 1
    with db.connect() as conn:
        assert db.get_previous_signal_label(conn, "ZT1", day(2), RULE) == "NEUTRAL"
        assert db.get_previous_signal_label(conn, "ZT1", day(1), RULE) == "INSUFFICIENT_DATA"
        assert db.get_previous_signal_label(conn, "ZT1", day(0), RULE) is None
        assert db.get_previous_signal_label(conn, "ZT1", day(10), RULE) == "BULLISH_WATCH"
        assert db.get_previous_signal_label(conn, "ZT2", day(10), RULE) is None
        row = conn.execute(
            text("SELECT total_score, component_scores, reasons FROM signal_results "
                 "WHERE ticker = :t AND trading_date = :d AND rule_version = :r"),
            {"t": "ZT1", "d": day(2), "r": RULE},
        ).mappings().first()
    assert row["total_score"] == 5 and row["reasons"] == ["MA20 > MA50"]
    assert row["component_scores"] == {"trend": 2, "macd": 1, "wyckoff": 2}
    assert count(db, "SELECT COUNT(*) FROM signal_results WHERE ticker = :t AND total_score IS NULL", t="ZT1") == 1

    rows[2].update(total_score=3, signal_label="NEUTRAL")  # chạy lại: cập nhật, không tạo thêm dòng
    with db.transaction() as conn:
        db.upsert_signal_results(conn, "ZT1", rows[2:], RULE)
    with db.connect() as conn:
        assert db.get_previous_signal_label(conn, "ZT1", day(10), RULE) == "NEUTRAL"
    assert count(db, "SELECT COUNT(*) FROM signal_results WHERE ticker = :t AND rule_version = :r", t="ZT1", r=RULE) == 3


def test_alert_lifecycle_dedup_and_retry(db):
    kwargs = dict(ticker="ZT1", trading_date=day(3), alert_type="STOCK_SIGNAL", dedup_key=A_KEY)
    with db.transaction() as conn:
        alert = db.get_or_create_pending_alert(conn, message="tin 1", **kwargs)
    assert alert.status == "PENDING" and not alert.is_sent and alert.id > 0
    assert alert.attempt_count == 0 and alert.telegram_message_id is None and alert.sent_at is None

    with db.transaction() as conn:
        again = db.get_or_create_pending_alert(conn, message="nội dung khác", **kwargs)
    assert again.id == alert.id and again.message == "tin 1", "đã tồn tại thì đọc lại, không ghi đè"

    with db.transaction() as conn:
        db.mark_alert_failed(conn, alert.id, "timeout", attempts=3)
    with db.transaction() as conn:
        failed = db.get_or_create_pending_alert(conn, message="tin 1", **kwargs)
    assert failed.status == "FAILED" and not failed.is_sent, "FAILED cùng dedup_key phải được nhận diện để retry"
    assert failed.attempt_count == 3 and failed.error_message == "timeout"

    with db.transaction() as conn:
        db.mark_alert_sent(conn, alert.id, telegram_message_id=777, attempts=1)
    with db.transaction() as conn:
        sent = db.get_or_create_pending_alert(conn, message="tin 1", **kwargs)
    assert sent.is_sent and sent.attempt_count == 4 and sent.telegram_message_id == 777
    assert sent.error_message is None and sent.sent_at is not None

    with pytest.raises(RepositoryError):  # SENT không bị đánh dấu lại hay hạ xuống FAILED
        with db.transaction() as conn:
            db.mark_alert_sent(conn, alert.id, 1)
    with pytest.raises(RepositoryError):
        with db.transaction() as conn:
            db.mark_alert_failed(conn, alert.id, "muộn")
    with pytest.raises(RepositoryError):  # id không tồn tại
        with db.transaction() as conn:
            db.mark_alert_sent(conn, 10**9, 1)

    with db.transaction() as conn:  # bản tin tổng hợp: ticker NULL, dedup riêng
        summary = db.get_or_create_pending_alert(conn, ticker=None, trading_date=day(3),
                                                 alert_type="DAILY_SUMMARY", dedup_key=S_KEY, message="tổng hợp")
    assert summary.ticker is None and summary.status == "PENDING" and summary.id != alert.id
    assert count(db, f"SELECT COUNT(*) FROM alerts WHERE dedup_key IN ('{A_KEY}', '{S_KEY}')") == 2


def test_pipeline_run_lifecycle(db):
    with db.transaction() as conn:
        run_id = db.start_pipeline_run(conn)
    try:
        assert isinstance(run_id, int)
        select = text("SELECT status, finished_at, session_date, tickers_ok, tickers_failed, error_summary "
                      "FROM pipeline_runs WHERE id = :i")
        with db.connect() as conn:
            row = conn.execute(select, {"i": run_id}).mappings().first()
        assert row["status"] == "RUNNING" and row["finished_at"] is None and row["session_date"] is None
        assert row["tickers_ok"] == 0 and row["tickers_failed"] == 0

        with db.transaction() as conn:
            db.finish_pipeline_run(conn, run_id, status="PARTIAL", session_date=day(3), tickers_ok=11,
                                   tickers_failed=1, error_summary="ZT-TEST ZT3: timeout")
        with db.connect() as conn:
            row = conn.execute(select, {"i": run_id}).mappings().first()
        assert row["status"] == "PARTIAL" and row["finished_at"] is not None and row["session_date"] == day(3)
        assert row["tickers_ok"] == 11 and row["tickers_failed"] == 1 and "ZT3" in row["error_summary"]

        with pytest.raises(RepositoryError):  # lượt chạy không tồn tại
            with db.transaction() as conn:
                db.finish_pipeline_run(conn, 10**9, status="SUCCESS", session_date=None, tickers_ok=0, tickers_failed=0)
    finally:
        with db.transaction() as conn:
            conn.execute(text("DELETE FROM pipeline_runs WHERE id = :i"), {"i": run_id})


def test_sync_stocks_is_idempotent(db):
    for _ in range(2):
        with db.transaction() as conn:
            assert db.sync_stocks(conn) == 3
    names = ", ".join(f"'{t}'" for t in TICKERS)
    assert count(db, f"SELECT COUNT(*) FROM stocks WHERE ticker IN ({names})") == 3
    assert count(db, f"SELECT COUNT(*) FROM stocks WHERE ticker IN ({names}) AND is_active") == 3
