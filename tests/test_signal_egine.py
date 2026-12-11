from __future__ import annotations

import dataclasses
import itertools
import json
import math
import random
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from app.analysis.indicators import calculate_indicators
from app.analysis.signal_engine import (
    COMPONENTS,
    LABELS,
    SIGNAL_COLUMNS,
    classify_score,
    evaluate_signals,
)
from app.analysis.wyckoff import detect_wyckoff_events, required_prior_sessions
from app.config import load_settings

SETTINGS = load_settings({"DATABASE_URL": "postgresql+psycopg://u:p@db:5432/x", "FHSC_API_KEY": "k"})
START = date(2026, 1, 5)
SPRING, SOS, UTAD, SOW = "SPRING_CANDIDATE", "SOS_CANDIDATE", "UTAD_CANDIDATE", "SOW_CANDIDATE"
NEUTRAL_ROW = dict(open=20.0, close=20.0, volume=1000.0, ma20=20.0, ma50=20.0, rsi14=50.0,
                   macd=0.0, macd_signal=0.0, volume_ma20=1000.0)


def day(position: int) -> date:
    return START + timedelta(days=position)


def indicator_frame(last: dict | None = None, rows: int = 60) -> pd.DataFrame:
    
    data = []
    for i in range(rows):
        row = dict(NEUTRAL_ROW, trading_date=day(i))
        if i == rows - 1 and last:
            row.update(last)
        data.append(row)
    return pd.DataFrame(data)


def events_frame(*items) -> pd.DataFrame:
    
    return pd.DataFrame([{"event_type": kind, "event_date": day(pos)} for kind, pos in items],
                        columns=["event_type", "event_date"])


def score_last(last: dict | None = None, types=(), rows: int = 60, settings=SETTINGS):
    
    prices = indicator_frame(last, rows)
    events = events_frame(*[(kind, rows - 1) for kind in types])
    result = evaluate_signals(prices, events, settings, start_date=day(rows - 1))
    assert len(result) == 1
    return result.iloc[0]


def components_of(row) -> dict[str, int]:
    return row["component_scores"]


# ---------------------------------------------------------------------------
# Ví dụ trong bản chốt
# ---------------------------------------------------------------------------


def test_sample_message_of_section_10_3():
    row = score_last(dict(open=25.70, close=25.50, volume=12_500_000.0, ma20=24.80, ma50=24.20, rsi14=57.2,
                          macd=0.12, macd_signal=0.08, volume_ma20=12_500_000.0 / 1.62), types=[SOS])
    assert components_of(row) == {"trend": 2, "macd": 1, "rsi": 1, "wyckoff": 2, "volume": -1}
    assert row["total_score"] == 5 and row["signal_label"] == "BULLISH_WATCH"


# ---------------------------------------------------------------------------
# Từng thành phần (mục 9.1)
# ---------------------------------------------------------------------------


def test_trend_component():
    cases = [
        (dict(close=25.0, ma20=24.0, ma50=23.0), 2),    # Close > MA20 > MA50
        (dict(close=21.0, ma20=22.0, ma50=23.0), -2),   # Close < MA20 < MA50
        (dict(close=25.0, ma20=24.0, ma50=25.0), 0),    # Close > MA20 nhưng MA20 < MA50
        (dict(close=21.0, ma20=24.0, ma50=23.0), 0),    # Close < MA20 nhưng MA20 > MA50
        (dict(close=24.0, ma20=24.0, ma50=23.0), 0),    # Close bằng MA20
        (dict(close=25.0, ma20=24.0, ma50=24.0), 0),    # MA20 bằng MA50
        (dict(close=23.0, ma20=24.0, ma50=25.0), -2),
    ]
    for override, expected in cases:
        assert components_of(score_last(override))["trend"] == expected, override


def test_macd_component():
    assert components_of(score_last(dict(macd=0.2, macd_signal=0.1)))["macd"] == 1
    assert components_of(score_last(dict(macd=0.1, macd_signal=0.2)))["macd"] == -1
    assert components_of(score_last(dict(macd=0.1, macd_signal=0.1)))["macd"] == 0, "bằng nhau thì 0"
    assert components_of(score_last(dict(macd=0.1 + 1e-13, macd_signal=0.1)))["macd"] == 0, "nhiễu dấu phẩy động"
    assert components_of(score_last(dict(macd=-0.3, macd_signal=-0.5)))["macd"] == 1


def test_rsi_component_and_flags_do_not_change_the_score():
    assert components_of(score_last(dict(rsi14=50.0)))["rsi"] == 1, "RSI14 >= 50 là +1"
    assert components_of(score_last(dict(rsi14=49.99)))["rsi"] == -1
    assert components_of(score_last(dict(rsi14=100.0)))["rsi"] == 1
    assert components_of(score_last(dict(rsi14=0.0)))["rsi"] == -1
    hot = score_last(dict(rsi14=72.5))
    assert components_of(hot)["rsi"] == 1 and any("quá mua" in text for text in hot["reasons"])
    cold = score_last(dict(rsi14=25.0))
    assert components_of(cold)["rsi"] == -1 and any("quá bán" in text for text in cold["reasons"])
    assert any("quá mua" in text for text in score_last(dict(rsi14=70.0))["reasons"]), "chạm ngưỡng 70 là có cờ"
    assert any("quá bán" in text for text in score_last(dict(rsi14=30.0))["reasons"])
    for calm in (69.9, 55.0, 30.1):
        assert not any("quá" in text for text in score_last(dict(rsi14=calm))["reasons"]), calm


def test_wyckoff_component():
    assert components_of(score_last(types=[SPRING]))["wyckoff"] == 2
    assert components_of(score_last(types=[SOS]))["wyckoff"] == 2
    assert components_of(score_last(types=[UTAD]))["wyckoff"] == -2
    assert components_of(score_last(types=[SOW]))["wyckoff"] == -2
    assert components_of(score_last())["wyckoff"] == 0
    assert components_of(score_last(types=[SPRING, SOS]))["wyckoff"] == 2, "cùng hướng: không cộng dồn"
    assert components_of(score_last(types=[UTAD, SOW]))["wyckoff"] == -2
    row = score_last(types=[SOS])
    assert any(SOS in text for text in row["reasons"])


def test_wyckoff_events_of_both_directions_cancel_and_are_marked_as_a_conflict():
    for types in ([SPRING, UTAD], [SOS, SOW], [SPRING, SOS, UTAD], [SOS, SOW, SPRING, UTAD]):
        row = score_last(types=types)
        assert components_of(row)["wyckoff"] == 0, types
        wyckoff_line = [text for text in row["reasons"] if text.startswith("Wyckoff")][0]
        assert "xung đột" in wyckoff_line and all(kind in wyckoff_line for kind in types)


def test_only_events_dated_on_the_session_count():
    prices = indicator_frame()
    for position in (58, 0, 30):  # hôm trước và các ngày khác
        row = evaluate_signals(prices, events_frame((SOS, position)), SETTINGS, start_date=day(59)).iloc[0]
        assert components_of(row)["wyckoff"] == 0
    stamped = pd.DataFrame([{"event_type": SOS, "event_date": pd.Timestamp(day(59))}])
    assert components_of(evaluate_signals(prices, stamped, SETTINGS, start_date=day(59)).iloc[0])["wyckoff"] == 2


def test_volume_component():
    up = dict(volume=2000.0, volume_ma20=1000.0, open=19.5, close=20.0)
    assert components_of(score_last(up))["volume"] == 1
    assert components_of(score_last(dict(up, open=20.5)))["volume"] == -1
    assert components_of(score_last(dict(up, open=20.0)))["volume"] == 0, "volume đột biến nhưng Close = Open"
    quiet = dict(volume=1400.0, volume_ma20=1000.0)
    assert components_of(score_last(dict(quiet, open=19.5)))["volume"] == 0, "nến tăng nhưng volume thường"
    assert components_of(score_last(dict(quiet, open=20.5)))["volume"] == 0, "nến giảm nhưng volume thường"
    assert components_of(score_last(dict(up, volume=1500.0)))["volume"] == 0, "đúng 1,5 lần chưa đủ"
    assert components_of(score_last(dict(up, volume=1501.0)))["volume"] == 1
    assert components_of(score_last(dict(up, volume_ma20=0.0)))["volume"] == 0, "VMA20 bằng 0: không có cơ sở so sánh"


# ---------------------------------------------------------------------------
# Tổng điểm và nhãn (mục 9.2)
# ---------------------------------------------------------------------------

TREND = {1: dict(close=25.0, ma20=24.0, ma50=23.0), -1: dict(close=21.0, ma20=22.0, ma50=23.0),
         0: dict(close=25.0, ma20=24.0, ma50=25.0)}
MACD = {1: dict(macd=0.2, macd_signal=0.1), -1: dict(macd=0.1, macd_signal=0.2), 0: dict(macd=0.1, macd_signal=0.1)}
RSI = {1: dict(rsi14=60.0), -1: dict(rsi14=40.0)}
WYCKOFF = {1: [SOS], -1: [UTAD], 0: []}
VOLUME = {1: dict(volume=2000.0, volume_ma20=1000.0, candle=-0.5),
          -1: dict(volume=2000.0, volume_ma20=1000.0, candle=0.5),
          0: dict(volume=1000.0, volume_ma20=1000.0, candle=0.5)}


def expected_label(total: int) -> str:
    return "BULLISH_WATCH" if total >= 4 else "BEARISH_RISK" if total <= -4 else "NEUTRAL"


def test_every_combination_of_components_gives_the_right_total_and_label():
    totals = set()
    for trend, macd, rsi, wyckoff, volume in itertools.product(TREND, MACD, RSI, WYCKOFF, VOLUME):
        last = {**TREND[trend], **MACD[macd], **RSI[rsi]}
        spec = VOLUME[volume]
        last.update(volume=spec["volume"], volume_ma20=spec["volume_ma20"], open=last["close"] + spec["candle"])
        row = score_last(last, WYCKOFF[wyckoff])
        expected = 2 * trend + macd + rsi + 2 * wyckoff + volume
        assert components_of(row) == {"trend": 2 * trend, "macd": macd, "rsi": rsi, "wyckoff": 2 * wyckoff,
                                      "volume": volume}
        assert row["total_score"] == expected and row["signal_label"] == expected_label(expected)
        totals.add(expected)
    assert totals == set(range(-7, 8)), "phải phủ mọi mức điểm từ -7 đến +7"


def test_label_thresholds():
    for total in range(-7, 8):
        assert classify_score(total, SETTINGS.signals) == expected_label(total), total
    assert classify_score(3, SETTINGS.signals) == "NEUTRAL" and classify_score(4, SETTINGS.signals) == "BULLISH_WATCH"
    assert classify_score(-3, SETTINGS.signals) == "NEUTRAL" and classify_score(-4, SETTINGS.signals) == "BEARISH_RISK"
    assert classify_score(0, SETTINGS.signals) == "NEUTRAL"


def test_each_session_records_every_component_and_a_reason_for_each():
    row = score_last(dict(rsi14=75.0), types=[SPRING])
    assert list(components_of(row)) == list(COMPONENTS)
    assert all(type(value) is int for value in components_of(row).values())
    assert sum(components_of(row).values()) == row["total_score"]
    names = ["Trend MA", "MACD", "RSI", "Wyckoff", "Volume"]
    assert [text.split(" ")[0] if not text.startswith("Trend") else "Trend MA" for text in row["reasons"][:5]] == names
    assert len(row["reasons"]) == 6 and row["reasons"][5].startswith("Cờ quá mua")
    assert all(isinstance(text, str) and text for text in row["reasons"])
    assert row["signal_label"] in LABELS


# ---------------------------------------------------------------------------
# Không đủ dữ liệu
# ---------------------------------------------------------------------------


def test_history_boundary_is_53_completed_sessions_before_the_session():
    
    assert SETTINGS.min_history_sessions == 53
    short = score_last(rows=53, types=[SOS])  # T ở position 52: chỉ có 52 phiên trước nó
    assert short["signal_label"] == "INSUFFICIENT_DATA" and pd.isna(short["total_score"])
    assert "52" in short["reasons"][0] and "53" in short["reasons"][0] and "trước" in short["reasons"][0]
    enough = score_last(rows=54)  # T ở position 53: đúng 53 phiên trước nó
    assert enough["signal_label"] != "INSUFFICIENT_DATA" and not pd.isna(enough["total_score"])
    assert score_last(rows=100)["signal_label"] != "INSUFFICIENT_DATA"


def test_the_first_scored_session_is_the_first_one_wyckoff_can_evaluate():
    
    result = run_chain(range_bound_prices(80, 7))
    labels = list(result["signal_label"])
    first_scored = next(i for i, label in enumerate(labels) if label != "INSUFFICIENT_DATA")
    assert first_scored == required_prior_sessions(SETTINGS.wyckoff) == SETTINGS.min_history_sessions == 53
    assert labels[:53] == ["INSUFFICIENT_DATA"] * 53


def test_insufficient_data_has_no_score_and_no_components():
    row = score_last(rows=10)
    assert pd.isna(row["total_score"]) and row["component_scores"] == {} and len(row["reasons"]) == 1
    full = evaluate_signals(indicator_frame(rows=60), events_frame(), SETTINGS)
    labels = list(full["signal_label"])
    assert labels[:53] == ["INSUFFICIENT_DATA"] * 53 and "INSUFFICIENT_DATA" not in labels[53:]
    assert full["total_score"].iloc[:53].isna().all() and full["total_score"].iloc[53:].notna().all()


def test_a_missing_or_unwarmed_input_makes_the_session_insufficient():
    for column in ("open", "close", "volume", "ma20", "ma50", "rsi14", "macd", "macd_signal", "volume_ma20"):
        for bad in (float("nan"), float("inf")):
            row = score_last({column: bad}, types=[SOS])
            assert row["signal_label"] == "INSUFFICIENT_DATA", (column, bad)
            assert pd.isna(row["total_score"]) and column in row["reasons"][0]
    prices = indicator_frame()
    prices.loc[58, "ma50"] = float("nan")  # thiếu ở phiên trước không ảnh hưởng phiên T
    assert evaluate_signals(prices, events_frame(), SETTINGS).iloc[-1]["signal_label"] != "INSUFFICIENT_DATA"
    assert evaluate_signals(prices, events_frame(), SETTINGS).iloc[-2]["signal_label"] == "INSUFFICIENT_DATA"


# ---------------------------------------------------------------------------
# Cấu hình, cửa sổ ngày, định dạng
# ---------------------------------------------------------------------------


def test_weights_thresholds_and_levels_come_from_the_settings():
    heavy = dataclasses.replace(SETTINGS, signals=dataclasses.replace(
        SETTINGS.signals, trend_weight=3, macd_weight=2, rsi_weight=1, wyckoff_weight=1, volume_weight=2))
    row = score_last({**TREND[1], **MACD[1], **RSI[1]}, [SOS], settings=heavy)
    assert components_of(row) == {"trend": 3, "macd": 2, "rsi": 1, "wyckoff": 1, "volume": 0}
    assert row["total_score"] == 7
    lenient = dataclasses.replace(SETTINGS, signals=dataclasses.replace(SETTINGS.signals, bullish_threshold=3))
    three_points = {**TREND[1], **MACD[0], **RSI[1]}  # Trend +2, MACD 0, RSI +1 = 3
    assert score_last(three_points, settings=lenient)["signal_label"] == "BULLISH_WATCH"
    assert score_last(three_points)["signal_label"] == "NEUTRAL"
    early = dataclasses.replace(SETTINGS, indicators=dataclasses.replace(SETTINGS.indicators, rsi_overbought=65.0))
    assert any("quá mua" in text for text in score_last(dict(rsi14=66.0), settings=early)["reasons"])
    stricter = dataclasses.replace(SETTINGS, wyckoff=dataclasses.replace(SETTINGS.wyckoff, volume_spike_multiplier=2.0))
    up = dict(volume=1600.0, volume_ma20=1000.0, open=19.5, close=20.0)
    assert components_of(score_last(up))["volume"] == 1 and components_of(score_last(up, settings=stricter))["volume"] == 0
    longer = dataclasses.replace(SETTINGS, wyckoff=dataclasses.replace(SETTINGS.wyckoff, lookback_sessions=60))
    assert longer.min_history_sessions == 63
    assert score_last(rows=63, settings=longer)["signal_label"] == "INSUFFICIENT_DATA", "chỉ có 62 phiên trước T"
    assert score_last(rows=64, settings=longer)["signal_label"] != "INSUFFICIENT_DATA", "đúng 63 phiên trước T"


def test_date_window_does_not_change_the_history_length():
    prices = indicator_frame(dict(**TREND[1], **MACD[1]), rows=70)
    events = events_frame((SOS, 69))
    full = evaluate_signals(prices, events, SETTINGS)
    last_only = evaluate_signals(prices, events, SETTINGS, start_date=day(69), end_date=day(69))
    pd.testing.assert_frame_equal(last_only.reset_index(drop=True), full.tail(1).reset_index(drop=True))
    middle = evaluate_signals(prices, events, SETTINGS, start_date=day(60), end_date=day(64))
    assert list(middle["trading_date"]) == [day(i) for i in range(60, 65)]
    early = evaluate_signals(prices, events, SETTINGS, start_date=day(10), end_date=day(10))
    assert early.iloc[0]["signal_label"] == "INSUFFICIENT_DATA", "phiên thứ 11 chưa đủ lịch sử dù chỉ đánh giá riêng nó"
    edge = evaluate_signals(prices, events, SETTINGS, start_date=day(52), end_date=day(53))
    assert list(edge["signal_label"])[0] == "INSUFFICIENT_DATA" and list(edge["signal_label"])[1] != "INSUFFICIENT_DATA"
    assert evaluate_signals(prices, events, SETTINGS, start_date=day(80)).empty


def test_output_format_and_the_repository_contract():
    prices = indicator_frame(dict(**TREND[1], **MACD[1], rsi14=75.0), rows=60)
    result = evaluate_signals(prices, events_frame((SOS, 59)), SETTINGS)
    assert tuple(result.columns) == SIGNAL_COLUMNS == ("trading_date", "total_score", "component_scores", "signal_label", "reasons")
    assert str(result["total_score"].dtype) == "Int64" and all(type(d) is date for d in result["trading_date"])
    assert list(result["trading_date"]) == [day(i) for i in range(60)], "mỗi phiên một dòng, tăng dần theo ngày"
    empty = evaluate_signals(prices.iloc[0:0], events_frame(), SETTINGS)
    assert empty.empty and tuple(empty.columns) == SIGNAL_COLUMNS and str(empty["total_score"].dtype) == "Int64"

    repository = pytest.importorskip("app.data.repository")
    assert tuple(repository.SIGNAL_COLUMNS) == SIGNAL_COLUMNS
    calls = []

    class Recorder:
        def execute(self, clause, params=None):
            calls.append((str(clause), params))
            return SimpleNamespace(rowcount=1)

    repo = repository.StockRepository(load_settings({"DATABASE_URL": "x", "FHSC_API_KEY": "k"}), engine=object())
    assert repo.upsert_signal_results(Recorder(), "ACB", result, "v1") == 60
    stored = calls[0][1]
    assert stored[0]["total_score"] is None and json.loads(stored[0]["component_scores"]) == {}
    assert stored[59]["total_score"] == 6 and json.loads(stored[59]["component_scores"])["wyckoff"] == 2
    assert stored[59]["signal_label"] == "BULLISH_WATCH" and json.loads(stored[59]["reasons"])[0].startswith("Trend MA +2")


def test_input_is_not_modified_and_extra_columns_are_ignored():
    prices = indicator_frame(rows=60).assign(high=21.0, low=19.0, macd_histogram=0.1, source="vnstock:fhsc")
    events = events_frame((SOS, 59)).assign(support=19.0, evidence=[{"a": 1}])
    before_prices, before_events = prices.copy(deep=True), events.copy(deep=True)
    evaluate_signals(prices, events, SETTINGS)
    pd.testing.assert_frame_equal(prices, before_prices)
    pd.testing.assert_frame_equal(events, before_events)


def test_invalid_input_is_rejected():
    good = indicator_frame(rows=60)
    for column in ("trading_date", "open", "close", "volume", "ma20", "ma50", "rsi14", "macd", "macd_signal", "volume_ma20"):
        with pytest.raises(ValueError, match=column):
            evaluate_signals(good.drop(columns=[column]), events_frame(), SETTINGS)
    with pytest.raises(ValueError, match="sort tăng dần"):
        evaluate_signals(good.iloc[::-1], events_frame(), SETTINGS)
    with pytest.raises(ValueError, match="sort tăng dần"):
        evaluate_signals(pd.concat([good, good.iloc[[5]]], ignore_index=True), events_frame(), SETTINGS)
    with pytest.raises(ValueError, match="trading_date"):
        evaluate_signals(good.assign(trading_date=[None] + list(good["trading_date"][1:])), events_frame(), SETTINGS)
    with pytest.raises(ValueError, match="event_type"):
        evaluate_signals(good, events_frame(("BUY_NOW", 59)), SETTINGS)
    with pytest.raises(ValueError, match="event_type"):
        evaluate_signals(good, events_frame(("SPRING", 59)), SETTINGS)
    with pytest.raises(ValueError, match="thiếu cột"):
        evaluate_signals(good, pd.DataFrame({"event_type": [SOS]}), SETTINGS)
    with pytest.raises(ValueError, match="không phải ngày"):
        evaluate_signals(good, pd.DataFrame({"event_type": [SOS], "event_date": ["2026-03-05"]}), SETTINGS)


# ---------------------------------------------------------------------------
# Chuỗi đầy đủ: chỉ báo -> Wyckoff -> tín hiệu
# ---------------------------------------------------------------------------


def range_bound_prices(count: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for k in range(count):
        base = 22.0 + 2.5 * math.sin(2 * math.pi * k / 13 + 0.3) + rng.uniform(-0.4, 0.4)
        if rng.random() < 0.07:
            base += rng.choice([-1, 1]) * rng.uniform(3, 5)
        close = round(base, 2)
        open_price = round(close + rng.uniform(-0.6, 0.6), 2)
        high = round(max(close, open_price) + rng.uniform(0.05, 0.9), 2)
        low = round(min(close, open_price) - rng.uniform(0.05, 0.9), 2)
        rows.append({"trading_date": day(k), "open": open_price, "high": high, "low": low, "close": close,
                     "volume": int(rng.uniform(700, 1300) * rng.choice([1, 1, 1, 3]))})
    frame = pd.DataFrame(rows)
    frame["volume"] = frame["volume"].astype("Int64")
    frame["trading_date"] = frame["trading_date"].astype("object")
    return frame


def run_chain(prices: pd.DataFrame) -> pd.DataFrame:
    indicators = calculate_indicators(prices)
    events = detect_wyckoff_events(prices)
    return evaluate_signals(indicators, events, SETTINGS)


def test_full_chain_on_realistic_prices():
    result = run_chain(range_bound_prices(400, 7))
    labels = list(result["signal_label"])
    assert labels[:53] == ["INSUFFICIENT_DATA"] * 53, "53 phiên đầu chưa có đủ 53 phiên hoàn tất trước nó"
    assert "INSUFFICIENT_DATA" not in labels[53:], "từ position 53 mọi chỉ báo và Wyckoff đều đánh giá được"
    scored = result.iloc[53:]
    assert scored["total_score"].between(-7, 7).all()
    assert [expected_label(int(t)) for t in scored["total_score"]] == list(scored["signal_label"])
    assert all(sum(c.values()) == t for c, t in zip(scored["component_scores"], scored["total_score"]))
    assert scored["total_score"].nunique() >= 5, "điểm phải thay đổi theo thị trường"
    assert any(c["wyckoff"] != 0 for c in scored["component_scores"]), "phải có ngày Wyckoff cho điểm, nếu không bài kiểm tra vô nghĩa"
    assert {"BULLISH_WATCH", "BEARISH_RISK", "NEUTRAL"} <= set(labels)


def test_a_wyckoff_candidate_flows_into_the_score():
    wave = [20, 21, 22, 23, 24, 25, 24, 23, 22, 21]
    closes = [float(wave[i % 10]) for i in range(56)] + [26.0]       # phiên T phá lên trên kháng cự 25.2
    prices = pd.DataFrame({
        "trading_date": [day(i) for i in range(57)], "open": closes,
        "high": [c + 0.2 for c in closes[:56]] + [26.5], "low": [c - 0.2 for c in closes[:56]] + [25.0],
        "close": closes, "volume": pd.array([1000] * 56 + [2000], dtype="Int64")})
    row = run_chain(prices).iloc[-1]
    assert components_of(row)["wyckoff"] == 2 and SOS in " ".join(row["reasons"])
    assert components_of(row)["volume"] == 0 and any("Close bằng Open" in text for text in row["reasons"])


def test_no_look_ahead_across_the_whole_chain():
    prices = range_bound_prices(260, 3)
    full = run_chain(prices)
    for rows in (60, 100, 150, 259):
        prefix = run_chain(prices.head(rows))
        pd.testing.assert_frame_equal(prefix.reset_index(drop=True), full.head(rows).reset_index(drop=True))
