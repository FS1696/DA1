from __future__ import annotations

import dataclasses
import logging
import math
import os
import random
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from app.analysis.indicators import calculate_indicators
from app.analysis.signal_engine import evaluate_signals
from app.analysis.wyckoff import detect_wyckoff_events
from app.config import TelegramSettings, load_settings
from app.notification import telegram_bot as bot
from app.notification.telegram_bot import (
    DISCLAIMER,
    MAX_MESSAGE_LENGTH,
    StockAlert,
    TelegramClient,
    TickerSummary,
    WyckoffNote,
    build_stock_alert,
    daily_summary_key,
    format_daily_summary,
    format_stock_alert,
    format_test_message,
    stock_alert_key,
)

TOKEN = "123456789:AAH_abcDEF-ghiJKLmno123456789012345"
SETTINGS = load_settings({"DATABASE_URL": "postgresql+psycopg://u:p@db:5432/x", "FHSC_API_KEY": "k",
                          "TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "-1001234567890"})
CFG = TelegramSettings(bot_token=TOKEN, chat_id="-1001234567890")  # timeout 10, 3 retries, backoff 2, gap 3
START = date(2026, 1, 5)
SESSION = date(2026, 11, 25)


def day(position: int) -> date:
    return START + timedelta(days=position)


# ---------------------------------------------------------------------------
# Hạ tầng giả: đồng hồ, session HTTP, phản hồi
# ---------------------------------------------------------------------------


class Clock:
    

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def monotonic(self) -> float:
        return self.now


class Response:
    def __init__(self, status: int, payload=None, headers=None) -> None:
        self.status_code, self._payload, self.headers = status, payload, headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


def ok(message_id: int = 4242) -> Response:
    return Response(200, {"ok": True, "result": {"message_id": message_id}})


def failure(status: int, description: str, **parameters) -> Response:
    payload = {"ok": False, "error_code": status, "description": description}
    if parameters:
        payload["parameters"] = parameters
    return Response(status, payload)


class Session:
    

    def __init__(self, clock: Clock, script) -> None:
        self.clock, self.script, self.calls = clock, list(script), []

    def post(self, url, json=None, timeout=None):
        self.calls.append(SimpleNamespace(url=url, json=json, timeout=timeout, at=self.clock.now))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def client_with(script, settings: TelegramSettings = CFG):
    clock = Clock()
    session = Session(clock, script)
    return TelegramClient(settings, session, sleep=clock.sleep, monotonic=clock.monotonic), session, clock


# ---------------------------------------------------------------------------
# Dữ liệu mẫu của tin nhắn
# ---------------------------------------------------------------------------


def sample_alert(**changes) -> StockAlert:
    alert = StockAlert(
        ticker="MBB", trading_date=SESSION, label="BULLISH_WATCH", total_score=5, max_score=7,
        open_price=25.70, close=25.50, volume=12_500_000, ma20=24.80, ma50=24.20, rsi14=57.2,
        macd=0.12, macd_signal=0.08,
        component_scores={"trend": 2, "macd": 1, "rsi": 1, "wyckoff": 2, "volume": -1},
        events=(WyckoffNote("SOS_CANDIDATE", 19.8, 25.2, 1.62),),
    )
    return dataclasses.replace(alert, **changes)


SAMPLE_TEXT = "\n".join([
    "[BANK STOCK ALERT] MBB | 2026-11-25",
    "",
    "Signal: BULLISH_WATCH | Score: +5 / +7",
    "Open: 25.70 | Close: 25.50 nghìn đồng | Volume: 12,500,000 cp",
    "MA20: 24.80 | MA50: 24.20",
    "RSI14: 57.2 | MACD: 0.12 | Signal: 0.08",
    "Wyckoff: SOS_CANDIDATE",
    "Evidence: Close vượt resistance; Volume / VMA20 = 1.62",
    "Reason: Trend MA +2; MACD +1; RSI +1; Wyckoff +2; Volume -1",
    "",
    "Lưu ý: Đây là tín hiệu hỗ trợ quan sát, không phải khuyến nghị đầu tư.",
])


# ===========================================================================
# Định dạng tin nhắn (mục 10.3)
# ===========================================================================


def test_stock_alert_matches_the_sample_of_section_10_3():
    assert format_stock_alert(sample_alert()) == SAMPLE_TEXT


def test_the_footnote_about_example_numbers_is_not_part_of_a_real_message():
    for text in (format_stock_alert(sample_alert()), format_daily_summary(SESSION, [])):
        assert text.rstrip().endswith(DISCLAIMER)
        assert "minh họa" not in text and "không phải dữ liệu thị trường" not in text


def test_message_without_wyckoff_candidate():
    text = format_stock_alert(sample_alert(events=(), label="BEARISH_RISK", total_score=-5))
    assert "Wyckoff: không có candidate" in text and "Evidence" not in text
    assert "Signal: BEARISH_RISK | Score: -5 / +7" in text


def test_all_candidates_of_the_day_are_listed_in_one_message():
    events = (WyckoffNote("SOW_CANDIDATE", 19.8, 25.2, 2.1), WyckoffNote("SPRING_CANDIDATE", 19.8, 25.2, 1.0))
    text = format_stock_alert(sample_alert(events=events))
    assert "Wyckoff: SOW_CANDIDATE, SPRING_CANDIDATE" in text
    assert text.count("\n") == SAMPLE_TEXT.count("\n"), "một tin nhắn duy nhất, không thêm dòng"
    assert "Evidence: SOW_CANDIDATE: Close thủng support; Volume / VMA20 = 2.10 | " \
           "SPRING_CANDIDATE: Low xuyên support nhưng Close trở lại trên support" in text


def test_evidence_text_of_each_event_type():
    expected = {
        "SPRING_CANDIDATE": "Low xuyên support nhưng Close trở lại trên support",
        "SOS_CANDIDATE": "Close vượt resistance; Volume / VMA20 = 1.62",
        "UTAD_CANDIDATE": "High vượt resistance nhưng Close dưới resistance",
        "SOW_CANDIDATE": "Close thủng support; Volume / VMA20 = 1.62",
    }
    for kind, line in expected.items():
        text = format_stock_alert(sample_alert(events=(WyckoffNote(kind, 19.8, 25.2, 1.62),)))
        assert f"Evidence: {line}\n" in text, kind
    no_ratio = format_stock_alert(sample_alert(events=(WyckoffNote("SOS_CANDIDATE", 19.8, 25.2, None),)))
    assert "Evidence: Close vượt resistance\n" in no_ratio


def test_score_is_signed_and_the_maximum_comes_from_the_weights():
    for score, shown in ((5, "+5"), (0, "0"), (-4, "-4"), (7, "+7")):
        assert f"Score: {shown} / +7" in format_stock_alert(sample_alert(total_score=score))
    assert "Score: +5 / +9" in format_stock_alert(sample_alert(max_score=9))
    assert "Volume 0" in format_stock_alert(sample_alert(component_scores={
        "trend": 2, "macd": 1, "rsi": 1, "wyckoff": 2, "volume": 0}))


def test_flags_are_shown_on_their_own_line():
    text = format_stock_alert(sample_alert(flags=("quá mua: RSI14 72.5 >= 70", "xung đột Wyckoff")))
    assert "Cờ: quá mua: RSI14 72.5 >= 70; xung đột Wyckoff" in text
    assert "Cờ:" not in format_stock_alert(sample_alert())


def test_daily_summary_layout():
    summaries = [
        TickerSummary("MBB", "BULLISH_WATCH", 5, ("SOS_CANDIDATE",)), TickerSummary("ACB", "BULLISH_WATCH", 4),
        TickerSummary("STB", "BEARISH_RISK", -5, ("SOW_CANDIDATE",)), TickerSummary("CTG", "NEUTRAL", 1),
        TickerSummary("BID", "NEUTRAL", 0), TickerSummary("SHB", "INSUFFICIENT_DATA", None),
    ]
    problems = {"VPB": "không có nến phiên 2026-11-25", "TCB": "lỗi: timeout"}
    assert format_daily_summary(SESSION, summaries, problems) == "\n".join([
        "[BANK STOCK DAILY SUMMARY] 2026-11-25",
        "",
        "Phiên: 2026-11-25 | Theo dõi: 8 mã",
        "BULLISH_WATCH (2): MBB +5, ACB +4",
        "BEARISH_RISK (1): STB -5",
        "NEUTRAL (2): CTG +1, BID 0",
        "INSUFFICIENT_DATA (1): SHB",
        "Wyckoff candidate: MBB SOS_CANDIDATE; STB SOW_CANDIDATE",
        "Thiếu nến hoặc lỗi (2): VPB - không có nến phiên 2026-11-25; TCB - lỗi: timeout",
        "",
        DISCLAIMER,
    ])


def test_daily_summary_omits_empty_sections():
    text = format_daily_summary(SESSION, [TickerSummary("ACB", "NEUTRAL", 2)])
    assert "NEUTRAL (1): ACB +2" in text and "Theo dõi: 1 mã" in text
    for absent in ("BULLISH", "BEARISH", "INSUFFICIENT", "Wyckoff candidate", "Thiếu nến"):
        assert absent not in text
    only_problems = format_daily_summary(SESSION, [], {"ACB": "lỗi"})
    assert "Thiếu nến hoặc lỗi (1): ACB - lỗi" in only_problems and "Theo dõi: 1 mã" in only_problems
    assert len(format_daily_summary(SESSION, [], {"ACB": "x" * 500}).splitlines()[-3]) < 200, "lý do lỗi được cắt ngắn"


def test_messages_never_exceed_the_telegram_limit():
    many = {f"T{i:03d}": "lỗi " * 60 for i in range(60)}
    text = format_daily_summary(SESSION, [], many)
    assert len(text) <= MAX_MESSAGE_LENGTH and text.endswith("…")
    assert len(format_stock_alert(sample_alert())) < 1000


def test_dedup_keys_follow_the_spec():
    assert stock_alert_key("MBB", SESSION, "v1") == "MBB|2026-11-25|STOCK_SIGNAL|v1"
    assert daily_summary_key(SESSION, "v1") == "DAILY_SUMMARY|2026-11-25|v1"
    assert stock_alert_key("MBB", SESSION, "v1") != stock_alert_key("MBB", SESSION, "v2")
    assert bot.ALERT_TYPE_STOCK_SIGNAL == "STOCK_SIGNAL" and bot.ALERT_TYPE_DAILY_SUMMARY == "DAILY_SUMMARY"
    assert len(stock_alert_key("A" * 10, SESSION, "v" * 20)) <= 120, "vừa cột dedup_key VARCHAR(120)"


def test_test_message():
    text = format_test_message(datetime(2026, 11, 30, 10, 15))
    assert text.startswith("[BANK STOCK ALERT] TEST | 2026-11-30 10:15") and "không phải tín hiệu" in text


# ===========================================================================
# Dựng tin nhắn từ kết quả các module phân tích
# ===========================================================================


def analysis_rows(**signal):
    indicators = {"open": 25.70, "close": 25.50, "volume": 12_500_000, "ma20": 24.80, "ma50": 24.20,
                  "rsi14": 57.2, "macd": 0.12, "macd_signal": 0.08}
    row = {"signal_label": "BULLISH_WATCH", "total_score": 5,
           "component_scores": {"trend": 2, "macd": 1, "rsi": 1, "wyckoff": 2, "volume": -1}, "reasons": []}
    row.update(signal)
    return indicators, row


def events_frame(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["event_type", "event_date", "support", "resistance", "volume_ratio"])


def test_build_stock_alert_from_analysis_rows():
    indicators, signal = analysis_rows(reasons=[
        "Trend MA +2: ...", "RSI +1: RSI14 75.0 >= 50",
        "Cờ quá mua: RSI14 75.0 >= 70 (chỉ để theo dõi, không đổi điểm)"])
    events = events_frame(("SOS_CANDIDATE", SESSION, 19.8, 25.2, 1.62),
                          ("SPRING_CANDIDATE", SESSION - timedelta(days=1), 19.8, 25.2, 1.0))  # ngày khác: bỏ qua
    alert = build_stock_alert("MBB", SESSION, indicators, signal, events, SETTINGS)
    assert alert.max_score == 7 and alert.total_score == 5 and alert.label == "BULLISH_WATCH"
    assert [n.event_type for n in alert.events] == ["SOS_CANDIDATE"]
    assert alert.flags == ("quá mua: RSI14 75.0 >= 70",), "bỏ phần chú thích dài của signal_engine"
    assert format_stock_alert(alert) == SAMPLE_TEXT.replace("RSI14: 57.2", "RSI14: 57.2").replace(
        "Volume -1\n", "Volume -1\nCờ: quá mua: RSI14 75.0 >= 70\n")


def test_build_flags_a_conflict_between_opposite_candidates():
    indicators, signal = analysis_rows(component_scores={"trend": 2, "macd": 1, "rsi": 1, "wyckoff": 0, "volume": 0},
                                       total_score=4)
    events = events_frame(("SPRING_CANDIDATE", SESSION, 19.8, 25.2, 1.0), ("UTAD_CANDIDATE", SESSION, 19.8, 25.2, 1.0))
    alert = build_stock_alert("MBB", SESSION, indicators, signal, events, SETTINGS)
    assert [n.event_type for n in alert.events] == ["SPRING_CANDIDATE", "UTAD_CANDIDATE"]
    assert any("xung đột" in flag for flag in alert.flags)
    text = format_stock_alert(alert)
    assert "Wyckoff: SPRING_CANDIDATE, UTAD_CANDIDATE" in text and "Cờ: xung đột" in text


def test_nan_volume_ratio_is_dropped_and_weights_set_the_maximum():
    indicators, signal = analysis_rows()
    events = events_frame(("SOS_CANDIDATE", SESSION, 19.8, 25.2, float("nan")))
    heavy = dataclasses.replace(SETTINGS, signals=dataclasses.replace(SETTINGS.signals, trend_weight=3, volume_weight=2))
    alert = build_stock_alert("MBB", SESSION, indicators, signal, events, heavy)
    assert alert.max_score == 3 + 1 + 1 + 2 + 2 and alert.events[0].volume_ratio is None


def test_no_alert_is_built_for_insufficient_or_missing_data():
    indicators, signal = analysis_rows()
    empty = events_frame()
    with pytest.raises(ValueError, match="INSUFFICIENT_DATA"):
        build_stock_alert("MBB", SESSION, indicators, dict(signal, signal_label="INSUFFICIENT_DATA"), empty, SETTINGS)
    with pytest.raises(ValueError, match="total_score"):
        build_stock_alert("MBB", SESSION, indicators, dict(signal, total_score=pd.NA), empty, SETTINGS)
    for name in ("close", "rsi14", "volume"):
        for bad in (float("nan"), float("inf")):
            with pytest.raises(ValueError, match=name):
                build_stock_alert("MBB", SESSION, dict(indicators, **{name: bad}), signal, empty, SETTINGS)


def range_bound_prices(count: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for k in range(count):
        base = 22.0 + 2.5 * math.sin(2 * math.pi * k / 13 + 0.3) + rng.uniform(-0.4, 0.4)
        if rng.random() < 0.07:
            base += rng.choice([-1, 1]) * rng.uniform(3, 5)
        close = round(base, 2)
        open_price = round(close + rng.uniform(-0.6, 0.6), 2)
        rows.append({"trading_date": day(k), "open": open_price, "close": close,
                     "high": round(max(close, open_price) + rng.uniform(0.05, 0.9), 2),
                     "low": round(min(close, open_price) - rng.uniform(0.05, 0.9), 2),
                     "volume": int(rng.uniform(700, 1300) * rng.choice([1, 1, 1, 3]))})
    frame = pd.DataFrame(rows)
    frame["volume"] = frame["volume"].astype("Int64")
    frame["trading_date"] = frame["trading_date"].astype("object")
    return frame


def test_alerts_from_the_real_analysis_modules():
    prices = range_bound_prices(300, 7)
    indicators = calculate_indicators(prices)
    events = detect_wyckoff_events(prices)
    signals = evaluate_signals(indicators, events, SETTINGS)
    scored = signals[signals["signal_label"] != "INSUFFICIENT_DATA"]
    built = flagged = with_events = 0
    for position in scored.index:
        when = signals.loc[position, "trading_date"]
        alert = build_stock_alert("MBB", when, indicators.loc[position], signals.loc[position], events, SETTINGS)
        text = format_stock_alert(alert)
        assert len(text) <= MAX_MESSAGE_LENGTH and text.startswith(f"[BANK STOCK ALERT] MBB | {when.isoformat()}")
        assert f"/ +{alert.max_score}" in text and "Reason: Trend MA" in text and text.endswith(DISCLAIMER)
        built += 1
        flagged += "Cờ:" in text
        with_events += "Evidence:" in text
    assert built == len(scored) > 200
    assert flagged > 0 and with_events > 0, "phải có ngày có cờ và có sự kiện Wyckoff, nếu không bài kiểm tra vô nghĩa"
    insufficient = signals[signals["signal_label"] == "INSUFFICIENT_DATA"].index[0]
    with pytest.raises(ValueError):
        build_stock_alert("MBB", day(0), indicators.loc[insufficient], signals.loc[insufficient], events, SETTINGS)


# ===========================================================================
# Gửi tin: thành công, retry, 429, lỗi 4xx, giãn cách
# ===========================================================================


def test_request_shape_and_success():
    client, session, clock = client_with([ok(4242)])
    result = client.send_message("xin chào")
    assert result == bot.SendResult(ok=True, attempts=1, message_id=4242, status_code=200, error=None)
    (call,) = session.calls
    assert call.url == f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    assert call.json == {"chat_id": "-1001234567890", "text": "xin chào"}, "văn bản thuần, không parse_mode"
    assert call.timeout == 10.0 and clock.sleeps == []


def test_http_200_without_ok_true_is_a_failure_and_is_not_retried():
    for payload in ({"ok": False, "description": "Bad Request: nope"}, {"result": {"message_id": 1}}, {"ok": "true"}, []):
        client, session, clock = client_with([Response(200, payload)])
        result = client.send_message("x")
        assert not result.ok and result.attempts == 1 and result.message_id is None and clock.sleeps == []
        assert "ok=true" in result.error


def test_message_id_is_optional_when_telegram_accepts_the_message():
    client, _, _ = client_with([Response(200, {"ok": True, "result": {}})])
    result = client.send_message("x")
    assert result.ok and result.message_id is None


def test_timeouts_and_connection_errors_are_retried_with_exponential_backoff():
    script = [requests.exceptions.ConnectTimeout("t"), requests.exceptions.ConnectionError("c"), ok(7)]
    client, session, clock = client_with(script)
    result = client.send_message("x")
    assert result.ok and result.attempts == 3 and result.message_id == 7
    # chờ 2s (backoff) rồi bù thêm 1s cho đủ khoảng cách 3s; chờ 4s (backoff gấp đôi), đã quá 3s nên không bù
    assert clock.sleeps == [2.0, 1.0, 4.0]
    assert [call.at for call in session.calls] == [0.0, 3.0, 7.0]


def test_retries_are_limited_and_the_last_error_is_reported():
    client, session, clock = client_with([failure(502, "Bad Gateway")] * 4)
    result = client.send_message("x")
    assert not result.ok and result.attempts == 4 == CFG.max_retries + 1
    assert result.status_code == 502 and result.error == "HTTP 502: Bad Gateway"
    assert clock.sleeps == [2.0, 1.0, 4.0, 8.0] and len(session.calls) == 4
    one_shot, session, clock = client_with([requests.exceptions.ReadTimeout("slow")],
                                           dataclasses.replace(CFG, max_retries=0))
    result = one_shot.send_message("x")
    assert not result.ok and result.attempts == 1 and clock.sleeps == [] and result.status_code is None
    assert result.error.startswith("ReadTimeout")


def test_a_server_error_followed_by_success():
    client, _, clock = client_with([Response(503, None), ok(9)])
    result = client.send_message("x")
    assert result.ok and result.attempts == 2 and clock.sleeps == [2.0, 1.0], "thân phản hồi không phải JSON vẫn xử lý được"


def test_http_429_waits_for_the_retry_after_that_telegram_asks_for():
    client, _, clock = client_with([failure(429, "Too Many Requests: retry after 7", retry_after=7), ok()])
    result = client.send_message("x")
    assert result.ok and result.attempts == 2 and clock.sleeps == [7.0], "retry_after được ưu tiên hơn backoff 2s"

    header_only = Response(429, {"ok": False, "description": "Too Many Requests"}, {"Retry-After": "5"})
    client, _, clock = client_with([header_only, ok()])
    assert client.send_message("x").ok and clock.sleeps == [5.0]

    client, _, clock = client_with([failure(429, "Too Many Requests"), ok()])  # không có retry_after: dùng backoff
    assert client.send_message("x").ok and clock.sleeps == [2.0, 1.0]


def test_retry_after_is_obeyed_however_long_it_is():
    
    for seconds in (7, 61, 120, 3600):
        client, session, clock = client_with([failure(429, "Too Many Requests", retry_after=seconds), ok(5)])
        result = client.send_message("x")
        assert result.ok and result.attempts == 2 and result.message_id == 5, seconds
        assert clock.sleeps == [float(seconds)] and len(session.calls) == 2
        assert session.calls[1].at == float(seconds), "không gọi lại trước khi hết retry_after"


def test_retry_after_takes_priority_over_the_backoff_even_when_shorter():
    client, session, clock = client_with([failure(429, "Too Many Requests", retry_after=1), ok()])
    assert client.send_message("x").ok
    assert clock.sleeps == [1.0, 2.0], "chờ 1s theo retry_after (không phải backoff 2s), rồi bù cho đủ giãn cách 3s"
    assert [call.at for call in session.calls] == [0.0, 3.0]


def test_repeated_429_is_still_bounded_by_max_retries():
    
    client, session, clock = client_with([failure(429, "Too Many Requests", retry_after=7)] * 4 + [ok()])
    result = client.send_message("x")
    assert not result.ok and result.attempts == 4 == CFG.max_retries + 1 and len(session.calls) == 4
    assert clock.sleeps == [7.0, 7.0, 7.0] and result.status_code == 429
    assert result.error == "HTTP 429: Too Many Requests"
    long_wait = [failure(429, "Too Many Requests", retry_after=3600)] * 4
    client, session, clock = client_with(long_wait)
    result = client.send_message("x")
    assert result.attempts == 4 and clock.sleeps == [3600.0] * 3 and not result.ok


def test_client_errors_are_final_and_not_retried():
    for status, description in ((401, "Unauthorized"), (400, "Bad Request: chat not found"),
                                (403, "Forbidden: bot was kicked from the group chat"), (404, "Not Found")):
        client, session, clock = client_with([failure(status, description), ok()])
        result = client.send_message("x")
        assert not result.ok and result.attempts == 1 and clock.sleeps == [] and len(session.calls) == 1
        assert result.error == f"HTTP {status}: {description}" and result.status_code == status


def test_other_request_exceptions_are_final():
    client, session, clock = client_with([requests.exceptions.InvalidURL("bad url"), ok()])
    result = client.send_message("x")
    assert not result.ok and result.attempts == 1 and clock.sleeps == [] and "InvalidURL" in result.error


def test_consecutive_messages_are_spaced_by_the_minimum_interval():
    client, session, clock = client_with([ok(1), ok(2), ok(3)])
    client.send_message("a")
    client.send_message("b")
    assert [call.at for call in session.calls] == [0.0, 3.0] and clock.sleeps == [3.0], "tin đầu không phải chờ"
    clock.now += 10  # đã qua đủ lâu: không chờ thêm
    client.send_message("c")
    assert session.calls[2].at == 13.0 and clock.sleeps == [3.0]


def test_a_text_over_the_limit_is_cut_before_sending():
    client, session, _ = client_with([ok()])
    assert client.send_message("x" * 10_000).ok
    sent = session.calls[0].json["text"]
    assert len(sent) == MAX_MESSAGE_LENGTH and sent.endswith("…")


def test_delivery_problems_are_returned_never_raised():
    scripts = [[requests.exceptions.Timeout("t")] * 4, [failure(500, "x")] * 4, [failure(401, "x")], [Response(200, {"ok": False})]]
    for script in scripts:
        client, _, _ = client_with(script)
        assert isinstance(client.send_message("x"), bot.SendResult)
    client, _, _ = client_with([ok()])
    for empty in ("", "   \n "):
        with pytest.raises(ValueError, match="rỗng"):
            client.send_message(empty)


def test_the_client_needs_a_token_and_a_chat_id():
    for changes in ({"bot_token": ""}, {"bot_token": "  "}, {"chat_id": ""}):
        with pytest.raises(ValueError, match="TELEGRAM"):
            TelegramClient(dataclasses.replace(CFG, **changes), Session(Clock(), []))


# ===========================================================================
# Bảo mật: token không lọt vào lỗi hay log
# ===========================================================================


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def test_the_token_never_appears_in_errors_or_logs():
    leaky = (f"HTTPSConnectionPool(host='api.telegram.org', port=443): Max retries exceeded with url: "
             f"/bot{TOKEN}/sendMessage (Caused by ConnectTimeoutError)")
    scripts = [
        [requests.exceptions.ConnectTimeout(leaky)] * 4,
        [requests.exceptions.InvalidURL(leaky)],
        [failure(400, f"Bad Request: invalid url /bot{TOKEN}/sendMessage")],
        [Response(200, {"ok": False, "description": f"echo {TOKEN}"})],
    ]
    capture, logger = Capture(), logging.getLogger("app.notification.telegram_bot")
    logger.addHandler(capture)
    previous = logger.level
    logger.setLevel(logging.DEBUG)
    try:
        for script in scripts:
            client, _, _ = client_with(script)
            result = client.send_message("x")
            assert not result.ok and TOKEN not in result.error and "AAH_abc" not in result.error
            assert bot._REDACTED in result.error
    finally:
        logger.removeHandler(capture)
        logger.setLevel(previous)
    assert capture.lines, "phải có log để kiểm tra"
    assert all(TOKEN not in line and "AAH_abc" not in line for line in capture.lines)


def test_a_token_of_an_unusual_shape_is_still_removed():
    odd = dataclasses.replace(CFG, bot_token="12345:xyz")
    leaky = requests.exceptions.ConnectionError("url /bot12345:xyz/sendMessage")
    client, _, _ = client_with([leaky] * 4, odd)  # lỗi mạng được retry: đủ kịch bản cho 4 lần gọi
    result = client.send_message("x")
    assert "12345:xyz" not in result.error and bot._REDACTED in result.error


def test_any_token_shaped_text_is_removed_not_only_the_configured_token():
    """Ví dụ: Telegram hay thư viện nhắc tới một token khác (token cũ vừa đổi) trong thông báo lỗi."""
    other = "987654321:BBBcccDDDeeeFFFggg_hhh-III1234567890"
    client, _, _ = client_with([failure(400, f"Bad Request near {other}")])
    result = client.send_message("x")
    assert other not in result.error and bot._REDACTED in result.error


def test_error_texts_are_short():
    client, _, _ = client_with([failure(400, "x" * 5000)])
    assert len(client.send_message("y").error) <= bot.MAX_ERROR_LENGTH + len("HTTP 400: ")


# ===========================================================================
# Tích hợp với repository và CLI
# ===========================================================================


class Recorder:
    def __init__(self) -> None:
        self.calls: list = []

    def execute(self, clause, params=None):
        self.calls.append((str(clause), params))
        return SimpleNamespace(rowcount=1)


def test_the_send_result_can_be_recorded_by_the_repository():
    repository = pytest.importorskip("app.data.repository")
    repo = repository.StockRepository(load_settings({"DATABASE_URL": "x", "FHSC_API_KEY": "k"}), engine=object())
    client, _, _ = client_with([requests.exceptions.Timeout("t"), ok(555)])
    sent = client.send_message("x")
    rec = Recorder()
    repo.mark_alert_sent(rec, 11, sent.message_id, sent.attempts)
    assert rec.calls[0][1] == {"alert_id": 11, "telegram_message_id": 555, "attempts": 2}

    client, _, _ = client_with([failure(401, "Unauthorized")])
    failed = client.send_message("x")
    rec = Recorder()
    repo.mark_alert_failed(rec, 12, failed.error, failed.attempts)
    assert rec.calls[0][1] == {"alert_id": 12, "error_message": "HTTP 401: Unauthorized", "attempts": 1}
    key = stock_alert_key("MBB", SESSION, "v1")
    pending = rec.calls and repo.get_or_create_pending_alert  # hàm tồn tại với đúng khóa dedup
    assert pending and len(key) <= 120


class FakeRequestsSession:
    """Replaces requests.Session for the CLI test; never touches the network."""

    outcome = ok(31337)

    def post(self, url, json=None, timeout=None):
        return FakeRequestsSession.outcome


def run_cli(env: dict[str, str], outcome=None):
    import io
    from contextlib import redirect_stdout

    import app.config as config
    backup, real_session = dict(os.environ), requests.Session
    os.environ.clear()
    os.environ.update(env)
    config.get_settings.cache_clear()
    FakeRequestsSession.outcome = outcome or ok(31337)
    requests.Session = FakeRequestsSession
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer):
            code = bot.main([])
    finally:
        requests.Session = real_session
        os.environ.clear()
        os.environ.update(backup)
        config.get_settings.cache_clear()
    return code, buffer.getvalue()


CLI_ENV = {"DATABASE_URL": "postgresql+psycopg://u:p@db:5432/x", "FHSC_API_KEY": "k",
           "TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "-1001234567890", "DATA_SOURCE": "fhsc"}


def test_cli_sends_a_test_message_and_never_prints_the_token():
    code, output = run_cli(CLI_ENV)
    assert code == 0 and "message_id=31337" in output and TOKEN not in output
    code, output = run_cli(CLI_ENV, failure(401, f"Unauthorized {TOKEN}"))
    assert code == 1 and "HTTP 401" in output and TOKEN not in output


def test_cli_reports_a_missing_telegram_configuration():
    code, output = run_cli({k: v for k, v in CLI_ENV.items() if not k.startswith("TELEGRAM")})
    assert code == 2 and "TELEGRAM_BOT_TOKEN" in output and "TELEGRAM_CHAT_ID" in output
