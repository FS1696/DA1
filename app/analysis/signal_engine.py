"""Signal engine: weighted score, label and reasons for each session (spec section 9).

Pure pandas module (spec section 9): no database, no Telegram. It only scores; deciding whether
to send an alert (label change, new Wyckoff candidate, one alert per ticker per day, only the
latest session) belongs to the pipeline.

Scoring of one session T (spec 9.1; a component is its sign times its weight in SignalSettings):

* trend: +1 if Close > MA20 > MA50, -1 if Close < MA20 < MA50, else 0
* macd: +1 if MACD > Signal, -1 if MACD < Signal, 0 if they are equal
* rsi: +1 if RSI14 >= 50, else -1; the 70/30 levels only add an overbought/oversold flag
* wyckoff: +1 for a SPRING/SOS candidate on T, -1 for UTAD/SOW, 0 when none or when both
  directions occur on T (a conflict, which is recorded in the reasons)
* volume: +1 for a volume above 1.5 x Volume MA20 on a rising candle (Close > Open), -1 on a
  falling candle (Close < Open), else 0

The label comes from the total (spec 9.2). A session without enough history (fewer than
``min_history_sessions`` = 53 completed sessions before it, the 50-session Wyckoff window plus
3 sessions of pivot padding) or with a missing input or indicator is INSUFFICIENT_DATA: no score
and no component scores. Such a session is never scored with a Wyckoff component that could not
be evaluated.

Input: the output of ``calculate_indicators`` (price history plus the 7 indicator columns) and
the output of ``detect_wyckoff_events``. Output: a DataFrame with the columns the repository
expects (``SIGNAL_COLUMNS``). Each session uses its own row and its own events only, so adding
later rows never changes an earlier result.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Final

import pandas as pd

from app.analysis.wyckoff import EVENT_TYPES, SOS, SOW, SPRING, UTAD
from app.config import Settings, SignalSettings

__all__ = [
    "COMPONENTS",
    "LABELS",
    "SIGNAL_COLUMNS",
    "classify_score",
    "evaluate_signals",
]

LABEL_BULLISH: Final[str] = "BULLISH_WATCH"
LABEL_BEARISH: Final[str] = "BEARISH_RISK"
LABEL_NEUTRAL: Final[str] = "NEUTRAL"
LABEL_INSUFFICIENT: Final[str] = "INSUFFICIENT_DATA"
LABELS: Final[tuple[str, ...]] = (LABEL_BULLISH, LABEL_BEARISH, LABEL_NEUTRAL, LABEL_INSUFFICIENT)

# Khớp StockRepository.SIGNAL_COLUMNS để đưa thẳng vào upsert_signal_results.
SIGNAL_COLUMNS: Final[tuple[str, ...]] = (
    "trading_date", "total_score", "component_scores", "signal_label", "reasons",
)
COMPONENTS: Final[tuple[str, ...]] = ("trend", "macd", "rsi", "wyckoff", "volume")

INDICATOR_INPUTS: Final[tuple[str, ...]] = (
    "ma20", "ma50", "rsi14", "macd", "macd_signal", "volume_ma20",
)
PRICE_INPUTS: Final[tuple[str, ...]] = ("open", "close", "volume")
REQUIRED_COLUMNS: Final[tuple[str, ...]] = ("trading_date", *PRICE_INPUTS, *INDICATOR_INPUTS)

BULLISH_EVENTS: Final[frozenset[str]] = frozenset({SPRING, SOS})
BEARISH_EVENTS: Final[frozenset[str]] = frozenset({UTAD, SOW})
RSI_MIDLINE: Final[float] = 50.0
# Giá tính theo nghìn đồng với 4 chữ số thập phân; chênh lệch dưới 1e-9 chỉ là nhiễu dấu phẩy
# động (ví dụ EMA của chuỗi giá phẳng), nên coi là "bằng nhau".
_TOLERANCE: Final[float] = 1e-9


def classify_score(total: int, settings: SignalSettings) -> str:
    """Return the label of a total score (spec 9.2): >= bullish, <= bearish, else NEUTRAL."""
    if total >= settings.bullish_threshold:
        return LABEL_BULLISH
    if total <= settings.bearish_threshold:
        return LABEL_BEARISH
    return LABEL_NEUTRAL


def _direction(left: float, right: float) -> int:
    """+1 if left > right, -1 if left < right, 0 if equal (within floating-point noise)."""
    difference = left - right
    if abs(difference) <= _TOLERANCE:
        return 0
    return 1 if difference > 0 else -1


def _signed(score: int) -> str:
    return f"{score:+d}" if score else "0"


# ---------------------------------------------------------------------------
# Từng thành phần: trả về (điểm, lý do)
# ---------------------------------------------------------------------------


def _trend(close: float, ma20: float, ma50: float, weight: int) -> tuple[int, str]:
    above, ordered = _direction(close, ma20), _direction(ma20, ma50)
    values = f"Close {close:.2f}, MA20 {ma20:.2f}, MA50 {ma50:.2f}"
    if above > 0 and ordered > 0:
        return weight, f"Trend MA {_signed(weight)}: Close > MA20 > MA50 ({values})"
    if above < 0 and ordered < 0:
        return -weight, f"Trend MA {_signed(-weight)}: Close < MA20 < MA50 ({values})"
    return 0, f"Trend MA 0: giá và các đường MA chưa cùng chiều ({values})"


def _macd(macd: float, signal: float, weight: int) -> tuple[int, str]:
    values = f"MACD {macd:.4f}, Signal {signal:.4f}"
    direction = _direction(macd, signal)
    if direction > 0:
        return weight, f"MACD {_signed(weight)}: MACD > Signal ({values})"
    if direction < 0:
        return -weight, f"MACD {_signed(-weight)}: MACD < Signal ({values})"
    return 0, f"MACD 0: MACD bằng Signal ({values})"


def _rsi(rsi: float, weight: int) -> tuple[int, str]:
    if rsi >= RSI_MIDLINE:
        return weight, f"RSI {_signed(weight)}: RSI14 {rsi:.1f} >= {RSI_MIDLINE:g}"
    return -weight, f"RSI {_signed(-weight)}: RSI14 {rsi:.1f} < {RSI_MIDLINE:g}"


def _wyckoff(types: set[str], weight: int) -> tuple[int, str]:
    bullish, bearish = sorted(types & BULLISH_EVENTS), sorted(types & BEARISH_EVENTS)
    if bullish and bearish:
        both = ", ".join(sorted(types))
        return 0, f"Wyckoff 0: xung đột giữa các candidate trái chiều ({both})"
    if bullish:
        return weight, f"Wyckoff {_signed(weight)}: {', '.join(bullish)}"
    if bearish:
        return -weight, f"Wyckoff {_signed(-weight)}: {', '.join(bearish)}"
    return 0, "Wyckoff 0: không có candidate trong phiên"


def _volume(
    volume: float, average: float, open_price: float, close: float, multiplier: float, weight: int
) -> tuple[int, str]:
    values = f"Volume {volume:,.0f}, VMA20 {average:,.0f}"
    if not (average > 0.0 and volume > multiplier * average):
        return 0, f"Volume 0: volume không vượt {multiplier:g} x VMA20 ({values})"
    if close > open_price:
        text = f"volume > {multiplier:g} x VMA20 và nến tăng ({values})"
        return weight, f"Volume {_signed(weight)}: {text}"
    if close < open_price:
        text = f"volume > {multiplier:g} x VMA20 và nến giảm ({values})"
        return -weight, f"Volume {_signed(-weight)}: {text}"
    return 0, f"Volume 0: volume đột biến nhưng Close bằng Open ({values})"


def _rsi_flags(rsi: float, overbought: float, oversold: float) -> list[str]:
    """Overbought/oversold flags (spec 9.1): information only, they never change the score."""
    if rsi >= overbought:
        return [f"Cờ quá mua: RSI14 {rsi:.1f} >= {overbought:g} (chỉ để theo dõi, không đổi điểm)"]
    if rsi <= oversold:
        return [f"Cờ quá bán: RSI14 {rsi:.1f} <= {oversold:g} (chỉ để theo dõi, không đổi điểm)"]
    return []


# ---------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------


def _as_date(value: object) -> date:
    if isinstance(value, datetime):  # gồm cả pd.Timestamp
        return value.date()
    if isinstance(value, date):
        return value
    raise ValueError(f"giá trị {value!r} không phải ngày.")


def _validate_prices(prices: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in prices.columns]
    if missing:
        raise ValueError(
            f"DataFrame chỉ báo thiếu cột {missing}; cột hiện có: {list(prices.columns)}"
        )
    if prices.empty:
        return
    dates = prices["trading_date"]
    if dates.isna().any():
        raise ValueError("trading_date có giá trị thiếu.")
    if not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError(
            "DataFrame chỉ báo phải sort tăng dần theo trading_date và không có ngày trùng."
        )


def _events_by_date(events: pd.DataFrame) -> dict[date, set[str]]:
    """Group Wyckoff event types by event_date; reject an unknown event type."""
    if events.empty:
        return {}
    missing = [column for column in ("event_type", "event_date") if column not in events.columns]
    if missing:
        raise ValueError(f"DataFrame sự kiện Wyckoff thiếu cột {missing}.")
    grouped: dict[date, set[str]] = {}
    for event_type, event_date in zip(events["event_type"], events["event_date"]):
        if event_type not in EVENT_TYPES:
            raise ValueError(
                f"event_type {event_type!r} không phải sự kiện Wyckoff v1 {EVENT_TYPES}."
            )
        grouped.setdefault(_as_date(event_date), set()).add(event_type)
    return grouped


# ---------------------------------------------------------------------------
# Chấm điểm
# ---------------------------------------------------------------------------


def _insufficient(reason: str, session: date) -> dict[str, object]:
    return {
        "trading_date": session,
        "total_score": None,
        "component_scores": {},
        "signal_label": LABEL_INSUFFICIENT,
        "reasons": [reason],
    }


def evaluate_signals(
    prices: pd.DataFrame,
    events: pd.DataFrame,
    settings: Settings,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Score every session of ``prices`` (or only those in ``start_date..end_date``).

    prices: output of ``calculate_indicators`` for the FULL stored history of one ticker (the
        number of rows before a session is the number of completed sessions before it). It is
        not modified.
    events: output of ``detect_wyckoff_events``; may be empty. Only the events dated exactly on a
        session count for that session.
    settings: weights and thresholds (``settings.signals``), RSI levels (``settings.indicators``),
        the volume multiplier (``settings.wyckoff.volume_spike_multiplier``) and the minimum
        history: ``settings.min_history_sessions`` (53) completed sessions BEFORE the session,
        so the first session that is scored is the one at 0-based position 53 (the 54th row).
    start_date, end_date: evaluate only the sessions inside this inclusive window; the sessions
        before it still count as history.
    Returns: DataFrame with ``SIGNAL_COLUMNS``, one row per evaluated session in date order.
        ``total_score`` is Int64 (NA for INSUFFICIENT_DATA), ``component_scores`` a dict of
        ints for ``COMPONENTS`` ({} when insufficient) and ``reasons`` a list of strings: one line
        per component (also for 0 points) followed by the overbought/oversold flag if any.
    Raises ValueError for missing columns, unsorted or repeated dates, or an unknown event type.
    """
    weights = settings.signals
    _validate_prices(prices)
    by_date = _events_by_date(events)
    window_start = None if start_date is None else _as_date(start_date)
    window_end = None if end_date is None else _as_date(end_date)
    columns = {
        name: pd.to_numeric(prices[name], errors="coerce").astype("float64").to_numpy()
        for name in (*PRICE_INPUTS, *INDICATOR_INPUTS)
    }

    rows: list[dict[str, object]] = []
    for position, raw_date in enumerate(prices["trading_date"]):
        session = _as_date(raw_date)
        if window_start is not None and session < window_start:
            continue
        if window_end is not None and session > window_end:
            break
        # min_history_sessions là số phiên hoàn tất TRƯỚC phiên T (50 phiên range + 3 phiên đệm
        # trái của Wyckoff), không tính chính T: phiên đầu tiên được chấm là position 53.
        prior_sessions = position
        if prior_sessions < settings.min_history_sessions:
            needed = settings.min_history_sessions
            rows.append(_insufficient(
                f"Chưa đủ lịch sử: có {prior_sessions} phiên hoàn tất trước phiên này, "
                f"cần ít nhất {needed}.", session))
            continue
        value = {name: float(values[position]) for name, values in columns.items()}
        missing_prices = [name for name in PRICE_INPUTS if not math.isfinite(value[name])]
        if missing_prices:
            rows.append(_insufficient(
                f"Dữ liệu đầu vào thiếu: {', '.join(missing_prices)}.", session))
            continue
        missing_indicators = [name for name in INDICATOR_INPUTS if not math.isfinite(value[name])]
        if missing_indicators:
            rows.append(_insufficient(
                f"Chỉ báo chưa đủ dữ liệu khởi tạo: {', '.join(missing_indicators)}.", session))
            continue

        scored = {
            "trend": _trend(value["close"], value["ma20"], value["ma50"], weights.trend_weight),
            "macd": _macd(value["macd"], value["macd_signal"], weights.macd_weight),
            "rsi": _rsi(value["rsi14"], weights.rsi_weight),
            "wyckoff": _wyckoff(by_date.get(session, set()), weights.wyckoff_weight),
            "volume": _volume(value["volume"], value["volume_ma20"], value["open"], value["close"],
                              settings.wyckoff.volume_spike_multiplier, weights.volume_weight),
        }
        component_scores = {name: int(scored[name][0]) for name in COMPONENTS}
        total = sum(component_scores.values())
        reasons = [scored[name][1] for name in COMPONENTS]
        reasons += _rsi_flags(value["rsi14"], settings.indicators.rsi_overbought,
                              settings.indicators.rsi_oversold)
        rows.append({
            "trading_date": session,
            "total_score": total,
            "component_scores": component_scores,
            "signal_label": classify_score(total, weights),
            "reasons": reasons,
        })

    frame = pd.DataFrame(rows, columns=list(SIGNAL_COLUMNS))
    frame["total_score"] = pd.array(frame["total_score"].tolist(), dtype="Int64")
    frame["trading_date"] = frame["trading_date"].astype("object")
    return frame
