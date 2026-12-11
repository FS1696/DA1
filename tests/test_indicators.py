from __future__ import annotations

import math
import random
import re
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.analysis.indicators import (
    INDICATOR_COLUMNS,
    calculate_indicators,
    macd_lines,
    preceding_volume_average,
    simple_moving_average,
    wilder_rsi,
)

START = date(2026, 1, 5)


def prices_frame(closes, volumes=None) -> pd.DataFrame:
    
    count = len(closes)
    volumes = [1000 + 10 * i for i in range(count)] if volumes is None else volumes
    frame = pd.DataFrame(
        {
            "trading_date": [START + timedelta(days=i) for i in range(count)],
            "open": [float(c) for c in closes],
            "high": [float(c) + 0.5 for c in closes],
            "low": [float(c) - 0.5 for c in closes],
            "close": [float(c) for c in closes],
            "volume": pd.array(volumes, dtype="Int64"),
        }
    )
    frame["trading_date"] = frame["trading_date"].astype("object")
    return frame


def random_walk(count: int, seed: int = 11) -> list[float]:
    rng = random.Random(seed)
    price, out = 25.0, []
    for _ in range(count):
        price = max(1.0, price + rng.uniform(-0.8, 0.8))
        out.append(round(price, 4))
    return out


def same(actual, expected, tolerance=1e-9) -> bool:
    return math.isclose(float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance)


def assert_series(actual: pd.Series, expected: list, tolerance=1e-9) -> None:
    
    assert len(actual) == len(expected)
    for position, (got, want) in enumerate(zip(actual.tolist(), expected)):
        if want is None:
            assert math.isnan(got), f"vị trí {position}: mong NaN, nhận {got}"
        else:
            assert same(got, want, tolerance), f"vị trí {position}: mong {want}, nhận {got}"


# ---------------------------------------------------------------------------
# Tham chiếu độc lập, viết trực tiếp theo câu chữ của mục 7.1 bằng Python thuần
# ---------------------------------------------------------------------------


def ref_sma(values, period):
    return [None if i + 1 < period else sum(values[i + 1 - period : i + 1]) / period for i in range(len(values))]


def ref_ema(values, span, min_periods):
    
    alpha = 2.0 / (span + 1)
    out, previous = [], None
    for i, value in enumerate(values):
        previous = value if previous is None else alpha * value + (1 - alpha) * previous
        out.append(previous if i + 1 >= min_periods else None)
    return out


def ref_macd(closes, fast=12, slow=26, signal=9):
    fast_ema, slow_ema = ref_ema(closes, fast, fast), ref_ema(closes, slow, slow)
    macd = [None if a is None or b is None else a - b for a, b in zip(fast_ema, slow_ema)]
    first = next(i for i, v in enumerate(macd) if v is not None)
    valid_signal = ref_ema(macd[first:], signal, signal)  # chỉ tính trên chuỗi MACD hợp lệ
    line = [None] * first + valid_signal
    hist = [None if m is None or s is None else m - s for m, s in zip(macd, line)]
    return macd, line, hist


def ref_rsi(closes, period=14):
    
    values = [Fraction(str(c)) for c in closes]
    change = [b - a for a, b in zip(values, values[1:])]
    gain = [c if c > 0 else Fraction(0) for c in change]
    loss = [-c if c < 0 else Fraction(0) for c in change]
    out = [None] * len(values)
    if len(values) <= period:
        return out
    avg_gain, avg_loss = sum(gain[:period]) / period, sum(loss[:period]) / period

    def rsi(g, l):
        if l == 0:
            return Fraction(100) if g > 0 else Fraction(50)
        return 100 - 100 / (1 + g / l)

    out[period] = float(rsi(avg_gain, avg_loss))
    for i in range(period, len(change)):
        avg_gain = (avg_gain * (period - 1) + gain[i]) / period
        avg_loss = (avg_loss * (period - 1) + loss[i]) / period
        out[i + 1] = float(rsi(avg_gain, avg_loss))
    return out


# ---------------------------------------------------------------------------
# Giá trị tính tay
# ---------------------------------------------------------------------------


def test_sma_by_hand():
    assert_series(simple_moving_average(pd.Series([1.0, 2, 3, 4, 5]), 3), [None, None, 2, 3, 4])


def test_rsi_by_hand_with_period_2():
    # closes 10, 11, 10.5, 11.5, 11 -> changes +1, -0.5, +1, -0.5
    # i=2: avg gain (1+0)/2 = 0.5, avg loss (0+0.5)/2 = 0.25 -> RSI = 100 * 0.5 / 0.75
    # i=3: avg gain (0.5*1+1)/2 = 0.75, avg loss (0.25*1+0)/2 = 0.125 -> 100 * 0.75 / 0.875
    # i=4: avg gain (0.75*1+0)/2 = 0.375, avg loss (0.125*1+0.5)/2 = 0.3125 -> 100 * 0.375 / 0.6875
    rsi = wilder_rsi(pd.Series([10.0, 11.0, 10.5, 11.5, 11.0]), 2)
    assert_series(rsi, [None, None, 200 / 3, 600 / 7, 600 / 11])


def test_macd_by_hand():
    # fast=2 (alpha 2/3), slow=3 (alpha 1/2), signal=2 (alpha 2/3), closes 3, 6, 9, 12
    # EMA fast: 3, 5, 23/3, 95/9      EMA slow: 3, 4.5, 6.75, 9.375 (valid from the 3rd bar)
    # MACD: 23/3 - 27/4 = 11/12 and 95/9 - 75/8 = 85/72
    # signal over the valid MACD only: 11/12, then 11/12 + 2/3 * (85/72 - 11/12) = 59/54
    # histogram: 85/72 - 59/54 = 19/216
    lines = macd_lines(pd.Series([3.0, 6.0, 9.0, 12.0]), 2, 3, 2)
    assert_series(lines["macd"], [None, None, 11 / 12, 85 / 72])
    assert_series(lines["macd_signal"], [None, None, None, 59 / 54])
    assert_series(lines["macd_histogram"], [None, None, None, 19 / 216])


def test_volume_average_by_hand_excludes_the_current_day():
    average = preceding_volume_average(pd.Series([10.0, 20.0, 30.0, 40.0, 1000.0]), 3)
    # day 3 uses days 0-2 (10, 20, 30); day 4 uses days 1-3 (20, 30, 40) and ignores its own 1000
    assert_series(average, [None, None, None, 20.0, 30.0])


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

# Chuỗi giá mẫu RSI thường được trích dẫn trong tài liệu hướng dẫn công khai (33 phiên) và RSI14
# tương ứng, làm tròn 2 chữ số. Giá trị thứ 15 (41.91) đã được tính lại bằng số học phân số chính xác.
PUBLISHED_CLOSES = [
    44.3389, 44.0902, 44.1497, 43.6124, 44.3278, 44.8264, 45.0955, 45.4245, 45.8433, 46.0826,
    45.8931, 46.0328, 45.6140, 46.2820, 46.2820, 46.0028, 46.0328, 46.4116, 46.2222, 45.6439,
    46.2122, 46.2521, 45.7137, 46.4515, 45.7835, 45.3548, 44.0288, 44.1783, 44.2220, 44.5673,
    43.4205, 42.6628, 43.1314,
]
PUBLISHED_RSI = [
    70.53, 66.32, 66.55, 69.41, 66.36, 57.97, 62.93, 63.26, 56.06, 62.38,
    54.71, 50.42, 39.99, 41.46, 41.91, 45.46, 37.30, 33.08, 37.77,
]


def test_rsi_matches_a_published_example():
    rsi = wilder_rsi(pd.Series(PUBLISHED_CLOSES), 14)
    assert rsi.first_valid_index() == 14, "RSI14 cần 15 phiên: giá trị đầu tiên ở phiên thứ 15"
    assert [round(v, 2) for v in rsi.dropna()] == PUBLISHED_RSI


def test_rsi_matches_the_exact_reference_on_long_series():
    closes = random_walk(300)
    assert_series(wilder_rsi(pd.Series(closes), 14), ref_rsi(closes, 14), tolerance=1e-9)
    assert_series(wilder_rsi(pd.Series(closes), 7), ref_rsi(closes, 7), tolerance=1e-9)


def test_rsi_gain_and_loss_edge_cases():
    def valid(closes):
        return wilder_rsi(pd.Series([float(c) for c in closes]), 14).dropna().tolist()

    assert valid([10] * 25) == [50.0] * 11, "không biến động: RSI = 50"
    assert valid(range(1, 31)) == [100.0] * 16, "chỉ tăng: loss = 0 và gain > 0 -> 100"
    assert valid(range(30, 0, -1)) == [0.0] * 16, "chỉ giảm: gain = 0 và loss > 0 -> 0"
    assert valid(list(range(1, 17)) + [16] * 10) == [100.0] * 12, "tăng rồi đi ngang: loss vẫn 0 -> 100"
    assert valid(list(range(30, 14, -1)) + [15] * 10) == [0.0] * 12, "giảm rồi đi ngang: gain vẫn 0 -> 0"
    flat_then_up = valid([10] * 15 + [11])
    assert flat_then_up == [50.0, 100.0], "14 phiên đi ngang -> 50; phiên tăng đầu tiên: loss = 0, gain > 0 -> 100"
    assert all(0.0 <= v <= 100.0 for v in valid(random_walk(200)))


def test_rsi_rejects_invalid_period():
    with pytest.raises(ValueError):
        wilder_rsi(pd.Series([1.0, 2.0, 3.0]), 0)
    assert wilder_rsi(pd.Series([1.0, 2.0, 3.0]), 14).isna().all()


# ---------------------------------------------------------------------------
# MA, MACD, Volume MA trên chuỗi dài
# ---------------------------------------------------------------------------


def test_moving_averages_match_reference():
    closes = random_walk(120)
    result = calculate_indicators(prices_frame(closes))
    assert_series(result["ma20"], ref_sma(closes, 20))
    assert_series(result["ma50"], ref_sma(closes, 50))


def test_macd_matches_reference():
    closes = random_walk(150)
    result = calculate_indicators(prices_frame(closes))
    macd, signal, histogram = ref_macd(closes)
    assert_series(result["macd"], macd)
    assert_series(result["macd_signal"], signal)
    assert_series(result["macd_histogram"], histogram)
    valid = result.dropna(subset=["macd_signal"])
    assert (valid["macd_histogram"] - (valid["macd"] - valid["macd_signal"])).abs().max() < 1e-12


def test_macd_of_a_flat_price_is_zero():
    result = calculate_indicators(prices_frame([20.0] * 60))
    for column in ("macd", "macd_signal", "macd_histogram"):
        assert (result[column].dropna().abs() < 1e-12).all()


def test_volume_ma_matches_reference_and_ignores_day_t():
    volumes = [random.Random(5).randint(100, 900) + i for i in range(60)]
    closes = random_walk(60)
    result = calculate_indicators(prices_frame(closes, volumes))
    expected = [None if i < 20 else sum(volumes[i - 20 : i]) / 20 for i in range(60)]
    assert_series(result["volume_ma20"], expected)

    spiked = list(volumes)
    spiked[40] *= 50  # volume đột biến ở ngày T = 40
    after = calculate_indicators(prices_frame(closes, spiked))
    assert same(after["volume_ma20"][40], result["volume_ma20"][40]), "volume ngày T không được vào VMA20 của chính T"
    assert not same(after["volume_ma20"][41], result["volume_ma20"][41]), "nhưng phải vào VMA20 của ngày kế tiếp"


def test_first_valid_position_of_each_indicator():
    result = calculate_indicators(prices_frame(random_walk(80)))
    first = {column: int(result[column].first_valid_index()) for column in INDICATOR_COLUMNS}
    assert first == {"ma20": 19, "ma50": 49, "rsi14": 14, "macd": 25,
                     "macd_signal": 33, "macd_histogram": 33, "volume_ma20": 20}
    for column in INDICATOR_COLUMNS:
        assert result[column].iloc[first[column]:].notna().all(), f"{column} không được thủng sau warm-up"
        assert result[column].iloc[: first[column]].isna().all(), f"{column} phải là NaN trong warm-up"


def test_no_look_ahead_adding_later_rows_never_changes_earlier_values():
    prices = prices_frame(random_walk(130))
    full = calculate_indicators(prices)
    for rows in (30, 55, 80, 129):
        prefix = calculate_indicators(prices.head(rows))
        pd.testing.assert_frame_equal(prefix[list(INDICATOR_COLUMNS)], full.head(rows)[list(INDICATOR_COLUMNS)],
                                      check_exact=False, atol=1e-9)


# ---------------------------------------------------------------------------
# Đầu vào / đầu ra
# ---------------------------------------------------------------------------


def test_output_keeps_input_columns_index_and_does_not_modify_input():
    prices = prices_frame(random_walk(70))
    prices.index = pd.Index(range(100, 170))
    before = prices.copy(deep=True)
    result = calculate_indicators(prices)
    pd.testing.assert_frame_equal(prices, before)
    assert list(result.columns) == list(prices.columns) + list(INDICATOR_COLUMNS)
    assert result.index.equals(prices.index)
    assert all(str(result[column].dtype) == "float64" for column in INDICATOR_COLUMNS)
    pd.testing.assert_frame_equal(result[list(prices.columns)], prices)


def test_short_and_empty_histories():
    short = calculate_indicators(prices_frame(random_walk(10)))
    assert short[list(INDICATOR_COLUMNS)].isna().all().all(), "chưa đủ dữ liệu: mọi chỉ báo là NaN, không lỗi"
    empty = calculate_indicators(prices_frame(random_walk(5)).iloc[0:0])
    assert empty.empty and list(empty.columns[-7:]) == list(INDICATOR_COLUMNS)
    assert all(str(empty[column].dtype) == "float64" for column in INDICATOR_COLUMNS)


def test_invalid_input_is_rejected():
    good = prices_frame(random_walk(30))
    with pytest.raises(ValueError, match="volume"):
        calculate_indicators(good.drop(columns=["volume"]))
    with pytest.raises(ValueError, match="close"):
        calculate_indicators(good.drop(columns=["close"]))
    with pytest.raises(ValueError, match="sort tăng dần"):
        calculate_indicators(good.iloc[::-1])
    with pytest.raises(ValueError, match="sort tăng dần"):
        calculate_indicators(pd.concat([good, good.iloc[[5]]], ignore_index=True))
    with pytest.raises(ValueError, match="trading_date"):
        calculate_indicators(good.assign(trading_date=[None] + list(good["trading_date"][1:])))
    for bad in (float("nan"), float("inf")):
        broken = good.copy()
        broken.loc[10, "close"] = bad
        with pytest.raises(ValueError, match="close"):
            calculate_indicators(broken)
    missing_volume = good.copy()
    missing_volume["volume"] = pd.array([None if i == 3 else 1000 for i in range(30)], dtype="Int64")
    with pytest.raises(ValueError, match="volume"):
        calculate_indicators(missing_volume)


def test_input_dtypes_from_the_repository_are_accepted():
    prices = prices_frame(random_walk(60))
    assert str(prices["volume"].dtype) == "Int64" and prices["trading_date"].dtype == object
    assert calculate_indicators(prices)["ma20"].notna().sum() == 41


def test_indicator_columns_match_the_database_and_the_repository():
    schema = Path(__file__).resolve().parents[1] / "db" / "init.sql"
    if schema.exists():
        block = re.search(r"CREATE TABLE IF NOT EXISTS technical_indicators \((.*?)\n\);", schema.read_text(encoding="utf-8"), re.S)
        columns = re.findall(r"^\s{4}(\w+)\s+NUMERIC", block.group(1), re.M)
        assert tuple(columns) == INDICATOR_COLUMNS, "tên cột chỉ báo lệch với technical_indicators trong init.sql"
    repository = pytest.importorskip("app.data.repository")
    assert tuple(repository.INDICATOR_COLUMNS) == INDICATOR_COLUMNS
