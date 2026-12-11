from __future__ import annotations

import dataclasses
import json
import math
import random
from datetime import date, timedelta
from statistics import median
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.analysis.indicators import calculate_indicators
from app.analysis.wyckoff import (
    EVENT_COLUMNS,
    Pivot,
    choose_cluster,
    cluster_pivots,
    detect_wyckoff_events,
    find_pivots,
    find_range,
    required_prior_sessions,
)
from app.config import WyckoffSettings, load_settings

START = date(2026, 1, 5)
SPRING, SOS, UTAD, SOW = "SPRING_CANDIDATE", "SOS_CANDIDATE", "UTAD_CANDIDATE", "SOW_CANDIDATE"


def day(position: int) -> date:
    return START + timedelta(days=position)


def make_prices(highs, lows, closes=None, volumes=None) -> pd.DataFrame:
    
    count = len(highs)
    closes = [(h + l) / 2 for h, l in zip(highs, lows)] if closes is None else closes
    volumes = [1000] * count if volumes is None else volumes
    frame = pd.DataFrame(
        {
            "trading_date": [day(i) for i in range(count)],
            "open": [float(c) for c in closes],
            "high": [float(h) for h in highs],
            "low": [float(l) for l in lows],
            "close": [float(c) for c in closes],
            "volume": pd.array(volumes, dtype="Int64"),
        }
    )
    frame["trading_date"] = frame["trading_date"].astype("object")
    return frame


def sawtooth(last_bar, bars_before=56) -> pd.DataFrame:
    
    wave = [20, 21, 22, 23, 24, 25, 24, 23, 22, 21]
    closes = [float(wave[i % 10]) for i in range(bars_before)]
    high, low, close, volume = last_bar
    return make_prices(
        [c + 0.2 for c in closes] + [high],
        [c - 0.2 for c in closes] + [low],
        closes + [close],
        [1000] * bars_before + [volume],
    )


def scenario(spikes, dips, last_bar, bars_before=56) -> pd.DataFrame:
    
    highs = [25.0 if i in spikes else 21.0 for i in range(bars_before)] + [last_bar[0]]
    lows = [19.0 if i in dips else 20.0 for i in range(bars_before)] + [last_bar[1]]
    closes = [20.5] * bars_before + [last_bar[2]]
    volumes = [1000] * bars_before + [last_bar[3]]
    return make_prices(highs, lows, closes, volumes)


def events_of(prices: pd.DataFrame, *args, **kwargs) -> list[str]:
    return list(detect_wyckoff_events(prices, *args, **kwargs)["event_type"])


# ---------------------------------------------------------------------------
# Pivot (8.2)
# ---------------------------------------------------------------------------


def test_pivot_high_and_low_basic_rule():
    highs = np.array([5, 5, 5, 9, 5, 5, 5, 5, 5, 5], dtype=float)
    lows = np.array([8, 8, 8, 1, 8, 8, 8, 8, 8, 8], dtype=float)
    pivot_high, pivot_low = find_pivots(highs, lows, 3)
    assert list(np.flatnonzero(pivot_high)) == [3] and list(np.flatnonzero(pivot_low)) == [3]


def test_pivot_tie_keeps_only_the_earliest_bar_of_a_window():
    highs = np.array([1, 1, 1, 9, 2, 9, 1, 1, 1, 1, 1], dtype=float)
    pivot_high, _ = find_pivots(highs, highs, 3)
    assert list(np.flatnonzero(pivot_high)) == [3], "đồng hạng trong cùng cửa sổ: chỉ giữ phiên sớm nhất"
    far = np.array([1, 1, 1, 9, 1, 1, 1, 1, 9, 1, 1, 1], dtype=float)  # cách nhau 5 phiên: khác cửa sổ
    assert list(np.flatnonzero(find_pivots(far, far, 3)[0])) == [3, 8]
    lows = np.array([9, 9, 9, 1, 8, 1, 9, 9, 9, 9, 9], dtype=float)
    assert list(np.flatnonzero(find_pivots(lows, lows, 3)[1])) == [3]


def test_pivot_needs_three_bars_on_each_side():
    rising = np.arange(20, dtype=float)
    assert not find_pivots(rising, rising, 3)[0].any(), "chuỗi tăng đều không có đỉnh"
    first_and_last = np.array([9, 1, 1, 1, 1, 1, 1, 1, 9], dtype=float)
    assert not find_pivots(first_and_last, first_and_last, 3)[0].any(), "3 phiên đầu và 3 phiên cuối không thể là pivot"
    assert not find_pivots(np.array([1.0, 9.0, 1.0]), np.array([1.0, 9.0, 1.0]), 3)[0].any()
    flat = np.full(30, 7.0)
    assert not find_pivots(flat, flat, 3)[0].any() and not find_pivots(flat, flat, 3)[1].any()


# ---------------------------------------------------------------------------
# Cụm giá và chọn biên (8.2)
# ---------------------------------------------------------------------------


def pivots(*prices) -> list[Pivot]:
    return [Pivot(i, day(i), day(i + 3), float(price)) for i, price in enumerate(prices)]


def test_clustering_by_hand():
    clusters = cluster_pivots(pivots(10.0, 10.1, 10.14, 10.5), 0.015)
    # 10.1 vs median 10.0: 0.10 <= 0.15 -> join (median 10.05); 10.14 vs 10.05: 0.09 <= 0.1508 -> join
    # (median 10.1); 10.5 vs 10.1: 0.40 > 0.1515 -> new cluster
    assert [[p.price for p in c] for c in clusters] == [[10.0, 10.1, 10.14], [10.5]]


def test_clustering_tolerance_is_inclusive_and_median_is_updated():
    assert len(cluster_pivots(pivots(10.0, 10.15), 0.015)) == 1, "đúng 1,5% vẫn được gom (không quá 1,5%)"
    assert len(cluster_pivots(pivots(10.0, 10.1501), 0.015)) == 2
    # 10.17 is 0.17 from the first price (> 1%) but only 0.07 from the updated median 10.1
    clusters = cluster_pivots(pivots(10.0, 10.1, 10.1, 10.17), 0.01)
    assert [[p.price for p in c] for c in clusters] == [[10.0, 10.1, 10.1, 10.17]]


def test_clustering_is_independent_of_input_order_and_handles_empty():
    shuffled = pivots(10.5, 10.0, 10.14, 10.1)
    assert [sorted(p.price for p in c) for c in cluster_pivots(shuffled, 0.015)] == [[10.0, 10.1, 10.14], [10.5]]
    assert cluster_pivots([], 0.015) == []
    assert choose_cluster([], 10.0) is None


def test_choose_cluster_most_pivots_then_newest_then_closest_to_previous_close():
    def cluster(*pairs):
        return [Pivot(pos, day(pos), day(pos + 3), price) for pos, price in pairs]

    three = cluster((1, 10.0), (2, 10.0), (3, 10.0))
    two = cluster((8, 20.0), (9, 20.0))
    assert choose_cluster([two, three], 20.0) is three, "nhiều pivot hơn thắng dù xa close"

    older = cluster((1, 10.0), (2, 10.0))
    newer = cluster((5, 30.0), (9, 30.0))
    assert choose_cluster([older, newer], 10.0) is newer, "đồng số lượng: pivot mới nhất gần T hơn thắng"

    near = cluster((4, 10.0), (9, 10.0))
    far = cluster((6, 30.0), (9, 30.0))
    assert choose_cluster([far, near], 11.0) is near, "vẫn hòa: median gần close của T-1 hơn thắng"
    assert choose_cluster([near, far], 28.0) is far


# ---------------------------------------------------------------------------
# Vùng giá và bốn sự kiện (8.2, 8.3)
# ---------------------------------------------------------------------------


def test_range_on_the_sawtooth_series_by_hand():
    prices = sawtooth((22.5, 21.5, 22.0, 1000))
    result = find_range(prices, len(prices) - 1)  # T là phiên 56; cửa sổ range là phiên 6..55
    assert result.support == 19.8 and result.resistance == 25.2
    # đỉnh ở 5 nằm trong phần đệm trái, đỉnh ở 55 chưa đủ 3 phiên bên phải: cả hai không được dùng
    assert [p.position for p in result.resistance_pivots] == [15, 25, 35, 45]
    assert [p.position for p in result.support_pivots] == [10, 20, 30, 40, 50]
    assert [p.pivot_date for p in result.support_pivots] == [day(i) for i in (10, 20, 30, 40, 50)]
    assert [p.confirmed_at for p in result.support_pivots] == [day(i + 3) for i in (10, 20, 30, 40, 50)]
    assert (result.window_start, result.window_end) == (day(6), day(55))


def test_four_candidate_events_on_the_sawtooth_series():
    cases = {
        SPRING: ((22.0, 19.0, 20.5, 1000), 1.0),   # low < support, close trở lại trên support
        SOS: ((26.5, 25.0, 26.0, 2000), 2.0),      # close > resistance, volume 2 x VMA20
        UTAD: ((26.0, 24.0, 24.5, 1000), 1.0),     # high > resistance, close dưới resistance
        SOW: ((20.0, 18.5, 19.0, 2000), 2.0),      # close < support, volume 2 x VMA20
    }
    for expected, (bar, ratio) in cases.items():
        result = detect_wyckoff_events(sawtooth(bar), start_date=day(56))
        assert list(result["event_type"]) == [expected], expected
        row = result.iloc[0]
        assert row["event_date"] == day(56), "event_date luôn là phiên T"
        assert row["support"] == 19.8 and row["resistance"] == 25.2 and row["volume_ratio"] == ratio


def test_no_event_inside_the_range_or_without_the_volume_condition():
    assert events_of(sawtooth((22.5, 21.5, 22.0, 1000)), start_date=day(56)) == []
    assert events_of(sawtooth((26.5, 25.0, 26.0, 1400)), start_date=day(56)) == [], "phá kháng cự nhưng volume thấp"
    assert events_of(sawtooth((20.0, 18.5, 19.0, 1400)), start_date=day(56)) == [], "phá hỗ trợ nhưng volume thấp"


def test_volume_condition_is_strictly_greater_than_1_5_times_the_average():
    breakout = (26.5, 25.0, 26.0)
    assert events_of(sawtooth(breakout + (1500,)), start_date=day(56)) == [], "đúng 1,5 lần chưa đủ (phải lớn hơn)"
    assert events_of(sawtooth(breakout + (1501,)), start_date=day(56)) == [SOS]


def test_price_conditions_are_strict():
    assert events_of(sawtooth((26.0, 24.0, 25.2, 1000)), start_date=day(56)) == [], "high > res nhưng close = res"
    assert events_of(sawtooth((25.2, 24.0, 24.5, 1000)), start_date=day(56)) == [], "high = res: chưa vượt"
    assert events_of(sawtooth((22.0, 19.8, 20.5, 1000)), start_date=day(56)) == [], "low = support: chưa xuyên"
    assert events_of(sawtooth((22.0, 19.0, 19.8, 1000)), start_date=day(56)) == [], "close = support: chưa trở lại"
    assert events_of(sawtooth((26.5, 25.0, 25.2, 5000)), start_date=day(56)) == [], "close = res: chưa vượt"


def test_two_events_can_happen_on_the_same_day():
    wide = events_of(sawtooth((26.0, 19.0, 22.0, 1000)), start_date=day(56))
    assert wide == [SPRING, UTAD], "nến rộng đâm cả hai biên rồi đóng trong vùng: ứng viên hai hướng"
    both_up = events_of(sawtooth((27.0, 19.0, 26.0, 2000)), start_date=day(56))
    assert both_up == [SOS, SPRING]


def test_evidence_contains_the_numbers_and_the_pivot_dates():
    result = detect_wyckoff_events(sawtooth((26.5, 25.0, 26.0, 2000)), start_date=day(56))
    evidence = result.iloc[0]["evidence"]
    assert evidence["close"] == 26.0 and evidence["high"] == 26.5 and evidence["low"] == 25.0
    assert evidence["volume"] == 2000.0 and evidence["volume_ma20"] == 1000.0 and evidence["volume_ratio"] == 2.0
    assert evidence["range_start"] == day(6).isoformat() and evidence["range_end"] == day(55).isoformat()
    assert evidence["resistance_touches"] == 4 and evidence["support_touches"] == 5
    assert [p["pivot_date"] for p in evidence["resistance_pivots"]] == [day(i).isoformat() for i in (15, 25, 35, 45)]
    assert [p["confirmed_at"] for p in evidence["resistance_pivots"]] == [day(i + 3).isoformat() for i in (15, 25, 35, 45)]
    assert "close > resistance" in evidence["condition"]
    json.dumps(evidence, allow_nan=False)  # phải là JSON hợp lệ, không có NaN


# ---------------------------------------------------------------------------
# Điều kiện hợp lệ của range
# ---------------------------------------------------------------------------

BREAKOUT = (30.0, 25.0, 30.0, 5000)


def test_range_needs_at_least_two_pivots_on_each_side():
    dips = (10, 20, 30, 40)
    assert events_of(scenario((25,), dips, BREAKOUT), start_date=day(56)) == [], "chỉ 1 đỉnh: không đủ chạm"
    assert find_range(scenario((25,), dips, BREAKOUT), 56) is None
    assert events_of(scenario((25, 35), dips, BREAKOUT), start_date=day(56)) == [SOS]
    assert events_of(scenario((25, 35), (10,), BREAKOUT), start_date=day(56)) == [], "chỉ 1 đáy: không đủ chạm"
    assert events_of(scenario((), (), BREAKOUT), start_date=day(56)) == [], "không có pivot nào"


def test_an_unconfirmed_pivot_is_not_used():
    prices = scenario((20, 50), (10, 25, 40), (30.0, 25.0, 30.0, 5000), bars_before=54)
    # pivot đỉnh ở 50 có confirmed_at = phiên 53: dùng được từ T = 54, chưa dùng được ở T = 53
    assert find_range(prices, 53) is None
    result = find_range(prices, 54)
    assert [p.position for p in result.resistance_pivots] == [20, 50]
    assert result.resistance_pivots[1].confirmed_at == day(53) <= prices["trading_date"][53]


def test_range_window_starts_exactly_50_sessions_before_t():
    dips = (10, 20, 30, 40)
    in_padding = scenario((5, 30), dips, BREAKOUT)  # T = 56: cửa sổ range là 6..55, phiên 5 là phần đệm
    assert find_range(in_padding, 56) is None, "pivot ở phần đệm trái không được tính vào 50 phiên range"
    first_of_window = scenario((6, 30), dips, BREAKOUT)
    assert [p.position for p in find_range(first_of_window, 56).resistance_pivots] == [6, 30]


def test_a_session_needs_53_completed_sessions_before_it():
    assert required_prior_sessions() == 53
    args = ((10, 20, 30), (12, 22, 32, 42), (30.0, 25.0, 30.0, 5000))
    short = scenario(*args, bars_before=52)  # 53 dòng: T là phiên thứ 53 chỉ có 52 phiên trước
    assert find_range(short, 52) is None and events_of(short) == []
    enough = scenario(*args, bars_before=53)  # T có đúng 53 phiên trước
    assert find_range(enough, 53) is not None and events_of(enough) == [SOS]


def test_support_must_be_below_resistance():
    lows_above = make_prices([25.0 if i in (15, 35) else 24.0 for i in range(56)] + [30.0],
                             [30.0 if i in (10, 30) else 31.0 for i in range(56)] + [29.0])
    assert find_range(lows_above, 56) is None


def test_t_itself_never_changes_its_own_range():
    base = sawtooth((22.5, 21.5, 22.0, 1000))
    wild = sawtooth((90.0, 1.0, 90.0, 10**9))
    first, second = find_range(base, 56), find_range(wild, 56)
    assert (first.support, first.resistance) == (second.support, second.resistance)


def test_no_range_means_no_events_on_flat_prices():
    flat = make_prices([21.0] * 70, [20.0] * 70)
    assert events_of(flat) == [] and find_range(flat, 69) is None


# ---------------------------------------------------------------------------
# Tham số, cửa sổ ngày, định dạng đầu ra
# ---------------------------------------------------------------------------


def test_settings_are_respected():
    prices = sawtooth((26.5, 25.0, 26.0, 2000))
    assert events_of(prices, start_date=day(56)) == [SOS]
    strict_volume = dataclasses.replace(WyckoffSettings(), volume_spike_multiplier=2.5)
    assert events_of(prices, strict_volume, start_date=day(56)) == []
    many_touches = dataclasses.replace(WyckoffSettings(), min_boundary_touches=5)
    assert find_range(prices, 56, many_touches) is None, "đỉnh chỉ có 4 pivot"
    assert find_range(prices, 56, dataclasses.replace(WyckoffSettings(), min_boundary_touches=4)) is not None


def test_date_window_selects_the_evaluated_sessions():
    prices = sawtooth((26.5, 25.0, 26.0, 2000))
    assert events_of(prices, start_date=day(57)) == [], "T nằm ngoài cửa sổ"
    assert events_of(prices, end_date=day(55)) == []
    assert events_of(prices, start_date=day(56), end_date=day(56)) == [SOS]
    assert events_of(prices, start_date=day(56), end_date=day(10)) == []
    full = detect_wyckoff_events(random_prices(200, 3))
    window = detect_wyckoff_events(random_prices(200, 3), start_date=day(100), end_date=day(150))
    expected = full[(full["event_date"] >= day(100)) & (full["event_date"] <= day(150))].reset_index(drop=True)
    assert signature(window) == signature(expected)


def test_output_format():
    result = detect_wyckoff_events(sawtooth((26.0, 19.0, 22.0, 1000)), start_date=day(56))
    assert tuple(result.columns) == EVENT_COLUMNS == ("event_type", "event_date", "support", "resistance", "volume_ratio", "evidence")
    assert [str(result[c].dtype) for c in ("support", "resistance", "volume_ratio")] == ["float64"] * 3
    assert all(type(value) is date for value in result["event_date"])
    assert all(isinstance(value, dict) for value in result["evidence"])
    empty = detect_wyckoff_events(sawtooth((22.5, 21.5, 22.0, 1000)))
    assert empty.empty and tuple(empty.columns) == EVENT_COLUMNS
    assert str(empty["support"].dtype) == "float64"
    ordered = detect_wyckoff_events(random_prices(200, 3))
    keys = list(zip(ordered["event_date"], ordered["event_type"]))
    assert keys == sorted(keys), "sắp theo event_date rồi event_type"


def test_input_is_not_modified_and_extra_columns_are_ignored():
    prices = sawtooth((26.5, 25.0, 26.0, 2000)).assign(source="vnstock:fhsc", ma20=1.0)
    before = prices.copy(deep=True)
    detect_wyckoff_events(prices)
    pd.testing.assert_frame_equal(prices, before)


def test_volume_ratio_is_consistent_with_the_indicator_module():
    prices = sawtooth((26.5, 25.0, 26.0, 2000))
    indicators = calculate_indicators(prices)
    result = detect_wyckoff_events(prices, start_date=day(56))
    ratio = prices["volume"][56] / indicators["volume_ma20"][56]
    assert math.isclose(result.iloc[0]["volume_ratio"], ratio)


def test_invalid_input_is_rejected():
    good = sawtooth((26.5, 25.0, 26.0, 2000))
    with pytest.raises(ValueError, match="high"):
        detect_wyckoff_events(good.drop(columns=["high"]))
    with pytest.raises(ValueError, match="sort tăng dần"):
        detect_wyckoff_events(good.iloc[::-1])
    with pytest.raises(ValueError, match="sort tăng dần"):
        detect_wyckoff_events(pd.concat([good, good.iloc[[5]]], ignore_index=True))
    for column in ("high", "low", "close", "volume"):
        broken = good.copy()
        broken[column] = broken[column].astype("float64")
        broken.loc[20, column] = float("nan")
        with pytest.raises(ValueError, match=column):
            detect_wyckoff_events(broken)
    with pytest.raises(ValueError, match="position"):
        find_range(good, 999)
    assert detect_wyckoff_events(good.iloc[0:0]).empty


def test_short_history_gives_no_events_without_error():
    assert detect_wyckoff_events(sawtooth((26.5, 25.0, 26.0, 2000), bars_before=20)).empty


def test_required_sessions_match_the_settings_minimum():
    settings = load_settings({"DATABASE_URL": "postgresql+psycopg://u:p@db:5432/x", "FHSC_API_KEY": "k"})
    assert required_prior_sessions(settings.wyckoff) == 53 == settings.min_history_sessions


def test_output_can_be_handed_to_the_repository():
    repository = pytest.importorskip("app.data.repository")
    calls = []

    class Recorder:
        def execute(self, clause, params=None):
            calls.append((str(clause), params))
            return SimpleNamespace(rowcount=1)

    events = detect_wyckoff_events(sawtooth((26.0, 19.0, 22.0, 1000)), start_date=day(56))
    repo = repository.StockRepository(load_settings({"DATABASE_URL": "x", "FHSC_API_KEY": "k"}), engine=object())
    assert repo.replace_wyckoff_events(Recorder(), "ACB", day(50), day(60), "v1", events) == 2
    inserted = calls[1][1]
    assert [row["event_type"] for row in inserted] == [SPRING, UTAD]
    assert json.loads(inserted[0]["evidence"])["support_touches"] == 5
    assert tuple(repository.EVENT_COLUMNS) == EVENT_COLUMNS


# ---------------------------------------------------------------------------
# Chuỗi ngẫu nhiên: nhân quả (không nhìn trước) và đối chiếu với bản tham chiếu độc lập
# ---------------------------------------------------------------------------


def random_prices(count: int, seed: int) -> pd.DataFrame:
    
    rng = random.Random(seed)
    highs, lows, closes, volumes = [], [], [], []
    for k in range(count):
        base = 22.0 + 2.5 * math.sin(2 * math.pi * k / 13 + 0.3) + rng.uniform(-0.4, 0.4)
        if rng.random() < 0.07:
            base += rng.choice([-1, 1]) * rng.uniform(3, 5)
        close = round(base, 2)
        closes.append(close)
        highs.append(round(close + rng.uniform(0.05, 0.9), 2))
        lows.append(round(close - rng.uniform(0.05, 0.9), 2))
        volumes.append(int(rng.uniform(700, 1300) * rng.choice([1, 1, 1, 3])))
    return make_prices(highs, lows, closes, volumes)


def signature(frame: pd.DataFrame) -> list[tuple]:
    return [
        (row.event_type, row.event_date, row.support, row.resistance,
         None if math.isnan(row.volume_ratio) else round(row.volume_ratio, 9),
         json.dumps(row.evidence, sort_keys=True))
        for row in frame.itertuples(index=False)
    ]


def test_adding_later_rows_never_changes_earlier_events():
    prices = random_prices(220, 1)
    full = detect_wyckoff_events(prices)
    assert len(full) >= 5, "chuỗi thử phải thật sự có sự kiện, nếu không bài kiểm tra vô nghĩa"
    for rows in (60, 90, 130, 175, 219):
        prefix = detect_wyckoff_events(prices.head(rows))
        expected = full[full["event_date"] <= day(rows - 1)].reset_index(drop=True)
        assert signature(prefix) == signature(expected), f"{rows} dòng đầu cho kết quả khác"


def test_changing_future_bars_never_changes_events_up_to_t():
    prices = random_prices(220, 2)
    full = detect_wyckoff_events(prices)
    assert len(full) >= 5
    for t in (80, 120, 160):
        future = prices.copy()
        for column, factor in (("high", 3.0), ("low", 0.3), ("close", 1.7), ("volume", 9)):
            values = future[column].astype("float64")
            values.iloc[t + 1 :] = values.iloc[t + 1 :] * factor
            future[column] = values if column != "volume" else values.round().astype("Int64")
        changed = detect_wyckoff_events(future)
        assert signature(changed[changed["event_date"] <= day(t)].reset_index(drop=True)) == signature(
            full[full["event_date"] <= day(t)].reset_index(drop=True)), f"thay đổi sau phiên {t} làm đổi quá khứ"


def test_event_date_is_never_the_pivot_date_or_confirmation_date():
    result = detect_wyckoff_events(random_prices(220, 4))
    assert len(result) >= 5
    for row in result.itertuples(index=False):
        for side in ("support_pivots", "resistance_pivots"):
            for pivot in row.evidence[side]:
                assert pivot["pivot_date"] < pivot["confirmed_at"] < row.event_date.isoformat()
        assert row.evidence["range_end"] < row.event_date.isoformat()


# ---- bản tham chiếu độc lập, viết chậm theo đúng câu chữ của mục 8.2 / 8.3 ----


def ref_pivots(values, first, last_exclusive, bars, kind):
    found = []
    for i in range(first, last_exclusive):
        window = values[i - bars : i + bars + 1]
        extreme = max(window) if kind == "high" else min(window)
        if values[i] != extreme:
            continue
        if any(values[j] == extreme for j in range(i - bars, i)):
            continue  # có phiên sớm hơn cùng mức cực trị trong cửa sổ này
        found.append((i, values[i]))
    return found


def ref_clusters(items, tolerance):
    clusters = []
    for position, price in sorted(items, key=lambda item: (item[1], item[0])):
        nearest = None
        for cluster in clusters:
            centre = median([p for _, p in cluster])
            if nearest is None or abs(price - centre) < nearest[0]:
                nearest = (abs(price - centre), cluster, centre)
        if nearest is not None and nearest[0] <= tolerance * nearest[2] + 1e-12:
            nearest[1].append((position, price))
        else:
            clusters.append([(position, price)])
    return clusters


def ref_boundary(clusters, anchor):
    best, best_key = None, None
    for cluster in clusters:
        centre = median([p for _, p in cluster])
        key = (-len(cluster), -max(pos for pos, _ in cluster), abs(centre - anchor), centre)
        if best_key is None or key < best_key:
            best, best_key = cluster, key
    return best


def ref_events(frame, cfg):
    highs, lows = frame["high"].astype(float).tolist(), frame["low"].astype(float).tolist()
    closes, volumes = frame["close"].astype(float).tolist(), frame["volume"].astype(float).tolist()
    bars, out = cfg.pivot_confirm_bars, []
    for t in range(cfg.lookback_sessions + bars, len(highs)):
        first = t - cfg.lookback_sessions
        up = ref_boundary(ref_clusters(ref_pivots(highs, first, t - bars, bars, "high"), cfg.range_tolerance_pct), closes[t - 1])
        down = ref_boundary(ref_clusters(ref_pivots(lows, first, t - bars, bars, "low"), cfg.range_tolerance_pct), closes[t - 1])
        if up is None or down is None or min(len(up), len(down)) < cfg.min_boundary_touches:
            continue
        resistance = round(median([p for _, p in up]), 6)
        support = round(median([p for _, p in down]), 6)
        if not support < resistance:
            continue
        average = sum(volumes[t - 20 : t]) / 20
        spike = average > 0 and volumes[t] > cfg.volume_spike_multiplier * average
        checks = ((SPRING, lows[t] < support and closes[t] > support),
                  (SOS, closes[t] > resistance and spike),
                  (UTAD, highs[t] > resistance and closes[t] < resistance),
                  (SOW, closes[t] < support and spike))
        out += [(kind, day(t), support, resistance) for kind, holds in checks if holds]
    return sorted(out, key=lambda item: (item[1], item[0]))


def test_module_matches_the_independent_reference_on_random_data():
    variants = [WyckoffSettings(), dataclasses.replace(WyckoffSettings(), range_tolerance_pct=0.03),
                dataclasses.replace(WyckoffSettings(), min_boundary_touches=3),
                dataclasses.replace(WyckoffSettings(), volume_spike_multiplier=1.2)]
    total = 0
    for cfg in variants:
        for seed in range(1, 7):
            prices = random_prices(240, seed)
            got = detect_wyckoff_events(prices, cfg)
            actual = [(r.event_type, r.event_date, r.support, r.resistance) for r in got.itertuples(index=False)]
            expected = ref_events(prices, cfg)
            assert actual == expected, f"seed {seed}, {cfg}: khác bản tham chiếu"
            total += len(expected)
    assert total >= 60, f"chỉ có {total} sự kiện để đối chiếu: quá ít"
