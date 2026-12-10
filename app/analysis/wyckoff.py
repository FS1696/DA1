from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from statistics import median
from typing import Final

import numpy as np
import pandas as pd

from app.analysis.indicators import preceding_volume_average
from app.config import IndicatorSettings, WyckoffSettings

__all__ = [
    "EVENT_COLUMNS",
    "EVENT_TYPES",
    "PriceRange",
    "Pivot",
    "choose_cluster",
    "cluster_pivots",
    "detect_wyckoff_events",
    "find_pivots",
    "find_range",
    "required_prior_sessions",
]

SPRING: Final[str] = "SPRING_CANDIDATE"
SOS: Final[str] = "SOS_CANDIDATE"
UTAD: Final[str] = "UTAD_CANDIDATE"
SOW: Final[str] = "SOW_CANDIDATE"
EVENT_TYPES: Final[tuple[str, ...]] = (SPRING, SOS, UTAD, SOW)

# Khớp StockRepository.EVENT_COLUMNS để đưa thẳng vào replace_wyckoff_events.
EVENT_COLUMNS: Final[tuple[str, ...]] = (
    "event_type", "event_date", "support", "resistance", "volume_ratio", "evidence",
)
REQUIRED_COLUMNS: Final[tuple[str, ...]] = ("trading_date", "high", "low", "close", "volume")

# Làm tròn support/resistance để nhiễu dấu phẩy động (1e-15) không làm đổi kết quả của các
# phép so sánh chặt "Close > resistance"; 6 chữ số thập phân nhỏ hơn độ chính xác 4 chữ số của giá.
_PRICE_DECIMALS: Final[int] = 6
# Ngưỡng "không quá 1,5%" là so sánh <=; cho phép sai số dấu phẩy động khi đúng bằng biên.
_TOLERANCE_SLACK: Final[float] = 1e-12


@dataclass(frozen=True)
class Pivot:
    
    position: int
    pivot_date: date
    confirmed_at: date
    price: float


@dataclass(frozen=True)
class PriceRange:
    

    support: float
    resistance: float
    support_pivots: tuple[Pivot, ...]
    resistance_pivots: tuple[Pivot, ...]
    window_start: date
    window_end: date


def required_prior_sessions(settings: WyckoffSettings | None = None) -> int:
    
    config = settings if settings is not None else WyckoffSettings()
    return config.lookback_sessions + config.pivot_confirm_bars


# ---------------------------------------------------------------------------
# Pivot và cụm giá
# ---------------------------------------------------------------------------


def find_pivots(highs: np.ndarray, lows: np.ndarray, bars: int) -> tuple[np.ndarray, np.ndarray]:
    
    size = len(highs)
    pivot_high = np.zeros(size, dtype=bool)
    pivot_low = np.zeros(size, dtype=bool)
    if size < 2 * bars + 1:
        return pivot_high, pivot_low
    width = 2 * bars + 1
    high_windows = np.lib.stride_tricks.sliding_window_view(highs, width)
    low_windows = np.lib.stride_tricks.sliding_window_view(lows, width)
    centre = slice(bars, size - bars)
    pivot_high[centre] = (high_windows[:, bars] > high_windows[:, :bars].max(axis=1)) & (
        high_windows[:, bars] >= high_windows[:, bars + 1 :].max(axis=1)
    )
    pivot_low[centre] = (low_windows[:, bars] < low_windows[:, :bars].min(axis=1)) & (
        low_windows[:, bars] <= low_windows[:, bars + 1 :].min(axis=1)
    )
    return pivot_high, pivot_low


def cluster_pivots(pivots: list[Pivot], tolerance: float) -> list[list[Pivot]]:
    
    clusters: list[list[Pivot]] = []
    medians: list[float] = []
    for pivot in sorted(pivots, key=lambda item: (item.price, item.position)):
        nearest = min(
            range(len(clusters)), key=lambda k: abs(pivot.price - medians[k]), default=None
        )
        if nearest is not None and (
            abs(pivot.price - medians[nearest])
            <= tolerance * medians[nearest] + _TOLERANCE_SLACK
        ):
            clusters[nearest].append(pivot)
            medians[nearest] = median(item.price for item in clusters[nearest])
        else:
            clusters.append([pivot])
            medians.append(pivot.price)
    return clusters


def _cluster_median(cluster: list[Pivot]) -> float:
    return median(item.price for item in cluster)


def choose_cluster(clusters: list[list[Pivot]], anchor_close: float) -> list[Pivot] | None:
    
    if not clusters:
        return None
    return min(
        clusters,
        key=lambda cluster: (
            -len(cluster),
            -max(item.position for item in cluster),
            abs(_cluster_median(cluster) - anchor_close),
            _cluster_median(cluster),
        ),
    )


# ---------------------------------------------------------------------------
# Dữ liệu đầu vào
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
        raise ValueError(f"DataFrame giá thiếu cột {missing}; cột hiện có: {list(prices.columns)}")
    if prices.empty:
        return
    dates = prices["trading_date"]
    if dates.isna().any():
        raise ValueError("trading_date có giá trị thiếu.")
    if not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError(
            "DataFrame giá phải sort tăng dần theo trading_date và không có ngày trùng."
        )
    for column in ("high", "low", "close", "volume"):
        numbers = pd.to_numeric(prices[column], errors="coerce").astype("float64")
        invalid = int((~np.isfinite(numbers.to_numpy())).sum())
        if invalid:
            raise ValueError(f"cột {column} có {invalid} giá trị thiếu hoặc không hữu hạn.")


@dataclass(frozen=True)
class _Series:
    

    dates: list[date]
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    pivot_high: np.ndarray
    pivot_low: np.ndarray

    @staticmethod
    def build(prices: pd.DataFrame, bars: int) -> _Series:
        _validate_prices(prices)
        highs = pd.to_numeric(prices["high"]).astype("float64").to_numpy()
        lows = pd.to_numeric(prices["low"]).astype("float64").to_numpy()
        pivot_high, pivot_low = find_pivots(highs, lows, bars)
        return _Series(
            dates=[_as_date(value) for value in prices["trading_date"]],
            highs=highs,
            lows=lows,
            closes=pd.to_numeric(prices["close"]).astype("float64").to_numpy(),
            volumes=pd.to_numeric(prices["volume"]).astype("float64").to_numpy(),
            pivot_high=pivot_high,
            pivot_low=pivot_low,
        )


# ---------------------------------------------------------------------------
# Vùng giá và sự kiện tại phiên T
# ---------------------------------------------------------------------------


def _range_at(series: _Series, t: int, config: WyckoffSettings) -> PriceRange | None:
    
    bars = config.pivot_confirm_bars
    first = t - config.lookback_sessions  # phiên đầu tiên của cửa sổ range
    if first - bars < 0:
        return None  # chưa đủ phiên đệm bên trái
    newest = t - 1 - bars  # pivot i chỉ dùng được khi confirmed_at = i + bars <= t - 1

    def collect(flags: np.ndarray, prices: np.ndarray) -> list[Pivot]:
        return [
            Pivot(i, series.dates[i], series.dates[i + bars], float(prices[i]))
            for i in range(first, newest + 1)
            if flags[i]
        ]

    anchor_close = float(series.closes[t - 1])
    resistance_cluster = choose_cluster(
        cluster_pivots(collect(series.pivot_high, series.highs), config.range_tolerance_pct),
        anchor_close,
    )
    support_cluster = choose_cluster(
        cluster_pivots(collect(series.pivot_low, series.lows), config.range_tolerance_pct),
        anchor_close,
    )
    if resistance_cluster is None or support_cluster is None:
        return None
    if min(len(resistance_cluster), len(support_cluster)) < config.min_boundary_touches:
        return None
    resistance = round(_cluster_median(resistance_cluster), _PRICE_DECIMALS)
    support = round(_cluster_median(support_cluster), _PRICE_DECIMALS)
    if not support < resistance:
        return None
    return PriceRange(
        support=support,
        resistance=resistance,
        support_pivots=tuple(sorted(support_cluster, key=lambda item: item.position)),
        resistance_pivots=tuple(sorted(resistance_cluster, key=lambda item: item.position)),
        window_start=series.dates[first],
        window_end=series.dates[t - 1],
    )


def find_range(
    prices: pd.DataFrame, position: int, settings: WyckoffSettings | None = None
) -> PriceRange | None:
    
    config = settings if settings is not None else WyckoffSettings()
    series = _Series.build(prices, config.pivot_confirm_bars)
    if not 0 <= position < len(series.dates):
        raise ValueError(f"position {position} nằm ngoài DataFrame ({len(series.dates)} dòng).")
    return _range_at(series, position, config)


def _pivot_evidence(pivots: tuple[Pivot, ...]) -> list[dict[str, object]]:
    return [
        {
            "pivot_date": item.pivot_date.isoformat(),
            "confirmed_at": item.confirmed_at.isoformat(),
            "price": item.price,
        }
        for item in pivots
    ]


def _events_at(
    series: _Series,
    t: int,
    price_range: PriceRange,
    average_volume: float,
    config: WyckoffSettings,
) -> list[dict[str, object]]:
    
    high, low, close = float(series.highs[t]), float(series.lows[t]), float(series.closes[t])
    volume = float(series.volumes[t])
    support, resistance = price_range.support, price_range.resistance
    has_average = math.isfinite(average_volume) and average_volume > 0.0
    ratio = volume / average_volume if has_average else None
    volume_spike = has_average and volume > config.volume_spike_multiplier * average_volume
    multiplier = config.volume_spike_multiplier

    conditions = (
        (SPRING, low < support and close > support, "low < support and close > support"),
        (SOS, close > resistance and volume_spike,
         f"close > resistance and volume > {multiplier:g} x volume_ma20"),
        (UTAD, high > resistance and close < resistance,
         "high > resistance and close < resistance"),
        (SOW, close < support and volume_spike,
         f"close < support and volume > {multiplier:g} x volume_ma20"),
    )
    events: list[dict[str, object]] = []
    for event_type, holds, condition in conditions:
        if not holds:
            continue
        events.append(
            {
                "event_type": event_type,
                "event_date": series.dates[t],
                "support": support,
                "resistance": resistance,
                "volume_ratio": float("nan") if ratio is None else ratio,
                "evidence": {
                    "condition": condition,
                    "close": close,
                    "high": high,
                    "low": low,
                    "volume": volume,
                    "volume_ma20": average_volume if has_average else None,
                    "volume_ratio": ratio,
                    "range_start": price_range.window_start.isoformat(),
                    "range_end": price_range.window_end.isoformat(),
                    "support_touches": len(price_range.support_pivots),
                    "resistance_touches": len(price_range.resistance_pivots),
                    "support_pivots": _pivot_evidence(price_range.support_pivots),
                    "resistance_pivots": _pivot_evidence(price_range.resistance_pivots),
                },
            }
        )
    return events


def _events_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(EVENT_COLUMNS))
    for column in ("support", "resistance", "volume_ratio"):
        frame[column] = frame[column].astype("float64")
    frame["event_date"] = frame["event_date"].astype("object")
    return frame.sort_values(["event_date", "event_type"], kind="stable").reset_index(drop=True)


def detect_wyckoff_events(
    prices: pd.DataFrame,
    settings: WyckoffSettings | None = None,
    indicators: IndicatorSettings | None = None,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    
    config = settings if settings is not None else WyckoffSettings()
    volume_settings = indicators if indicators is not None else IndicatorSettings()
    series = _Series.build(prices, config.pivot_confirm_bars)
    average = preceding_volume_average(
        pd.Series(series.volumes), volume_settings.volume_ma_period
    ).to_numpy()

    window_start = None if start_date is None else _as_date(start_date)
    window_end = None if end_date is None else _as_date(end_date)
    rows: list[dict[str, object]] = []
    for t in range(required_prior_sessions(config), len(series.dates)):
        session = series.dates[t]
        if window_start is not None and session < window_start:
            continue
        if window_end is not None and session > window_end:
            break
        price_range = _range_at(series, t, config)
        if price_range is not None:
            rows.extend(_events_at(series, t, price_range, float(average[t]), config))
    return _events_frame(rows)
