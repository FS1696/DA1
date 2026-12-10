from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from app.config import IndicatorSettings

__all__ = [
    "INDICATOR_COLUMNS",
    "calculate_indicators",
    "macd_lines",
    "preceding_volume_average",
    "simple_moving_average",
    "wilder_rsi",
]

# Tên cột khớp bảng technical_indicators (init.sql) và StockRepository.INDICATOR_COLUMNS.
INDICATOR_COLUMNS: Final[tuple[str, ...]] = (
    "ma20", "ma50", "rsi14", "macd", "macd_signal", "macd_histogram", "volume_ma20",
)
REQUIRED_COLUMNS: Final[tuple[str, ...]] = ("trading_date", "close", "volume")


def simple_moving_average(values: pd.Series, period: int) -> pd.Series:
    
    return values.rolling(window=period, min_periods=period).mean()


def preceding_volume_average(volume: pd.Series, period: int) -> pd.Series:
    
    return volume.shift(1).rolling(window=period, min_periods=period).mean()


def _rsi_from_averages(average_gain: float, average_loss: float) -> float:
    
    if average_loss == 0.0:
        return 100.0 if average_gain > 0.0 else 50.0
    return 100.0 * average_gain / (average_gain + average_loss)


def wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    
    if period < 1:
        raise ValueError("period của RSI phải >= 1.")
    values = close.to_numpy(dtype="float64")
    result = np.full(len(values), np.nan)
    if len(values) > period:
        change = np.diff(values)  # change[i] là biến động từ phiên i sang phiên i + 1
        gain = np.where(change > 0.0, change, 0.0)
        loss = np.where(change < 0.0, -change, 0.0)
        average_gain = float(gain[:period].mean())
        average_loss = float(loss[:period].mean())
        result[period] = _rsi_from_averages(average_gain, average_loss)
        for index in range(period, len(change)):
            average_gain = (average_gain * (period - 1) + gain[index]) / period
            average_loss = (average_loss * (period - 1) + loss[index]) / period
            result[index + 1] = _rsi_from_averages(average_gain, average_loss)
    return pd.Series(result, index=close.index)


def macd_lines(close: pd.Series, fast: int, slow: int, signal: int) -> pd.DataFrame:
    
    fast_ema = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    slow_ema = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd = fast_ema - slow_ema
    signal_line = (
        macd.dropna().ewm(span=signal, adjust=False, min_periods=signal).mean().reindex(macd.index)
    )
    return pd.DataFrame(
        {"macd": macd, "macd_signal": signal_line, "macd_histogram": macd - signal_line}
    )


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
    for column in ("close", "volume"):
        numbers = pd.to_numeric(prices[column], errors="coerce").astype("float64")
        invalid = int((~np.isfinite(numbers.to_numpy())).sum())
        if invalid:
            raise ValueError(f"cột {column} có {invalid} giá trị thiếu hoặc không hữu hạn.")


def calculate_indicators(
    prices: pd.DataFrame, settings: IndicatorSettings | None = None
) -> pd.DataFrame:
    
    config = settings if settings is not None else IndicatorSettings()
    _validate_prices(prices)
    close = pd.to_numeric(prices["close"]).astype("float64")
    volume = pd.to_numeric(prices["volume"]).astype("float64")
    macd = macd_lines(
        close, config.macd_fast_period, config.macd_slow_period, config.macd_signal_period
    )

    result = prices.copy()
    result["ma20"] = simple_moving_average(close, config.ma_short_period)
    result["ma50"] = simple_moving_average(close, config.ma_long_period)
    result["rsi14"] = wilder_rsi(close, config.rsi_period)
    result["macd"] = macd["macd"]
    result["macd_signal"] = macd["macd_signal"]
    result["macd_histogram"] = macd["macd_histogram"]
    result["volume_ma20"] = preceding_volume_average(volume, config.volume_ma_period)
    return result
