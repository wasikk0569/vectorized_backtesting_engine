import numpy as np
import pandas as pd
import vectorbt as vbt

def generate_ma_signals(
    data: pd.DataFrame,
    fast_window: int = 20,
    slow_window: int = 50,
    ma_type: str = "SMA"
) -> pd.DataFrame:

    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be DatetimeIndex")

    if not data.index.is_monotonic_increasing:
        raise ValueError("DataFrame index must be sorted")

    if data.index.has_duplicates:
        raise ValueError("Duplicate timestamps found")

    if fast_window <= 0 or slow_window <= 0:
        raise ValueError("MA windows must be positive")

    if fast_window >= slow_window:
        raise ValueError("Fast window must be smaller than slow window")

    ma_type = ma_type.upper()

    if ma_type not in ("SMA", "EMA"):
        raise ValueError("ma_type must be SMA or EMA")

    close = data["close"].astype(float)

    # Exclude synthetic observations from indicator calculations
    synthetic = (
        data["is_synthetic"].fillna(False).astype(bool)
        if "is_synthetic" in data.columns
        else pd.Series(False, index=data.index)
    )

    real_close = close.loc[~synthetic]

    if real_close.isna().any() or not np.isfinite(real_close).all():
        raise ValueError("Invalid close prices in real candles")

    # Calculate MAs using vectorbt
    ewm = ma_type == "EMA"

    fast_ind = vbt.MA.run(
        real_close,
        window=fast_window,
        ewm=ewm
    )

    slow_ind = vbt.MA.run(
        real_close,
        window=slow_window,
        ewm=ewm
    )

    fast_ma_real = fast_ind.ma
    slow_ma_real = slow_ind.ma

    # Trend states
    long_signal_real = fast_ma_real > slow_ma_real
    short_signal_real = fast_ma_real < slow_ma_real

    # Crossover events
    bullish_cross = (
        (fast_ma_real > slow_ma_real)
        & (fast_ma_real.shift(1) <= slow_ma_real.shift(1))
    )

    bearish_cross = (
        (fast_ma_real < slow_ma_real)
        & (fast_ma_real.shift(1) >= slow_ma_real.shift(1))
    )

    # Align outputs with complete dataset
    index = data.index

    fast_ma = fast_ma_real.reindex(index).ffill()
    slow_ma = slow_ma_real.reindex(index).ffill()

    bullish_cross = (
        bullish_cross.reindex(index)
        .fillna(False)
        .astype(bool)
    )

    bearish_cross = (
        bearish_cross.reindex(index)
        .fillna(False)
        .astype(bool)
    )

    long_signal = (
        long_signal_real.reindex(index)
        .ffill()
        .fillna(False)
        .astype(bool)
    )

    short_signal = (
        short_signal_real.reindex(index)
        .ffill()
        .fillna(False)
        .astype(bool)
    )

    # No crossover events on synthetic candles
    bullish_cross &= ~synthetic
    bearish_cross &= ~synthetic

    # Direction-aware signals for vectorbt
    signals = pd.DataFrame({
        "fast_ma": fast_ma,
        "slow_ma": slow_ma,

        "long_signal": long_signal,
        "short_signal": short_signal,

        "long_entries": bullish_cross,
        "long_exits": bearish_cross,

        "short_entries": bearish_cross,
        "short_exits": bullish_cross,

        "reversal_to_long": bullish_cross,
        "reversal_to_short": bearish_cross,

        "reversal_signal": bullish_cross | bearish_cross,

        "is_synthetic": synthetic
    }, index=index)

    return signals

