import pandas as pd
import numpy as np
from src.config import TIMEFRAME, REQUIRE_FINAL_CANDLES

def drop_non_final(df):
    if REQUIRE_FINAL_CANDLES and "is_final" in df.columns:
        return df[df["is_final"].fillna(True).astype(bool)]
    return df

def add_synthetic_candles(
    df,
    interval=TIMEFRAME,
    logger=None
):
    df = df.copy(deep=True)

    # Basic requirements
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be DatetimeIndex")

    if df.index.tz is None:
        raise ValueError("DatetimeIndex must be timezone-aware")

    if df.index.has_duplicates:
        raise ValueError("Duplicate timestamps found")

    df = df.sort_index()

    interval = pd.Timedelta(interval)

    if interval <= pd.Timedelta(0):
        raise ValueError("Interval must be positive")

    price_cols = ["open", "high", "low", "close"]

    volume_cols = [
        "volume",
        "quote_volume",
        "trades",
        "taker_buy_volume",
        "taker_buy_quote_volume"
    ]

    required_cols = price_cols + ["open_time", "close_time"]

    missing_cols = set(required_cols) - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    # Ensure canonical index is candle opening time
    open_times = pd.DatetimeIndex(
        pd.to_datetime(df["open_time"], utc=True)
    )

    if not df.index.equals(open_times):
        raise ValueError(
            "Index must match open_time before filling gaps"
        )

    # Prevent silent filling of invalid real observations
    if df[price_cols].isna().any().any():
        raise ValueError(
            "Existing candles contain missing OHLC values"
        )

    # Hourly alignment
    if not df.index.equals(df.index.floor(interval)):
        raise ValueError("Timestamps are not aligned to interval")

    # Expected continuous index
    expected_index = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq=interval
    )

    missing_timestamps = expected_index.difference(df.index)

    if len(missing_timestamps) == 0:
        df["is_synthetic"] = (
            df.get(
                "is_synthetic",
                pd.Series(False, index=df.index)
            )
            .fillna(False)
            .astype(bool)
        )

        return df

    # Preserve the observed candle closing-time convention
    original_open = pd.to_datetime(df["open_time"], utc=True)
    original_close = pd.to_datetime(df["close_time"], utc=True)

    close_offsets = (
        original_close - original_open
    ).dropna()

    if close_offsets.empty:
        raise ValueError("Cannot determine close_time convention")

    close_offset = close_offsets.mode().iloc[0]

    # Reindex
    original_index = df.index
    # df = df.reindex(expected_index)

    df = df.reindex(expected_index)
    df.index.name = original_index.name 

    synthetic_mask = ~expected_index.isin(original_index)

    # Preserve existing synthetic flags if the function is rerun
    if "is_synthetic" in df.columns:
        df["is_synthetic"] = (
            df["is_synthetic"]
            .fillna(False)
            .astype(bool)
        )
    else:
        df["is_synthetic"] = False

    df.loc[synthetic_mask, "is_synthetic"] = True

    synthetic_index = expected_index[synthetic_mask]

    # Use previous available close for all four OHLC fields
    previous_close = df["close"].ffill()

    if previous_close.loc[synthetic_index].isna().any():
        raise ValueError("Cannot fill synthetic candles without prior close")

    for col in price_cols:
        df.loc[synthetic_index, col] = (
            previous_close.loc[synthetic_index]
        )

    # Zero all volume-related fields
    for col in volume_cols:
        if col in df.columns:
            df.loc[synthetic_index, col] = 0

    # Synthetic timestamps
    df.loc[synthetic_index, "open_time"] = synthetic_index

    df.loc[synthetic_index, "close_time"] = (
        synthetic_index + close_offset
    )

    # Synthetic candles are not exchange-confirmed
    if "is_final" in df.columns:
        df["is_final"] = df["is_final"].astype("boolean")
        df.loc[synthetic_index, "is_final"] = pd.NA

    # Data provenance
    if "data_source" in df.columns:
        if isinstance(df["data_source"].dtype, pd.CategoricalDtype):
            if "synthetic_fill" not in df["data_source"].cat.categories:
                df["data_source"] = (
                    df["data_source"]
                    .cat.add_categories(["synthetic_fill"])
                )

        df.loc[synthetic_index, "data_source"] = "synthetic_fill"

    # Do not pretend these candles were ingested from an exchange
    if "ingested_at" in df.columns:
        df.loc[synthetic_index, "ingested_at"] = pd.NaT

    # Preserve static asset metadata
    for col in ["base_asset", "quote_asset"]:
        if col in df.columns:
            values = df[col].dropna().unique()

            if len(values) == 1:
                df.loc[synthetic_index, col] = values[0]

    df["is_synthetic"] = df["is_synthetic"].astype(bool)

    if logger:
        logger.warning(
            "Inserted %d synthetic candles",
            len(synthetic_index)
        )

        logger.info(
            "Synthetic timestamps: %s",
            synthetic_index.tolist()
        )

    return df