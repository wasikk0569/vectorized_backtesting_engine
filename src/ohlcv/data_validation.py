from loader import data
from loader import logger
from loader import LOG_PATH
import pandas as pd

import numpy as np

EXPECTED_INTERVAL = pd.Timedelta(hours=1)

# Configurable thresholds
MAX_PRICE_JUMP = 0.20       # 20%
# Price jump detection: A fixed 20% threshold is a starting point. A rolling volatility-based threshold will be more appropriate for systematic strategies.

MAX_STALE_AGE = pd.Timedelta(hours=2)

# Set this to True only if the dataset is expected
# to contain finalized candles exclusively.
REQUIRE_FINAL_CANDLES = True

# issues = []

# def record_issue(check, severity, count, details=None):
#     if count == 0:
#         return

#     issues.append({
#         "check": check,
#         "severity": severity,
#         "count": count,
#         "details": details
#     })

#     message = f"{check}: {count} issue(s)"

#     if severity == "ERROR":
#         logger.error(message)
#     else:
#         logger.warning(message)


def check_missing(data, record_issue):
    # Missing values
    missing_values = data.isna().sum()
    record_issue(
        "Missing values",
        "ERROR",
        int(missing_values.sum()),
        missing_values[missing_values > 0].to_dict()
    )

def check_index(data, record_issue):
    # Duplicate timestamps
    duplicate_timestamps = data.index.duplicated(keep=False)

    record_issue(
        "Duplicate timestamps",
        "ERROR",
        int(duplicate_timestamps.sum()),
        data.index[duplicate_timestamps][:10].tolist()
    )

    # Duplicate complete observations
    duplicate_rows = data.duplicated(keep=False)

    record_issue(
        "Duplicate observations",
        "WARNING",
        int(duplicate_rows.sum())
    )

    # Monotonic index
    if not data.index.is_monotonic_increasing:
        record_issue(
            "Non-monotonic timestamps",
            "ERROR",
            1
        )

    # Timezone
    if data.index.tz is None:
        record_issue(
            "Missing timezone",
            "ERROR",
            1
        )

# Sort index
# data = data.sort_index()

def check_prices(data, record_issue):
    price_cols = ["open", "high", "low", "close"]

    prices = data[price_cols]

    # Non-positive prices
    invalid_prices = (prices <= 0).any(axis=1)

    record_issue(
        "Zero or negative prices",
        "ERROR",
        int(invalid_prices.sum())
    )

    # Infinite values
    infinite_prices = ~np.isfinite(prices).all(axis=1)

    record_issue(
        "Infinite price values",
        "ERROR",
        int(infinite_prices.sum())
    )

    # OHLC relationships
    invalid_ohlc = (
        (data["high"] < data[["open", "close", "low"]].max(axis=1))
        |
        (data["low"] > data[["open", "close", "high"]].min(axis=1))
    )

    record_issue(
        "Invalid OHLC relationships",
        "ERROR",
        int(invalid_ohlc.sum())
    )

    # Unexpected price jumps
    returns = data["close"].pct_change()

    price_jumps = returns.abs() > MAX_PRICE_JUMP

    record_issue(
        "Unexpected price jumps",
        "WARNING",
        int(price_jumps.sum()),
        data.index[price_jumps][:10].tolist()
    )

def check_volume(data, record_issue):
    volume_cols = [
        "volume",
        "quote_volume",
        "trades",
        "taker_buy_volume",
        "taker_buy_quote_volume"
    ]

    volumes = data[volume_cols]

    # Negative volume / trade values
    negative_volume = (volumes < 0).any(axis=1)

    record_issue(
        "Negative volume values",
        "ERROR",
        int(negative_volume.sum())
    )

    # Infinite values
    infinite_volume = np.isinf(volumes).any(axis=1)

    record_issue(
        "Infinite volume values",
        "ERROR",
        int(infinite_volume.sum())
    )

    # Zero volume
    zero_volume = data["volume"] == 0

    record_issue(
        "Zero volume candles",
        "WARNING",
        int(zero_volume.sum())
    )

    # Taker buy volume cannot exceed total volume
    invalid_taker_volume = (
        data["taker_buy_volume"] > data["volume"]
    )

    record_issue(
        "Taker buy volume exceeds total volume",
        "ERROR",
        int(invalid_taker_volume.sum())
    )

    # Trade counts should be integers
    invalid_trades = (
        (data["trades"] % 1 != 0)
        & data["trades"].notna()
    )

    record_issue(
        "Non-integer trade counts",
        "WARNING",
        int(invalid_trades.sum())
    )

    # Quote volume should be broadly consistent with price
    valid_volume = (
        (data["volume"] > 0)
        & (data["quote_volume"] > 0)
    )

    avg_trade_price = (
        data.loc[valid_volume, "quote_volume"]
        / data.loc[valid_volume, "volume"]
    )

    invalid_quote_volume = (
        (avg_trade_price < data.loc[valid_volume, "low"])
        |
        (avg_trade_price > data.loc[valid_volume, "high"])
    )

    record_issue(
        "Quote volume inconsistent with OHLC",
        "WARNING",
        int(invalid_quote_volume.sum())
    )

def check_time(data, record_issue):
    # Expected hourly timestamps
    expected_index = pd.date_range(
        start=data.index.min(),
        end=data.index.max(),
        freq=EXPECTED_INTERVAL
    )

    missing_timestamps = expected_index.difference(data.index)

    record_issue(
        "Missing timestamps",
        "WARNING",
        len(missing_timestamps),
        missing_timestamps[:10].tolist()
    )

    logger.info(missing_timestamps)

    # Unexpected intervals
    time_diff = data.index.to_series().diff()

    unexpected_intervals = (
        time_diff.notna()
        & (time_diff != EXPECTED_INTERVAL)
    )

    record_issue(
        "Unexpected candle intervals",
        "WARNING",
        int(unexpected_intervals.sum()),
        time_diff[unexpected_intervals].head(10).to_dict()
    )

    # Hourly boundary alignment (UTC)
    misaligned_timestamps = (
        (data.index.minute != 0)
        | (data.index.second != 0)
        | (data.index.microsecond != 0)
    )

    record_issue(
        "Misaligned hourly timestamps",
        "WARNING",
        int(misaligned_timestamps.sum())
    )

    # Check open_time against index
    if "open_time" in data.columns:
        open_time_mismatch = (
            data.index != pd.DatetimeIndex(data["open_time"])
        )

        record_issue(
            "Open time and index mismatch",
            "ERROR",
            int(open_time_mismatch.sum())
        )

    # Close time should follow open time
    if {"open_time", "close_time"}.issubset(data.columns):
        invalid_candle_duration = (
            data["close_time"] <= data["open_time"]
        )

        record_issue(
            "Invalid candle duration",
            "ERROR",
            int(invalid_candle_duration.sum())
        )

        # Non-final candles
    if REQUIRE_FINAL_CANDLES and "is_final" in data.columns:
        non_final = ~data["is_final"]

        record_issue(
            "Non-final candles",
            "WARNING",
            int(non_final.sum())
        )

    # Check open_time and close_time ordering
    if {"open_time", "close_time"}.issubset(data.columns):
        invalid_times = (
            data["close_time"] < data["open_time"]
        )

        record_issue(
            "Close time before open time",
            "ERROR",
            int(invalid_times.sum())
        )

    # CHECK_FRESHNESS = True   # set False for backtesting

    # if CHECK_FRESHNESS:
    #     age = pd.Timestamp.now(tz="UTC") - data["close_time"].max()
    #     if age > MAX_STALE_AGE:
    #         record_issue("Stale data", "WARNING", 1, str(age))


def describe(data):
    # Number of observations per weekday
    weekday_counts = data.groupby(
        data.index.day_name()
    ).size()

    print(weekday_counts)

    # Weekend observations
    weekend_count = (
        data.index.dayofweek >= 5
    ).sum()

    print("Weekend observations:", weekend_count)


def validate(df, logger):
    issues = []

    def record_issue(check, severity, count, details=None):
        if count == 0:
            return
        issues.append({"check": check, "severity": severity,
                       "count": count, "details": details})
        log = logger.error if severity == "ERROR" else logger.warning
        log(f"{check}: {count} issue(s)")

    check_index(df, record_issue)   # before sorting
    df = df.sort_index()
    check_missing(df, record_issue)
    check_prices(df, record_issue)
    check_time(df, record_issue)
    check_volume(df, record_issue)
    describe(df)

    report = pd.DataFrame(issues)
    
    if not report.empty:
        print(report.to_string(index=False))

        errors = report.loc[
            report["severity"] == "ERROR", "count"
        ].sum()

        warnings = report.loc[
            report["severity"] == "WARNING", "count"
        ].sum()

    else:
        errors = 0
        warnings = 0

    logger.info("Validation completed")
    logger.info("Total errors: %s", errors)
    logger.info("Total warnings: %s", warnings)

    print("\n========== VALIDATION SUMMARY ==========")
    print(f"Total checks with issues: {len(report)}")
    print(f"Errors: {errors}")
    print(f"Warnings: {warnings}")
    print(f"Log file: {LOG_PATH}")
    print("========================================")

    if errors > 0:
        raise SystemExit("Stopped: fix the errors in the log first")
    
    return report


def drop_non_final(df):
    if REQUIRE_FINAL_CANDLES and "is_final" in df.columns:
        return df[df["is_final"].fillna(True).astype(bool)]
    return df

def add_synthetic_candles(
    df,
    interval="1h",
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


validate(data, logger)
clean = drop_non_final(data)
data_filled = add_synthetic_candles(clean, interval="1h", logger=logger)

# data_raw = data.copy(deep=True)

# data_filled = add_synthetic_candles(
#     data_raw,
#     interval="1h",
#     logger=logger
# )

# synthetic = data_filled[
#     data_filled["is_synthetic"]
# ]

# print("Original rows:", len(data_raw))
# print("Filled rows:", len(data_filled))
# print("Synthetic rows:", len(synthetic))

# print(
#     "Missing timestamps after filling:",
#     len(
#         pd.date_range(
#             data_filled.index.min(),
#             data_filled.index.max(),
#             freq="1h"
#         ).difference(data_filled.index)
#     )
# )
