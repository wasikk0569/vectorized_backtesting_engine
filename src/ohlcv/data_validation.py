# from loader import get_logger
import pandas as pd
import numpy as np
from src.config import EXPECTED_INTERVAL, MAX_PRICE_JUMP, MAX_STALE_AGE, REQUIRE_FINAL_CANDLES

def check_missing(data, record_issue, logger):
    # Missing values
    missing_values = data.isna().sum()
    record_issue(
        "Missing values",
        "ERROR",
        int(missing_values.sum()),
        missing_values[missing_values > 0].to_dict()
    )

def check_index(data, record_issue, logger):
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

def check_prices(data, record_issue, logger):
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

def check_volume(data, record_issue, logger):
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

def check_time(data, record_issue, logger):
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
    # logger = get_logger(path)

    issues = []

    def record_issue(check, severity, count, details=None):
        if count == 0:
            return
        issues.append({"check": check, "severity": severity,
                       "count": count, "details": details})
        log = logger.error if severity == "ERROR" else logger.warning
        log(f"{check}: {count} issue(s)")

    check_index(df, record_issue, logger)   # before sorting
    df = df.sort_index()
    check_missing(df, record_issue, logger)
    check_prices(df, record_issue, logger)
    check_time(df, record_issue, logger)
    check_volume(df, record_issue, logger)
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
    # print(f"Log file: {LOG_PATH}")
    print("========================================")

    if errors > 0:
        raise SystemExit("Stopped: fix the errors in the log first")
    
    return report



# validate(data, logger)
# clean = drop_non_final(data)
# data_filled = add_synthetic_candles(clean, interval="1h", logger=logger)

