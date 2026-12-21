from pathlib import Path

from ohlcv.loader import load_data, get_logger
from ohlcv.data_validation import validate
from ohlcv.cleaning import drop_non_final, add_synthetic_candles

BASE_DIR = Path(__file__).resolve().parent

def run(path):
    logger = get_logger(path, log_dir=BASE_DIR / "logs")
    print(logger)
    df = load_data(path)
    logger.info("Starting %s, shape %s", path.name, df.shape)
    validate(df, logger)   # stops the run if there are errors
    df = drop_non_final(df)
    return add_synthetic_candles(df, interval="1h", logger=logger)

if __name__ == "__main__":
    filled = run(BASE_DIR / "data" / "BTCUSDT.parquet")
    filled.to_parquet(BASE_DIR / "data" / "BTCUSDT_filled.parquet")