import pandas as pd
import numpy as np
import logging

from pathlib import Path

pair = "src/data/BTCUSDT.parquet"

DATA_PATH = Path(pair)
# LOG_PATH = Path(f"./logs/{pair}data_validation.log")
LOG_PATH = Path("logs") / f"{DATA_PATH.stem}_data_validation.log"

data = pd.read_parquet(DATA_PATH)

data = data.copy()

data = data.set_index(
    "open_time",
    drop=False
).sort_index()

data.index.name = "timestamp"

# data = data.copy()

LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("data_validation")
logger.setLevel(logging.INFO)
logger.handlers.clear()

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

file_handler = logging.FileHandler(
    LOG_PATH,
    mode="w",
    encoding="utf-8"
)

file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

logger.info(f"Starting {pair} data validation")
logger.info("Dataset shape: %s", data.shape)
