import pandas as pd
import numpy as np
import logging
from pathlib import Path
import logging


def get_logger(data_path, log_dir="logs"):
    log_path = Path(log_dir) / f"{Path(data_path).stem}_data_validation.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)   # creates src\logs

    logger = logging.getLogger("data_validation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler = logging.FileHandler(
        log_path,
        mode="w",
        encoding="utf-8"
    )

    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    logger.info(f"Starting {log_path} data validation")
    # logger.info("Dataset shape: %s", data.shape)

    return logger

def load_data(path):
    data = pd.read_parquet(path)

    data = data.copy()

    data = data.set_index(
        "open_time",
        drop=False
    ).sort_index()

    data.index.name = "timestamp"

    return data
    # data = data.copy()

