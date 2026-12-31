import pandas as pd

EXPECTED_INTERVAL = pd.Timedelta(hours=1)

# Configurable thresholds
MAX_PRICE_JUMP = 0.20       # 20%
# Price jump detection: A fixed 20% threshold is a starting point. A rolling volatility-based threshold will be more appropriate for systematic strategies.

MAX_STALE_AGE = pd.Timedelta(hours=2)

# Set this to True only if the dataset is expected
# to contain finalized candles exclusively.
REQUIRE_FINAL_CANDLES = True
SIZING = dict(risk=0.01, mult=3.0, cap=0.70, window=14)   # window = ATR bars
TIMEFRAME = "1h"
BLOCK_SIZE_IN_BARS = 72   
# BLOCK_24 = 24      
# BLOCK_72 = 72      
# BLOCK_168 = 168     
ATR_WINDOW = 14
VOL_EXPOSURE_WINDOW_DAYS = 30 
YEAR_TIMEFRAME="365d"         
EXPECTED_INTERVAL = pd.Timedelta(TIMEFRAME)
BARS_PER_DAY = pd.Timedelta("1D") / EXPECTED_INTERVAL
BARS_PER_YEAR = 365 * BARS_PER_DAY
MAX_STALE_AGE = 2 * EXPECTED_INTERVAL