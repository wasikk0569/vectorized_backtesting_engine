import pandas as pd

EXPECTED_INTERVAL = pd.Timedelta(hours=1)

# Configurable thresholds
MAX_PRICE_JUMP = 0.20       # 20%
# Price jump detection: A fixed 20% threshold is a starting point. A rolling volatility-based threshold will be more appropriate for systematic strategies.

MAX_STALE_AGE = pd.Timedelta(hours=2)

# Set this to True only if the dataset is expected
# to contain finalized candles exclusively.
REQUIRE_FINAL_CANDLES = True