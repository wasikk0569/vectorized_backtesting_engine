"""Minimal Streamlit interface for the local vectorized backtest project."""

from pathlib import Path

import pandas as pd
import streamlit as st

from portfolio import performance_stats, run_backtest, run_backtest2RR


ROOT = Path(__file__).resolve().parent
DATA_FILES = {
    path.stem.replace("USDT", "/USDT"): path
    for path in ROOT.glob("*USDT.parquet")
}
PRICE_COLUMNS = ["open", "high", "low", "close"]
VOLUME_COLUMNS = [
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
]


@st.cache_data(show_spinner="Loading candles…")
def load_data(path: str) -> pd.DataFrame:
    data = pd.read_parquet(path)
    data.index = pd.to_datetime(data.index, utc=True)
    return data.sort_index()


def validate_data(data: pd.DataFrame) -> dict:
    missing_columns = [column for column in PRICE_COLUMNS if column not in data]
    missing_values = int(data.isna().sum().sum())
    negative_volume = int(
        (data[[column for column in VOLUME_COLUMNS if column in data]] < 0)
        .any(axis=1)
        .sum()
    ) if any(column in data for column in VOLUME_COLUMNS) else 0

    if not missing_columns:
        invalid_ohlc = (
            (data["high"] < data[["open", "close"]].max(axis=1))
            | (data["low"] > data[["open", "close"]].min(axis=1))
            | (data["high"] < data["low"])
        )
        invalid_ohlc_count = int(invalid_ohlc.sum())
    else:
        invalid_ohlc_count = 0

    gaps = data.index.to_series().diff()
    missing_hours = int((gaps > pd.Timedelta(hours=1)).sum())
    return {
        "Rows": len(data),
        "Columns": len(data.columns),
        "Missing values": missing_values,
        "Duplicate rows": int(data.duplicated().sum()),
        "Duplicate timestamps": int(data.index.duplicated().sum()),
        "Negative volume rows": negative_volume,
        "Invalid OHLC rows": invalid_ohlc_count,
        "Gaps over 1 hour": missing_hours,
        "Missing price columns": ", ".join(missing_columns) or "None",
    }


st.set_page_config(page_title="Vectorized Backtest", layout="wide")
st.title("Vectorized Backtest")
st.caption("Backtest the local hourly candle files with your selected strategy.")

if not DATA_FILES:
    st.error("No *USDT.parquet files found next to main.py.")
    st.stop()

with st.sidebar:
    st.header("Backtest settings")
    symbol = st.selectbox("Market", list(DATA_FILES))
    strategy = st.selectbox(
        "Strategy",
        ["Moving Average Crossover", "Risk Reward"],
    )
    if strategy == "Risk Reward":
        st.caption("Uses the moving average signal for entries, with stop loss and take profit exits.")
    fast_window = st.number_input("Fast moving average", min_value=2, max_value=500, value=20)
    slow_window = st.number_input("Slow moving average", min_value=3, max_value=2000, value=100)
    initial_equity = st.number_input("Initial equity", min_value=1.0, value=10_000.0, step=1_000.0)
    if strategy == "Moving Average Crossover":
        allocation = st.slider("Equity allocation per position", 0.01, 1.0, 0.95, 0.01)
    else:
        risk_pct = st.number_input(
            "Risk per trade (% of equity)",
            min_value=0.1,
            max_value=100.0,
            value=1.0,
            step=0.1,
        ) / 100
        reward_risk = st.number_input(
            "Reward / risk ratio",
            min_value=0.1,
            max_value=20.0,
            value=2.0,
            step=0.1,
        )
    fee_rate = st.number_input("Commission rate", min_value=0.0, max_value=0.1, value=0.001, step=0.0001, format="%.4f")
    slippage_rate = st.number_input("Slippage rate", min_value=0.0, max_value=0.1, value=0.001, step=0.0001, format="%.4f")

data = load_data(str(DATA_FILES[symbol]))
st.subheader(f"{symbol} · {data.index.min():%Y-%m-%d} to {data.index.max():%Y-%m-%d}")

with st.expander("Data validation", expanded=False):
    validation = validate_data(data)
    st.dataframe(pd.Series(validation, name="Value").to_frame(), use_container_width=True)
    with st.expander("Preview data"):
        st.dataframe(data.head(20), use_container_width=True)

if fast_window >= slow_window:
    st.warning("Fast moving average must be shorter than the slow moving average.")
    st.stop()

required = ["open", "close"]
if any(column not in data for column in required):
    st.error("The selected file must include open and close columns to run this backtest.")
    st.stop()

prices = data.dropna(subset=required).copy()
prices = prices[(prices["open"] > 0) & (prices["close"] > 0)]
prices["fast_ma"] = prices["close"].rolling(int(fast_window)).mean()
prices["slow_ma"] = prices["close"].rolling(int(slow_window)).mean()
prices["signal"] = (prices["fast_ma"] > prices["slow_ma"]).astype(int)
prices.loc[prices["slow_ma"].isna(), "signal"] = 0

trade_history = pd.DataFrame()
if strategy == "Risk Reward":
    portfolio, trade_history = run_backtest2RR(
        prices,
        initial_equity=float(initial_equity),
        risk_pct=float(risk_pct),
        reward_risk=float(reward_risk),
        fee_rate=float(fee_rate),
        slippage_rate=float(slippage_rate),
    )
else:
    portfolio = run_backtest(
        prices,
        initial_equity=float(initial_equity),
        allocation=float(allocation),
        fee_rate=float(fee_rate),
        slippage_rate=float(slippage_rate),
    )
returns = portfolio["equity"].pct_change().fillna(0)
stats = performance_stats(returns)
stats["Final Equity"] = float(portfolio["equity"].iloc[-1])
if strategy == "Risk Reward":
    stats["Trades"] = len(trade_history)
    stats["Trading Costs"] = (
        float(trade_history["total_cost"].sum())
        if "total_cost" in trade_history
        else 0.0
    )
else:
    stats["Trades"] = int((portfolio["action"] == "BUY").sum())
    stats["Trading Costs"] = float(portfolio["total_trading_cost"].iloc[-1])

st.subheader("Performance")
columns = st.columns(4)
display_stats = [
    ("Final Equity", f"{stats['Final Equity']:,.2f}"),
    ("Total Return", f"{stats['Total Return']:.2%}"),
    ("Sharpe Ratio", f"{stats['Sharpe Ratio']:.2f}"),
    ("Max Drawdown", f"{stats['Maximum Drawdown']:.2%}"),
    ("Sortino Ratio", f"{stats['Sortino Ratio']:.2f}"),
    ("Trades", f"{stats['Trades']:,}"),
    ("Trading Costs", f"{stats['Trading Costs']:,.2f}"),
]
for column, (label, value) in zip(columns + st.columns(3), display_stats):
    column.metric(label, value)

chart_data = pd.DataFrame(
    {
        "Equity": portfolio["equity"],
        "Buy & Hold": float(initial_equity) * prices["close"] / prices["close"].iloc[0],
    },
    index=prices.index,
)
st.subheader("Equity curve")
st.line_chart(chart_data)

with st.expander("Recent portfolio activity"):
    activity = (
        trade_history
        if strategy == "Risk Reward"
        else portfolio.loc[portfolio["action"].notna()]
    )
    st.dataframe(activity.tail(20), use_container_width=True)
