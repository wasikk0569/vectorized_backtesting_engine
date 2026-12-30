"""Monte Carlo screen.  Run from the project root:  streamlit run src/app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "portfolio").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.validation import monte_carlo as mc
from src.validation.mc_screen import run_simulation, interval_table, screen_table, plot_paths, plot_histogram
from src.validation.walk_forward import walk_forward
from src.strategies.ma_crossover import generate_ma_signals


def signal_fn(d):
    return generate_ma_signals(d, 20, 50, "SMA")            # frozen parameters


@st.cache_data(show_spinner="Running the OOS backtest...")
def load_backtest():
    data = pd.read_parquet(ROOT / "src" / "data" / "BTCUSDT_filled.parquet")
    windows = walk_forward(data)
    start, end = windows[0]["oos"].index[0], windows[-1]["oos"].index[-1]
    pf = mc.run_oos(data, signal_fn, start, end)
    return data, start, end, mc.bar_returns(pf, start), mc.trade_returns(pf)[0]


st.set_page_config(page_title="Monte Carlo", layout="wide")
st.title("Monte Carlo validation")

with st.sidebar:
    method = st.selectbox("Method", ["Bar bootstrap", "Trade permutation", "Market permutation"])
    market = method == "Market permutation"
    n_sims = int(st.number_input("Number of simulations", 10, 10_000,
                                 100 if market else 1000, step=10, key=f"n_{method}"))
    ci = st.number_input("Confidence interval", 0.50, 0.99, 0.95, step=0.01, disabled=market)
    run = st.button("Run", type="primary")

if run:
    data, start, end, bar_rets, trade_rets = load_backtest()
    bar = st.progress(0.0, text="Simulating...")

    def progress(f):
        bar.progress(f, text=f"Simulating... {f:.0%}")

    if method == "Bar bootstrap":
        result = run_simulation(bar_rets, "Bootstrap", n_sims, progress=progress)
    elif method == "Trade permutation":
        result = run_simulation(trade_rets, "Permutation", n_sims, block=1, progress=progress)
    else:
        table, sims = mc.market_permutation_test(data, signal_fn, start, end,
                                                 n_sims=n_sims, progress=progress)
        result = {"method": method, "sims": sims, "table": table,
                  "observed": table["observed"]}
    bar.empty()
    st.session_state[method] = result

if method not in st.session_state:
    st.info("Choose your settings and press Run.")
    st.stop()

result = st.session_state[method]
st.subheader(f"{method}: {len(result['sims']):,} simulations")

if market:
    table = result["table"]
    p, sharpe = table.loc["sharpe", "p_value"], table.loc["sharpe", "observed"]
    left, right = st.columns(2)
    left.metric("Observed Sharpe", f"{sharpe:.2f}")
    right.metric("p-value", f"{p:.3f}")
    if p < 0.05 and sharpe > 0:
        st.success("Pass: p below 0.05 and Sharpe above 0.")
    else:
        st.error("Fail: edge not shown.")
    st.plotly_chart(plot_histogram(result, "sharpe"))
    st.dataframe(table.round(3))
else:
    metrics = ["total_return", "sharpe", "max_drawdown"] if method == "Bar bootstrap" \
        else ["max_drawdown"]
    if method == "Bar bootstrap":
        st.dataframe(screen_table(result, ci).style.format("{:.2f}"))
    else:
        st.dataframe(interval_table(result, ci).loc[metrics].round(3))
    paths = plot_paths(result, ci)
    if method == "Trade permutation":
        paths.update_layout(xaxis_title="Trade number")
    st.plotly_chart(paths)
    for col, m in zip(st.columns(len(metrics)), metrics):
        fig = plot_histogram(result, m)
        if m == "max_drawdown":
            fig.update_traces(marker_color="red")
        col.plotly_chart(fig)