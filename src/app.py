"""Monte Carlo screen.  Run:  streamlit run mc_app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import sys
from pathlib import Path

# first folder, here or above, that contains src/portfolio
start_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [start_dir, *start_dir.parents] if (p / "src" / "portfolio").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# put Vectorized_Backtest/ (parent of src/) on sys.path
# ROOT = Path().resolve().parents[1]
# if str(ROOT) not in sys.path:
#     sys.path.insert(0, str(ROOT))


PPY = 365 * 24        # 1h bars
BLOCK = 72            # bootstrap block length in bars


# ============ PART 1: FUNCTIONS ============

# def load_returns():
#     """PUT YOUR ENGINE HERE. Return (bar returns as a 1D array, is_demo)."""
#     # from monte_carlo import run_oos, bar_returns
#     # start, end = windows[0]["oos"].index[0], windows[-1]["oos"].index[-1]
#     # pf = run_oos(data, signal_fn, start, end)
#     # return bar_returns(pf, start), False
#     return np.random.default_rng(1).normal(0.00003, 0.004, 3000), True

def load_returns():
    from validation.monte_carlo import run_oos, bar_returns
    from validation.walk_forward import walk_forward
    from strategies.ma_crossover import generate_ma_signals

    data = pd.read_parquet("E:\Quant Finance\Vectorized_Backtest\src\data\BTCUSDT_filled.parquet")   # your data loader
    windows = walk_forward(data)
    start, end = windows[0]["oos"].index[0], windows[-1]["oos"].index[-1]
    signal_fn = lambda d: generate_ma_signals(d, 20, 50, "SMA")  # your frozen values
    pf = run_oos(data, signal_fn, start, end)
    return bar_returns(pf, start), False

def metrics(r):
    """Metrics of one path. Swap in monte_carlo.bar_metrics if you prefer vectorbt."""
    eq = np.r_[1.0, np.cumprod(1 + r)]
    sd = r.std(ddof=1)
    loss = -r[r < 0].sum()
    return {
        "Total return %": (eq[-1] - 1) * 100,
        "CAGR %": (eq[-1] ** (PPY / len(r)) - 1) * 100,
        "Sharpe": r.mean() / sd * np.sqrt(PPY) if sd > 0 else np.nan,
        "Max drawdown %": (eq / np.maximum.accumulate(eq) - 1).min() * 100,
        "Volatility %": sd * np.sqrt(PPY) * 100,
        "Profit factor": r[r > 0].sum() / loss if loss > 0 else np.nan,
    }


def resample(r, method, rng):
    n = len(r)
    if method == "Permutation":
        return rng.permutation(r)
    block = min(BLOCK, n)                               # circular block bootstrap
    starts = rng.integers(0, n, int(np.ceil(n / block)))
    idx = (starts[:, None] + np.arange(block)).ravel()[:n] % n
    return r[idx]


def simulate(r, method, n_sims, progress=None, seed=42):
    """Returns (metrics per simulation, sampled equity paths, their bar numbers)."""
    rng = np.random.default_rng(seed)
    points = np.unique(np.linspace(0, len(r), min(len(r) + 1, 500)).astype(int))
    paths = np.empty((n_sims, len(points)))             # thinned to save memory
    rows = []
    for i in range(n_sims):
        s = resample(r, method, rng)
        rows.append(metrics(s))
        paths[i] = (np.r_[1.0, np.cumprod(1 + s)][points] - 1) * 100
        if progress and ((i + 1) % max(1, n_sims // 100) == 0 or i + 1 == n_sims):
            progress((i + 1) / n_sims)
    return pd.DataFrame(rows), paths, points


def interval_table(r, sims, ci):
    q = sims.quantile([(1 - ci) / 2, (1 + ci) / 2])
    return pd.DataFrame({"Observed": pd.Series(metrics(r)),
                         "Lower": q.iloc[0], "Upper": q.iloc[1]})


def path_chart(r, paths, points, ci):
    lo, mid, hi = np.quantile(paths, [(1 - ci) / 2, 0.5, (1 + ci) / 2], axis=0)
    observed = (np.r_[1.0, np.cumprod(1 + r)][points] - 1) * 100
    fig = go.Figure()
    fig.add_scatter(x=points, y=hi, line=dict(width=0), showlegend=False)
    fig.add_scatter(x=points, y=lo, line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(80,110,230,0.25)", name=f"{ci:.0%} band")
    fig.add_scatter(x=points, y=mid, line=dict(color="#e8364f"), name="Median")
    fig.add_scatter(x=points, y=observed, line=dict(color="#22b8a0"), name="Observed")
    fig.update_layout(height=420, xaxis_title="Bar", yaxis_title="Cumulative return %",
                      margin=dict(t=20, b=10))
    return fig


def histogram(values, observed, title, color):
    fig = go.Figure(go.Histogram(x=values.dropna(), nbinsx=50, marker_color=color))
    fig.add_vline(x=observed, line_dash="dash", annotation_text="observed")
    fig.update_layout(height=320, title=title, margin=dict(t=50, b=10))
    return fig


# ============ PART 2: STREAMLIT UI ============

st.set_page_config(page_title="Monte Carlo", layout="wide")
st.title("Monte Carlo simulation")
controls, charts = st.columns([1, 3])

with controls:
    method = st.selectbox("Method", ["Bootstrap", "Permutation"])
    n_sims = st.number_input("Number of simulations", 100, 10_000, 1000, step=100)
    ci = st.number_input("Confidence interval", 0.50, 0.99, 0.95, step=0.01)
    run = st.button("Run", type="primary", width="stretch")

if run:
    r, is_demo = load_returns()                                    # <-- your engine
    r = np.asarray(r, dtype=float)
    if len(r) < 2 or not np.isfinite(r).all() or (r <= -1).any():
        st.error("Need at least 2 finite returns, all above -100%.")
        st.stop()
    bar = charts.progress(0.0, text="Simulating...")               # <-- progress bar
    sims, paths, points = simulate(                                # <-- simulation
        r, method, int(n_sims),
        progress=lambda f: bar.progress(f, text=f"Simulating... {f:.0%}"))
    bar.empty()
    st.session_state.result = (r, is_demo, method, sims, paths, points)

if "result" not in st.session_state:
    charts.info("Choose your settings and press Run.")
    st.stop()

r, is_demo, used, sims, paths, points = st.session_state.result
table = interval_table(r, sims, ci)                                # <-- table
observed = table["Observed"]

with controls:
    st.dataframe(table.round(2), width="stretch")

with charts:
    if is_demo:
        st.warning("Showing random demo data. Connect your engine in load_returns().")
    st.subheader(f"{used}: {len(sims):,} simulations, {len(r):,} bars")
    st.plotly_chart(path_chart(r, paths, points, ci), width="stretch")   # <-- paths
    left, right = st.columns(2)
    if used == "Bootstrap":
        left.plotly_chart(histogram(sims["Sharpe"], observed["Sharpe"],
                                    "Sharpe ratio", "#4666e5"), width="stretch")
    else:
        left.info("Sharpe isn't plotted: reordering returns doesn't change it.")
    right.plotly_chart(histogram(sims["Max drawdown %"], observed["Max drawdown %"],
                                 "Max drawdown %", "#e8364f"), width="stretch")