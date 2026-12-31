"""Helpers for the Monte Carlo screen. All resampling and metrics come from monte_carlo.py."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from src.validation import monte_carlo as mc
from src.config import TIMEFRAME, YEAR_TIMEFRAME, BLOCK_SIZE_IN_BARS

def all_metrics(r):
    """bar_metrics plus the other table metrics, all from vectorbt. r = 1h returns."""
    a = mc._acc(r)                                    # 1h returns accessor
    a0 = mc._acc(np.r_[0.0, r])                       # zero first: count starting capital
    daily = a.daily().vbt.returns(freq="1d", year_freq=YEAR_TIMEFRAME)
    return {**mc.bar_metrics(r),
            "calmar": a0.calmar_ratio(),
            "max_drawdown_duration": a0.drawdowns.max_duration() / pd.Timedelta(TIMEFRAME),
            "mean_candle_return": r.mean() * 100,
            "daily_var": daily.value_at_risk(cutoff=0.05) * 100}


def screen_table(result, ci=0.95):
    """LOWER / UPPER table. For bar-level results only."""
    t = interval_table(result, ci)
    names = {"cagr": "CAGR", "sharpe": "SHARPE_RATIO", "calmar": "CALMAR_RATIO",
             "profit_factor": "PROFIT_FACTOR",
             "max_drawdown": "MAX_DRAWDOWN",
             "max_drawdown_duration": "MAX_DRAWDOWN_DURATION",
             "volatility": "VOLATILITY_ANNUALIZED",
             "mean_candle_return": "MEAN_CANDLE_RETURN", "daily_var": "DAILY_VAR"}
    out = t.loc[list(names), ["lower", "upper"]].rename(index=names)
    out.columns = ["LOWER", "UPPER"]
    out.loc[["CAGR", "MAX_DRAWDOWN", "VOLATILITY_ANNUALIZED"]] *= 100   # to %
    return out


def run_simulation(returns, method="Bootstrap", n_sims=1000, block=BLOCK_SIZE_IN_BARS, seed=42, progress=None):
    r = np.asarray(returns, dtype=float)

    # 1. resample
    if method not in ("Bootstrap", "Permutation"):
        raise ValueError("method must be 'Bootstrap' or 'Permutation'")
    samples = np.array(list(mc.resample(r, method.lower(), n_sims, min(block, len(r)), seed)))

    # 2. metrics for each sample
    rows = []
    for i, sample in enumerate(samples):
        rows.append(all_metrics(sample))
        if progress:
            progress((i + 1) / n_sims)

    # 3. equity paths in %, keeping about 500 points for plotting
    equity = np.column_stack([np.ones(n_sims), np.cumprod(1 + samples, axis=1)])
    points = np.unique(np.linspace(0, len(r), min(len(r) + 1, 500)).astype(int))
    paths = (equity[:, points] - 1) * 100

    return {"method": method, "returns": r, "points": points, "paths": paths,
            "sims": pd.DataFrame(rows), "observed": pd.Series(all_metrics(r))}


def interval_table(result, ci=0.95):
    q = result["sims"].replace([np.inf, -np.inf], np.nan).quantile(
        [(1 - ci) / 2, (1 + ci) / 2])
    return pd.DataFrame({"observed": result["observed"],
                         "lower": q.iloc[0], "upper": q.iloc[1]})


def plot_paths(result, ci=0.95):
    x = result["points"]
    lo, mid, hi = np.quantile(result["paths"], [(1 - ci) / 2, 0.5, (1 + ci) / 2], axis=0)
    observed = (np.r_[1.0, np.cumprod(1 + result["returns"])][x] - 1) * 100
    fig = go.Figure()
    fig.add_scatter(x=x, y=hi, line=dict(width=0), showlegend=False)
    fig.add_scatter(x=x, y=lo, line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(80,110,230,0.25)", name=f"{ci:.0%} band")
    fig.add_scatter(x=x, y=mid, line=dict(color="#e8364f"), name="Median")
    fig.add_scatter(x=x, y=observed, line=dict(color="#22b8a0"), name="Observed")
    fig.update_layout(title=f"{result['method']}: equity paths", xaxis_title="Bar",
                      yaxis_title="Cumulative return %", height=420)
    return fig


def plot_histogram(result, metric="max_drawdown"):
    values = result["sims"][metric].replace([np.inf, -np.inf], np.nan).dropna()
    fig = go.Figure(go.Histogram(x=values, nbinsx=50))
    fig.add_vline(x=result["observed"][metric], line_dash="dash",
                  annotation_text="observed")
    fig.update_layout(title=f"{result['method']}: {metric}", height=350)
    return fig
