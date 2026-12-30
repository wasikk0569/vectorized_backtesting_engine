"""Helpers for the Monte Carlo screen. All resampling and metrics come from monte_carlo.py."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.validation import monte_carlo as mc


def run_simulation(returns, method="Bootstrap", n_sims=1000, block=72,
                   seed=42, progress=None):
    """Run mc.bootstrap or mc.permutation and keep metrics plus equity paths."""
    r = np.asarray(returns, dtype=float)
    points = np.unique(np.linspace(0, len(r), min(len(r) + 1, 500)).astype(int))
    rows, paths = [], []

    def record(sample):                     # called by monte_carlo once per simulation
        m = mc.bar_metrics(sample)
        rows.append(m)
        paths.append((np.r_[1.0, np.cumprod(1 + sample)][points] - 1) * 100)
        if progress:
            progress(len(rows) / n_sims)
        return m

    if method == "Bootstrap":
        mc.bootstrap(r, record, n_sims=n_sims, block=min(block, len(r)), seed=seed)
    elif method == "Permutation":
        mc.permutation(r, record, n_sims=n_sims, seed=seed)
    else:
        raise ValueError("method must be 'Bootstrap' or 'Permutation'")

    return {"method": method, "returns": r, "points": points,
            "paths": np.array(paths), "sims": pd.DataFrame(rows),
            "observed": pd.Series(mc.bar_metrics(r))}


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
