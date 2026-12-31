"""Monte Carlo validation of a frozen-parameter strategy on walk-forward OOS data."""
import numpy as np
import pandas as pd
from src.portfolio.position_sizing import Context, run_allocation
from src.config import TIMEFRAME, YEAR_TIMEFRAME, SIZING, BLOCK_SIZE_IN_BARS

EXEC = ("long_entries", "long_exits", "short_entries", "short_exits")

def synthetic_mask(data):
    if "is_synthetic" in data.columns:
        return data["is_synthetic"].fillna(False).astype(bool)
    return pd.Series(False, index=data.index)


# 1. Frozen strategy on OOS, with indicator warm-up taken from earlier bars
def run_oos(data, signal_fn, oos_start, oos_end, method="atr_equity", sizing=None, initial_cash=10_000, fees=0.001, slippage=0.0005):
    """signal_fn(data) -> DataFrame with the four raw signal columns in EXEC."""
    data = data.loc[:oos_end]                       # nothing after OOS
    syn = synthetic_mask(data)
    raw = signal_fn(data)
    in_oos = data.index >= oos_start
    ex = {}
    for c in EXEC:                                  # act on the next REAL bar
        s = raw[c].loc[~syn].shift(1, fill_value=False)
        ex[c] = s.reindex(data.index, fill_value=False).astype(bool)
    for c in ("long_entries", "short_entries"):     # flat until OOS starts
        ex[c] &= in_oos
    ctx = Context(data, *(ex[c] for c in EXEC), initial_cash=initial_cash,
                  fees=fees, slippage=slippage)
    sizing = sizing or dict(risk=0.01, mult=3.0, cap=0.70)
    return run_allocation(ctx, method, **sizing)["combined"]


def bar_returns(pf, oos_start):
    equity = pf.value().loc[oos_start:].astype(float)
    if not np.isfinite(equity).all() or (equity <= 0).any():
        raise ValueError("Equity must be finite and positive")
    prev = equity.shift(1)
    prev.iloc[0] = float(np.squeeze(pf.init_cash))  # keep the first bar
    return (equity / prev - 1).to_numpy()


def trade_returns(pf):
    """Closed-trade PnL divided by account equity before the trade."""
    rec = pf.trades.records.sort_values(["entry_idx", "id"])
    pnl = rec["pnl"].to_numpy(float)
    before = float(np.squeeze(pf.init_cash)) + np.r_[0.0, np.cumsum(pnl)[:-1]]
    closed = rec["status"].to_numpy() == 1
    return (pnl / before)[closed], float(pnl[~closed].sum())


# 2. Metrics
def max_drawdown(r):
    eq = np.r_[1.0, np.cumprod(1 + r)]              # include starting capital
    return (eq / np.maximum.accumulate(eq) - 1).min()


def losing_streak(r):
    edges = np.flatnonzero(np.r_[True, r >= 0, True])
    return int(np.diff(edges).max() - 1)


def _acc(r):
    """vectorbt returns accessor for one return array."""
    idx = pd.date_range("2000-01-01", periods=len(r), freq=TIMEFRAME)
    return pd.Series(r, index=idx).vbt.returns(freq=TIMEFRAME, year_freq=YEAR_TIMEFRAME)


def _drawdown(r):
    """Zero first return, so losses from starting capital count."""
    return _acc(np.r_[0.0, r]).max_drawdown()


def bar_metrics(r):
    a = _acc(r)
    return {"total_return": a.total(), "cagr": a.annualized(),
            "volatility": a.annualized_volatility(),
            "sharpe": a.sharpe_ratio(), "max_drawdown": _drawdown(r),
            "profit_factor": a.omega_ratio()}  # omega at 0 = gains / losses


def trade_metrics(r):
    a = _acc(r)                                 # index is only a placeholder
    return {"total_return": a.total(),
            "win_rate": (r > 0).mean(), "expectancy": r.mean(),
            "profit_factor": a.omega_ratio(),
            "max_drawdown": _drawdown(r),
            "max_losing_streak": losing_streak(r)}


# 3. Resampling
def resample(r, method, n_sims, block=1, seed=42):
    """Yield resampled versions of r, one per simulation."""
    n = len(r)
    if method == "bootstrap" and (n < 2 or not 1 <= block <= n):
        raise ValueError("Need 2+ returns and 1 <= block <= len(returns)")
    rng = np.random.default_rng(seed)
    for _ in range(n_sims):
        if method == "permutation":
            yield rng.permutation(r)
        else:                                       # circular block bootstrap
            starts = rng.integers(0, n, int(np.ceil(n / block)))
            yield r[(starts[:, None] + np.arange(block)).ravel()[:n] % n]


def bootstrap(r, metric_fn, n_sims=5000, block=1, seed=42):
    """block=1 is the ordinary bootstrap."""
    return pd.DataFrame([metric_fn(s) for s in resample(r, "bootstrap", n_sims, block, seed)])


def permutation(r, metric_fn, n_sims=5000, seed=42):
    """Reorder the same returns: only path-dependent metrics are informative."""
    out = [metric_fn(s) for s in resample(r, "permutation", n_sims, seed=seed)]
    cols = [c for c in ("max_drawdown", "max_losing_streak") if c in out[0]]
    return pd.DataFrame(out)[cols]
# def bootstrap(r, metric_fn, n_sims=50, block=1, seed=42):
#     """Circular block bootstrap (block=1 is the ordinary bootstrap)."""
#     n = len(r)
#     if n < 2 or not 1 <= block <= n:
#         raise ValueError("Need 2+ returns and 1 <= block <= len(returns)")
#     rng = np.random.default_rng(seed)
#     k = int(np.ceil(n / block))
#     out = []
#     for _ in range(n_sims):
#         idx = (rng.integers(0, n, k)[:, None] + np.arange(block)).ravel()[:n] % n
#         out.append(metric_fn(r[idx]))
#     return pd.DataFrame(out)


# def permutation(r, metric_fn, n_sims=50, seed=42):
#     """Reorder the same returns: only path-dependent metrics are informative."""
#     rng = np.random.default_rng(seed)
#     out = [metric_fn(rng.permutation(r)) for _ in range(n_sims)]
#     cols = [c for c in ("max_drawdown", "max_losing_streak") if c in out[0]]
#     return pd.DataFrame(out)[cols]


def permute_market(data, oos_start, rng):
    """Shuffle whole real OOS candles; history before OOS is left untouched."""
    out = data.copy()
    syn = synthetic_mask(data)
    real = data.loc[~syn, ["open", "high", "low", "close"]]
    pos = np.flatnonzero(real.index >= oos_start)
    if len(pos) == 0 or pos[0] == 0:
        raise ValueError("Need real bars both before and inside OOS")

    logp = np.log(real.to_numpy(float))
    prev_close = logp[pos - 1, 3]
    shape = logp[pos] - prev_close[:, None]         # O,H,L,C vs previous close
    shape = shape[rng.permutation(len(pos))]
    start = logp[pos[0] - 1, 3] + np.r_[0.0, np.cumsum(shape[:-1, 3])]
    new = real.copy()
    new.iloc[pos] = np.exp(start[:, None] + shape)
    out.loc[real.index, new.columns] = new

    fill = syn & (data.index >= oos_start)          # synthetic bars stay flat
    last_close = out["close"].where(~syn).ffill()
    for c in new.columns:
        out.loc[fill, c] = last_close[fill]
    return out

def p_value(sims, observed):
    """Share of shuffles at least as good; NaN if the real run has no valid value."""
    if not np.isfinite(observed):
        return np.nan
    better = sims.isna() | (sims >= observed)   # undefined shuffles count against you
    return (1 + better.sum()) / (1 + len(sims))

def market_permutation_test(data, signal_fn, oos_start, oos_end, n_sims=1000, seed=42, progress=None, **run_kw):
    """Is the real result unusual compared with markets that have no time structure?"""
    def score(d):
        r = bar_returns(run_oos(d, signal_fn, oos_start, oos_end, sizing=SIZING, **run_kw), oos_start)
        m = bar_metrics(r)
        return {k: m[k] for k in ("total_return", "sharpe", "profit_factor")}

    data = data.loc[:oos_end]
    real = score(data)
    rng = np.random.default_rng(seed)

    rows = []
    for i in range(n_sims):
        rows.append(score(permute_market(data, oos_start, rng)))
        if progress:
            progress((i + 1) / n_sims)
    sims = pd.DataFrame(rows)
    
    table = pd.DataFrame({
        "observed": real,
        "perm_median": sims.median(),
        "perm_p95": sims.quantile(0.95),
        "p_value": {k: p_value(sims[k], real[k]) for k in real},
    })
    return table, sims


def summarize(observed, sims):
    q = sims.replace([np.inf, -np.inf], np.nan).quantile([0.025, 0.05, 0.5, 0.95, 0.975]).T
    q.columns = ["p2.5", "p5", "median", "p95", "p97.5"]
    q.insert(0, "observed", pd.Series(observed).reindex(q.index))
    return q


# 4. Everything in one call
def validate(data, signal_fn, windows, n_sims=50, n_market=200,
             blocks=(BLOCK_SIZE_IN_BARS,), seed=42, **run_kw):
    start = windows[0]["oos"].index[0]
    end = windows[-1]["oos"].index[-1]
    pf = run_oos(data, signal_fn, start, end, sizing=SIZING, **run_kw)
    rb = bar_returns(pf, start)
    rt, open_pnl = trade_returns(pf)
    bar_obs, trade_obs = bar_metrics(rb), trade_metrics(rt)

    res = {"pf": pf, "bar_returns": rb, "trade_returns": rt, "open_pnl": open_pnl}
    for b in blocks:
        res[f"bar_bootstrap_{b}"] = summarize(bar_obs, bootstrap(rb, bar_metrics, n_sims, b, seed))
        res["bar_permutation"] = summarize(bar_obs, permutation(rb, bar_metrics, n_sims, seed))
        res["trade_bootstrap"] = summarize(trade_obs, bootstrap(rt, trade_metrics, n_sims, 1, seed))
        res["trade_permutation"] = summarize(trade_obs, permutation(rt, trade_metrics, n_sims, seed))
        res["market_permutation"], res["market_sims"] = market_permutation_test(data, signal_fn, start, end, n_market, seed, **run_kw)
    return res


def plot_results(res, block=BLOCK_SIZE_IN_BARS):
    import matplotlib.pyplot as plt

    rb = res["bar_returns"]
    boot = bootstrap(rb, lambda r: {"total_return": np.prod(1 + r) - 1,
                                    "max_drawdown": max_drawdown(r)}, 2000, block)
    perm = permutation(res["trade_returns"], trade_metrics, 2000)
    panels = [
        (boot["total_return"], np.prod(1 + rb) - 1, "Bar bootstrap: total return"),
        (boot["max_drawdown"], max_drawdown(rb), "Bar bootstrap: max drawdown"),
        (perm["max_drawdown"], max_drawdown(res["trade_returns"]), "Trade permutation: max drawdown"),
        (res["market_sims"]["sharpe"].dropna(),
         res["market_permutation"].loc["sharpe", "observed"], "Market permutation: Sharpe"),
   ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, (x, obs, title) in zip(axes.ravel(), panels):
        ax.hist(x, bins=50)
        ax.axvline(obs, color="black", ls="--", label="observed")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    return fig


def plot_equity_paths(res, block=BLOCK_SIZE_IN_BARS, n_sims=1000, n_lines=50, seed=42):
    """Bar block-bootstrap equity: sample paths, percentile band, observed."""
    import matplotlib.pyplot as plt

    r = res["bar_returns"]
    n = len(r)
    k = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    paths = np.empty((n_sims, n))
    for i in range(n_sims):
        idx = (rng.integers(0, n, k)[:, None] + np.arange(block)).ravel()[:n] % n
        paths[i] = np.cumprod(1 + r[idx])
    p5, p50, p95 = np.percentile(paths, [5, 50, 95], axis=0)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(paths[:n_lines].T, color="grey", alpha=0.15, lw=0.7)
    ax.fill_between(np.arange(n), p5, p95, alpha=0.2, label="5th to 95th percentile")
    ax.plot(p50, label="median")
    ax.plot(np.cumprod(1 + r), color="black", lw=2, label="observed")
    ax.axhline(1, color="red", lw=1)
    ax.set(title="Bootstrap equity paths", xlabel="OOS bar", ylabel="equity (start = 1)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_price_paths(data, oos_start, oos_end, n_lines=20, seed=42):
    """Shuffled OOS price paths against the real one (a check of permute_market)."""
    import matplotlib.pyplot as plt

    data = data.loc[:oos_end]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(12, 6))
    for _ in range(n_lines):
        path = permute_market(data, oos_start, rng).loc[oos_start:, "close"]
        ax.plot(path, color="grey", alpha=0.4, lw=0.7)
    ax.plot(data.loc[oos_start:, "close"], color="black", lw=2, label="real")
    ax.set(title="Real and shuffled OOS prices", ylabel="price")
    ax.legend()
    fig.tight_layout()
    return fig