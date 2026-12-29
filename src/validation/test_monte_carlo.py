"""Simple calls and checks for every function. Run: python test_monte_carlo.py"""
import sys
from pathlib import Path

# put Vectorized_Backtest/ (parent of src/) on sys.path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import vectorbt as vbt

from src.validation import monte_carlo as mc   # ← FIXED

# ---- small fake data: 40 days of hourly candles, OOS = last 10 days ----
rng = np.random.default_rng(1)
idx = pd.date_range("2025-01-01", periods=960, freq="1h", tz="UTC")
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, 960)))
opn = np.r_[100, close[:-1]] * np.exp(rng.normal(0, 0.001, 960))
data = pd.DataFrame({"open": opn, "high": np.maximum(opn, close) * 1.002,
                     "low": np.minimum(opn, close) * 0.998, "close": close,
                     "is_synthetic": False}, index=idx)
data.loc[idx[800:803], "is_synthetic"] = True
start, end = idx[720], idx[-1]


def signal_fn(d):
    c = d.loc[~mc.synthetic_mask(d), "close"]
    f, s = c.rolling(5).mean(), c.rolling(20).mean()
    up = ((f > s) & (f.shift(1) <= s.shift(1))).reindex(d.index, fill_value=False)
    dn = ((f < s) & (f.shift(1) >= s.shift(1))).reindex(d.index, fill_value=False)
    return pd.DataFrame({"long_entries": up, "long_exits": dn,
                         "short_entries": dn, "short_exits": up})


def ok(name, condition):
    assert condition, name
    print("PASS", name)


close_to = np.isclose
r = np.array([0.10, -0.20, 0.05])

ok("synthetic_mask", mc.synthetic_mask(data).sum() == 3)
ok("max_drawdown", close_to(mc.max_drawdown(r), -0.20))
ok("max_drawdown first-bar loss", close_to(mc.max_drawdown(np.array([-0.1, 0.05])), -0.1))
ok("_drawdown", close_to(mc._drawdown(np.array([-0.1, 0.05])), -0.1))
ok("_acc", close_to(mc._acc(r).total(), 1.1 * 0.8 * 1.05 - 1))
ok("losing_streak", mc.losing_streak(np.array([-1, -1, 0, -1, -1, -1, 1])) == 3)

m = mc.bar_metrics(r)
sd = r.std(ddof=1)
ok("bar total_return", close_to(m["total_return"], -0.076))
ok("bar cagr", close_to(m["cagr"], 0.924 ** (8760 / 3) - 1))
ok("bar volatility", close_to(m["volatility"], sd * np.sqrt(8760)))
ok("bar sharpe", close_to(m["sharpe"], r.mean() / sd * np.sqrt(8760)))
ok("bar profit_factor", close_to(m["profit_factor"], 0.15 / 0.20))

t = mc.trade_metrics(r)
ok("trade_metrics", close_to(t["win_rate"], 2 / 3) and close_to(t["expectancy"], r.mean())
   and t["max_losing_streak"] == 1)

pf = mc.run_oos(data, signal_fn, start, end)
rec = pf.trades.records
ok("run_oos: no trades before OOS", (rec["entry_idx"] >= 720).all() and len(rec) > 2)
cut = mc.run_oos(data, signal_fn, start, idx[850])
ok("run_oos: no look-ahead", np.allclose(cut.value(), pf.value().loc[:idx[850]]))

rb = mc.bar_returns(pf, start)
ok("bar_returns rebuild equity", len(rb) == 240 and
   close_to(10_000 * np.prod(1 + rb), pf.value().iloc[-1]))
rt, open_pnl = mc.trade_returns(pf)
ok("trade_returns rebuild equity",
   close_to(10_000 * np.prod(1 + rt) + open_pnl, pf.value().iloc[-1]))

b = mc.bootstrap(r, mc.trade_metrics, n_sims=200, block=1)
ok("bootstrap", len(b) == 200 and b["total_return"].nunique() > 1)
p = mc.permutation(r, mc.trade_metrics, n_sims=50)
ok("permutation", list(p.columns) == ["max_drawdown", "max_losing_streak"])
ok("summarize", "p97.5" in mc.summarize(t, b).columns)

# ---- log-return rebuild ----
new = mc.permute_market(data, start, np.random.default_rng(0))
real = ~data["is_synthetic"]


def shapes(d):
    """log(O,H,L,C / previous real close) for OOS bars, rows sorted."""
    x = d.loc[real, ["open", "high", "low", "close"]]
    s = np.log(x.div(x["close"].shift(1), axis=0)).loc[start:].to_numpy()
    return s[np.lexsort(s.T)]


ok("permute: same candles, new order", np.allclose(shapes(data), shapes(new)))
ok("permute: history unchanged", new.iloc[:720].equals(data.iloc[:720]))
ok("permute: same final price", close_to(new["close"].iloc[-1], data["close"].iloc[-1]))
ok("permute: synthetic bars flat",
   np.allclose(new.loc[idx[800:803], ["open", "high", "low", "close"]], new["close"].iloc[799]))

table, sims = mc.market_permutation_test(data, signal_fn, start, end, n_sims=10)
count = (sims["sharpe"] >= table.loc["sharpe", "observed"]).sum()
ok("market_permutation_test p-value", close_to(table.loc["sharpe", "p_value"], (1 + count) / 11))


def no_trades(d):
    return pd.DataFrame(False, index=d.index, columns=list(mc.EXEC))


table, _ = mc.market_permutation_test(data, no_trades, start, end, n_sims=3)
print(table)
ok("no trades: no Sharpe p-value", table.loc[["sharpe", "profit_factor"], "p_value"].isna().all())
ok("p_value", close_to(mc.p_value(pd.Series([0.0, 2.0, np.nan]), 1.0), 3 / 4))

res = mc.validate(data, signal_fn, [{"oos": data.loc[start:]}], n_sims=20,
                  n_market=5, blocks=(24, 72))
ok("validate", "market_permutation" in res and "bar_bootstrap_72" in res)
ok("plot_results", len(mc.plot_results(res).axes) == 4)