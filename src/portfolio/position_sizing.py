from dataclasses import dataclass

import numpy as np
import pandas as pd
import vectorbt as vbt
from src.config import TIMEFRAME, BARS_PER_DAY, BARS_PER_YEAR, ATR_WINDOW, VOL_EXPOSURE_WINDOW_DAYS

@dataclass
class Context:
    """Everything the allocation functions need, in one object."""
    data: pd.DataFrame          # columns: open, high, low, close (+ is_synthetic optional)
    entries: pd.Series          # long entries, already shifted to execution bar
    exits: pd.Series
    short_entries: pd.Series
    short_exits: pd.Series
    initial_cash: float = 10_000
    fees: float = 0.001
    slippage: float = 0.0005
    fixed_fees: float = 0.0
    freq: str = TIMEFRAME

    @property
    def close(self):
        return self.data["close"]

    @property
    def open(self):
        return self.data["open"]

    @property
    def synthetic(self):
        if "is_synthetic" in self.data.columns:
            return self.data["is_synthetic"].fillna(False).astype(bool)
        return pd.Series(False, index=self.data.index)

    @property
    def signals(self):
        return self.entries, self.exits, self.short_entries, self.short_exits

    def validate_signals(self):
        signals = {
            "entries": self.entries,
            "exits": self.exits,
            "short_entries": self.short_entries,
            "short_exits": self.short_exits,
        }

        for name, signal in signals.items():

            if not signal.index.equals(self.data.index):
                raise ValueError(
                    f"{name} index does not match data index"
                )

            signal = signal.fillna(False).astype(bool)

            if (signal & self.synthetic).any():
                raise ValueError(
                    f"{name} contains execution signals "
                    "on synthetic candles"
                )

def _comparison(pfs):
    return pd.DataFrame({
        name: {
            "Total Return": pf.total_return(),
            "Sharpe": pf.sharpe_ratio(),
            "Max Drawdown": pf.max_drawdown(),
            "Total Trades": pf.trades.count(),
        }
        for name, pf in pfs.items()
    }).T


def compute_metrics(ctx, size, size_type, entries, exits, short_entries, short_exits,
                    stop_pct=None, **kwargs):
    ctx.validate_signals()
    
    if size_type == "percent":
        size = size * ctx.initial_cash      # 0.2 -> 20% of starting capital
        size_type = "value"

    mk = lambda m: {} if stop_pct is None else {"sl_stop": stop_pct.where(m)}
    base = dict(close=ctx.close, size=size, size_type=size_type, price=ctx.open, init_cash=ctx.initial_cash, fees=ctx.fees, fixed_fees=ctx.fixed_fees, slippage=ctx.slippage, freq=ctx.freq)

    pf_long = vbt.Portfolio.from_signals(
        entries=entries, exits=exits, direction="longonly",
        **base, **kwargs, **mk(entries))

    pf_short = vbt.Portfolio.from_signals(
        entries=short_entries, exits=short_exits, direction="shortonly",
        **base, **kwargs, **mk(short_entries))

    pf_combined = vbt.Portfolio.from_signals(
        entries=entries, exits=exits,
        short_entries=short_entries, short_exits=short_exits,
        **base, **kwargs, **mk(entries | short_entries))

    pfs = {"long": pf_long, "short": pf_short, "combined": pf_combined}
    pfs["comparison"] = _comparison(pfs)
    return pfs


def build_target(long_entries, long_exits, short_entries, short_exits, pct):
    t = pd.Series(np.nan, index=long_entries.index, dtype=float)
    t.loc[long_exits | short_exits] = 0.0   # exits first
    t.loc[long_entries] = pct               # entries last, so they win on flip bars
    t.loc[short_entries] = -pct
    return t


def equity_allocation(ctx, allocation_size):
    alloc = pd.Series(allocation_size, index=ctx.close.index, dtype=float)
    valid = alloc.notna() & (alloc > 0)
    none = pd.Series(False, index=ctx.close.index)

    le, lx = ctx.entries & valid, ctx.exits
    se, sx = ctx.short_entries & valid, ctx.short_exits

    target_long = build_target(le, lx, none, none, alloc)
    target_short = build_target(none, none, se, sx, alloc).abs()   # shortonly wants positive
    target_both = build_target(le, lx, se, sx, alloc)

    def run(target, direction=None):
        kw = {} if direction is None else {"direction": direction}
        return vbt.Portfolio.from_orders(
            close=ctx.close, size=target, size_type="targetpercent",
            price=ctx.open, val_price=-np.inf,
            init_cash=ctx.initial_cash, fees=ctx.fees, fixed_fees=ctx.fixed_fees, slippage=ctx.slippage,
            freq=ctx.freq, **kw)

    pfs = {"long": run(target_long, "longonly"),
           "short": run(target_short, "shortonly"),
           "combined": run(target_both)}
    pfs["comparison"] = _comparison(pfs)
    return pfs


def vol_exposure(
    ctx,
    target_vol=0.30,
    max_leverage=1.0,
    window_days=VOL_EXPOSURE_WINDOW_DAYS
):
    real = ctx.data.loc[~ctx.synthetic]
    returns = real["close"].pct_change()
    # Accept only consecutive hourly observations
    contiguous = (
        real.index.to_series().diff()
        .eq(pd.Timedelta(ctx.freq))
    )
    returns = returns.where(contiguous)
    window = int(round(BARS_PER_DAY * window_days))
    vol = (
        returns
        .rolling(window=window, min_periods=window)
        .std(ddof=0)
        .shift(1)
        * np.sqrt(BARS_PER_YEAR)
    )
    exposure = (
        target_vol / vol
    ).clip(upper=max_leverage)
    return exposure.reindex(ctx.data.index).ffill()


def atr_sizes(ctx, risk=0.01, mult=3.0, cap=0.70, window=ATR_WINDOW):
    real = ctx.data.loc[~ctx.synthetic]
    atr = vbt.ATR.run(real["high"], real["low"], real["close"], window=window).atr
    atr = atr.shift(1).reindex(ctx.data.index).ffill()
    stop_pct = mult * atr / ctx.open
    stop_pct = stop_pct.where(stop_pct > 0)
    allocation = (risk / stop_pct).clip(upper=cap)           # fraction of equity
    size = allocation * ctx.initial_cash / ctx.open          # units, fixed-dollar version
    return size, allocation, stop_pct


def run_allocation(ctx, method, **p):
    """method: fixed_amount | fixed_value | fixed_initial_equity_pct | equity_percent |
               vol_target | atr_risk | atr_equity"""
    if method == "fixed_amount":
        return compute_metrics(ctx, p["amount"], "amount", *ctx.signals)
    if method == "fixed_value":
        return compute_metrics(ctx, p["value"], "value", *ctx.signals)
    if method == "fixed_initial_equity_pct":
        return compute_metrics(ctx, p["pct"], "percent", *ctx.signals)
    if method == "equity_percent":
        return equity_allocation(ctx, p["pct"])
    if method == "vol_target":
        return equity_allocation(ctx, vol_exposure(ctx, **p))
    if method == "atr_equity":
        return equity_allocation(ctx, atr_sizes(ctx, **p)[1])
    if method == "atr_risk":
        size, _, stop_pct = atr_sizes(ctx, **p)
        ok = size.gt(0)
        return compute_metrics(
            ctx, size.fillna(0), "amount",
            ctx.entries & ok, ctx.exits, ctx.short_entries & ok, ctx.short_exits,
            stop_pct=stop_pct, open=ctx.open, high=ctx.data["high"], low=ctx.data["low"],
            sl_trail=False, stop_entry_price="price", stop_exit_price="stopmarket")
    raise ValueError(f"unknown method: {method}")