import pandas as pd

def portfolio_accounting(ctx, pf, data):
    INITIAL_CASH = ctx.initial_cash

    accounting = pd.DataFrame({
        "cash_balance": pf.cash(),
        "units_held": pf.assets(),
        "asset_value_held": pf.asset_value(),
        "portfolio_equity": pf.value(),
    }, index=data.index)

    exit_trades = pf.exit_trades.records_readable.copy()

    if not exit_trades.empty:

        exit_trades["Exit Timestamp"] = pd.to_datetime(
            exit_trades["Exit Timestamp"],
            utc=True
        )

        realized_events = (
            exit_trades.groupby("Exit Timestamp")["PnL"]
            .sum()
            .reindex(data.index)
            .fillna(0.0)
        )

    else:
        realized_events = pd.Series(
            0.0, index=data.index
        )

    accounting["realized_pnl"] = (
        realized_events.cumsum()
    )

    # No deposits, withdrawals, dividends or financing
    # adjustments in this initial spot implementation.
    accounting["total_net_pnl"] = (
        accounting["portfolio_equity"] - INITIAL_CASH
    )

    accounting["unrealized_pnl"] = (
        accounting["total_net_pnl"]
        - accounting["realized_pnl"])

    return accounting