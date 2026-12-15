import numpy as np
import pandas as pd
from metrics import sharpe_ratio, sortino_ratio, max_drawdown, drawdown
from costs import commission_cost, slippage_cost

def calculate_position_size(
    equity,
    price,
    allocation=0.01,
    direction=1
):
    investment = equity * allocation
    quantity = investment / price
    return quantity * direction

def run_backtest(
    df,
    initial_equity=10000,
    allocation=0.01,
    fee_rate=0.001,
    slippage_rate=0.001
):
    cash = initial_equity
    quantity = 0.0
    entry_price = 0.0
    total_trading_cost = 0.0

    history = []

    signals = df["signal"].fillna(0)

    for i in range(len(df)):

        price = float(df["open"].iloc[i])
        close = float(df["close"].iloc[i])

        # Execute previous candle's signal
        signal = signals.iloc[i - 1] if i > 0 else 0

        equity_before = cash + quantity * price

        turnover = 0.0
        commission = 0.0
        slippage = 0.0
        trading_cost = 0.0
        action = None

        # ENTRY
        if signal == 1 and quantity == 0:

            quantity = calculate_position_size(
                equity=equity_before,
                price=price,
                allocation=allocation
            )

            max_quantity = cash / (
                price * (1 + fee_rate + slippage_rate)
            )

            quantity = min(quantity, max_quantity)

            turnover = quantity * price

            commission = commission_cost(
                turnover, rate=fee_rate
            )

            slippage = slippage_cost(
                turnover, rate=slippage_rate
            )

            trading_cost = commission + slippage

            cash -= turnover + trading_cost

            entry_price = price
            action = "BUY"

        # EXIT
        elif signal == 0 and quantity > 0:

            turnover = quantity * price

            commission = commission_cost(
                turnover, rate=fee_rate
            )

            slippage = slippage_cost(
                turnover, rate=slippage_rate
            )

            trading_cost = commission + slippage

            cash += turnover - trading_cost

            quantity = 0.0
            entry_price = 0.0

            action = "SELL"

        total_trading_cost += trading_cost

        # Mark portfolio to market
        market_value = quantity * close
        equity = cash + market_value

        history.append({
            "action": action,
            "cash": cash,
            "quantity": quantity,
            "turnover": turnover,
            "market_value": market_value,
            "equity_before": equity_before,
            "equity": equity,
            "commission": commission,
            "slippage": slippage,
            "trading_cost": trading_cost,
            "total_trading_cost": total_trading_cost,
            "unrealized_pnl": (
                (close - entry_price) * quantity
                if quantity > 0 else 0
            )
        })

    return pd.DataFrame(history, index=df.index)


def performance_stats(returns):

    returns = pd.Series(
        returns
    ).dropna()

    equity = (
        1 + returns
    ).cumprod()

    equity = pd.concat([
        pd.Series([1.0]),
        equity.reset_index(drop=True)
    ], ignore_index=True)

    total_return = (
        equity.iloc[-1] - 1
    )

    sharpe = sharpe_ratio(returns, risk_free_rate=0, periods=24)

    sortino = sortino_ratio(returns, mar=0, periods=24)

    maxdrawdown = max_drawdown(equity)

    return {
        "Total Return":
            total_return,

        "Sharpe Ratio":
            sharpe,

        "Maximum Drawdown":
            maxdrawdown,

        "Sortino Ratio": sortino
    }

    # performance = pd.DataFrame({

    #     "ML Alpha Gross":
    #         performance_stats(
    #             df["gross_return"]
    #         ),

    #     "ML Alpha Net":
    #         performance_stats(
    #             df["net_return"]
    #         ),

    #     "Buy & Hold":
    #         performance_stats(
    #             df["returns"]
    #         )

    # }).T
    
    