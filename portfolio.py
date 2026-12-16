import numpy as np
import pandas as pd
from metrics import sharpe_ratio, sortino_ratio, max_drawdown, drawdown
from costs import commission_cost, slippage_cost
from executions import (
    open_long,
    check_exit,
    close_long,
    calculate_unrealized_pnl
)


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
            # if (((close - entry_price) * quantity) * 100) / cash <= -1:
            #     print("CLOSE TRADE")
            # if 
            # open_long(cash, equity, entry_price, risk_pct=0.01, reward_risk=2, fee_rate=0.001, slippage_rate=0.001)

            entry_price = price
            action = "BUY"
            

        # EXIT

        # elif 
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


def run_backtest2RR(
    df,
    initial_equity=10000,
    risk_pct=0.01,
    reward_risk=2,
    fee_rate=0.001,
    slippage_rate=0.001
):

    cash = initial_equity
    position = None

    history = []
    trades = []

    signals = df["signal"].fillna(0)

    for i in range(len(df)):

        # Current candle prices
        open_price = float(df["open"].iloc[i])
        high = float(df["high"].iloc[i])
        low = float(df["low"].iloc[i])
        close = float(df["close"].iloc[i])

        action = None

        # Use the previous candle's signal
        if i > 0:

            signal = signals.iloc[i - 1]

            previous_signal = (
                signals.iloc[i - 2] if i >= 2 else 0
            )

            # Require a fresh transition from 0 to 1
            entry_signal = (
                signal == 1 and previous_signal != 1
            )

            # --------------------------------
            # 1. CLOSE EXISTING POSITION
            # --------------------------------

            if position is not None:

                # Strategy says to exit
                if signal == 0:
                    exit_price = open_price
                    reason = "STRATEGY_EXIT"

                else:
                    # Check stop loss and take profit
                    exit_price, reason = check_exit(
                        open_price,
                        high,
                        low,
                        position
                    )

                if reason is not None:

                    cash, trade = close_long(
                        cash=cash,
                        position=position,
                        exit_price=exit_price,
                        reason=reason,
                        fee_rate=fee_rate,
                        slippage_rate=slippage_rate
                    )

                    trades.append(trade)

                    position = None
                    action = "SELL"

            # --------------------------------
            # 2. OPEN NEW POSITION
            # --------------------------------

            elif entry_signal:

                equity = cash

                cash, position = open_long(
                    cash=cash,
                    equity=equity,
                    entry_price=open_price,
                    risk_pct=risk_pct,
                    reward_risk=reward_risk,
                    fee_rate=fee_rate,
                    slippage_rate=slippage_rate
                )

                action = "BUY"

                # Check whether SL or TP was
                # reached during the entry candle
                exit_price, reason = check_exit(
                    open_price,
                    high,
                    low,
                    position
                )

                if reason is not None:

                    cash, trade = close_long(
                        cash=cash,
                        position=position,
                        exit_price=exit_price,
                        reason=reason,
                        fee_rate=fee_rate,
                        slippage_rate=slippage_rate
                    )

                    trades.append(trade)

                    position = None
                    action = "BUY_AND_SELL"

        # --------------------------------
        # 3. CALCULATE PORTFOLIO EQUITY
        # --------------------------------

        quantity = (
            position["quantity"] if position else 0
        )

        market_value = quantity * close

        equity = cash + market_value

        # --------------------------------
        # 4. CALCULATE UNREALIZED P&L
        # --------------------------------

        if position is not None:

            unrealized_pnl = calculate_unrealized_pnl(
                position,
                close,
                fee_rate,
                slippage_rate
            )

        else:
            unrealized_pnl = 0

        # --------------------------------
        # 5. SAVE CANDLE HISTORY
        # --------------------------------

        history.append({
            "action": action,
            "cash": cash,
            "quantity": quantity,
            "market_value": market_value,
            "equity": equity,
            "unrealized_pnl": unrealized_pnl,
            "entry_price": (
                position["entry_price"] if position else None
            ),
            "stop_price": (
                position["stop_price"] if position else None
            ),
            "target_price": (
                position["target_price"] if position else None
            )
        })

    portfolio = pd.DataFrame(history, index=df.index)
    trade_history = pd.DataFrame(trades)

    return portfolio, trade_history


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
    
    