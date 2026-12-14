
import numpy as np

def drawdown(equity):
    running_peak = equity.cummax()
    return equity / running_peak - 1


def max_drawdown(equity):
    return drawdown(equity).min()


def sharpe_ratio(returns, risk_free_rate=0, periods=1):

    annual_periods = 365 * periods

    rf_period = (1 + risk_free_rate)**(1 / annual_periods) - 1

    excess_returns = returns - rf_period

    return (
        excess_returns.mean() / excess_returns.std()
    ) * np.sqrt(annual_periods)


def sortino_ratio(returns, mar=0, periods=1):

    annual_periods = 365 * periods

    mar_period = (1 + mar)**(1 / annual_periods) - 1

    excess_returns = returns - mar_period

    downside = np.minimum(excess_returns, 0)

    downside_deviation = np.sqrt(np.mean(downside**2))

    if downside_deviation == 0:
        return np.nan

    return (
        excess_returns.mean() / downside_deviation
    ) * np.sqrt(annual_periods)


def profit_factor(trades):

    gross_profit = trades[trades > 0].sum()
    gross_loss = abs(trades[trades < 0].sum())

    if gross_loss == 0:
        return np.inf if gross_profit > 0 else np.nan

    return gross_profit / gross_loss
