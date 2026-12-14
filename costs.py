import numpy as np
import pandas as pd

def commission_cost(turnover, rate=0.001):
    return turnover * rate


def slippage_cost(turnover, rate=0.001):
    return turnover * rate

# def market_impact_cost(coefficient=0.5, data):
#     temp = data.copy()

#     temp['volatility'] = temp['returns'].rolling(20).std()
#     temp['dollar_volume'] = temp['close'] * temp['volume']

#     temp['average_daily_volume'] = temp['dollar_volume'].rolling(20).mean().shift(1)
#     temp["trade_value"] = (temp["turnover"] * temp["equity_before_trade"])

#     temp["impact_rate"] = (coefficient * temp["volatility"] * np.sqrt(temp["trade_value"] / temp["average_daily_volume"]))
    
#     return (temp["turnover"] * temp["impact_rate"])

