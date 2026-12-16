def open_long(
    cash,
    equity,
    entry_price,
    risk_pct=0.01,
    reward_risk=2,
    fee_rate=0.001,
    slippage_rate=0.001
):
    cost_rate = fee_rate + slippage_rate

    # Use all available cash
    quantity = cash / (entry_price * (1 + cost_rate))

    # Risk amount: 1% of portfolio
    risk_amount = equity * risk_pct

    # Calculate SL and TP, including estimated entry and exit costs
    stop_price = (
        entry_price * (1 + cost_rate) - risk_amount / quantity
    ) / (1 - cost_rate)

    target_price = (
        entry_price * (1 + cost_rate)
        + reward_risk * risk_amount / quantity
    ) / (1 - cost_rate)

    # Execute simulated BUY
    entry_value = quantity * entry_price
    entry_cost = entry_value * cost_rate

    cash -= entry_value + entry_cost

    position = {
        "entry_price": entry_price,
        "quantity": quantity,
        "entry_value": entry_value,
        "entry_cost": entry_cost,
        "risk_amount": risk_amount,
        "stop_price": stop_price,
        "target_price": target_price
    }

    return cash, position


def check_exit(open_price, high, low, position):

    stop = position["stop_price"]
    target = position["target_price"]

    # Price gaps through stop
    if open_price <= stop:
        return open_price, "STOP_LOSS"

    # Price gaps above target
    if open_price >= target:
        return open_price, "TAKE_PROFIT"

    # If both are touched, assume stop was hit first
    if low <= stop and high >= target:
        return stop, "STOP_LOSS"

    if low <= stop:
        return stop, "STOP_LOSS"

    if high >= target:
        return target, "TAKE_PROFIT"

    return None, None


def close_long(
    cash,
    position,
    exit_price,
    reason,
    fee_rate=0.001,
    slippage_rate=0.001
):
    cost_rate = fee_rate + slippage_rate

    quantity = position["quantity"]

    # Execute simulated SELL
    exit_value = quantity * exit_price
    exit_cost = exit_value * cost_rate

    cash += exit_value - exit_cost

    # Calculate trade P&L
    gross_pnl = (
        exit_price - position["entry_price"]
    ) * quantity

    total_cost = position["entry_cost"] + exit_cost

    net_pnl = gross_pnl - total_cost

    trade = {
        "entry_price": position["entry_price"],
        "exit_price": exit_price,
        "quantity": quantity,
        "reason": reason,
        "gross_pnl": gross_pnl,
        "entry_cost": position["entry_cost"],
        "exit_cost": exit_cost,
        "total_cost": total_cost,
        "net_pnl": net_pnl
    }

    return cash, trade

def close_long(
    cash,
    position,
    exit_price,
    reason,
    fee_rate=0.001,
    slippage_rate=0.001
):
    cost_rate = fee_rate + slippage_rate

    quantity = position["quantity"]

    # Execute simulated SELL
    exit_value = quantity * exit_price
    exit_cost = exit_value * cost_rate

    cash += exit_value - exit_cost

    # Calculate trade P&L
    gross_pnl = (
        exit_price - position["entry_price"]
    ) * quantity

    total_cost = position["entry_cost"] + exit_cost

    net_pnl = gross_pnl - total_cost

    trade = {
        "entry_price": position["entry_price"],
        "exit_price": exit_price,
        "quantity": quantity,
        "reason": reason,
        "gross_pnl": gross_pnl,
        "entry_cost": position["entry_cost"],
        "exit_cost": exit_cost,
        "total_cost": total_cost,
        "net_pnl": net_pnl
    }

    return cash, trade


def calculate_unrealized_pnl(
    position,
    close_price,
    fee_rate=0.001,
    slippage_rate=0.001
):
    quantity = position["quantity"]

    gross_pnl = (
        close_price - position["entry_price"]
    ) * quantity

    estimated_exit_cost = (
        quantity * close_price * (fee_rate + slippage_rate)
    )

    net_pnl = (
        gross_pnl
        - position["entry_cost"]
        - estimated_exit_cost
    )

    return net_pnl