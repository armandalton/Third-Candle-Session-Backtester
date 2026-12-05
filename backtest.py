import os
import pandas as pd

from datetime import timedelta

from config import (
    SYMBOLS,
    TIMEFRAMES,
    DAYS_BACK,
    INITIAL_CAPITAL,
    RISK_PER_TRADE,
    LEVERAGE,
    STOP_LOSS_PCT,
    RISK_REWARD,
    FEE_RATE,
    SLIPPAGE_RATE,
    OUTPUT_DIR,
    CONSERVATIVE_SAME_CANDLE_EXIT,
    ALLOW_OVERLAPPING_TRADES,
)

from data import fetch_ohlcv
from strategy import generate_signals
from metrics import save_outputs


def apply_entry_slippage(raw_price, direction):
    if direction == "LONG":
        return raw_price * (1 + SLIPPAGE_RATE)

    return raw_price * (1 - SLIPPAGE_RATE)


def apply_exit_slippage(raw_price, direction):
    if direction == "LONG":
        return raw_price * (1 - SLIPPAGE_RATE)

    return raw_price * (1 + SLIPPAGE_RATE)


def simulate_trade(minute_data, signal, equity):
    """
    Simulate one trade.

    Position sizing aims to risk RISK_PER_TRADE
    of current equity if the stop is filled at its
    expected price, including fees and exit slippage.

    Leverage affects required margin, not PnL.
    """

    direction = signal["direction"]

    sign = 1 if direction == "LONG" else -1

    entry_time = signal["entry_time"]

    entry_idx = minute_data.index.searchsorted(
        entry_time
    )

    if entry_idx >= len(minute_data):
        return None

    entry_bar = minute_data.iloc[entry_idx]

    actual_entry_time = minute_data.index[entry_idx]

    raw_entry = float(
        entry_bar["open"]
    )

    entry_price = apply_entry_slippage(
        raw_entry,
        direction,
    )

    # Stop and target are based on actual entry fill.
    if direction == "LONG":

        stop_price = entry_price * (
            1 - STOP_LOSS_PCT
        )

        target_price = entry_price * (
            1 + STOP_LOSS_PCT * RISK_REWARD
        )

        expected_stop_fill = (
            stop_price * (1 - SLIPPAGE_RATE)
        )

    else:

        stop_price = entry_price * (
            1 + STOP_LOSS_PCT
        )

        target_price = entry_price * (
            1 - STOP_LOSS_PCT * RISK_REWARD
        )

        expected_stop_fill = (
            stop_price * (1 + SLIPPAGE_RATE)
        )

    # Risk budget based on current equity.
    risk_budget = equity * RISK_PER_TRADE

    # Expected loss per unit at stop:
    # price loss + entry fee + exit fee.
    loss_per_unit = (
        sign * (entry_price - expected_stop_fill)
        + FEE_RATE * (
            entry_price + expected_stop_fill
        )
    )

    if loss_per_unit <= 0:
        return None

    quantity = risk_budget / loss_per_unit

    position_notional = (
        quantity * entry_price
    )

    required_margin = (
        position_notional / LEVERAGE
    )

    # Reject positions that exceed account margin.
    if required_margin > equity:
        return None

    exit_price = None
    exit_time = None
    exit_reason = None

    # Scan forward from entry until SL or TP.
    for i in range(entry_idx, len(minute_data)):

        candle = minute_data.iloc[i]

        open_price = float(candle["open"])
        high = float(candle["high"])
        low = float(candle["low"])

        if direction == "LONG":

            # Gap below stop.
            if open_price <= stop_price:

                exit_price = open_price
                exit_reason = "SL"

            # Price opens above target.
            elif open_price >= target_price:

                exit_price = target_price
                exit_reason = "TP"

            else:

                hit_stop = low <= stop_price
                hit_target = high >= target_price

                if hit_stop and hit_target:

                    if CONSERVATIVE_SAME_CANDLE_EXIT:
                        exit_price = stop_price
                        exit_reason = "SL"
                    else:
                        exit_price = target_price
                        exit_reason = "TP"

                elif hit_stop:

                    exit_price = stop_price
                    exit_reason = "SL"

                elif hit_target:

                    exit_price = target_price
                    exit_reason = "TP"

        else:

            # Gap above stop.
            if open_price >= stop_price:

                exit_price = open_price
                exit_reason = "SL"

            # Price opens below target.
            elif open_price <= target_price:

                exit_price = target_price
                exit_reason = "TP"

            else:

                hit_stop = high >= stop_price
                hit_target = low <= target_price

                if hit_stop and hit_target:

                    if CONSERVATIVE_SAME_CANDLE_EXIT:
                        exit_price = stop_price
                        exit_reason = "SL"
                    else:
                        exit_price = target_price
                        exit_reason = "TP"

                elif hit_stop:

                    exit_price = stop_price
                    exit_reason = "SL"

                elif hit_target:

                    exit_price = target_price
                    exit_reason = "TP"

        if exit_reason is not None:

            exit_time = minute_data.index[i]

            exit_price = apply_exit_slippage(
                exit_price,
                direction,
            )

            break

    # Trade did not hit SL or TP before data ended.
    if exit_price is None:

        last_close = float(
            minute_data.iloc[-1]["close"]
        )

        mark_price = apply_exit_slippage(
            last_close,
            direction,
        )

        unrealized_gross = (
            sign
            * quantity
            * (mark_price - entry_price)
        )

        estimated_fees = (
            FEE_RATE
            * quantity
            * (entry_price + mark_price)
        )

        unrealized_net = (
            unrealized_gross - estimated_fees
        )

        return {

            "symbol": signal["symbol"],
            "timeframe": signal["timeframe"],
            "session": signal["session"],
            "direction": direction,

            "signal_candle": signal["signal_candle"],
            "signal_time": signal["signal_time"],

            "entry_time": actual_entry_time,
            "entry_price": entry_price,

            "stop_loss": stop_price,
            "take_profit": target_price,

            "exit_time": None,
            "exit_price": None,
            "exit_reason": None,

            "status": "OPEN",

            "equity_before": equity,
            "risk_budget": risk_budget,

            "quantity": quantity,
            "position_notional": position_notional,
            "margin_used": required_margin,

            "fees": None,
            "net_pnl_usdt": None,
            "net_pnl_pct": None,
            "net_r": None,

            "unrealized_pnl_usdt": unrealized_net,

            "unrealized_pnl_pct": (
                unrealized_net / equity * 100
                if equity > 0
                else 0.0
            ),
        }

    # Calculate realized PnL.
    gross_pnl = (
        sign
        * quantity
        * (exit_price - entry_price)
    )

    entry_fee = (
        quantity * entry_price * FEE_RATE
    )

    exit_fee = (
        quantity * exit_price * FEE_RATE
    )

    total_fees = (
        entry_fee + exit_fee
    )

    net_pnl = (
        gross_pnl - total_fees
    )

    net_return_pct = (
        net_pnl / equity * 100
        if equity > 0
        else 0.0
    )

    net_r = (
        net_pnl / risk_budget
        if risk_budget > 0
        else 0.0
    )

    status = (
        "WIN" if net_pnl > 0 else "LOSS"
    )

    return {

        "symbol": signal["symbol"],
        "timeframe": signal["timeframe"],
        "session": signal["session"],
        "direction": direction,

        "signal_candle": signal["signal_candle"],
        "signal_time": signal["signal_time"],

        "entry_time": actual_entry_time,
        "entry_price": entry_price,

        "stop_loss": stop_price,
        "take_profit": target_price,

        "exit_time": exit_time,
        "exit_price": exit_price,
        "exit_reason": exit_reason,

        "status": status,

        "equity_before": equity,
        "risk_budget": risk_budget,

        "quantity": quantity,
        "position_notional": position_notional,
        "margin_used": required_margin,

        "fees": total_fees,

        "net_pnl_usdt": net_pnl,
        "net_pnl_pct": net_return_pct,
        "net_r": net_r,

        "unrealized_pnl_usdt": None,
        "unrealized_pnl_pct": None,
    }


def simulate_signals(minute_data, signals):
    """
    Simulate signals for one symbol/timeframe.
    Each combination starts with its own account.
    """

    if signals.empty:
        return []

    signals = signals.sort_values(
        "entry_time"
    )

    results = []

    equity = INITIAL_CAPITAL

    last_exit_idx = -1

    for _, signal in signals.iterrows():

        entry_idx = minute_data.index.searchsorted(
            signal["entry_time"]
        )

        if entry_idx >= len(minute_data):
            continue

        if (
            not ALLOW_OVERLAPPING_TRADES
            and entry_idx <= last_exit_idx
        ):
            continue

        result = simulate_trade(
            minute_data,
            signal,
            equity,
        )

        if result is None:
            continue

        results.append(result)

        if result["status"] == "OPEN":

            # An open trade blocks later entries
            # in this symbol/timeframe test.
            break

        equity += result["net_pnl_usdt"]

        last_exit_idx = minute_data.index.get_loc(
            result["exit_time"]
        )

    return results


def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    end_time = pd.Timestamp.now(
        tz="UTC"
    ).floor("min")

    start_time = (
        end_time - timedelta(days=DAYS_BACK)
    )

    print("=" * 65)
    print("THIRD CANDLE SESSION BACKTESTER")
    print("=" * 65)

    print(f"Start: {start_time}")
    print(f"End: {end_time}")
    print(f"Capital per test: ${INITIAL_CAPITAL:.2f}")
    print(f"Risk per trade: {RISK_PER_TRADE * 100:.2f}%")
    print(f"Leverage: {LEVERAGE}x")
    print(f"Stop Loss: {STOP_LOSS_PCT * 100:.2f}%")
    print(
        f"Take Profit: "
        f"{STOP_LOSS_PCT * RISK_REWARD * 100:.2f}%"
    )
    print(f"Taker fee: {FEE_RATE * 100:.3f}% per side")
    print(f"Slippage: {SLIPPAGE_RATE * 100:.3f}% per side")

    print("=" * 65)

    all_trades = []

    for symbol in SYMBOLS:

        print(f"\nPROCESSING {symbol.upper()}")

        try:

            minute_data = fetch_ohlcv(
                symbol,
                start_time,
                end_time,
            )

        except Exception as exc:

            print(
                f"DATA ERROR: {symbol} | {exc}"
            )

            continue

        if minute_data.empty:
            print(f"No data for {symbol}")
            continue

        print(
            f"Loaded {len(minute_data)} "
            f"one-minute candles."
        )

        for timeframe in TIMEFRAMES:

            print(
                f"\nBacktesting {symbol} | {timeframe}"
            )

            try:

                signals = generate_signals(
                    minute_data,
                    symbol,
                    timeframe,
                    start_time,
                    end_time,
                )

                if signals.empty:

                    print("No signals found.")
                    continue

                trades = simulate_signals(
                    minute_data,
                    signals,
                )

                all_trades.extend(trades)

                print(
                    f"Signals: {len(signals)} | "
                    f"Executed: {len(trades)}"
                )

            except Exception as exc:

                print(
                    f"BACKTEST ERROR: "
                    f"{symbol} {timeframe} | {exc}"
                )

                continue

    trades_df = pd.DataFrame(
        all_trades
    )

    if not trades_df.empty:

        trades_df = trades_df.sort_values(
            [
                "symbol",
                "timeframe",
                "entry_time",
            ]
        )

    save_outputs(
        trades_df
    )

    print("\nBACKTEST FINISHED")
    print(
        f"Total executed trades: {len(trades_df)}"
    )
    print(
        f"Results directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()