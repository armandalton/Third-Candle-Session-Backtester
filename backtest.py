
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

from data import (
    fetch_ohlcv,
    create_session,
    request_page,
    parse_rows,
    to_milliseconds,
)

from strategy import generate_signals
from metrics import save_outputs
from validation import validate_ohlcv, DataValidationError


def utc_timestamp(value):
    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")

    return timestamp.tz_convert("UTC")


def determine_common_end_time():
    """
    Query XT for the latest available CLOSED 1m candle
    for every symbol.

    The oldest latest candle among all symbols becomes
    the common endpoint for the complete backtest.

    end_time is exclusive, so one minute is added.
    """

    print("\n" + "=" * 70)
    print("DETECTING COMMON XT DATA ENDPOINT")
    print("=" * 70)

    now = pd.Timestamp.now(tz="UTC")
    current_minute = now.floor("min")

    # Probe the most recent 24 hours.
    # 1440 candles fit within XT's 1500-candle limit.
    probe_start = now - pd.Timedelta(hours=24)

    probe_start_ms = to_milliseconds(probe_start)
    probe_end_ms = to_milliseconds(now)

    latest_by_symbol = {}

    session = create_session()

    try:

        for symbol in SYMBOLS:

            print(f"\n[ENDPOINT CHECK] {symbol.upper()}")

            rows = request_page(
                session,
                symbol,
                probe_start_ms,
                probe_end_ms,
            )

            if not rows:

                raise DataValidationError(
                    f"{symbol}: XT returned no candles "
                    f"during endpoint detection."
                )

            df = parse_rows(rows)

            if df.empty:

                raise DataValidationError(
                    f"{symbol}: no valid candles found "
                    f"during endpoint detection."
                )

            # Ignore the currently forming minute.
            closed_candles = df[
                df.index < current_minute
            ]

            if closed_candles.empty:

                raise DataValidationError(
                    f"{symbol}: no closed candle found "
                    f"during endpoint detection."
                )

            latest_candle = closed_candles.index.max()

            latest_by_symbol[symbol] = latest_candle

            lag_minutes = (
                current_minute - latest_candle
            ).total_seconds() / 60

            print(
                f"[LATEST CLOSED] {symbol.upper()} | "
                f"{latest_candle} | "
                f"lag={lag_minutes:.0f} minutes"
            )

    finally:
        session.close()

    if len(latest_by_symbol) != len(SYMBOLS):

        raise DataValidationError(
            "Could not determine the latest candle "
            "for every configured symbol."
        )

    common_latest_candle = min(
        latest_by_symbol.values()
    )

    end_time = (
        common_latest_candle
        + pd.Timedelta(minutes=1)
    )

    print("\n" + "-" * 70)

    for symbol, latest in latest_by_symbol.items():

        status = (
            "COMMON ENDPOINT"
            if latest == common_latest_candle
            else "AVAILABLE"
        )

        print(
            f"{symbol.upper():12s} "
            f"{latest} | {status}"
        )

    print("-" * 70)

    print(
        f"Common latest closed candle: "
        f"{common_latest_candle}"
    )

    print(
        f"Selected exclusive end_time: {end_time}"
    )

    print("=" * 70)

    return end_time


def entry_fill(raw_price, direction):

    if direction == "LONG":
        return raw_price * (1 + SLIPPAGE_RATE)

    return raw_price * (1 - SLIPPAGE_RATE)


def exit_fill(raw_price, direction):

    if direction == "LONG":
        return raw_price * (1 - SLIPPAGE_RATE)

    return raw_price * (1 + SLIPPAGE_RATE)


def simulate_trade(minute_data, signal, equity):

    direction = signal["direction"]
    sign = 1 if direction == "LONG" else -1

    entry_time = utc_timestamp(signal["entry_time"])

    entry_idx = minute_data.index.searchsorted(entry_time)

    if entry_idx >= len(minute_data):
        return None

    entry_bar = minute_data.iloc[entry_idx]
    actual_entry_time = minute_data.index[entry_idx]

    raw_entry = float(entry_bar["open"])
    entry_price = entry_fill(raw_entry, direction)

    if direction == "LONG":

        stop_price = entry_price * (1 - STOP_LOSS_PCT)

        target_price = entry_price * (
            1 + STOP_LOSS_PCT * RISK_REWARD
        )

        expected_stop_fill = stop_price * (
            1 - SLIPPAGE_RATE
        )

    else:

        stop_price = entry_price * (1 + STOP_LOSS_PCT)

        target_price = entry_price * (
            1 - STOP_LOSS_PCT * RISK_REWARD
        )

        expected_stop_fill = stop_price * (
            1 + SLIPPAGE_RATE
        )

    risk_budget = equity * RISK_PER_TRADE

    loss_per_unit = (
        sign * (entry_price - expected_stop_fill)
        + FEE_RATE * (entry_price + expected_stop_fill)
    )

    if loss_per_unit <= 0:
        return None

    quantity = risk_budget / loss_per_unit

    notional = quantity * entry_price

    required_margin = notional / LEVERAGE

    if required_margin > equity:
        return None

    exit_price = None
    exit_time = None
    exit_reason = None

    for i in range(entry_idx, len(minute_data)):

        candle = minute_data.iloc[i]

        open_price = float(candle["open"])
        high = float(candle["high"])
        low = float(candle["low"])

        if direction == "LONG":

            if open_price <= stop_price:

                exit_price = open_price
                exit_reason = "SL"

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

            if open_price >= stop_price:

                exit_price = open_price
                exit_reason = "SL"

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

            exit_price = exit_fill(
                exit_price,
                direction,
            )

            break

    if exit_price is None:

        last_close = float(
            minute_data.iloc[-1]["close"]
        )

        mark_price = exit_fill(
            last_close,
            direction,
        )

        unrealized_gross = (
            sign * quantity * (mark_price - entry_price)
        )

        estimated_fees = (
            FEE_RATE * quantity * (entry_price + mark_price)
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
            "position_notional": notional,
            "margin_used": required_margin,
            "fees": None,
            "net_pnl_usdt": None,
            "net_pnl_pct": None,
            "net_r": None,
            "unrealized_pnl_usdt": unrealized_net,
            "unrealized_pnl_pct": (
                unrealized_net / equity * 100
                if equity > 0 else 0
            ),
        }

    gross_pnl = (
        sign * quantity * (exit_price - entry_price)
    )

    entry_fee = quantity * entry_price * FEE_RATE
    exit_fee = quantity * exit_price * FEE_RATE

    total_fees = entry_fee + exit_fee

    net_pnl = gross_pnl - total_fees

    net_pnl_pct = (
        net_pnl / equity * 100
        if equity > 0 else 0
    )

    net_r = (
        net_pnl / risk_budget
        if risk_budget > 0 else 0
    )

    status = "WIN" if net_pnl > 0 else "LOSS"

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
        "position_notional": notional,
        "margin_used": required_margin,
        "fees": total_fees,
        "net_pnl_usdt": net_pnl,
        "net_pnl_pct": net_pnl_pct,
        "net_r": net_r,
        "unrealized_pnl_usdt": None,
        "unrealized_pnl_pct": None,
    }


def simulate_signals(minute_data, signals):

    if signals.empty:
        return []

    signals = signals.sort_values("entry_time")

    results = []

    equity = INITIAL_CAPITAL

    last_exit_idx = -1

    for _, signal in signals.iterrows():

        entry_time = utc_timestamp(signal["entry_time"])

        entry_idx = minute_data.index.searchsorted(entry_time)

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
            break

        equity += result["net_pnl_usdt"]

        last_exit_idx = minute_data.index.get_loc(
            result["exit_time"]
        )

    return results


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Determine the common endpoint from XT itself.
    end_time = determine_common_end_time()

    # Keep exactly 90 days of 1m candles.
    start_time = (
        end_time - timedelta(days=DAYS_BACK)
    ).floor("min")

    print("\n" + "=" * 70)
    print("THIRD CANDLE SESSION BACKTESTER")
    print("=" * 70)

    print(f"Start UTC: {start_time}")
    print(f"End UTC (exclusive): {end_time}")

    print(
        f"Expected 1m candles per symbol: "
        f"{DAYS_BACK * 1440}"
    )

    print(f"Capital per test: ${INITIAL_CAPITAL:.2f}")
    print(f"Risk per trade: {RISK_PER_TRADE * 100:.2f}%")
    print(f"Leverage: {LEVERAGE}x")
    print(f"Stop loss: {STOP_LOSS_PCT * 100:.2f}%")

    print(
        f"Take profit: "
        f"{STOP_LOSS_PCT * RISK_REWARD * 100:.2f}%"
    )

    print(f"Taker fee per side: {FEE_RATE * 100:.3f}%")
    print(f"Slippage per side: {SLIPPAGE_RATE * 100:.3f}%")

    print("=" * 70)

    all_trades = []
    all_signals = []
    quality_rows = []

    datasets = {}

    # Download and validate every symbol first.
    for symbol in SYMBOLS:

        print(f"\n[DATA] {symbol.upper()}")

        df = fetch_ohlcv(
            symbol,
            start_time,
            end_time,
        )

        quality = validate_ohlcv(
            df,
            symbol,
            start_time,
            end_time,
        )

        quality_rows.append(quality)

        datasets[symbol] = df

        print(
            f"[DATA PASS] {symbol} | "
            f"{quality['actual_candles']} candles"
        )

    if len(datasets) != len(SYMBOLS):

        raise RuntimeError(
            "Not all symbols passed data validation. "
            "Backtest cancelled."
        )

    print("\nALL SYMBOLS PASSED DATA VALIDATION.")
    print("Starting strategy simulation.")

    for symbol in SYMBOLS:

        minute_data = datasets[symbol]

        for timeframe in TIMEFRAMES:

            print(
                f"\n[BACKTEST] "
                f"{symbol.upper()} | {timeframe}"
            )

            signals = generate_signals(
                minute_data,
                symbol,
                timeframe,
                start_time,
                end_time,
            )

            if not signals.empty:

                all_signals.extend(
                    signals.to_dict("records")
                )

            trades = simulate_signals(
                minute_data,
                signals,
            )

            all_trades.extend(trades)

            print(
                f"Signals: {len(signals)} | "
                f"Executed: {len(trades)}"
            )

    trades_df = pd.DataFrame(all_trades)

    signals_df = pd.DataFrame(all_signals)

    quality_df = pd.DataFrame(quality_rows)

    save_outputs(
        trades_df,
        signals_df,
        quality_df,
        start_time,
        end_time,
    )

    print("\n" + "=" * 70)
    print("BACKTEST FINISHED")
    print("=" * 70)

    print(f"Validated symbols: {len(datasets)}")

    print(f"Total signals: {len(signals_df)}")

    print(f"Executed trades: {len(trades_df)}")

    if not trades_df.empty:

        print(
            "Closed trades: "
            f"{trades_df['status'].isin(['WIN', 'LOSS']).sum()}"
        )

        print(
            "Open trades: "
            f"{(trades_df['status'] == 'OPEN').sum()}"
        )

    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
