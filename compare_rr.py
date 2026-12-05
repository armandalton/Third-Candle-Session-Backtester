
import os
import pandas as pd

import backtest
import metrics

from config import (
    SYMBOLS,
    DAYS_BACK,
    INITIAL_CAPITAL,
    OUTPUT_DIR,
    SESSIONS,
)

from data import fetch_ohlcv
from strategy import generate_signals
from validation import validate_ohlcv


TIMEFRAME = "5m"
TIMEFRAME_MINUTES = 5

RISK_REWARD_VALUES = [2.0, 3.0]

EXCLUDED_WEEKDAY_UTC = 6  # Sunday


def filter_signals(signals):

    if signals.empty:
        return signals

    result = signals.copy()

    # SHORT only
    result = result[
        result["direction"] == "SHORT"
    ].copy()

    # Keep weekday convention consistent with
    # the previous analysis: entry_time in UTC.
    entry_times = pd.to_datetime(
        result["entry_time"],
        utc=True,
    )

    result = result[
        entry_times.dt.dayofweek != EXCLUDED_WEEKDAY_UTC
    ].copy()

    return result.sort_values(
        "entry_time"
    ).reset_index(drop=True)


def calculate_drawdown(trades):

    if trades.empty:
        return 0.0

    closed = trades[
        trades["status"].isin(["WIN", "LOSS"])
    ].sort_values("exit_time")

    if closed.empty:
        return 0.0

    equity = [INITIAL_CAPITAL]

    running = INITIAL_CAPITAL

    for pnl in closed["net_pnl_usdt"].astype(float):

        running += pnl
        equity.append(running)

    series = pd.Series(equity, dtype=float)

    peaks = series.cummax()

    drawdown = (
        (series - peaks)
        / peaks.replace(0, float("nan"))
    ) * 100

    return abs(float(drawdown.min()))


def calculate_stats(trades):

    if trades.empty:

        return {
            "total_trades": 0,
            "closed_trades": 0,
            "open_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "net_pnl_usdt": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
        }

    closed = trades[
        trades["status"].isin(["WIN", "LOSS"])
    ].copy()

    pnls = pd.to_numeric(
        closed["net_pnl_usdt"],
        errors="coerce",
    ).dropna()

    wins = int((pnls > 0).sum())
    losses = int((pnls <= 0).sum())

    gross_profit = float(
        pnls[pnls > 0].sum()
    )

    gross_loss = abs(float(
        pnls[pnls < 0].sum()
    ))

    if gross_loss == 0:
        pf = float("inf") if gross_profit > 0 else 0.0
    else:
        pf = gross_profit / gross_loss

    win_rate = (
        wins / len(pnls) * 100
        if len(pnls) else 0.0
    )

    return {
        "total_trades": len(trades),
        "closed_trades": len(closed),
        "open_trades": int(
            (trades["status"] == "OPEN").sum()
        ),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate,
        "net_pnl_usdt": float(pnls.sum()),
        "profit_factor": pf,
        "max_drawdown_pct": calculate_drawdown(trades),
    }


def create_comparison(all_results):

    overall_rows = []
    symbol_rows = []

    for rr, trades in all_results.items():

        overall = calculate_stats(trades)

        # The six accounts are independent.
        # This is their combined descriptive result,
        # not a single pooled trading account.
        symbol_stats = []

        for symbol in SYMBOLS:

            group = trades[
                trades["symbol"] == symbol
            ].copy()

            stats = calculate_stats(group)

            stats["symbol"] = symbol
            stats["risk_reward"] = rr

            symbol_rows.append(stats)
            symbol_stats.append(stats)

        total_pnl = sum(
            row["net_pnl_usdt"]
            for row in symbol_stats
        )

        total_closed = sum(
            row["closed_trades"]
            for row in symbol_stats
        )

        total_wins = sum(
            row["wins"]
            for row in symbol_stats
        )

        total_losses = sum(
            row["losses"]
            for row in symbol_stats
        )

        total_gains = sum(
            max(0, row["net_pnl_usdt"])
            for row in symbol_stats
        )

        # Calculate combined PF from actual trade PnLs.
        closed = trades[
            trades["status"].isin(["WIN", "LOSS"])
        ]

        pnls = pd.to_numeric(
            closed["net_pnl_usdt"],
            errors="coerce",
        ).dropna()

        gross_profit = float(
            pnls[pnls > 0].sum()
        )

        gross_loss = abs(float(
            pnls[pnls < 0].sum()
        ))

        combined_pf = (
            gross_profit / gross_loss
            if gross_loss > 0
            else float("inf")
        )

        combined_wr = (
            total_wins / total_closed * 100
            if total_closed else 0.0
        )

        worst_account_dd = max(
            (
                row["max_drawdown_pct"]
                for row in symbol_stats
            ),
            default=0.0,
        )

        overall_rows.append({
            "risk_reward": rr,
            "total_trades": overall["total_trades"],
            "closed_trades": total_closed,
            "open_trades": overall["open_trades"],
            "wins": total_wins,
            "losses": total_losses,
            "win_rate_pct": combined_wr,
            "net_pnl_usdt": total_pnl,
            "profit_factor": combined_pf,
            "worst_account_drawdown_pct": worst_account_dd,
            "initial_combined_capital": (
                INITIAL_CAPITAL * len(SYMBOLS)
            ),
            "final_combined_equity": (
                INITIAL_CAPITAL * len(SYMBOLS)
                + total_pnl
            ),
        })

    return (
        pd.DataFrame(overall_rows),
        pd.DataFrame(symbol_rows),
    )


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 75)
    print("THIRD CANDLE - REAL 2R VS 3R COMPARISON")
    print("=" * 75)

    print("Symbols:", ", ".join(SYMBOLS))
    print("Timeframe:", TIMEFRAME)
    print("Direction: SHORT ONLY")
    print("Excluded weekday: Sunday UTC")
    print("Sessions: Tokyo, London, New York")
    print("Stop loss: 1.01%")
    print("Risk per trade: 3.5%")
    print("Leverage: 10x")
    print("Risk reward tests:", RISK_REWARD_VALUES)

    # Use one common endpoint for both tests.
    end_time = backtest.determine_common_end_time()

    start_time = (
        end_time - pd.Timedelta(days=DAYS_BACK)
    ).floor("min")

    print("\nStart UTC:", start_time)
    print("End UTC:", end_time)

    datasets = {}
    quality_rows = []
    signals_by_symbol = {}

    # Download and validate data once.
    for symbol in SYMBOLS:

        print("\n[DATA]", symbol.upper())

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

        datasets[symbol] = df
        quality_rows.append(quality)

        print(
            "[DATA PASS]",
            symbol.upper(),
            quality["actual_candles"],
            "candles",
        )

    if len(datasets) != len(SYMBOLS):

        raise RuntimeError(
            "Not all symbols passed validation."
        )

    # Generate signals once.
    # Both RR tests will use exactly the same signals.
    all_signals = []

    for symbol in SYMBOLS:

        print("\n[SIGNALS]", symbol.upper())

        signals = generate_signals(
            datasets[symbol],
            symbol,
            TIMEFRAME,
            start_time,
            end_time,
        )

        signals = filter_signals(signals)

        signals_by_symbol[symbol] = signals

        if not signals.empty:
            all_signals.extend(
                signals.to_dict("records")
            )

        print(
            "SHORT signals after Sunday filter:",
            len(signals),
        )

    signals_df = pd.DataFrame(all_signals)
    quality_df = pd.DataFrame(quality_rows)

    all_results = {}

    # Run 2R and 3R on the same candles and signals.
    for rr in RISK_REWARD_VALUES:

        print("\n" + "=" * 75)
        print(f"STARTING {rr:.0f}R BACKTEST")
        print("=" * 75)

        backtest.RISK_REWARD = rr

        all_trades = []

        for symbol in SYMBOLS:

            print(
                f"\n[SIMULATION] {symbol.upper()} | "
                f"{TIMEFRAME} | {rr:.0f}R"
            )

            trades = backtest.simulate_signals(
                datasets[symbol],
                signals_by_symbol[symbol],
            )

            all_trades.extend(trades)

            print("Executed trades:", len(trades))

        trades_df = pd.DataFrame(all_trades)

        all_results[rr] = trades_df

        # Save each RR result separately.
        output_dir = os.path.join(
            OUTPUT_DIR,
            f"rr_{int(rr)}",
        )

        os.makedirs(output_dir, exist_ok=True)

        metrics.OUTPUT_DIR = output_dir

        metrics.save_outputs(
            trades_df,
            signals_df,
            quality_df,
            start_time,
            end_time,
        )

        with open(
            os.path.join(output_dir, "run_settings.txt"),
            "w",
            encoding="utf-8",
        ) as file:

            file.write(
                f"Risk Reward: {rr:.0f}R\n"
                f"Timeframe: {TIMEFRAME}\n"
                f"Direction: SHORT ONLY\n"
                f"Excluded weekday: Sunday UTC\n"
                f"Stop loss: 1.01%\n"
                f"Take profit: {1.01 * rr:.2f}%\n"
                f"Risk per trade: 3.5%\n"
                f"Leverage: 10x\n"
                f"Symbols: {', '.join(SYMBOLS)}\n"
                f"Start UTC: {start_time}\n"
                f"End UTC: {end_time}\n"
            )

    # Create direct 2R vs 3R comparison.
    overall_df, symbol_df = create_comparison(
        all_results
    )

    overall_path = os.path.join(
        OUTPUT_DIR,
        "rr_comparison.csv",
    )

    symbol_path = os.path.join(
        OUTPUT_DIR,
        "rr_by_symbol.csv",
    )

    overall_df.to_csv(
        overall_path,
        index=False,
    )

    symbol_df.to_csv(
        symbol_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("FINAL 2R VS 3R COMPARISON")
    print("=" * 75)

    print(
        overall_df.to_string(index=False)
    )

    print("\nPER SYMBOL")

    print(
        symbol_df.to_string(index=False)
    )

    report_path = os.path.join(
        OUTPUT_DIR,
        "rr_comparison.txt",
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "THIRD CANDLE - 2R VS 3R COMPARISON\n"
        )

        file.write(
            f"Start UTC: {start_time}\n"
        )

        file.write(
            f"End UTC: {end_time}\n\n"
        )

        file.write(
            overall_df.to_string(index=False)
        )

        file.write("\n\nPER SYMBOL\n\n")

        file.write(
            symbol_df.to_string(index=False)
        )

    print("\nOUTPUT:")
    print("output/rr_2/")
    print("output/rr_3/")
    print("output/rr_comparison.csv")
    print("output/rr_by_symbol.csv")
    print("output/rr_comparison.txt")

    print("\nCOMPARISON FINISHED.")


if __name__ == "__main__":
    main()
