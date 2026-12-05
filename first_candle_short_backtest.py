
import time
import requests
import pandas as pd
import numpy as np

from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

SYMBOLS = [
    "btc_usdt",
    "eth_usdt",
    "sol_usdt",
    "bnb_usdt",
    "xrp_usdt",
    "ada_usdt",
]

START_TIME = datetime(2026, 9, 6, 12, 2, tzinfo=timezone.utc)
END_TIME = datetime(2026, 12, 5, 12, 2, tzinfo=timezone.utc)

EXPECTED_CANDLES = int((END_TIME - START_TIME).total_seconds() // 60)

INITIAL_BALANCE = 200.0
RISK_PERCENT = 0.035
LEVERAGE = 10

SL_PERCENT = 0.0101
TP_MULTIPLIERS = {
    "2R": 2.0,
    "3R": 3.0,
}

TAKER_FEE = 0.0006
SLIPPAGE = 0.0001

CHUNK_MINUTES = 1400
REQUEST_DELAY = 0.12

KLINE_URL = "https://fapi.xt.com/future/market/v1/public/q/kline"

OUTPUT_DIR = Path("first_candle_results")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# SESSION CONFIGURATION
# ============================================================

SESSIONS = [
    {
        "name": "TOKYO",
        "timezone": "Asia/Tokyo",
        "hour": 9,
        "minute": 0,
    },
    {
        "name": "LONDON",
        "timezone": "Europe/London",
        "hour": 8,
        "minute": 0,
    },
    {
        "name": "NEW_YORK",
        "timezone": "America/New_York",
        "hour": 9,
        "minute": 30,
    },
]


# ============================================================
# API REQUEST
# ============================================================

def request_klines(symbol, start_ms, end_ms, limit=1500):
    params = {
        "symbol": symbol,
        "interval": "1m",
        "startTime": int(start_ms),
        "endTime": int(end_ms),
        "limit": limit,
    }

    last_error = None

    for attempt in range(5):
        try:
            response = requests.get(
                KLINE_URL,
                params=params,
                timeout=45,
            )

            if response.status_code == 429:
                wait = 2 ** attempt
                print(f"Rate limit. Waiting {wait}s...")
                time.sleep(wait)
                continue

            response.raise_for_status()
            payload = response.json()

            if payload.get("returnCode") not in (0, "0", None):
                raise RuntimeError(
                    f"{symbol}: API error: {payload}"
                )

            rows = payload.get("result")

            if not isinstance(rows, list):
                raise RuntimeError(
                    f"{symbol}: Invalid API response: {payload}"
                )

            return rows

        except requests.RequestException as exc:
            last_error = exc

            if attempt == 4:
                raise

            wait = 2 ** attempt
            print(f"Request error: {exc}. Retry in {wait}s")
            time.sleep(wait)

    raise RuntimeError(
        f"{symbol}: Request failed after retries: {last_error}"
    )


# ============================================================
# DOWNLOAD AND VALIDATE DATA
# ============================================================

def validate_data(symbol, df):
    if len(df) != EXPECTED_CANDLES:
        raise RuntimeError(
            f"{symbol}: expected {EXPECTED_CANDLES}, "
            f"received {len(df)} candles"
        )

    if not df.index.is_unique:
        raise RuntimeError(f"{symbol}: duplicate timestamps remain")

    if not df.index.is_monotonic_increasing:
        raise RuntimeError(f"{symbol}: timestamps are not sorted")

    expected_index = pd.date_range(
        start=START_TIME,
        periods=EXPECTED_CANDLES,
        freq="1min",
        tz="UTC",
    )

    missing = expected_index.difference(df.index)
    unexpected = df.index.difference(expected_index)

    if len(missing):
        raise RuntimeError(
            f"{symbol}: {len(missing)} missing candles"
        )

    if len(unexpected):
        raise RuntimeError(
            f"{symbol}: {len(unexpected)} unexpected timestamps"
        )

    required = [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    if df[required].isna().any().any():
        raise RuntimeError(f"{symbol}: NaN values detected")

    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise RuntimeError(f"{symbol}: non-finite values detected")

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise RuntimeError(f"{symbol}: non-positive price detected")

    invalid_ohlc = (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )

    if invalid_ohlc.any():
        raise RuntimeError(f"{symbol}: invalid OHLC values")

    print(
        f"VALIDATION PASS: {symbol.upper()} "
        f"({len(df)} candles)"
    )


def download_symbol(symbol):
    print(f"\nDownloading {symbol.upper()}")

    start_ms = int(START_TIME.timestamp() * 1000)
    end_ms = int(END_TIME.timestamp() * 1000)

    minute_ms = 60 * 1000
    all_rows = []

    cursor = start_ms
    chunk_number = 0

    while cursor < end_ms:
        chunk_number += 1

        next_cursor = min(
            cursor + CHUNK_MINUTES * minute_ms,
            end_ms,
        )

        chunk_end = next_cursor - 1

        rows = request_klines(
            symbol,
            cursor,
            chunk_end,
            limit=1500,
        )

        if rows:
            all_rows.extend(rows)
        else:
            print(
                f"WARNING: Empty chunk {chunk_number} "
                f"for {symbol.upper()}"
            )

        print(
            f"Chunk {chunk_number}: "
            f"{len(rows)} candles"
        )

        cursor = next_cursor
        time.sleep(REQUEST_DELAY)

    if not all_rows:
        raise RuntimeError(
            f"{symbol}: No candles downloaded"
        )

    df = pd.DataFrame(all_rows)

    required_api_columns = [
        "t", "o", "h", "l", "c", "a"
    ]

    for col in required_api_columns:
        if col not in df.columns:
            raise RuntimeError(
                f"{symbol}: Missing API column {col}"
            )

    df = df[required_api_columns].copy()

    df["timestamp"] = pd.to_datetime(
        pd.to_numeric(df["t"], errors="coerce"),
        unit="ms",
        utc=True,
    )

    for col in ["o", "h", "l", "c", "a"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    df = df.rename(
        columns={
            "o": "open",
            "h": "high",
            "l": "low",
            "c": "close",
            "a": "volume",
        }
    )

    df = df[
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
    ]

    df = df.sort_values("timestamp")

    duplicate_count = int(
        df["timestamp"].duplicated().sum()
    )

    if duplicate_count:
        print(
            f"{symbol.upper()}: "
            f"{duplicate_count} duplicate rows removed"
        )

    df = df.drop_duplicates(
        "timestamp",
        keep="last",
    )

    df = df.set_index("timestamp")

    df = df[
        (df.index >= START_TIME)
        & (df.index < END_TIME)
    ]

    expected_index = pd.date_range(
        start=START_TIME,
        periods=EXPECTED_CANDLES,
        freq="1min",
        tz="UTC",
    )

    missing = expected_index.difference(df.index)

    if len(missing):
        print(
            f"\nMISSING CANDLES FOR {symbol.upper()}: "
            f"{len(missing)}"
        )

        for timestamp in missing[:30]:
            print("MISSING:", timestamp)

        if len(missing) > 30:
            print(
                f"... and {len(missing) - 30} more"
            )

    validate_data(symbol, df)

    return df


# ============================================================
# SESSION FIRST-CANDLE SIGNALS
# ============================================================

def generate_signals(df, symbol):
    signals = []

    for session in SESSIONS:
        tz = ZoneInfo(session["timezone"])

        local_start = START_TIME.astimezone(tz).date()
        local_end = END_TIME.astimezone(tz).date()

        current_date = local_start

        while current_date <= local_end:
            local_session_start = datetime(
                current_date.year,
                current_date.month,
                current_date.day,
                session["hour"],
                session["minute"],
                tzinfo=tz,
            )

            session_start_utc = pd.Timestamp(
                local_session_start.astimezone(timezone.utc)
            )

            candle_close_utc = (
                session_start_utc + pd.Timedelta(minutes=5)
            )

            entry_time = candle_close_utc

            if (
                session_start_utc < START_TIME
                or entry_time >= END_TIME
            ):
                current_date += pd.Timedelta(days=1).to_pytimedelta()
                continue

            if entry_time not in df.index:
                current_date += pd.Timedelta(days=1)
                continue

            first_candle = df.loc[
                session_start_utc:
                candle_close_utc - pd.Timedelta(minutes=1)
            ]

            if len(first_candle) != 5:
                current_date += pd.Timedelta(days=1)
                continue

            first_open = float(first_candle.iloc[0]["open"])
            first_close = float(first_candle.iloc[-1]["close"])

            # Only red first candles generate SHORT signals.
            if first_close < first_open:
                # Sunday excluded using UTC weekday.
                if session_start_utc.weekday() != 6:
                    signals.append(
                        {
                            "symbol": symbol.upper(),
                            "session": session["name"],
                            "session_date": str(current_date),
                            "signal_time": candle_close_utc,
                            "entry_time": entry_time,
                            "direction": "SHORT",
                        }
                    )

            current_date += pd.Timedelta(days=1)

    signals.sort(key=lambda x: x["entry_time"])

    return signals


# ============================================================
# TRADE EXECUTION
# ============================================================

def execute_backtest(df, signals, symbol, rr_name, rr):
    balance = INITIAL_BALANCE
    peak_balance = INITIAL_BALANCE
    max_drawdown = 0.0

    trades = []
    position_available_at = None

    for signal in signals:
        entry_time = signal["entry_time"]

        if (
            position_available_at is not None
            and entry_time < position_available_at
        ):
            continue

        if entry_time not in df.index:
            continue

        entry_index = df.index.get_loc(entry_time)

        if not isinstance(entry_index, (int, np.integer)):
            continue

        raw_entry = float(df.iloc[entry_index]["open"])

        # SHORT entry with adverse slippage.
        entry_price = raw_entry * (1 - SLIPPAGE)

        stop_price = entry_price * (1 + SL_PERCENT)
        target_price = entry_price * (1 - SL_PERCENT * rr)

        risk_amount = balance * RISK_PERCENT

        # Quantity sized by stop distance.
        quantity = risk_amount / (
            entry_price * SL_PERCENT
        )

        notional = quantity * entry_price

        # Leverage cap.
        max_notional = balance * LEVERAGE

        if notional > max_notional:
            quantity = max_notional / entry_price
            notional = max_notional
            risk_amount = (
                quantity * entry_price * SL_PERCENT
            )

        entry_fee = notional * TAKER_FEE

        exit_price = None
        exit_time = None
        outcome = None

        for i in range(entry_index, len(df)):
            candle = df.iloc[i]

            high = float(candle["high"])
            low = float(candle["low"])

            stop_hit = high >= stop_price
            target_hit = low <= target_price

            if stop_hit and target_hit:
                exit_price = stop_price * (1 + SLIPPAGE)
                exit_time = df.index[i]
                outcome = "LOSS_BOTH_TOUCHED"
                break

            if stop_hit:
                exit_price = stop_price * (1 + SLIPPAGE)
                exit_time = df.index[i]
                outcome = "LOSS"
                break

            if target_hit:
                exit_price = target_price * (1 + SLIPPAGE)
                exit_time = df.index[i]
                outcome = "WIN"
                break

        if exit_price is None:
            # No forced close at the end of the dataset.
            # The position is not counted as a closed trade.
            break

        exit_notional = quantity * exit_price
        exit_fee = exit_notional * TAKER_FEE

        gross_pnl = quantity * (
            entry_price - exit_price
        )

        net_pnl = gross_pnl - entry_fee - exit_fee

        balance_before = balance
        balance += net_pnl

        peak_balance = max(peak_balance, balance)

        drawdown = (
            (peak_balance - balance) / peak_balance
            if peak_balance > 0
            else 0
        )

        max_drawdown = max(
            max_drawdown,
            drawdown,
        )

        trades.append(
            {
                "symbol": symbol.upper(),
                "rr": rr_name,
                "session": signal["session"],
                "session_date": signal["session_date"],
                "entry_time": entry_time,
                "exit_time": exit_time,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "stop_price": stop_price,
                "target_price": target_price,
                "quantity": quantity,
                "notional": notional,
                "risk_amount": risk_amount,
                "gross_pnl": gross_pnl,
                "entry_fee": entry_fee,
                "exit_fee": exit_fee,
                "net_pnl": net_pnl,
                "balance_before": balance_before,
                "balance_after": balance,
                "outcome": outcome,
            }
        )

        # Only one position per symbol at a time.
        position_available_at = exit_time

    return trades, balance, max_drawdown


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(trades, final_balance, max_drawdown):
    if not trades:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0,
            "net_pnl": final_balance - INITIAL_BALANCE,
            "profit_factor": 0,
            "max_drawdown_pct": max_drawdown * 100,
            "final_balance": final_balance,
        }

    df = pd.DataFrame(trades)

    wins = int((df["net_pnl"] > 0).sum())
    losses = int((df["net_pnl"] <= 0).sum())

    gross_profit = float(
        df.loc[df["net_pnl"] > 0, "net_pnl"].sum()
    )

    gross_loss = abs(
        float(
            df.loc[df["net_pnl"] < 0, "net_pnl"].sum()
        )
    )

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else float("inf")
    )

    return {
        "trades": len(df),
        "wins": wins,
        "losses": losses,
        "win_rate": wins / len(df) * 100,
        "net_pnl": final_balance - INITIAL_BALANCE,
        "profit_factor": profit_factor,
        "max_drawdown_pct": max_drawdown * 100,
        "final_balance": final_balance,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("FIRST CANDLE SHORT BACKTEST")
    print("=" * 65)

    print("Start UTC:", START_TIME)
    print("End UTC:", END_TIME)
    print("Expected candles per symbol:", EXPECTED_CANDLES)
    print("Symbols:", SYMBOLS)
    print("Timeframe: 5m session first candle")
    print("Direction: SHORT only")
    print("Sunday: excluded")
    print("SL:", SL_PERCENT * 100, "%")
    print("Risk:", RISK_PERCENT * 100, "%")
    print("Leverage:", LEVERAGE, "x")
    print("Initial balance per symbol:", INITIAL_BALANCE)

    all_results = []
    all_trades = []

    for symbol in SYMBOLS:
        df = download_symbol(symbol)

        signals = generate_signals(df, symbol)

        print(
            f"{symbol.upper()}: "
            f"{len(signals)} SHORT signals"
        )

        for rr_name, rr in TP_MULTIPLIERS.items():
            trades, final_balance, max_dd = execute_backtest(
                df,
                signals,
                symbol,
                rr_name,
                rr,
            )

            metrics = calculate_metrics(
                trades,
                final_balance,
                max_dd,
            )

            metrics["symbol"] = symbol.upper()
            metrics["rr"] = rr_name

            all_results.append(metrics)
            all_trades.extend(trades)

            print(
                f"\n{symbol.upper()} | {rr_name}"
            )

            for key, value in metrics.items():
                print(f"{key}: {value}")

            if trades:
                trade_file = (
                    OUTPUT_DIR
                    / f"{symbol}_{rr_name}_trades.csv"
                )

                pd.DataFrame(trades).to_csv(
                    trade_file,
                    index=False,
                )

        # Save downloaded candles for auditability.
        df.to_csv(
            OUTPUT_DIR / f"{symbol}_1m_data.csv"
        )

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT_DIR / "summary_by_symbol.csv",
        index=False,
    )

    if all_trades:
        trades_df = pd.DataFrame(all_trades)

        trades_df.to_csv(
            OUTPUT_DIR / "all_trades.csv",
            index=False,
        )

        trades_df["exit_time"] = pd.to_datetime(
            trades_df["exit_time"],
            utc=True,
        )

        trades_df["month"] = (
            trades_df["exit_time"].dt.strftime("%Y-%m")
        )

        monthly = (
            trades_df.groupby(["rr", "month"])
            .agg(
                trades=("net_pnl", "count"),
                wins=("net_pnl", lambda x: (x > 0).sum()),
                net_pnl=("net_pnl", "sum"),
            )
            .reset_index()
        )

        monthly.to_csv(
            OUTPUT_DIR / "monthly_results.csv",
            index=False,
        )

        session_summary = (
            trades_df.groupby(["rr", "session"])
            .agg(
                trades=("net_pnl", "count"),
                wins=("net_pnl", lambda x: (x > 0).sum()),
                net_pnl=("net_pnl", "sum"),
            )
            .reset_index()
        )

        session_summary.to_csv(
            OUTPUT_DIR / "session_results.csv",
            index=False,
        )

    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)

    if not results_df.empty:
        print(results_df.to_string(index=False))

    print("\nResults saved in:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
