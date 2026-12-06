
import time
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import requests


# ============================================================
# CONFIG
# ============================================================

SYMBOLS = [
    "btc_usdt",
    "eth_usdt",
    "sol_usdt",
    "bnb_usdt",
    "xrp_usdt",
    "ada_usdt",
]

TIMEFRAME = "5m"
INTERVAL_MINUTES = 5
INTERVAL_MS = INTERVAL_MINUTES * 60 * 1000

INITIAL_BALANCE = 200.0
RISK_PERCENT = 0.035
MAX_LEVERAGE = 10.0

STOP_PERCENT = 0.016
RR = 2.0
TARGET_PERCENT = STOP_PERCENT * RR

TAKER_FEE = 0.0006
SLIPPAGE = 0.0001

CHUNK_CANDLES = 1400
REQUEST_DELAY = 0.15
MAX_RETRIES = 5
MAX_REPAIR_ROUNDS = 4

API_URL = "https://fapi.xt.com/future/market/v1/public/q/kline"

OUTPUT_DIR = Path("first_candle_5m_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# End at the latest completed 5-minute boundary.
now_utc = pd.Timestamp.now(tz="UTC")
END_TIME = now_utc.floor("5min")

# Exactly six calendar months before END_TIME.
START_TIME = (
    END_TIME - pd.DateOffset(months=6)
).floor("5min")

EXPECTED_INDEX = pd.date_range(
    start=START_TIME,
    end=END_TIME,
    freq="5min",
    inclusive="left",
    tz="UTC",
)

EXPECTED_CANDLES = len(EXPECTED_INDEX)


# ============================================================
# SESSION SETTINGS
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
# API
# ============================================================

def request_klines(symbol, start_ms, end_ms, limit=1500):
    params = {
        "symbol": symbol,
        "interval": TIMEFRAME,
        "startTime": int(start_ms),
        "endTime": int(end_ms),
        "limit": int(limit),
    }

    last_error = None

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(
                API_URL,
                params=params,
                timeout=45,
            )

            if response.status_code == 429:
                wait = min(2 ** attempt, 30)
                print(f"Rate limit: waiting {wait}s")
                time.sleep(wait)
                continue

            response.raise_for_status()
            payload = response.json()

            if payload.get("returnCode") not in (0, "0", None):
                raise RuntimeError(
                    f"{symbol}: XT API error: {payload}"
                )

            rows = payload.get("result")

            if not isinstance(rows, list):
                raise RuntimeError(
                    f"{symbol}: Invalid API result: {payload}"
                )

            return rows

        except (requests.RequestException, ValueError) as exc:
            last_error = exc

            if attempt == MAX_RETRIES - 1:
                break

            wait = min(2 ** attempt, 30)
            print(
                f"{symbol}: request failed: {exc}; "
                f"retrying in {wait}s"
            )
            time.sleep(wait)

    raise RuntimeError(
        f"{symbol}: API request failed after retries: {last_error}"
    )


# ============================================================
# PARSE API DATA
# ============================================================

def parse_rows(symbol, rows):
    if not rows:
        return pd.DataFrame(
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
        )

    raw = pd.DataFrame(rows)

    required = ["t", "o", "h", "l", "c", "a"]

    missing_columns = [
        col for col in required if col not in raw.columns
    ]

    if missing_columns:
        raise RuntimeError(
            f"{symbol}: API response missing columns: "
            f"{missing_columns}"
        )

    raw = raw[required].copy()

    raw["timestamp"] = pd.to_datetime(
        pd.to_numeric(raw["t"], errors="coerce"),
        unit="ms",
        utc=True,
    )

    for col in ["o", "h", "l", "c", "a"]:
        raw[col] = pd.to_numeric(
            raw[col],
            errors="coerce",
        )

    raw = raw.rename(
        columns={
            "o": "open",
            "h": "high",
            "l": "low",
            "c": "close",
            "a": "volume",
        }
    )

    raw = raw[
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
    ]

    raw = raw.dropna()
    raw = raw.sort_values("timestamp")
    raw = raw.drop_duplicates(
        subset="timestamp",
        keep="last",
    )

    raw = raw.set_index("timestamp")

    return raw


# ============================================================
# DOWNLOAD DATA IN CHUNKS
# ============================================================

def download_initial_data(symbol):
    print(f"\nDownloading {symbol.upper()} ({TIMEFRAME})")

    start_ms = int(START_TIME.timestamp() * 1000)
    end_ms = int(END_TIME.timestamp() * 1000)

    cursor = start_ms
    all_rows = []
    chunk_number = 0

    while cursor < end_ms:
        chunk_number += 1

        next_cursor = min(
            cursor + CHUNK_CANDLES * INTERVAL_MS,
            end_ms,
        )

        # End is exclusive in our dataset.
        request_end = next_cursor - 1

        rows = request_klines(
            symbol,
            cursor,
            request_end,
            limit=1500,
        )

        all_rows.extend(rows)

        print(
            f"{symbol.upper()} chunk {chunk_number}: "
            f"{len(rows)} rows"
        )

        cursor = next_cursor
        time.sleep(REQUEST_DELAY)

    df = parse_rows(symbol, all_rows)

    df = df[
        (df.index >= START_TIME)
        & (df.index < END_TIME)
    ]

    return df


# ============================================================
# REPAIR MISSING CANDLES
# ============================================================

def consecutive_missing_groups(missing_index):
    if len(missing_index) == 0:
        return []

    groups = []
    current = [missing_index[0]]

    for timestamp in missing_index[1:]:
        previous = current[-1]

        if timestamp - previous == pd.Timedelta(minutes=5):
            current.append(timestamp)
        else:
            groups.append(current)
            current = [timestamp]

    groups.append(current)
    return groups


def repair_missing_data(symbol, df):
    df = df.copy()

    for repair_round in range(1, MAX_REPAIR_ROUNDS + 1):
        missing = EXPECTED_INDEX.difference(df.index)

        if len(missing) == 0:
            break

        print(
            f"{symbol.upper()}: repair round "
            f"{repair_round}; missing={len(missing)}"
        )

        groups = consecutive_missing_groups(missing)
        repaired_rows = []

        for group in groups:
            # Split long missing ranges into safe request sizes.
            for offset in range(0, len(group), CHUNK_CANDLES):
                part = group[offset:offset + CHUNK_CANDLES]

                first_ms = int(part[0].timestamp() * 1000)
                last_ms = int(part[-1].timestamp() * 1000)

                # Include the final expected candle timestamp.
                request_end = last_ms + INTERVAL_MS - 1

                rows = request_klines(
                    symbol,
                    first_ms,
                    request_end,
                    limit=1500,
                )

                repaired_rows.extend(rows)
                time.sleep(REQUEST_DELAY)

        if repaired_rows:
            repaired_df = parse_rows(symbol, repaired_rows)

            repaired_df = repaired_df[
                (repaired_df.index >= START_TIME)
                & (repaired_df.index < END_TIME)
            ]

            df = pd.concat([df, repaired_df])
            df = df[~df.index.duplicated(keep="last")]
            df = df.sort_index()

        # Short wait helps when the API is briefly late
        # publishing the latest completed candle.
        time.sleep(2)

    return df.sort_index()


# ============================================================
# STRICT DATA VALIDATION
# ============================================================

def validate_data(symbol, df):
    missing = EXPECTED_INDEX.difference(df.index)
    unexpected = df.index.difference(EXPECTED_INDEX)

    if len(missing):
        examples = [str(x) for x in missing[:10]]

        raise RuntimeError(
            f"{symbol}: still missing {len(missing)} "
            f"5m candles after repair. Examples: {examples}"
        )

    if len(unexpected):
        raise RuntimeError(
            f"{symbol}: unexpected timestamps: "
            f"{list(unexpected[:10])}"
        )

    if not df.index.is_unique:
        raise RuntimeError(
            f"{symbol}: duplicate timestamps remain"
        )

    if not df.index.is_monotonic_increasing:
        raise RuntimeError(
            f"{symbol}: timestamps are not sorted"
        )

    if len(df) != EXPECTED_CANDLES:
        raise RuntimeError(
            f"{symbol}: expected {EXPECTED_CANDLES} candles, "
            f"received {len(df)}"
        )

    columns = ["open", "high", "low", "close", "volume"]

    if df[columns].isna().any().any():
        raise RuntimeError(
            f"{symbol}: NaN values found"
        )

    values = df[columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise RuntimeError(
            f"{symbol}: non-finite data found"
        )

    prices = df[["open", "high", "low", "close"]]

    if (prices <= 0).any().any():
        raise RuntimeError(
            f"{symbol}: non-positive prices found"
        )

    if (df["volume"] < 0).any():
        raise RuntimeError(
            f"{symbol}: negative volume found"
        )

    invalid = (
        (df["high"] < prices.max(axis=1))
        | (df["low"] > prices.min(axis=1))
    )

    if invalid.any():
        raise RuntimeError(
            f"{symbol}: invalid OHLC candles found"
        )

    # Reindex only after strict missing-data validation.
    df = df.reindex(EXPECTED_INDEX)

    print(
        f"VALIDATION PASS: {symbol.upper()} | "
        f"{len(df)} candles | {TIMEFRAME}"
    )

    return df


def download_and_validate(symbol):
    df = download_initial_data(symbol)

    print(
        f"{symbol.upper()}: initially received "
        f"{len(df)} candles"
    )

    df = repair_missing_data(symbol, df)
    df = validate_data(symbol, df)

    df.to_csv(
        OUTPUT_DIR / f"{symbol}_5m_data.csv",
        index_label="timestamp",
    )

    return df


# ============================================================
# SESSION SIGNAL GENERATION
# ============================================================

def generate_signals(df, symbol):
    signals = []

    start_dt = START_TIME.to_pydatetime()
    end_dt = END_TIME.to_pydatetime()

    for session in SESSIONS:
        tz = ZoneInfo(session["timezone"])

        first_date = (
            start_dt.astimezone(tz).date()
            - timedelta(days=1)
        )

        last_date = (
            end_dt.astimezone(tz).date()
            + timedelta(days=1)
        )

        current_date = first_date

        while current_date <= last_date:
            local_start = datetime(
                current_date.year,
                current_date.month,
                current_date.day,
                session["hour"],
                session["minute"],
                tzinfo=tz,
            )

            session_start = pd.Timestamp(
                local_start.astimezone(timezone.utc)
            )

            if not (
                START_TIME <= session_start < END_TIME
            ):
                current_date += timedelta(days=1)
                continue

            # Preserve the previous project's Sunday exclusion.
            if session_start.weekday() == 6:
                current_date += timedelta(days=1)
                continue

            first_idx = df.index.get_indexer([session_start])[0]

            if first_idx < 0:
                current_date += timedelta(days=1)
                continue

            selected_idx = None
            selected_candle = None

            # Check first session candle plus the next 3 candles.
            # First red candle wins.
            for offset in range(4):
                candle_idx = first_idx + offset

                if candle_idx >= len(df):
                    break

                candle = df.iloc[candle_idx]

                candle_open = float(candle["open"])
                candle_close = float(candle["close"])

                # Strictly red. Green and doji are not red.
                if candle_close < candle_open:
                    selected_idx = candle_idx
                    selected_candle = candle
                    break

            if selected_idx is not None:
                entry_idx = selected_idx + 1

                if entry_idx < len(df):
                    entry_time = df.index[entry_idx]

                    signals.append(
                        {
                            "symbol": symbol.upper(),
                            "session": session["name"],
                            "session_date": str(current_date),
                            "session_start": session_start,
                            "signal_candle_time": df.index[selected_idx],
                            "signal_open": float(
                                selected_candle["open"]
                            ),
                            "signal_close": float(
                                selected_candle["close"]
                            ),
                            "entry_time": entry_time,
                            "entry_index": entry_idx,
                            "direction": "SHORT",
                        }
                    )

            current_date += timedelta(days=1)

    signals.sort(key=lambda x: x["entry_time"])

    # Avoid duplicate entries at the same timestamp.
    unique = []
    seen = set()

    for signal in signals:
        key = (
            signal["session"],
            signal["session_start"],
            signal["entry_time"],
        )

        if key not in seen:
            unique.append(signal)
            seen.add(key)

    return unique


# ============================================================
# BACKTEST ENGINE
# ============================================================

def simulate_trades(df, signals, symbol):
    balance = INITIAL_BALANCE
    peak_balance = INITIAL_BALANCE
    max_drawdown = 0.0

    trades = []
    last_exit_time = None

    for signal in signals:
        entry_time = signal["entry_time"]
        entry_idx = signal["entry_index"]

        # No overlapping positions.
        # A new position must start strictly after prior exit.
        if (
            last_exit_time is not None
            and entry_time <= last_exit_time
        ):
            continue

        if entry_idx >= len(df):
            continue

        raw_entry = float(df.iloc[entry_idx]["open"])

        # Adverse slippage for a SHORT entry.
        entry_price = raw_entry * (1 - SLIPPAGE)

        stop_price = entry_price * (1 + STOP_PERCENT)
        target_price = entry_price * (1 - TARGET_PERCENT)

        risk_budget = balance * RISK_PERCENT

        if balance <= 0 or risk_budget <= 0:
            break

        # Position sizing by stop distance.
        quantity_by_risk = (
            risk_budget / (entry_price * STOP_PERCENT)
        )

        # Leverage cap.
        max_notional = balance * MAX_LEVERAGE
        quantity_by_leverage = max_notional / entry_price

        quantity = min(
            quantity_by_risk,
            quantity_by_leverage,
        )

        notional = quantity * entry_price

        actual_price_risk = (
            quantity * entry_price * STOP_PERCENT
        )

        entry_fee = notional * TAKER_FEE

        exit_price = None
        exit_time = None
        outcome = None

        for i in range(entry_idx, len(df)):
            candle = df.iloc[i]

            candle_open = float(candle["open"])
            candle_high = float(candle["high"])
            candle_low = float(candle["low"])

            stop_hit = candle_high >= stop_price
            target_hit = candle_low <= target_price

            if stop_hit and target_hit:
                # Conservative assumption: stop first.
                raw_exit = max(stop_price, candle_open)
                outcome = "LOSS_BOTH_TOUCHED"
                exit_price = raw_exit * (1 + SLIPPAGE)
                exit_time = df.index[i]
                break

            if stop_hit:
                # If price gaps above stop, use worse open.
                raw_exit = max(stop_price, candle_open)
                outcome = "LOSS"
                exit_price = raw_exit * (1 + SLIPPAGE)
                exit_time = df.index[i]
                break

            if target_hit:
                # If price gaps below target, use the open.
                raw_exit = min(target_price, candle_open)
                outcome = "WIN"
                exit_price = raw_exit * (1 + SLIPPAGE)
                exit_time = df.index[i]
                break

        if exit_price is None:
            trades.append(
                {
                    "symbol": symbol.upper(),
                    "session": signal["session"],
                    "session_date": signal["session_date"],
                    "signal_candle_time": signal["signal_candle_time"],
                    "entry_time": entry_time,
                    "exit_time": None,
                    "entry_price": entry_price,
                    "exit_price": None,
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "quantity": quantity,
                    "notional": notional,
                    "risk_budget": risk_budget,
                    "actual_price_risk": actual_price_risk,
                    "entry_fee": entry_fee,
                    "exit_fee": None,
                    "gross_pnl": None,
                    "net_pnl": None,
                    "balance_before": balance,
                    "balance_after": balance,
                    "outcome": "OPEN_AT_END",
                }
            )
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

        if peak_balance > 0:
            drawdown = (
                peak_balance - balance
            ) / peak_balance
        else:
            drawdown = 0.0

        max_drawdown = max(
            max_drawdown,
            drawdown,
        )

        trades.append(
            {
                "symbol": symbol.upper(),
                "session": signal["session"],
                "session_date": signal["session_date"],
                "signal_candle_time": signal["signal_candle_time"],
                "entry_time": entry_time,
                "exit_time": exit_time,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "stop_price": stop_price,
                "target_price": target_price,
                "quantity": quantity,
                "notional": notional,
                "risk_budget": risk_budget,
                "actual_price_risk": actual_price_risk,
                "entry_fee": entry_fee,
                "exit_fee": exit_fee,
                "gross_pnl": gross_pnl,
                "net_pnl": net_pnl,
                "balance_before": balance_before,
                "balance_after": balance,
                "outcome": outcome,
            }
        )

        last_exit_time = exit_time

    return trades, balance, max_drawdown


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(trades, final_balance, max_drawdown):
    closed = [
        t for t in trades
        if t["outcome"] in ("WIN", "LOSS", "LOSS_BOTH_TOUCHED")
    ]

    wins = [
        t for t in closed
        if t["net_pnl"] > 0
    ]

    losses = [
        t for t in closed
        if t["net_pnl"] <= 0
    ]

    gross_profit = sum(
        t["net_pnl"] for t in wins
    )

    gross_loss = abs(
        sum(t["net_pnl"] for t in losses)
    )

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    count = len(closed)

    return {
        "trades": count,
        "wins": len(wins),
        "losses": len(losses),
        "open_at_end": sum(
            t["outcome"] == "OPEN_AT_END"
            for t in trades
        ),
        "win_rate_pct": (
            len(wins) / count * 100 if count else 0.0
        ),
        "net_pnl": final_balance - INITIAL_BALANCE,
        "profit_factor": profit_factor,
        "max_drawdown_pct": max_drawdown * 100,
        "initial_balance": INITIAL_BALANCE,
        "final_balance": final_balance,
    }


# ============================================================
# SAVE REPORTS
# ============================================================

def save_symbol_results(symbol, signals, trades, metrics):
    pd.DataFrame(signals).to_csv(
        OUTPUT_DIR / f"{symbol}_signals.csv",
        index=False,
    )

    pd.DataFrame(trades).to_csv(
        OUTPUT_DIR / f"{symbol}_trades.csv",
        index=False,
    )

    pd.DataFrame([metrics]).to_csv(
        OUTPUT_DIR / f"{symbol}_summary.csv",
        index=False,
    )


def save_combined_results(all_signals, all_trades, all_metrics):
    pd.DataFrame(all_signals).to_csv(
        OUTPUT_DIR / "all_signals.csv",
        index=False,
    )

    pd.DataFrame(all_trades).to_csv(
        OUTPUT_DIR / "all_trades.csv",
        index=False,
    )

    summary = pd.DataFrame(all_metrics)

    summary.to_csv(
        OUTPUT_DIR / "summary_by_symbol.csv",
        index=False,
    )

    closed = pd.DataFrame([
        trade for trade in all_trades
        if trade["outcome"] in (
            "WIN",
            "LOSS",
            "LOSS_BOTH_TOUCHED",
        )
    ])

    if not closed.empty:
        closed["exit_time"] = pd.to_datetime(
            closed["exit_time"],
            utc=True,
        )

        closed["month"] = (
            closed["exit_time"].dt.strftime("%Y-%m")
        )

        monthly = (
            closed.groupby(["symbol", "month"])
            .agg(
                trades=("net_pnl", "count"),
                wins=("net_pnl", lambda x: (x > 0).sum()),
                net_pnl=("net_pnl", "sum"),
            )
            .reset_index()
        )

        monthly["win_rate_pct"] = (
            monthly["wins"] / monthly["trades"] * 100
        )

        monthly.to_csv(
            OUTPUT_DIR / "monthly_results.csv",
            index=False,
        )

        sessions = (
            closed.groupby(["symbol", "session"])
            .agg(
                trades=("net_pnl", "count"),
                wins=("net_pnl", lambda x: (x > 0).sum()),
                net_pnl=("net_pnl", "sum"),
            )
            .reset_index()
        )

        sessions["win_rate_pct"] = (
            sessions["wins"] / sessions["trades"] * 100
        )

        sessions.to_csv(
            OUTPUT_DIR / "session_results.csv",
            index=False,
        )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("FIRST RED CANDLE SESSION SHORT BACKTEST")
    print("=" * 70)

    print("Data source: XT USDT-M Futures")
    print("Timeframe:", TIMEFRAME)
    print("Start UTC:", START_TIME)
    print("End UTC:", END_TIME)
    print("Expected candles per symbol:", EXPECTED_CANDLES)
    print("Symbols:", SYMBOLS)
    print("Direction: SHORT only")
    print("First candle + next 3 candles")
    print("Stop:", STOP_PERCENT * 100, "%")
    print("Target:", TARGET_PERCENT * 100, "%")
    print("RR:", RR)
    print("Initial balance per symbol:", INITIAL_BALANCE)
    print("Risk per trade:", RISK_PERCENT * 100, "%")
    print("Maximum leverage:", MAX_LEVERAGE)
    print("Taker fee per side:", TAKER_FEE * 100, "%")
    print("Slippage per side:", SLIPPAGE * 100, "%")
    print("Sunday sessions excluded")
    print("=" * 70)

    all_signals = []
    all_trades = []
    all_metrics = []

    # Download and validate every symbol before simulations.
    datasets = {}

    for symbol in SYMBOLS:
        datasets[symbol] = download_and_validate(symbol)

    print("\nALL DATASETS VALIDATED.")
    print("Starting simulations...\n")

    for symbol in SYMBOLS:
        df = datasets[symbol]

        signals = generate_signals(df, symbol)

        trades, final_balance, max_drawdown = simulate_trades(
            df,
            signals,
            symbol,
        )

        metrics = calculate_metrics(
            trades,
            final_balance,
            max_drawdown,
        )

        metrics["symbol"] = symbol.upper()
        metrics["timeframe"] = TIMEFRAME
        metrics["stop_pct"] = STOP_PERCENT * 100
        metrics["target_pct"] = TARGET_PERCENT * 100
        metrics["rr"] = RR

        all_signals.extend(signals)
        all_trades.extend(trades)
        all_metrics.append(metrics)

        save_symbol_results(
            symbol,
            signals,
            trades,
            metrics,
        )

        print("-" * 60)
        print(symbol.upper())
        print("Signals:", len(signals))

        for key, value in metrics.items():
            print(f"{key}: {value}")

    save_combined_results(
        all_signals,
        all_trades,
        all_metrics,
    )

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    print(
        pd.DataFrame(all_metrics).to_string(index=False)
    )

    print("\nResults folder:", OUTPUT_DIR.resolve())
    print("BACKTEST FINISHED.")


if __name__ == "__main__":
    main()
