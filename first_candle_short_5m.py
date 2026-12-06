
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests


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

TIMEFRAME = "5m"
CANDLE_MINUTES = 5
CANDLE_MS = CANDLE_MINUTES * 60 * 1000

INITIAL_BALANCE = 200.0
RISK_PERCENT = 0.035
MAX_LEVERAGE = 10.0

STOP_PERCENT = 0.016
RR = 2.0
TARGET_PERCENT = STOP_PERCENT * RR

TAKER_FEE = 0.0006
SLIPPAGE = 0.0001

CHUNK_CANDLES = 1400
MAX_RETRIES = 5
MAX_REPAIR_ROUNDS = 4
REQUEST_DELAY = 0.20

# Keep away from the latest candles to avoid XT publication delays.
END_SAFETY_MINUTES = 90

API_URL = (
    "https://fapi.xt.com/future/market/v1/public/q/kline"
)

OUTPUT_DIR = Path("first_candle_5m_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SESSION_CONFIG = [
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
# BACKTEST DATE RANGE
# ============================================================

def get_backtest_range():
    now = pd.Timestamp.now(tz="UTC")

    # Exclude the latest 30 minutes from the dataset.
    end_time = (
        now.floor("5min")
        - pd.Timedelta(minutes=END_SAFETY_MINUTES)
    )

    # Exactly six calendar months before end_time.
    start_time = (
        end_time - pd.DateOffset(months=6)
    ).floor("5min")

    if end_time <= start_time:
        raise RuntimeError(
            f"Invalid date range: {start_time} -> {end_time}"
        )

    expected_index = pd.date_range(
        start=start_time,
        end=end_time,
        freq="5min",
        inclusive="left",
    )

    if len(expected_index) == 0:
        raise RuntimeError("Expected candle index is empty.")

    return start_time, end_time, expected_index


START_TIME, END_TIME, EXPECTED_INDEX = get_backtest_range()
EXPECTED_CANDLES = len(EXPECTED_INDEX)


# ============================================================
# HTTP SESSION
# ============================================================

HTTP = requests.Session()
HTTP.headers.update(
    {
        "User-Agent": "Mozilla/5.0 XT-5m-Backtester",
        "Accept": "application/json",
    }
)


# ============================================================
# API REQUEST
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
            response = HTTP.get(
                API_URL,
                params=params,
                timeout=45,
            )

            if response.status_code == 429:
                wait = min(2 ** attempt, 30)
                print(
                    f"{symbol}: rate limited; "
                    f"waiting {wait}s"
                )
                time.sleep(wait)
                continue

            response.raise_for_status()
            payload = response.json()

            if not isinstance(payload, dict):
                raise RuntimeError(
                    f"{symbol}: unexpected API response type"
                )

            return_code = payload.get("returnCode")

            if return_code not in (None, 0, "0"):
                raise RuntimeError(
                    f"{symbol}: XT API error: {payload}"
                )

            rows = payload.get("result")

            if not isinstance(rows, list):
                raise RuntimeError(
                    f"{symbol}: API result is not a list: {payload}"
                )

            return rows

        except Exception as exc:
            last_error = exc

            if attempt < MAX_RETRIES - 1:
                wait = min(2 ** attempt, 30)

                print(
                    f"{symbol}: request attempt "
                    f"{attempt + 1} failed: {exc}"
                )
                time.sleep(wait)

    raise RuntimeError(
        f"{symbol}: request failed after {MAX_RETRIES} attempts. "
        f"Last error: {last_error}"
    )


# ============================================================
# PARSE CANDLES
# ============================================================

def parse_rows(symbol, rows):
    columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    if not rows:
        empty_index = pd.DatetimeIndex(
            [],
            tz="UTC",
            name="timestamp",
        )

        return pd.DataFrame(
            columns=columns,
            index=empty_index,
        )

    raw = pd.DataFrame(rows)

    required = ["t", "o", "h", "l", "c", "a"]

    missing_columns = [
        col for col in required
        if col not in raw.columns
    ]

    if missing_columns:
        raise RuntimeError(
            f"{symbol}: missing API fields: {missing_columns}"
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
    raw.index.name = "timestamp"

    return raw


# ============================================================
# INITIAL DOWNLOAD
# ============================================================

def download_initial_data(symbol):
    print(f"\nDownloading {symbol.upper()} - {TIMEFRAME}")

    start_ms = int(START_TIME.timestamp() * 1000)
    end_ms = int(END_TIME.timestamp() * 1000)

    cursor = start_ms
    all_rows = []
    chunk_number = 0

    while cursor < end_ms:
        chunk_number += 1

        next_cursor = min(
            cursor + CHUNK_CANDLES * CANDLE_MS,
            end_ms,
        )

        # Request end is inclusive; our dataset end is exclusive.
        request_end = next_cursor - 1

        rows = request_klines(
            symbol=symbol,
            start_ms=cursor,
            end_ms=request_end,
            limit=1500,
        )

        all_rows.extend(rows)

        print(
            f"{symbol.upper()} "
            f"chunk {chunk_number}: {len(rows)} rows"
        )

        cursor = next_cursor
        time.sleep(REQUEST_DELAY)

    df = parse_rows(symbol, all_rows)

    df = df[
        (df.index >= START_TIME)
        & (df.index < END_TIME)
    ]

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    return df


# ============================================================
# FIND MISSING CANDLE GROUPS
# ============================================================

def find_missing_groups(missing_index):
    if len(missing_index) == 0:
        return []

    groups = []
    current_group = [missing_index[0]]

    for timestamp in missing_index[1:]:
        previous = current_group[-1]

        if timestamp - previous == pd.Timedelta(minutes=5):
            current_group.append(timestamp)
        else:
            groups.append(current_group)
            current_group = [timestamp]

    groups.append(current_group)

    return groups


# ============================================================
# REPAIR MISSING CANDLES
# ============================================================

def repair_missing_data(symbol, df):
    df = df.copy()

    for repair_round in range(1, MAX_REPAIR_ROUNDS + 1):
        missing = EXPECTED_INDEX.difference(df.index)

        if len(missing) == 0:
            print(f"{symbol.upper()}: no missing candles.")
            break

        print(
            f"{symbol.upper()}: repair round "
            f"{repair_round}/{MAX_REPAIR_ROUNDS}; "
            f"missing={len(missing)}"
        )

        groups = find_missing_groups(missing)
        repair_rows = []

        for group in groups:
            for offset in range(0, len(group), CHUNK_CANDLES):
                part = group[
                    offset:offset + CHUNK_CANDLES
                ]

                first_ms = int(
                    part[0].timestamp() * 1000
                )

                last_ms = int(
                    part[-1].timestamp() * 1000
                )

                request_end = last_ms + CANDLE_MS - 1

                rows = request_klines(
                    symbol=symbol,
                    start_ms=first_ms,
                    end_ms=request_end,
                    limit=1500,
                )

                repair_rows.extend(rows)
                time.sleep(REQUEST_DELAY)

        if repair_rows:
            repaired = parse_rows(symbol, repair_rows)

            repaired = repaired[
                (repaired.index >= START_TIME)
                & (repaired.index < END_TIME)
            ]

            df = pd.concat([df, repaired])
            df = df.sort_index()
            df = df[
                ~df.index.duplicated(keep="last")
            ]

        if len(EXPECTED_INDEX.difference(df.index)):
            time.sleep(2)

    return df.sort_index()


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_data(symbol, df):
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    missing = EXPECTED_INDEX.difference(df.index)
    unexpected = df.index.difference(EXPECTED_INDEX)

    if len(missing) > 0:
        examples = [
            timestamp.isoformat()
            for timestamp in missing[:10]
        ]

        raise RuntimeError(
            f"{symbol}: still missing {len(missing)} "
            f"candles after repair. Examples: {examples}"
        )

    if len(unexpected) > 0:
        raise RuntimeError(
            f"{symbol}: unexpected timestamps: "
            f"{list(unexpected[:10])}"
        )

    if not df.index.is_unique:
        raise RuntimeError(
            f"{symbol}: duplicate timestamps found"
        )

    if not df.index.is_monotonic_increasing:
        raise RuntimeError(
            f"{symbol}: timestamps are not sorted"
        )

    if len(df) != EXPECTED_CANDLES:
        raise RuntimeError(
            f"{symbol}: expected {EXPECTED_CANDLES}, "
            f"received {len(df)} candles"
        )

    required_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    if df[required_columns].isna().any().any():
        raise RuntimeError(
            f"{symbol}: NaN values found"
        )

    values = df[required_columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise RuntimeError(
            f"{symbol}: infinite or invalid numeric values"
        )

    prices = df[
        ["open", "high", "low", "close"]
    ]

    if (prices <= 0).any().any():
        raise RuntimeError(
            f"{symbol}: non-positive price found"
        )

    if (df["volume"] < 0).any():
        raise RuntimeError(
            f"{symbol}: negative volume found"
        )

    highest_required = prices.max(axis=1)
    lowest_required = prices.min(axis=1)

    invalid_ohlc = (
        (df["high"] < highest_required)
        | (df["low"] > lowest_required)
    )

    if invalid_ohlc.any():
        raise RuntimeError(
            f"{symbol}: invalid OHLC candle found"
        )

    # Reindex only after missing-data validation.
    df = df.reindex(EXPECTED_INDEX)

    print(
        f"VALIDATION PASS: {symbol.upper()} | "
        f"{len(df)} candles | {TIMEFRAME}"
    )

    return df


# ============================================================
# DOWNLOAD, REPAIR AND VALIDATE
# ============================================================

def download_and_validate(symbol):
    df = download_initial_data(symbol)

    print(
        f"{symbol.upper()}: initially received "
        f"{len(df)} candles; expected {EXPECTED_CANDLES}"
    )

    df = repair_missing_data(symbol, df)
    df = validate_data(symbol, df)

    df.to_csv(
        OUTPUT_DIR / f"{symbol}_5m_data.csv",
        index_label="timestamp",
    )

    return df


# ============================================================
# SESSION SIGNALS
# ============================================================

def generate_signals(df, symbol):
    signals = []

    start_date = START_TIME.to_pydatetime()
    end_date = END_TIME.to_pydatetime()

    for session in SESSION_CONFIG:
        local_tz = ZoneInfo(session["timezone"])

        first_local_date = (
            start_date.astimezone(local_tz).date()
            - timedelta(days=1)
        )

        last_local_date = (
            end_date.astimezone(local_tz).date()
            + timedelta(days=1)
        )

        current_date = first_local_date

        while current_date <= last_local_date:
            local_session_start = datetime(
                current_date.year,
                current_date.month,
                current_date.day,
                session["hour"],
                session["minute"],
                tzinfo=local_tz,
            )

            session_start = pd.Timestamp(
                local_session_start.astimezone(timezone.utc)
            )

            current_date += timedelta(days=1)

            if not (
                START_TIME <= session_start < END_TIME
            ):
                continue

            # Retain the previous project's Sunday exclusion.
            if session_start.weekday() == 6:
                continue

            first_position = df.index.get_indexer(
                [session_start]
            )[0]

            if first_position < 0:
                continue

            selected_position = None
            selected_candle = None

            # First candle + next 3 candles = maximum 4 candles.
            for offset in range(4):
                position = first_position + offset

                if position >= len(df):
                    break

                candle = df.iloc[position]

                candle_open = float(candle["open"])
                candle_close = float(candle["close"])

                # Strictly red: close < open.
                # Doji is not considered red.
                if candle_close < candle_open:
                    selected_position = position
                    selected_candle = candle
                    break

            if selected_position is None:
                continue

            entry_position = selected_position + 1

            if entry_position >= len(df):
                continue

            entry_time = df.index[entry_position]

            signals.append(
                {
                    "symbol": symbol.upper(),
                    "session": session["name"],
                    "session_date": str(
                        local_session_start.date()
                    ),
                    "session_start": session_start,
                    "signal_candle_time": df.index[
                        selected_position
                    ],
                    "signal_candle_open": float(
                        selected_candle["open"]
                    ),
                    "signal_candle_close": float(
                        selected_candle["close"]
                    ),
                    "entry_time": entry_time,
                    "entry_index": entry_position,
                    "direction": "SHORT",
                }
            )

    signals.sort(
        key=lambda item: (
            item["entry_time"],
            item["session_start"],
        )
    )

    # Prevent duplicate session signals.
    unique_signals = []
    seen = set()

    for signal in signals:
        key = (
            signal["session"],
            signal["session_start"],
        )

        if key not in seen:
            unique_signals.append(signal)
            seen.add(key)

    return unique_signals


# ============================================================
# SHORT TRADE SIMULATION
# ============================================================

def simulate_trades(df, signals, symbol):
    balance = INITIAL_BALANCE
    peak_balance = INITIAL_BALANCE
    max_drawdown = 0.0

    trades = []
    last_exit_time = None

    for signal in signals:
        entry_time = signal["entry_time"]
        entry_index = signal["entry_index"]

        # One open position per symbol.
        # Do not open a new position at or before previous exit.
        if (
            last_exit_time is not None
            and entry_time <= last_exit_time
        ):
            continue

        if entry_index >= len(df):
            continue

        if balance <= 0:
            break

        raw_entry = float(
            df.iloc[entry_index]["open"]
        )

        # Adverse slippage for short entry.
        entry_price = raw_entry * (1 - SLIPPAGE)

        stop_price = entry_price * (
            1 + STOP_PERCENT
        )

        target_price = entry_price * (
            1 - TARGET_PERCENT
        )

        risk_budget = balance * RISK_PERCENT

        quantity_by_risk = (
            risk_budget
            / (entry_price * STOP_PERCENT)
        )

        max_notional = balance * MAX_LEVERAGE

        quantity_by_leverage = (
            max_notional / entry_price
        )

        quantity = min(
            quantity_by_risk,
            quantity_by_leverage,
        )

        if quantity <= 0:
            continue

        notional = quantity * entry_price

        entry_fee = notional * TAKER_FEE

        exit_price = None
        exit_time = None
        outcome = None

        for position in range(
            entry_index,
            len(df),
        ):
            candle = df.iloc[position]

            candle_open = float(candle["open"])
            candle_high = float(candle["high"])
            candle_low = float(candle["low"])

            stop_hit = candle_high >= stop_price
            target_hit = candle_low <= target_price

            if stop_hit and target_hit:
                # Conservative assumption: stop first.
                raw_exit = max(
                    stop_price,
                    candle_open,
                )

                exit_price = raw_exit * (
                    1 + SLIPPAGE
                )

                exit_time = df.index[position]
                outcome = "LOSS_BOTH_TOUCHED"
                break

            if stop_hit:
                # A gap above stop produces a worse exit.
                raw_exit = max(
                    stop_price,
                    candle_open,
                )

                exit_price = raw_exit * (
                    1 + SLIPPAGE
                )

                exit_time = df.index[position]
                outcome = "LOSS"
                break

            if target_hit:
                # A gap below target uses the candle open.
                raw_exit = min(
                    target_price,
                    candle_open,
                )

                exit_price = raw_exit * (
                    1 + SLIPPAGE
                )

                exit_time = df.index[position]
                outcome = "WIN"
                break

        if exit_price is None:
            trades.append(
                {
                    "symbol": symbol.upper(),
                    "session": signal["session"],
                    "session_date": signal["session_date"],
                    "signal_candle_time": signal[
                        "signal_candle_time"
                    ],
                    "entry_time": entry_time,
                    "exit_time": None,
                    "entry_price": entry_price,
                    "exit_price": None,
                    "stop_price": stop_price,
                    "target_price": target_price,
                    "quantity": quantity,
                    "notional": notional,
                    "risk_budget": risk_budget,
                    "entry_fee": entry_fee,
                    "exit_fee": None,
                    "gross_pnl": None,
                    "net_pnl": None,
                    "balance_before": balance,
                    "balance_after": balance,
                    "outcome": "OPEN_AT_END",
                }
            )

            # No more trades can be simulated after this
            # position because it remains open at dataset end.
            break

        exit_notional = quantity * exit_price
        exit_fee = exit_notional * TAKER_FEE

        gross_pnl = quantity * (
            entry_price - exit_price
        )

        net_pnl = (
            gross_pnl
            - entry_fee
            - exit_fee
        )

        balance_before = balance
        balance += net_pnl

        peak_balance = max(
            peak_balance,
            balance,
        )

        if peak_balance > 0:
            current_drawdown = (
                peak_balance - balance
            ) / peak_balance
        else:
            current_drawdown = 0.0

        max_drawdown = max(
            max_drawdown,
            current_drawdown,
        )

        trades.append(
            {
                "symbol": symbol.upper(),
                "session": signal["session"],
                "session_date": signal["session_date"],
                "signal_candle_time": signal[
                    "signal_candle_time"
                ],
                "entry_time": entry_time,
                "exit_time": exit_time,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "stop_price": stop_price,
                "target_price": target_price,
                "quantity": quantity,
                "notional": notional,
                "risk_budget": risk_budget,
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

def calculate_metrics(
    trades,
    final_balance,
    max_drawdown,
):
    closed = [
        trade for trade in trades
        if trade["outcome"] in (
            "WIN",
            "LOSS",
            "LOSS_BOTH_TOUCHED",
        )
    ]

    wins = [
        trade for trade in closed
        if trade["net_pnl"] > 0
    ]

    losses = [
        trade for trade in closed
        if trade["net_pnl"] <= 0
    ]

    gross_profit = sum(
        trade["net_pnl"]
        for trade in wins
    )

    gross_loss = abs(
        sum(
            trade["net_pnl"]
            for trade in losses
        )
    )

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    total = len(closed)

    win_rate = (
        len(wins) / total * 100
        if total
        else 0.0
    )

    return {
        "trades": total,
        "wins": len(wins),
        "losses": len(losses),
        "open_at_end": sum(
            trade["outcome"] == "OPEN_AT_END"
            for trade in trades
        ),
        "win_rate_pct": win_rate,
        "net_pnl": final_balance - INITIAL_BALANCE,
        "profit_factor": profit_factor,
        "max_drawdown_pct": max_drawdown * 100,
        "initial_balance": INITIAL_BALANCE,
        "final_balance": final_balance,
    }


# ============================================================
# SAVE PER-SYMBOL FILES
# ============================================================

def save_symbol_results(
    symbol,
    signals,
    trades,
    metrics,
):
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


# ============================================================
# SAVE COMBINED REPORTS
# ============================================================

def save_combined_results(
    all_signals,
    all_trades,
    all_metrics,
):
    pd.DataFrame(all_signals).to_csv(
        OUTPUT_DIR / "all_signals.csv",
        index=False,
    )

    pd.DataFrame(all_trades).to_csv(
        OUTPUT_DIR / "all_trades.csv",
        index=False,
    )

    pd.DataFrame(all_metrics).to_csv(
        OUTPUT_DIR / "summary_by_symbol.csv",
        index=False,
    )

    closed = [
        trade for trade in all_trades
        if trade["outcome"] in (
            "WIN",
            "LOSS",
            "LOSS_BOTH_TOUCHED",
        )
    ]

    if not closed:
        print("No closed trades available for monthly reports.")
        return

    closed_df = pd.DataFrame(closed)

    closed_df["exit_time"] = pd.to_datetime(
        closed_df["exit_time"],
        utc=True,
    )

    closed_df["month"] = (
        closed_df["exit_time"].dt.strftime("%Y-%m")
    )

    monthly = (
        closed_df.groupby(["symbol", "month"])
        .agg(
            trades=("net_pnl", "count"),
            wins=("net_pnl", lambda values: (values > 0).sum()),
            net_pnl=("net_pnl", "sum"),
        )
        .reset_index()
    )

    monthly["win_rate_pct"] = (
        monthly["wins"]
        / monthly["trades"]
        * 100
    )

    monthly.to_csv(
        OUTPUT_DIR / "monthly_results.csv",
        index=False,
    )

    session_results = (
        closed_df.groupby(["symbol", "session"])
        .agg(
            trades=("net_pnl", "count"),
            wins=("net_pnl", lambda values: (values > 0).sum()),
            net_pnl=("net_pnl", "sum"),
        )
        .reset_index()
    )

    session_results["win_rate_pct"] = (
        session_results["wins"]
        / session_results["trades"]
        * 100
    )

    session_results.to_csv(
        OUTPUT_DIR / "session_results.csv",
        index=False,
    )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 72)
    print("FIRST RED CANDLE SESSION SHORT BACKTEST")
    print("=" * 72)

    print("Data source: XT USDT-M Futures")
    print("Timeframe:", TIMEFRAME)
    print("Start UTC:", START_TIME.isoformat())
    print("End UTC:", END_TIME.isoformat())
    print(
        "Range duration days:",
        (END_TIME - START_TIME).total_seconds() / 86400,
    )
    print("Expected candles per symbol:", EXPECTED_CANDLES)
    print("Symbols:", SYMBOLS)
    print("Direction: SHORT only")
    print("Signal rule: first candle + next 3 candles")
    print("Stop:", STOP_PERCENT * 100, "%")
    print("Target:", TARGET_PERCENT * 100, "%")
    print("RR:", RR)
    print("Initial balance per symbol:", INITIAL_BALANCE)
    print("Risk per trade:", RISK_PERCENT * 100, "%")
    print("Maximum leverage:", MAX_LEVERAGE)
    print("Taker fee per side:", TAKER_FEE * 100, "%")
    print("Slippage per side:", SLIPPAGE * 100, "%")
    print("Sunday sessions excluded")
    print("End safety margin:", END_SAFETY_MINUTES, "minutes")
    print("=" * 72)

    # Download and validate all symbols before running simulations.
    datasets = {}

    for symbol in SYMBOLS:
        datasets[symbol] = download_and_validate(symbol)

    print("\nALL SIX DATASETS VALIDATED.")
    print("Starting backtests...\n")

    all_signals = []
    all_trades = []
    all_metrics = []

    for symbol in SYMBOLS:
        print("\n" + "=" * 65)
        print("SIMULATING:", symbol.upper())
        print("=" * 65)

        df = datasets[symbol]

        signals = generate_signals(
            df,
            symbol,
        )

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

        print("Signals:", len(signals))

        for key, value in metrics.items():
            print(f"{key}: {value}")

    save_combined_results(
        all_signals,
        all_trades,
        all_metrics,
    )

    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)

    print(
        pd.DataFrame(all_metrics).to_string(index=False)
    )

    print("\nResults folder:", OUTPUT_DIR.resolve())
    print("BACKTEST FINISHED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
