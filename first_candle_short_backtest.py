
import time
import zipfile
import requests
import pandas as pd
import numpy as np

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
    "ada_usdt"
]

KLINE_URL = "https://fapi.xt.com/future/market/v1/public/q/kline"

DAYS = 90

# Fixed period to match the previous third-candle test.
END_TIME = pd.Timestamp(
    "2026-12-05 12:02:00",
    tz="UTC"
)

START_TIME = END_TIME - pd.Timedelta(days=DAYS)

EXPECTED_CANDLES = DAYS * 24 * 60

INITIAL_CAPITAL = 200.0
RISK_PERCENT = 0.035
LEVERAGE = 10.0

STOP_PERCENT = 0.0101

TARGETS = {
    "2R": 0.0202,
    "3R": 0.0303
}

FEE_RATE = 0.0006
SLIPPAGE_RATE = 0.0001

SESSIONS = {
    "Tokyo": {
        "timezone": "Asia/Tokyo",
        "hour": 9,
        "minute": 0
    },
    "London": {
        "timezone": "Europe/London",
        "hour": 8,
        "minute": 0
    },
    "NewYork": {
        "timezone": "America/New_York",
        "hour": 9,
        "minute": 30
    }
}

OUTPUT_DIR = Path("first_candle_results")
DATA_DIR = OUTPUT_DIR / "data"

OUTPUT_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


# ============================================================
# XT DATA DOWNLOAD
# ============================================================

def request_klines(symbol, start_ms, end_ms, limit=1500):

    params = {
        "symbol": symbol,
        "interval": "1m",
        "startTime": int(start_ms),
        "endTime": int(end_ms),
        "limit": limit
    }

    response = requests.get(
        KLINE_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    payload = response.json()

    if payload.get("returnCode") not in (0, "0", None):
        raise RuntimeError(
            f"{symbol}: API error: {payload}"
        )

    rows = payload.get("result")

    if not isinstance(rows, list):
        raise RuntimeError(
            f"{symbol}: invalid API response: {payload}"
        )

    return rows


def download_symbol(symbol):

    print(f"\nDownloading {symbol.upper()}")

    start_ms = int(START_TIME.timestamp() * 1000)
    end_ms = int(END_TIME.timestamp() * 1000)

    cursor = end_ms
    all_rows = []
    page_count = 0

    while cursor > start_ms:

        page_count += 1

        rows = request_klines(
            symbol,
            start_ms,
            cursor,
            limit=1500
        )

        if not rows:
            break

        all_rows.extend(rows)

        timestamps = [
            int(row["t"])
            for row in rows
            if row.get("t") is not None
        ]

        if not timestamps:
            raise RuntimeError(
                f"{symbol}: missing timestamps"
            )

        oldest = min(timestamps)

        if oldest >= cursor:
            raise RuntimeError(
                f"{symbol}: pagination failed"
            )

        cursor = oldest - 1

        print(
            f"Page {page_count}: "
            f"{len(all_rows)} candles collected"
        )

        time.sleep(0.08)

        if page_count > 200:
            raise RuntimeError(
                f"{symbol}: pagination limit reached"
            )

    df = pd.DataFrame(all_rows)

    required = ["t", "o", "h", "l", "c", "a"]

    for col in required:
        if col not in df.columns:
            raise RuntimeError(
                f"{symbol}: missing column {col}"
            )

    df = df[required].copy()

    df["timestamp"] = pd.to_datetime(
        pd.to_numeric(df["t"]),
        unit="ms",
        utc=True
    )

    for col in ["o", "h", "l", "c", "a"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.rename(columns={
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
        "a": "volume"
    })

    df = df[
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]
    ]

    df = df.sort_values("timestamp")
    df = df.drop_duplicates("timestamp")
    df = df.set_index("timestamp")

    df = df[
        (df.index >= START_TIME) &
        (df.index < END_TIME)
    ]

    validate_data(symbol, df)

    return df


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_data(symbol, df):

    expected_index = pd.date_range(
        start=START_TIME,
        periods=EXPECTED_CANDLES,
        freq="1min",
        tz="UTC"
    )

    if len(df) != EXPECTED_CANDLES:

        raise RuntimeError(
            f"{symbol}: expected {EXPECTED_CANDLES}, "
            f"received {len(df)} candles"
        )

    missing = expected_index.difference(df.index)
    unexpected = df.index.difference(expected_index)

    if len(missing) or len(unexpected):

        raise RuntimeError(
            f"{symbol}: timestamp error. "
            f"Missing={len(missing)}, "
            f"Unexpected={len(unexpected)}"
        )

    if df.isna().any().any():
        raise RuntimeError(
            f"{symbol}: NaN values"
        )

    values = df[
        ["open", "high", "low", "close", "volume"]
    ].values

    if not np.isfinite(values).all():
        raise RuntimeError(
            f"{symbol}: invalid numeric values"
        )

    prices = df[
        ["open", "high", "low", "close"]
    ]

    if (prices <= 0).any().any():
        raise RuntimeError(
            f"{symbol}: non-positive price"
        )

    invalid = (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) |
        (df["high"] < df["close"]) |
        (df["low"] > df["open"]) |
        (df["low"] > df["close"])
    )

    if invalid.any():
        raise RuntimeError(
            f"{symbol}: invalid OHLC"
        )

    print(
        f"VALIDATION PASS: {symbol.upper()} "
        f"{len(df)} candles"
    )


# ============================================================
# FIRST 5-MINUTE SESSION CANDLE SIGNALS
# ============================================================

def build_signals(symbol, df):

    signals = []

    for session_name, cfg in SESSIONS.items():

        local_time = df.index.tz_convert(
            cfg["timezone"]
        )

        candidates = df[
            (local_time.hour == cfg["hour"]) &
            (local_time.minute == cfg["minute"])
        ]

        for timestamp, first_minute in candidates.iterrows():

            # Exclude Sunday using UTC weekday.
            if timestamp.weekday() == 6:
                continue

            candle_times = pd.date_range(
                start=timestamp,
                periods=5,
                freq="1min",
                tz="UTC"
            )

            if not all(t in df.index for t in candle_times):
                continue

            five = df.loc[candle_times]

            candle_open = float(five.iloc[0]["open"])
            candle_close = float(five.iloc[-1]["close"])

            # Only red first 5-minute candles.
            if candle_close >= candle_open:
                continue

            entry_time = timestamp + pd.Timedelta(minutes=5)

            if entry_time not in df.index:
                continue

            entry_price = float(
                df.loc[entry_time, "open"]
            )

            signals.append({
                "symbol": symbol.upper(),
                "session": session_name,
                "signal_time": timestamp,
                "entry_time": entry_time,
                "candle_open": candle_open,
                "candle_close": candle_close,
                "entry_price": entry_price,
                "direction": "SHORT"
            })

    signals.sort(
        key=lambda x: x["entry_time"]
    )

    return signals


# ============================================================
# BACKTEST ENGINE
# ============================================================

def simulate_strategy(
    symbol,
    df,
    signals,
    rr_name,
    target_percent
):

    equity = INITIAL_CAPITAL
    peak_equity = equity
    max_drawdown = 0.0

    trades = []
    next_available_time = None

    for signal in signals:

        entry_time = signal["entry_time"]

        # One open position per symbol/account.
        if next_available_time is not None:

            if entry_time <= next_available_time:
                continue

        raw_entry = float(
            df.loc[entry_time, "open"]
        )

        # SHORT entry slippage.
        entry = raw_entry * (
            1 - SLIPPAGE_RATE
        )

        stop_price = raw_entry * (
            1 + STOP_PERCENT
        )

        target_price = raw_entry * (
            1 - target_percent
        )

        risk_cash = equity * RISK_PERCENT

        quantity = risk_cash / (
            raw_entry * STOP_PERCENT
        )

        # Leverage limit.
        max_notional = equity * LEVERAGE

        quantity = min(
            quantity,
            max_notional / raw_entry
        )

        if quantity <= 0:
            continue

        entry_notional = quantity * entry
        entry_fee = entry_notional * FEE_RATE

        exit_time = None
        exit_price_raw = None
        exit_reason = None

        future = df.loc[
            df.index >= entry_time
        ]

        for candle_time, candle in future.iterrows():

            high = float(candle["high"])
            low = float(candle["low"])

            hit_stop = high >= stop_price
            hit_target = low <= target_price

            # Conservative assumption.
            if hit_stop and hit_target:

                exit_time = candle_time
                exit_price_raw = stop_price
                exit_reason = "SL_BOTH_TOUCHED"
                break

            if hit_stop:

                exit_time = candle_time
                exit_price_raw = stop_price
                exit_reason = "SL"
                break

            if hit_target:

                exit_time = candle_time
                exit_price_raw = target_price
                exit_reason = "TP"
                break

        if exit_time is None:

            exit_time = df.index[-1]

            exit_price_raw = float(
                df.iloc[-1]["close"]
            )

            exit_reason = "OPEN_AT_END"

        # SHORT exit slippage.
        exit_price = exit_price_raw * (
            1 + SLIPPAGE_RATE
        )

        exit_notional = quantity * exit_price
        exit_fee = exit_notional * FEE_RATE

        gross_pnl = quantity * (
            entry - exit_price
        )

        fees = entry_fee + exit_fee
        net_pnl = gross_pnl - fees

        equity_before = equity
        equity += net_pnl

        peak_equity = max(
            peak_equity,
            equity
        )

        drawdown = (
            (peak_equity - equity) / peak_equity
            if peak_equity > 0 else 0
        )

        max_drawdown = max(
            max_drawdown,
            drawdown
        )

        trades.append({
            "symbol": symbol.upper(),
            "rr": rr_name,
            "session": signal["session"],
            "signal_time": signal["signal_time"],
            "entry_time": entry_time,
            "exit_time": exit_time,
            "direction": "SHORT",
            "entry_price": entry,
            "stop_price": stop_price,
            "target_price": target_price,
            "exit_price": exit_price,
            "exit_reason": exit_reason,
            "quantity": quantity,
            "equity_before": equity_before,
            "gross_pnl": gross_pnl,
            "fees": fees,
            "net_pnl": net_pnl,
            "equity_after": equity,
            "drawdown": drawdown
        })

        next_available_time = exit_time

        if exit_reason == "OPEN_AT_END":
            break

    return trades, equity, max_drawdown


# ============================================================
# STATISTICS
# ============================================================

def summarize(
    trades,
    symbol,
    rr_name,
    final_equity,
    max_dd
):

    df = pd.DataFrame(trades)

    if df.empty:

        return {
            "symbol": symbol.upper(),
            "rr": rr_name,
            "trades": 0,
            "closed_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0,
            "net_pnl": 0,
            "profit_factor": 0,
            "max_drawdown": max_dd * 100,
            "initial_equity": INITIAL_CAPITAL,
            "final_equity": final_equity
        }

    closed = df[
        df["exit_reason"] != "OPEN_AT_END"
    ]

    wins = int(
        (closed["net_pnl"] > 0).sum()
    )

    losses = int(
        (closed["net_pnl"] <= 0).sum()
    )

    gross_profit = closed.loc[
        closed["net_pnl"] > 0,
        "net_pnl"
    ].sum()

    gross_loss = abs(
        closed.loc[
            closed["net_pnl"] < 0,
            "net_pnl"
        ].sum()
    )

    pf = (
        gross_profit / gross_loss
        if gross_loss > 0 else np.inf
    )

    win_rate = (
        wins / len(closed) * 100
        if len(closed) else 0
    )

    return {
        "symbol": symbol.upper(),
        "rr": rr_name,
        "trades": len(df),
        "closed_trades": len(closed),
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 2),
        "net_pnl": round(df["net_pnl"].sum(), 2),
        "profit_factor": (
            round(pf, 3)
            if np.isfinite(pf)
            else "INF"
        ),
        "max_drawdown": round(
            max_dd * 100,
            2
        ),
        "initial_equity": INITIAL_CAPITAL,
        "final_equity": round(
            final_equity,
            2
        )
    }


# ============================================================
# SAVE OUTPUT FILES
# ============================================================

def save_reports(
    all_trades,
    all_summaries,
    all_signals
):

    trades_df = pd.DataFrame(all_trades)
    summary_df = pd.DataFrame(all_summaries)
    signals_df = pd.DataFrame(all_signals)

    trades_df.to_csv(
        OUTPUT_DIR / "all_trades.csv",
        index=False
    )

    summary_df.to_csv(
        OUTPUT_DIR / "summary_by_symbol.csv",
        index=False
    )

    signals_df.to_csv(
        OUTPUT_DIR / "all_signals.csv",
        index=False
    )

    comparison = []

    for rr in TARGETS:

        part = summary_df[
            summary_df["rr"] == rr
        ]

        comparison.append({
            "rr": rr,
            "total_trades": int(
                part["trades"].sum()
            ),
            "total_wins": int(
                part["wins"].sum()
            ),
            "total_losses": int(
                part["losses"].sum()
            ),
            "total_net_pnl": round(
                part["net_pnl"].sum(),
                2
            ),
            "combined_initial_capital": (
                INITIAL_CAPITAL * len(SYMBOLS)
            ),
            "combined_final_equity": round(
                part["final_equity"].sum(),
                2
            ),
            "worst_symbol_max_drawdown": part[
                "max_drawdown"
            ].max()
        })

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        OUTPUT_DIR / "rr_comparison.csv",
        index=False
    )

    if not trades_df.empty:

        trades_df["entry_time"] = pd.to_datetime(
            trades_df["entry_time"],
            utc=True
        )

        trades_df["exit_time"] = pd.to_datetime(
            trades_df["exit_time"],
            utc=True
        )

        trades_df["month"] = (
            trades_df["entry_time"].dt.strftime("%Y-%m")
        )

        monthly = trades_df.groupby(
            ["rr", "month"]
        ).agg(
            trades=("net_pnl", "count"),
            net_pnl=("net_pnl", "sum"),
            win_rate=(
                "net_pnl",
                lambda x: (x > 0).mean() * 100
            )
        ).reset_index()

        monthly.to_csv(
            OUTPUT_DIR / "monthly_performance.csv",
            index=False
        )

        session = trades_df.groupby(
            ["rr", "session"]
        ).agg(
            trades=("net_pnl", "count"),
            net_pnl=("net_pnl", "sum"),
            win_rate=(
                "net_pnl",
                lambda x: (x > 0).mean() * 100
            )
        ).reset_index()

        session.to_csv(
            OUTPUT_DIR / "session_performance.csv",
            index=False
        )

        trades_df["weekday"] = (
            trades_df["entry_time"].dt.day_name()
        )

        weekday = trades_df.groupby(
            ["rr", "weekday"]
        ).agg(
            trades=("net_pnl", "count"),
            net_pnl=("net_pnl", "sum"),
            win_rate=(
                "net_pnl",
                lambda x: (x > 0).mean() * 100
            )
        ).reset_index()

        weekday.to_csv(
            OUTPUT_DIR / "weekday_performance.csv",
            index=False
        )

    with open(
        OUTPUT_DIR / "report.txt",
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "FIRST SESSION CANDLE SHORT BACKTEST\n"
        )

        f.write("=" * 60 + "\n\n")

        f.write(
            f"Start UTC: {START_TIME}\n"
        )

        f.write(
            f"End UTC: {END_TIME}\n"
        )

        f.write(
            f"Period: {DAYS} days\n"
        )

        f.write(
            f"Symbols: {', '.join(SYMBOLS)}\n"
        )

        f.write(
            "Signal: First 5-minute candle RED => SHORT\n"
        )

        f.write(
            "Sunday: excluded (UTC)\n"
        )

        f.write(
            f"Stop: {STOP_PERCENT * 100:.3f}%\n"
        )

        f.write(
            f"Risk: {RISK_PERCENT * 100:.2f}%\n"
        )

        f.write(
            f"Leverage: {LEVERAGE}x\n"
        )

        f.write(
            f"Fee each side: {FEE_RATE * 100:.3f}%\n"
        )

        f.write(
            f"Slippage each side: {SLIPPAGE_RATE * 100:.3f}%\n"
        )

        f.write(
            "Independent $200 account per symbol.\n"
        )

        f.write(
            "Same signals used for 2R and 3R.\n\n"
        )

        f.write("COMPARISON\n")
        f.write(
            comparison_df.to_string(index=False)
        )

        f.write("\n\nBY SYMBOL\n")

        f.write(
            summary_df.to_string(index=False)
        )

        f.write(
            "\n\nLIMITATIONS:\n"
            "- Funding fees are not modeled.\n"
            "- Liquidation and maintenance margin are not modeled.\n"
            "- Contract quantity precision is not modeled.\n"
            "- Same-candle SL/TP collision assumes SL first.\n"
            "- Historical results do not guarantee future results.\n"
        )

    zip_path = Path(
        "first-candle-short-results.zip"
    )

    with zipfile.ZipFile(
        zip_path,
        "w",
        zipfile.ZIP_DEFLATED
    ) as z:

        for file in OUTPUT_DIR.rglob("*"):

            if file.is_file():

                z.write(
                    file,
                    file.relative_to(
                        OUTPUT_DIR.parent
                    )
                )

    print(
        "\nZIP CREATED:",
        zip_path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("FIRST CANDLE SHORT BACKTEST")
    print("=" * 60)

    print("Start UTC:", START_TIME)
    print("End UTC:", END_TIME)

    print(
        "Expected candles per symbol:",
        EXPECTED_CANDLES
    )

    all_trades = []
    all_summaries = []
    all_signals = []

    for symbol in SYMBOLS:

        df = download_symbol(symbol)

        df.to_csv(
            DATA_DIR / f"{symbol}_1m.csv"
        )

        signals = build_signals(
            symbol,
            df
        )

        all_signals.extend(signals)

        print(
            f"{symbol.upper()}: "
            f"{len(signals)} SHORT signals"
        )

        for rr_name, target_percent in TARGETS.items():

            trades, final_equity, max_dd = simulate_strategy(
                symbol,
                df,
                signals,
                rr_name,
                target_percent
            )

            all_trades.extend(trades)

            summary = summarize(
                trades,
                symbol,
                rr_name,
                final_equity,
                max_dd
            )

            all_summaries.append(summary)

            print(
                f"{symbol.upper()} {rr_name}: "
                f"Trades={summary['trades']} | "
                f"WR={summary['win_rate']}% | "
                f"PnL=${summary['net_pnl']} | "
                f"PF={summary['profit_factor']}"
            )

    save_reports(
        all_trades,
        all_summaries,
        all_signals
    )

    print("\nBACKTEST COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
