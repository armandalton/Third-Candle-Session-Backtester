import os
import numpy as np
import pandas as pd

from config import (
    OUTPUT_DIR,
    INITIAL_CAPITAL,
)


def profit_factor(pnls):
    pnls = pd.Series(
        pnls,
        dtype=float,
    )

    gains = pnls[pnls > 0].sum()
    losses = abs(pnls[pnls < 0].sum())

    if losses == 0:
        return float("inf") if gains > 0 else 0.0

    return float(gains / losses)


def max_drawdown(equity_values):
    values = pd.Series(
        equity_values,
        dtype=float,
    )

    if values.empty:
        return 0.0

    peaks = values.cummax()

    drawdown = (
        (values - peaks)
        / peaks.replace(0, np.nan)
    ) * 100

    return abs(
        float(drawdown.min())
    )


def closed_trades(group):
    return group[
        group["status"].isin(["WIN", "LOSS"])
    ].copy().sort_values(
        "exit_time"
    )


def calculate_account_stats(group):
    """
    Calculate metrics for one independent account stream.
    """

    group = group.sort_values(
        "entry_time"
    )

    closed = closed_trades(group)

    open_count = int(
        (group["status"] == "OPEN").sum()
    )

    if closed.empty:

        return {
            "total_trades": len(group),
            "closed_trades": 0,
            "open_trades": open_count,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "net_pnl_usdt": 0.0,
            "final_equity": INITIAL_CAPITAL,
            "return_pct": 0.0,
            "profit_factor": 0.0,
            "average_r": 0.0,
            "total_r": 0.0,
            "max_drawdown_pct": 0.0,
        }

    pnls = closed["net_pnl_usdt"].astype(float)

    wins = int((pnls > 0).sum())
    losses = int((pnls <= 0).sum())

    net_pnl = float(pnls.sum())

    final_equity = (
        INITIAL_CAPITAL + net_pnl
    )

    win_rate = (
        wins / len(closed) * 100
    )

    r_values = closed["net_r"].dropna()

    equity = [INITIAL_CAPITAL]

    running = INITIAL_CAPITAL

    for pnl in pnls:
        running += float(pnl)
        equity.append(running)

    return {
        "total_trades": len(group),
        "closed_trades": len(closed),
        "open_trades": open_count,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate,
        "net_pnl_usdt": net_pnl,
        "final_equity": final_equity,
        "return_pct": (
            (final_equity / INITIAL_CAPITAL) - 1
        ) * 100,
        "profit_factor": profit_factor(pnls),
        "average_r": (
            float(r_values.mean())
            if not r_values.empty else 0.0
        ),
        "total_r": (
            float(r_values.sum())
            if not r_values.empty else 0.0
        ),
        "max_drawdown_pct": max_drawdown(equity),
    }


def create_summary(trades):
    rows = []

    if trades.empty:
        return pd.DataFrame()

    for (symbol, timeframe), group in trades.groupby(
        ["symbol", "timeframe"]
    ):

        stats = calculate_account_stats(group)

        stats["symbol"] = symbol
        stats["timeframe"] = timeframe

        rows.append(stats)

    result = pd.DataFrame(rows)

    columns = [
        "symbol",
        "timeframe",
        "total_trades",
        "closed_trades",
        "open_trades",
        "wins",
        "losses",
        "win_rate_pct",
        "net_pnl_usdt",
        "final_equity",
        "return_pct",
        "profit_factor",
        "average_r",
        "total_r",
        "max_drawdown_pct",
    ]

    return result[columns]


def create_session_analysis(trades):
    rows = []

    if trades.empty:
        return pd.DataFrame()

    for (
        symbol,
        timeframe,
        session,
    ), group in trades.groupby(
        ["symbol", "timeframe", "session"]
    ):

        closed = closed_trades(group)

        pnls = closed["net_pnl_usdt"].astype(float)

        wins = int((pnls > 0).sum())
        losses = int((pnls <= 0).sum())

        count = len(closed)

        rows.append({
            "symbol": symbol,
            "timeframe": timeframe,
            "session": session,
            "total_trades": len(group),
            "closed_trades": count,
            "open_trades": int(
                (group["status"] == "OPEN").sum()
            ),
            "wins": wins,
            "losses": losses,
            "win_rate_pct": (
                wins / count * 100
                if count else 0.0
            ),
            "net_pnl_usdt": float(pnls.sum()),
            "profit_factor": profit_factor(pnls),
            "average_r": (
                float(closed["net_r"].mean())
                if count else 0.0
            ),
        })

    return pd.DataFrame(rows)


def create_equity_curve(trades):
    rows = []

    if trades.empty:
        return pd.DataFrame()

    for (symbol, timeframe), group in trades.groupby(
        ["symbol", "timeframe"]
    ):

        group = closed_trades(group)

        equity = INITIAL_CAPITAL

        rows.append({
            "symbol": symbol,
            "timeframe": timeframe,
            "time": None,
            "equity": equity,
            "event": "START",
        })

        for _, trade in group.iterrows():

            equity += float(
                trade["net_pnl_usdt"]
            )

            rows.append({
                "symbol": symbol,
                "timeframe": timeframe,
                "time": trade["exit_time"],
                "equity": equity,
                "event": trade["exit_reason"],
            })

    return pd.DataFrame(rows)


def create_ranking(summary):
    if summary.empty:
        return pd.DataFrame()

    ranking = summary.copy()

    ranking = ranking[
        ranking["closed_trades"] > 0
    ]

    if ranking.empty:
        return ranking

    ranking = ranking.sort_values(
        by=[
            "net_pnl_usdt",
            "profit_factor",
            "win_rate_pct",
        ],
        ascending=[
            False,
            False,
            False,
        ],
    )

    ranking.insert(
        0,
        "rank",
        range(1, len(ranking) + 1),
    )

    return ranking


def create_report(
    trades,
    summary,
    sessions,
    start_time,
    end_time,
):
    lines = []

    lines.append("=" * 75)
    lines.append("THIRD CANDLE SESSION BACKTEST REPORT")
    lines.append("=" * 75)

    lines.append(f"Start UTC: {start_time}")
    lines.append(f"End UTC: {end_time}")
    lines.append(f"Initial capital per test: ${INITIAL_CAPITAL:.2f}")

    lines.append(
        "Each symbol/timeframe uses an independent account."
    )

    lines.append("")

    if trades.empty:

        lines.append("NO TRADES EXECUTED.")

    else:

        closed = trades[
            trades["status"].isin(["WIN", "LOSS"])
        ]

        opened = trades[
            trades["status"] == "OPEN"
        ]

        lines.append(
            f"Executed trades: {len(trades)}"
        )

        lines.append(
            f"Closed trades: {len(closed)}"
        )

        lines.append(
            f"Open trades: {len(opened)}"
        )

        if not closed.empty:

            wins = int(
                (closed["net_pnl_usdt"] > 0).sum()
            )

            lines.append(
                f"Pooled win rate: "
                f"{wins / len(closed) * 100:.2f}%"
            )

            lines.append(
                "Warning: pooled statistics combine "
                "independent tests and are not one portfolio."
            )

    lines.append("")
    lines.append("-" * 75)
    lines.append("SYMBOL / TIMEFRAME PERFORMANCE")
    lines.append("-" * 75)

    if summary.empty:
        lines.append("No results.")

    else:

        for _, row in summary.iterrows():

            pf = row["profit_factor"]

            pf_text = (
                "INF" if np.isinf(pf)
                else f"{pf:.2f}"
            )

            lines.append(
                f"{row['symbol']} | {row['timeframe']} | "
                f"Closed={int(row['closed_trades'])} | "
                f"Open={int(row['open_trades'])} | "
                f"WinRate={row['win_rate_pct']:.2f}% | "
                f"PnL=${row['net_pnl_usdt']:.2f} | "
                f"Final=${row['final_equity']:.2f} | "
                f"PF={pf_text} | "
                f"AvgR={row['average_r']:.2f} | "
                f"DD={row['max_drawdown_pct']:.2f}%"
            )

    lines.append("")
    lines.append("-" * 75)
    lines.append("SESSION PERFORMANCE")
    lines.append("-" * 75)

    if sessions.empty:
        lines.append("No session results.")

    else:

        for _, row in sessions.iterrows():

            pf = row["profit_factor"]

            pf_text = (
                "INF" if np.isinf(pf)
                else f"{pf:.2f}"
            )

            lines.append(
                f"{row['symbol']} | {row['timeframe']} | "
                f"{row['session']} | "
                f"Trades={int(row['closed_trades'])} | "
                f"WinRate={row['win_rate_pct']:.2f}% | "
                f"PnL=${row['net_pnl_usdt']:.2f} | "
                f"PF={pf_text}"
            )

    lines.append("")
    lines.append("=" * 75)
    lines.append("LIMITATIONS")
    lines.append("=" * 75)

    lines.append(
        "1. Funding payments are not included."
    )

    lines.append(
        "2. Slippage is modeled as a fixed percentage."
    )

    lines.append(
        "3. Stop gaps may cause losses above planned risk."
    )

    lines.append(
        "4. Each symbol/timeframe is an independent account."
    )

    lines.append(
        "5. Historical candle validation does not guarantee "
        "perfect exchange execution simulation."
    )

    lines.append(
        "6. Liquidation and maintenance-margin rules are not modeled."
    )

    lines.append(
        "7. Exchange minimum order size and quantity precision "
        "are not modeled."
    )

    return "\n".join(lines)


def save_outputs(
    trades,
    signals,
    quality,
    start_time,
    end_time,
):
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    summary = create_summary(trades)

    sessions = create_session_analysis(trades)

    equity = create_equity_curve(trades)

    ranking = create_ranking(summary)

    report = create_report(
        trades,
        summary,
        sessions,
        start_time,
        end_time,
    )

    trades.to_csv(
        os.path.join(OUTPUT_DIR, "trades.csv"),
        index=False,
    )

    signals.to_csv(
        os.path.join(OUTPUT_DIR, "signals.csv"),
        index=False,
    )

    quality.to_csv(
        os.path.join(OUTPUT_DIR, "data_quality.csv"),
        index=False,
    )

    summary.to_csv(
        os.path.join(OUTPUT_DIR, "summary.csv"),
        index=False,
    )

    sessions.to_csv(
        os.path.join(OUTPUT_DIR, "session_analysis.csv"),
        index=False,
    )

    equity.to_csv(
        os.path.join(OUTPUT_DIR, "equity_curve.csv"),
        index=False,
    )

    ranking.to_csv(
        os.path.join(OUTPUT_DIR, "symbol_ranking.csv"),
        index=False,
    )

    with open(
        os.path.join(OUTPUT_DIR, "report.txt"),
        "w",
        encoding="utf-8",
    ) as file:

        file.write(report)

    print("\n" + report)

    print("\nOUTPUT FILES:")
    print("trades.csv")
    print("signals.csv")
    print("data_quality.csv")
    print("summary.csv")
    print("session_analysis.csv")
    print("equity_curve.csv")
    print("symbol_ranking.csv")
    print("report.txt")