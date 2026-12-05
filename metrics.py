import os
import numpy as np
import pandas as pd

from config import OUTPUT_DIR, INITIAL_CAPITAL


def calculate_profit_factor(pnls):
    """
    Profit Factor = total wins / absolute total losses.
    """

    pnls = pd.Series(pnls, dtype=float)

    gross_profit = pnls[pnls > 0].sum()
    gross_loss = abs(pnls[pnls < 0].sum())

    if gross_loss == 0:
        if gross_profit > 0:
            return float("inf")
        return 0.0

    return gross_profit / gross_loss


def calculate_max_drawdown(equity_values):
    """
    Calculate maximum drawdown as a percentage.
    """

    equity = pd.Series(
        equity_values,
        dtype=float
    )

    if equity.empty:
        return 0.0

    peaks = equity.cummax()

    drawdowns = (
        (equity - peaks)
        / peaks.replace(0, np.nan)
    ) * 100

    return abs(
        float(drawdowns.min())
    ) if not drawdowns.empty else 0.0


def summarize_group(group):
    """
    Summary statistics for a group of trades.
    """

    closed = group[
        group["status"].isin(["WIN", "LOSS"])
    ].copy()

    open_trades = group[
        group["status"] == "OPEN"
    ]

    if closed.empty:

        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "open_trades": len(open_trades),
            "win_rate_pct": 0.0,
            "net_pnl_usdt": 0.0,
            "return_pct": 0.0,
            "profit_factor": 0.0,
            "average_r": 0.0,
            "total_r": 0.0,
            "max_drawdown_pct": 0.0,
        }

    closed = closed.sort_values(
        "entry_time"
    )

    pnls = closed["net_pnl_usdt"].astype(float)

    wins = int((pnls > 0).sum())
    losses = int((pnls <= 0).sum())

    win_rate = (
        wins / len(closed) * 100
    )

    net_pnl = float(pnls.sum())

    starting_equity = float(
        closed.iloc[0]["equity_before"]
    )

    return_pct = (
        net_pnl / starting_equity * 100
        if starting_equity > 0
        else 0.0
    )

    r_values = closed["net_r"].dropna()

    equity_values = [starting_equity]

    running_equity = starting_equity

    for pnl in pnls:
        running_equity += float(pnl)
        equity_values.append(running_equity)

    return {
        "trades": len(closed),
        "wins": wins,
        "losses": losses,
        "open_trades": len(open_trades),
        "win_rate_pct": win_rate,
        "net_pnl_usdt": net_pnl,
        "return_pct": return_pct,
        "profit_factor": calculate_profit_factor(pnls),
        "average_r": float(r_values.mean()) if not r_values.empty else 0.0,
        "total_r": float(r_values.sum()) if not r_values.empty else 0.0,
        "max_drawdown_pct": calculate_max_drawdown(equity_values),
    }


def create_summary(trades):
    """
    Overall summary by symbol and timeframe.
    """

    rows = []

    if trades.empty:
        return pd.DataFrame()

    for (symbol, timeframe), group in trades.groupby(
        ["symbol", "timeframe"]
    ):

        stats = summarize_group(group)

        stats["symbol"] = symbol
        stats["timeframe"] = timeframe

        rows.append(stats)

    summary = pd.DataFrame(rows)

    if not summary.empty:

        summary = summary[
            [
                "symbol",
                "timeframe",
                "trades",
                "wins",
                "losses",
                "open_trades",
                "win_rate_pct",
                "net_pnl_usdt",
                "return_pct",
                "profit_factor",
                "average_r",
                "total_r",
                "max_drawdown_pct",
            ]
        ]

    return summary


def create_session_analysis(trades):
    """
    Session-level statistics.

    Drawdown is intentionally not reported here:
    each session is only a subset of the symbol/timeframe
    account's trade sequence.
    """

    rows = []

    if trades.empty:
        return pd.DataFrame()

    for (symbol, timeframe, session), group in trades.groupby(
        ["symbol", "timeframe", "session"]
    ):

        stats = summarize_group(group)

        rows.append({
            "symbol": symbol,
            "timeframe": timeframe,
            "session": session,
            "trades": stats["trades"],
            "wins": stats["wins"],
            "losses": stats["losses"],
            "open_trades": stats["open_trades"],
            "win_rate_pct": stats["win_rate_pct"],
            "net_pnl_usdt": stats["net_pnl_usdt"],
            "profit_factor": stats["profit_factor"],
            "average_r": stats["average_r"],
            "total_r": stats["total_r"],
        })

    return pd.DataFrame(rows)


def create_equity_curve(trades):
    """
    Create a separate equity curve for every
    symbol/timeframe combination.
    """

    rows = []

    if trades.empty:
        return pd.DataFrame()

    for (symbol, timeframe), group in trades.groupby(
        ["symbol", "timeframe"]
    ):

        group = group.sort_values(
            "entry_time"
        )

        equity = INITIAL_CAPITAL

        rows.append({
            "symbol": symbol,
            "timeframe": timeframe,
            "time": group.iloc[0]["entry_time"],
            "equity": equity,
            "event": "START",
        })

        for _, trade in group.iterrows():

            if trade["status"] == "OPEN":
                continue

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
    """
    Rank combinations by net profit,
    then Profit Factor and win rate.
    """

    if summary.empty:
        return pd.DataFrame()

    ranking = summary.copy()

    ranking = ranking[
        ranking["trades"] > 0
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
        range(1, len(ranking) + 1)
    )

    return ranking


def format_report(summary, session_analysis, trades):
    """
    Build a readable TXT report.
    """

    lines = []

    lines.append("=" * 70)
    lines.append("THIRD CANDLE SESSION BACKTEST REPORT")
    lines.append("=" * 70)

    lines.append(
        f"Initial capital per test: ${INITIAL_CAPITAL:.2f}"
    )

    lines.append(
        f"Total recorded trades: {len(trades)}"
    )

    if not trades.empty:

        closed = trades[
            trades["status"].isin(["WIN", "LOSS"])
        ]

        open_trades = trades[
            trades["status"] == "OPEN"
        ]

        lines.append(
            f"Closed trades: {len(closed)}"
        )

        lines.append(
            f"Open trades: {len(open_trades)}"
        )

        if not closed.empty:

            wins = int(
                (closed["net_pnl_usdt"] > 0).sum()
            )

            win_rate = (
                wins / len(closed) * 100
            )

            lines.append(
                f"Combined recorded win rate: {win_rate:.2f}%"
            )

            lines.append(
                "Note: combined figures pool independent "
                "symbol/timeframe tests and are not one portfolio."
            )

    lines.append("")
    lines.append("-" * 70)
    lines.append("SYMBOL / TIMEFRAME RESULTS")
    lines.append("-" * 70)

    if summary.empty:
        lines.append("No closed trades.")

    else:

        for _, row in summary.iterrows():

            lines.append(
                f"{row['symbol']} | {row['timeframe']} | "
                f"Trades: {int(row['trades'])} | "
                f"Win rate: {row['win_rate_pct']:.2f}% | "
                f"Net PnL: ${row['net_pnl_usdt']:.2f} | "
                f"PF: {row['profit_factor']:.2f} | "
                f"Avg R: {row['average_r']:.2f} | "
                f"Max DD: {row['max_drawdown_pct']:.2f}%"
            )

    lines.append("")
    lines.append("-" * 70)
    lines.append("SESSION RESULTS")
    lines.append("-" * 70)

    if session_analysis.empty:
        lines.append("No session trades.")

    else:

        for _, row in session_analysis.iterrows():

            lines.append(
                f"{row['symbol']} | {row['timeframe']} | "
                f"{row['session']} | "
                f"Trades: {int(row['trades'])} | "
                f"Win rate: {row['win_rate_pct']:.2f}% | "
                f"Net PnL: ${row['net_pnl_usdt']:.2f} | "
                f"PF: {row['profit_factor']:.2f}"
            )

    lines.append("")
    lines.append("=" * 70)
    lines.append("IMPORTANT LIMITATIONS")
    lines.append("=" * 70)

    lines.append(
        "1. Each symbol/timeframe combination uses its own "
        "$200 starting balance."
    )

    lines.append(
        "2. These results are not a combined multi-asset portfolio."
    )

    lines.append(
        "3. Funding payments are not included."
    )

    lines.append(
        "4. Slippage is modeled as a fixed percentage."
    )

    lines.append(
        "5. Gaps through stop-loss can exceed the planned risk."
    )

    lines.append(
        "6. Results depend on the quality and completeness "
        "of downloaded exchange candles."
    )

    return "\n".join(lines)


def save_outputs(trades):
    """
    Save all output files.
    """

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    trades_path = os.path.join(
        OUTPUT_DIR,
        "trades.csv"
    )

    summary_path = os.path.join(
        OUTPUT_DIR,
        "summary.csv"
    )

    session_path = os.path.join(
        OUTPUT_DIR,
        "session_analysis.csv"
    )

    equity_path = os.path.join(
        OUTPUT_DIR,
        "equity_curve.csv"
    )

    ranking_path = os.path.join(
        OUTPUT_DIR,
        "symbol_ranking.csv"
    )

    report_path = os.path.join(
        OUTPUT_DIR,
        "report.txt"
    )

    trades.to_csv(
        trades_path,
        index=False
    )

    summary = create_summary(
        trades
    )

    session_analysis = create_session_analysis(
        trades
    )

    equity_curve = create_equity_curve(
        trades
    )

    ranking = create_ranking(
        summary
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    session_analysis.to_csv(
        session_path,
        index=False
    )

    equity_curve.to_csv(
        equity_path,
        index=False
    )

    ranking.to_csv(
        ranking_path,
        index=False
    )

    report = format_report(
        summary,
        session_analysis,
        trades,
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("\n" + report)

    print("\nOUTPUT FILES SAVED:")
    print(trades_path)
    print(summary_path)
    print(session_path)
    print(equity_path)
    print(ranking_path)
    print(report_path)