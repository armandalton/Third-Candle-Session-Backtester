# Third Candle Session Backtester

A Python backtesting system for a third-candle session strategy
using XT USDT-M Futures public market data.

## Features

- Tokyo, London and New York sessions
- Automatic daylight saving time handling
- 1m, 5m, 15m, 30m, 1h and 4h timeframes
- BTC, ETH, SOL, BNB, XRP and ADA
- 90-day historical backtest
- Risk-based position sizing
- Compounding account equity
- Taker fees and slippage
- Conservative same-candle SL/TP handling
- CSV and TXT reports

## Strategy Rules

1. Identify the official local opening time of each session.
2. Build candles from 1-minute exchange data.
3. Wait for the third session candle to close.
4. Green third candle = LONG.
5. Red third candle = SHORT.
6. If candle 3 is a doji and candle 2 is not a doji,
   use candle 2 direction.
7. If candles 2 and 3 are both dojis,
   wait for candle 4.
8. If candle 4 is also a doji, skip the trade.
9. Enter at the next available 1-minute candle open.

## Session Times

- Tokyo: 09:00 Asia/Tokyo
- London: 08:00 Europe/London
- New York: 09:30 America/New_York

Timezones automatically handle daylight saving changes.

## Risk Settings

- Initial Capital: $200
- Risk Per Trade: 3.5% of current equity
- Leverage: 10x
- Stop Loss: 1.01%
- Take Profit: 2.02%
- Risk/Reward: 1:2
- Taker Fee: 0.06% per side
- Slippage: 0.01% per side

## Position Sizing

Position quantity is calculated from the account risk budget.

The calculation includes:
- Expected stop-loss price movement
- Entry taker fee
- Exit taker fee
- Expected stop exit slippage

Leverage is used to calculate required margin.
It does not multiply trading profit or loss.

## Important Limitations

- Each symbol/timeframe combination starts with a separate $200 account.
- Results are not a combined six-coin portfolio.
- Funding payments are not included.
- Slippage is modeled as a fixed percentage.
- Gaps through stop-loss can cause losses above planned risk.
- Backtest results depend on historical data quality.
- The doji threshold is configurable in config.py.

## Output Files

The output directory contains:

- trades.csv
- summary.csv
- session_analysis.csv
- equity_curve.csv
- symbol_ranking.csv
- report.txt

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Run:

    python backtest.py

## Run on GitHub Actions

1. Open the repository.
2. Select Actions.
3. Select Third Candle Backtest.
4. Click Run workflow.
5. Wait for completion.
6. Download the artifact named:

   third-candle-backtest-results

## Data Source

XT USDT-M Futures public API:

https://fapi.xt.com

No API key is required for public candle data.
