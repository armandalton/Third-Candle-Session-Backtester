# Third Candle Session Backtester

A Python backtesting system for a third-candle session strategy
using XT USDT-M Futures public market data.

## Supported Symbols

- BTC_USDT
- ETH_USDT
- SOL_USDT
- BNB_USDT
- XRP_USDT
- ADA_USDT

## Supported Timeframes

- 1m
- 5m
- 15m
- 30m
- 1h
- 4h

All strategy candles are built from validated 1-minute data.

## Backtest Period

Default: 90 days.

The system requires complete 1-minute historical data.

If any expected candle is missing, duplicated, invalid,
or outside the requested range, the backtest stops.

Incomplete datasets are never silently accepted.

## Session Times

- Tokyo: 09:00 Asia/Tokyo
- London: 08:00 Europe/London
- New York: 09:30 America/New_York

Timezone rules automatically handle daylight saving time.

## Strategy

1. Identify each session opening.
2. Build session candles from 1-minute data.
3. Wait for the third session candle to close.
4. Green candle 3 = LONG.
5. Red candle 3 = SHORT.
6. If candle 3 is a doji and candle 2 is not,
   use candle 2 direction.
7. If candles 2 and 3 are both dojis,
   wait for candle 4.
8. If candle 4 is also a doji, skip the trade.
9. Enter at the next available 1-minute candle open.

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

Position size is calculated from the account risk budget.

The calculation includes:
- Expected stop-loss movement
- Entry taker fee
- Exit taker fee
- Expected stop exit slippage

Leverage is used to calculate required margin.
It does not multiply trading PnL.

## Data Validation

Before the strategy runs, the system checks:

- Expected candle count
- First and last timestamps
- Missing minutes
- Duplicate timestamps
- Unexpected timestamps
- Missing values
- Invalid OHLC prices
- Negative volume

All six symbols must pass validation before simulation starts.

## Independent Accounts

Each symbol/timeframe combination starts with a separate
$200 account.

Results are not a combined six-coin portfolio.

## Limitations

- Funding payments are not included.
- Liquidation and maintenance-margin rules are not modeled.
- Exchange minimum order sizes and quantity precision
  are not modeled.
- Slippage is a fixed assumption.
- Gaps through stop-loss can exceed planned risk.
- Historical backtests cannot guarantee future performance.

## Output Files

- trades.csv
- signals.csv
- data_quality.csv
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

## GitHub Actions

1. Open the repository.
2. Select Actions.
3. Select Third Candle Backtest.
4. Click Run workflow.
5. Wait for completion.
6. Download the artifact:

   third-candle-backtest-results

## Data Source

XT USDT-M Futures public API:

https://fapi.xt.com

No API key is required for public candle data.