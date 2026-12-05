
# =========================
# EXCHANGE
# =========================

BASE_URL = "https://fapi.xt.com"
KLINE_ENDPOINT = "/future/market/v1/public/q/kline"

# =========================
# SYMBOLS
# =========================

SYMBOLS = [
    "btc_usdt",
    "eth_usdt",
    "sol_usdt",
    "bnb_usdt",
    "xrp_usdt",
    "ada_usdt",
]

# =========================
# TIMEFRAMES
# =========================

TIMEFRAMES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
}

# =========================
# BACKTEST
# =========================

DAYS_BACK = 90

# =========================
# SESSIONS
# =========================

SESSIONS = {
    "TOKYO": {
        "timezone": "Asia/Tokyo",
        "hour": 9,
        "minute": 0,
    },
    "LONDON": {
        "timezone": "Europe/London",
        "hour": 8,
        "minute": 0,
    },
    "NEW_YORK": {
        "timezone": "America/New_York",
        "hour": 9,
        "minute": 30,
    },
}

# =========================
# STRATEGY
# =========================

STOP_LOSS_PCT = 0.0101
RISK_REWARD = 2.0
DOJI_BODY_RATIO = 0.10

# =========================
# CAPITAL & RISK
# =========================

INITIAL_CAPITAL = 200.0

# Risk 3.5% of current equity per trade.
RISK_PER_TRADE = 0.035

# Selected leverage.
LEVERAGE = 10.0

# =========================
# XT FUTURES FEES
# =========================

# Standard account, taker entry and exit.
FEE_RATE = 0.0006

# Conservative execution assumption.
SLIPPAGE_RATE = 0.0001

# =========================
# DATA
# =========================

BASE_INTERVAL = "1m"
API_LIMIT = 1500
REQUEST_TIMEOUT = 30
MAX_RETRIES = 5

CACHE_DIR = "data_cache"

# =========================
# OUTPUT
# =========================

OUTPUT_DIR = "output"

# =========================
# EXECUTION
# =========================

CONSERVATIVE_SAME_CANDLE_EXIT = True

ALLOW_OVERLAPPING_TRADES = False
