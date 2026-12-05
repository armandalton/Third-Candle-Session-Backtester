# ==========================================
# EXCHANGE
# ==========================================

BASE_URL = "https://fapi.xt.com"
KLINE_ENDPOINT = "/future/market/v1/public/q/kline"

# ==========================================
# SYMBOLS
# ==========================================

SYMBOLS = [
    "btc_usdt",
    "eth_usdt",
    "sol_usdt",
    "bnb_usdt",
    "xrp_usdt",
    "ada_usdt",
]

# ==========================================
# TIMEFRAMES
# All strategy candles are built from 1m data.
# ==========================================

TIMEFRAMES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
}

# ==========================================
# BACKTEST PERIOD
# ==========================================

DAYS_BACK = 90

# Reject data if even one expected minute is missing.
STRICT_DATA_VALIDATION = True

# ==========================================
# SESSIONS
# ==========================================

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

# ==========================================
# STRATEGY
# ==========================================

STOP_LOSS_PCT = 0.0101
RISK_REWARD = 2.0

# Doji if body / full candle range <= 10%.
DOJI_BODY_RATIO = 0.10

# ==========================================
# CAPITAL AND RISK
# ==========================================

INITIAL_CAPITAL = 200.0
RISK_PER_TRADE = 0.035
LEVERAGE = 10.0

# ==========================================
# FEES AND SLIPPAGE
# ==========================================

# Taker fee per side.
FEE_RATE = 0.0006

# Assumed adverse slippage per side.
SLIPPAGE_RATE = 0.0001

# ==========================================
# DATA
# ==========================================

API_LIMIT = 1500
REQUEST_TIMEOUT = 30
MAX_RETRIES = 6

# A small delay between pages.
REQUEST_DELAY_SECONDS = 0.15

CACHE_DIR = "data_cache"

# ==========================================
# EXECUTION
# ==========================================

# If SL and TP are both touched in one 1m candle,
# assume SL happened first.
CONSERVATIVE_SAME_CANDLE_EXIT = True

# One open position at a time per symbol/timeframe.
ALLOW_OVERLAPPING_TRADES = False

# ==========================================
# OUTPUT
# ==========================================

OUTPUT_DIR = "output"