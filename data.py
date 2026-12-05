import os
import time
import requests
import pandas as pd

from config import (
    BASE_URL,
    KLINE_ENDPOINT,
    API_LIMIT,
    REQUEST_TIMEOUT,
    MAX_RETRIES,
    CACHE_DIR,
)


def timestamp_to_milliseconds(value):
    """
    Convert pandas timestamp to Unix milliseconds.
    """

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")

    return int(timestamp.timestamp() * 1000)


def normalize_timestamp(value):
    """
    XT timestamps may be in seconds or milliseconds.
    Normalize them to milliseconds.
    """

    value = int(value)

    if value < 100_000_000_000:
        value *= 1000

    return value


def request_page(symbol, start_ms, end_ms):
    """
    Request one page of 1-minute candles.
    """

    url = BASE_URL + KLINE_ENDPOINT

    params = {
        "symbol": symbol,
        "interval": "1m",
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": API_LIMIT,
    }

    headers = {
        "Content-Type": "application/x-www-form-urlencoded"
    }

    last_error = None

    for attempt in range(MAX_RETRIES):

        try:

            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            payload = response.json()

            if payload.get("returnCode") != 0:
                raise RuntimeError(
                    f"XT API error: {payload}"
                )

            result = payload.get("result")

            if not isinstance(result, list):
                raise RuntimeError(
                    f"Unexpected XT response: {payload}"
                )

            return result

        except Exception as exc:

            last_error = exc

            wait_time = min(
                2 ** attempt,
                20
            )

            print(
                f"Request failed for {symbol}. "
                f"Retry {attempt + 1}/{MAX_RETRIES}. "
                f"Waiting {wait_time}s. Error: {exc}"
            )

            time.sleep(wait_time)

    raise RuntimeError(
        f"Failed to download {symbol}: {last_error}"
    )


def parse_candles(rows):
    """
    Convert XT candle objects into a DataFrame.
    """

    parsed = []

    for row in rows:

        try:

            timestamp = normalize_timestamp(
                row["t"]
            )

            parsed.append({
                "timestamp": timestamp,
                "open": float(row["o"]),
                "high": float(row["h"]),
                "low": float(row["l"]),
                "close": float(row["c"]),
                "volume": float(row.get("a", 0)),
                "turnover": float(row.get("v", 0)),
            })

        except (KeyError, TypeError, ValueError):
            continue

    if not parsed:
        return pd.DataFrame()

    df = pd.DataFrame(parsed)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        utc=True,
    )

    df = df.drop_duplicates(
        subset=["timestamp"]
    )

    df = df.sort_values(
        "timestamp"
    )

    df = df.set_index(
        "timestamp"
    )

    return df


def download_ohlcv(symbol, start_time, end_time):
    """
    Download historical 1-minute candles
    using XT pagination.
    """

    start_ms = timestamp_to_milliseconds(
        start_time
    )

    end_ms = timestamp_to_milliseconds(
        end_time
    )

    all_rows = []

    cursor = start_ms

    while cursor < end_ms:

        rows = request_page(
            symbol,
            cursor,
            end_ms,
        )

        if not rows:
            break

        all_rows.extend(rows)

        timestamps = []

        for row in rows:

            if "t" in row:
                timestamps.append(
                    normalize_timestamp(row["t"])
                )

        if not timestamps:
            break

        newest_timestamp = max(timestamps)

        next_cursor = newest_timestamp + 60_000

        if next_cursor <= cursor:
            break

        cursor = next_cursor

        print(
            f"{symbol}: downloaded "
            f"{len(all_rows)} candles..."
        )

        # Small delay to avoid unnecessary API pressure.
        time.sleep(0.10)

        if len(rows) < API_LIMIT:
            break

    df = parse_candles(all_rows)

    if df.empty:
        raise RuntimeError(
            f"No candles returned for {symbol}"
        )

    start = pd.Timestamp(start_time)

    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")

    end = pd.Timestamp(end_time)

    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    else:
        end = end.tz_convert("UTC")

    df = df[
        (df.index >= start)
        & (df.index < end)
    ]

    df = df.sort_index()

    return df


def fetch_ohlcv(symbol, start_time, end_time):
    """
    Download and cache historical data.
    """

    os.makedirs(
        CACHE_DIR,
        exist_ok=True
    )

    start_ms = timestamp_to_milliseconds(
        start_time
    )

    end_ms = timestamp_to_milliseconds(
        end_time
    )

    cache_name = (
        f"{symbol}_{start_ms}_{end_ms}_1m.csv"
    )

    cache_path = os.path.join(
        CACHE_DIR,
        cache_name
    )

    if os.path.exists(cache_path):

        print(
            f"Loading cache: {cache_path}"
        )

        df = pd.read_csv(
            cache_path,
            index_col=0,
            parse_dates=True,
        )

        df.index = pd.to_datetime(
            df.index,
            utc=True,
        )

        return df.sort_index()

    print(
        f"Downloading {symbol} from XT..."
    )

    df = download_ohlcv(
        symbol,
        start_time,
        end_time,
    )

    df.to_csv(cache_path)

    print(
        f"Saved {len(df)} candles for {symbol}"
    )

    return df