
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
    REQUEST_DELAY_SECONDS,
    CACHE_DIR,
)

from validation import (
    validate_ohlcv,
    DataValidationError,
)


# =========================================================
# TIME HELPERS
# =========================================================

def to_utc(value):
    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")

    return timestamp


def to_milliseconds(value):
    return int(to_utc(value).timestamp() * 1000)


def normalize_timestamp(value):
    value = int(value)

    if value < 100_000_000_000:
        value *= 1000

    return value


# =========================================================
# HTTP SESSION
# =========================================================

def create_session():
    session = requests.Session()

    session.headers.update({
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "ThirdCandleBacktester/3.0",
    })

    return session


# =========================================================
# XT API REQUEST
# =========================================================

def request_page(
    session,
    symbol,
    start_ms,
    end_ms,
):
    url = BASE_URL + KLINE_ENDPOINT

    params = {
        "symbol": symbol,
        "interval": "1m",
        "startTime": int(start_ms),
        "endTime": int(end_ms),
        "limit": min(int(API_LIMIT), 1500),
    }

    last_error = None

    for attempt in range(MAX_RETRIES):

        try:

            response = session.get(
                url,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )

            if response.status_code == 429:
                raise RuntimeError(
                    "XT rate limit: HTTP 429"
                )

            response.raise_for_status()

            payload = response.json()

            if not isinstance(payload, dict):
                raise RuntimeError(
                    "XT returned an invalid JSON object."
                )

            if str(payload.get("returnCode")) != "0":
                raise RuntimeError(
                    f"XT API error: {payload}"
                )

            rows = payload.get("result")

            if not isinstance(rows, list):
                raise RuntimeError(
                    f"Invalid result format: {payload}"
                )

            return rows

        except Exception as exc:

            last_error = exc

            wait = min(
                2 ** attempt,
                60,
            )

            print(
                f"[RETRY] {symbol} | "
                f"{attempt + 1}/{MAX_RETRIES} | "
                f"{exc} | wait={wait}s"
            )

            if attempt < MAX_RETRIES - 1:
                time.sleep(wait)

    raise RuntimeError(
        f"XT request failed for {symbol}: {last_error}"
    )


# =========================================================
# PARSE API RESPONSE
# =========================================================

def parse_rows(rows):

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

        except (
            KeyError,
            TypeError,
            ValueError,
        ):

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


# =========================================================
# FULL HISTORICAL DOWNLOAD
# BACKWARD PAGINATION
# =========================================================

def download_ohlcv(
    symbol,
    start_time,
    end_time,
):
    """
    Download the entire requested 1-minute range.

    Pagination direction:
        Newest candles -> Older candles.

    Each next request uses the oldest timestamp
    received in the previous page.

    Short pages do not mean the download is complete.

    Final validation requires every expected minute.
    """

    start = to_utc(start_time)
    end = to_utc(end_time)

    start_ms = to_milliseconds(start)

    # End time is exclusive.
    end_ms = to_milliseconds(end) - 1

    session = create_session()

    all_pages = []

    # Begin at the end of the requested period.
    cursor_end_ms = end_ms

    previous_oldest_ms = None

    total_downloaded = 0

    page_number = 0

    try:

        while cursor_end_ms >= start_ms:

            page_number += 1

            rows = request_page(
                session,
                symbol,
                start_ms,
                cursor_end_ms,
            )

            if not rows:

                raise DataValidationError(
                    f"{symbol}: XT returned an empty page "
                    f"before reaching the beginning of "
                    f"the requested period. "
                    f"Page={page_number}, "
                    f"Cursor={pd.to_datetime(cursor_end_ms, unit='ms', utc=True)}"
                )

            page = parse_rows(rows)

            if page.empty:

                raise DataValidationError(
                    f"{symbol}: API returned rows "
                    f"but none could be parsed. "
                    f"Page={page_number}"
                )

            # Keep only the requested time range.
            page = page[
                (page.index >= start)
                & (page.index < end)
            ]

            if page.empty:

                raise DataValidationError(
                    f"{symbol}: page contains no candles "
                    f"inside the requested range. "
                    f"Page={page_number}"
                )

            page = page.sort_index()

            oldest_ms = int(
                page.index.min().timestamp() * 1000
            )

            newest_ms = int(
                page.index.max().timestamp() * 1000
            )

            # Ensure that each page moves backward.
            if previous_oldest_ms is not None:

                if oldest_ms >= previous_oldest_ms:

                    raise DataValidationError(
                        f"{symbol}: backward pagination "
                        f"did not advance. "
                        f"Previous oldest={previous_oldest_ms}, "
                        f"current oldest={oldest_ms}, "
                        f"page={page_number}"
                    )

            all_pages.append(page)

            total_downloaded += len(page)

            previous_oldest_ms = oldest_ms

            print(
                f"[DOWNLOAD] {symbol} | "
                f"page={page_number} | "
                f"candles={len(page)} | "
                f"total={total_downloaded} | "
                f"oldest={page.index.min()} | "
                f"newest={page.index.max()}"
            )

            # We have reached the beginning.
            if oldest_ms <= start_ms:
                break

            # Move the next request backward.
            # Adding 1 ms allows the boundary candle
            # to be included regardless of whether
            # XT treats endTime as inclusive or exclusive.
            next_cursor_end_ms = oldest_ms + 1

            if next_cursor_end_ms >= cursor_end_ms:

                raise DataValidationError(
                    f"{symbol}: pagination cursor "
                    f"failed to move backward."
                )

            cursor_end_ms = next_cursor_end_ms

            time.sleep(
                REQUEST_DELAY_SECONDS
            )

    finally:

        session.close()

    if not all_pages:

        raise DataValidationError(
            f"{symbol}: no historical data downloaded."
        )

    # Combine every downloaded page.
    df = pd.concat(
        all_pages
    )

    # Remove overlapping boundary candles.
    df = df[
        ~df.index.duplicated(keep="last")
    ]

    df = df.sort_index()

    df = df[
        (df.index >= start)
        & (df.index < end)
    ]

    # Mandatory full-period validation.
    quality = validate_ohlcv(
        df,
        symbol,
        start,
        end,
    )

    print(
        f"[VALIDATION PASS] {symbol} | "
        f"expected={quality['expected_candles']} | "
        f"actual={quality['actual_candles']} | "
        f"missing={quality['missing_candles']}"
    )

    return df


# =========================================================
# CACHE
# =========================================================

def cache_path(
    symbol,
    start_time,
    end_time,
):

    start_ms = to_milliseconds(start_time)
    end_ms = to_milliseconds(end_time)

    filename = (
        f"{symbol}_{start_ms}_{end_ms}_1m.csv"
    )

    return os.path.join(
        CACHE_DIR,
        filename,
    )


# =========================================================
# FETCH DATA
# =========================================================

def fetch_ohlcv(
    symbol,
    start_time,
    end_time,
):

    os.makedirs(
        CACHE_DIR,
        exist_ok=True,
    )

    path = cache_path(
        symbol,
        start_time,
        end_time,
    )

    # Try existing cache first.
    if os.path.exists(path):

        print(
            f"[CACHE] Checking {symbol}"
        )

        try:

            df = pd.read_csv(
                path,
                index_col=0,
                parse_dates=True,
            )

            df.index = pd.to_datetime(
                df.index,
                utc=True,
            )

            df = df.sort_index()

            quality = validate_ohlcv(
                df,
                symbol,
                start_time,
                end_time,
            )

            print(
                f"[CACHE PASS] {symbol} | "
                f"{quality['actual_candles']} candles"
            )

            return df

        except Exception as exc:

            print(
                f"[CACHE INVALID] {symbol}: {exc}"
            )

            os.remove(path)

    # Download fresh historical data.
    print(
        f"[DOWNLOAD START] {symbol}"
    )

    df = download_ohlcv(
        symbol,
        start_time,
        end_time,
    )

    # Save only fully validated data.
    df.to_csv(path)

    print(
        f"[DOWNLOAD COMPLETE] {symbol} | "
        f"candles={len(df)} | "
        f"from={df.index.min()} | "
        f"to={df.index.max()}"
    )

    return df
