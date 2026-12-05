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

from validation import validate_ohlcv, DataValidationError


def to_utc(value):
    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")

    return timestamp


def to_milliseconds(value):
    return int(
        to_utc(value).timestamp() * 1000
    )


def normalize_timestamp(value):
    value = int(value)

    # Convert seconds to milliseconds if needed.
    if value < 100_000_000_000:
        value *= 1000

    return value


def create_session():
    session = requests.Session()

    session.headers.update({
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "ThirdCandleBacktester/2.0",
    })

    return session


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
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": API_LIMIT,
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
                    "XT returned a non-object response."
                )

            if str(payload.get("returnCode")) != "0":
                raise RuntimeError(
                    f"XT returnCode error: {payload}"
                )

            rows = payload.get("result")

            if not isinstance(rows, list):
                raise RuntimeError(
                    f"Unexpected XT result format: {payload}"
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

            time.sleep(wait)

    raise RuntimeError(
        f"XT request failed for {symbol}: {last_error}"
    )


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


def download_ohlcv(
    symbol,
    start_time,
    end_time,
):
    """
    Download the entire requested range.

    Pagination is based on the newest timestamp
    actually received, not on the number of rows.

    A short page does NOT mean the download is complete.
    """

    start = to_utc(start_time)
    end = to_utc(end_time)

    start_ms = to_milliseconds(start)

    # End time is exclusive.
    end_ms = to_milliseconds(end) - 1

    session = create_session()

    all_pages = []

    cursor_ms = start_ms

    previous_newest = None

    while cursor_ms <= end_ms:

        rows = request_page(
            session,
            symbol,
            cursor_ms,
            end_ms,
        )

        if not rows:

            raise DataValidationError(
                f"{symbol}: XT returned an empty page "
                f"before the requested range was complete. "
                f"Cursor={pd.to_datetime(cursor_ms, unit='ms', utc=True)}"
            )

        page = parse_rows(rows)

        if page.empty:

            raise DataValidationError(
                f"{symbol}: XT returned rows but none "
                f"could be parsed."
            )

        page = page[
            (page.index >= start)
            & (page.index < end)
        ]

        if page.empty:

            raise DataValidationError(
                f"{symbol}: page contains no candles "
                f"inside the requested range."
            )

        newest_ms = int(
            page.index.max().timestamp() * 1000
        )

        oldest_ms = int(
            page.index.min().timestamp() * 1000
        )

        if previous_newest is not None:

            if newest_ms <= previous_newest:

                raise DataValidationError(
                    f"{symbol}: pagination did not advance. "
                    f"Previous newest={previous_newest}, "
                    f"current newest={newest_ms}"
                )

        all_pages.append(page)

        previous_newest = newest_ms

        print(
            f"[DOWNLOAD] {symbol} | "
            f"page candles={len(page)} | "
            f"total rows={sum(len(x) for x in all_pages)} | "
            f"latest={page.index.max()}"
        )

        # Move one minute beyond the newest received candle.
        next_cursor = newest_ms + 60_000

        if next_cursor <= cursor_ms:

            raise DataValidationError(
                f"{symbol}: pagination cursor failed to advance."
            )

        cursor_ms = next_cursor

        if cursor_ms > end_ms:
            break

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    session.close()

    if not all_pages:
        raise DataValidationError(
            f"{symbol}: no data downloaded."
        )

    df = pd.concat(
        all_pages
    )

    df = df[~df.index.duplicated(keep="last")]

    df = df.sort_index()

    df = df[
        (df.index >= start)
        & (df.index < end)
    ]

    # This is the final and mandatory full-range check.
    validate_ohlcv(
        df,
        symbol,
        start,
        end,
    )

    return df


def cache_path(symbol, start_time, end_time):
    start_ms = to_milliseconds(start_time)
    end_ms = to_milliseconds(end_time)

    filename = (
        f"{symbol}_{start_ms}_{end_ms}_1m.csv"
    )

    return os.path.join(
        CACHE_DIR,
        filename,
    )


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

            validate_ohlcv(
                df,
                symbol,
                start_time,
                end_time,
            )

            print(
                f"[CACHE] Valid cache: "
                f"{len(df)} candles"
            )

            return df

        except Exception as exc:

            print(
                f"[CACHE INVALID] {symbol}: {exc}"
            )

            os.remove(path)

    print(
        f"[DOWNLOAD START] {symbol}"
    )

    df = download_ohlcv(
        symbol,
        start_time,
        end_time,
    )

    # Save only after successful full validation.
    df.to_csv(path)

    print(
        f"[DOWNLOAD COMPLETE] {symbol} | "
        f"{len(df)} candles | "
        f"{df.index.min()} -> {df.index.max()}"
    )

    return df