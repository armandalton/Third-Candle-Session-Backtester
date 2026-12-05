import pandas as pd

from datetime import timedelta

from config import (
    SESSIONS,
    TIMEFRAMES,
    DOJI_BODY_RATIO,
)


def candle_color(candle):
    """
    Return GREEN, RED or DOJI.
    """

    open_price = float(candle["open"])
    close_price = float(candle["close"])

    high_price = float(candle["high"])
    low_price = float(candle["low"])

    candle_range = high_price - low_price
    body = abs(close_price - open_price)

    if candle_range <= 0:
        return "DOJI"

    body_ratio = body / candle_range

    if body_ratio <= DOJI_BODY_RATIO:
        return "DOJI"

    if close_price > open_price:
        return "GREEN"

    if close_price < open_price:
        return "RED"

    return "DOJI"


def build_session_candle(
    minute_data,
    candle_start,
    timeframe_minutes,
):
    """
    Build one session-anchored candle
    from complete 1-minute candles.

    Reject incomplete candles and missing minutes.
    """

    candle_end = (
        candle_start
        + pd.Timedelta(minutes=timeframe_minutes)
    )

    expected_index = pd.date_range(
        start=candle_start,
        periods=timeframe_minutes,
        freq="min",
        tz="UTC",
    )

    subset = minute_data[
        (minute_data.index >= candle_start)
        & (minute_data.index < candle_end)
    ]

    if len(subset) != timeframe_minutes:
        return None

    if not subset.index.equals(expected_index):
        return None

    return {
        "open": float(subset.iloc[0]["open"]),
        "high": float(subset["high"].max()),
        "low": float(subset["low"].min()),
        "close": float(subset.iloc[-1]["close"]),
        "volume": float(subset["volume"].sum()),
        "start_time": candle_start,
        "end_time": candle_end,
    }


def get_session_start(local_date, session_config):
    """
    Get the exact UTC start of a session.
    ZoneInfo timezone names automatically handle DST.
    """

    timezone = session_config["timezone"]

    local_start = pd.Timestamp(
        year=local_date.year,
        month=local_date.month,
        day=local_date.day,
        hour=session_config["hour"],
        minute=session_config["minute"],
        tz=timezone,
    )

    return local_start.tz_convert("UTC")


def get_signal_direction(candles):
    """
    Determine signal direction from candle 3,
    candle 2 or candle 4 according to the rules.

    Returns:
        direction, signal_candle_number
    """

    candle_2 = candles[1]
    candle_3 = candles[2]

    color_2 = candle_color(candle_2)
    color_3 = candle_color(candle_3)

    # Normal case: candle 3 decides.
    if color_3 == "GREEN":
        return "LONG", 3

    if color_3 == "RED":
        return "SHORT", 3

    # Candle 3 is a doji, candle 2 is not.
    if color_3 == "DOJI" and color_2 == "GREEN":
        return "LONG", 3

    if color_3 == "DOJI" and color_2 == "RED":
        return "SHORT", 3

    # Candle 2 and candle 3 are both dojis.
    # Wait for candle 4.
    if color_2 == "DOJI" and color_3 == "DOJI":

        if len(candles) < 4:
            return None, None

        color_4 = candle_color(candles[3])

        if color_4 == "GREEN":
            return "LONG", 4

        if color_4 == "RED":
            return "SHORT", 4

        return None, None

    return None, None


def generate_signals(
    minute_data,
    symbol,
    timeframe,
    start_time,
    end_time,
):
    """
    Generate one signal per session opening
    for the requested timeframe.
    """

    if minute_data.empty:
        return pd.DataFrame()

    if timeframe not in TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe: {timeframe}"
        )

    timeframe_minutes = TIMEFRAMES[timeframe]

    start_time = pd.Timestamp(start_time)
    end_time = pd.Timestamp(end_time)

    if start_time.tzinfo is None:
        start_time = start_time.tz_localize("UTC")
    else:
        start_time = start_time.tz_convert("UTC")

    if end_time.tzinfo is None:
        end_time = end_time.tz_localize("UTC")
    else:
        end_time = end_time.tz_convert("UTC")

    # Include nearby local dates because
    # session times differ from UTC dates.
    first_date = (
        start_time.date() - timedelta(days=2)
    )

    last_date = (
        end_time.date() + timedelta(days=1)
    )

    local_dates = pd.date_range(
        start=first_date,
        end=last_date,
        freq="D",
    )

    signals = []

    for session_name, session_config in SESSIONS.items():

        for date_timestamp in local_dates:

            local_date = date_timestamp.date()

            session_start = get_session_start(
                local_date,
                session_config,
            )

            # First three candles are required.
            # Candle 4 is needed only for the double-doji case.
            candles = []

            for candle_number in range(1, 5):

                candle_start = (
                    session_start
                    + pd.Timedelta(
                        minutes=(
                            (candle_number - 1)
                            * timeframe_minutes
                        )
                    )
                )

                candle = build_session_candle(
                    minute_data,
                    candle_start,
                    timeframe_minutes,
                )

                if candle is None:
                    break

                candles.append(candle)

            if len(candles) < 3:
                continue

            direction, signal_candle_number = (
                get_signal_direction(candles)
            )

            if direction is None:
                continue

            signal_candle = candles[
                signal_candle_number - 1
            ]

            signal_time = signal_candle["end_time"]

            # Do not use a signal outside the requested period.
            if signal_time < start_time:
                continue

            if signal_time >= end_time:
                continue

            entry_time = signal_time

            signals.append({

                "symbol": symbol,
                "timeframe": timeframe,
                "session": session_name,

                "direction": direction,

                "signal_candle": signal_candle_number,

                "signal_time": signal_time,
                "entry_time": entry_time,

                "signal_open": signal_candle["open"],
                "signal_high": signal_candle["high"],
                "signal_low": signal_candle["low"],
                "signal_close": signal_candle["close"],

                "session_start": session_start,

            })

    if not signals:
        return pd.DataFrame()

    result = pd.DataFrame(signals)

    result = result.drop_duplicates(
        subset=[
            "symbol",
            "timeframe",
            "session",
            "session_start",
        ]
    )

    result = result.sort_values(
        "entry_time"
    )

    return result.reset_index(drop=True)