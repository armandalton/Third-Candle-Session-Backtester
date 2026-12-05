import pandas as pd

from datetime import timedelta

from config import (
    SESSIONS,
    TIMEFRAMES,
    DOJI_BODY_RATIO,
)


def candle_color(candle):
    open_price = float(candle["open"])
    close_price = float(candle["close"])

    high_price = float(candle["high"])
    low_price = float(candle["low"])

    candle_range = high_price - low_price
    body = abs(close_price - open_price)

    if candle_range <= 0:
        return "DOJI"

    if body / candle_range <= DOJI_BODY_RATIO:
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
    candle_end = (
        candle_start
        + pd.Timedelta(minutes=timeframe_minutes)
    )

    expected = pd.date_range(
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

    if not subset.index.equals(expected):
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


def get_session_start(
    local_date,
    session_config,
):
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
    Candle 3 decides unless it is a doji.

    If candle 3 is doji and candle 2 is not,
    candle 2 direction is used.

    If candles 2 and 3 are both dojis,
    candle 4 decides.
    """

    candle_2 = candles[1]
    candle_3 = candles[2]

    color_2 = candle_color(candle_2)
    color_3 = candle_color(candle_3)

    if color_3 == "GREEN":
        return "LONG", 3

    if color_3 == "RED":
        return "SHORT", 3

    if color_3 == "DOJI":

        if color_2 == "GREEN":
            return "LONG", 3

        if color_2 == "RED":
            return "SHORT", 3

        # Both candle 2 and candle 3 are dojis.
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
    if minute_data.empty:
        return pd.DataFrame()

    if timeframe not in TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe: {timeframe}"
        )

    minutes = TIMEFRAMES[timeframe]

    start = pd.Timestamp(start_time).tz_convert("UTC")
    end = pd.Timestamp(end_time).tz_convert("UTC")

    first_date = start.date() - timedelta(days=2)
    last_date = end.date() + timedelta(days=1)

    dates = pd.date_range(
        start=first_date,
        end=last_date,
        freq="D",
    )

    signals = []

    for session_name, session_config in SESSIONS.items():

        for date_timestamp in dates:

            session_start = get_session_start(
                date_timestamp.date(),
                session_config,
            )

            candles = []

            # First three candles are mandatory.
            for number in range(1, 4):

                candle_start = (
                    session_start
                    + pd.Timedelta(
                        minutes=(number - 1) * minutes
                    )
                )

                candle = build_session_candle(
                    minute_data,
                    candle_start,
                    minutes,
                )

                if candle is None:
                    break

                candles.append(candle)

            if len(candles) < 3:
                continue

            # Determine whether candle 4 is required.
            if (
                candle_color(candles[1]) == "DOJI"
                and candle_color(candles[2]) == "DOJI"
            ):

                candle_4_start = (
                    session_start
                    + pd.Timedelta(minutes=3 * minutes)
                )

                candle_4 = build_session_candle(
                    minute_data,
                    candle_4_start,
                    minutes,
                )

                if candle_4 is not None:
                    candles.append(candle_4)

            direction, signal_number = (
                get_signal_direction(candles)
            )

            if direction is None:
                continue

            signal_candle = candles[
                signal_number - 1
            ]

            signal_time = signal_candle["end_time"]

            if signal_time < start or signal_time >= end:
                continue

            signals.append({
                "symbol": symbol,
                "timeframe": timeframe,
                "session": session_name,
                "direction": direction,
                "signal_candle": signal_number,
                "signal_time": signal_time,
                "entry_time": signal_time,
                "session_start": session_start,
                "signal_open": signal_candle["open"],
                "signal_high": signal_candle["high"],
                "signal_low": signal_candle["low"],
                "signal_close": signal_candle["close"],
            })

    if not signals:
        return pd.DataFrame()

    result = pd.DataFrame(signals)

    result = result.drop_duplicates(
        subset=[
            "symbol",
            "timeframe",
            "session_start",
        ]
    )

    return result.sort_values(
        "entry_time"
    ).reset_index(drop=True)