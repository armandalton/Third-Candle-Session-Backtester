import pandas as pd


class DataValidationError(Exception):
    pass


def validate_ohlcv(
    df,
    symbol,
    start_time,
    end_time,
):
    """
    Validate the complete 1-minute dataset.

    Expected interval:
        [start_time, end_time)

    end_time is exclusive.
    """

    if df is None or df.empty:
        raise DataValidationError(
            f"{symbol}: dataset is empty."
        )

    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataValidationError(
            f"{symbol}: index is not DatetimeIndex."
        )

    if df.index.tz is None:
        raise DataValidationError(
            f"{symbol}: timestamps are not timezone-aware."
        )

    df = df.sort_index()

    if df.index.has_duplicates:
        duplicates = df.index[
            df.index.duplicated()
        ]

        raise DataValidationError(
            f"{symbol}: duplicate timestamps found. "
            f"Examples: {list(duplicates[:5])}"
        )

    start = pd.Timestamp(start_time).tz_convert("UTC")
    end = pd.Timestamp(end_time).tz_convert("UTC")

    expected = pd.date_range(
        start=start,
        end=end - pd.Timedelta(minutes=1),
        freq="min",
        tz="UTC",
    )

    actual = df.index

    if actual[0] != expected[0]:
        raise DataValidationError(
            f"{symbol}: first candle mismatch. "
            f"Expected {expected[0]}, got {actual[0]}"
        )

    if actual[-1] != expected[-1]:
        raise DataValidationError(
            f"{symbol}: last candle mismatch. "
            f"Expected {expected[-1]}, got {actual[-1]}"
        )

    missing = expected.difference(actual)
    unexpected = actual.difference(expected)

    if len(missing) > 0:
        raise DataValidationError(
            f"{symbol}: {len(missing)} missing 1m candles. "
            f"First missing timestamps: "
            f"{list(missing[:10])}"
        )

    if len(unexpected) > 0:
        raise DataValidationError(
            f"{symbol}: unexpected timestamps found. "
            f"Examples: {list(unexpected[:10])}"
        )

    required_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    for column in required_columns:

        if column not in df.columns:
            raise DataValidationError(
                f"{symbol}: missing column {column}"
            )

        if df[column].isna().any():
            raise DataValidationError(
                f"{symbol}: NaN values in {column}"
            )

    for column in required_columns:

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise DataValidationError(
                f"{symbol}: non-numeric values in {column}"
            )

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise DataValidationError(
            f"{symbol}: non-positive price found."
        )

    invalid_ohlc = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
    )

    if invalid_ohlc.any():
        raise DataValidationError(
            f"{symbol}: invalid OHLC candle found."
        )

    if (df["volume"] < 0).any():
        raise DataValidationError(
            f"{symbol}: negative volume found."
        )

    return {
        "symbol": symbol,
        "expected_candles": len(expected),
        "actual_candles": len(actual),
        "missing_candles": len(missing),
        "unexpected_candles": len(unexpected),
        "first_candle": str(actual[0]),
        "last_candle": str(actual[-1]),
        "status": "PASS",
    }
