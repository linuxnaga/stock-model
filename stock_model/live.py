"""A record of real forecasts: written before the session opens, and scored after it closes."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import volatility

FORECASTERS = ["ewma", "har_vix", "full"]
COLUMNS = ["target_date", "made_at_utc", "data_through", "usual", *FORECASTERS, "actual"]
OPEN = pd.Timedelta(hours=9, minutes=30)
MIN_SCORED = 20


def read_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"made_at_utc": str, "data_through": str, "target_date": str})


def add_forecast(log: pd.DataFrame, prices: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Add the forecast for the next session. An existing forecast is never changed."""
    day, usual, forecasts = volatility.predict_next(prices)
    target = f"{day:%Y-%m-%d}"
    if target in set(log["target_date"]):
        return log
    if now >= (day + OPEN).tz_localize("America/New_York"):
        raise ValueError(f"too late to forecast {target}: prices end {prices.index[-1]:%Y-%m-%d}")
    row = {
        "target_date": target,
        "made_at_utc": f"{now.tz_convert('UTC'):%Y-%m-%dT%H:%M:%SZ}",
        "data_through": f"{prices.index[-1]:%Y-%m-%d}",
        "usual": round(usual, 6),
        **{name: round(forecasts[name], 6) for name in FORECASTERS},
        "actual": np.nan,
    }
    new = pd.DataFrame([row], columns=COLUMNS)
    return new if log.empty else pd.concat([log, new], ignore_index=True)


def fill_actuals(log: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Fill in the swing of each closed session once, leaving earlier results alone."""
    swing = np.expm1(np.exp(volatility.log_swing(prices))).round(6)
    swing.index = swing.index.strftime("%Y-%m-%d")
    actual = log["actual"].astype(float)
    return log.assign(actual=actual.fillna(log["target_date"].map(swing)))


def update(path: Path, prices: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Save finished results first, so that a failed forecast does not lose them."""
    log = fill_actuals(read_log(path), prices)
    if not log.empty:
        log.to_csv(path, index=False)
    log = add_forecast(log, prices, now)
    log.to_csv(path, index=False)
    return log


def score(log: pd.DataFrame) -> str:
    done = log[log["actual"].astype(float) > 0]
    if len(done) < MIN_SCORED:
        return f"{len(done)} forecasts scored so far; scores start at {MIN_SCORED}."
    logs = np.log(np.log1p(done[["usual", *FORECASTERS, "actual"]].astype(float)))
    table = volatility.summarise(logs.rename(columns={"actual": "log_swing"}))
    span = f"{done['target_date'].iloc[0]} to {done['target_date'].iloc[-1]}"
    return f"Live forecasts {span}\n{table.round(4).to_string()}"
