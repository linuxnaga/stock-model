"""Load daily S&P 500 prices: high, low, close, volume and, where available, VIX closes."""

import json
import time
import urllib.parse
import urllib.request

import pandas as pd

COLUMNS = ["high", "low", "close", "volume"]
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"
NEW_YORK = "America/New_York"
# Expected volatility over the next 30 days, 9 days (from 2011) and 3 months (from 2006).
VIX_SYMBOLS = {"vix": "^VIX", "vix9d": "^VIX9D", "vix3m": "^VIX3M"}


def parse_yahoo(payload: dict, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Convert a Yahoo chart response, dropping a session that has not closed yet."""
    result = payload["chart"]["result"][0]
    stamps = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(NEW_YORK)
    quote = result["indicators"]["quote"][0]
    frame = pd.DataFrame({c: quote[c] for c in COLUMNS}, index=stamps.normalize().tz_localize(None))
    now = (now or pd.Timestamp.now(tz="UTC")).tz_convert(NEW_YORK)
    if now.hour < 17:
        frame = frame[frame.index < now.normalize().tz_localize(None)]
    return clean(frame)


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[[c for c in [*COLUMNS, *VIX_SYMBOLS] if c in frame]].astype(float).dropna(subset=["high", "low", "close"])
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame.index.name = "date"
    if frame.empty:
        raise ValueError("no price rows")
    if (frame[["high", "low", "close"]] <= 0).any().any():
        raise ValueError("prices must be positive")
    return frame


def load_yahoo(start: str = "1990-01-01", symbol: str = "^GSPC") -> pd.DataFrame:
    query = urllib.parse.urlencode(
        {
            "period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
            "period2": int(time.time()),
            "interval": "1d",
        }
    )
    request = urllib.request.Request(
        f"{YAHOO_URL}{urllib.parse.quote(symbol)}?{query}", headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return parse_yahoo(json.load(response))


def load_arch() -> pd.DataFrame:
    """Offline sample shipped with the `arch` package: 1999 to 2018."""
    import arch.data.sp500

    return clean(arch.data.sp500.load().rename(columns=str.lower))


def load_csv(path: str) -> pd.DataFrame:
    """CSV with date, high, low, close, volume and optionally vix, vix9d and vix3m columns."""
    frame = pd.read_csv(path).rename(columns=str.lower)
    return clean(frame.set_index(pd.to_datetime(frame.pop("date"))))


def load(source: str) -> pd.DataFrame:
    if source == "yahoo":
        prices = load_yahoo()
        for name, symbol in VIX_SYMBOLS.items():
            closes = load_yahoo(symbol=symbol)["close"].reindex(prices.index)
            # Carry the last close over a short gap, but never pass off an old one as the latest.
            prices[name] = closes.ffill(limit=3)
            prices.loc[prices.index[-1], name] = closes.iloc[-1]
        return prices
    if source == "arch":
        return load_arch()
    return load_csv(source)
