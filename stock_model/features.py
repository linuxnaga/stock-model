"""Features known at the close of day t, and the direction of day t+1."""

import numpy as np
import pandas as pd


def make_features(prices: pd.DataFrame) -> pd.DataFrame:
    close, high, low = prices["close"], prices["high"], prices["low"]
    log_ret = np.log(close).diff()
    vol20 = log_ret.rolling(20).std()
    log_volume = np.log(prices["volume"].where(prices["volume"] > 0))
    gain = log_ret.clip(lower=0).rolling(14).mean()
    move = log_ret.abs().rolling(14).mean()

    out = pd.DataFrame(index=prices.index)
    for lag in range(5):
        out[f"ret_lag{lag}"] = log_ret.shift(lag) / vol20
    for days in (5, 20, 60):
        out[f"mom{days}"] = log_ret.rolling(days).sum() / (vol20 * np.sqrt(days))
    for days in (50, 200):
        out[f"sma_gap{days}"] = close / close.rolling(days).mean() - 1
    out["drawdown252"] = close / close.rolling(252).max() - 1
    out["log_vol20"] = np.log(vol20)
    out["vol_ratio"] = log_ret.rolling(5).std() / vol20
    out["range"] = np.log(high / low) / vol20
    out["close_in_range"] = ((close - low) / (high - low)).where(high > low, 0.5)
    out["rsi14"] = gain / move
    # Yahoo sometimes reports zero volume; treat such a day as normal instead of losing 20 days.
    recent = log_volume.rolling(20, min_periods=15)
    out["volume_z"] = ((log_volume - recent.mean()) / recent.std()).where(log_volume.notna(), 0.0)
    return out


def make_dataset(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return features and targets, both indexed by the day the forecast is made.

    `targets` holds the next session's date, its simple return and `up` (1 if positive).
    """
    features = make_features(prices).replace([np.inf, -np.inf], np.nan)
    targets = pd.DataFrame(index=prices.index)
    targets["target_date"] = pd.Series(prices.index, index=prices.index).shift(-1)
    targets["next_ret"] = prices["close"].shift(-1) / prices["close"] - 1
    targets["up"] = (targets["next_ret"] > 0).astype(int)
    keep = features.notna().all(axis=1) & targets["next_ret"].notna()
    return features[keep], targets[keep]
