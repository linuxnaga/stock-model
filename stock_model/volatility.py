"""Forecast the size of the next session's swing, whichever way the market goes.

The swing is the log of high over low, with the previous close counted as part of the day so that
overnight gaps are included. Everything is modelled in logs, where swings are close to normal.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from .evaluate import block_bootstrap_ci
from .events import EVENTS, event_flags, holiday_flags, next_session

HAR = ["day", "week", "month", "quarter", "down_move"]
TREND = ["up_move", "trend5", "trend20", "drawdown60"]
VIX_CURVE = ["vix9d_gap", "vix3m_gap"]
HOLIDAYS = ["half_day", "year_end", "after_break"]
EVENTS_TODAY = [f"{event}_today" for event in EVENTS]
FULL = [*HAR, "log_vix", *VIX_CURVE, *EVENTS, *EVENTS_TODAY, *TREND, *HOLIDAYS]
MIN_KNOWN = 500  # training days a feature needs before the full model uses it
EWMA_DECAY = 0.8  # the best of 0.8 to 0.97 on 2005-2018, so that the baseline is a strong one
NOT_FORECASTS = ("target_date", "log_swing", "usual")


def log_swing(prices: pd.DataFrame) -> pd.Series:
    previous = prices["close"].shift(1)
    high = np.maximum(prices["high"], previous)
    low = np.minimum(prices["low"], previous)
    swing = np.log(high / low).where(previous.notna())
    return np.log(swing.where(swing > 0))


def make_features(prices: pd.DataFrame) -> pd.DataFrame:
    swing = log_swing(prices)
    ret = np.log(prices["close"]).diff()
    out = pd.DataFrame(index=prices.index)
    out["day"] = swing
    out["week"] = swing.rolling(5).mean()
    out["month"] = swing.rolling(20).mean()
    out["quarter"] = swing.rolling(60).mean()
    # Falls raise volatility more than rises do. Returns are measured against the usual recent swing.
    scale = np.exp(out["month"])
    out["down_move"] = (-ret).clip(lower=0) / scale
    out["up_move"] = ret.clip(lower=0) / scale
    out["trend5"] = ret.rolling(5).sum() / scale
    out["trend20"] = ret.rolling(20).sum() / scale
    out["drawdown60"] = np.log(prices["close"] / prices["close"].rolling(60).max()) / scale
    out["ewma"] = swing.ewm(alpha=1 - EWMA_DECAY).mean()
    out["usual"] = swing.rolling(252).median()
    for name in ("vix", "vix9d", "vix3m"):
        out[f"log_{name}"] = np.log(prices[name]) if name in prices else np.nan
    for name in ("vix9d", "vix3m"):
        # Positive for 9 days, or negative for 3 months, when the market expects trouble soon.
        out[f"{name}_gap"] = out.pop(f"log_{name}") - out["log_vix"]
    events = event_flags(prices.index)
    # A swing caused by today's event says less about tomorrow.
    return out.join([events, events.shift(1).add_suffix("_today"), holiday_flags(prices.index)])


def required(prices: pd.DataFrame) -> list[str]:
    """Features every row needs; the full model copes with the others being missing."""
    return [*HAR, *TREND, "ewma", "usual"] + (["log_vix"] if "vix" in prices else [])


def make_dataset(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return features and targets, both indexed by the day the forecast is made."""
    features = make_features(prices)
    targets = pd.DataFrame(index=prices.index)
    targets["target_date"] = pd.Series(prices.index, index=prices.index).shift(-1)
    targets["log_swing"] = log_swing(prices).shift(-1)
    targets["usual"] = features["usual"]
    keep = features[required(prices)].notna().all(axis=1) & targets["log_swing"].notna()
    return features[keep], targets[keep]


def fit_full(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> np.ndarray:
    """Linear model on every feature; a missing value becomes 0 plus a flag that it was missing."""
    columns = [c for c in FULL if train_x[c].notna().sum() >= MIN_KNOWN]
    imputer = SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True)
    model = make_pipeline(imputer, LinearRegression())
    return model.fit(train_x[columns], train_y).predict(test_x[columns])


def forecast(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=test_x.index)
    out["train_mean"] = train_y.mean()
    out["same_as_today"] = test_x["day"]
    out["avg20"] = test_x["month"]
    out["ewma"] = test_x["ewma"]
    if train_x["log_vix"].notna().all():
        columns = [*HAR, "log_vix"]
        out["har_vix"] = (
            LinearRegression().fit(train_x[columns], train_y).predict(test_x[columns])
        )
    out["full"] = fit_full(train_x, train_y, test_x)
    return out


def walk_forward(
    features: pd.DataFrame, targets: pd.DataFrame, first_test_year: int
) -> pd.DataFrame:
    """Out-of-sample forecasts, refitting once a year on everything known before that year."""
    years = targets["target_date"].dt.year
    parts = []
    for year in range(first_test_year, years.max() + 1):
        train, test = years < year, years == year
        if not test.any():
            continue
        if train.sum() < 500:
            raise ValueError(f"only {train.sum()} training days before {year}")
        predicted = forecast(features[train], targets.loc[train, "log_swing"], features[test])
        parts.append(targets[test].join(predicted))
    if not parts:
        raise ValueError(f"no data from {first_test_year} on")
    return pd.concat(parts)


def summarise(predictions: pd.DataFrame, baseline: str = "ewma") -> pd.DataFrame:
    """Score each forecaster.

    `error_cut` is the fall in mean squared log error against `baseline`, with a 95% interval.
    `big_day_acc` is how often it correctly calls a swing above the past year's median.
    """
    actual = predictions["log_swing"]
    big = actual > predictions["usual"]
    names = [c for c in predictions if c not in NOT_FORECASTS]
    base_loss = (actual - predictions[baseline]) ** 2
    rows = {}
    for name in names:
        error = actual - predictions[name]
        saved = (base_loss - error**2).to_numpy() / base_loss.mean()
        low, high = block_bootstrap_ci(saved)
        rows[name] = {
            "days": len(actual),
            "r2": 1 - (error**2).mean() / actual.var(ddof=0),
            "error_cut": saved.mean(),
            "ci_low": low,
            "ci_high": high,
            "median_miss": np.expm1(error.abs().median()),
            "big_day_acc": ((predictions[name] > predictions["usual"]) == big).mean(),
        }
    return pd.DataFrame(rows).T


def predict_next(prices: pd.DataFrame) -> tuple[pd.Timestamp, float, dict]:
    """The next session, the usual swing and each forecaster's swing, as fractions of the price."""
    latest = make_features(prices).iloc[[-1]]
    if latest[EVENTS].isna().any(axis=None):
        raise ValueError("the next session is outside the dates in events.csv; extend that file")
    curve = [f"{name}_gap" for name in ("vix9d", "vix3m") if name in prices]
    if latest[required(prices) + curve].isna().any(axis=None):
        raise ValueError("the latest day has missing features; cannot predict")
    features, targets = make_dataset(prices)
    row = np.expm1(np.exp(forecast(features, targets["log_swing"], latest).iloc[0]))
    return next_session(latest.index[0]), float(np.expm1(np.exp(latest["usual"].iloc[0]))), row.to_dict()
