"""Forecast the size of the next session's swing, whichever way the market goes.

The swing is the log of high over low, with the previous close counted as part of the day so that
overnight gaps are included. Everything is modelled in logs, where swings are close to normal.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from .evaluate import block_bootstrap_ci

BASELINES = ["train_mean", "same_as_today", "avg20", "ewma"]
HAR = ["day", "week", "month", "quarter", "down_move"]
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
    # Falls raise volatility more than rises do.
    out["down_move"] = (-ret).clip(lower=0) / np.exp(out["month"])
    out["ewma"] = swing.ewm(alpha=1 - EWMA_DECAY).mean()
    out["usual"] = swing.rolling(252).median()
    if "vix" in prices:
        out["log_vix"] = np.log(prices["vix"])
    return out


def make_dataset(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return features and targets, both indexed by the day the forecast is made."""
    features = make_features(prices)
    targets = pd.DataFrame(index=prices.index)
    targets["target_date"] = pd.Series(prices.index, index=prices.index).shift(-1)
    targets["log_swing"] = log_swing(prices).shift(-1)
    targets["usual"] = features["usual"]
    keep = features.notna().all(axis=1) & targets["log_swing"].notna()
    return features[keep], targets[keep]


def make_models(columns) -> dict:
    """Model name -> (estimator, feature columns)."""
    models = {"har": (LinearRegression(), HAR)}
    if "log_vix" in columns:
        models["har_vix"] = (LinearRegression(), [*HAR, "log_vix"])
    models["boosting"] = (
        HistGradientBoostingRegressor(
            learning_rate=0.03,
            max_iter=150,
            max_leaf_nodes=8,
            min_samples_leaf=100,
            l2_regularization=10.0,
            early_stopping=False,
            random_state=0,
        ),
        [c for c in [*HAR, "log_vix"] if c in columns],
    )
    return models


def forecast(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=test_x.index)
    out["train_mean"] = train_y.mean()
    out["same_as_today"] = test_x["day"]
    out["avg20"] = test_x["month"]
    out["ewma"] = test_x["ewma"]
    for name, (model, columns) in make_models(test_x.columns).items():
        out[name] = model.fit(train_x[columns], train_y).predict(test_x[columns])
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
    """Forecast day, the usual swing, and each forecaster's swing, as fractions of the price."""
    latest = make_features(prices).iloc[[-1]]
    if latest.isna().any(axis=None):
        raise ValueError("the latest day has missing features; cannot predict")
    features, targets = make_dataset(prices)
    row = np.expm1(np.exp(forecast(features, targets["log_swing"], latest).iloc[0]))
    return latest.index[0], float(np.expm1(np.exp(latest["usual"].iloc[0]))), row.to_dict()
