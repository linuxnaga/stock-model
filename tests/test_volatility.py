import numpy as np
import pandas as pd
import pytest

from stock_model import volatility


def fake_prices(n=1600, seed=0):
    """Prices whose volatility drifts slowly, so that it can be forecast."""
    rng = np.random.default_rng(seed)
    log_vol = np.zeros(n)
    for i in range(1, n):
        log_vol[i] = 0.98 * log_vol[i - 1] + rng.normal(0, 0.15)
    vol = 0.01 * np.exp(log_vol)
    close = 1000 * np.exp(np.cumsum(vol * rng.normal(size=n)))
    return pd.DataFrame(
        {
            "high": close * np.exp(vol * rng.uniform(0.1, 1, n)),
            "low": close * np.exp(-vol * rng.uniform(0.1, 1, n)),
            "close": close,
            "volume": 1e9,
            "vix": 1600 * vol,
        },
        index=pd.bdate_range("2010-01-01", periods=n, name="date"),
    )


def test_swing_includes_the_overnight_gap():
    prices = pd.DataFrame({"high": [101.0, 112.0], "low": [99.0, 110.0], "close": [100.0, 111.0]})
    assert np.exp(volatility.log_swing(prices).iloc[1]) == pytest.approx(np.log(112 / 100))


def test_features_do_not_use_future_prices():
    prices = fake_prices()
    changed = prices.copy()
    changed.iloc[1000:] *= 3
    pd.testing.assert_frame_equal(
        volatility.make_features(prices).iloc[:1000], volatility.make_features(changed).iloc[:1000]
    )


def test_walk_forward_ignores_data_after_the_test_year():
    prices = fake_prices()
    full = volatility.walk_forward(*volatility.make_dataset(prices), 2014)
    cut = volatility.walk_forward(*volatility.make_dataset(prices[prices.index.year <= 2014]), 2014)
    pd.testing.assert_frame_equal(full[full["target_date"].dt.year == 2014], cut)


def test_forecast_finds_persistent_volatility():
    scores = volatility.summarise(
        volatility.walk_forward(*volatility.make_dataset(fake_prices()), 2014)
    )
    assert scores.loc["har", "r2"] > 0.2
    assert scores.loc["har", "r2"] > scores.loc["train_mean", "r2"]


def test_works_without_vix():
    prices = fake_prices().drop(columns="vix")
    day, usual, forecasts = volatility.predict_next(prices)
    assert day == prices.index[-1]
    assert "har_vix" not in forecasts
    assert 0 < usual < 1 and all(0 < f < 1 for f in forecasts.values())
