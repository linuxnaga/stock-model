import numpy as np
import pandas as pd
import pytest

from stock_model import volatility
from stock_model.events import event_flags, holiday_flags, load_events, next_session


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
            "vix9d": np.where(np.arange(n) < 700, np.nan, 1700 * vol),
            "vix3m": 1500 * vol,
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
    assert scores.loc["full", "r2"] > 0.2
    assert scores.loc["full", "r2"] > scores.loc["train_mean", "r2"]


def test_works_without_vix():
    prices = fake_prices().drop(columns=["vix", "vix9d", "vix3m"])
    day, usual, forecasts = volatility.predict_next(prices)
    assert day == next_session(prices.index[-1])
    assert "har_vix" not in forecasts
    assert 0 < usual < 1 and all(0 < f < 1 for f in forecasts.values())


def test_event_flags_point_at_the_next_session():
    days = pd.DatetimeIndex(["2024-12-16", "2024-12-17", "2024-12-18", "2024-12-19"])
    assert list(event_flags(days)["fed"]) == [0, 1, 0, 0]


def test_report_on_a_closed_day_counts_for_the_next_session():
    days = pd.DatetimeIndex(["2023-04-05", "2023-04-06", "2023-04-10"])  # Good Friday was the 7th
    assert list(event_flags(days)["jobs"]) == [0, 1, 0]


def test_event_flags_are_missing_outside_the_list():
    days = pd.DatetimeIndex(["1990-01-02", "1990-01-03"])
    assert event_flags(days).isna().all(axis=None)


def test_surprise_closure_is_not_known_the_day_before():
    days = pd.DatetimeIndex(["2001-09-07", "2001-09-10", "2001-09-17"])
    assert list(holiday_flags(days)["after_break"]) == [0, 0, 0]


def test_event_list_is_complete():
    events = load_events()
    count = events.groupby([events["event"], events["date"].dt.year]).size()
    assert not events.duplicated().any()
    assert (count["fed"].drop([2020, 2027]) == 8).all()
    for report in ("cpi", "jobs"):  # one report was cancelled in the 2025 shutdown
        assert (count[report].drop([1994, 2025]) == 12).all()


def test_next_session_skips_holidays():
    assert next_session(pd.Timestamp("2026-12-24")) == pd.Timestamp("2026-12-28")
    assert next_session(pd.Timestamp("2026-04-02")) == pd.Timestamp("2026-04-06")
