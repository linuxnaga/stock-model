import numpy as np
import pandas as pd
import pytest

from stock_model import live
from tests.test_volatility import fake_prices


@pytest.fixture(scope="module")
def prices():
    frame = fake_prices(1200)
    frame.index = pd.bdate_range("2021-01-04", periods=1200, name="date")
    return frame


def evening(prices, i):
    return (prices.index[i] + pd.Timedelta(hours=18)).tz_localize("America/New_York")


def test_forecast_is_saved_once_then_scored(tmp_path, prices):
    path = tmp_path / "log.csv"
    first = live.update(path, prices[:-1], evening(prices, -2))
    assert np.isnan(first["actual"].iloc[0])
    again = live.update(path, prices[:-1], evening(prices, -2) + pd.Timedelta(hours=3))
    assert len(again) == 1 and again["made_at_utc"].iloc[0] == first["made_at_utc"].iloc[0]

    after = live.update(path, prices, evening(prices, -1))
    assert len(after) == 2
    assert after["full"].iloc[0] == first["full"].iloc[0]
    last, previous = prices.iloc[-1], prices["close"].iloc[-2]
    swing = max(last["high"], previous) / min(last["low"], previous) - 1
    assert after["actual"].iloc[0] == pytest.approx(swing, abs=1e-6)


def test_late_forecast_is_refused_but_results_are_kept(tmp_path, prices):
    path = tmp_path / "log.csv"
    live.update(path, prices[:-1], evening(prices, -2))
    with pytest.raises(ValueError, match="too late"):
        live.update(path, prices, evening(prices, -1) + pd.Timedelta(days=5))
    log = live.read_log(path)
    assert len(log) == 1 and log["actual"].iloc[0] > 0


def test_missing_latest_vix_is_refused(tmp_path, prices):
    broken = prices.copy()
    broken.loc[broken.index[-1], "vix9d"] = np.nan
    with pytest.raises(ValueError, match="missing features"):
        live.update(tmp_path / "log.csv", broken, evening(prices, -1))


def test_score_waits_for_enough_days():
    n = live.MIN_SCORED
    swing = np.linspace(0.005, 0.03, n)
    log = pd.DataFrame({"target_date": [f"d{i}" for i in range(n)], "usual": 0.01, "actual": swing})
    log = log.assign(ewma=0.012, har_vix=swing * 1.1, full=swing * 1.01)
    assert live.score(log[:-1]).startswith(f"{n - 1} forecasts")
    assert "full" in live.score(log)
