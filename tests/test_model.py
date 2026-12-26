import numpy as np
import pandas as pd
import pytest

from stock_model.data import parse_yahoo
from stock_model.evaluate import summarise, walk_forward
from stock_model.features import make_dataset, make_features


def fake_prices(n=1600, seed=0):
    rng = np.random.default_rng(seed)
    close = 1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    spread = rng.uniform(0.001, 0.01, n)
    return pd.DataFrame(
        {
            "high": close * (1 + spread),
            "low": close * (1 - spread),
            "close": close,
            "volume": rng.uniform(1e9, 2e9, n),
        },
        index=pd.bdate_range("2010-01-01", periods=n, name="date"),
    )


def test_features_do_not_use_future_prices():
    prices = fake_prices()
    changed = prices.copy()
    changed.iloc[1000:] *= 3
    before = make_features(prices).iloc[:1000]
    after = make_features(changed).iloc[:1000]
    pd.testing.assert_frame_equal(before, after)


def test_a_day_without_volume_drops_no_days():
    prices = fake_prices()
    expected = len(make_dataset(prices)[0])
    prices.iloc[1000, prices.columns.get_loc("volume")] = 0
    assert len(make_dataset(prices)[0]) == expected


def test_target_is_the_next_session():
    prices = fake_prices()
    _, targets = make_dataset(prices)
    day = targets.index[10]
    i = prices.index.get_loc(day)
    assert targets.loc[day, "target_date"] == prices.index[i + 1]
    expected = prices["close"].iloc[i + 1] / prices["close"].iloc[i] - 1
    assert targets.loc[day, "next_ret"] == pytest.approx(expected)
    assert prices.index[-1] not in targets.index


def test_walk_forward_ignores_data_after_the_test_year():
    prices = fake_prices()
    full = walk_forward(*make_dataset(prices), 2014)
    cut = walk_forward(*make_dataset(prices[prices.index.year <= 2014]), 2014)
    pd.testing.assert_frame_equal(full[full["target_date"].dt.year == 2014], cut)


def test_walk_forward_finds_a_planted_signal():
    prices = fake_prices()
    features, targets = make_dataset(prices)
    features = features.assign(leak=targets["next_ret"])
    scores = summarise(walk_forward(features, targets, 2014))
    assert scores.loc["boosting", "accuracy"] > 0.95
    assert scores.loc["boosting", "ci_low"] > 0


def test_yahoo_parser_drops_unfinished_session_and_gaps():
    days = pd.to_datetime(["2024-01-02 14:30", "2024-01-03 14:30", "2024-01-04 14:30"], utc=True)
    values = [10.0, None, 12.0]
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [int(d.timestamp()) for d in days],
                    "indicators": {
                        "quote": [{c: values for c in ("high", "low", "close", "volume")}]
                    },
                }
            ]
        }
    }
    midday = parse_yahoo(payload, now=pd.Timestamp("2024-01-04 18:00", tz="UTC"))
    assert list(midday.index) == [pd.Timestamp("2024-01-02")]
    evening = parse_yahoo(payload, now=pd.Timestamp("2024-01-04 23:00", tz="UTC"))
    assert list(evening.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-04")]
