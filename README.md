# stock-model

Two forecasts for the S&P 500's next trading day, each tested against simple baselines:

- **Volatility** (how big the day's swing will be): the models beat the baselines.
- **Direction** (whether it closes higher or lower): the models do not beat always guessing "up".

Research code, not investment advice.

## Volatility results

The swing is the day's high over its low, counting the previous close so that overnight gaps are
included. Test days are 2019-01-02 to 2026-12-24 (2,007 days). Settings and the main model were
fixed on data up to 2018, before scoring any volatility forecast on later years.

| Forecaster | Variation explained (R², log swing) | Error against the best baseline (95% interval) | Calls a bigger-than-usual day correctly |
|---|---|---|---|
| Average of the last 20 days (baseline) | 29% | 23% more | 68.7% |
| Weighted recent average (best baseline) | 42% | | 73.1% |
| HAR regression | 44% | 3% less (1 to 5) | 73.8% |
| **HAR regression with VIX (main model)** | **49%** | **11% less (8 to 15)** | **75.5%** |
| Gradient boosting with VIX | 49% | 12% less (8 to 15) | 76.2% |

Error is mean squared error of the log swing. "Bigger than usual" means above the median swing of the
past year; always answering "no" would be right 51.5% of the time. The main model beat the best
baseline's error in every year from 2019 to 2026. The VIX closes 15 minutes after the stock market,
so the forecast is available then, not at 4:00 pm New York time. This forecasts the size of a move,
not which way it goes.

## Direction results

Each year is predicted by models trained only on earlier data. Model settings were fixed using
1999-2018 data before 2019 onward was downloaded.

| Forecaster | Accuracy 2005-2018 (3,523 days) | Accuracy 2019 to 2026-12-24 (2,007 days) | Gap to "always up", 2019 on (95% interval) |
|---|---|---|---|
| Always up (baseline) | 54.4% | **54.7%** | |
| Same direction as today (baseline) | 47.1% | 49.4% | -5.3 points (-7.8 to -2.6) |
| Logistic regression | 52.8% | 52.6% | -2.1 points (-3.8 to -0.5) |
| Gradient boosting | 53.1% | 54.3% | -0.4 points (-2.0 to +1.3) |

From 2019 on, AUC is 0.50 for logistic regression and 0.51 for boosting, where 0.50 is no skill.
Holding the index only on predicted up days returned 12.1% (logistic) and 13.8% (boosting) a year,
against 14.6% for always holding it. Those figures include a 0.01% cost per trade and leave out
dividends and interest on cash.

A 99% hit rate is not a realistic target for daily direction. A backtest that shows one most likely
has future data leaking into it.

## Run it

```
pip install -r requirements.txt
python -m stock_model backtest --target volatility --first-test-year 2019
python -m stock_model predict --target volatility
python -m stock_model backtest --first-test-year 2019
python -m stock_model backtest --first-test-year 2005 --last-test-year 2018
python -m stock_model predict
python -m pytest
```

Prices come from Yahoo Finance (`^GSPC` and `^VIX`, from 1990). `--source arch` uses an offline 1999-2018 sample without VIX,
and `--source prices.csv` reads your own file. Price data is not stored in this repository.

## How it works

- `volatility.py`: the volatility features, models, baselines and scoring.
- `features.py`: 17 direction features known at the day's close, covering recent returns, momentum, moving
  averages, volatility, trading range and volume.
- `evaluate.py`: the direction models, baselines, yearly refitting and scoring.
- `tests/`: check that changing future prices never changes past features or predictions, and that the
  evaluations do find a signal when one is planted.
