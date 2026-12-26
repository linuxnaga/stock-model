# stock-model

Predicts whether the S&P 500 will close higher or lower on the next trading day, and tests the
predictions against simple baselines.

**Current result: the models do not beat always guessing "up".** Research code, not investment advice.

## Results

Each year is predicted by models trained only on earlier data. Model settings were fixed using
1999-2018 data before 2019 onward was downloaded.

| Forecaster | Accuracy 2005-2018 (3,523 days) | Accuracy 2019 to 2026-12-24 (1,987 days) | Gap to "always up", 2019 on (95% interval) |
|---|---|---|---|
| Always up (baseline) | 54.4% | **54.6%** | |
| Same direction as today (baseline) | 47.1% | 49.4% | -5.2 points (-7.7 to -2.5) |
| Logistic regression | 52.8% | 52.3% | -2.2 points (-4.0 to -0.6) |
| Gradient boosting | 53.1% | 53.7% | -0.9 points (-2.6 to +0.8) |

From 2019 on, AUC is 0.50 for logistic regression and 0.51 for boosting, where 0.50 is no skill.
Holding the index only on predicted up days returned 11.2% (logistic) and 12.7% (boosting) a year,
against 14.0% for always holding it. Those figures include a 0.01% cost per trade and leave out
dividends and interest on cash.

A 99% hit rate is not a realistic target for daily direction. A backtest that shows one most likely
has future data leaking into it.

## Run it

```
pip install -r requirements.txt
python -m stock_model backtest --first-test-year 2019
python -m stock_model backtest --first-test-year 2005 --last-test-year 2018
python -m stock_model predict
python -m pytest
```

Prices come from Yahoo Finance (`^GSPC`, from 1990). `--source arch` uses an offline 1999-2018 sample,
and `--source prices.csv` reads your own file. Price data is not stored in this repository.

## How it works

- `features.py`: 17 features known at the day's close, covering recent returns, momentum, moving
  averages, volatility, trading range and volume.
- `evaluate.py`: the models, the baselines, yearly refitting and scoring.
- `tests/`: check that changing future prices never changes past features or predictions, and that the
  evaluation does find a signal when one is planted.
