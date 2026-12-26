# stock-model

Two forecasts for the S&P 500's next trading day, each tested against simple baselines:

- **Volatility** (how big the day's swing will be): the models beat the baselines.
- **Direction** (whether it closes higher or lower): the models do not beat always guessing "up".

Research code, not investment advice.

## Volatility results

The swing is the day's high over its low, counting the previous close so that overnight gaps are
included. Test days are 2019-01-02 to 2026-12-24 (2,007 days).

| Forecaster | Variation explained (R², log swing) | Error against the best baseline (95% interval) | Calls a bigger-than-usual day correctly |
|---|---|---|---|
| Average of the last 20 days (baseline) | 29% | 23% more | 68.7% |
| Weighted recent average (best baseline) | 42% | | 73.1% |
| `har_vix`: recent swings and VIX (first version) | 49% | 11% less (8 to 15) | 75.5% |
| **`full`: the main model** | **56%** | **23% less (19 to 27)** | **77.1%** |

Error is mean squared error of the log swing. "Bigger than usual" means above the median swing of the
past year; always answering "no" would be right 51.5% of the time. The main model has 13% less error
than the first version (9 to 17), and less in every year from 2019 to 2026.

Every choice was made on 2005-2018 and committed before running 2019 onward. The first version had
already been scored on those later years, so they are not a perfectly fresh test. Only forecasts
recorded from now on would be.

The VIX closes 15 minutes after the stock market, so the forecast is available then, not at 4:00 pm
New York time. This forecasts the size of a move, not which way it goes.

### What helped and what did not (2005-2018)

An idea was kept if it cut error by at least 0.5% with a 99% interval above zero. The first three
rows were tested first, with a 95% interval. Gains are measured with the earlier ones in place, except
the first two rows, which are each against `har_vix`.

| Idea | Change in error | Kept |
|---|---|---|
| Fed, inflation and jobs report days | 1.9% less | yes |
| 9-day and 3-month VIX | 3.5% and 2.2% less (from 2009) | yes |
| Averaging with gradient boosting | no clear change | no |
| Recent trend and drawdown | 3.7% less | yes |
| Half days, year end, days after a break | 1.8% less | yes |
| Size of today's rise | 0.8% less | yes |
| Day of the week | 0.4% less | no, too small |
| Options expiry, volume, shape of the day, VIX change and curvature, 6-month VIX, VVIX, SKEW, Nasdaq VIX, bond volatility (MOVE) | no clear change | no |
| Shorter or weighted training history, correcting recent bias | no clear change | no |

A second round tested 25 more ideas on top of the main model, and none passed. The largest gain was 0.45%,
too small and not clear. They were:

- **Other markets:** swings in the Nasdaq, small caps, banks, technology and the SPY fund; moves in gold,
  the dollar, the yen and interest rates; credit stress; oil and gold volatility indexes; and how far
  sectors move apart.
- **Different uses of existing data:** longer memory, how erratic swings are, volatility of returns, the
  previous day's shape, VIX against its own average, a curved VIX term, and VIX or its curve combined with
  events, today's return or today's swing.
- **Calendar:** earnings season and time of year.

The free daily data looks close to used up. Prices from within the day are the likeliest next gain.

### Live record

`forecasts.csv` holds real forecasts, each saved before its session opened and never changed afterwards.
A GitHub job (`daily-forecast.yml`) adds the next one after each close and fills in finished results.
GitHub runs it from the repository's default branch, and it always updates `main`. See the score with
`python -m stock_model score`; it starts after 20 finished sessions.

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

Prices come from Yahoo Finance (`^GSPC` and `^VIX` from 1990,
`^VIX3M` from 2006, `^VIX9D` from 2011). `--source arch` uses an offline 1999-2018 sample without VIX,
and `--source prices.csv` reads your own file. Price data is not stored in this repository.

## How it works

- `volatility.py`: the volatility features, models, baselines and scoring.
- `events.py`, `events.csv`: planned Fed, CPI and jobs report dates, and market holidays. The list ends in
  late 2027 and must be extended before then; `predict` stops with an error once it runs out.
- `features.py`: 17 direction features known at the day's close, covering recent returns, momentum, moving
  averages, volatility, trading range and volume.
- `evaluate.py`: the direction models, baselines, yearly refitting and scoring.
- `live.py`: saves live forecasts, refuses late ones and scores finished ones.
- `tests/`: check that changing future prices never changes past features or predictions, and that the
  evaluations do find a signal when one is planted.
