"""Command line: `python -m stock_model` with `backtest`, `predict`, `log` or `score`."""

import argparse
from pathlib import Path

import pandas as pd

from . import live, volatility
from .data import load
from .evaluate import make_models, summarise, walk_forward
from .features import make_dataset, make_features


def main() -> None:
    parser = argparse.ArgumentParser(prog="stock_model")
    parser.add_argument("command", choices=["backtest", "predict", "log", "score"])
    parser.add_argument("--target", choices=["direction", "volatility"], default="direction")
    parser.add_argument("--source", default="yahoo", help="yahoo, arch, or a CSV path")
    parser.add_argument("--first-test-year", type=int, default=2005)
    parser.add_argument("--last-test-year", type=int, help="ignore all data after this year")
    parser.add_argument("--baseline", help="compare against this forecaster in a backtest")
    parser.add_argument("--out", help="write the daily out-of-sample forecasts to this CSV")
    parser.add_argument("--log", default="forecasts.csv", help="record of live volatility forecasts")
    args = parser.parse_args()

    if args.command == "score":
        print(live.score(live.read_log(Path(args.log))))
        return

    prices = load(args.source)
    if args.last_test_year:
        prices = prices[prices.index.year <= args.last_test_year]
    if args.command == "log":
        log = live.update(Path(args.log), prices, pd.Timestamp.now(tz="UTC"))
        print(log.iloc[-1].to_string())
        return

    if args.target == "volatility":
        features, targets = volatility.make_dataset(prices)
        backtest, score = volatility.walk_forward, volatility.summarise
    else:
        features, targets = make_dataset(prices)
        backtest, score = walk_forward, summarise

    if args.command == "backtest":
        predictions = backtest(features, targets, args.first_test_year)
        dates = predictions["target_date"]
        print(f"Out-of-sample days {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")
        print(score(predictions, **({"baseline": args.baseline} if args.baseline else {})).round(4).to_string())
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(args.out)
        return

    if args.target == "volatility":
        day, usual, forecasts = volatility.predict_next(prices)
        print(f"Forecast high-to-low swing for {day:%Y-%m-%d}")
        print(f"  median of the past year = {usual:.2%}")
        for name, swing in forecasts.items():
            print(f"  {name:<13} {swing:.2%}")
        return

    latest = make_features(prices).iloc[[-1]]
    if latest.isna().any(axis=None):
        raise SystemExit("The latest day has missing features; cannot predict.")
    print(f"Forecast for the session after {latest.index[0]:%Y-%m-%d}")
    print(f"  base rate  P(up) = {targets['up'].mean():.3f}")
    for name, model in make_models().items():
        model.fit(features, targets["up"])
        print(f"  {name:<10} P(up) = {model.predict_proba(latest)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
