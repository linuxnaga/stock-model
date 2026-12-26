"""Command line: `python -m stock_model backtest` or `python -m stock_model predict`."""

import argparse
from pathlib import Path

from .data import load
from .evaluate import make_models, summarise, walk_forward
from .features import make_dataset, make_features


def main() -> None:
    parser = argparse.ArgumentParser(prog="stock_model")
    parser.add_argument("command", choices=["backtest", "predict"])
    parser.add_argument("--source", default="yahoo", help="yahoo, arch, or a CSV path")
    parser.add_argument("--first-test-year", type=int, default=2005)
    parser.add_argument("--last-test-year", type=int, help="ignore all data after this year")
    parser.add_argument("--out", help="write the daily out-of-sample forecasts to this CSV")
    args = parser.parse_args()

    prices = load(args.source)
    if args.last_test_year:
        prices = prices[prices.index.year <= args.last_test_year]
    features, targets = make_dataset(prices)

    if args.command == "backtest":
        predictions = walk_forward(features, targets, args.first_test_year)
        dates = predictions["target_date"]
        print(f"Out-of-sample days {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")
        print(summarise(predictions).round(4).to_string())
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            predictions.to_csv(args.out)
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
