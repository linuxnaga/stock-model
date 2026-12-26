"""Walk-forward evaluation: refit once a year on everything known before that year."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRADING_DAYS = 252


def make_models() -> dict:
    # Heavy regularisation, fixed in advance: daily direction is almost all noise.
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(alpha=100.0, max_iter=1000)),
        "boosting": HistGradientBoostingClassifier(
            learning_rate=0.03,
            max_iter=100,
            max_leaf_nodes=8,
            min_samples_leaf=100,
            l2_regularization=10.0,
            early_stopping=False,
            random_state=0,
        ),
    }


def walk_forward(
    features: pd.DataFrame, targets: pd.DataFrame, first_test_year: int
) -> pd.DataFrame:
    """Out-of-sample probability of an up day from each model and baseline."""
    years = targets["target_date"].dt.year
    parts = []
    for year in range(first_test_year, years.max() + 1):
        train, test = years < year, years == year
        if not test.any():
            continue
        if train.sum() < 500:
            raise ValueError(f"only {train.sum()} training days before {year}")
        part = targets[test].copy()
        base_rate = targets.loc[train, "up"].mean()
        part["always_up"] = max(base_rate, 0.5 + 1e-6)
        # Repeats today's direction, with the hit rate that rule had in training.
        today_up = features["ret_lag0"] > 0
        for state in (True, False):
            rows = test & (today_up == state)
            hit = (targets.loc[train & (today_up == state), "up"] == int(state)).mean()
            hit = max(hit, 0.5 + 1e-6)
            part.loc[rows[rows].index, "same_as_today"] = hit if state else 1 - hit
        for name, model in make_models().items():
            model.fit(features[train], targets.loc[train, "up"])
            part[name] = model.predict_proba(features[test])[:, 1]
        parts.append(part)
    if not parts:
        raise ValueError(f"no data from {first_test_year} on")
    return pd.concat(parts)


def block_bootstrap_ci(
    values: np.ndarray, block: int = 20, draws: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for a mean, resampling circular blocks to keep autocorrelation."""
    rng = np.random.default_rng(seed)
    n = len(values)
    blocks = int(np.ceil(n / block))
    means = np.empty(draws)
    for i in range(draws):
        starts = rng.integers(0, n, blocks)
        index = (starts[:, None] + np.arange(block)).ravel()[:n] % n
        means[i] = values[index].mean()
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def summarise(
    predictions: pd.DataFrame, baseline: str = "always_up", cost_bps: float = 1.0
) -> pd.DataFrame:
    """Score each forecaster; the trading rule holds the index if P(up) > 0.5, else cash."""
    up = predictions["up"].to_numpy()
    returns = predictions["next_ret"].to_numpy()
    names = [c for c in predictions if c not in ("target_date", "next_ret", "up")]
    base_hit = ((predictions[baseline] > 0.5).to_numpy() == up).astype(float)
    rows = {}
    for name in names:
        prob = predictions[name].to_numpy()
        long = (prob > 0.5).astype(float)
        hit = (long == up).astype(float)
        edge = hit - base_hit
        low, high = block_bootstrap_ci(edge)
        trades = np.abs(np.diff(long, prepend=0.0))
        net = long * returns - trades * cost_bps / 1e4
        rows[name] = {
            "days": len(up),
            "accuracy": hit.mean(),
            "vs_baseline": edge.mean(),
            "ci_low": low,
            "ci_high": high,
            "auc": roc_auc_score(up, prob),
            "log_loss": log_loss(up, prob),
            "pct_long": long.mean(),
            "ann_return": np.prod(1 + net) ** (TRADING_DAYS / len(net)) - 1,
            "sharpe": net.mean() / net.std() * np.sqrt(TRADING_DAYS) if net.std() else np.nan,
        }
    return pd.DataFrame(rows).T
