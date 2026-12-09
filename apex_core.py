"""Core preprocessing, Bayesian uncertainty, and F1 ranking utilities for Apex."""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

DEFAULT_FEATURES: tuple[str, ...] = ("laps", "milliseconds_x", "grid", "year")
DEFAULT_TARGET: str = "position_x"
POST_RACE_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {"position_x", "position", "positionOrder", "positionText", "points"}
)


def validate_features(
    features: Sequence[str],
    target: str = DEFAULT_TARGET,
    forbidden: frozenset[str] = POST_RACE_LEAKAGE_COLUMNS,
) -> tuple[str, ...]:
    """Ensure features are non-empty, unique, and free of target/post-race leakage."""
    if not features:
        raise ValueError("features must be non-empty")
    if len(set(features)) != len(features):
        raise ValueError("features must not contain duplicates")
    leaked = [col for col in features if col == target or col in forbidden]
    if leaked:
        raise ValueError(f"leakage detected in features: {leaked}")
    return tuple(features)


def group_train_val_split(
    race_ids: Sequence[int | str],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Split row indices by raceId so no race leaks across train and validation."""
    if not race_ids:
        return [], []
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must lie strictly in (0, 1)")

    groups: dict[int | str, list[int]] = {}
    for idx, rid in enumerate(race_ids):
        groups.setdefault(rid, []).append(idx)

    unique_races = list(groups)
    if len(unique_races) < 2:
        raise ValueError("at least 2 distinct race_ids are required for a grouped split")

    random.Random(seed).shuffle(unique_races)
    val_count = max(1, min(len(unique_races) - 1, round(len(unique_races) * val_fraction)))
    val_races = set(unique_races[:val_count])

    train_idx: list[int] = []
    val_idx: list[int] = []
    for rid, indices in groups.items():
        (val_idx if rid in val_races else train_idx).extend(indices)
    return sorted(train_idx), sorted(val_idx)


class Standardizer:
    """Zero-mean, unit-variance feature scaler fitted strictly on training data."""

    def __init__(self) -> None:
        self.means_: tuple[float, ...] = ()
        self.stds_: tuple[float, ...] = ()
        self._inv_stds: tuple[float, ...] = ()

    def _check_rows(self, rows: Sequence[Sequence[float]], expected_d: int) -> None:
        for row in rows:
            if len(row) != expected_d:
                raise ValueError("all rows must have equal feature dimension")

    def fit(self, rows: Sequence[Sequence[float]]) -> "Standardizer":
        if not rows or not rows[0]:
            raise ValueError("rows must be non-empty with at least one feature")
        n, d = len(rows), len(rows[0])
        self._check_rows(rows, d)
        means = [
            rows[0][j] + sum(row[j] - rows[0][j] for row in rows) / n
            for j in range(d)
        ]
        stds = [
            math.sqrt(sum((row[j] - means[j]) ** 2 for row in rows) / n)
            for j in range(d)
        ]
        safe_stds = [s if s > 0.0 else 1.0 for s in stds]
        self.means_ = tuple(means)
        self.stds_ = tuple(safe_stds)
        self._inv_stds = tuple(1.0 / s for s in safe_stds)
        return self

    def transform(self, rows: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self.means_:
            raise RuntimeError("Standardizer must be fitted before transform")
        d = len(self.means_)
        self._check_rows(rows, d)
        means, inv_stds = self.means_, self._inv_stds
        return [[(row[j] - means[j]) * inv_stds[j] for j in range(d)] for row in rows]

    def fit_transform(self, rows: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(rows).transform(rows)

    def inverse_transform(self, rows: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self.means_:
            raise RuntimeError("Standardizer must be fitted before inverse_transform")
        d = len(self.means_)
        self._check_rows(rows, d)
        means, stds = self.means_, self.stds_
        return [[row[j] * stds[j] + means[j] for j in range(d)] for row in rows]


def gaussian_kl_divergence(
    mu_q: float, sigma_q: float, mu_p: float = 0.0, sigma_p: float = 1.0
) -> float:
    """Exact KL divergence D_KL(N(mu_q, sigma_q^2) || N(mu_p, sigma_p^2)) >= 0."""
    if not (sigma_q > 0.0 and sigma_p > 0.0):
        raise ValueError("standard deviations must be strictly positive")
    if not (math.isfinite(mu_q) and math.isfinite(mu_p) and math.isfinite(sigma_q) and math.isfinite(sigma_p)):
        raise ValueError("parameters must be finite")
    if mu_q == mu_p and sigma_q == sigma_p:
        return 0.0
    diff = mu_q - mu_p
    kl = math.log(sigma_p / sigma_q) + (sigma_q * sigma_q + diff * diff) / (2.0 * sigma_p * sigma_p) - 0.5
    return kl if kl > 0.0 else 0.0


def aggregate_mc_predictions(
    mc_samples: Iterable[Sequence[float]],
) -> tuple[list[float], list[float], list[float]]:
    """Single-pass streaming mean, variance, and std across Monte Carlo passes (O(N) memory)."""
    iterator = iter(mc_samples)
    try:
        first = list(next(iterator))
    except StopIteration as exc:
        raise ValueError("mc_samples must contain at least one pass") from exc
    n = len(first)
    if n == 0:
        return [], [], []

    sum_d = [0.0] * n
    sum_d2 = [0.0] * n
    count = 1
    for sample in iterator:
        if len(sample) != n:
            raise ValueError("all MC passes must have identical length")
        count += 1
        for i in range(n):
            d = sample[i] - first[i]
            sum_d[i] += d
            sum_d2[i] += d * d

    inv_c = 1.0 / count
    means = [first[i] + sum_d[i] * inv_c for i in range(n)]
    variances = [max(0.0, sum_d2[i] * inv_c - (sum_d[i] * inv_c) ** 2) for i in range(n)]
    stds = [math.sqrt(v) for v in variances]
    return means, variances, stds


def bayesian_linear_moments(
    features: Sequence[Sequence[float]],
    weight_mu: Sequence[float],
    weight_sigma: Sequence[float],
    bias_mu: float,
    bias_sigma: float,
) -> tuple[list[float], list[float], list[float]]:
    """Exact O(N*D) predictive (mean, variance, std) for a Gaussian Bayesian linear output layer."""
    d = len(weight_mu)
    if len(weight_sigma) != d:
        raise ValueError("weight_mu and weight_sigma must have equal length")
    if not (bias_sigma >= 0.0) or any(not (s >= 0.0) for s in weight_sigma):
        raise ValueError("weight_sigma and bias_sigma must be non-negative")

    w_var = [s * s for s in weight_sigma]
    b_var = bias_sigma * bias_sigma
    sqrt = math.sqrt
    means: list[float] = []
    variances: list[float] = []
    stds: list[float] = []
    for row in features:
        if len(row) != d:
            raise ValueError("feature row length must match weight_mu length")
        m = bias_mu
        v = b_var
        for j in range(d):
            xj = row[j]
            m += weight_mu[j] * xj
            v += w_var[j] * xj * xj
        means.append(m)
        variances.append(v)
        stds.append(sqrt(v))
    return means, variances, stds


def one_sigma_coverage(
    y_true: Sequence[float], pred_mean: Sequence[float], pred_std: Sequence[float]
) -> float:
    """Return percentage [0, 100] of ground-truth values within pred_mean +/- pred_std."""
    n = len(y_true)
    if n == 0 or len(pred_mean) != n or len(pred_std) != n:
        raise ValueError("y_true, pred_mean, and pred_std must be non-empty and equal length")
    covered = 0
    for y, m, s in zip(y_true, pred_mean, pred_std):
        if not (s >= 0.0):
            raise ValueError("pred_std must be non-negative")
        if abs(y - m) <= s:
            covered += 1
    return (covered / n) * 100.0


def rank_drivers(
    driver_ids: Sequence[int | str], predicted_positions: Sequence[float]
) -> list[tuple[int | str, float]]:
    """Rank drivers by ascending predicted finishing position with deterministic tie-breaking."""
    if len(driver_ids) != len(predicted_positions):
        raise ValueError("driver_ids and predicted_positions must have equal length")
    if any(math.isnan(p) for p in predicted_positions):
        raise ValueError("predicted_positions must not contain NaN")
    return sorted(zip(driver_ids, predicted_positions), key=lambda item: (item[1], str(item[0])))


def position_win_probabilities(
    predicted_positions: Sequence[float], temperature: float = 1.0
) -> list[float]:
    """Convert predicted finishing positions to a numerically stable win-probability simplex."""
    if not predicted_positions:
        raise ValueError("predicted_positions must be non-empty")
    if not (temperature > 0.0 and math.isfinite(temperature)):
        raise ValueError("temperature must be finite and strictly positive")
    if not all(math.isfinite(p) for p in predicted_positions):
        raise ValueError("predicted_positions must be finite")
    inv_t = 1.0 / temperature
    min_pos = min(predicted_positions)
    weights = [math.exp(-(p - min_pos) * inv_t) for p in predicted_positions]
    total = sum(weights)
    return [w / total for w in weights]
