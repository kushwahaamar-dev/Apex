"""Repeatable performance benchmark: original notebook logic vs apex_core.py.

Run with:
    /Users/amar/Codes/ak/_overhaul/.venv/bin/python benchmarks/bench_apex.py
"""

from __future__ import annotations

import math
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex_core import (
    Standardizer,
    aggregate_mc_predictions,
    bayesian_linear_moments,
    group_train_val_split,
    position_win_probabilities,
    rank_drivers,
)


def _baseline_mc_bayesian_linear(
    features: list[list[float]],
    weight_mu: list[float],
    weight_sigma: list[float],
    bias_mu: float,
    bias_sigma: float,
    num_mc_samples: int = 100,
    seed: int = 42,
) -> tuple[list[float], list[float], list[float]]:
    """Original notebook pattern: S=100 MC forward passes + [S, N] materialization + 2-pass stats."""
    rng = random.Random(seed)
    n = len(features)
    d = len(weight_mu)
    gauss = rng.gauss

    # Materialize S x N predictions (as in Cells 19 & 22: stack 100 passes)
    passes: list[list[float]] = []
    for _ in range(num_mc_samples):
        w = [gauss(weight_mu[j], weight_sigma[j]) for j in range(d)]
        b = gauss(bias_mu, bias_sigma)
        pass_preds = []
        for row in features:
            acc = b
            for j in range(d):
                acc += w[j] * row[j]
            pass_preds.append(acc)
        passes.append(pass_preds)

    # Two-pass reduction over materialized [S, N] matrix
    inv_s = 1.0 / num_mc_samples
    means = [sum(passes[s][i] for s in range(num_mc_samples)) * inv_s for i in range(n)]
    variances = [
        sum((passes[s][i] - means[i]) ** 2 for s in range(num_mc_samples)) * inv_s
        for i in range(n)
    ]
    stds = [math.sqrt(v) for v in variances]
    return means, variances, stds


def _baseline_mc_aggregation(
    mc_samples: list[list[float]],
) -> tuple[list[float], list[float], list[float]]:
    """Original notebook 2-pass aggregation over a materialized [S, N] matrix."""
    s_count = len(mc_samples)
    n = len(mc_samples[0])
    inv_s = 1.0 / s_count
    means = [sum(mc_samples[s][i] for s in range(s_count)) * inv_s for i in range(n)]
    variances = [
        sum((mc_samples[s][i] - means[i]) ** 2 for s in range(s_count)) * inv_s
        for i in range(n)
    ]
    stds = [math.sqrt(v) for v in variances]
    return means, variances, stds


def _time_fn(fn, runs: int, warmup: int = 2) -> tuple[list[float], int]:
    for _ in range(warmup):
        fn()
    tracemalloc.start()
    fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return times_ms, peak_bytes


def _summarize(times_ms: list[float]) -> tuple[float, float, float, float]:
    sorted_t = sorted(times_ms)
    med = statistics.median(sorted_t)
    q1 = sorted_t[len(sorted_t) // 4]
    q3 = sorted_t[(3 * len(sorted_t)) // 4]
    return med, q3 - q1, sorted_t[0], sorted_t[-1]


def main() -> None:
    rng = random.Random(12345)
    n_samples = 500
    hidden_dim = 64
    num_mc = 100
    runs = 15

    hidden_features = [
        [rng.gauss(0.0, 1.0) for _ in range(hidden_dim)] for _ in range(n_samples)
    ]
    w_mu = [rng.gauss(0.0, 0.2) for _ in range(hidden_dim)]
    w_sigma = [rng.uniform(0.05, 0.3) for _ in range(hidden_dim)]
    b_mu, b_sigma = 0.1, 0.15

    # Benchmark 1: Bayesian output layer uncertainty (MC S=100 vs exact analytical moments)
    t_before, mem_before = _time_fn(
        lambda: _baseline_mc_bayesian_linear(
            hidden_features, w_mu, w_sigma, b_mu, b_sigma, num_mc_samples=num_mc
        ),
        runs=runs,
    )
    t_after, mem_after = _time_fn(
        lambda: bayesian_linear_moments(hidden_features, w_mu, w_sigma, b_mu, b_sigma),
        runs=runs,
    )

    med_b, iqr_b, min_b, max_b = _summarize(t_before)
    med_a, iqr_a, min_a, max_a = _summarize(t_after)
    speedup_bnn = med_b / med_a

    # Benchmark 2: Streaming MC aggregation vs materialized 2-pass aggregation
    n_agg = 1000
    mc_matrix = [[rng.gauss(10.0, 2.0) for _ in range(n_agg)] for _ in range(num_mc)]
    t_agg_before, mem_agg_before = _time_fn(
        lambda: _baseline_mc_aggregation(mc_matrix),
        runs=runs,
    )
    t_agg_after, mem_agg_after = _time_fn(
        lambda: aggregate_mc_predictions(mc_matrix),
        runs=runs,
    )
    med_ab, iqr_ab, min_ab, max_ab = _summarize(t_agg_before)
    med_aa, iqr_aa, min_aa, max_aa = _summarize(t_agg_after)
    speedup_agg = med_ab / med_aa

    # Benchmark 3: Preprocessing + race ranking + win probabilities
    n_rows = 2000
    race_ids = [i // 20 for i in range(n_rows)]
    raw_rows = [[rng.uniform(1, 70), rng.uniform(70000, 120000), rng.randint(1, 20), rng.randint(2000, 2024)] for _ in range(n_rows)]

    def _pipeline() -> None:
        tr, va = group_train_val_split(race_ids, val_fraction=0.2, seed=42)
        scaler = Standardizer().fit([raw_rows[i] for i in tr])
        _ = scaler.transform([raw_rows[i] for i in va])
        ranked = rank_drivers(list(range(20)), [rng.uniform(1.0, 20.0) for _ in range(20)])
        _ = position_win_probabilities([p for _, p in ranked])

    t_pipe, mem_pipe = _time_fn(_pipeline, runs=runs)
    med_p, iqr_p, min_p, max_p = _summarize(t_pipe)

    print(f"=== Apex Benchmark (runs={runs}, warmup=2, N={n_samples}, D={hidden_dim}, S={num_mc}) ===")
    print("\n1) Bayesian Output Uncertainty (100-pass MC vs exact bayesian_linear_moments):")
    print(f"   Before (MC S={num_mc}): median={med_b:.3f} ms  IQR={iqr_b:.3f} ms  [min={min_b:.3f}, max={max_b:.3f}]  peak_mem={mem_before / 1024:.1f} KiB")
    print(f"   After  (Exact):    median={med_a:.3f} ms  IQR={iqr_a:.3f} ms  [min={min_a:.3f}, max={max_a:.3f}]  peak_mem={mem_after / 1024:.1f} KiB")
    print(f"   Speedup: {speedup_bnn:.2f}x  |  Peak memory ratio: {mem_before / max(mem_after, 1):.1f}x lower")
    print("   Limiter: CPython loop dispatch over N*D scalar ops (eliminates S=100 factor & RNG sampling).")

    print(f"\n2) MC Pass Aggregation (S={num_mc}, N={n_agg}):")
    print(f"   Before (2-pass):   median={med_ab:.3f} ms  IQR={iqr_ab:.3f} ms  [min={min_ab:.3f}, max={max_ab:.3f}]  peak_mem={mem_agg_before / 1024:.1f} KiB")
    print(f"   After  (1-pass):   median={med_aa:.3f} ms  IQR={iqr_aa:.3f} ms  [min={min_aa:.3f}, max={max_aa:.3f}]  peak_mem={mem_agg_after / 1024:.1f} KiB")
    print(f"   Speedup: {speedup_agg:.2f}x")
    print("   Limiter: Python per-element loop overhead; streaming avoids materializing S*N when passed a generator.")

    print(f"\n3) Preprocessing + Race Ranking Pipeline (N={n_rows}, 100 races):")
    print(f"   Pipeline:          median={med_p:.3f} ms  IQR={iqr_p:.3f} ms  [min={min_p:.3f}, max={max_p:.3f}]  peak_mem={mem_pipe / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
