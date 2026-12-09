"""Property-based and structural tests for Apex (apex_core.py + ApexHackTX.ipynb).

Git history note:
    `git log` at HEAD (71958cf) contains 4 commits (f5c3c28, 1f92ff8, 3ff3c38, 71958cf)
    and 0 bug-fix commits. These properties therefore target the concrete defects found
    in ApexHackTX.ipynb at 71958cf (target/post-race leakage, random row split across
    races, duplicate MC passes) and core Bayesian/ranking mathematical invariants.
"""

from __future__ import annotations

import ast
import json
import math
import random
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from apex_core import (
    DEFAULT_FEATURES,
    DEFAULT_TARGET,
    POST_RACE_LEAKAGE_COLUMNS,
    Standardizer,
    aggregate_mc_predictions,
    bayesian_linear_moments,
    gaussian_kl_divergence,
    group_train_val_split,
    one_sigma_coverage,
    position_win_probabilities,
    rank_drivers,
    validate_features,
)

ROOT = Path(__file__).resolve().parent.parent

finite_floats = st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)
pos_sigmas = st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False)
nonneg_sigmas = st.floats(min_value=0.0, max_value=1e2, allow_nan=False, allow_infinity=False)


# ---------------------------------------------------------------------------
# 1. Feature validation & leakage prevention (notebook bug at 71958cf Cell 5)
# ---------------------------------------------------------------------------


def test_validate_features_rejects_original_notebook_leakage() -> None:
    original_features = ["laps", "milliseconds_x", "position_x", "grid", "points", "year"]
    with pytest.raises(ValueError, match="leakage"):
        validate_features(original_features, target="position_x")


@given(
    clean_cols=st.lists(
        st.text(min_size=1, max_size=12).filter(
            lambda s: s != DEFAULT_TARGET and s not in POST_RACE_LEAKAGE_COLUMNS
        ),
        min_size=1,
        max_size=8,
        unique=True,
    ),
    leaked_col=st.sampled_from(sorted(POST_RACE_LEAKAGE_COLUMNS)),
)
def test_validate_features_always_rejects_any_leakage_column(
    clean_cols: list[str], leaked_col: str
) -> None:
    assert validate_features(clean_cols) == tuple(clean_cols)
    with pytest.raises(ValueError, match="leakage"):
        validate_features([*clean_cols, leaked_col])


def test_validate_features_rejects_empty_and_duplicates() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        validate_features([])
    with pytest.raises(ValueError, match="duplicates"):
        validate_features(["laps", "grid", "laps"])


# ---------------------------------------------------------------------------
# 2. Race-grouped train/val split (notebook bug at 71958cf Cells 11 & 13)
# ---------------------------------------------------------------------------


@given(
    race_ids=st.lists(st.integers(min_value=1, max_value=30), min_size=2, max_size=120).filter(
        lambda r: len(set(r)) >= 2
    ),
    val_fraction=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_group_train_val_split_zero_race_leakage_and_partition(
    race_ids: list[int], val_fraction: float, seed: int
) -> None:
    train_idx, val_idx = group_train_val_split(race_ids, val_fraction=val_fraction, seed=seed)
    assert train_idx and val_idx
    assert train_idx == sorted(train_idx)
    assert val_idx == sorted(val_idx)
    assert set(train_idx).isdisjoint(val_idx)
    assert set(train_idx) | set(val_idx) == set(range(len(race_ids)))

    train_races = {race_ids[i] for i in train_idx}
    val_races = {race_ids[i] for i in val_idx}
    assert train_races.isdisjoint(val_races)


# ---------------------------------------------------------------------------
# 3. Feature normalization / Standardizer invariants
# ---------------------------------------------------------------------------


@given(
    n_rows=st.integers(min_value=2, max_value=30),
    n_cols=st.integers(min_value=1, max_value=6),
    data=st.data(),
)
def test_standardizer_zero_mean_unit_var_and_roundtrip(
    n_rows: int, n_cols: int, data: st.DataObject
) -> None:
    rows = data.draw(
        st.lists(
            st.lists(
                st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
                min_size=n_cols,
                max_size=n_cols,
            ),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    scaler = Standardizer().fit(rows)
    scaled = scaler.transform(rows)
    recovered = scaler.inverse_transform(scaled)

    for j in range(n_cols):
        col = [r[j] for r in scaled]
        mean_j = sum(col) / n_rows
        assert math.isclose(mean_j, 0.0, abs_tol=1e-7)
        raw_col = [r[j] for r in rows]
        raw_var = sum((x - sum(raw_col) / n_rows) ** 2 for x in raw_col) / n_rows
        if raw_var > 1e-10:
            scaled_var = sum((x - mean_j) ** 2 for x in col) / n_rows
            assert math.isclose(scaled_var, 1.0, rel_tol=1e-5, abs_tol=1e-5)

    for r_orig, r_rec in zip(rows, recovered):
        for a, b in zip(r_orig, r_rec):
            assert math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)


def test_standardizer_constant_column_zero_ulp_amplification() -> None:
    """Regression: 3 identical floats must standardize to exact 0.0, not 1.0 via 1-ULP mean drift."""
    rows = [[683.4483361982891], [683.4483361982891], [683.4483361982891]]
    scaler = Standardizer().fit(rows)
    assert scaler.stds_ == (1.0,)
    assert scaler.transform(rows) == [[0.0], [0.0], [0.0]]
    assert scaler.inverse_transform([[0.0]]) == [[683.4483361982891]]


def test_standardizer_rejects_ragged_rows_and_unfitted() -> None:
    scaler = Standardizer()
    with pytest.raises(RuntimeError):
        scaler.transform([[1.0, 2.0]])
    with pytest.raises(ValueError, match="equal feature dimension"):
        scaler.fit([[1.0, 2.0], [3.0]])


# ---------------------------------------------------------------------------
# 4. Gaussian KL divergence invariants
# ---------------------------------------------------------------------------


@given(mu_q=finite_floats, sigma_q=pos_sigmas, mu_p=finite_floats, sigma_p=pos_sigmas)
def test_gaussian_kl_nonnegative_and_zero_iff_identical(
    mu_q: float, sigma_q: float, mu_p: float, sigma_p: float
) -> None:
    kl = gaussian_kl_divergence(mu_q, sigma_q, mu_p, sigma_p)
    assert kl >= 0.0
    assert math.isfinite(kl)
    assert gaussian_kl_divergence(mu_q, sigma_q, mu_q, sigma_q) == 0.0
    if abs(mu_q - mu_p) > 1e-3 * sigma_p or abs(sigma_q / sigma_p - 1.0) > 1e-3:
        assert kl > 0.0


@given(
    mu_q=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    sigma_q=st.floats(min_value=0.1, max_value=50.0, allow_nan=False, allow_infinity=False),
    mu_p=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    sigma_p=st.floats(min_value=0.1, max_value=50.0, allow_nan=False, allow_infinity=False),
    shift=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_gaussian_kl_affine_invariance(
    mu_q: float, sigma_q: float, mu_p: float, sigma_p: float, shift: float, scale: float
) -> None:
    kl_orig = gaussian_kl_divergence(mu_q, sigma_q, mu_p, sigma_p)
    kl_aff = gaussian_kl_divergence(
        scale * mu_q + shift, scale * sigma_q, scale * mu_p + shift, scale * sigma_p
    )
    assert math.isclose(kl_orig, kl_aff, rel_tol=1e-7, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 5. BNN uncertainty: streaming MC aggregation & exact moment propagation
# ---------------------------------------------------------------------------


@given(
    n_passes=st.integers(min_value=1, max_value=25),
    n_items=st.integers(min_value=1, max_value=15),
    data=st.data(),
)
def test_aggregate_mc_predictions_matches_exact_batch_and_nonneg_var(
    n_passes: int, n_items: int, data: st.DataObject
) -> None:
    samples = data.draw(
        st.lists(
            st.lists(
                st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
                min_size=n_items,
                max_size=n_items,
            ),
            min_size=n_passes,
            max_size=n_passes,
        )
    )
    means, variances, stds = aggregate_mc_predictions(samples)
    for i in range(n_items):
        col = [samples[s][i] for s in range(n_passes)]
        ref_mean = sum(col) / n_passes
        ref_var = sum((x - ref_mean) ** 2 for x in col) / n_passes
        assert variances[i] >= 0.0
        assert stds[i] >= 0.0
        assert math.isclose(stds[i], math.sqrt(variances[i]), rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(means[i], ref_mean, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(variances[i], ref_var, rel_tol=1e-7, abs_tol=1e-7)


@given(
    d=st.integers(min_value=1, max_value=8),
    n=st.integers(min_value=1, max_value=10),
    data=st.data(),
)
def test_bayesian_linear_moments_bounds_and_scaling(
    d: int, n: int, data: st.DataObject
) -> None:
    small_f = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
    features = data.draw(
        st.lists(st.lists(small_f, min_size=d, max_size=d), min_size=n, max_size=n)
    )
    w_mu = data.draw(st.lists(small_f, min_size=d, max_size=d))
    w_sigma = data.draw(st.lists(nonneg_sigmas, min_size=d, max_size=d))
    b_mu = data.draw(small_f)
    b_sigma = data.draw(nonneg_sigmas)

    means, variances, stds = bayesian_linear_moments(features, w_mu, w_sigma, b_mu, b_sigma)
    assert len(means) == len(variances) == len(stds) == n
    for m, v, s in zip(means, variances, stds):
        assert v >= b_sigma * b_sigma - 1e-12
        assert v >= 0.0
        assert math.isclose(s, math.sqrt(v), rel_tol=1e-12, abs_tol=1e-12)

    # Zero-sigma determinism: variance must be identically 0
    _, zero_vars, zero_stds = bayesian_linear_moments(features, w_mu, [0.0] * d, b_mu, 0.0)
    assert all(v == 0.0 for v in zero_vars)
    assert all(s == 0.0 for s in zero_stds)


def test_bayesian_linear_moments_matches_large_mc_limit() -> None:
    rng = random.Random(7)
    x = [[1.5, -0.5, 2.0], [-1.0, 0.25, 0.75]]
    w_mu = [0.4, -0.8, 1.2]
    w_sigma = [0.2, 0.3, 0.15]
    b_mu, b_sigma = 0.5, 0.25

    exact_mean, exact_var, _ = bayesian_linear_moments(x, w_mu, w_sigma, b_mu, b_sigma)

    def _mc_gen():
        for _ in range(8000):
            w = [rng.gauss(m, s) for m, s in zip(w_mu, w_sigma)]
            b = rng.gauss(b_mu, b_sigma)
            yield [b + sum(wj * xj for wj, xj in zip(w, row)) for row in x]

    mc_mean, mc_var, _ = aggregate_mc_predictions(_mc_gen())
    for em, mm, ev, mv in zip(exact_mean, mc_mean, exact_var, mc_var):
        assert math.isclose(em, mm, abs_tol=0.05)
        assert math.isclose(ev, mv, rel_tol=0.1, abs_tol=0.05)


# ---------------------------------------------------------------------------
# 6. One-sigma coverage, F1 race ranking, and probability simplex invariants
# ---------------------------------------------------------------------------


@given(
    n=st.integers(min_value=1, max_value=30),
    data=st.data(),
)
def test_one_sigma_coverage_bounds_and_std_monotonicity(n: int, data: st.DataObject) -> None:
    y_true = data.draw(st.lists(finite_floats, min_size=n, max_size=n))
    pred_mean = data.draw(st.lists(finite_floats, min_size=n, max_size=n))
    pred_std = data.draw(st.lists(nonneg_sigmas, min_size=n, max_size=n))
    wider_std = [s + 1.0 for s in pred_std]

    c1 = one_sigma_coverage(y_true, pred_mean, pred_std)
    c2 = one_sigma_coverage(y_true, pred_mean, wider_std)
    assert 0.0 <= c1 <= c2 <= 100.0


@given(
    positions=st.lists(
        st.floats(min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=20,
    )
)
def test_rank_drivers_ascending_and_deterministic(positions: list[float]) -> None:
    drivers = [f"D{i:02d}" for i in range(len(positions))]
    ranked = rank_drivers(drivers, positions)
    assert len(ranked) == len(drivers)
    assert {d for d, _ in ranked} == set(drivers)
    for (d1, p1), (d2, p2) in zip(ranked, ranked[1:]):
        assert p1 < p2 or (p1 == p2 and str(d1) <= str(d2))


@given(
    positions=st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=20,
    ),
    temperature=st.floats(min_value=0.2, max_value=50.0, allow_nan=False, allow_infinity=False),
    shift=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=150)
def test_position_win_probabilities_simplex_order_and_shift_invariance(
    positions: list[float], temperature: float, shift: float
) -> None:
    probs = position_win_probabilities(positions, temperature=temperature)
    assert len(probs) == len(positions)
    assert all(0.0 <= p <= 1.0 and math.isfinite(p) for p in probs)
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-9, abs_tol=1e-9)

    # Order-reversing monotonicity: lower predicted position => >= win probability
    for i in range(len(positions)):
        for j in range(len(positions)):
            if positions[i] < positions[j]:
                assert probs[i] >= probs[j]

    # Shift invariance: adding a constant to all predicted positions leaves simplex unchanged
    shifted_probs = position_win_probabilities([p + shift for p in positions], temperature=temperature)
    for a, b in zip(probs, shifted_probs):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 7. Notebook JSON & AST validation
# ---------------------------------------------------------------------------


def test_notebook_valid_json_syntax_and_leakage_free() -> None:
    nb_path = ROOT / "ApexHackTX.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 1
    full_source = "\n\n".join("".join(c["source"]) for c in code_cells)
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"ApexHackTX.ipynb#cell-{idx}")
    assert "from apex_core import" in full_source
    assert "validate_features" in full_source
    assert "group_train_val_split" in full_source
    assert "['laps', 'milliseconds_x', 'position_x', 'grid', 'points', 'year']" not in full_source
