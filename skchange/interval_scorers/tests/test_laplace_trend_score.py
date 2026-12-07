"""Tests for the LaplaceTrendScore, on synthetic data only."""

import numpy as np
import pytest
from scipy.optimize import linprog

from skchange.detectors import MovingWindow, SeededBinarySegmentation
from skchange.interval_scorers import L1RankTrendScore, LaplaceTrendScore
from skchange.interval_scorers._change_scores.l1_trend_score import (
    refine_laplace_trend_split,
)


def _primal_sad(design, y):
    """Sum of absolute deviations of the LAD fit, from the primal linear program."""
    n, p = design.shape
    return linprog(
        np.r_[np.zeros(p), np.ones(2 * n)],
        A_eq=np.hstack([design, np.eye(n), -np.eye(n)]),
        b_eq=y,
        bounds=[(None, None)] * p + [(0, None)] * (2 * n),
        method="highs",
    ).fun


def _direct_score(times, y, split):
    """Likelihood ratio statistic from two primal programs."""
    ones = np.ones(y.size)
    null = np.column_stack([ones, times])
    kink = np.column_stack([null, np.maximum(times - times[split], 0.0)])
    return 2 * y.size * np.log(_primal_sad(null, y) / _primal_sad(kink, y))


def _score(X, specs, **kwargs):
    scorer = LaplaceTrendScore(**kwargs).fit(X)
    return scorer.evaluate(scorer.precompute(X), specs)


def _kink_series(rng, n, kink, slope_change):
    t = np.arange(n)
    signal = 0.02 * t + slope_change * np.maximum(t - kink, 0)
    return (signal + rng.laplace(size=n))[:, None]


def test_matches_the_primal_likelihood_ratio():
    rng = np.random.default_rng(0)
    X = _kink_series(rng, 120, 70, 0.1)
    specs = np.array([[0, 30, 60], [40, 70, 120], [40, 90, 120], [10, 12, 15]])

    scores = _score(X, specs)

    for score, (start, split, end) in zip(scores[:, 0], specs):
        times = np.arange(end - start, dtype=float)
        expected = _direct_score(times, X[start:end, 0], split - start)
        assert score == pytest.approx(expected, rel=1e-6, abs=1e-8)


def test_matches_the_primal_likelihood_ratio_with_irregular_time_stamps():
    rng = np.random.default_rng(1)
    n = 80
    times = np.cumsum(rng.uniform(0.5, 2.0, size=n))
    y = 0.3 * np.maximum(times - times[40], 0.0) + rng.laplace(size=n)
    X = np.column_stack([times, y])
    specs = np.array([[0, 25, 80], [10, 40, 70]])

    scores = _score(X, specs, time_col=0)

    for score, (start, split, end) in zip(scores[:, 0], specs):
        expected = _direct_score(times[start:end], y[start:end], split - start)
        assert score == pytest.approx(expected, rel=1e-6, abs=1e-8)


def test_invariant_to_scale_shift_and_added_line():
    rng = np.random.default_rng(2)
    X = _kink_series(rng, 100, 50, 0.1)
    specs = np.array([[0, 30, 100], [0, 50, 100], [0, 70, 100]])
    t = np.arange(100)[:, None]

    base = _score(X, specs)
    transformed = _score(7.5 * X - 20.0 + 0.4 * t + 3.0, specs)

    np.testing.assert_allclose(transformed, base, rtol=1e-6, atol=1e-8)


def test_maximiser_locates_a_strong_kink_and_the_scores_are_non_negative():
    rng = np.random.default_rng(3)
    X = _kink_series(rng, 200, 100, 0.3)
    specs = np.array([[0, split, 200] for split in range(5, 195)])

    scores = _score(X, specs)[:, 0]

    assert np.all(scores >= 0.0)
    assert abs(specs[np.argmax(scores), 1] - 100) <= 3


@pytest.mark.parametrize("seed", range(3))
def test_maximiser_equals_the_lad_refinement_of_the_interval(seed):
    rng = np.random.default_rng(seed)
    X = _kink_series(rng, 100, 60, 0.5)
    specs = np.array([[0, split, 100] for split in range(5, 96)])

    scores = _score(X, specs)[:, 0]
    cache = L1RankTrendScore().fit(X).precompute(X)

    assert specs[np.argmax(scores), 1] == refine_laplace_trend_split(cache, 0, 100, 5)


@pytest.mark.parametrize("kind", ["constant", "exact_line", "ties"])
def test_degenerate_data_gives_finite_non_negative_scores(kind):
    t = np.arange(30, dtype=float)
    y = {"constant": np.ones(30), "exact_line": 2.0 * t + 1.0, "ties": t // 5}[kind]
    specs = np.array([[0, 10, 30], [0, 15, 30], [0, 1, 4], [0, 2, 3]])

    scores = _score(y[:, None], specs)

    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0)
    if kind != "ties":
        np.testing.assert_array_equal(scores, 0.0)


def test_strong_kink_does_not_make_the_solver_fail():
    # The dual simplex of HiGHS failed on such data before the trend was removed.
    rng = np.random.default_rng(4)
    t = np.arange(300, dtype=float)
    X = (3000.0 * np.maximum(t - 150, 0) + rng.standard_t(2, size=300))[:, None]
    specs = np.array([[0, split, 300] for split in range(20, 280, 10)])

    scores = _score(X, specs)

    assert np.all(np.isfinite(scores))
    assert abs(specs[np.argmax(scores), 1] - 150) <= 10


@pytest.mark.parametrize(
    "detector",
    [
        SeededBinarySegmentation(
            LaplaceTrendScore(), min_subinterval_length=10, max_interval_length=120
        ),
        MovingWindow(LaplaceTrendScore(), bandwidth=30),
    ],
)
def test_detectors_find_one_accurate_change_in_a_strong_kink(detector):
    rng = np.random.default_rng(5)
    X = _kink_series(rng, 200, 100, 0.5)

    cpts = detector.fit_predict(X)

    assert len(cpts) >= 1
    assert abs(int(np.asarray(cpts)[0]) - 100) <= 3


def test_detectors_find_nothing_in_laplace_noise():
    rng = np.random.default_rng(6)
    detector = SeededBinarySegmentation(
        LaplaceTrendScore(), min_subinterval_length=10, max_interval_length=100
    )

    assert detector.fit_predict(rng.laplace(size=(200, 1))).size == 0
