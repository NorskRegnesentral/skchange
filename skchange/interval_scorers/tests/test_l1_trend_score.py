"""Tests for the L1RankTrendScore, on synthetic data only."""

import numpy as np
import pytest
from scipy.optimize import linprog

from skchange.detectors import SeededBinarySegmentation
from skchange.interval_scorers import (
    ContinuousLinearTrendScore,
    L1RankTrendScore,
    refine_laplace_trend_split,
    refine_seeded_changepoints,
)
from skchange.interval_scorers._change_scores import l1_trend_score as l1_module
from skchange.interval_scorers._change_scores.l1_trend_score import (
    _lad_dual_signs,
)
from skchange.utils._numba import numba_available


def _all_splits_specs(intervals, min_size=1):
    """Expand ``(start, end)`` intervals into rows ``[start, split, end]``."""
    return np.array(
        [[s, b, e] for s, e in intervals for b in range(s + min_size, e - min_size)],
        dtype=np.int64,
    )


def _direct_rank_score(times, d, split):
    """Rank score by explicit projection of the kink regressor."""
    design = np.column_stack([np.ones(times.size), times])
    h = np.maximum(times - times[split], 0.0)
    h_tilde = h - design @ np.linalg.lstsq(design, h, rcond=None)[0]
    return (h @ d) ** 2 / (h_tilde @ h_tilde)


def _lad_sad(times, y):
    """Sum of absolute deviations of the LAD line, from the primal linear program."""
    n = y.size
    design = np.column_stack([np.ones(n), times])
    cost = np.r_[np.zeros(2), np.ones(2 * n)]
    a_eq = np.hstack([design, np.eye(n), -np.eye(n)])
    bounds = [(None, None)] * 2 + [(0, None)] * (2 * n)
    return linprog(cost, A_eq=a_eq, b_eq=y, bounds=bounds, method="highs").fun


def _score(X, specs, **kwargs):
    scorer = L1RankTrendScore(**kwargs).fit(X)
    return scorer.evaluate(scorer.precompute(X), specs)


@pytest.mark.parametrize("n", [3, 4, 25, 120])
def test_dual_signs_are_residual_signs_of_the_lad_fit(n):
    rng = np.random.default_rng(n)
    times = np.sort(rng.uniform(0, 50, size=n))
    y = 0.3 * times + rng.laplace(size=n)

    d = _lad_dual_signs(y, times)
    design = np.column_stack([np.ones(n), times])

    assert np.all(np.abs(d) <= 1.0 + 1e-9)
    np.testing.assert_allclose(design.T @ d, 0.0, atol=1e-6 * max(1.0, times.max()))
    # Strong duality: the dual objective is the minimal sum of absolute deviations.
    np.testing.assert_allclose(y @ d, _lad_sad(times, y), rtol=1e-7, atol=1e-7)
    assert np.sum(np.abs(d) < 1.0 - 1e-7) <= 2


def _tied_series(kind, n, rng):
    times = np.arange(n, dtype=float)
    if kind == "continuous":
        return times, 0.3 * times + rng.laplace(size=n)
    if kind == "rounded":
        return times, np.round(2.0 * rng.laplace(size=n))
    # Half of the points lie exactly on a line, the rest are noise around it.
    y = 3.0 + 2.0 * times + 3.0 * rng.laplace(size=n)
    on_line = rng.random(n) < 0.5
    y[on_line] = 3.0 + 2.0 * times[on_line]
    return times, y


@pytest.mark.parametrize("use_kernel", [True, False])
@pytest.mark.parametrize("kind", ["continuous", "rounded", "half_on_line"])
def test_null_fit_dual_is_a_valid_optimal_dual_also_with_ties(
    kind, use_kernel, monkeypatch
):
    monkeypatch.setattr(l1_module, "numba_available", use_kernel)
    rng = np.random.default_rng(11)
    for _ in range(10):
        times, y = _tied_series(kind, 60, rng)
        d = _lad_dual_signs(y, times)

        design = np.column_stack([np.ones(y.size), times])
        assert np.all(np.abs(d) <= 1.0 + 1e-9)
        np.testing.assert_allclose(design.T @ d, 0.0, atol=1e-7 * times.max())
        np.testing.assert_allclose(y @ d, _lad_sad(times, y), rtol=1e-7, atol=1e-7)


@pytest.mark.skipif(not numba_available, reason="the pivot kernel needs numba")
def test_null_fit_kernel_matches_the_linear_program_and_skips_it(monkeypatch):
    rng = np.random.default_rng(12)
    cases = []
    for n in (4, 20, 150):
        times = np.sort(rng.uniform(-1, 1, size=n))
        cases.append((times, rng.laplace(size=n) + times))
    expected = [
        l1_module._lad_dual(y, np.column_stack([np.ones(y.size), t])) for t, y in cases
    ]

    def fail(*args, **kwargs):
        raise AssertionError("The linear program must not be solved without ties.")

    monkeypatch.setattr(l1_module, "_lad_dual", fail)
    for (times, y), (d_lp, sad_lp) in zip(cases, expected):
        d, sad = l1_module._lad_null_fit(y, times)
        np.testing.assert_allclose(d, d_lp, atol=1e-9)
        np.testing.assert_allclose(sad, sad_lp, rtol=1e-9)


def test_null_fit_with_repeated_time_stamps_falls_back_to_the_linear_program():
    rng = np.random.default_rng(13)
    times = np.repeat(np.arange(10, dtype=float), 3)
    y = rng.laplace(size=times.size)

    d, sad = l1_module._lad_null_fit(y, times)

    np.testing.assert_allclose(y @ d, sad, rtol=1e-9)
    np.testing.assert_allclose(sad, _lad_sad(times, y), rtol=1e-7)


def test_matches_direct_projection_regular_times_multivariate():
    rng = np.random.default_rng(0)
    X = rng.laplace(size=(150, 2)).cumsum(axis=0) * 0.1
    intervals = [(0, 150), (20, 90), (100, 104)]
    specs = _all_splits_specs(intervals)

    scores = _score(X, specs)

    times = np.arange(150, dtype=float)
    expected = np.empty_like(scores)
    for row, (start, split, end) in enumerate(specs):
        for j in range(2):
            d = _lad_dual_signs(X[start:end, j], times[start:end])
            expected[row, j] = _direct_rank_score(times[start:end], d, split - start)
    np.testing.assert_allclose(scores, expected, rtol=1e-6, atol=1e-8)


def test_matches_direct_projection_irregular_times():
    rng = np.random.default_rng(1)
    n = 100
    times = np.cumsum(rng.uniform(0.2, 3.0, size=n))
    X = np.column_stack([times, rng.laplace(size=n)])
    specs = _all_splits_specs([(0, n), (30, 80)])

    scores = _score(X, specs, time_col=0)

    rel_times = times - times[0]
    expected = np.array(
        [
            _direct_rank_score(
                rel_times[s:e],
                _lad_dual_signs(X[s:e, 1], rel_times[s:e]),
                b - s,
            )
            for s, b, e in specs
        ]
    )
    np.testing.assert_allclose(scores[:, 0], expected, rtol=1e-6, atol=1e-8)


def test_rows_in_any_order_give_the_same_scores():
    """Interleaved rows form runs of length one but must score identically."""
    rng = np.random.default_rng(2)
    X = rng.laplace(size=(80, 1))
    specs = _all_splits_specs([(0, 40), (20, 80)])
    order = rng.permutation(specs.shape[0])

    np.testing.assert_allclose(
        _score(X, specs[order]), _score(X, specs)[order], rtol=1e-10, atol=1e-12
    )


def test_invariant_to_scale_shift_and_added_line():
    rng = np.random.default_rng(3)
    n = 120
    y = rng.laplace(size=n)
    specs = _all_splits_specs([(0, n)], min_size=2)
    t = np.arange(n)

    base = _score(y[:, None], specs)
    transformed = _score((250.0 * y + 17.0 + 3.0 * t - 0.2 * t)[:, None], specs)

    np.testing.assert_allclose(transformed, base, rtol=1e-6, atol=1e-8)


def test_robust_to_a_gross_outlier_unlike_the_gaussian_score():
    rng = np.random.default_rng(4)
    n = 100
    y = rng.laplace(size=n)
    y_outlier = y.copy()
    y_outlier[60] += 1e4
    specs = _all_splits_specs([(0, n)], min_size=2)

    def relative_change(scorer_class):
        scorer = scorer_class().fit(y[:, None])
        clean = scorer.evaluate(scorer.precompute(y[:, None]), specs)
        dirty = scorer.evaluate(scorer.precompute(y_outlier[:, None]), specs)
        return np.max(np.abs(dirty - clean)) / np.max(clean)

    assert relative_change(L1RankTrendScore) < 10.0
    assert relative_change(ContinuousLinearTrendScore) > 1e3


@pytest.mark.parametrize("kind", ["constant", "flat_segment", "quantised"])
def test_degenerate_data_gives_finite_non_negative_scores(kind):
    rng = np.random.default_rng(5)
    n = 100
    if kind == "constant":
        y = np.full(n, 3.0)
    elif kind == "flat_segment":
        y = rng.laplace(size=n)
        y[30:80] = y[30]
    else:
        y = np.round(rng.normal(size=n) * 2.0)
    specs = _all_splits_specs([(0, n), (10, 70)], min_size=2)

    scores = _score(y[:, None], specs)

    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0)


def test_short_interval_far_from_time_origin():
    """Per-interval sums must not lose precision at large time offsets."""
    rng = np.random.default_rng(6)
    n = 1_000_000
    noise = rng.laplace(size=200)
    X = np.zeros((n, 1))
    X[n - 200 :, 0] = 0.01 * np.arange(200) + noise
    far = _all_splits_specs([(n - 200, n)], min_size=2)

    X_short = X[n - 200 :]
    near = _all_splits_specs([(0, 200)], min_size=2)

    np.testing.assert_allclose(_score(X, far), _score(X_short, near), rtol=1e-8)


@pytest.mark.parametrize("noise", ["gaussian", "laplace", "student_t3"])
def test_null_rejection_rate_at_fixed_split_is_nominal(noise):
    """Rank score is chi-squared(1) at a fixed split for any i.i.d. noise."""
    rng = np.random.default_rng(7)
    n, n_series, split = 100, 300, 50
    draw = {
        "gaussian": lambda size: rng.normal(size=size),
        "laplace": lambda size: rng.laplace(size=size),
        "student_t3": lambda size: rng.standard_t(3, size=size),
    }[noise]
    X = draw((n, n_series))
    specs = np.array([[0, split, n]])

    scorer = L1RankTrendScore().fit(X)
    scores = scorer.evaluate(scorer.precompute(X), specs)

    # 5% nominal, 300 series: a binomial standard error of about 0.013.
    rejection_rate = np.mean(scores[0] > 3.84)
    assert 0.01 < rejection_rate < 0.10


def test_detects_a_strong_kink_with_narrowest_selection():
    rng = np.random.default_rng(8)
    n, kink = 400, 200
    t = np.arange(n)
    y = 0.02 * t + 0.5 * np.maximum(t - kink, 0) + rng.laplace(size=n)

    detector = SeededBinarySegmentation(
        L1RankTrendScore(),
        selection_method="narrowest",
        min_subinterval_length=10,
        max_interval_length=100,
    )
    changepoints = detector.fit_predict(y[:, None])
    # The argmax of the rank score is biased, so the tolerance is generous.
    assert changepoints.size == 1
    assert abs(changepoints[0] - kink) <= 10

    no_change = detector.fit_predict(rng.laplace(size=(n, 1)))
    assert no_change.size == 0


def _kink_series(rng, n, kink, slope_change, n_features=1):
    """Synthetic Laplace noise around a line with a kink at ``kink``."""
    t = np.arange(n)
    signal = 0.02 * t + slope_change * np.maximum(t - kink, 0)
    return signal[:, None] + rng.laplace(size=(n, n_features))


@pytest.mark.parametrize("seed", range(5))
def test_lad_dual_of_a_strong_kink_matches_the_primal_program(seed):
    # A strong kink makes the scaled data large. The dual simplex of HiGHS failed on
    # such heavy-tailed series before the trend was removed from the objective.
    rng = np.random.default_rng(seed)
    n = 300
    t = np.arange(n, dtype=float)
    y = 3.0 * np.maximum(t - 150, 0) + rng.standard_t(3, size=n)
    y_scaled = l1_module._scale_data(y)
    times = l1_module._scale_times(t)
    design = np.column_stack([np.ones(n), times, np.maximum(times - times[150], 0)])

    d, sad = l1_module._lad_dual(y_scaled, design)

    primal = linprog(
        np.r_[np.zeros(3), np.ones(2 * n)],
        A_eq=np.hstack([design, np.eye(n), -np.eye(n)]),
        b_eq=y_scaled,
        bounds=[(None, None)] * 3 + [(0, None)] * (2 * n),
        method="highs-ipm",
    )
    assert sad == pytest.approx(primal.fun, rel=1e-6)
    assert np.max(np.abs(design.T @ d)) < 1e-8
    assert np.max(np.abs(d)) <= 1.0 + 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_refine_laplace_trend_split_locates_a_strong_kink(seed):
    rng = np.random.default_rng(seed)
    X = _kink_series(rng, 100, 60, 0.5)
    scorer = L1RankTrendScore().fit(X)

    split = refine_laplace_trend_split(scorer.precompute(X), 0, 100, 5)

    assert isinstance(split, int)
    assert abs(split - 60) <= 3


def test_refine_laplace_trend_split_uses_all_features_and_respects_the_eligible_range():
    rng = np.random.default_rng(3)
    X = np.hstack([_kink_series(rng, 100, 40, 0.5), rng.laplace(size=(100, 1))])
    cache = L1RankTrendScore().fit(X).precompute(X)

    assert abs(refine_laplace_trend_split(cache, 0, 100, 5) - 40) <= 3
    # A kink outside the eligible range gives the nearest eligible split.
    assert refine_laplace_trend_split(cache, 0, 100, 50) == 50
    with pytest.raises(ValueError, match="too short"):
        refine_laplace_trend_split(cache, 0, 100, 51)


def test_refine_laplace_trend_split_with_irregular_time_stamps():
    rng = np.random.default_rng(4)
    n = 100
    times = np.cumsum(rng.uniform(0.5, 1.5, size=n))
    y = 0.5 * np.maximum(times - times[60], 0) + rng.laplace(size=n)
    X = np.column_stack([times, y])
    scorer = L1RankTrendScore(time_col=0).fit(X)

    assert abs(refine_laplace_trend_split(scorer.precompute(X), 0, n, 5) - 60) <= 3


def test_refine_laplace_trend_split_of_constant_data_is_the_midpoint():
    X = np.ones((40, 2))
    cache = L1RankTrendScore().fit(X).precompute(X)
    assert refine_laplace_trend_split(cache, 0, 40, 5) == 20


def test_refine_laplace_trend_split_number_of_linear_programs_is_logarithmic(
    monkeypatch,
):
    rng = np.random.default_rng(5)
    X = _kink_series(rng, 200, 120, 0.5)
    cache = L1RankTrendScore().fit(X).precompute(X)

    n_calls = 0
    original = l1_module._lad_dual

    def counting_lad_dual(*args, **kwargs):
        nonlocal n_calls
        n_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(l1_module, "_lad_dual", counting_lad_dual)
    refine_laplace_trend_split(cache, 0, 200, 5)

    # One fit of the null model, then a ternary search over 191 splits.
    assert n_calls <= 25


@pytest.mark.parametrize("selection_method", ["greedy", "narrowest"])
def test_refine_seeded_changepoints_gives_one_accurate_detection_of_a_strong_kink(
    selection_method,
):
    rng = np.random.default_rng(6)
    kink = 200
    X = _kink_series(rng, 400, kink, 0.5)
    detector = SeededBinarySegmentation(
        L1RankTrendScore(),
        selection_method=selection_method,
        min_subinterval_length=10,
        max_interval_length=100,
    ).fit(X)
    before = detector.predict_all(X)

    changepoints = refine_seeded_changepoints(detector, X)

    assert changepoints.dtype == np.intp
    assert changepoints.size == 1
    assert abs(changepoints[0] - kink) <= 3
    # The detector is untouched: ``predict_all`` gives the same output as before.
    after = detector.predict_all(X)
    for key, value in before.items():
        np.testing.assert_array_equal(after[key], value)


def test_refine_seeded_changepoints_of_data_without_a_change_is_empty():
    rng = np.random.default_rng(9)
    X = rng.laplace(size=(400, 1))
    detector = SeededBinarySegmentation(
        L1RankTrendScore(), min_subinterval_length=10, max_interval_length=100
    ).fit(X)

    assert refine_seeded_changepoints(detector, X).size == 0


@pytest.mark.parametrize("selection_method", ["greedy", "narrowest"])
def test_refine_seeded_changepoints_with_argmax_refiner_matches_the_detector(
    selection_method,
):
    # A refinement that returns the raw argmax of the scores must reproduce the
    # selection of the detector exactly, also with several changes.
    rng = np.random.default_rng(7)
    t = np.arange(600)
    signal = 0.5 * np.maximum(t - 150, 0) - 0.8 * np.maximum(t - 400, 0)
    X = (signal + rng.normal(size=600))[:, None]
    detector = SeededBinarySegmentation(
        ContinuousLinearTrendScore(),
        penalty=40.0,
        selection_method=selection_method,
        min_subinterval_length=10,
    ).fit(X)

    def argmax_split(cache, start, end, min_segment_length):
        splits = np.arange(start + min_segment_length, end - min_segment_length + 1)
        specs = np.column_stack(
            [np.full(splits.size, start), splits, np.full(splits.size, end)]
        )
        scores = detector.change_score_.evaluate(cache, specs)[:, 0]
        return int(splits[np.argmax(scores)])

    expected = detector.predict(X)
    assert expected.size >= 2
    np.testing.assert_array_equal(
        refine_seeded_changepoints(detector, X, refine_split=argmax_split), expected
    )
