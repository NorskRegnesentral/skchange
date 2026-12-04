"""LAD rank score for a continuous change in slope."""

__author__ = ["johannvk"]

from numbers import Integral

import numpy as np
from scipy.optimize import linprog

from skchange.interval_scorers._base import BaseChangeScore
from skchange.interval_scorers._change_scores.continuous_linear_trend_score import (
    _cumulative_sum_trend_score_run,
)
from skchange.penalties import bic_penalty
from skchange.types import ArrayLike
from skchange.utils._param_validation import Interval, _fit_context
from skchange.utils._tags import SkchangeTags
from skchange.utils.validation import (
    check_interval_specs,
    check_is_fitted,
    check_time_col,
    validate_data,
)


def _scale_data(y: np.ndarray) -> np.ndarray | None:
    """Centre ``y`` by its median and scale it by its MAD (or max-abs fallback).

    Returns ``None`` for constant data.
    """
    y_centred = y - np.median(y)
    y_scale = np.median(np.abs(y_centred))
    if y_scale == 0.0:
        y_scale = np.abs(y_centred).max()
    if y_scale == 0.0:
        return None
    return y_centred / y_scale


def _scale_times(times: np.ndarray) -> np.ndarray:
    """Centre the times of an interval and scale them to ``[-1, 1]``."""
    t_centred = times - 0.5 * (times[0] + times[-1])
    return t_centred / np.abs(t_centred).max()


def _lad_dual(y_scaled: np.ndarray, design: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve ``max y'd`` subject to ``design'd = 0`` and ``-1 <= d_i <= 1``.

    By LP duality the optimal value is the sum of absolute deviations (SAD) of the
    least absolute deviations fit of ``y`` on ``design``, and ``d`` holds the signs
    of its residuals. Both are in the units of ``y_scaled``.
    """
    # A simplex vertex has at most as many fractional entries as there are
    # equations. An interior-point solution would not be unique with ties.
    result = linprog(
        -y_scaled,
        A_eq=design.T,
        b_eq=np.zeros(design.shape[1]),
        bounds=(-1.0, 1.0),
        method="highs-ds",
    )
    if result.status != 0:
        raise RuntimeError(f"The dual LAD linear program failed: {result.message}")
    return result.x, -result.fun


def _lad_dual_signs(y: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Solve the dual LAD linear program of an intercept-and-trend fit.

    Solves ``max y'd`` subject to ``Z'd = 0`` and ``-1 <= d_i <= 1``, with
    ``Z = [1, t]``. The solution is the vector of residual signs of the least
    absolute deviations (LAD) fit, with at most two fractional entries.

    The solution is invariant to shifting and rescaling the data and to adding a
    line to it, so ``y`` and ``t`` are centred and scaled to keep the solver
    tolerances meaningful.

    Parameters
    ----------
    y : np.ndarray of shape (n,)
        Data of one feature within one interval.
    times : np.ndarray of shape (n,)
        Time stamps of the interval.

    Returns
    -------
    d : np.ndarray of shape (n,)
        Dual solution.
    """
    y_scaled = _scale_data(y)
    if y_scaled is None:
        return np.zeros(y.size)

    design = np.column_stack([np.ones(y.size), _scale_times(times)])
    return _lad_dual(y_scaled, design)[0]


def _ternary_search_min(f, lo: int, hi: int) -> int:
    """Integer ternary search for the minimiser of ``f`` on ``[lo, hi]``.

    Exact if ``f`` is unimodal. Values of ``f`` are cached, so each split is
    evaluated at most once.
    """
    values: dict[int, float] = {}

    def cached(k: int) -> float:
        if k not in values:
            values[k] = f(k)
        return values[k]

    while hi - lo > 3:
        m1 = lo + (hi - lo) // 3
        m2 = hi - (hi - lo) // 3
        if cached(m1) <= cached(m2):
            hi = m2
        else:
            lo = m1
    return min(range(lo, hi + 1), key=cached)


class L1TrendScore(BaseChangeScore):
    r"""Least absolute deviations rank score for a continuous change in slope.

    A robust counterpart to :class:`ContinuousLinearTrendScore`. For an interval,
    the model with a single straight line is fitted once by least absolute
    deviations (LAD). Let :math:`\hat d` be the signs of its residuals, with the
    at most two observations on the line given the fractional values that make the
    LAD normal equations hold. The score for a kink at split :math:`p` is the
    regression rank score

    .. math::

        RS(p) = \frac{(h_p^\top \hat d)^2}{\lVert \tilde h_p \rVert^2},

    where :math:`h_p = (t - t_p)_+` is the kink regressor and :math:`\tilde h_p`
    is :math:`h_p` with intercept and slope projected out. This is the formula of
    :class:`ContinuousLinearTrendScore`, with the least squares residuals replaced
    by their signs and the noise variance replaced by one.

    Under no change, the score is asymptotically :math:`\chi^2_1` at a fixed split
    for any i.i.d. noise with median zero. It is therefore invariant to the scale
    of the data, needs no noise scale estimate, and is insensitive to the size of
    outliers.

    One linear program is solved per interval and feature. When consecutive rows
    share ``start`` and ``end``, as in ``SeededBinarySegmentation``, all their
    splits are scored after that single fit, in O(1) per split.

    .. note::

        The split with the largest score is not a consistent estimate of the
        location of a strong change in slope. It is fine for detection. To locate
        the changes, use :func:`refine_seeded_changepoints` on a fitted
        :class:`SeededBinarySegmentation`, which relocates each selected change by
        an exact LAD fit (see :func:`refine_l1_trend_split`).

    Parameters
    ----------
    time_col : int or None, default=None
        Column index to use as time stamps for calculating the piecewise linear
        trends. If ``None``, time steps are assumed to be evenly spaced. The column
        must be strictly monotonically increasing.

        .. experimental::
            Support for ``time_col`` is experimental and the API may change.

    Notes
    -----
    Scores of several features are returned per column, and the penalty is
    applied after aggregation by the detector, as for other change scores. The
    default penalty is the BIC penalty of :class:`ContinuousLinearTrendScore`,
    which is conservative for this score.

    Evaluating rows that all have different intervals, as ``MovingWindow`` does,
    solves one linear program per row and is slow.

    References
    ----------
    .. [1] Gutenbrunner, C., Jurečková, J., Koenker, R., & Portnoy, S. (1993).
       Tests of linear hypotheses based on regression rank scores. Journal of
       Nonparametric Statistics, 2(4), 307-331.
    .. [2] Koenker, R. (2005). Quantile Regression. Cambridge University Press.

    Examples
    --------
    >>> import numpy as np
    >>> from skchange.interval_scorers import L1TrendScore
    >>> X = np.random.default_rng(0).laplace(size=(100, 2))
    >>> scorer = L1TrendScore()
    >>> scorer.fit(X)
    L1TrendScore()
    >>> cache = scorer.precompute(X)
    >>> scores = scorer.evaluate(cache, np.array([[0, 25, 50], [50, 75, 100]]))
    >>> scores.shape
    (2, 2)
    """

    _parameter_constraints: dict = {
        "time_col": [Interval(Integral, 0, None, closed="left"), None],
    }

    def __init__(self, time_col: int | None = None):
        self.time_col = time_col

    def __sklearn_tags__(self) -> SkchangeTags:
        """Return tags marking this scorer as detecting continuous (kink) changes."""
        tags = super().__sklearn_tags__()
        tags.interval_scorer_tags.linear_trend_segment = True
        tags.input_tags.timestamps = self.time_col is not None
        return tags

    @property
    def min_size(self) -> int:
        """Minimum interval size (2: at least 1 sample on each side of the split)."""
        return 2

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X: ArrayLike, y: ArrayLike | None = None):
        """Fit the score by validating the data and locating the time column.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : None
            Ignored.

        Returns
        -------
        self : L1TrendScore
        """
        X = validate_data(self, X, ensure_2d=True, dtype=np.float64, reset=True)

        if self.time_col is not None:
            check_time_col(X, self.time_col, self.__class__.__name__)
            all_cols = np.arange(X.shape[1])
            self.value_cols_ = all_cols[all_cols != self.time_col]
        else:
            self.value_cols_ = list(range(X.shape[1]))

        return self

    def precompute(self, X: ArrayLike) -> dict:
        """Store data and time stamps for segment-wise evaluation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to precompute.

        Returns
        -------
        cache : dict
        """
        check_is_fitted(self)
        X = validate_data(self, X, ensure_2d=True, dtype=np.float64, reset=False)

        data = X[:, self.value_cols_]
        if self.time_col is not None:
            times = X[:, self.time_col].astype(np.float64)
            times = times - times[0]
        else:
            times = np.arange(X.shape[0], dtype=np.float64)

        return {"X": data, "times": times}

    def evaluate(self, cache: dict, interval_specs: ArrayLike) -> np.ndarray:
        """Evaluate the LAD rank score on intervals.

        Parameters
        ----------
        cache : dict
            Output from :meth:`precompute`.
        interval_specs : array-like of shape (n_intervals, 3)
            Each row is ``[start, split, end)``. Consecutive rows with the same
            ``start`` and ``end`` share one linear program per feature.

        Returns
        -------
        scores : ndarray of shape (n_intervals, n_features)
            Score for each interval and feature.
        """
        check_is_fitted(self)
        interval_specs = check_interval_specs(interval_specs, self.interval_specs_ncols)
        starts = interval_specs[:, 0]
        splits = interval_specs[:, 1]
        ends = interval_specs[:, 2]
        X = cache["X"]
        times = cache["times"]

        n_rows = interval_specs.shape[0]
        n_features = X.shape[1]
        scores = np.zeros((n_rows, n_features))

        if n_rows == 0:
            return scores

        new_run = (np.diff(starts) != 0) | (np.diff(ends) != 0)
        run_bounds = np.concatenate(([0], np.flatnonzero(new_run) + 1, [n_rows]))
        for row_start, row_stop in zip(run_bounds[:-1], run_bounds[1:]):
            start = starts[row_start]
            end = ends[row_start]
            interval_times = times[start:end]

            dual = np.empty((end - start, n_features))
            for j in range(n_features):
                dual[:, j] = _lad_dual_signs(X[start:end, j], interval_times)

            # The kernel of ``ContinuousLinearTrendScore`` applied to the dual
            # vector ``d`` gives ``(h'd)^2 / ||h~||^2``, as ``Z'd = 0``.
            _cumulative_sum_trend_score_run(
                scores[row_start:row_stop],
                0,
                row_stop - row_start,
                splits[row_start:row_stop] - start,
                0,
                end - start,
                dual,
                interval_times,
            )

        return scores

    def get_default_penalty(self) -> float:
        """Get the default BIC penalty.

        The model has 3 free parameters per value feature (intercept, slope, slope
        change); a time column is not a feature.

        Returns
        -------
        float
        """
        check_is_fitted(self)
        return bic_penalty(self.n_samples_in_, 3 * len(self.value_cols_))


def refine_l1_trend_split(
    cache: dict, start: int, end: int, min_segment_length: int
) -> int:
    r"""Locate a change in slope in one interval by the exact LAD fit with a kink.

    Minimises the sum over features of :math:`\mathrm{SAD}_1(p) /
    \mathrm{SAD}_0`, where :math:`\mathrm{SAD}_1(p)` is the sum of absolute
    deviations of the LAD fit with a kink at split :math:`p` and
    :math:`\mathrm{SAD}_0` that of the fit without. The normalisation is the joint
    Laplace likelihood with the no-change scale estimate, and makes the features
    comparable without a separate scale estimate. The minimum is found by an
    integer ternary search that does not start from the rank score maximiser, and
    is exact when the profile is unimodal. One linear program per feature and
    evaluated split is solved, about ``log(interval length)`` splits in total.

    The split with the largest :class:`L1TrendScore` in an interval is not a
    consistent estimate of the location of a strong change in slope. This function
    is the more accurate, and more expensive, alternative. Use it for an interval
    that has already been selected, for example through
    :func:`refine_seeded_changepoints`.

    Parameters
    ----------
    cache : dict
        Output from :meth:`L1TrendScore.precompute`.
    start : int
        Start of the interval.
    end : int
        End of the interval (exclusive).
    min_segment_length : int
        Minimum number of samples on each side of the split.

    Returns
    -------
    split : int
        Split in ``[start + min_segment_length, end - min_segment_length]``. The
        midpoint of that range if all features are constant in the interval.
    """
    lo = int(start + min_segment_length)
    hi = int(end - min_segment_length)
    if hi < lo:
        raise ValueError(
            f"The interval [{start}, {end}) is too short for "
            f"min_segment_length={min_segment_length}."
        )

    times = _scale_times(cache["times"][start:end])
    ones = np.ones(end - start)
    null_design = np.column_stack([ones, times])

    features = []
    for j in range(cache["X"].shape[1]):
        y_scaled = _scale_data(cache["X"][start:end, j])
        if y_scaled is None:
            continue
        sad_0 = _lad_dual(y_scaled, null_design)[1]
        if sad_0 > 1e-12:
            features.append((y_scaled, sad_0))
    if len(features) == 0:
        return (lo + hi) // 2

    def objective(split: int) -> float:
        hinge = np.maximum(times - times[split - start], 0.0)
        design = np.column_stack([ones, times, hinge])
        return sum(_lad_dual(y, design)[1] / sad_0 for y, sad_0 in features)

    return _ternary_search_min(objective, lo, hi)


def refine_seeded_changepoints(
    detector, X: ArrayLike, refine_split=refine_l1_trend_split
) -> np.ndarray:
    """Select changepoints from a seeded binary segmentation, refining each split.

    Runs ``detector.predict_all(X)`` and repeats the selection of the detector
    (``"greedy"`` or ``"narrowest"``) on the seeded intervals it returns. The split
    of each selected interval is located by ``refine_split`` instead of by the
    raw maximiser of the scores, and the intervals containing the *refined* split
    are then removed. This prevents duplicate detections of one change when the
    raw maximiser of a long interval is biased, as it is for
    :class:`L1TrendScore` and a strong change in slope.

    The detector is not modified, and the intervals and their scores, and hence
    which intervals are selected first, are those of ``predict_all``.

    Parameters
    ----------
    detector : SeededBinarySegmentation
        A fitted detector whose ``change_score_`` is an :class:`L1TrendScore`, or
        another score that works with ``refine_split``.
    X : array-like of shape (n_samples, n_features)
        Time series to analyse. Passed to ``detector.predict_all`` and to the
        ``precompute`` method of ``detector.change_score_``.
    refine_split : callable, default=refine_l1_trend_split
        Called as ``refine_split(cache, start, end, min_segment_length)`` with the
        output of ``detector.change_score_.precompute(X)``. Must return a split in
        ``[start + min_segment_length, end - min_segment_length]``.

    Returns
    -------
    changepoints : np.ndarray of shape (n_changepoints,)
        Sorted unique integer indices of detected changepoints, with the same
        meaning as the output of ``detector.predict``.
    """
    check_is_fitted(detector)
    result = detector.predict_all(X)
    starts = result["interval_starts"]
    ends = result["interval_ends"]
    remaining = result["interval_max_scores"].copy()
    narrowest = detector.selection_method == "narrowest"
    cache = detector.change_score_.precompute(X)

    cpts = []
    while (candidates := np.flatnonzero(remaining > 0)).size > 0:
        if narrowest:
            i = candidates[np.argmin(ends[candidates] - starts[candidates])]
        else:
            i = candidates[np.argmax(remaining[candidates])]
        cpt = int(
            refine_split(
                cache, int(starts[i]), int(ends[i]), detector.min_subinterval_length_
            )
        )
        cpts.append(cpt)
        remaining[(cpt >= starts) & (cpt < ends)] = 0.0
        remaining[i] = 0.0  # Guarantees progress even for a split outside the interval.
    return np.unique(np.array(cpts, dtype=np.intp))
