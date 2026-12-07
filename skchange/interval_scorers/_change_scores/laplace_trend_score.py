"""Laplace likelihood ratio score for a continuous change in slope."""

__author__ = ["johannvk"]

import numpy as np

from skchange.interval_scorers._change_scores.l1_trend_score import (
    _lad_dual,
    _lad_null_fit,
    _LinearTrendLADScore,
    _scale_data,
    _scale_times,
)
from skchange.types import ArrayLike
from skchange.utils.validation import check_interval_specs, check_is_fitted

# Smallest ratio SAD_1 / SAD_0 that is used, which bounds the score when the line
# with a kink fits (nearly) exactly.
_MIN_SAD_RATIO = 1e-12


class LaplaceTrendScore(_LinearTrendLADScore):
    r"""Laplace likelihood ratio score for a continuous change in slope.

    For an interval of :math:`m` observations, the model with a single straight
    line is compared with the model with a continuous kink at the split :math:`p`.
    Both are fitted by maximum likelihood under i.i.d. Laplace noise, which is the
    least absolute deviations (LAD) fit. With :math:`\mathrm{SAD}_0` and
    :math:`\mathrm{SAD}_1(p)` the sums of absolute deviations of the two fits, the
    maximised Laplace log likelihood is :math:`-m \log(2 \mathrm{SAD} / m) - m`
    for each model, and the likelihood ratio statistic is

    .. math::

        LR(p) = 2 m \log \frac{\mathrm{SAD}_0}{\mathrm{SAD}_1(p)}.

    The noise scale is the maximum likelihood estimate within the interval under
    each model. No noise scale needs to be supplied, and the score is invariant to
    shifting and rescaling the data and to adding a line to it.

    This is the maximised counterpart of :class:`L1RankTrendScore`, which is the
    score test of the same hypothesis. It is also the objective that
    :func:`refine_laplace_trend_split` minimises. Its maximiser over the splits is
    the LAD estimate of the location of the change, so it does not need the
    refinement step that the rank score needs. The price is one linear program per
    evaluated split instead of one per interval.

    .. note::

        Under no change, the statistic is asymptotically :math:`\chi^2_1` only if
        the noise is Laplace. For other symmetric noise it is a constant times
        :math:`\chi^2_1`, where the constant depends on the noise distribution, so
        the penalty or threshold must be calibrated for the data at hand. The
        rank score of :class:`L1RankTrendScore` is :math:`\chi^2_1` for any i.i.d.
        noise with median zero.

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
    default penalty is the BIC penalty of :class:`ContinuousLinearTrendScore`.

    The null fit is computed once per interval and feature, with a compiled
    kernel when numba is available. Each row with a split solves one linear
    program of about 3-4 ms for an interval of 200 observations, so a detector
    that evaluates many splits per interval, such as ``SeededBinarySegmentation``,
    is much slower than with :class:`L1RankTrendScore`. ``MovingWindow``
    evaluates one split per window and is affordable.

    The linear program is solved in its dual form, after subtracting the least
    squares fit of the line with a kink from the data. This leaves the optimum
    unchanged and is needed for the solver to be reliable when the change is
    strong. A single least squares fit of the line without a kink, per interval,
    is also exact but does not remove the kink from the data, and does not remove
    the solver failures.

    Intervals with fewer than four observations, and splits that leave fewer than
    one observation on either side, get the score zero.

    References
    ----------
    .. [1] Koenker, R. (2005). Quantile Regression. Cambridge University Press.

    Examples
    --------
    >>> import numpy as np
    >>> from skchange.interval_scorers import LaplaceTrendScore
    >>> X = np.random.default_rng(0).laplace(size=(100, 2))
    >>> scorer = LaplaceTrendScore()
    >>> scorer.fit(X)
    LaplaceTrendScore()
    >>> cache = scorer.precompute(X)
    >>> scores = scorer.evaluate(cache, np.array([[0, 25, 50], [50, 75, 100]]))
    >>> scores.shape
    (2, 2)
    """

    def evaluate(self, cache: dict, interval_specs: ArrayLike) -> np.ndarray:
        """Evaluate the Laplace likelihood ratio score on intervals.

        Parameters
        ----------
        cache : dict
            Output from :meth:`precompute`.
        interval_specs : array-like of shape (n_intervals, 3)
            Each row is ``[start, split, end)``. Consecutive rows with the same
            ``start`` and ``end`` share the null fit of each feature.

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
        scores = np.zeros((n_rows, X.shape[1]))
        if n_rows == 0:
            return scores

        new_run = (np.diff(starts) != 0) | (np.diff(ends) != 0)
        run_bounds = np.concatenate(([0], np.flatnonzero(new_run) + 1, [n_rows]))
        for row_start, row_stop in zip(run_bounds[:-1], run_bounds[1:]):
            start = starts[row_start]
            end = ends[row_start]
            size = end - start
            if size < 4:
                continue

            interval_times = _scale_times(times[start:end])
            ones = np.ones(size)
            for j in range(X.shape[1]):
                y_scaled = _scale_data(X[start:end, j])
                if y_scaled is None:
                    continue
                sad_0 = _lad_null_fit(y_scaled, interval_times)[1]
                if sad_0 <= 1e-12:
                    continue

                for row in range(row_start, row_stop):
                    k = splits[row] - start
                    if k < 1 or k > size - 2:
                        continue
                    hinge = np.maximum(interval_times - interval_times[k], 0.0)
                    design = np.column_stack([ones, interval_times, hinge])
                    sad_1 = _lad_dual(y_scaled, design)[1]
                    ratio = max(sad_1 / sad_0, _MIN_SAD_RATIO)
                    scores[row, j] = max(-2.0 * size * np.log(ratio), 0.0)

        return scores
