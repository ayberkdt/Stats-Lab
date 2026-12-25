"""A linear aging model fitted from readings that are rounded to a step.

The deterministic aging model of
:mod:`uncertis.measurement.signal.instrument_chain_inference` (the sensitivity
``s_k = s0 + r t_k`` with a constant rate, the stochastic model at zero
process variance) reads ``y_k = x_k (s0 + r t_k) + e_k`` with
``e_k ~ N(0, sd^2)``. When the instrument reports only a code ``c_k`` of a
resolution step ``h``, each reading is known to lie in a cell
``[(c_k - 1/2) h, (c_k + 1/2) h)``:

- the interval likelihood of the codes, its score and its observed
  information in ``(s0, r, sd)`` from the cell probabilities
  (:func:`rounded_aging_log_likelihood`, :func:`rounded_aging_derivatives`
  [EQ-MEAS-INST-042]);
- the maximum-likelihood fit with its standard errors, with or without a
  known noise standard deviation (:func:`fit_rounded_aging`
  [EQ-MEAS-INST-043]), next to the least-squares fit that ignores the
  rounding (:func:`least_squares_aging`), which is the unrounded fit when it
  is given the unrounded readings and the naive fit when it is given
  ``h c``;
- a seeded study of the bias and of the coverage of the Wald intervals of
  the unrounded fit, the naive fit and the interval fit on the same records
  (:func:`rounded_aging_study` [EQ-MEAS-INST-044]).

Common pitfalls:
    - Treating ``h c`` as readings adds about ``h^2 / 12`` to the fitted
      noise variance (the variance of a rounding error, classical and not
      read here) and makes the standard errors of ``s0`` and ``r`` too large;
      it does not move the estimates of ``s0`` and ``r`` much when the
      reference values ``x_k`` spread the rounding errors.
    - When every cell contains the fitted line the supremum of the
      likelihood (probability one) is reached only as ``sd`` goes to zero: the
      fit stops when ``sd`` falls below ``1e-6 h`` or the log-likelihood is
      above ``-1e-10``, and reports the boundary, with no standard errors.
    - The standard errors are those of the observed information, an
      asymptotic result; with a few tens of readings and ``sd`` below one
      step the likelihood is far from quadratic in ``sd``.
    - Codes of a saturated or clipped instrument are not handled: the cells
      are open on both sides.

References:
    [EQ-MEAS-INST-042], [EQ-MEAS-INST-043], [EQ-MEAS-INST-044],
    [EQ-MEAS-INST-022].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_entries, known_number, seeded_generator
from uncertis.measurement.signal.instrument_chain_estimation import (
    _invert,
    _normal_cell,
    quantize_readings,
)
from uncertis.numerics.linalg import lu_solve, solve_spd

__all__ = [
    "AgingLeastSquares",
    "RoundedAgingFit",
    "RoundedAgingStudy",
    "RoundedAgingSummary",
    "fit_rounded_aging",
    "least_squares_aging",
    "rounded_aging_derivatives",
    "rounded_aging_log_likelihood",
    "rounded_aging_study",
]

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_FLOOR = 1e-300


@_equation("EQ-MEAS-INST-042")
def _pdf(z: float) -> float:
    """Return the standard normal density.

    Args:
        z: Argument.

    Returns:
        ``exp(-z^2 / 2) / sqrt(2 pi)``.

    References:
        [EQ-MEAS-INST-042].

    """
    return _INV_SQRT_2PI * math.exp(-0.5 * z * z)


@_equation("EQ-MEAS-INST-042")
def _record(
    times: Sequence[float],
    inputs: Sequence[float],
    values: Sequence[float],
    step: float | None,
) -> tuple[list[float], list[float], list[float], float]:
    """Check and copy a record of an aging experiment.

    Args:
        times: Reading times.
        inputs: Reference values ``x_k``.
        values: Codes or readings, one per time.
        step: Code step, positive, or ``None`` when the values are readings.

    Returns:
        The times, inputs and values as floats and the step (``0.0`` for
        readings).

    Raises:
        ValueError: If a length differs, fewer than three readings are
            given, a value is not finite or the step is not positive.

    References:
        [EQ-MEAS-INST-042]. No mathematical equation is evaluated.

    """
    n = len(times)
    if len(inputs) != n or len(values) != n or n < 3:
        raise ValueError("times, inputs and values need the same length >= 3")
    ts = [require_finite_real(t, name="time") for t in times]
    xs = [require_finite_real(x, name="input") for x in inputs]
    vs = [require_finite_real(v, name="value") for v in values]
    h = 0.0
    if step is not None:
        h = require_finite_real(step, name="step")
        if h <= 0.0:
            raise ValueError("step must be positive")
    return ts, xs, vs, h


# ------------------------------------------------------------ interval law


@_equation("EQ-MEAS-INST-042")
@_scientific_method(
    "uncertis.rounded_aging_log_likelihood",
    operation="measurement.signal.rounded_reading_likelihood",
)
def rounded_aging_log_likelihood(
    times: Sequence[float],
    inputs: Sequence[float],
    codes: Sequence[float],
    step: float,
    s0: float,
    rate: float,
    sd: float,
) -> float:
    """Return the log-likelihood of rounded readings of the aging model.

    Args:
        times: Reading times ``t_k``.
        inputs: Reference values ``x_k``.
        codes: Integer codes ``c_k = floor(y_k / h + 1/2)``.
        step: Code step ``h > 0``.
        s0: Sensitivity at time zero.
        rate: Aging rate ``r`` of the sensitivity.
        sd: Noise standard deviation, positive.

    Returns:
        ``sum_k log [Phi(b_k) - Phi(a_k)]`` with
        ``a_k = ((c_k - 1/2) h - mu_k) / sd``,
        ``b_k = ((c_k + 1/2) h - mu_k) / sd`` and ``mu_k = x_k (s0 + r t_k)``.

    Raises:
        ValueError: If the record is invalid or ``sd`` is not positive.

    References:
        [EQ-MEAS-INST-042].

    """
    finite_entries((s0, rate), "s0 and rate")
    ts, xs, cs, h = _record(times, inputs, codes, step)
    if not sd > 0.0 or not math.isfinite(sd):
        raise ValueError("sd must be positive and finite")
    total = 0.0
    for t, x, c in zip(ts, xs, cs, strict=True):
        mu = x * (s0 + rate * t)
        z1 = ((c - 0.5) * h - mu) / sd
        z2 = ((c + 0.5) * h - mu) / sd
        total += math.log(max(_normal_cell(z1, z2), _FLOOR))
    return total


@_equation("EQ-MEAS-INST-042")
@_scientific_method(
    "uncertis.rounded_aging_derivatives",
    operation="stats.inference.likelihood_derivatives",
)
def rounded_aging_derivatives(
    times: Sequence[float],
    inputs: Sequence[float],
    codes: Sequence[float],
    step: float,
    s0: float,
    rate: float,
    sd: float,
) -> tuple[tuple[float, float, float], tuple[tuple[float, ...], ...]]:
    """Return the score and the Hessian of the log-likelihood in ``(s0, r, sd)``.

    With ``F = phi(b) - phi(a)``, ``G = b phi(b) - a phi(a)``,
    ``K = b^2 phi(b) - a^2 phi(a)``, ``M = b^3 phi(b) - a^3 phi(a)`` and the
    cell probability ``P`` the derivatives of ``P`` in the mean ``mu`` and
    the standard deviation ``s`` are ``-F / s``, ``-G / s``, ``-G / s^2``,
    ``(F - K) / s^2`` and ``(2 G - M) / s^2``, and those of ``log P`` follow.

    Args:
        times: Reading times.
        inputs: Reference values.
        codes: Integer codes.
        step: Code step.
        s0: Sensitivity at time zero.
        rate: Aging rate.
        sd: Noise standard deviation, positive.

    Returns:
        The score (3 values) and the Hessian (``3 x 3``), both of the
        log-likelihood; the observed information is minus the Hessian.

    Raises:
        ValueError: If the record is invalid or ``sd`` is not positive.

    References:
        [EQ-MEAS-INST-042].

    """
    ts, xs, cs, h = _record(times, inputs, codes, step)
    if not sd > 0.0 or not math.isfinite(sd):
        raise ValueError("sd must be positive and finite")
    score = [0.0, 0.0, 0.0]
    hess = [[0.0] * 3 for _ in range(3)]
    s2 = sd * sd
    for t, x, c in zip(ts, xs, cs, strict=True):
        mu = x * (s0 + rate * t)
        a = ((c - 0.5) * h - mu) / sd
        b = ((c + 0.5) * h - mu) / sd
        p = max(_normal_cell(a, b), _FLOOR)
        pa, pb = _pdf(a), _pdf(b)
        f = pb - pa
        g = b * pb - a * pa
        k = b * b * pb - a * a * pa
        m3 = b**3 * pb - a**3 * pa
        l_mu = -f / (sd * p)
        l_sd = -g / (sd * p)
        l_mm = -g / (s2 * p) - l_mu * l_mu
        l_ms = (f - k) / (s2 * p) - l_mu * l_sd
        l_ss = (2.0 * g - m3) / (s2 * p) - l_sd * l_sd
        d = (x, x * t)
        score[0] += l_mu * d[0]
        score[1] += l_mu * d[1]
        score[2] += l_sd
        for i in range(2):
            for j in range(2):
                hess[i][j] += l_mm * d[i] * d[j]
            hess[i][2] += l_ms * d[i]
            hess[2][i] += l_ms * d[i]
        hess[2][2] += l_ss
    return (score[0], score[1], score[2]), tuple(tuple(r) for r in hess)


# ------------------------------------------------------------ least squares


@dataclass(frozen=True)
class AgingLeastSquares:
    """Least-squares (normal-likelihood) fit of the linear aging model.

    Attributes:
        s0: Sensitivity at time zero.
        rate: Aging rate.
        sd: Maximum-likelihood noise standard deviation (divisor ``n``).
        covariance: ``sd^2 (X'X)^-1`` for ``(s0, rate)``, as
            ``(var_s0, cov, var_rate)``.
        log_likelihood: Maximized normal log-likelihood.
        count: Number of readings.

    References:
        [EQ-MEAS-INST-043].

    """

    s0: float
    rate: float
    sd: float
    covariance: tuple[float, float, float]
    log_likelihood: float
    count: int


@_equation("EQ-MEAS-INST-022")
@_equation("EQ-MEAS-INST-043")
@_scientific_method(
    "uncertis.least_squares_aging", operation="measurement.signal.aging_model_fit"
)
def least_squares_aging(
    times: Sequence[float], inputs: Sequence[float], readings: Sequence[float]
) -> AgingLeastSquares:
    """Fit ``y = x (s0 + r t) + e`` by least squares from real readings.

    This is the unrounded fit when ``readings`` are the readings, and the
    naive fit that ignores the rounding when they are ``h c``. The normal
    equations are solved in closed form for the two-column design
    ``(x_k, x_k t_k)``.

    Args:
        times: Reading times.
        inputs: Reference values.
        readings: Indications.

    Returns:
        The :class:`AgingLeastSquares`.

    Raises:
        ValueError: If the record is invalid or the design is singular.

    References:
        [EQ-MEAS-INST-043], [EQ-MEAS-INST-022].

    """
    ts, xs, ys, _ = _record(times, inputs, readings, None)
    n = len(ts)
    a11 = math.fsum(x * x for x in xs)
    a12 = math.fsum(x * x * t for x, t in zip(xs, ts, strict=True))
    a22 = math.fsum(x * x * t * t for x, t in zip(xs, ts, strict=True))
    det = a11 * a22 - a12 * a12
    if not det > 1e-12 * a11 * a22:
        raise ValueError("the design is singular: the rate is not identifiable")
    b1 = math.fsum(x * y for x, y in zip(xs, ys, strict=True))
    b2 = math.fsum(x * t * y for x, t, y in zip(xs, ts, ys, strict=True))
    s0 = (a22 * b1 - a12 * b2) / det
    rate = (a11 * b2 - a12 * b1) / det
    rss = math.fsum(
        (y - x * (s0 + rate * t)) ** 2 for x, t, y in zip(xs, ts, ys, strict=True)
    )
    var = rss / n
    sd = math.sqrt(var)
    loglik = -0.5 * n * (math.log(2.0 * math.pi * var) + 1.0) if var > 0.0 else math.inf
    return AgingLeastSquares(
        s0,
        rate,
        sd,
        (var * a22 / det, -var * a12 / det, var * a11 / det),
        loglik,
        n,
    )


# --------------------------------------------------------------- the fit


@dataclass(frozen=True)
class RoundedAgingFit:
    """Maximum-likelihood fit of the aging model from rounded readings.

    Attributes:
        s0: Sensitivity at time zero.
        rate: Aging rate.
        sd: Noise standard deviation (the given one when it is fixed).
        sd_fixed: Whether ``sd`` was given.
        log_likelihood: Interval log-likelihood at the fit.
        covariance: Inverse observed information of the free parameters in
            the order ``(s0, rate)`` or ``(s0, rate, sd)``; empty when the
            fit is on the boundary.
        standard_errors: Square roots of its diagonal.
        iterations: Newton iterations.
        converged: Whether the stopping rule was met.
        boundary: ``"none"`` or ``"noise"`` (the likelihood is at its
            supremum with ``sd`` running to zero).
        step: The code step.
        count: Number of readings.

    References:
        [EQ-MEAS-INST-043].

    """

    s0: float
    rate: float
    sd: float
    sd_fixed: bool
    log_likelihood: float
    covariance: tuple[tuple[float, ...], ...]
    standard_errors: tuple[float, ...]
    iterations: int
    converged: bool
    boundary: str
    step: float
    count: int


@_equation("EQ-MEAS-INST-043")
def _solve_ridge(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve ``(-H + lambda I) d = g`` with the smallest tried ridge.

    Args:
        matrix: Minus the Hessian.
        rhs: The score.

    Returns:
        The ascent step; the ridge grows by factors of ten until the shifted
        matrix is positive definite.

    References:
        [EQ-MEAS-INST-043]. No mathematical equation is evaluated.

    """
    n = len(rhs)
    scale = max(abs(matrix[i][i]) for i in range(n)) or 1.0
    ridge = 0.0
    for _ in range(40):
        shifted = tuple(
            tuple(matrix[i][j] + (ridge * scale if i == j else 0.0) for j in range(n))
            for i in range(n)
        )
        try:
            return list(solve_spd(shifted, tuple(rhs)))
        except ValueError:
            ridge = 1e-8 if ridge == 0.0 else 10.0 * ridge
    return list(lu_solve(tuple(tuple(r) for r in matrix), tuple(rhs)))


@_equation("EQ-MEAS-INST-042")
@_equation("EQ-MEAS-INST-043")
@_scientific_method(
    "uncertis.fit_rounded_aging", operation="measurement.aging.rounded_readings_fit"
)
def fit_rounded_aging(
    times: Sequence[float],
    inputs: Sequence[float],
    codes: Sequence[float],
    step: float,
    *,
    sd: float | None = None,
    start: Sequence[float] | None = None,
    max_iterations: int = 200,
    tolerance: float = 1e-12,
) -> RoundedAgingFit:
    """Maximize the interval likelihood of rounded readings.

    Newton steps on ``(s0, r, log sd)`` (or ``(s0, r)`` when ``sd`` is given)
    with the analytic score and Hessian of
    :func:`rounded_aging_derivatives`, a ridge when the Hessian is not
    negative definite and a halving of the step until the likelihood does not
    decrease. For fixed ``sd`` the likelihood is concave in ``(s0, r)``.
    The covariance is the inverse of minus the Hessian in ``(s0, r, sd)`` at
    the fit.

    Args:
        times: Reading times.
        inputs: Reference values.
        codes: Integer codes of the step.
        step: Code step ``h > 0``.
        sd: Known noise standard deviation, or ``None`` to estimate it.
        start: Starting ``(s0, rate, sd)``; by default the fit of ``h c`` by
            least squares with ``sd^2`` reduced by ``h^2 / 12`` (at least
            ``(h / 10)^2``).
        max_iterations: Iteration cap.
        tolerance: Relative size of the last step at which to stop.

    Returns:
        The :class:`RoundedAgingFit`.

    Raises:
        ValueError: If the record or an option is invalid.

    References:
        [EQ-MEAS-INST-043], [EQ-MEAS-INST-042].

    """
    known_number(tolerance, "tolerance")
    ts, xs, cs, h = _record(times, inputs, codes, step)
    n = len(ts)
    if sd is not None and not (sd > 0.0 and math.isfinite(sd)):
        raise ValueError("sd must be positive and finite")
    naive = least_squares_aging(ts, xs, [h * c for c in cs])
    if start is not None:
        if len(start) != 3:
            raise ValueError("start must be (s0, rate, sd)")
        s0, rate, sd0 = (float(v) for v in start)
    else:
        s0, rate = naive.s0, naive.rate
        sd0 = math.sqrt(max(naive.sd**2 - h * h / 12.0, (0.1 * h) ** 2))
    sigma = sd if sd is not None else sd0
    free = 2 if sd is not None else 3
    floor = 1e-6 * h

    def value(p: Sequence[float]) -> float:
        """Return the log-likelihood at the parameters of the iteration.

        Args:
            p: ``(s0, r)`` or ``(s0, r, log sd)``.

        Returns:
            The interval log-likelihood.

        References:
            [EQ-MEAS-INST-043].

        """
        s = sd if sd is not None else math.exp(p[2])
        return rounded_aging_log_likelihood(ts, xs, cs, h, p[0], p[1], s)

    point = [s0, rate] + ([] if sd is not None else [math.log(sigma)])
    current = value(point)
    converged = False
    boundary = "none"
    iterations = 0
    for _ in range(max_iterations):
        iterations += 1
        sg = sd if sd is not None else math.exp(point[2])
        score, hess = rounded_aging_derivatives(ts, xs, cs, h, point[0], point[1], sg)
        g = list(score[:free])
        info = [[-hess[i][j] for j in range(free)] for i in range(free)]
        if sd is None:
            g[2] = sg * score[2]
            info[2][2] = -(sg * sg * hess[2][2] + sg * score[2])
            for i in range(2):
                info[i][2] = info[2][i] = -sg * hess[i][2]
        delta = _solve_ridge(info, g)
        factor = 1.0
        accepted = False
        for _ in range(60):
            trial = [p + factor * d for p, d in zip(point, delta, strict=True)]
            try:
                new = value(trial)
            except ValueError:
                new = -math.inf
            if new >= current:
                accepted = True
                break
            factor *= 0.5
        if not accepted:
            break
        move = max(
            abs(factor * d) / (1.0 + abs(p)) for d, p in zip(delta, point, strict=True)
        )
        point, current = trial, new
        if sd is None and (math.exp(point[2]) < floor or current > -1e-10):
            boundary = "noise"
            break
        if move < tolerance:
            converged = True
            break
    sg = sd if sd is not None else math.exp(point[2])
    if boundary != "none":
        return RoundedAgingFit(
            point[0], point[1], sg, False, current, (), (), iterations, False,
            boundary, h, n,
        )  # fmt: skip
    _, hess = rounded_aging_derivatives(ts, xs, cs, h, point[0], point[1], sg)
    info_full = [[-hess[i][j] for j in range(free)] for i in range(free)]
    cov: tuple[tuple[float, ...], ...] = ()
    ses: tuple[float, ...] = ()
    try:
        inv = _invert(info_full)
        if all(inv[i][i] > 0.0 for i in range(free)):
            cov = tuple(tuple(r) for r in inv)
            ses = tuple(math.sqrt(inv[i][i]) for i in range(free))
    except ValueError:
        pass
    return RoundedAgingFit(
        point[0], point[1], sg, sd is not None, current, cov, ses, iterations,
        converged and bool(cov), boundary, h, n,
    )  # fmt: skip


# ------------------------------------------------------------ seeded study


@dataclass(frozen=True)
class RoundedAgingSummary:
    """Bias and coverage of one estimator over the simulated records.

    Attributes:
        name: ``"unrounded"``, ``"naive"`` or ``"interval"``.
        records: Number of records used (the interval fit leaves out the
            records that did not converge).
        mean: Mean estimate of ``(s0, rate, sd)``.
        bias: ``mean - truth``.
        bias_se: ``sd / sqrt(records)`` of the estimates.
        coverage: Share of Wald intervals that contain the truth, for
            ``(s0, rate, sd)``.
        coverage_se: ``sqrt(c (1 - c) / records)``.

    References:
        [EQ-MEAS-INST-044].

    """

    name: str
    records: int
    mean: tuple[float, float, float]
    bias: tuple[float, float, float]
    bias_se: tuple[float, float, float]
    coverage: tuple[float, float, float]
    coverage_se: tuple[float, float, float]


@dataclass(frozen=True)
class RoundedAgingStudy:
    """The study of rounded readings of an aging record.

    Attributes:
        replications: Number of simulated records.
        level: Nominal level of the Wald intervals.
        truth: ``(s0, rate, sd)`` of the simulation.
        step: Code step.
        summaries: One summary for each of the three estimators.
        failures: Records on which the interval fit did not converge.

    References:
        [EQ-MEAS-INST-044].

    """

    replications: int
    level: float
    truth: tuple[float, float, float]
    step: float
    summaries: tuple[RoundedAgingSummary, ...]
    failures: int


@_equation("EQ-MEAS-INST-044")
@_scientific_method(
    "uncertis.rounded_aging_study",
    operation="measurement.signal.aging_estimator_evaluation",
)
def rounded_aging_study(
    times: Sequence[float],
    inputs: Sequence[float],
    truth: tuple[float, float, float],
    step: float,
    replications: int,
    *,
    seed: int = 0,
    level: float = 0.9,
) -> RoundedAgingStudy:
    """Simulate rounded aging records and compare three fits.

    For each record, readings ``x_k (s0 + r t_k) + sd z_k`` are drawn, rounded
    to codes of ``step``, and fitted by the least squares of the unrounded
    readings, the least squares of ``h c`` and the interval likelihood. The
    Wald intervals use the covariance of each fit (for ``sd`` of the least
    squares fits, ``sd_hat / sqrt(2 n)``).

    Args:
        times: Reading times.
        inputs: Reference values.
        truth: ``(s0, rate, sd)`` with ``sd > 0``.
        step: Code step.
        replications: Number of records, at least 2.
        seed: Seed of the generator.
        level: Nominal two-sided level in ``(0, 1)``.

    Returns:
        The :class:`RoundedAgingStudy`.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-INST-044].

    """
    ts, xs, _, h = _record(times, inputs, [0.0] * len(times), step)
    s0, rate, sd = truth
    if not sd > 0.0:
        raise ValueError("the true sd must be positive")
    if replications < 2:
        raise ValueError("replications must be at least 2")
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    rng = seeded_generator(seed)
    n = len(ts)
    mu = [x * (s0 + rate * t) for x, t in zip(xs, ts, strict=True)]
    rows: dict[str, list[tuple[tuple[float, float, float], tuple[float, ...]]]] = {
        "unrounded": [],
        "naive": [],
        "interval": [],
    }
    failures = 0
    for _ in range(replications):
        y = [m + sd * rng.gauss(0.0, 1.0) for m in mu]
        codes = quantize_readings([y], h)[0]
        for name, data in (("unrounded", y), ("naive", [h * c for c in codes])):
            ls = least_squares_aging(ts, xs, data)
            rows[name].append(
                (
                    (ls.s0, ls.rate, ls.sd),
                    (
                        math.sqrt(ls.covariance[0]),
                        math.sqrt(ls.covariance[2]),
                        ls.sd / math.sqrt(2.0 * n),
                    ),
                )
            )
        fit = fit_rounded_aging(ts, xs, codes, h)
        if fit.converged and len(fit.standard_errors) == 3:
            rows["interval"].append(((fit.s0, fit.rate, fit.sd), fit.standard_errors))
        else:
            failures += 1
    summaries = []
    for name, items in rows.items():
        r = len(items)
        mean = tuple(math.fsum(e[0][i] for e in items) / r for i in range(3))
        sdv = tuple(
            math.sqrt(math.fsum((e[0][i] - mean[i]) ** 2 for e in items) / (r - 1))
            for i in range(3)
        )
        cov = tuple(
            sum(abs(e[0][i] - truth[i]) <= z * e[1][i] for e in items) / r
            for i in range(3)
        )
        summaries.append(
            RoundedAgingSummary(
                name,
                r,
                (mean[0], mean[1], mean[2]),
                (mean[0] - s0, mean[1] - rate, mean[2] - sd),
                (sdv[0] / math.sqrt(r), sdv[1] / math.sqrt(r), sdv[2] / math.sqrt(r)),
                (cov[0], cov[1], cov[2]),
                tuple(math.sqrt(c * (1.0 - c) / r) for c in cov),  # type: ignore[arg-type]
            )
        )
    return RoundedAgingStudy(replications, level, truth, h, tuple(summaries), failures)
