"""A Phase I baseline with autocorrelation and a CUSUM limit that allows for it.

A CUSUM of readings that are standardized against an in-control mean and
standard deviation needs both from a Phase I record, and when the readings
are autocorrelated it needs the autocorrelation too. This module estimates
the three jointly and designs the Phase II limit with the estimation in mind.

The Phase I record ``x_1, ..., x_n`` is a stationary Gaussian AR(1) process
with mean ``mu``, marginal variance ``v`` and coefficient ``phi``. Its exact
likelihood factorizes as ``x_1 ~ N(mu, v)`` and
``x_t | x_{t-1} ~ N(mu + phi (x_{t-1} - mu), v (1 - phi^2))``
([EQ-MEAS-QC-073], derived here). For a fixed ``phi`` the likelihood is
maximized by a closed-form ``mu`` and ``v``, and the profile in ``phi`` is
found from its analytic score by a bracketed root search
([EQ-MEAS-QC-074], derived here); the observed information, by central
differences of the analytic score, gives standard errors.

The Phase II chart is a two-sided (or upper) CUSUM of
``z_t = (x_t - mu_hat) / sqrt(v_hat)``. Its false-alarm probability within a
horizon ``T`` is ``P(max_t C_t >= h)``, because the path of the statistic up to
the first signal does not depend on ``h`` ([EQ-MEAS-QC-075], derived here).
The limit that gives ``P = alpha`` for known parameters is the ``1 - alpha``
quantile ``H(phi)`` of the peak ``max_t C_t`` of a standardized AR(1) path,
found by simulation. When the parameters are replaced by estimates, the
false-alarm probability averaged over Phase I records is larger, because the
estimated mean and scale are wrong and the estimated ``phi`` moves the limit.
The limit therefore has to depend on the estimate. The rule used here is
``h = lambda H(phi_hat)`` with a multiplier ``lambda`` from a parametric
bootstrap of the whole procedure: simulate a Phase I record from the fit,
re-estimate, run the Phase II chart on readings of the fitted model
standardized with the re-estimate, and take the ``1 - alpha`` quantile of
``peak / H(phi_star)`` over the bootstrap worlds ([EQ-MEAS-QC-076], derived
here). By scale and location invariance ``lambda`` depends on the data only
through ``n`` and the fitted ``phi``, so it is tabulated on a grid of ``phi``
and interpolated.

The bootstrap multiplier calibrates the false-alarm probability averaged over
Phase I records of the fitted model, to first order in ``1 / n``; it is not a
guarantee for one record, it leaves a remainder at short records (reported in
the tests), and it carries Monte Carlo noise of the order
``sqrt(alpha (1 - alpha) / n_boot)`` in the probability it achieves.

Experimental (unreleased; ADR-0268).

References:
    [REF-PAGE-1954]. Equations [EQ-MEAS-QC-073], [EQ-MEAS-QC-074],
    [EQ-MEAS-QC-075], [EQ-MEAS-QC-076].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _check_count
from uncertis.core.random_streams import derive_seed
from uncertis.measurement.quality_control.monitors import CusumMonitor
from uncertis.numerics.linalg import inverse_spd

__all__ = [
    "Ar1Fit",
    "CusumLimitCurve",
    "EstimatedBaselineChart",
    "EstimatedBaselineStudy",
    "ar1_log_likelihood",
    "ar1_observed_information",
    "ar1_score",
    "ar1_simulate",
    "bootstrap_limit_multiplier",
    "cusum_limit_curve",
    "cusum_peak",
    "estimated_baseline_chart",
    "estimated_baseline_false_alarm_study",
    "fit_ar1",
    "known_limit_table",
    "known_parameter_cusum_limit",
]

_PHI_MAX = 0.999
_LOG_2PI = math.log(2.0 * math.pi)


@_equation("EQ-MEAS-QC-073")
def _check_series(x: Sequence[float], minimum: int = 4) -> list[float]:
    """Validate a record and return it as a list of floats.

    Args:
        x: The readings.
        minimum: Smallest allowed length.

    Returns:
        The readings as floats.

    Raises:
        ValueError: If the record is too short or has a non-finite value.

    References:
        [EQ-MEAS-QC-073]. No mathematical equation is evaluated.

    """
    values = [require_finite_real(v, name="x") for v in x]
    if len(values) < minimum:
        raise ValueError(f"need at least {minimum} readings")
    return values


@_equation("EQ-MEAS-QC-073")
def _check_phi(phi: float) -> float:
    """Validate an autocorrelation strictly inside ``(-1, 1)``.

    Args:
        phi: Candidate coefficient.

    Returns:
        The coefficient as a float.

    Raises:
        ValueError: If it is not strictly between minus one and one.

    References:
        [EQ-MEAS-QC-073]. No mathematical equation is evaluated.

    """
    value = require_finite_real(phi, name="phi")
    if not -1.0 < value < 1.0:
        raise ValueError("phi must lie strictly between -1 and 1")
    return value


@_equation("EQ-MEAS-QC-073")
def _check_positive(value: float, name: str) -> float:
    """Validate a strictly positive finite real.

    Args:
        value: Candidate value.
        name: Name for the error message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If it is not positive.

    References:
        [EQ-MEAS-QC-073]. No mathematical equation is evaluated.

    """
    out = require_finite_real(value, name=name)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive")
    return out


@_equation("EQ-MEAS-QC-075")
def _check_alpha(alpha: float) -> float:
    """Validate a false-alarm probability.

    Args:
        alpha: Target probability.

    Returns:
        The probability.

    Raises:
        ValueError: If it is not strictly between zero and one.

    References:
        [EQ-MEAS-QC-075]. No mathematical equation is evaluated.

    """
    value = require_finite_real(alpha, name="alpha")
    if not 0.0 < value < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    return value


@_equation("EQ-MEAS-QC-073")
@_scientific_method(
    "uncertis.ar1_log_likelihood", operation="stats.timeseries.ar1_likelihood"
)
def ar1_log_likelihood(
    x: Sequence[float], mean: float, variance: float, phi: float
) -> float:
    """Exact Gaussian log-likelihood of a stationary AR(1) record.

    The likelihood is the product of ``x_1 ~ N(mean, variance)`` and the
    conditional laws ``x_t | x_{t-1} ~ N(mean + phi (x_{t-1} - mean),
    variance (1 - phi^2))``.

    Args:
        x: The readings, at least two.
        mean: Process mean ``mu``.
        variance: Marginal variance ``v > 0``.
        phi: Coefficient in ``(-1, 1)``.

    Returns:
        ``-n/2 ln(2 pi v) - (n-1)/2 ln(1 - phi^2) - Q / (2 v)`` with
        ``Q = y_1^2 + sum_t (y_t - phi y_{t-1})^2 / (1 - phi^2)`` and
        ``y = x - mean``.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-073].

    """
    xs = _check_series(x, 2)
    mu = require_finite_real(mean, name="mean")
    v = _check_positive(variance, "variance")
    p = _check_phi(phi)
    y = [value - mu for value in xs]
    s = math.fsum((b - p * a) ** 2 for a, b in zip(y, y[1:], strict=False))
    q = y[0] ** 2 + s / (1.0 - p * p)
    n = len(y)
    return (
        -0.5 * n * (_LOG_2PI + math.log(v))
        - 0.5 * (n - 1) * math.log(1.0 - p * p)
        - 0.5 * q / v
    )


@_equation("EQ-MEAS-QC-073")
@_scientific_method("uncertis.ar1_score", operation="stats.timeseries.ar1_likelihood")
def ar1_score(
    x: Sequence[float], mean: float, variance: float, phi: float
) -> tuple[float, float, float]:
    """Analytic gradient of :func:`ar1_log_likelihood` in ``(mean, variance, phi)``.

    Args:
        x: The readings, at least two.
        mean: Process mean ``mu``.
        variance: Marginal variance ``v > 0``.
        phi: Coefficient in ``(-1, 1)``.

    Returns:
        ``(d/dmu, d/dv, d/dphi)`` of the log-likelihood. With
        ``r_t = y_t - phi y_{t-1}``, ``S = sum r_t^2`` and
        ``Q = y_1^2 + S / (1 - phi^2)``:
        ``(y_1 + sum r_t / (1 + phi)) / v``, ``-n / (2 v) + Q / (2 v^2)`` and
        ``(n-1) phi / (1 - phi^2) + sum y_{t-1} r_t / (v (1 - phi^2))
        - phi S / (v (1 - phi^2)^2)``.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-073].

    """
    xs = _check_series(x, 2)
    mu = require_finite_real(mean, name="mean")
    v = _check_positive(variance, "variance")
    p = _check_phi(phi)
    y = [value - mu for value in xs]
    r = [b - p * a for a, b in zip(y, y[1:], strict=False)]
    s = math.fsum(t * t for t in r)
    cross = math.fsum(a * t for a, t in zip(y, r, strict=False))
    n = len(y)
    one = 1.0 - p * p
    q = y[0] ** 2 + s / one
    d_mu = (y[0] + math.fsum(r) / (1.0 + p)) / v
    d_v = -0.5 * n / v + 0.5 * q / (v * v)
    d_phi = (n - 1) * p / one + cross / (v * one) - p * s / (v * one * one)
    return d_mu, d_v, d_phi


@dataclass(frozen=True)
class _Sums:
    """Sufficient sums of a centred record for the profile in ``phi``.

    Attributes:
        n: Record length.
        first: First centred reading.
        sx_late: Sum of readings ``2..n``.
        sx_early: Sum of readings ``1..n-1``.
        sxx_late: Sum of squares of readings ``2..n``.
        sxx_early: Sum of squares of readings ``1..n-1``.
        sxy: Sum of lag-one products.

    References:
        [EQ-MEAS-QC-074].

    """

    n: int
    first: float
    sx_late: float
    sx_early: float
    sxx_late: float
    sxx_early: float
    sxy: float


@_equation("EQ-MEAS-QC-074")
def _sums(centred: list[float]) -> _Sums:
    """Return the sufficient sums of a centred record.

    Args:
        centred: The readings minus their sample mean.

    Returns:
        The sums used by :func:`_profile`.

    References:
        [EQ-MEAS-QC-074]. No mathematical equation is evaluated.

    """
    late = centred[1:]
    early = centred[:-1]
    return _Sums(
        n=len(centred),
        first=centred[0],
        sx_late=math.fsum(late),
        sx_early=math.fsum(early),
        sxx_late=math.fsum(v * v for v in late),
        sxx_early=math.fsum(v * v for v in early),
        sxy=math.fsum(a * b for a, b in zip(early, late, strict=True)),
    )


@_equation("EQ-MEAS-QC-074")
def _profile(s: _Sums, phi: float) -> tuple[float, float, float]:
    """Return the profile estimates and score at a given ``phi``.

    Args:
        s: Sufficient sums of the centred record.
        phi: Coefficient in ``(-1, 1)``.

    Returns:
        ``(mu_hat, q, score)``: the maximizing mean of the centred record,
        the quadratic form ``Q`` at it and the derivative of the profile
        log-likelihood in ``phi``.

    References:
        [EQ-MEAS-QC-074]. Evaluates
        ``mu_hat = (x_1 + sum e_t / (1 + phi)) / (1 + (n - 1)(1 - phi)/(1 + phi))``
        with ``e_t = x_t - phi x_{t-1}``, ``v_hat = Q / n`` and the envelope
        score ``(n - 1) phi / (1 - phi^2) + n (cross / (1 - phi^2) - phi S
        / (1 - phi^2)^2) / Q``.

    """
    m = s.n - 1
    one = 1.0 - phi * phi
    sum_e = s.sx_late - phi * s.sx_early
    mu = (s.first + sum_e / (1.0 + phi)) / (1.0 + m * (1.0 - phi) / (1.0 + phi))
    a = s.sxx_late - 2.0 * mu * s.sx_late + m * mu * mu
    b = s.sxx_early - 2.0 * mu * s.sx_early + m * mu * mu
    c = s.sxy - mu * (s.sx_early + s.sx_late) + m * mu * mu
    sq = a - 2.0 * phi * c + phi * phi * b
    cross = c - phi * b
    q = (s.first - mu) ** 2 + sq / one
    score = m * phi / one + s.n * (cross / one - phi * sq / (one * one)) / q
    return mu, q, score


@_equation("EQ-MEAS-QC-074")
def _illinois(
    func: Callable[[float], float], lo: float, hi: float, f_lo: float, f_hi: float
) -> float:
    """Return a root of a function that changes sign on ``[lo, hi]``.

    Args:
        func: Callable of one real argument.
        lo: Left end.
        hi: Right end.
        f_lo: Value at ``lo``.
        f_hi: Value at ``hi``, of the opposite sign.

    Returns:
        A root to a bracket width below 1e-14 or a residual of zero.

    References:
        [EQ-MEAS-QC-074]. No mathematical equation is evaluated.

    """
    side = 0
    for _ in range(200):
        x = hi - f_hi * (hi - lo) / (f_hi - f_lo)
        fx = func(x)
        if fx == 0.0 or abs(hi - lo) < 1e-14:
            return float(x)
        if fx * f_hi > 0.0:
            hi, f_hi = x, fx
            if side == -1:
                f_lo *= 0.5
            side = -1
        else:
            lo, f_lo = x, fx
            if side == 1:
                f_hi *= 0.5
            side = 1
    return float(x)


@_equation("EQ-MEAS-QC-074")
def _find_phi(s: _Sums, start: float) -> float | None:
    """Find the maximizing ``phi`` of the profile likelihood.

    Args:
        s: Sufficient sums of the centred record.
        start: Starting value, the clipped lag-one autocorrelation.

    Returns:
        The root of the profile score that changes from positive to
        negative, or ``None`` if none lies in ``(-0.999, 0.999)``.

    References:
        [EQ-MEAS-QC-074].

    """

    def score(phi: float) -> float:
        """Return the profile score at ``phi``.

        Returns:
            The derivative of the profile log-likelihood.

        References:
            [EQ-MEAS-QC-074].

        """
        return _profile(s, phi)[2]

    def refine(lo: float, hi: float) -> float:
        """Refine a bracket on which the score changes sign.

        Returns:
            The root.

        References:
            [EQ-MEAS-QC-074].

        """
        return _illinois(score, lo, hi, score(lo), score(hi))

    f0 = score(start)
    if f0 == 0.0:
        return start
    step = 0.05 if f0 > 0.0 else -0.05
    prev, f_prev = start, f0
    while True:
        nxt = prev + step
        if abs(nxt) > _PHI_MAX:
            nxt = _PHI_MAX if step > 0 else -_PHI_MAX
        f_nxt = score(nxt)
        if f_nxt * f_prev <= 0.0:
            lo, hi = (prev, nxt) if prev < nxt else (nxt, prev)
            return refine(lo, hi)
        if abs(nxt) >= _PHI_MAX:
            break
        prev, f_prev = nxt, f_nxt
    grid = [-_PHI_MAX + i * (2 * _PHI_MAX) / 120 for i in range(121)]
    values = [score(g) for g in grid]
    roots = [
        refine(a, b)
        for a, b, fa, fb in zip(grid, grid[1:], values, values[1:], strict=False)
        if fa > 0.0 >= fb
    ]
    if not roots:
        return None
    return max(roots, key=lambda p: -_profile_value(s, p))


@_equation("EQ-MEAS-QC-074")
def _profile_value(s: _Sums, phi: float) -> float:
    """Return minus the profile log-likelihood up to a constant.

    Args:
        s: Sufficient sums of the centred record.
        phi: Coefficient in ``(-1, 1)``.

    Returns:
        ``(n/2) ln Q + ((n-1)/2) ln(1 - phi^2)``, to be minimized.

    References:
        [EQ-MEAS-QC-074].

    """
    q = _profile(s, phi)[1]
    return 0.5 * s.n * math.log(q) + 0.5 * (s.n - 1) * math.log(1.0 - phi * phi)


@dataclass(frozen=True)
class Ar1Fit:
    """Joint maximum-likelihood estimate of a stationary AR(1) record.

    Attributes:
        mean: Estimated mean ``mu``.
        variance: Estimated marginal variance ``v``.
        phi: Estimated coefficient.
        log_likelihood: The exact log-likelihood at the estimate.
        n: Record length.
        std_errors: Standard errors of ``(mean, variance, phi)`` from the
            observed information, or ``None`` when they were not requested.

    References:
        [EQ-MEAS-QC-074].

    """

    mean: float
    variance: float
    phi: float
    log_likelihood: float
    n: int
    std_errors: tuple[float, float, float] | None

    @property
    @_equation("EQ-MEAS-QC-073")
    def innovation_variance(self) -> float:
        """Return the variance ``v (1 - phi^2)`` of the AR(1) innovation.

        Returns:
            The innovation variance.

        References:
            [EQ-MEAS-QC-073].

        """
        return self.variance * (1.0 - self.phi * self.phi)


@_equation("EQ-MEAS-QC-074")
def _fit_core(x: list[float]) -> tuple[float, float, float] | None:
    """Return ``(mean, variance, phi)`` of the exact AR(1) maximum.

    Args:
        x: Validated readings.

    Returns:
        The estimates, or ``None`` if the profile has no interior maximum.

    References:
        [EQ-MEAS-QC-074].

    """
    n = len(x)
    centre = math.fsum(x) / n
    centred = [v - centre for v in x]
    s = _sums(centred)
    denom = math.fsum(v * v for v in centred)
    if denom <= 0.0:
        return None
    r1 = s.sxy / denom
    start = max(-0.95, min(0.95, r1))
    phi = _find_phi(s, start)
    if phi is None:
        return None
    mu, q, _ = _profile(s, phi)
    return centre + mu, q / n, phi


@_equation("EQ-MEAS-QC-074")
@_scientific_method(
    "uncertis.ar1_observed_information", operation="stats.timeseries.ar1_likelihood"
)
def ar1_observed_information(
    x: Sequence[float], mean: float, variance: float, phi: float
) -> list[list[float]]:
    """Observed information of the AR(1) log-likelihood by central differences.

    Args:
        x: The readings.
        mean: Process mean.
        variance: Marginal variance.
        phi: Coefficient.

    Returns:
        The symmetric ``3 x 3`` matrix ``-d(score)/d(theta)`` for
        ``theta = (mean, variance, phi)``, each column from central
        differences of :func:`ar1_score` with relative steps of 1e-5.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-074].

    """
    xs = _check_series(x, 3)
    theta = [
        require_finite_real(mean, name="mean"),
        _check_positive(variance, "variance"),
        _check_phi(phi),
    ]
    steps = [1e-5 * math.sqrt(theta[1]), 1e-5 * theta[1], 1e-5 * (1.0 - abs(theta[2]))]
    cols: list[list[float]] = []
    for j in range(3):
        up = list(theta)
        dn = list(theta)
        up[j] += steps[j]
        dn[j] -= steps[j]
        g_up = ar1_score(xs, up[0], up[1], up[2])
        g_dn = ar1_score(xs, dn[0], dn[1], dn[2])
        cols.append(
            [-(a - b) / (2.0 * steps[j]) for a, b in zip(g_up, g_dn, strict=True)]
        )
    return [[0.5 * (cols[j][i] + cols[i][j]) for j in range(3)] for i in range(3)]


@_equation("EQ-MEAS-QC-074")
def _standardise(x: Sequence[float]) -> tuple[float, int, list[float]]:
    """Return a record as ``centre + 2^e z`` with ``z`` of order one.

    The record is first scaled by an exact power of two so that its sum
    cannot overflow, the centre is the compensated mean, and the deviations
    are divided by an exact power of two that brings the largest to
    ``[0.5, 1)``. A common offset or a unit of any size therefore does not
    reach the arithmetic of the fit. The deviations need not average to zero
    to the last digit: the search re-centres them.

    Args:
        x: Validated readings.

    Returns:
        The centre, the exponent ``e`` and the scaled deviations ``z``.

    References:
        [EQ-MEAS-QC-074]. No mathematical equation is evaluated.

    """
    n = len(x)
    top = math.frexp(max(abs(v) for v in x))[1] if any(x) else 0
    unit = [math.ldexp(v, -top) for v in x]
    mean = math.fsum(unit) / n
    dev = [v - mean for v in unit]
    big = max(abs(d) for d in dev)
    low = math.frexp(big)[1] if big > 0.0 else 0
    return math.ldexp(mean, top), top + low, [math.ldexp(d, -low) for d in dev]


@_equation("EQ-MEAS-QC-074")
def _in_units(value: float, power: int, what: str) -> float:
    """Return ``value * 2^power`` or refuse when it is not a usable double.

    Args:
        value: Positive number computed in standardised units.
        power: Exponent that restores the unit of the data.
        what: Name of the quantity for the message.

    Returns:
        The product.

    Raises:
        ValueError: If the product is infinite or underflows to zero.

    References:
        [EQ-MEAS-QC-074]. No mathematical equation is evaluated.

    """
    try:
        out = math.ldexp(value, power)
    except OverflowError:
        out = math.inf
    if not math.isfinite(out) or (out == 0.0 and value != 0.0):
        raise ValueError(
            f"{what} is not representable as a positive finite double "
            "in the units of the data"
        )
    return out


@_equation("EQ-MEAS-QC-073")
@_equation("EQ-MEAS-QC-074")
@_scientific_method(
    "uncertis.fit_ar1", operation="measurement.quality_control.ar1_baseline_fit"
)
def fit_ar1(x: Sequence[float], *, errors: bool = True) -> Ar1Fit:
    """Estimate the mean, marginal variance and AR(1) coefficient jointly.

    The exact Gaussian likelihood is maximized: for a fixed ``phi`` the mean
    and variance have closed forms, and the root of the analytic profile
    score in ``phi`` is found by a bracketed Illinois search started at the
    sample lag-one autocorrelation. The profile score is evaluated in constant
    time from five sums of the record. The search and the observed
    information work on the record centred at its mean and divided by a power
    of two, and the results are brought back to the units of the data, so a
    common offset of the readings does not reach the digits of the
    coefficient, the variance or the standard errors, and a unit of any size
    is handled as long as the results are representable. A shift ``c`` of the
    record moves ``mean`` by ``c``; a factor ``s`` multiplies ``mean`` and its
    standard error by ``s``, ``variance`` and its standard error by ``s^2``
    and subtracts ``n ln s`` from the log-likelihood.

    Args:
        x: The Phase I readings, at least four.
        errors: Also return standard errors from the observed information.

    Returns:
        The fit.

    Raises:
        ValueError: If the record is too short, constant, or the likelihood
            has no maximum with ``|phi| < 0.999``; or if the variance or a
            standard error is not representable as a positive finite double
            in the units of the data.

    References:
        [EQ-MEAS-QC-073], [EQ-MEAS-QC-074].

    """
    xs = _check_series(x, 4)
    centre, power, z = _standardise(xs)
    core = _fit_core(z)
    if core is None:
        raise ValueError("the likelihood has no maximum with |phi| < 0.999")
    mu_z, v_z, phi = core
    se: tuple[float, float, float] | None = None
    if errors:
        info = ar1_observed_information(z, mu_z, v_z, phi)
        cov = inverse_spd(tuple(map(tuple, info)))
        se = (
            _in_units(math.sqrt(cov[0][0]), power, "a standard error"),
            _in_units(math.sqrt(cov[1][1]), 2 * power, "a standard error"),
            math.sqrt(cov[2][2]),
        )
    n = len(xs)
    variance = _in_units(v_z, 2 * power, "the variance")
    log_likelihood = ar1_log_likelihood(z, mu_z, v_z, phi) - n * power * math.log(2.0)
    return Ar1Fit(
        mean=centre + math.ldexp(mu_z, power),
        variance=variance,
        phi=phi,
        log_likelihood=log_likelihood,
        n=n,
        std_errors=se,
    )


@_equation("EQ-MEAS-QC-073")
def ar1_simulate(
    n: int, mean: float, variance: float, phi: float, rng: random.Random
) -> list[float]:
    """Simulate a stationary Gaussian AR(1) record.

    Args:
        n: Number of readings.
        mean: Process mean.
        variance: Marginal variance, positive.
        phi: Coefficient in ``(-1, 1)``.
        rng: Source of normal variates.

    Returns:
        ``n`` readings started from the stationary law.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-073].

    """
    count = _check_count(n, "n", 1)
    mu = require_finite_real(mean, name="mean")
    sd = math.sqrt(_check_positive(variance, "variance"))
    p = _check_phi(phi)
    return _simulate(count, mu, sd, p, rng)


@_equation("EQ-MEAS-QC-073")
def _simulate(
    n: int, mu: float, sd: float, phi: float, rng: random.Random
) -> list[float]:
    """Simulate without validation.

    Args:
        n: Number of readings.
        mu: Mean.
        sd: Marginal standard deviation.
        phi: Coefficient.
        rng: Source of normal variates.

    Returns:
        The readings.

    References:
        [EQ-MEAS-QC-073].

    """
    innovation = sd * math.sqrt(1.0 - phi * phi)
    y = sd * rng.gauss(0.0, 1.0)
    out = [mu + y]
    for _ in range(n - 1):
        y = phi * y + innovation * rng.gauss(0.0, 1.0)
        out.append(mu + y)
    return out


@_equation("EQ-MEAS-QC-075")
@_scientific_method(
    "uncertis.cusum_peak", operation="measurement.quality_control.cusum_statistic"
)
def cusum_peak(z: Sequence[float], k: float, *, two_sided: bool = True) -> float:
    """Largest value reached by the CUSUM statistic over a path.

    The statistic ``C+_t = max(0, C+_{t-1} + z_t - k)`` (and, if two-sided,
    ``C-_t = max(0, C-_{t-1} - z_t - k)``) does not depend on the threshold up
    to the first signal, so the chart with threshold ``h`` has signalled
    within the path exactly when the peak reaches ``h``.

    Args:
        z: Standardized readings.
        k: Allowance, ``>= 0``.
        two_sided: Also track the lower statistic.

    Returns:
        ``max_t max(C+_t, C-_t)`` (or ``max_t C+_t``), zero for an empty path.

    Raises:
        ValueError: If ``k`` is negative or not finite.

    References:
        [EQ-MEAS-QC-075].

    """
    allowance = require_finite_real(k, name="k")
    if allowance < 0.0:
        raise ValueError("k must be nonnegative")
    return _peak(z, allowance, two_sided)


@_equation("EQ-MEAS-QC-075")
def _peak(z: Sequence[float], k: float, two_sided: bool) -> float:
    """Return the CUSUM peak without validation.

    Args:
        z: Standardized readings.
        k: Allowance.
        two_sided: Also track the lower statistic.

    Returns:
        The largest statistic value.

    References:
        [EQ-MEAS-QC-075].

    """
    up = low = peak = 0.0
    for v in z:
        up = max(0.0, up + v - k)
        if up > peak:
            peak = up
        if two_sided:
            low = max(0.0, low - v - k)
            if low > peak:
                peak = low
    return peak


@_equation("EQ-MEAS-QC-075")
def _quantile_limit(peaks: list[float], alpha: float) -> float:
    """Return the limit reached or passed by a fraction ``alpha`` of the peaks.

    Args:
        peaks: Simulated peaks.
        alpha: Target false-alarm probability.

    Returns:
        The ``(B - m)``-th order statistic with ``m = round(alpha B)``, so
        that about ``m`` of the ``B`` peaks reach it.

    References:
        [EQ-MEAS-QC-075].

    """
    ordered = sorted(peaks)
    m = max(1, round(alpha * len(ordered)))
    return ordered[len(ordered) - m]


@_equation("EQ-MEAS-QC-075")
@_scientific_method(
    "uncertis.known_parameter_cusum_limit",
    operation="measurement.quality_control.cusum_limit_design",
)
def known_parameter_cusum_limit(
    phi: float,
    k: float,
    horizon: int,
    alpha: float,
    *,
    n_paths: int = 4000,
    seed: int = 0,
    two_sided: bool = True,
) -> float:
    """Limit with false-alarm probability ``alpha`` for known parameters.

    The limit is the ``1 - alpha`` quantile of the peak of the CUSUM over
    ``horizon`` standardized stationary AR(1) readings, by simulation.

    Args:
        phi: Coefficient in ``(-1, 1)``.
        k: Allowance, ``>= 0``.
        horizon: Phase II length ``T``, at least one.
        alpha: Target probability of a signal within the horizon.
        n_paths: Simulated paths.
        seed: Non-negative seed.
        two_sided: Two-sided chart, else the upper chart.

    Returns:
        The threshold ``h``.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-075].

    """
    p = _check_phi(phi)
    allowance = require_finite_real(k, name="k")
    if allowance < 0.0:
        raise ValueError("k must be nonnegative")
    t = _check_count(horizon, "horizon", 1)
    a = _check_alpha(alpha)
    paths = _check_count(n_paths, "n_paths", 10)
    rng = random.Random(derive_seed(seed, "known-limit"))
    peaks = [
        _peak(_simulate(t, 0.0, 1.0, p, rng), allowance, two_sided)
        for _ in range(paths)
    ]
    return _quantile_limit(peaks, a)


@_equation("EQ-MEAS-QC-076")
def _log_interp(grid: Sequence[float], values: Sequence[float], phi: float) -> float:
    """Interpolate a positive tabulated function linearly in its logarithm.

    Args:
        grid: Increasing abscissae.
        values: Positive values at the grid points.
        phi: Evaluation point; outside the grid the nearest value is used.

    Returns:
        The interpolated value.

    References:
        [EQ-MEAS-QC-076]. No mathematical equation is evaluated.

    """
    if phi <= grid[0]:
        return values[0]
    if phi >= grid[-1]:
        return values[-1]
    hi = next(i for i, g in enumerate(grid) if g >= phi)
    lo = hi - 1
    w = (phi - grid[lo]) / (grid[hi] - grid[lo])
    return math.exp((1.0 - w) * math.log(values[lo]) + w * math.log(values[hi]))


@_equation("EQ-MEAS-QC-076")
def _check_grid(phis: Sequence[float]) -> tuple[float, ...]:
    """Validate an increasing grid of coefficients.

    Args:
        phis: Candidate grid.

    Returns:
        The grid as a tuple.

    Raises:
        ValueError: If it has fewer than two points, a point outside
            ``(-1, 1)`` or is not increasing.

    References:
        [EQ-MEAS-QC-076]. No mathematical equation is evaluated.

    """
    grid = tuple(_check_phi(p) for p in phis)
    if len(grid) < 2 or any(b <= a for a, b in zip(grid, grid[1:], strict=False)):
        raise ValueError("phis must be an increasing grid of at least two values")
    return grid


@_equation("EQ-MEAS-QC-075")
@_scientific_method(
    "uncertis.known_limit_table",
    operation="measurement.quality_control.cusum_limit_design",
)
def known_limit_table(
    phis: Sequence[float],
    k: float,
    horizon: int,
    alpha: float,
    *,
    n_paths: int = 2000,
    seed: int = 0,
    two_sided: bool = True,
) -> tuple[float, ...]:
    """Tabulate :func:`known_parameter_cusum_limit` on a grid of coefficients.

    Args:
        phis: Increasing grid of coefficients in ``(-1, 1)``.
        k: Allowance, ``>= 0``.
        horizon: Phase II length.
        alpha: Target false-alarm probability.
        n_paths: Simulated paths per grid point.
        seed: Non-negative seed; grid point ``i`` has its own stream.
        two_sided: Two-sided chart, else the upper chart.

    Returns:
        The known-parameter thresholds, one per grid point.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-075].

    """
    grid = _check_grid(phis)
    return tuple(
        known_parameter_cusum_limit(
            p,
            k,
            horizon,
            alpha,
            n_paths=n_paths,
            seed=derive_seed(seed, "known-table", i),
            two_sided=two_sided,
        )
        for i, p in enumerate(grid)
    )


@_equation("EQ-MEAS-QC-076")
@_scientific_method(
    "uncertis.bootstrap_limit_multiplier",
    operation="measurement.monitoring.estimated_baseline_limit",
)
def bootstrap_limit_multiplier(
    phi: float,
    n: int,
    k: float,
    horizon: int,
    alpha: float,
    phis: Sequence[float],
    known_limits: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    two_sided: bool = True,
) -> float:
    """Parametric-bootstrap multiplier of the known-parameter limit.

    The limit rule is ``h = lambda * H(phi_hat)`` with ``H`` the tabulated
    known-parameter limit of the estimated coefficient. Each bootstrap world
    simulates a Phase I record of ``n`` readings from the standardized AR(1)
    model with coefficient ``phi`` (the fitted value), re-estimates mean,
    variance and coefficient from it, simulates ``horizon`` Phase II readings
    from the same model and standardizes them with the re-estimate; the chart
    peak ``M_b`` and the re-estimated coefficient ``phi*_b`` give the ratio
    ``M_b / H(phi*_b)``. The multiplier is the ``1 - alpha`` quantile of the
    ratios, so that the rule has false-alarm probability ``alpha`` in the
    bootstrap world, including the effect of the estimate on the limit itself.
    Mean and variance of the fit do not matter, by location and scale
    invariance.

    Args:
        phi: Fitted coefficient in ``(-1, 1)``.
        n: Phase I record length, at least ten.
        k: Allowance, ``>= 0``.
        horizon: Phase II length, at least one.
        alpha: Target false-alarm probability within the horizon.
        phis: Increasing grid of the known-limit table.
        known_limits: Positive known-parameter limits on the grid; a
            coefficient outside the grid uses the nearest grid value.
        n_boot: Bootstrap worlds.
        seed: Non-negative seed.
        two_sided: Two-sided chart, else the upper chart.

    Returns:
        The multiplier. Worlds whose re-estimate has no interior maximum are
        replaced by a fresh world.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-076].

    """
    p = _check_phi(phi)
    count = _check_count(n, "n", 10)
    allowance = require_finite_real(k, name="k")
    if allowance < 0.0:
        raise ValueError("k must be nonnegative")
    t = _check_count(horizon, "horizon", 1)
    a = _check_alpha(alpha)
    boots = _check_count(n_boot, "n_boot", 10)
    grid = _check_grid(phis)
    table = [_check_positive(v, "known_limits") for v in known_limits]
    if len(table) != len(grid):
        raise ValueError("known_limits must match phis")
    rng = random.Random(derive_seed(seed, "bootstrap-multiplier"))
    ratios: list[float] = []
    while len(ratios) < boots:
        phase_one = _simulate(count, 0.0, 1.0, p, rng)
        core = _fit_core(phase_one)
        if core is None:
            continue
        mu, v, phi_star = core
        scale = math.sqrt(v)
        phase_two = _simulate(t, 0.0, 1.0, p, rng)
        peak = _peak([(w - mu) / scale for w in phase_two], allowance, two_sided)
        ratios.append(peak / _log_interp(grid, table, phi_star))
    return _quantile_limit(ratios, a)


@dataclass(frozen=True)
class CusumLimitCurve:
    """Plug-in limits and bootstrap multipliers on a grid of fitted ``phi``.

    Attributes:
        phis: Increasing grid of coefficients.
        known: Known-parameter limit ``H`` at each grid point; this is the
            plug-in limit one gets by treating the estimate as the truth.
        multiplier: Bootstrap multiplier ``lambda`` for a fit at each grid
            point.
        n: Phase I record length.
        k: Allowance.
        horizon: Phase II length.
        alpha: Target false-alarm probability.
        n_boot: Bootstrap worlds per grid point.
        two_sided: Whether the chart is two-sided.

    References:
        [EQ-MEAS-QC-076].

    """

    phis: tuple[float, ...]
    known: tuple[float, ...]
    multiplier: tuple[float, ...]
    n: int
    k: float
    horizon: int
    alpha: float
    n_boot: int
    two_sided: bool

    @_equation("EQ-MEAS-QC-076")
    def limits(self, phi_hat: float) -> tuple[float, float]:
        """Return the plug-in and the corrected limit at an estimate.

        Args:
            phi_hat: Estimated coefficient; values outside the grid use the
                nearest grid point.

        Returns:
            ``(H, lambda * H)`` with ``H`` interpolated linearly in its
            logarithm and ``lambda`` linearly in ``phi``.

        References:
            [EQ-MEAS-QC-076]. No mathematical equation is evaluated.

        """
        plug = _log_interp(self.phis, self.known, phi_hat)
        grid = self.phis
        if phi_hat <= grid[0]:
            lam = self.multiplier[0]
        elif phi_hat >= grid[-1]:
            lam = self.multiplier[-1]
        else:
            hi = next(i for i, g in enumerate(grid) if g >= phi_hat)
            w = (phi_hat - grid[hi - 1]) / (grid[hi] - grid[hi - 1])
            lam = (1.0 - w) * self.multiplier[hi - 1] + w * self.multiplier[hi]
        return plug, lam * plug


@_equation("EQ-MEAS-QC-076")
@_scientific_method(
    "uncertis.cusum_limit_curve",
    operation="measurement.quality_control.cusum_limit_design",
)
def cusum_limit_curve(
    n: int,
    k: float,
    horizon: int,
    alpha: float,
    phis: Sequence[float],
    *,
    n_boot: int = 1000,
    known_paths: int = 2000,
    seed: int = 0,
    two_sided: bool = True,
) -> CusumLimitCurve:
    """Tabulate the plug-in limits and bootstrap multipliers on a grid.

    Args:
        n: Phase I record length.
        k: Allowance, ``>= 0``.
        horizon: Phase II length.
        alpha: Target false-alarm probability within the horizon.
        phis: Increasing grid of coefficients in ``(-1, 1)``, at least two.
        n_boot: Bootstrap worlds per grid point.
        known_paths: Simulated paths per grid point of the known table.
        seed: Non-negative seed.
        two_sided: Two-sided chart, else the upper chart.

    Returns:
        The tabulated limits.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-076].

    """
    grid = _check_grid(phis)
    known = known_limit_table(
        grid,
        k,
        horizon,
        alpha,
        n_paths=known_paths,
        seed=derive_seed(seed, "curve-known"),
        two_sided=two_sided,
    )
    mult = tuple(
        bootstrap_limit_multiplier(
            p,
            n,
            k,
            horizon,
            alpha,
            grid,
            known,
            n_boot=n_boot,
            seed=derive_seed(seed, "curve-boot", i),
            two_sided=two_sided,
        )
        for i, p in enumerate(grid)
    )
    return CusumLimitCurve(
        phis=grid,
        known=known,
        multiplier=mult,
        n=n,
        k=float(k),
        horizon=horizon,
        alpha=float(alpha),
        n_boot=n_boot,
        two_sided=two_sided,
    )


@dataclass(frozen=True)
class EstimatedBaselineChart:
    """A Phase II CUSUM designed from a Phase I record.

    Attributes:
        fit: The joint estimate of the baseline.
        k: Allowance.
        horizon: Phase II length the false-alarm probability refers to.
        alpha: Target false-alarm probability within the horizon.
        plug_in_limit: Limit that treats the estimate as the truth.
        corrected_limit: ``multiplier * plug_in_limit``, the limit that
            allows for the estimate.
        multiplier: Bootstrap multiplier of the plug-in limit.
        two_sided: Whether the chart is two-sided.

    References:
        [EQ-MEAS-QC-076].

    """

    fit: Ar1Fit
    k: float
    horizon: int
    alpha: float
    plug_in_limit: float
    corrected_limit: float
    multiplier: float
    two_sided: bool

    @_equation("EQ-MEAS-QC-011")
    def monitor(self, *, corrected: bool = True) -> CusumMonitor:
        """Return a fresh monitor standardized with the fitted baseline.

        Args:
            corrected: Use the corrected limit, else the plug-in limit.

        Returns:
            A :class:`uncertis.measurement.quality_control.monitors.CusumMonitor`.

        References:
            [EQ-MEAS-QC-011].

        """
        return CusumMonitor(
            self.k,
            self.corrected_limit if corrected else self.plug_in_limit,
            target=self.fit.mean,
            scale=math.sqrt(self.fit.variance),
            two_sided=self.two_sided,
        )


_DEFAULT_GRID = (-0.6, -0.4, -0.2, 0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9)


@_equation("EQ-MEAS-QC-074")
@_equation("EQ-MEAS-QC-076")
@_scientific_method(
    "uncertis.estimated_baseline_chart",
    operation="measurement.quality_control.cusum_limit_design",
)
def estimated_baseline_chart(
    baseline: Sequence[float],
    k: float,
    horizon: int,
    alpha: float,
    *,
    n_boot: int = 1500,
    known_paths: int = 2000,
    seed: int = 0,
    two_sided: bool = True,
    phis: Sequence[float] = _DEFAULT_GRID,
) -> EstimatedBaselineChart:
    """Fit a Phase I baseline and design the Phase II CUSUM limit from it.

    The known-parameter limits are tabulated on ``phis`` and the bootstrap
    multiplier is computed once, at the fitted coefficient.

    Args:
        baseline: The Phase I readings, at least ten.
        k: Allowance, ``>= 0``.
        horizon: Phase II length the false-alarm probability refers to.
        alpha: Target false-alarm probability within the horizon.
        n_boot: Bootstrap worlds.
        known_paths: Simulated paths per grid point of the known table.
        seed: Non-negative seed.
        two_sided: Two-sided chart, else the upper chart.
        phis: Grid of the known-limit table; a fitted coefficient outside it
            uses the nearest grid value.

    Returns:
        The fit, both limits and the multiplier.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-074], [EQ-MEAS-QC-076].

    """
    xs = _check_series(baseline, 10)
    fit = fit_ar1(xs)
    grid = _check_grid(phis)
    known = known_limit_table(
        grid,
        k,
        horizon,
        alpha,
        n_paths=known_paths,
        seed=derive_seed(seed, "chart-known"),
        two_sided=two_sided,
    )
    lam = bootstrap_limit_multiplier(
        fit.phi,
        fit.n,
        k,
        horizon,
        alpha,
        grid,
        known,
        n_boot=n_boot,
        seed=derive_seed(seed, "chart-boot"),
        two_sided=two_sided,
    )
    plug = _log_interp(grid, known, fit.phi)
    return EstimatedBaselineChart(
        fit=fit,
        k=float(k),
        horizon=horizon,
        alpha=float(alpha),
        plug_in_limit=plug,
        corrected_limit=lam * plug,
        multiplier=lam,
        two_sided=two_sided,
    )


@dataclass(frozen=True)
class EstimatedBaselineStudy:
    """Unconditional false-alarm rates of the known, plug-in and corrected limits.

    Attributes:
        known_rate: Rate of the chart with the true mean, variance and ``phi``.
        plug_in_rate: Rate when the estimates are used as if true.
        corrected_rate: Rate with the bootstrap-corrected limit.
        known_limit: The known-parameter threshold.
        mean_plug_in_limit: Mean plug-in threshold over the records.
        mean_corrected_limit: Mean corrected threshold over the records.
        mean_phi_hat: Mean estimated coefficient.
        replications: Number of Phase I and Phase II pairs.
        mc_se: Binomial standard error of each rate, ``sqrt(r (1 - r) / R)``
            for the known, plug-in and corrected rates in that order.

    References:
        [EQ-MEAS-QC-076].

    """

    known_rate: float
    plug_in_rate: float
    corrected_rate: float
    known_limit: float
    mean_plug_in_limit: float
    mean_corrected_limit: float
    mean_phi_hat: float
    replications: int
    mc_se: tuple[float, float, float]


@_equation("EQ-MEAS-QC-076")
@_scientific_method(
    "uncertis.estimated_baseline_false_alarm_study",
    operation="measurement.monitoring.false_alarm_rate",
)
def estimated_baseline_false_alarm_study(
    true_mean: float,
    true_variance: float,
    true_phi: float,
    curve: CusumLimitCurve,
    replications: int,
    *,
    seed: int = 0,
    known_paths: int = 4000,
) -> EstimatedBaselineStudy:
    """Seeded unconditional false-alarm rates of the three limits.

    Each replication draws a Phase I record of ``curve.n`` readings from the
    true process, fits it, and runs Phase II charts on a fresh in-control
    record of ``curve.horizon`` readings, standardized with the fit, with
    the plug-in and the corrected limit of the curve; the known-parameter
    chart is run on the same Phase II record. The rates are the fractions of
    replications whose chart signalled.

    Args:
        true_mean: True mean.
        true_variance: True marginal variance.
        true_phi: True coefficient.
        curve: The tabulated limits.
        replications: Number of replications, at least ten.
        seed: Non-negative seed.
        known_paths: Paths for the known-parameter limit.

    Returns:
        The study.

    Raises:
        ValueError: If an input is out of range.

    References:
        [EQ-MEAS-QC-076].

    """
    mu = require_finite_real(true_mean, name="true_mean")
    var = _check_positive(true_variance, "true_variance")
    p = _check_phi(true_phi)
    reps = _check_count(replications, "replications", 10)
    sd = math.sqrt(var)
    known = known_parameter_cusum_limit(
        p,
        curve.k,
        curve.horizon,
        curve.alpha,
        n_paths=known_paths,
        seed=derive_seed(seed, "study-known"),
        two_sided=curve.two_sided,
    )
    rng = random.Random(derive_seed(seed, "study"))
    hits = [0, 0, 0]
    sum_plug = sum_corr = sum_phi = 0.0
    done = 0
    while done < reps:
        phase_one = _simulate(curve.n, mu, sd, p, rng)
        phase_two = _simulate(curve.horizon, mu, sd, p, rng)
        core = _fit_core(phase_one)
        if core is None:
            continue
        m_hat, v_hat, phi_hat = core
        done += 1
        plug, corr = curve.limits(phi_hat)
        peak = _peak(
            [(w - m_hat) / math.sqrt(v_hat) for w in phase_two],
            curve.k,
            curve.two_sided,
        )
        true_peak = _peak([(w - mu) / sd for w in phase_two], curve.k, curve.two_sided)
        hits[0] += true_peak >= known
        hits[1] += peak >= plug
        hits[2] += peak >= corr
        sum_plug += plug
        sum_corr += corr
        sum_phi += phi_hat
    rates = [h / reps for h in hits]
    return EstimatedBaselineStudy(
        known_rate=rates[0],
        plug_in_rate=rates[1],
        corrected_rate=rates[2],
        known_limit=known,
        mean_plug_in_limit=sum_plug / reps,
        mean_corrected_limit=sum_corr / reps,
        mean_phi_hat=sum_phi / reps,
        replications=reps,
        mc_se=(
            math.sqrt(rates[0] * (1 - rates[0]) / reps),
            math.sqrt(rates[1] * (1 - rates[1]) / reps),
            math.sqrt(rates[2] * (1 - rates[2]) / reps),
        ),
    )
