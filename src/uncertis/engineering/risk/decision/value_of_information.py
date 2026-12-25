"""Value of information beyond the normal closed form.

The choice is between accepting, with a value ``u(theta)`` that depends on an
uncertain quantity ``theta``, and rejecting, with value zero. With a prior on
``theta`` the best action now is worth ``max(E u, 0)``. Then:

* EVPI is ``E max(u, 0) - max(E u, 0)`` (exact information);
* EVSI is ``E_y max(E[u | y], 0) - max(E u, 0)`` for a proposed observation
  ``y`` (the expectation over the preposterior distribution of ``y``);
* the net value of a sample of size ``n`` is ``EVSI(n)`` minus its cost, and
  the optimal ``n`` maximizes it.

:func:`normal_prior_value_of_information` takes any accept value ``u`` under a
normal prior and a normal observation by nested quadrature, with the kinks of
``max(., 0)`` located by root finding and not left to the rule
[EQ-MEAS-VOI-003]; with ``u(theta) = theta - c`` it reproduces
:func:`uncertis.engineering.risk.normal_value_of_information` to quadrature accuracy.
:func:`lognormal_value_of_information` is the measurand ``q = exp(L)`` with a
normal measurement on the log scale, by quadrature and by the exact
put-type formula [EQ-MEAS-VOI-004].
:func:`beta_binomial_value_of_information` is a defect rate with a binomial
sample, by exact enumeration of the outcomes [EQ-MEAS-VOI-005].
:func:`optimal_sample_size` enumerates the net value over sample sizes
[EQ-MEAS-VOI-006].

References:
    [REF-HOWARD-1966], [REF-RAIFFA-SCHLAIFER-1961],
    [REF-ADES-LU-CLAXTON-2004].

"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import known_number
from uncertis.core._scalar import log_beta as _log_beta
from uncertis.engineering.risk.conformity.scalar import _legendre_rule
from uncertis.numerics import integrate
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import Beta
from uncertis.stats.distributions._saddle import _LOG_SQRT_TWO_PI, stirling_error

__all__ = [
    "SampleSizeRow",
    "SampleSizeSearch",
    "ValueOfInformation",
    "beta_binomial_optimal_sample_size",
    "beta_binomial_pmf",
    "beta_binomial_value_of_information",
    "lognormal_optimal_sample_size",
    "lognormal_value_of_information",
    "normal_prior_value_of_information",
    "optimal_sample_size",
]

_STANDARD = NormalDist()
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_NEGATIVE_EVSI_TOLERANCE = 1.0e-10


@dataclass(frozen=True)
class ValueOfInformation:
    """EVPI, EVSI and net value of one proposed observation.

    Args:
        prior_value: ``max(E u, 0)``, the value of the best action now.
        evpi: Expected value of perfect information.
        evsi: Expected value of sample information.
        cost: Cost of the observation in the units of the values.
        net_value: ``evsi - cost``.
        method: Name of the computation, for the record.

    References:
        [EQ-MEAS-VOI-003], [REF-HOWARD-1966],
        [REF-ADES-LU-CLAXTON-2004].

    """

    prior_value: float
    evpi: float
    evsi: float
    cost: float
    net_value: float
    method: str


@_equation("EQ-MEAS-VOI-003")
def _check_cost(cost: float) -> float:
    """Validate a non-negative observation cost.

    Args:
        cost: Candidate cost.

    Returns:
        The cost as a float.

    Raises:
        ValueError: If the cost is negative or non-finite.

    References:
        [EQ-MEAS-VOI-003]. No mathematical equation is evaluated.

    """
    value = require_finite_real(cost, name="cost")
    if value < 0.0:
        raise ValueError("cost must be non-negative")
    return value


@_equation("EQ-MEAS-VOI-003")
@_source("REF-ADES-LU-CLAXTON-2004", where=None, relation="background")
def _check_evsi(evsi: float) -> float:
    """Refuse a clearly negative EVSI, which signals a numerical error.

    Args:
        evsi: Computed expected value of sample information.

    Returns:
        ``evsi`` unchanged (a tiny negative rounding value is kept, not
        clipped).

    Raises:
        ArithmeticError: If ``evsi`` is below ``-1e-10``.

    References:
        [EQ-MEAS-VOI-003], [REF-ADES-LU-CLAXTON-2004].

    """
    if evsi < -_NEGATIVE_EVSI_TOLERANCE:
        raise ArithmeticError(f"negative EVSI {evsi:.3e}: numerical error")
    return evsi


@_equation("EQ-MEAS-VOI-003")
@_source("REF-DAVIS-RABINOWITZ-1984", where="Section 2.7", relation="background")
def _integral(
    function: Callable[[float], float], points: list[float], half_range: float
) -> float:
    """Integrate over ``[-half_range, half_range]`` split at the given points.

    Each piece is cut into panels of width at most two and integrated with a
    20-point Gauss-Legendre rule, which is exact to rounding for the smooth
    Gaussian-weighted integrands of this module between the kinks.

    Args:
        function: Integrand, smooth between the points.
        points: Sorted break points (kinks); those outside the range are
            ignored.
        half_range: Positive truncation of the standardized variable. The
            normal mass beyond 12 is below ``1e-32``.

    Returns:
        The sum of the integrals over the pieces.

    References:
        [EQ-MEAS-VOI-003], [REF-DAVIS-RABINOWITZ-1984, Section 2.7].

    """
    edges = [-half_range, *[p for p in points if -half_range < p < half_range]]
    edges.append(half_range)
    nodes, weights = _legendre_rule(20)
    total = 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        panels = max(1, math.ceil(0.5 * (upper - lower)))
        width = (upper - lower) / panels
        for k in range(panels):
            centre = lower + (k + 0.5) * width
            total += (
                0.5
                * width
                * math.fsum(
                    w * function(centre + 0.5 * width * x)
                    for x, w in zip(nodes, weights, strict=True)
                )
            )
    return total


@_equation("EQ-MEAS-VOI-003")
@_source("REF-BRENT-1973", where=None, relation="background")
def _sign_changes(
    function: Callable[[float], float], lower: float, upper: float, steps: int
) -> list[float]:
    """Locate sign changes of a continuous function on a grid.

    Args:
        function: Continuous scalar function.
        lower: Left end of the scan.
        upper: Right end of the scan.
        steps: Number of grid intervals.

    Returns:
        Roots found by Brent's method in every grid interval whose end values
        differ in sign, and grid points at which the function is exactly zero.

    References:
        [EQ-MEAS-VOI-003], [REF-BRENT-1973].

    """
    xs = [lower + (upper - lower) * i / steps for i in range(steps + 1)]
    ys = [function(x) for x in xs]
    roots = [x for x, y in zip(xs, ys, strict=True) if y == 0.0]
    for i in range(steps):
        if ys[i] * ys[i + 1] < 0.0:
            roots.append(brent_root(function, xs[i], xs[i + 1], tolerance=1.0e-14).root)
    return sorted(roots)


@_equation("EQ-MEAS-VOI-001")
def _phi(z: float) -> float:
    """Return the standard normal density.

    Args:
        z: Argument.

    Returns:
        ``exp(-z^2 / 2) / sqrt(2 pi)``.

    References:
        [EQ-MEAS-VOI-001].

    """
    return math.exp(-0.5 * z * z) / _SQRT_2PI


@_equation("EQ-MEAS-VOI-003")
@_source("REF-ADES-LU-CLAXTON-2004", where=None, relation="background")
@_source("REF-HOWARD-1966", where=None, relation="background")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.normal_prior_value_of_information",
    operation="uq.value_of_information.evpi_evsi",
)
def normal_prior_value_of_information(
    prior_mean: float,
    prior_variance: float,
    noise_variance: float,
    accept_value: Callable[[float], float],
    *,
    cost: float = 0.0,
    scan: float = 12.0,
    scan_steps: int = 96,
) -> ValueOfInformation:
    """Return EVPI and EVSI for a normal prior and any accept value.

    With ``theta ~ N(mu0, v0)`` and ``y = theta + e``, ``e ~ N(0, r)``, the
    posterior is ``N(m, s^2)`` with ``s^2 = v0 r / (v0 + r)`` and the
    posterior mean is ``N(mu0, v0^2 / (v0 + r))`` before the observation.
    The inner expectation ``E[u | m]`` and both outer expectations are
    computed by adaptive quadrature; the break points of ``max(., 0)`` are
    found by a scan over ``+- scan`` standard deviations followed by Brent
    root finding, so the kinks do not degrade the quadrature
    [EQ-MEAS-VOI-003]. A root outside the scanned range is not seen.

    Args:
        prior_mean: ``mu0``.
        prior_variance: Positive ``v0``.
        noise_variance: Non-negative ``r`` (zero: perfect information;
            ``math.inf``: a useless observation).
        accept_value: ``u(theta)``, the value of accepting.
        cost: Non-negative cost of the observation.
        scan: Half-width of the root scan in prior standard deviations.
        scan_steps: Number of scan intervals.

    Returns:
        The value of information with method ``"normal-quadrature"``.

    Raises:
        ValueError: If a variance, the cost or a scan setting is invalid.
        ArithmeticError: If a quadrature does not converge or the EVSI is
            clearly negative.

    References:
        [EQ-MEAS-VOI-003], [REF-HOWARD-1966],
        [REF-RAIFFA-SCHLAIFER-1961], [REF-ADES-LU-CLAXTON-2004].

    """
    mu0 = require_finite_real(prior_mean, name="prior_mean")
    v0 = require_finite_real(prior_variance, name="prior_variance")
    if v0 <= 0.0:
        raise ValueError("prior_variance must be positive")
    r = float(noise_variance)
    if math.isnan(r) or r < 0.0:
        raise ValueError("noise_variance must be non-negative")
    c = _check_cost(cost)
    if scan <= 0.0 or scan_steps < 2:
        raise ValueError("scan must be positive and scan_steps at least 2")
    sd0 = math.sqrt(v0)
    if math.isinf(r):
        post_var, pre_var = v0, 0.0
    else:
        post_var = v0 * r / (v0 + r)
        pre_var = v0 - post_var
    s = math.sqrt(post_var)
    tau = math.sqrt(pre_var)

    def expected(m: float) -> float:
        """Return ``E[u]`` under ``N(m, s^2)``.

        Args:
            m: Posterior mean.

        Returns:
            ``u(m)`` when ``s`` is zero, else the Gaussian integral.

        References:
            [EQ-MEAS-VOI-003].

        """
        if s == 0.0:
            return accept_value(m)
        return _integral(lambda w: accept_value(m + s * w) * _phi(w), [], scan)

    now = max(
        _integral(lambda z: accept_value(mu0 + sd0 * z) * _phi(z), [], scan),
        0.0,
    )

    def positive_part(z: float) -> float:
        """Return ``max(u, 0) phi`` at the standardized prior point.

        Args:
            z: Standardized prior point.

        Returns:
            The weighted integrand of EVPI.

        References:
            [EQ-MEAS-VOI-003].

        """
        return max(accept_value(mu0 + sd0 * z), 0.0) * _phi(z)

    kinks = _sign_changes(
        lambda z: accept_value(mu0 + sd0 * z), -scan, scan, scan_steps
    )
    evpi = _integral(positive_part, kinks, scan) - now
    if tau == 0.0:
        evsi = 0.0
    elif s == 0.0:
        evsi = evpi
    else:

        def best_after(z: float) -> float:
            """Return ``max(E[u | m], 0) phi`` at the standardized mean.

            Args:
                z: Standardized preposterior point.

            Returns:
                The weighted integrand of EVSI.

            References:
                [EQ-MEAS-VOI-003].

            """
            return max(expected(mu0 + tau * z), 0.0) * _phi(z)

        kinks = _sign_changes(
            lambda z: expected(mu0 + tau * z), -scan, scan, scan_steps
        )
        evsi = _check_evsi(_integral(best_after, kinks, scan) - now)
    return ValueOfInformation(now, evpi, evsi, c, evsi - c, "normal-quadrature")


@_equation("EQ-MEAS-VOI-004")
def _lognormal_shortfall(limit: float, mean: float, variance: float) -> float:
    """Return ``E[max(K - exp(Y), 0)]`` for ``Y ~ N(mean, variance)``.

    Args:
        limit: Positive ``K``.
        mean: Mean of ``Y``.
        variance: Non-negative variance of ``Y``.

    Returns:
        ``K Phi(d) - exp(mean + variance / 2) Phi(d - sd)`` with
        ``d = (ln K - mean) / sd``, or ``max(K - exp(mean), 0)`` at zero
        variance.

    References:
        [EQ-MEAS-VOI-004].

    """
    if variance == 0.0:
        return max(limit - math.exp(mean), 0.0)
    sd = math.sqrt(variance)
    d = (math.log(limit) - mean) / sd
    return limit * _STANDARD.cdf(d) - math.exp(mean + 0.5 * variance) * _STANDARD.cdf(
        d - sd
    )


@_equation("EQ-MEAS-VOI-003")
@_equation("EQ-MEAS-VOI-004")
@_source("REF-HOWARD-1966", where=None, relation="background")
@_scientific_method(
    "uncertis.lognormal_value_of_information",
    operation="engineering.risk.measurand_value_of_information",
)
def lognormal_value_of_information(
    log_mean: float,
    log_variance: float,
    log_noise_variance: float,
    limit: float,
    *,
    scale: float = 1.0,
    cost: float = 0.0,
    method: str = "closed-form",
) -> ValueOfInformation:
    """Return EVPI and EVSI for a lognormal measurand measured on the log scale.

    The measurand is ``q = exp(L)`` with ``L ~ N(log_mean, log_variance)``;
    one observation is ``z = L + e``, ``e ~ N(0, log_noise_variance)``.
    Accepting is worth ``scale (limit - q)``, rejecting zero. The posterior of
    ``L`` is normal, so ``E[q | z] = exp(m + s^2 / 2)``, and the expectations
    are put-type formulas of the lognormal law [EQ-MEAS-VOI-004].

    Args:
        log_mean: Prior mean of ``L``.
        log_variance: Positive prior variance of ``L``.
        log_noise_variance: Non-negative noise variance on the log scale
            (``math.inf``: useless observation).
        limit: Positive limit of ``q``.
        scale: Positive value per unit of ``limit - q``.
        cost: Non-negative cost of the observation.
        method: ``"closed-form"`` or ``"quadrature"``
            (:func:`normal_prior_value_of_information`).

    Returns:
        The value of information.

    Raises:
        ValueError: If an argument or the method is invalid.

    References:
        [EQ-MEAS-VOI-004], [EQ-MEAS-VOI-003], [REF-HOWARD-1966].

    """
    m0 = require_finite_real(log_mean, name="log_mean")
    v0 = require_finite_real(log_variance, name="log_variance")
    k = require_finite_real(limit, name="limit")
    a = require_finite_real(scale, name="scale")
    if v0 <= 0.0 or k <= 0.0 or a <= 0.0:
        raise ValueError("log_variance, limit and scale must be positive")
    r = float(log_noise_variance)
    if math.isnan(r) or r < 0.0:
        raise ValueError("log_noise_variance must be non-negative")
    c = _check_cost(cost)
    if method == "quadrature":
        result = normal_prior_value_of_information(
            m0, v0, r, lambda ell: a * (k - math.exp(ell)), cost=c
        )
        return result
    if method != "closed-form":
        raise ValueError("method must be 'closed-form' or 'quadrature'")
    now = max(a * (k - math.exp(m0 + 0.5 * v0)), 0.0)
    evpi = a * _lognormal_shortfall(k, m0, v0) - now
    if math.isinf(r):
        evsi = 0.0
    else:
        post_var = v0 * r / (v0 + r)
        pre_var = v0 - post_var
        # k - exp(m + s^2/2) = exp(s^2/2) (k exp(-s^2/2) - exp(m)).
        shortfall = _lognormal_shortfall(k * math.exp(-0.5 * post_var), m0, pre_var)
        evsi = _check_evsi(a * math.exp(0.5 * post_var) * shortfall - now)
    return ValueOfInformation(now, evpi, evsi, c, evsi - c, "lognormal-closed-form")


_SERIES_BOUND = 0.25
_SERIES_TERMS = 60


@_equation("EQ-MEAS-VOI-005")
def _log1p_excess(x: float) -> float:
    """Return ``log(1 + x) - x`` for ``x > -1`` without cancellation near zero.

    For ``|x| < 1/4`` the series ``-x^2/2 + x^3/3 - ...`` is summed; beyond
    that the direct difference loses at most a factor ``1 / x^2 <= 16``.

    Args:
        x: Real number above ``-1``.

    Returns:
        ``log1p(x) - x``.

    References:
        [EQ-MEAS-VOI-005]. Elementary series, no registry equation evaluated.

    """
    if abs(x) >= _SERIES_BOUND:
        return math.log1p(x) - x
    power = x * x
    total = 0.0
    for index in range(_SERIES_TERMS):
        term = power / (index + 2)
        total += -term if index % 2 == 0 else term
        if abs(term) < 1e-18 * abs(total):
            break
        power *= x
    return total


@_equation("EQ-MEAS-VOI-005")
def _log_shifted(count: int, shift: float) -> float:
    """Return ``log(count + shift)`` for a non-negative integer and ``shift > 0``.

    The sum is never formed: ``log count + log1p(shift / count)`` keeps the
    relative accuracy of ``shift`` when it is far below ``count``.

    Args:
        count: Non-negative integer.
        shift: Positive float.

    Returns:
        The logarithm of the sum.

    References:
        [EQ-MEAS-VOI-005]. Elementary identity, no registry equation evaluated.

    """
    if count == 0:
        return math.log(shift)
    return math.log(count) + math.log1p(shift / count)


@_equation("EQ-MEAS-VOI-005")
@_equation("EQ-NUM-STIRLING-001")
@_source("REF-LOADER-2000", where="Equation 4", relation="background")
def _log_beta_binomial_mass(m: int, n: int, a: float, b: float) -> float:
    """Return ``log BB(m; n, a, b)``, the log beta-binomial mass.

    The mass is ``n! / (m! (n - m)!) * Gamma(m + a) Gamma(n - m + b) /
    Gamma(n + a + b) * Gamma(a + b) / (Gamma(a) Gamma(b))``. Every factorial
    and gamma value is written through Stirling's formula
    ``log Gamma(z) = (z - 1/2) log z - z + log sqrt(2 pi) + delta(z)``. The
    terms ``-z`` cancel. With ``N = n + a + b``, ``p = (m + a) / N`` and
    ``h(x) = log1p(x) - x <= 0``, the terms ``z log z`` are minus the sum of
    two divergences, of the counts and of the shapes from the pooled
    proportion ``p``:
    ``m h(-D / (N m)) + (n - m) h(D / (N (n - m))) + a h(D / (N a)) +
    b h(-D / (N b))``, where ``D = m b - (n - m) a`` is formed exactly in
    integer arithmetic. The four terms have the same sign, so nothing
    cancels, whether the counts or the shapes are the larger. The remaining
    logarithms and the Stirling errors are of moderate size.

    Args:
        m: Count, ``0 <= m <= n``.
        n: Number of trials.
        a: Positive first beta parameter.
        b: Positive second beta parameter.

    Returns:
        The log mass, with an absolute error of a few units in the last place
        of the largest moderate term for counts up to the float range.

    Raises:
        ValueError: If a count is out of range, a beta parameter is not
            positive and finite, or the exact cross term ``D`` is not representable.

    Equation:
        [EQ-NUM-STIRLING-001].

    References:
        [EQ-MEAS-VOI-005], [REF-LOADER-2000, Equation 4].

    """
    if not 0 <= m <= n:
        raise ValueError("m must lie between 0 and n")
    if not (0.0 < a < math.inf and 0.0 < b < math.inf):
        raise ValueError("beta parameters must be positive and finite")
    if n == 0:
        return 0.0
    rest = n - m
    count_n, count_m, count_r = float(n), float(m), float(rest)
    ab = a + b
    p_a, q_a = a.as_integer_ratio()
    p_b, q_b = b.as_integer_ratio()
    try:
        cross = (m * p_b * q_a - rest * p_a * q_b) / (q_a * q_b)
    except OverflowError as error:
        raise ValueError("beta-binomial parameters are too large") from error
    log_n = math.log(count_n)
    log_m = math.log(count_m) if m else 0.0
    log_r = math.log(count_r) if rest else 0.0
    log_big_m = _log_shifted(m, a)
    log_big_n = _log_shifted(rest, b)
    log_total = _log_shifted(n, ab)
    log_a, log_b, log_ab = math.log(a), math.log(b), math.log(ab)
    total = count_n + ab
    scaled = []
    for size, cross_sign, log_pair in (
        (a, 1.0, log_big_m - log_total - log_a + log_ab),
        (b, -1.0, log_big_n - log_total - log_b + log_ab),
        (count_m, -1.0, log_big_m - log_total - log_m + log_n),
        (count_r, 1.0, log_big_n - log_total - log_r + log_n),
    ):
        if size == 0.0:
            # A zero count contributes minus its expected value n p or n (1 - p).
            scaled.append(-cross_sign * cross / total)
            continue
        ratio = cross_sign * cross / (total * size)
        if ratio > -0.5:
            scaled.append(size * _log1p_excess(ratio))
        else:
            scaled.append(size * (log_pair - ratio))
    present = (m > 0) + (rest > 0)
    half_logs = 0.5 * math.fsum(
        (
            log_n,
            -log_m,
            -log_r,
            -log_big_m,
            -log_big_n,
            log_total,
            -log_ab,
            log_a,
            log_b,
        )
    )
    deltas = [
        stirling_error(count_n),
        stirling_error(count_m + a),
        stirling_error(count_r + b),
        -stirling_error(total),
        stirling_error(ab),
        -stirling_error(a),
        -stirling_error(b),
    ]
    if m:
        deltas.append(-stirling_error(count_m))
    if rest:
        deltas.append(-stirling_error(count_r))
    return math.fsum(
        [
            (1 - present) * _LOG_SQRT_TWO_PI,
            *deltas,
            half_logs,
            *scaled,
        ]
    )


@_equation("EQ-MEAS-VOI-005")
def _integral_count(value: float, name: str) -> int:
    """Return ``value`` as an integer count.

    Args:
        value: Candidate count.
        name: Argument name for the message.

    Returns:
        The integer value.

    Raises:
        ValueError: If ``value`` is not an integer number.

    References:
        [EQ-MEAS-VOI-005]. No mathematical equation is evaluated.

    """
    if (
        isinstance(value, bool)
        or (isinstance(value, float) and not math.isfinite(value))
        or int(value) != value
    ):
        raise ValueError(f"{name} must be an integer count")
    return int(value)


@_equation("EQ-MEAS-VOI-005")
@_source("REF-LOADER-2000", where="Equation 4", relation="background")
@_scientific_method(
    "uncertis.beta_binomial_pmf", operation="engineering.risk.beta_binomial_mass"
)
def beta_binomial_pmf(
    prior_a: float, prior_b: float, sample_size: int, x: int
) -> float:
    """Return the beta-binomial probability of ``x`` defects in ``n`` items.

    Args:
        prior_a: Positive first prior shape.
        prior_b: Positive second prior shape.
        sample_size: Non-negative ``n``.
        x: Count between ``0`` and ``n``.

    Returns:
        ``C(n, x) B(a + x, b + n - x) / B(a, b)``.

    Raises:
        ValueError: If a shape is not positive, ``x`` or ``sample_size`` is not
            an integer count, or ``x`` is out of range.

    Equation:
        [EQ-MEAS-VOI-005].

    References:
        [EQ-MEAS-VOI-005], [REF-LOADER-2000, Equation 4]. The log mass is
        evaluated through Stirling's formula, without subtracting log-gamma
        values.

    """
    a = require_finite_real(prior_a, name="prior_a")
    b = require_finite_real(prior_b, name="prior_b")
    if a <= 0.0 or b <= 0.0:
        raise ValueError("prior shapes must be positive")
    count, total = _integral_count(x, "x"), _integral_count(sample_size, "sample_size")
    if not 0 <= count <= total:
        raise ValueError("x must lie between 0 and sample_size")
    return math.exp(_log_beta_binomial_mass(count, total, a, b))


@_equation("EQ-MEAS-VOI-005")
@_source("REF-PIESSENS-QUADPACK-1983", where=None, relation="background")
def _beta_expectation(value: Callable[[float], float], a: float, b: float) -> float:
    """Return ``E[value(theta)]`` for ``theta ~ Beta(a, b)`` by quadrature.

    Args:
        value: Function of the rate.
        a: Positive first shape.
        b: Positive second shape.

    Returns:
        The integral over ``(0, 1)``.

    References:
        [EQ-MEAS-VOI-005], [REF-PIESSENS-QUADPACK-1983].

    """
    return _beta_piece(value, a, b, 0.0, 1.0)


@_equation("EQ-MEAS-VOI-005")
@_source("REF-ADES-LU-CLAXTON-2004", where=None, relation="background")
@_source("REF-HOWARD-1966", where=None, relation="background")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.beta_binomial_value_of_information",
    operation="engineering.risk.defect_rate_value_of_information",
)
def beta_binomial_value_of_information(
    prior_a: float,
    prior_b: float,
    sample_size: int,
    *,
    break_even: float = 0.0,
    scale: float = 1.0,
    accept_value: Callable[[float], float] | None = None,
    cost: float = 0.0,
) -> ValueOfInformation:
    """Return EVPI and EVSI for a defect rate with a binomial sample.

    The rate is ``theta ~ Beta(a, b)``; a sample of ``n`` items shows ``x``
    defects, ``x | theta ~ Binomial(n, theta)``, so ``x`` is beta-binomial and
    the posterior is ``Beta(a + x, b + n - x)``. Accepting the lot is worth
    ``u(theta)``, rejecting zero. EVSI is the exact sum over the ``n + 1``
    outcomes of ``P(x) max(E[u | x], 0)`` minus ``max(E u, 0)``
    [EQ-MEAS-VOI-005].

    By default ``u(theta) = scale (break_even - theta)`` is linear, which
    gives closed forms through the regularized incomplete beta function (EVPI)
    and the posterior mean (EVSI). A callable ``accept_value`` uses
    quadrature for every expectation of ``u`` and for the roots of ``u``.

    Args:
        prior_a: Positive first prior shape.
        prior_b: Positive second prior shape.
        sample_size: Non-negative ``n`` (zero gives ``EVSI = 0``).
        break_even: Defect rate at which accepting and rejecting are equal
            (linear value only).
        scale: Positive value per unit of rate (linear value only).
        accept_value: Optional ``u(theta)`` on ``(0, 1)``.
        cost: Non-negative cost of the sample.

    Returns:
        The value of information with method
        ``"beta-binomial-closed-form"`` or ``"beta-binomial-quadrature"``.

    Raises:
        ValueError: If a shape, the sample size, the scale or the cost is
            invalid.
        ArithmeticError: If a quadrature fails or the EVSI is clearly
            negative.

    References:
        [EQ-MEAS-VOI-005], [REF-HOWARD-1966],
        [REF-RAIFFA-SCHLAIFER-1961], [REF-ADES-LU-CLAXTON-2004].

    """
    known_number(break_even, "break_even")
    known_number(scale, "scale")
    a = require_finite_real(prior_a, name="prior_a")
    b = require_finite_real(prior_b, name="prior_b")
    if a <= 0.0 or b <= 0.0:
        raise ValueError("prior shapes must be positive")
    if isinstance(sample_size, bool) or not isinstance(sample_size, int):
        raise TypeError("sample_size must be an integer")
    if sample_size < 0:
        raise ValueError("sample_size must be non-negative")
    c = _check_cost(cost)
    n = sample_size
    if accept_value is None:
        e = require_finite_real(break_even, name="break_even")
        k = require_finite_real(scale, name="scale")
        if k <= 0.0:
            raise ValueError("scale must be positive")
        now = k * max(e - a / (a + b), 0.0)
        if e <= 0.0:
            partial = 0.0
        elif e >= 1.0:
            partial = e - a / (a + b)
        else:
            partial = e * Beta(a, b).cdf(e) - a / (a + b) * Beta(a + 1.0, b).cdf(e)
        evpi = k * partial - now
        total = 0.0
        for x in range(n + 1):
            mean_x = (a + x) / (a + b + n)
            total += beta_binomial_pmf(a, b, n, x) * k * max(e - mean_x, 0.0)
        evsi = _check_evsi(total - now) if n > 0 else 0.0
        return ValueOfInformation(
            now, evpi, evsi, c, evsi - c, "beta-binomial-closed-form"
        )
    now = max(_beta_expectation(accept_value, a, b), 0.0)
    roots = _sign_changes(accept_value, 0.0, 1.0, 400)
    edges = [0.0, *[t for t in roots if 0.0 < t < 1.0], 1.0]
    positive = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mid = 0.5 * (lo + hi)
        sign = 1.0 if accept_value(mid) > 0.0 else 0.0
        if sign:
            positive += _beta_piece(accept_value, a, b, lo, hi)
    evpi = positive - now
    total = 0.0
    for x in range(n + 1):
        post = max(_beta_expectation(accept_value, a + x, b + n - x), 0.0)
        total += beta_binomial_pmf(a, b, n, x) * post
    evsi = _check_evsi(total - now) if n > 0 else 0.0
    return ValueOfInformation(now, evpi, evsi, c, evsi - c, "beta-binomial-quadrature")


@_equation("EQ-MEAS-VOI-005")
@_source("REF-PIESSENS-QUADPACK-1983", where=None, relation="background")
def _beta_piece(
    value: Callable[[float], float], a: float, b: float, lower: float, upper: float
) -> float:
    """Return ``int_lower^upper value(t) Beta(a, b) pdf(t) dt``.

    Args:
        value: Function of the rate, smooth on the piece.
        a: Positive first shape.
        b: Positive second shape.
        lower: Left end in ``[0, 1)``.
        upper: Right end in ``(0, 1]``.

    Returns:
        The integral, split at the prior mean when it lies inside.

    Raises:
        ArithmeticError: If a piece does not converge.

    References:
        [EQ-MEAS-VOI-005], [REF-PIESSENS-QUADPACK-1983].

    """
    log_norm = _log_beta(a, b)

    def density(t: float) -> float:
        """Return ``value(t)`` times the beta density at ``t``.

        Args:
            t: Rate in ``(0, 1)``.

        Returns:
            The weighted integrand (zero at the end points).

        References:
            [EQ-MEAS-VOI-005].

        """
        if t <= 0.0 or t >= 1.0:
            return 0.0
        return value(t) * math.exp(
            (a - 1.0) * math.log(t) + (b - 1.0) * math.log1p(-t) - log_norm
        )

    mean = a / (a + b)
    cuts = [lower, upper] if not lower < mean < upper else [lower, mean, upper]
    total = 0.0
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        result = integrate(density, lo, hi, rel_tol=1.0e-12, abs_tol=1.0e-15)
        if not result.converged:
            raise ArithmeticError("quadrature did not converge")
        total += result.value
    return total


@dataclass(frozen=True)
class SampleSizeRow:
    """EVSI, cost and net value at one sample size.

    Args:
        n: Sample size.
        evsi: Expected value of sample information.
        cost: ``fixed_cost + cost_per_unit n`` (zero for ``n = 0``).
        net_value: ``evsi - cost``.

    References:
        [EQ-MEAS-VOI-006].

    """

    n: int
    evsi: float
    cost: float
    net_value: float


@dataclass(frozen=True)
class SampleSizeSearch:
    """Net value over the sample sizes and the best one.

    Args:
        rows: One row per sample size, increasing.
        best_n: Sample size with the largest net value (the smallest on
            ties); ``0`` means that no sample pays for itself.
        best_net_value: Net value at ``best_n``.
        at_upper_bound: ``True`` when ``best_n`` is the largest size
            searched, so that a larger sample may be better.

    References:
        [EQ-MEAS-VOI-006].

    """

    rows: tuple[SampleSizeRow, ...]
    best_n: int
    best_net_value: float
    at_upper_bound: bool


@_equation("EQ-MEAS-VOI-006")
@_source("REF-ADES-LU-CLAXTON-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.optimal_sample_size", operation="engineering.risk.sample_size_selection"
)
def optimal_sample_size(
    evsi_of_n: Callable[[int], float],
    *,
    max_n: int,
    cost_per_unit: float,
    fixed_cost: float = 0.0,
) -> SampleSizeSearch:
    """Maximize EVSI minus cost over ``n = 0, 1, ..., max_n`` by enumeration.

    ``n = 0`` means no sampling: no EVSI, no cost, net value zero.

    Args:
        evsi_of_n: EVSI of a sample of ``n >= 1`` units.
        max_n: Largest sample size searched, at least 1.
        cost_per_unit: Non-negative cost of one unit.
        fixed_cost: Non-negative cost paid once if any sample is taken.

    Returns:
        The full table and the best size.

    Raises:
        ValueError: If ``max_n`` or a cost is out of range.
        ArithmeticError: If an EVSI is clearly negative.

    References:
        [EQ-MEAS-VOI-006], [REF-ADES-LU-CLAXTON-2004].

    """
    if isinstance(max_n, bool) or not isinstance(max_n, int) or max_n < 1:
        raise ValueError("max_n must be an integer of at least 1")
    unit = _check_cost(cost_per_unit)
    fixed = _check_cost(fixed_cost)
    rows = [SampleSizeRow(0, 0.0, 0.0, 0.0)]
    for n in range(1, max_n + 1):
        evsi = _check_evsi(float(evsi_of_n(n)))
        total_cost = fixed + unit * n
        rows.append(SampleSizeRow(n, evsi, total_cost, evsi - total_cost))
    best = max(rows, key=lambda row: (row.net_value, -row.n))
    return SampleSizeSearch(tuple(rows), best.n, best.net_value, best.n == max_n)


@_equation("EQ-MEAS-VOI-005")
@_equation("EQ-MEAS-VOI-006")
@_scientific_method(
    "uncertis.beta_binomial_optimal_sample_size",
    operation="uq.value_of_information.optimal_sample_size",
)
def beta_binomial_optimal_sample_size(
    prior_a: float,
    prior_b: float,
    *,
    max_n: int,
    cost_per_unit: float,
    fixed_cost: float = 0.0,
    break_even: float = 0.0,
    scale: float = 1.0,
    accept_value: Callable[[float], float] | None = None,
) -> SampleSizeSearch:
    """Return the net-value-optimal binomial sample size for a defect rate.

    Args:
        prior_a: Positive first prior shape.
        prior_b: Positive second prior shape.
        max_n: Largest sample size searched.
        cost_per_unit: Non-negative cost of one inspected item.
        fixed_cost: Non-negative cost of starting an inspection.
        break_even: Break-even defect rate (linear value).
        scale: Value per unit of rate (linear value).
        accept_value: Optional general ``u(theta)``.

    Returns:
        The search from :func:`optimal_sample_size`.

    References:
        [EQ-MEAS-VOI-005], [EQ-MEAS-VOI-006].

    """

    def evsi(n: int) -> float:
        """Return the EVSI of ``n`` inspected items.

        Args:
            n: Sample size.

        Returns:
            The beta-binomial EVSI.

        References:
            [EQ-MEAS-VOI-005].

        """
        return beta_binomial_value_of_information(
            prior_a,
            prior_b,
            n,
            break_even=break_even,
            scale=scale,
            accept_value=accept_value,
        ).evsi

    return optimal_sample_size(
        evsi, max_n=max_n, cost_per_unit=cost_per_unit, fixed_cost=fixed_cost
    )


@_equation("EQ-MEAS-VOI-004")
@_equation("EQ-MEAS-VOI-006")
@_scientific_method(
    "uncertis.lognormal_optimal_sample_size",
    operation="uq.value_of_information.optimal_sample_size",
)
def lognormal_optimal_sample_size(
    log_mean: float,
    log_variance: float,
    unit_noise_variance: float,
    limit: float,
    *,
    max_n: int,
    cost_per_unit: float,
    fixed_cost: float = 0.0,
    scale: float = 1.0,
) -> SampleSizeSearch:
    """Return the net-value-optimal number of repeats for a lognormal measurand.

    ``n`` independent repeats of noise variance ``unit_noise_variance`` on
    the log scale act as one observation of noise variance
    ``unit_noise_variance / n``.

    Args:
        log_mean: Prior mean of the log measurand.
        log_variance: Positive prior variance of the log measurand.
        unit_noise_variance: Positive noise variance of one repeat.
        limit: Positive limit of the measurand.
        max_n: Largest number of repeats searched.
        cost_per_unit: Non-negative cost of one repeat.
        fixed_cost: Non-negative cost of starting the measurement.
        scale: Positive value per unit of ``limit - q``.

    Returns:
        The search from :func:`optimal_sample_size`.

    Raises:
        ValueError: If ``unit_noise_variance`` is not positive.

    References:
        [EQ-MEAS-VOI-004], [EQ-MEAS-VOI-006].

    """
    if require_finite_real(unit_noise_variance, name="unit_noise_variance") <= 0.0:
        raise ValueError("unit_noise_variance must be positive")

    def evsi(n: int) -> float:
        """Return the EVSI of ``n`` repeats.

        Args:
            n: Number of repeats.

        Returns:
            The lognormal closed-form EVSI.

        References:
            [EQ-MEAS-VOI-004].

        """
        return lognormal_value_of_information(
            log_mean, log_variance, unit_noise_variance / n, limit, scale=scale
        ).evsi

    return optimal_sample_size(
        evsi, max_n=max_n, cost_per_unit=cost_per_unit, fixed_cost=fixed_cost
    )
