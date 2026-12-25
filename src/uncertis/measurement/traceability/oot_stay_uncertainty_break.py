"""Parameter uncertainty in the stay probability and an estimated break time.

Two extensions of :mod:`uncertis.measurement.traceability.oot_noisy_replacement` and
:mod:`uncertis.measurement.traceability.oot_age_detection_piecewise` for the error of an
instrument that behaves as a Brownian motion with drift.

Parameter uncertainty in the filtered stay probability. The probability that
the error stays inside the tolerance for a horizon, given the filtered state
at the last reading of a history, is a function of the drift ``mu``, the
variance rate ``s2`` and the noise variance ``r`` through the dynamics and
through the filtered state.
:func:`uncertis.measurement.traceability.oot_noisy_replacement.filtered_stay_probability`
treats the fitted values as known. Here the parameters are given the
asymptotic law of the maximum-likelihood estimator, a normal law with the
inverse observed information as covariance on the scale
``(mu, log s2, log r)``, and:

- :func:`stay_probability_uncertainty` gives the first-order (delta-method)
  standard error of the probability, the gradient taken by central
  differences of the whole map from the parameters to the probability, with
  the observed information taken by central differences of the log-likelihood
  [EQ-MEAS-TRC-100];
- the same function gives the probability averaged over that normal law by
  a tensor Gauss-Hermite rule of a stated order, deterministic and exact for
  polynomials of total degree below the order doubled [EQ-MEAS-TRC-101];
- the parameters are ``(mu, log s2)`` when the noise variance is held fixed
  or its estimate is zero, and ``(mu, log s2, log r)`` when it is an interior
  estimate.

One unknown break time of a piecewise Brownian drift. The readings of
histories follow two pieces with their own drift and diffusion, as in
:func:`uncertis.measurement.traceability.oot_age_detection_piecewise.fit_piecewise_brownian`,
but the time ``b`` between the pieces is estimated:

- :func:`fit_at_break_time` is the fit of the two drifts and two diffusions
  for a given ``b`` by Fisher scoring from several starts, keeping the best
  point found; its log-likelihood is the profile log-likelihood of ``b`` as
  far as the starts find the maximum, which is not proved global. The
  likelihood is continuous in ``b`` and smooth between reading times with a
  possible kink at each of them [EQ-MEAS-TRC-102];
- :func:`fit_break_time` maximizes it over ``b`` by a scan over all reading
  times and several interior points of every cell (more in long cells),
  followed by golden-section searches around the best scan points
  [EQ-MEAS-TRC-102];
- :func:`break_likelihood_ratio_test` is the likelihood-ratio statistic of no
  break against one break with its null distribution by a seeded parametric
  bootstrap from the fitted one-piece model [EQ-MEAS-TRC-103]; for given
  reading times the statistic does not depend on the drift and the diffusion
  of that model (derived here).

Derived here, classical and not read, and what is checked:
    The delta method, the observed information, the normal approximation of
    the maximum-likelihood estimator, Gauss-Hermite quadrature and the
    parametric bootstrap are classical and were not read; the application to
    the stay probability and to the profile likelihood of a break time is
    derived here. The tests check the information against closed forms and an
    independent route, the gradient by a chain-rule route with a different
    construction, the quadrature rule against moments of the normal law, the
    averaged probability against a seeded antithetic sample and against a
    higher order,
    the profile of the break time against a test-local multistart simplex
    maximization, a fine grid inside a long cell, a dense grid and the fit
    with the break held at a value, a maximum in a neighbouring cell, and the
    bootstrap against its own definition and its independence from the
    fitted drift and diffusion. The seeded comparison of the plug-in and
    averaged probabilities with simulated futures is asserted as it came out
    for its seed and is not a claim for other settings.

Assumptions:
    For the probability: independent instruments, a constant drift and
    variance rate, white reading noise of one variance, a flat prior on the
    error at the first reading and an asymptotic normal law of the estimator
    that need not hold for few readings. For the break: independent
    histories read without noise, one break between two pieces, Gaussian
    increments and a break at least a stated number of increments away from
    both ends of the readings.

Common pitfalls:
    - The averaged probability is the stay probability averaged over a normal
      approximation of the likelihood on a log scale, not a posterior with a
      prior, and it has no claim to coverage; for few readings the normal
      law itself is a poor approximation.
    - A delta-method standard error of a probability is symmetric and can
      reach beyond zero and one; it is a rough scale, not an interval.
    - With a noise estimate on its boundary the information is that of the
      model with that noise variance held, so the uncertainty of the noise
      variance is not in it.
    - The break time is not identified under the null of no break, so the
      likelihood-ratio statistic has no chi-square law; the p-value is the
      share of bootstrap statistics at least as large and has a floor of
      ``1 / (B + 1)``.
    - The profile likelihood of a break time can have several local maxima
      and kinks at the reading times; the search is a scan with a local
      refinement, not a proof of the global maximum, and no interval for the
      break time is given.
    - The Gauss-Hermite average is deterministic, not converged for every
      order: for six readings the log variance has a variance of about 0.5
      and, in the study of the tests, order 3 is off by up to 0.017 per
      history and order 5 by about 0.004; raise ``order`` and compare.
    - The bootstrap of the break test draws readings without noise. With
      reading noise in the data the null law of the statistic depends on the
      ratio of the noise variance to the variance rate, and the test is not
      calibrated.
    - A piece with few increments gives a variance estimate that is
      unreliable; the estimate refuses a break within ``min_increments``
      whole increments of either end of the readings.

References:
    [EQ-MEAS-TRC-040], [EQ-MEAS-TRC-041], [EQ-MEAS-TRC-042],
    [EQ-MEAS-TRC-092], [EQ-MEAS-TRC-093], [EQ-MEAS-TRC-100],
    [EQ-MEAS-TRC-101], [EQ-MEAS-TRC-102], [EQ-MEAS-TRC-103].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least, seeded_generator
from uncertis.measurement.traceability.drift_nonlinear import DriftHistory
from uncertis.measurement.traceability.oot_age_detection_piecewise import (
    PiecewiseBrownianFit,
    fit_piecewise_brownian,
)
from uncertis.measurement.traceability.oot_noisy_replacement import (
    NoisyBrownianFit,
    filtered_stay_probability,
    noisy_brownian_filter,
    noisy_brownian_loglikelihood,
)

__all__ = [
    "BreakLikelihoodRatioTest",
    "BreakTimeFit",
    "StayProbabilityUncertainty",
    "break_likelihood_ratio_test",
    "fit_at_break_time",
    "fit_break_time",
    "stay_probability_uncertainty",
]

_HESSIAN_STEP = 5e-3
_GRADIENT_STEP = 1e-2
_MAX_ORDER = 12
_GRID_LOG_MIN = -8.0
_SCAN_TOL = 1e-6


# ------------------------------------------------------------ small algebra


@_equation("EQ-MEAS-TRC-100")
def _cholesky(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor of a symmetric positive matrix.

    Args:
        a: Square symmetric matrix.

    Returns:
        The lower-triangular factor ``L`` with ``L L' = a``.

    Raises:
        ValueError: If the matrix is not positive definite.

    References:
        [EQ-MEAS-TRC-100]. Classical Cholesky factorization (not read).

    """
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - math.fsum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise ValueError("the information is not positive definite")
                low[i][i] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


@_equation("EQ-MEAS-TRC-100")
def _inverse(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the inverse of a symmetric positive matrix.

    Args:
        a: Square symmetric positive-definite matrix.

    Returns:
        The inverse, by solving with the Cholesky factor.

    Raises:
        ValueError: If the matrix is not positive definite.

    References:
        [EQ-MEAS-TRC-100]. Classical (not read).

    """
    n = len(a)
    low = _cholesky(a)
    cols: list[list[float]] = []
    for j in range(n):
        y = [0.0] * n
        for i in range(n):
            rhs = (1.0 if i == j else 0.0) - math.fsum(
                low[i][k] * y[k] for k in range(i)
            )
            y[i] = rhs / low[i][i]
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            rhs = y[i] - math.fsum(low[k][i] * x[k] for k in range(i + 1, n))
            x[i] = rhs / low[i][i]
        cols.append(x)
    return [[0.5 * (cols[j][i] + cols[i][j]) for j in range(n)] for i in range(n)]


@_equation("EQ-MEAS-TRC-100")
def _hessian(
    f: Callable[[Sequence[float]], float],
    x: Sequence[float],
    steps: Sequence[float],
) -> list[list[float]]:
    """Return the Hessian of a function by central differences.

    Args:
        f: Scalar function of a vector.
        x: Point.
        steps: Step of every coordinate.

    Returns:
        The symmetric matrix of second differences: the three-point formula
        on the diagonal and the four-point formula off it.

    References:
        [EQ-MEAS-TRC-100]. Central differences (classical, not read).

    """
    n = len(x)
    f0 = f(x)

    def shifted(shifts: dict[int, float]) -> float:
        """Return ``f`` at ``x`` moved by the given amounts.

        Args:
            shifts: Amount added to each listed coordinate.

        Returns:
            The function value.

        References:
            [EQ-MEAS-TRC-100]. No mathematical equation is evaluated.

        """
        return f([v + shifts.get(i, 0.0) for i, v in enumerate(x)])

    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        hi = steps[i]
        out[i][i] = (shifted({i: hi}) - 2.0 * f0 + shifted({i: -hi})) / (hi * hi)
        for j in range(i):
            hj = steps[j]
            val = (
                shifted({i: hi, j: hj})
                - shifted({i: hi, j: -hj})
                - shifted({i: -hi, j: hj})
                + shifted({i: -hi, j: -hj})
            ) / (4.0 * hi * hj)
            out[i][j] = val
            out[j][i] = val
    return out


@lru_cache(maxsize=16)
@_equation("EQ-MEAS-TRC-101")
def _hermite_rule(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the Gauss-Hermite rule for the standard normal law.

    Args:
        n: Number of nodes.

    Returns:
        Nodes ``x_i`` (roots of the probabilists' Hermite polynomial
        ``He_n``, by bisection and Newton polishing) and weights
        ``n! / (n^2 He_{n-1}(x_i)^2)`` that sum to one, so that
        ``sum w_i f(x_i)`` is exact for polynomials ``f`` of degree below
        ``2 n``.

    References:
        [EQ-MEAS-TRC-101]. Gauss-Hermite quadrature (classical, not read).

    """

    def he(x: float, deg: int) -> float:
        """Return ``He_deg(x)`` by the three-term recurrence.

        Args:
            x: Argument.
            deg: Degree.

        Returns:
            The polynomial value.

        References:
            [EQ-MEAS-TRC-101]. Classical recurrence (not read).

        """
        p0, p1 = 1.0, x
        if deg == 0:
            return p0
        for k in range(1, deg):
            p0, p1 = p1, x * p1 - k * p0
        return p1

    bound = math.sqrt(4.0 * n + 2.0)
    n_scan = 400 * n
    xs = [-bound + 2.0 * bound * i / n_scan for i in range(n_scan + 1)]
    roots: list[float] = []
    for a, b in zip(xs[:-1], xs[1:], strict=True):
        fa, fb = he(a, n), he(b, n)
        if fa == 0.0:
            roots.append(a)
        elif fa * fb < 0.0:
            lo, hi = a, b
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if he(lo, n) * he(mid, n) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            x = 0.5 * (lo + hi)
            for _ in range(3):
                x -= he(x, n) / (n * he(x, n - 1))
            roots.append(x)
    if len(roots) != n:
        raise ValueError("Gauss-Hermite nodes were not all found")
    fact = math.factorial(n)
    weights = [fact / (n * n * he(x, n - 1) ** 2) for x in roots]
    total = math.fsum(weights)
    return tuple(roots), tuple(w / total for w in weights)


@_equation("EQ-MEAS-TRC-101")
def _normal_average(
    f: Callable[[Sequence[float]], float],
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    order: int,
) -> float:
    """Return the average of a function over a multivariate normal law.

    Args:
        f: Scalar function of a vector.
        mean: Mean of the law.
        covariance: Positive-definite covariance.
        order: Number of Gauss-Hermite nodes per coordinate.

    Returns:
        ``sum_w f(mean + L z)`` over the tensor grid of the nodes ``z`` of
        the rule of :func:`_hermite_rule` with the weight product, ``L`` the
        Cholesky factor of the covariance. It is exact for polynomials of
        total degree below ``2 * order``.

    References:
        [EQ-MEAS-TRC-101].

    """
    d = len(mean)
    low = _cholesky(covariance)
    nodes, weights = _hermite_rule(order)
    total = 0.0
    idx = [0] * d
    while True:
        z = [nodes[i] for i in idx]
        w = 1.0
        for i in idx:
            w *= weights[i]
        x = [
            mean[r] + math.fsum(low[r][c] * z[c] for c in range(r + 1))
            for r in range(d)
        ]
        total += w * f(x)
        k = d - 1
        while k >= 0:
            idx[k] += 1
            if idx[k] < order:
                break
            idx[k] = 0
            k -= 1
        if k < 0:
            return total


# --------------------------------------------- stay probability uncertainty


@dataclass(frozen=True)
class StayProbabilityUncertainty:
    """Stay probability with the uncertainty of the fitted parameters.

    Args:
        plug_in: Probability at the fitted parameters.
        standard_error: First-order standard error of the probability.
        averaged: Probability averaged over the asymptotic normal law of the
            parameters.
        gradient: Gradient of the probability with respect to ``parameters``.
        covariance: Inverse observed information on the same scale.
        parameters: Names of the parameters: ``"drift"``, ``"log_sigma2"``
            and, when the noise variance is estimated, ``"log_noise"``.
        estimate: The fitted values on that scale.
        order: Gauss-Hermite nodes per parameter used for the average.
        n_evaluations: Number of evaluations of the probability.

    References:
        [EQ-MEAS-TRC-100], [EQ-MEAS-TRC-101]. No mathematical equation is
        evaluated.

    """

    plug_in: float
    standard_error: float
    averaged: float
    gradient: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    parameters: tuple[str, ...]
    estimate: tuple[float, ...]
    order: int
    n_evaluations: int


@_equation("EQ-MEAS-TRC-100")
@_equation("EQ-MEAS-TRC-101")
@_scientific_method(
    "uncertis.stay_probability_uncertainty",
    operation="stats.reliability.stay_probability",
)
def stay_probability_uncertainty(
    histories: Sequence[DriftHistory],
    fit: NoisyBrownianFit,
    horizon: float,
    lower: float,
    upper: float,
    *,
    history_index: int = 0,
    order: int = 5,
    panel_order: int = 16,
) -> StayProbabilityUncertainty:
    """Return the filtered stay probability with parameter uncertainty.

    Write ``P(theta)`` for the probability that the error stays inside
    ``(lower, upper)`` for ``horizon`` after the last reading of the history
    ``history_index``, as a function of ``theta = (mu, log s2)`` or
    ``(mu, log s2, log r)``: the filtered state of
    :func:`uncertis.measurement.traceability.oot_noisy_replacement.noisy_brownian_filter`
    at ``theta`` goes into
    :func:`uncertis.measurement.traceability.oot_noisy_replacement.filtered_stay_probability`
    with the drift and diffusion of ``theta``. The log-likelihood of all
    histories is that of
    :func:`uncertis.measurement.traceability.oot_noisy_replacement.noisy_brownian_loglikelihood`;
    its Hessian at the fit by central differences is the observed information
    ``J`` and ``Sigma = J^-1`` the covariance of the asymptotic normal law of
    the estimator. The delta-method standard error is
    ``sqrt(g' Sigma g)`` with ``g`` the gradient of ``P`` by central
    differences of step ``0.01`` standard deviations in every coordinate, and
    the averaged probability is the expectation of ``P`` under
    ``N(theta_hat, Sigma)`` by a tensor Gauss-Hermite rule with ``order``
    nodes per coordinate [EQ-MEAS-TRC-100], [EQ-MEAS-TRC-101] (derived here).

    Args:
        histories: The histories the fit was made on.
        fit: Fit from
            :func:`uncertis.measurement.traceability.oot_noisy_replacement.fit_noisy_brownian`
            on the same histories. A noise variance that is fixed or whose
            estimate is zero is held, and the parameters are ``(mu, log s2)``.
        horizon: Positive time from the last reading.
        lower: Lower tolerance limit.
        upper: Upper tolerance limit, larger than ``lower``.
        history_index: Which history's last reading starts the horizon.
        order: Gauss-Hermite nodes per parameter, 2 to 12.
        panel_order: Gauss-Legendre nodes per panel of the inner integral.

    Returns:
        The probability, its standard error, the averaged probability and
        the ingredients.

    Raises:
        ValueError: If an argument is invalid, the fit stopped at a limit of
            the search of the noise variance (the upper limit, or the lower
            end ``log(r / s2) = -8`` of its grid, where the estimate is not
            refined) or the information is not positive definite.

    References:
        [EQ-MEAS-TRC-100], [EQ-MEAS-TRC-101].

    """
    if not 2 <= order <= _MAX_ORDER:
        raise ValueError(f"order must lie between 2 and {_MAX_ORDER}")
    h = require_finite_real(horizon, name="horizon")
    if h <= 0.0:
        raise ValueError("horizon must be positive")
    if not 0 <= history_index < len(histories):
        raise ValueError("history_index is out of range")
    if fit.boundary == "search_limit":
        raise ValueError("the noise variance is at the search limit")
    history = histories[history_index]
    free_noise = fit.boundary == "" and fit.noise_variance > 0.0
    if free_noise and math.log(fit.noise_variance / fit.sigma2) <= _GRID_LOG_MIN + 1e-9:
        raise ValueError("the noise ratio is at the lower end of the search grid")
    noise = fit.noise_variance
    n_eval = [0]

    def unpack(theta: Sequence[float]) -> tuple[float, float, float]:
        """Return drift, variance rate and noise variance of a vector.

        Args:
            theta: Parameters on the log scale.

        Returns:
            The natural parameters.

        References:
            [EQ-MEAS-TRC-100]. No mathematical equation is evaluated.

        """
        r = math.exp(theta[2]) if free_noise else noise
        return theta[0], math.exp(theta[1]), r

    def loglik(theta: Sequence[float]) -> float:
        """Return the log-likelihood of all histories at a vector.

        Args:
            theta: Parameters on the log scale.

        Returns:
            The log-likelihood.

        References:
            [EQ-MEAS-TRC-040].

        """
        mu, s2, r = unpack(theta)
        return noisy_brownian_loglikelihood(histories, mu, s2, r)

    def prob(theta: Sequence[float]) -> float:
        """Return the stay probability at a vector.

        Args:
            theta: Parameters on the log scale.

        Returns:
            The filtered stay probability.

        References:
            [EQ-MEAS-TRC-042].

        """
        n_eval[0] += 1
        mu, s2, r = unpack(theta)
        state = noisy_brownian_filter([history], mu, s2, r)[0]
        return filtered_stay_probability(
            h,
            mu,
            math.sqrt(s2),
            lower,
            upper,
            state.mean,
            state.variance,
            order=panel_order,
        )

    theta_hat = [fit.drift, math.log(fit.sigma2)]
    names = ["drift", "log_sigma2"]
    steps = [_HESSIAN_STEP * fit.se_drift, _HESSIAN_STEP]
    if free_noise:
        theta_hat.append(math.log(noise))
        names.append("log_noise")
        steps.append(_HESSIAN_STEP)
    hess = _hessian(loglik, theta_hat, steps)
    cov = _inverse([[-v for v in row] for row in hess])
    d = len(theta_hat)
    p0 = prob(theta_hat)
    grad: list[float] = []
    for i in range(d):
        step = _GRADIENT_STEP * math.sqrt(cov[i][i])
        up = list(theta_hat)
        dn = list(theta_hat)
        up[i] += step
        dn[i] -= step
        grad.append((prob(up) - prob(dn)) / (2.0 * step))
    var = math.fsum(grad[i] * cov[i][j] * grad[j] for i in range(d) for j in range(d))
    averaged = _normal_average(prob, theta_hat, cov, order)
    return StayProbabilityUncertainty(
        plug_in=p0,
        standard_error=math.sqrt(max(var, 0.0)),
        averaged=min(1.0, max(0.0, averaged)),
        gradient=tuple(grad),
        covariance=tuple(tuple(row) for row in cov),
        parameters=tuple(names),
        estimate=tuple(theta_hat),
        order=order,
        n_evaluations=n_eval[0],
    )


# --------------------------------------------------- one unknown break time


@_equation("EQ-MEAS-TRC-102")
def _admissible_range(
    histories: Sequence[DriftHistory], min_increments: int
) -> tuple[float, float]:
    """Return the smallest and largest admissible break time.

    Args:
        histories: Histories with at least two readings each.
        min_increments: Smallest number of increments that lie wholly inside
            each piece.

    Returns:
        The ``min_increments``-th smallest end of an increment and the
        ``min_increments``-th largest start of an increment: a break between
        them has at least ``min_increments`` whole increments on each side.

    Raises:
        ValueError: If the histories are invalid or there are too few
            increments.

    References:
        [EQ-MEAS-TRC-102]. No mathematical equation is evaluated.

    """
    if not histories:
        raise ValueError("at least one history is required")
    if min_increments < 2:
        raise ValueError("min_increments must be at least 2")
    starts: list[float] = []
    stops: list[float] = []
    for h in histories:
        if len(h.times) < 2:
            raise ValueError("every history needs at least two readings")
        for a, b in zip(h.times[:-1], h.times[1:], strict=True):
            if b <= a:
                raise ValueError("reading times must be strictly increasing")
            starts.append(a)
            stops.append(b)
    if len(starts) < 2 * min_increments:
        raise ValueError("too few increments for a break with two pieces")
    lo = sorted(stops)[min_increments - 1]
    hi = sorted(starts)[-min_increments]
    if lo > hi:
        raise ValueError("no break time leaves enough increments on both sides")
    return lo, hi


@_equation("EQ-MEAS-TRC-102")
def _golden_maximum(
    f: Callable[[float], float], lower: float, upper: float
) -> tuple[float, float]:
    """Return the best point found by a golden-section search.

    Args:
        f: Function to maximize (``-inf`` allowed).
        lower: Left end of the interval.
        upper: Right end of the interval.

    Returns:
        The best evaluated point and its value; the search stops when the
        interval is shorter than ``1e-4`` of its first length.

    References:
        [EQ-MEAS-TRC-102]. Golden-section search (classical, not read).

    """
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lower, upper
    width = b - a
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(200):
        if b - a < 1e-4 * width:
            break
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = f(d)
    return (c, fc) if fc >= fd else (d, fd)


_Inc = tuple[float, float, float]
_Pars = tuple[float, float, float, float]


@_equation("EQ-MEAS-TRC-092")
def _increments_at(histories: Sequence[DriftHistory], b: float) -> list[_Inc]:
    """Return ``(overlap with piece 1, overlap with piece 2, change)``.

    Args:
        histories: Histories with at least two readings each.
        b: Break time.

    Returns:
        One triple for every increment of every history.

    References:
        [EQ-MEAS-TRC-092]. No mathematical equation is evaluated beyond the
        overlaps.

    """
    out: list[_Inc] = []
    for h in histories:
        for k in range(1, len(h.times)):
            a, c = h.times[k - 1], h.times[k]
            o1 = max(0.0, min(c, b) - a)
            out.append((o1, (c - a) - o1, h.deviations[k] - h.deviations[k - 1]))
    return out


@_equation("EQ-MEAS-TRC-092")
def _loglik_pars(inc: Sequence[_Inc], p: _Pars) -> float:
    """Return the log-likelihood of increments at ``(mu1, mu2, v1, v2)``.

    Args:
        inc: Increments from :func:`_increments_at`.
        p: Drifts and variance rates of the two pieces.

    Returns:
        The log-likelihood of [EQ-MEAS-TRC-092], ``-inf`` for a variance not
        positive.

    References:
        [EQ-MEAS-TRC-092].

    """
    m1, m2, v1, v2 = p
    if v1 <= 0.0 or v2 <= 0.0:
        return -math.inf
    total = 0.0
    for o1, o2, dy in inc:
        v = o1 * v1 + o2 * v2
        r = dy - o1 * m1 - o2 * m2
        total -= 0.5 * math.log(2.0 * math.pi * v) + r * r / (2.0 * v)
    return total


@_equation("EQ-MEAS-TRC-093")
def _score_fit(
    inc: Sequence[_Inc], start: _Pars, tol: float, max_iter: int
) -> tuple[_Pars, float, int]:
    """Run Fisher scoring on the two-piece likelihood from a start.

    The scores, the block-diagonal expected information and the step halving
    are those of
    :func:`uncertis.measurement.traceability.oot_age_detection_piecewise.fit_piecewise_brownian`
    written for two pieces [EQ-MEAS-TRC-093]. A run that does not reach the
    tolerance returns its last point instead of raising.

    Args:
        inc: Increments from :func:`_increments_at`.
        start: Starting drifts and variance rates.
        tol: Largest scaled step at which to stop.
        max_iter: Maximum iterations.

    Returns:
        The parameters, the log-likelihood and the iterations used.

    References:
        [EQ-MEAS-TRC-093].

    """
    p = start
    ell = _loglik_pars(inc, p)
    used = 0
    for it in range(1, max_iter + 1):
        used = it
        m1, m2, v1, v2 = p
        gm1 = gm2 = gv1 = gv2 = 0.0
        a11 = a12 = a22 = c11 = c12 = c22 = 0.0
        for o1, o2, dy in inc:
            v = o1 * v1 + o2 * v2
            r = dy - o1 * m1 - o2 * m2
            w = r / v
            q = 0.5 * (w * w - 1.0 / v)
            gm1 += o1 * w
            gm2 += o2 * w
            gv1 += o1 * q
            gv2 += o2 * q
            a11 += o1 * o1 / v
            a12 += o1 * o2 / v
            a22 += o2 * o2 / v
            c11 += 0.5 * o1 * o1 / (v * v)
            c12 += 0.5 * o1 * o2 / (v * v)
            c22 += 0.5 * o2 * o2 / (v * v)
        det_a = a11 * a22 - a12 * a12
        det_c = c11 * c22 - c12 * c12
        if det_a <= 0.0 or det_c <= 0.0:
            break
        d = (
            (a22 * gm1 - a12 * gm2) / det_a,
            (a11 * gm2 - a12 * gm1) / det_a,
            (c22 * gv1 - c12 * gv2) / det_c,
            (c11 * gv2 - c12 * gv1) / det_c,
        )
        size = max(
            abs(d[0]) / (1.0 + abs(m1)),
            abs(d[1]) / (1.0 + abs(m2)),
            abs(d[2]) / v1,
            abs(d[3]) / v2,
        )
        if size < tol:
            break
        scale = 1.0
        for _ in range(60):
            new = (
                m1 + scale * d[0],
                m2 + scale * d[1],
                v1 + scale * d[2],
                v2 + scale * d[3],
            )
            new_ell = _loglik_pars(inc, new)
            if new_ell >= ell - 1e-12 * abs(ell):
                break
            scale *= 0.5
        else:
            break
        p, ell = new, new_ell
    return p, ell, used


@_equation("EQ-MEAS-TRC-093")
def _starts(inc: Sequence[_Inc]) -> list[_Pars]:
    """Return starting points that treat straddling increments differently.

    Args:
        inc: Increments from :func:`_increments_at`.

    Returns:
        Three starts: the straddling increments dropped, given wholly to
        piece 1 and given wholly to piece 2. Each start is the length-weighted
        drift and variance rate of every piece.

    References:
        [EQ-MEAS-TRC-093]. Classical weighted means (not read).

    """
    out: list[_Pars] = []
    for mode in (0, 1, 2):
        sets: tuple[list[tuple[float, float]], list[tuple[float, float]]] = ([], [])
        for o1, o2, dy in inc:
            if o1 > 0.0 and o2 > 0.0:
                if mode == 0:
                    continue
                sets[mode - 1].append((o1 + o2, dy))
            elif o1 > 0.0:
                sets[0].append((o1, dy))
            else:
                sets[1].append((o2, dy))
        par: list[float] = []
        for items in sets:
            if len(items) < 2:
                return out
            tt = math.fsum(t for t, _ in items)
            mu = math.fsum(y for _, y in items) / tt
            var = math.fsum((y - mu * t) ** 2 / t for t, y in items) / len(items)
            par.append(mu)
            par.append(max(var, 1e-12))
        out.append((par[0], par[2], par[1], par[3]))
    return out


@_equation("EQ-MEAS-TRC-093")
@_equation("EQ-MEAS-TRC-102")
def _two_piece_fit(
    histories: Sequence[DriftHistory],
    b: float,
    hints: Sequence[_Pars] = (),
) -> tuple[PiecewiseBrownianFit, _Pars]:
    """Maximize the two-piece likelihood from several starts and keep the best.

    The likelihood is not concave when an increment straddles the break, so a
    single Fisher-scoring run can end at a worse stationary point. The runs
    start from :func:`_starts` and from the given hints (the converged
    parameters of neighbouring break times) [EQ-MEAS-TRC-102] (derived here).
    With no straddling increment the likelihood separates by piece and the
    first start is the exact maximum, so it is the only one used.
    The best point found is returned; it is not proved to be the global
    maximum.

    Args:
        histories: Histories with at least two readings each.
        b: Break time.
        hints: Extra starting points.

    Returns:
        The fit (standard errors from the expected information at the best
        point) and its parameters.

    Raises:
        ValueError: If a piece has fewer than two overlapping increments or
            no run gives a finite log-likelihood.

    References:
        [EQ-MEAS-TRC-102], [EQ-MEAS-TRC-093].

    """
    inc = _increments_at(histories, b)
    counts = (
        sum(1 for o1, _, _ in inc if o1 > 0.0),
        sum(1 for _, o2, _ in inc if o2 > 0.0),
    )
    if min(counts) < 2:
        raise ValueError("every piece needs at least two overlapping increments")
    best: tuple[_Pars, float, int] | None = None
    starts = _starts(inc)
    if not any(o1 > 0.0 and o2 > 0.0 for o1, o2, _ in inc):
        starts = starts[:1]
        hints = ()
    for st in [*starts, *hints]:
        if st[2] <= 0.0 or st[3] <= 0.0 or _loglik_pars(inc, st) == -math.inf:
            continue
        res = _score_fit(inc, st, _SCAN_TOL, 400)
        if best is None or res[1] > best[1]:
            best = res
    if best is None:
        raise ValueError("no start gives a finite likelihood")
    par, ell, used = best
    m1, m2, v1, v2 = par
    a11 = a12 = a22 = c11 = c12 = c22 = 0.0
    for o1, o2, _ in inc:
        v = o1 * v1 + o2 * v2
        a11 += o1 * o1 / v
        a12 += o1 * o2 / v
        a22 += o2 * o2 / v
        c11 += 0.5 * o1 * o1 / (v * v)
        c12 += 0.5 * o1 * o2 / (v * v)
        c22 += 0.5 * o2 * o2 / (v * v)
    det_a = a11 * a22 - a12 * a12
    det_c = c11 * c22 - c12 * c12
    if det_a <= 0.0 or det_c <= 0.0:
        raise ValueError("the pieces are not identified by the increments")
    fit = PiecewiseBrownianFit(
        breaks=(b,),
        drifts=(m1, m2),
        sigmas=(math.sqrt(v1), math.sqrt(v2)),
        se_drifts=(math.sqrt(a22 / det_a), math.sqrt(a11 / det_a)),
        se_sigmas=(
            math.sqrt(c22 / det_c / (4.0 * v1)),
            math.sqrt(c11 / det_c / (4.0 * v2)),
        ),
        loglik=ell,
        n_increments=counts,
        times=(
            math.fsum(o1 for o1, _, _ in inc),
            math.fsum(o2 for _, o2, _ in inc),
        ),
        iterations=used,
        gradient_norm=0.0,
    )
    return fit, par


@_equation("EQ-MEAS-TRC-092")
@_equation("EQ-MEAS-TRC-102")
@_scientific_method(
    "uncertis.fit_at_break_time", operation="stats.estimation.piecewise_drift_fit"
)
def fit_at_break_time(
    histories: Sequence[DriftHistory],
    break_time: float,
    *,
    min_increments: int = 3,
) -> PiecewiseBrownianFit:
    """Fit the two pieces for a given break time.

    The log-likelihood of [EQ-MEAS-TRC-092] is maximized over the two drifts
    and the two diffusions by Fisher scoring from several starts (see
    :func:`_two_piece_fit`), keeping the best; its ``loglik`` is the profile
    log-likelihood of the break time as far as the starts find its maximum
    [EQ-MEAS-TRC-102]. The likelihood itself is continuous in the break time
    because the overlaps of an increment with the pieces are, and smooth
    between reading times (derived here); the maximum found is not proved to
    be the global one. Unlike
    :func:`uncertis.measurement.traceability.oot_age_detection_piecewise.fit_piecewise_brownian`
    a run that stops short of the tolerance is not an error, and the
    ``gradient_norm`` field is zero.

    Args:
        histories: Histories with at least two readings each.
        break_time: Positive time between the pieces.
        min_increments: Smallest number of whole increments inside each piece.

    Returns:
        The fit of the two pieces at that break time.

    Raises:
        ValueError: If the break time leaves fewer than ``min_increments``
            whole increments in a piece or the fit is not possible.

    References:
        [EQ-MEAS-TRC-102].

    """
    b = require_finite_real(break_time, name="break_time")
    lo, hi = _admissible_range(histories, min_increments)
    tol = 1e-12 * max(1.0, abs(hi))
    if not lo - tol <= b <= hi + tol:
        raise ValueError("the break time leaves too few increments in a piece")
    return _two_piece_fit(histories, b)[0]


@dataclass(frozen=True)
class BreakTimeFit:
    """Maximum-likelihood break time of a two-piece Brownian drift.

    Args:
        break_time: The estimate.
        fit: Fit of the two pieces at the estimate.
        loglik: Profile log-likelihood at the estimate, the same value that
            :func:`break_likelihood_ratio_test` uses in its statistic.
        scan: Pairs ``(time, profile log-likelihood)`` of the scan points in
            increasing time order.
        bracket: The interval of the golden-section search that gave the
            estimate (the whole admissible range if it is a scan point).
        boundary: ``"lower"`` or ``"upper"`` when the estimate is an end of
            the admissible range and no ``search`` was given, else the empty
            string.
        n_evaluations: Number of fits made.

    References:
        [EQ-MEAS-TRC-102]. No mathematical equation is evaluated.

    """

    break_time: float
    fit: PiecewiseBrownianFit
    loglik: float
    scan: tuple[tuple[float, float], ...]
    bracket: tuple[float, float]
    boundary: str
    n_evaluations: int


_TOP_POINTS = 3
_TOP_MARGIN = 3.0
_MAX_INNER = 12


@_equation("EQ-MEAS-TRC-102")
def _scan(
    histories: Sequence[DriftHistory],
    min_increments: int,
    inner: int,
    search: tuple[float, float] | None,
) -> tuple[
    float, PiecewiseBrownianFit, list[float], list[float], tuple[float, float], int
]:
    """Scan the profile log-likelihood of the break time and refine it.

    Every cell between consecutive reading times gets ``inner`` interior
    points, or more in proportion to its length (``3 length / median length``
    up to 12). Golden-section searches then run on the brackets between the
    scan neighbours of each of the three best scan points whose value is within
    3 of the best.

    Args:
        histories: Histories with at least two readings each.
        min_increments: Smallest number of whole increments inside a piece.
        inner: Smallest number of interior scan points per cell, at least 1.
        search: Optional limits of the search.

    Returns:
        The best break time, its fit, the scan points and their values, the
        bracket of the search that gave the estimate and the number of fits.

    Raises:
        ValueError: If an argument is invalid or no break time is admissible.

    References:
        [EQ-MEAS-TRC-102].

    """
    if inner < 1:
        raise ValueError("inner must be at least 1")
    lo, hi = _admissible_range(histories, min_increments)
    if search is not None:
        a = require_finite_real(search[0], name="search lower")
        b = require_finite_real(search[1], name="search upper")
        if b < a:
            raise ValueError("search must have its lower end first")
        lo, hi = max(lo, a), min(hi, b)
        if lo > hi:
            raise ValueError("the search limits miss the admissible range")
    cache: dict[float, tuple[PiecewiseBrownianFit, _Pars] | None] = {}
    last: list[_Pars] = []

    def at(x: float) -> float:
        """Return the profile log-likelihood at ``x``, ``-inf`` if refused.

        Args:
            x: Break time.

        Returns:
            The log-likelihood of the best fit with that break.

        References:
            [EQ-MEAS-TRC-102].

        """
        if x not in cache:
            try:
                res = _two_piece_fit(histories, x, last[-1:])
                cache[x] = res
                last.append(res[1])
            except ValueError:
                cache[x] = None
        got = cache[x]
        return -math.inf if got is None else got[0].loglik

    times = sorted({t for h in histories for t in h.times if lo <= t <= hi} | {lo, hi})
    cells = [b - a for a, b in zip(times[:-1], times[1:], strict=True)]
    median = sorted(cells)[len(cells) // 2] if cells else 1.0
    pts: set[float] = set(times)
    for a, b in zip(times[:-1], times[1:], strict=True):
        k_in = max(inner, min(_MAX_INNER, math.ceil(3.0 * (b - a) / median)))
        pts.update(a + (b - a) * k / (k_in + 1) for k in range(1, k_in + 1))
    points = sorted(pts)
    values = [at(x) for x in points]
    if max(values) == -math.inf:
        raise ValueError("no break time gives an identified fit")
    order = sorted(range(len(points)), key=lambda i: -values[i])[:_TOP_POINTS]
    best_x, best_v = points[order[0]], values[order[0]]
    best_bracket = (
        points[max(order[0] - 1, 0)],
        points[min(order[0] + 1, len(points) - 1)],
    )
    done: set[tuple[float, float]] = set()
    for i in order:
        if values[i] < values[order[0]] - _TOP_MARGIN:
            continue
        br = (points[max(i - 1, 0)], points[min(i + 1, len(points) - 1)])
        if br[1] <= br[0] or br in done:
            continue
        done.add(br)
        x_g, v_g = _golden_maximum(at, br[0], br[1])
        if v_g > best_v:
            best_x, best_v, best_bracket = x_g, v_g, br
    got = cache[best_x]
    if got is None:
        raise ValueError("no break time gives an identified fit")
    return best_x, got[0], points, values, best_bracket, len(cache)


@_equation("EQ-MEAS-TRC-102")
@_scientific_method(
    "uncertis.fit_break_time", operation="stats.estimation.change_point_location"
)
def fit_break_time(
    histories: Sequence[DriftHistory],
    *,
    min_increments: int = 3,
    inner: int = 2,
    search: tuple[float, float] | None = None,
) -> BreakTimeFit:
    """Estimate the break time of a two-piece Brownian drift.

    The profile log-likelihood of :func:`fit_at_break_time` is evaluated at
    every reading time in the admissible range and at ``inner`` equally spaced
    interior points of every cell between consecutive ones (more in cells
    longer than the median, up to 12); golden-section searches then refine the
    brackets between the scan neighbours of the three best scan points
    [EQ-MEAS-TRC-102] (derived here). A bracket can hold a kink at a reading
    time, which golden section tolerates. The result is the best point found:
    a higher maximum between scan points, or at a break the inner fit missed,
    is not excluded. The returned fit and log-likelihood are the ones found
    during the search, so the same value enters the statistic of
    :func:`break_likelihood_ratio_test`.

    Args:
        histories: Histories with at least two readings each.
        min_increments: Smallest number of whole increments inside each piece
            (at least 2). The admissible range of the break time follows.
        inner: Smallest number of interior scan points per cell, at least 1.
        search: Optional limits ``(a, b)`` of the search, clipped to the
            admissible range; with ``a == b`` the fit is made at that time.

    Returns:
        The fit.

    Raises:
        ValueError: If an argument is invalid, no break time is admissible
            or the limits miss the admissible range.

    References:
        [EQ-MEAS-TRC-102].

    """
    integer_at_least(inner, "inner", 0)
    best_x, fit, points, values, bracket, n_fits = _scan(
        histories, min_increments, inner, search
    )
    boundary = ""
    if search is None:
        if best_x == points[0]:
            boundary = "lower"
        elif best_x == points[-1]:
            boundary = "upper"
    return BreakTimeFit(
        break_time=best_x,
        fit=fit,
        loglik=fit.loglik,
        scan=tuple(zip(points, values, strict=True)),
        bracket=bracket,
        boundary=boundary,
        n_evaluations=n_fits,
    )


@dataclass(frozen=True)
class BreakLikelihoodRatioTest:
    """Likelihood-ratio test of no break against one break.

    Args:
        statistic: ``2 (l_break - l_none)``, never negative.
        p_value: ``(1 + #{T* >= T} + n_failed) / (1 + B)`` with ``B`` the
            number of bootstrap samples drawn: a sample whose fit was not
            possible counts as exceeding the statistic.
        null_statistics: The bootstrap statistics ``T*`` that could be
            computed.
        n_failed: Bootstrap samples whose fit was not possible.
        break_fit: The break-time fit of the data.
        loglik_none: Log-likelihood of the one-piece fit.
        seed: Seed of the bootstrap.

    References:
        [EQ-MEAS-TRC-103]. No mathematical equation is evaluated.

    """

    statistic: float
    p_value: float
    null_statistics: tuple[float, ...]
    n_failed: int
    break_fit: BreakTimeFit
    loglik_none: float
    seed: int


@_equation("EQ-MEAS-TRC-103")
@_scientific_method(
    "uncertis.break_likelihood_ratio_test",
    operation="measurement.traceability.break_existence_test",
)
def break_likelihood_ratio_test(
    histories: Sequence[DriftHistory],
    *,
    n_bootstrap: int = 99,
    seed: int = 0,
    min_increments: int = 3,
    inner: int = 2,
) -> BreakLikelihoodRatioTest:
    """Test no break against one break with a parametric bootstrap.

    The statistic is ``T = 2 (l_1 - l_0)`` with ``l_1`` the maximum over the
    break time of the profile log-likelihood of :func:`fit_break_time` and
    ``l_0`` the log-likelihood of the one-piece fit; the observed ``T`` and
    every bootstrap ``T*`` use the same search and the same log-likelihood
    route. The break time is not identified under the null, so ``T`` has no
    chi-square law and none is used. Its null law is that of the same
    statistic on ``n_bootstrap`` samples drawn from the fitted one-piece
    model: every history keeps its reading times and its first reading, and
    its increments are ``N(mu dt, sigma^2 dt)`` with the one-piece estimates
    [EQ-MEAS-TRC-103] (derived here; the parametric bootstrap is classical
    and was not read). For readings without noise ``T`` does not depend on the
    fitted drift and diffusion; with reading noise in the data the null law
    is not that of this model and the test is not calibrated. A sample whose
    fit is not possible counts as exceeding ``T`` in the p-value.

    Args:
        histories: Histories with at least two readings each.
        n_bootstrap: Number of bootstrap samples, at least 19.
        seed: Seed of the bootstrap random generator.
        min_increments: As in :func:`fit_break_time`.
        inner: As in :func:`fit_break_time`.

    Returns:
        The statistic, the p-value and the bootstrap statistics.

    Raises:
        ValueError: If an argument is invalid or the data do not allow a
            break fit.

    References:
        [EQ-MEAS-TRC-103].

    """
    if n_bootstrap < 19:
        raise ValueError("n_bootstrap must be at least 19")
    found = fit_break_time(histories, min_increments=min_increments, inner=inner)
    null = fit_piecewise_brownian(histories, [])
    stat = max(0.0, 2.0 * (found.loglik - null.loglik))
    mu0, sd0 = null.drifts[0], null.sigmas[0]
    rng = seeded_generator(seed)
    draws: list[float] = []
    failed = 0
    for _ in range(n_bootstrap):
        sample: list[DriftHistory] = []
        for h in histories:
            dev = [h.deviations[0]]
            for a, b in zip(h.times[:-1], h.times[1:], strict=True):
                dt = b - a
                dev.append(dev[-1] + mu0 * dt + sd0 * math.sqrt(dt) * rng.gauss(0, 1))
            sample.append(DriftHistory(h.times, tuple(dev), h.label))
        try:
            ll1 = _scan(sample, min_increments, inner, None)[1].loglik
            ll0 = fit_piecewise_brownian(sample, []).loglik
        except ValueError:
            failed += 1
            continue
        draws.append(max(0.0, 2.0 * (ll1 - ll0)))
    exceed = sum(1 for t in draws if t >= stat)
    return BreakLikelihoodRatioTest(
        statistic=stat,
        p_value=(1.0 + exceed + failed) / (1.0 + n_bootstrap),
        null_statistics=tuple(draws),
        n_failed=failed,
        break_fit=found,
        loglik_none=null.loglik,
        seed=seed,
    )
