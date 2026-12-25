"""Posterior of a mean under scale priors other than the conjugate one.

For ``n`` independent normal readings with mean ``xbar`` and
``S = sum (x - xbar)^2`` the conjugate normal-inverse-gamma family of
:mod:`uncertis.uq.bayesian.type_a` fixes the shape of the prior of the standard
deviation ``sigma``. This module keeps a flat prior on the mean and accepts a
prior ``pi(sigma)`` of another shape: a half-normal, a half-Cauchy, a uniform
and a log-uniform prior, each optionally truncated to ``[lower, upper]``.

Integrating the mean out of the likelihood leaves
``p(sigma | x) ~ pi(sigma) sigma^-(n-1) exp(-S / (2 sigma^2))`` and, given
``sigma``, the mean is ``N(xbar, sigma^2 / n)`` [EQ-MEAS-GUM-060]. The
posterior of the mean is therefore a scale mixture of normal laws; its
distribution function, standard deviation and credible interval come from one
dimensional Gauss-Legendre quadrature over ``log sigma`` [EQ-MEAS-GUM-061].
The log-uniform prior ``pi = 1 / sigma`` gives the reference posterior
``t_{n-1}`` of :mod:`uncertis.uq.bayesian.type_a`, and a power ``sigma^-q`` gives
``t_{n-1-q}`` [EQ-MEAS-GUM-062]. A moment that does not exist is returned as
``None``, never as a number.

References:
    [EQ-MEAS-GUM-060], [EQ-MEAS-GUM-061], [EQ-MEAS-GUM-062],
    [EQ-MEAS-GUM-020].

"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RandomStream,
    require_finite_real,
    resolve_stream,
)
from uncertis.core._checks import finite_real, known_number
from uncertis.uq.bayesian.type_a import MeanPosterior

__all__ = [
    "ScalePrior",
    "ScaleMixturePosterior",
    "gauss_legendre_rule",
    "half_cauchy_prior",
    "half_normal_prior",
    "log_uniform_prior",
    "power_prior_posterior",
    "scale_prior_posterior",
    "uniform_prior",
]

_KINDS = ("half-normal", "half-cauchy", "uniform", "log-uniform")
_SQRT2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_SCAN_STEP = 0.25
_DROP_NATS = 40.0
_PRUNE = 1e-22
_SAMPLE_STEP = 0.01


@_equation("EQ-MEAS-GUM-061")
@_source("REF-DAVIS-RABINOWITZ-1984", where=None, relation="background")
@cache
def gauss_legendre_rule(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return Gauss-Legendre nodes and weights on ``[-1, 1]``.

    Each node is a root of the Legendre polynomial ``P_n`` refined by
    Newton's method from ``cos(pi (i - 1/4) / (n + 1/2))``; the weight is
    ``2 / ((1 - x^2) P_n'(x)^2)``.

    Args:
        order: Number of nodes, at least 1.

    Returns:
        Nodes and positive weights, the weights summing to two.

    Raises:
        ValueError: If ``order`` is not a positive integer.

    Equation:
        [EQ-MEAS-GUM-061].

    References:
        [REF-DAVIS-RABINOWITZ-1984] (general reference for the rule, not
        re-read here).

    """
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    nodes: list[float] = []
    weights: list[float] = []
    for index in range(1, order + 1):
        x = math.cos(math.pi * (index - 0.25) / (order + 0.5))
        derivative = 1.0
        for _ in range(100):
            previous, current = 1.0, x
            for degree in range(2, order + 1):
                previous, current = (
                    current,
                    ((2 * degree - 1) * x * current - (degree - 1) * previous) / degree,
                )
            derivative = order * (x * current - previous) / (x * x - 1.0)
            step = current / derivative
            x -= step
            if abs(step) <= 1e-16:
                break
        nodes.append(x)
        weights.append(2.0 / ((1.0 - x * x) * derivative * derivative))
    return tuple(nodes), tuple(weights)


@dataclass(frozen=True)
class ScalePrior:
    """Prior density of the standard deviation ``sigma``, up to a constant.

    ``half-normal`` is ``exp(-sigma^2 / (2 scale^2))``, ``half-cauchy`` is
    ``1 / (1 + (sigma / scale)^2)``, ``uniform`` is ``1`` and ``log-uniform``
    is ``1 / sigma``; every density is zero outside ``(lower, upper)``.

    Args:
        kind: One of ``half-normal``, ``half-cauchy``, ``uniform`` and
            ``log-uniform``.
        scale: Positive scale of the two half laws (ignored by the others).
        lower: Non-negative lower end of the support.
        upper: Upper end of the support, possibly infinite.

    References:
        [EQ-MEAS-GUM-060].

    """

    kind: str
    scale: float = 1.0
    lower: float = 0.0
    upper: float = math.inf

    @_equation("EQ-MEAS-GUM-060")
    def __post_init__(self) -> None:
        """Validate the kind, the scale and the support.

        Raises:
            ValueError: If the kind is unknown, the scale is not positive
                and finite, or ``0 <= lower < upper`` fails.

        References:
            [EQ-MEAS-GUM-060]. No mathematical equation is evaluated.

        """
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}")
        scale = require_finite_real(self.scale, name="scale")
        if scale <= 0.0:
            raise ValueError("scale must be positive")
        lower = require_finite_real(self.lower, name="lower")
        if lower < 0.0:
            raise ValueError("lower must be non-negative")
        if isinstance(self.upper, bool) or math.isnan(float(self.upper)):
            raise ValueError("upper must be a number")
        if not float(self.upper) > lower:
            raise ValueError("upper must exceed lower")

    @property
    @_equation("EQ-MEAS-GUM-061")
    def tail_exponent(self) -> float:
        """Return ``k`` with ``pi(sigma) ~ sigma^-k`` as ``sigma`` grows.

        Returns:
            ``0`` (uniform), ``1`` (log-uniform), ``2`` (half-Cauchy) and
            infinity for the half-normal or any finite upper end.

        References:
            [EQ-MEAS-GUM-061]. No mathematical equation is evaluated.

        """
        if math.isfinite(self.upper) or self.kind == "half-normal":
            return math.inf
        return {"uniform": 0.0, "log-uniform": 1.0, "half-cauchy": 2.0}[self.kind]

    @_equation("EQ-MEAS-GUM-060")
    def log_density(self, sigma: float) -> float:
        """Return the log of the prior density at ``sigma``, up to a constant.

        Args:
            sigma: Standard deviation, positive.

        Returns:
            The log density, ``-inf`` outside the support.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-GUM-060].

        """
        known_number(sigma, "sigma")
        if not self.lower < sigma < self.upper:
            return -math.inf
        if self.kind == "uniform":
            return 0.0
        if self.kind == "log-uniform":
            return -math.log(sigma)
        ratio = sigma / self.scale
        if self.kind == "half-normal":
            return -0.5 * ratio * ratio
        return -math.log1p(ratio * ratio)


@_equation("EQ-MEAS-GUM-060")
def half_normal_prior(
    scale: float, lower: float = 0.0, upper: float = math.inf
) -> ScalePrior:
    """Return a half-normal prior ``exp(-sigma^2 / (2 scale^2))``.

    Args:
        scale: Positive scale.
        lower: Lower end of the support.
        upper: Upper end of the support.

    Returns:
        The prior.

    References:
        [EQ-MEAS-GUM-060]. No mathematical equation is evaluated.

    """
    return ScalePrior("half-normal", scale, lower, upper)


@_equation("EQ-MEAS-GUM-060")
@_scientific_method("uncertis.half_cauchy_prior", operation="uq.bayesian.scale_prior")
def half_cauchy_prior(
    scale: float, lower: float = 0.0, upper: float = math.inf
) -> ScalePrior:
    """Return a half-Cauchy prior ``1 / (1 + (sigma / scale)^2)``.

    Args:
        scale: Positive scale.
        lower: Lower end of the support.
        upper: Upper end of the support.

    Returns:
        The prior.

    References:
        [EQ-MEAS-GUM-060]. No mathematical equation is evaluated.

    """
    return ScalePrior("half-cauchy", scale, lower, upper)


@_equation("EQ-MEAS-GUM-060")
@_scientific_method("uncertis.uniform_prior", operation="uq.bayesian.scale_prior")
def uniform_prior(lower: float = 0.0, upper: float = math.inf) -> ScalePrior:
    """Return a uniform prior on ``(lower, upper)``, improper if unbounded.

    Args:
        lower: Lower end of the support.
        upper: Upper end of the support.

    Returns:
        The prior.

    References:
        [EQ-MEAS-GUM-060]. No mathematical equation is evaluated.

    """
    return ScalePrior("uniform", 1.0, lower, upper)


@_equation("EQ-MEAS-GUM-020")
@_equation("EQ-MEAS-GUM-060")
@_equation("EQ-MEAS-GUM-062")
@_scientific_method("uncertis.log_uniform_prior", operation="uq.bayesian.scale_prior")
def log_uniform_prior(lower: float = 0.0, upper: float = math.inf) -> ScalePrior:
    """Return the log-uniform prior ``1 / sigma`` on ``(lower, upper)``.

    Without bounds this is the reference prior of EQ-MEAS-GUM-020; with
    bounds ``lower > 0`` and ``upper < inf`` it is proper and tends to the
    reference posterior as ``upper / lower`` grows [EQ-MEAS-GUM-062].

    Args:
        lower: Lower end of the support.
        upper: Upper end of the support.

    Returns:
        The prior.

    References:
        [EQ-MEAS-GUM-060], [EQ-MEAS-GUM-062]. No mathematical equation is
        evaluated.

    """
    return ScalePrior("log-uniform", 1.0, lower, upper)


@_equation("EQ-MEAS-GUM-060")
def _log_kernel(prior: ScalePrior, n: int, ss: float, u: float) -> float:
    """Return the log density of ``u = log sigma`` up to a constant.

    ``log pi(e^u) - (n - 2) u - S e^(-2u) / 2`` (the Jacobian ``e^u`` is
    included).

    Args:
        prior: Scale prior.
        n: Number of readings.
        ss: Sum of squared deviations.
        u: Logarithm of the standard deviation.

    Returns:
        The log density, ``-inf`` where it vanishes or overflows.

    Equation:
        [EQ-MEAS-GUM-060].

    References:
        [EQ-MEAS-GUM-060].

    """
    try:
        sigma = math.exp(u)
    except OverflowError:
        return -math.inf
    log_prior = prior.log_density(sigma)
    if log_prior == -math.inf or -2.0 * u > 700.0:
        return -math.inf
    return log_prior - (n - 2) * u - 0.5 * ss * math.exp(-2.0 * u)


@_equation("EQ-MEAS-GUM-061")
def _moment_exists(prior: ScalePrior, n: int, order: float) -> bool:
    """Return whether ``E[sigma^order | x]`` is finite.

    The posterior of ``sigma`` decays like ``sigma^-(n - 1 + k)``.

    Args:
        prior: Scale prior.
        n: Number of readings.
        order: Moment order, non-negative.

    Returns:
        ``True`` when ``n + k > order + 2``.

    Equation:
        [EQ-MEAS-GUM-061].

    References:
        [EQ-MEAS-GUM-061].

    """
    return n + prior.tail_exponent > order + 2.0


@_equation("EQ-MEAS-GUM-060")
def _log_range(prior: ScalePrior, n: int, ss: float) -> tuple[float, float]:
    """Return the interval of ``log sigma`` that carries the posterior.

    The interval contains every grid point where the log density of
    ``log sigma`` (and, if it exists, of ``sigma^2`` times it) is within 40
    nats of its maximum, and is cut at the ends of the prior support.

    Args:
        prior: Scale prior.
        n: Number of readings.
        ss: Sum of squared deviations.

    Returns:
        ``(a, b)`` with ``a < b``.

    Raises:
        ValueError: If the prior support does not meet the window of the
            data or the posterior is improper.

    Equation:
        [EQ-MEAS-GUM-060].

    References:
        [EQ-MEAS-GUM-060].

    """
    centre = 0.5 * math.log(ss / (n - 1))
    start = centre - 80.0
    end = centre + 300.0
    if prior.lower > 0.0:
        start = max(start, math.log(prior.lower))
    if math.isfinite(prior.upper):
        end = min(end, math.log(prior.upper))
    if not start < end:
        raise ValueError("the prior support is too far from the readings")
    count = max(2, math.ceil((end - start) / _SCAN_STEP) + 1)
    grid = [start + (end - start) * i / (count - 1) for i in range(count)]
    logp = [_log_kernel(prior, n, ss, u) for u in grid]
    peak = max(logp)
    if peak == -math.inf:
        raise ValueError("the posterior of sigma vanishes on the window")
    keep = [i for i, v in enumerate(logp) if v >= peak - _DROP_NATS]
    if _moment_exists(prior, n, 2.0):
        shifted = [v + 2.0 * u for v, u in zip(logp, grid, strict=True)]
        top = max(shifted)
        keep += [i for i, v in enumerate(shifted) if v >= top - _DROP_NATS]
    first, last = min(keep), max(keep)
    if not _moment_exists(prior, n, 0.0):
        raise ValueError("the posterior of sigma is improper for these readings")
    if last == count - 1 and not math.isfinite(prior.upper):
        raise ValueError("the posterior of sigma is not integrable on the window")
    a = grid[max(0, first - 1)]
    b = grid[min(count - 1, last + 1)]
    return a, b


@dataclass(frozen=True)
class ScaleMixturePosterior:
    """Posterior of the mean under a flat prior on the mean and a scale prior.

    ``mu | sigma, x ~ N(mean, sigma^2 / count)`` and ``sigma | x`` has the
    density of EQ-MEAS-GUM-060, represented by quadrature nodes ``sigma_i``
    with weights ``weight_i`` that sum to one.

    Args:
        prior: The scale prior.
        count: Number of readings.
        mean: Mean ``xbar`` of the readings.
        sum_squares: ``S = sum (x - xbar)^2``.
        sigma_nodes: Quadrature nodes for the standard deviation.
        weights: Normalised quadrature weights.
        log_range: The interval of ``log sigma`` that was integrated.

    References:
        [EQ-MEAS-GUM-060], [EQ-MEAS-GUM-061].

    """

    prior: ScalePrior
    count: int
    mean: float
    sum_squares: float
    sigma_nodes: tuple[float, ...]
    weights: tuple[float, ...]
    log_range: tuple[float, float]

    @property
    @_equation("EQ-MEAS-GUM-001")
    def scale(self) -> float:
        """Return the Type A scale ``s / sqrt(n)`` of the readings.

        Returns:
            ``sqrt(S / ((n - 1) n))``.

        References:
            [EQ-MEAS-GUM-001]. The scale is that of the Type A evaluation.

        """
        return math.sqrt(self.sum_squares / ((self.count - 1) * self.count))

    @_equation("EQ-MEAS-GUM-061")
    def sigma_moment(self, order: float) -> float | None:
        """Return ``E[sigma^order | x]`` or ``None`` if it is infinite.

        Args:
            order: Non-negative moment order.

        Returns:
            The posterior moment of the standard deviation.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-MEAS-GUM-061].

        """
        finite_real(order, "order")
        if not _moment_exists(self.prior, self.count, order):
            return None
        return math.fsum(
            w * s**order for w, s in zip(self.weights, self.sigma_nodes, strict=True)
        )

    @property
    @_equation("EQ-MEAS-GUM-061")
    def expectation(self) -> float | None:
        """Return the posterior mean of ``mu``, ``None`` if it does not exist.

        Returns:
            ``xbar`` when ``E[sigma | x]`` is finite (``n + k > 3``), else
            ``None``; the law is symmetric about ``xbar`` in any case.

        References:
            [EQ-MEAS-GUM-061].

        """
        return self.mean if _moment_exists(self.prior, self.count, 1.0) else None

    @property
    @_equation("EQ-MEAS-GUM-061")
    def standard_deviation(self) -> float | None:
        """Return the posterior standard deviation of ``mu``.

        Returns:
            ``sqrt(E[sigma^2 | x] / n)``, or ``None`` when ``E[sigma^2]`` is
            infinite (``n + k <= 4``).

        References:
            [EQ-MEAS-GUM-061].

        """
        second = self.sigma_moment(2.0)
        if second is None:
            return None
        return math.sqrt(second / self.count)

    @_equation("EQ-MEAS-GUM-061")
    def cdf(self, x: float) -> float:
        """Return ``P(mu <= x | readings)``.

        Args:
            x: Point.

        Returns:
            ``sum_i w_i Phi(sqrt(n) (x - xbar) / sigma_i)``.

        References:
            [EQ-MEAS-GUM-061].

        """
        d = (x - self.mean) * math.sqrt(self.count)
        return math.fsum(
            w * 0.5 * math.erfc(-d / (s * _SQRT2))
            for w, s in zip(self.weights, self.sigma_nodes, strict=True)
        )

    @_equation("EQ-MEAS-GUM-061")
    def survival(self, x: float) -> float:
        """Return ``P(mu > x | readings)`` without cancellation.

        Args:
            x: Point.

        Returns:
            ``sum_i w_i Phi(-sqrt(n) (x - xbar) / sigma_i)``.

        References:
            [EQ-MEAS-GUM-061].

        """
        d = (x - self.mean) * math.sqrt(self.count)
        return math.fsum(
            w * 0.5 * math.erfc(d / (s * _SQRT2))
            for w, s in zip(self.weights, self.sigma_nodes, strict=True)
        )

    @_equation("EQ-MEAS-GUM-061")
    def pdf(self, x: float) -> float:
        """Return the posterior density of the mean at ``x``.

        Args:
            x: Point.

        Returns:
            ``sum_i w_i sqrt(n) / (sigma_i sqrt(2 pi)) exp(-n (x - xbar)^2 /
            (2 sigma_i^2))``.

        References:
            [EQ-MEAS-GUM-061].

        """
        root = math.sqrt(self.count)
        d = (x - self.mean) * root
        return math.fsum(
            w * root / (s * _SQRT_2PI) * math.exp(-0.5 * (d / s) ** 2)
            for w, s in zip(self.weights, self.sigma_nodes, strict=True)
        )

    @_equation("EQ-MEAS-GUM-061")
    def quantile(self, p: float) -> float:
        """Return the ``p`` quantile of the mean by bisection.

        Args:
            p: Probability strictly between 0 and 1.

        Returns:
            ``x`` with ``P(mu <= x) = p``; the law is symmetric, so the
            upper tail is solved for ``p > 1/2`` and mirrored below.

        Raises:
            ValueError: If ``p`` is not strictly between 0 and 1.

        References:
            [EQ-MEAS-GUM-061].

        """
        if not 0.0 < p < 1.0:
            raise ValueError("probability must lie strictly between 0 and 1")
        if p == 0.5:
            return self.mean
        if p < 0.5:
            return 2.0 * self.mean - self.quantile(1.0 - p)
        tail = 1.0 - p
        low, high = 0.0, self.scale
        for _ in range(4000):
            if self.survival(self.mean + high) <= tail:
                break
            low, high = high, 2.0 * high
        else:
            raise ValueError("the quantile could not be bracketed")
        for _ in range(200):
            mid = 0.5 * (low + high)
            if self.survival(self.mean + mid) > tail:
                low = mid
            else:
                high = mid
            if high - low <= 1e-15 * high:
                break
        return self.mean + 0.5 * (low + high)

    @_equation("EQ-MEAS-GUM-061")
    def interval(self, probability: float) -> tuple[float, float]:
        """Return the equal-tail credible interval of the mean.

        The posterior is symmetric and unimodal about ``xbar``, so this is
        also the shortest interval of that probability.

        Args:
            probability: Coverage probability in ``(0, 1)``.

        Returns:
            ``(lower, upper)``.

        References:
            [EQ-MEAS-GUM-061].

        """
        if not 0.0 < probability < 1.0:
            raise ValueError("probability must lie strictly between 0 and 1")
        upper = self.quantile(0.5 * (1.0 + probability))
        return 2.0 * self.mean - upper, upper

    @_equation("EQ-MEAS-GUM-060")
    @_equation("EQ-MEAS-GUM-065")
    def sample(
        self, size: int, seed: int | RandomStream, label: str = "scale-prior"
    ) -> tuple[float, ...]:
        """Draw the mean: ``log sigma`` from a tabulated inverse, then normal.

        ``log sigma`` is drawn from the posterior density tabulated on a grid
        of step 0.01 with a piecewise-constant density (derived here), then
        ``mu = xbar + sigma z / sqrt(n)`` with ``z ~ N(0, 1)``. The
        tabulation error of the distribution of ``log sigma`` is of order
        1e-4, well below the Monte Carlo error of the draws it serves.

        Args:
            size: Number of draws.
            seed: Root seed or stream.
            label: Child-stream key.

        Returns:
            ``size`` draws of ``mu``.

        Raises:
            ValueError: If ``size`` is not a positive integer.

        Equation:
            [EQ-MEAS-GUM-065].

        References:
            [EQ-MEAS-GUM-060].

        """
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("size must be a positive integer")
        a, b = self.log_range
        cells = max(2, math.ceil((b - a) / _SAMPLE_STEP))
        step = (b - a) / cells
        edges = [a + step * i for i in range(cells + 1)]
        logp = [_log_kernel(self.prior, self.count, self.sum_squares, u) for u in edges]
        peak = max(logp)
        dens = [math.exp(v - peak) if v > -math.inf else 0.0 for v in logp]
        cum = [0.0]
        for i in range(cells):
            cum.append(cum[-1] + 0.5 * (dens[i] + dens[i + 1]))
        total = cum[-1]
        cum = [c / total for c in cum]
        gen = resolve_stream(seed).child(label).generator()
        root = math.sqrt(self.count)
        out = []
        for _ in range(size):
            v = gen.random()
            k = min(cells - 1, max(0, bisect.bisect_right(cum, v) - 1))
            span = cum[k + 1] - cum[k]
            frac = (v - cum[k]) / span if span > 0.0 else 0.5
            u = edges[k] + step * frac
            out.append(self.mean + math.exp(u) * gen.gauss(0.0, 1.0) / root)
        return tuple(out)


@_equation("EQ-MEAS-GUM-020")
@_equation("EQ-MEAS-GUM-060")
@_equation("EQ-MEAS-GUM-061")
@_scientific_method(
    "uncertis.scale_prior_posterior", operation="uq.bayesian.measurand_posterior"
)
def scale_prior_posterior(
    readings: Sequence[float],
    prior: ScalePrior,
    *,
    panel_width: float = 0.5,
    order: int = 16,
) -> ScaleMixturePosterior:
    """Return the posterior of the mean under a flat mean and a scale prior.

    Args:
        readings: At least two finite readings that are not all equal.
        prior: Prior of the standard deviation.
        panel_width: Width in ``log sigma`` of one Gauss-Legendre panel.
        order: Nodes per panel.

    Returns:
        The posterior; see :class:`ScaleMixturePosterior`.

    Raises:
        ValueError: If fewer than two readings are given, all are equal,
            the posterior of ``sigma`` is improper (``n + k <= 2``) or the
            support does not meet the data.

    Equation:
        [EQ-MEAS-GUM-060], [EQ-MEAS-GUM-061].

    References:
        [EQ-MEAS-GUM-020].

    """
    values = [require_finite_real(v, name="reading") for v in readings]
    n = len(values)
    if n < 2:
        raise ValueError("at least two readings are required")
    xbar = math.fsum(values) / n
    ss = math.fsum((v - xbar) ** 2 for v in values)
    if ss <= 0.0:
        raise ValueError("the readings must not all be equal")
    if not panel_width > 0.0:
        raise ValueError("panel_width must be positive")
    a, b = _log_range(prior, n, ss)
    panels = max(1, math.ceil((b - a) / panel_width))
    width = (b - a) / panels
    nodes, gl_weights = gauss_legendre_rule(order)
    us: list[float] = []
    ws: list[float] = []
    for p in range(panels):
        mid = a + (p + 0.5) * width
        for x, w in zip(nodes, gl_weights, strict=True):
            us.append(mid + 0.5 * width * x)
            ws.append(0.5 * width * w)
    logp = [_log_kernel(prior, n, ss, u) for u in us]
    peak = max(logp)
    raw = [
        w * math.exp(v - peak) if v > -math.inf else 0.0
        for w, v in zip(ws, logp, strict=True)
    ]
    total = math.fsum(raw)
    sigmas = [math.exp(u) for u in us]
    weights = [r / total for r in raw]
    if _moment_exists(prior, n, 2.0):
        second = [w * s * s for w, s in zip(weights, sigmas, strict=True)]
        top = math.fsum(second)
        keep_flags = [
            w > _PRUNE or t / top > _PRUNE for w, t in zip(weights, second, strict=True)
        ]
    else:
        keep_flags = [w > _PRUNE for w in weights]
    kept = [
        (s, w) for s, w, flag in zip(sigmas, weights, keep_flags, strict=True) if flag
    ]
    norm = math.fsum(w for _, w in kept)
    return ScaleMixturePosterior(
        prior,
        n,
        xbar,
        ss,
        tuple(s for s, _ in kept),
        tuple(w / norm for _, w in kept),
        (a, b),
    )


@_equation("EQ-MEAS-GUM-020")
@_equation("EQ-MEAS-GUM-062")
@_scientific_method(
    "uncertis.power_prior_posterior",
    operation="stats.inference.power_prior_posterior_mean",
)
def power_prior_posterior(readings: Sequence[float], exponent: float) -> MeanPosterior:
    """Return the closed-form posterior of the mean for ``pi ~ sigma^-q``.

    With a flat prior on the mean and ``pi(sigma) = sigma^-q`` the posterior
    of ``sigma^2`` is inverse gamma with shape ``(n - 2 + q) / 2`` and scale
    ``S / 2``, so the mean has a ``t`` law with ``n - 2 + q`` degrees of
    freedom, location ``xbar`` and scale ``sqrt(S / (n (n - 2 + q)))``:
    ``q = 1`` is the reference posterior of EQ-MEAS-GUM-020 and ``q = 0``
    (uniform) loses one degree of freedom [EQ-MEAS-GUM-062].

    Args:
        readings: At least two finite readings that are not all equal.
        exponent: ``q`` with ``n - 2 + q > 0``.

    Returns:
        The ``t`` posterior of the mean.

    Raises:
        ValueError: If the readings are unusable or ``n - 2 + q <= 0``.

    Equation:
        [EQ-MEAS-GUM-062].

    References:
        [EQ-MEAS-GUM-020].

    """
    values = [require_finite_real(v, name="reading") for v in readings]
    n = len(values)
    q = require_finite_real(exponent, name="exponent")
    if n < 2:
        raise ValueError("at least two readings are required")
    dof = n - 2.0 + q
    if dof <= 0.0:
        raise ValueError("the posterior is improper: n - 2 + exponent <= 0")
    xbar = math.fsum(values) / n
    ss = math.fsum((v - xbar) ** 2 for v in values)
    if ss <= 0.0:
        raise ValueError("the readings must not all be equal")
    scale = math.sqrt(ss / (n * dof))
    sd = scale * math.sqrt(dof / (dof - 2.0)) if dof > 2.0 else None
    return MeanPosterior(xbar, scale, dof, sd)
