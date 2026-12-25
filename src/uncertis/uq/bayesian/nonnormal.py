"""Posterior of a location from readings with a non-normal error law.

Readings ``x_i = mu + sigma e_i`` carry independent errors ``e_i`` with a
standardized law: Student ``t`` with known degrees of freedom, Laplace
``exp(-|e|) / 2`` or rectangular on ``[-1, 1]`` (then ``sigma`` is the
half-width). The location ``mu`` has a flat or a normal prior; the scale is
known or has one of the priors of :mod:`uncertis.uq.bayesian.scale_priors`.
The joint posterior of ``(mu, log sigma)`` is the product of the likelihood
and the priors; it has no closed form for the ``t`` and Laplace laws, so the
marginal of ``mu`` is a finite mixture over Gauss-Legendre nodes of ``log
sigma`` [EQ-MEAS-GUM-070]. Its distribution function is tabulated on a grid
``centre + s sinh(w)`` (with a breakpoint at every reading for the Laplace
law), interpolated by monotone cubic Hermite pieces, and the posterior
mean, standard deviation and shortest interval are read from it
[EQ-MEAS-GUM-071].

A rectangular law has the exact posterior of EQ-MEAS-GUM-072: given the
half-width ``a`` the location is uniform on ``[c - (a - R), c + (a - R)]``
(``c`` the midrange, ``R`` the half-range), and the marginal of ``mu`` for an
unknown half-width reduces to one-dimensional integrals of the prior; a power
prior ``a^-k`` gives the closed form ``(R + |mu - c|)^-(n + k - 1)``.

As the degrees of freedom grow the ``t`` posterior tends to that of normal
readings with the same scale prior, the limit of EQ-MEAS-GUM-073. A moment
that does not exist is returned as ``None``, never as a number.

References:
    [EQ-MEAS-GUM-070], [EQ-MEAS-GUM-071], [EQ-MEAS-GUM-072],
    [EQ-MEAS-GUM-073], [EQ-MEAS-GUM-060].

"""

from __future__ import annotations

import bisect
import math
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist, median, stdev

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import (
    RandomStream,
    require_finite_real,
    resolve_stream,
)
from uncertis.core._checks import known_number
from uncertis.uq.bayesian.scale_priors import ScalePrior, gauss_legendre_rule

__all__ = [
    "ErrorLaw",
    "LocationPosterior",
    "LocationPrior",
    "RectangularPosterior",
    "flat_location_prior",
    "laplace_errors",
    "location_posterior",
    "normal_location_prior",
    "rectangular_posterior",
    "student_t_errors",
]

_LAWS = ("student-t", "laplace", "rectangular")
_ORDER = 8
_PANEL = 0.5
_SCAN_STEP = 0.5
_SCAN_MIN_POINTS = 5
_DROP_NATS = 45.0
_CELL_ORDER = 4
_TAIL_TOLERANCE = 1e-13
_W_MAX = 50.0
_SCAN_POINTS = 1000
_EDGE = 1e-12
_EDGE_ROOM = 0.5


@dataclass(frozen=True)
class ErrorLaw:
    """Standardized law of one reading error.

    Args:
        kind: ``student-t``, ``laplace`` or ``rectangular``.
        df: Degrees of freedom of the ``student-t`` law (positive, finite);
            ignored by the others.

    References:
        [EQ-MEAS-GUM-070].

    """

    kind: str
    df: float = math.nan

    @_equation("EQ-MEAS-GUM-070")
    def __post_init__(self) -> None:
        """Validate the kind and the degrees of freedom.

        Raises:
            ValueError: If the kind is unknown or a ``student-t`` law has no
                positive finite ``df``.

        References:
            [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

        """
        if self.kind not in _LAWS:
            raise ValueError(f"kind must be one of {_LAWS}")
        if self.kind == "student-t":
            df = require_finite_real(self.df, name="df")
            if df <= 0.0:
                raise ValueError("df must be positive")

    @_equation("EQ-MEAS-GUM-070")
    def log_density(self, z: float) -> float:
        """Return the log density of the standardized error at ``z``.

        Args:
            z: Standardized error.

        Returns:
            The normalized log density (``-inf`` outside the rectangular
            support ``[-1, 1]``).

        Equation:
            [EQ-MEAS-GUM-070].

        References:
            [EQ-MEAS-GUM-070].

        """
        if self.kind == "student-t":
            nu = self.df
            constant = (
                math.lgamma(0.5 * (nu + 1.0))
                - math.lgamma(0.5 * nu)
                - 0.5 * math.log(nu * math.pi)
            )
            return constant - 0.5 * (nu + 1.0) * math.log1p(z * z / nu)
        if self.kind == "laplace":
            return -abs(z) - math.log(2.0)
        return -math.log(2.0) if abs(z) <= 1.0 else -math.inf


@_equation("EQ-MEAS-GUM-070")
@_scientific_method("uncertis.student_t_errors", operation="uq.bayesian.error_law")
def student_t_errors(df: float) -> ErrorLaw:
    """Return the Student ``t`` error law with ``df`` degrees of freedom.

    Args:
        df: Positive finite degrees of freedom.

    Returns:
        The law.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    return ErrorLaw("student-t", df)


@_equation("EQ-MEAS-GUM-070")
@_scientific_method("uncertis.laplace_errors", operation="uq.bayesian.error_law")
def laplace_errors() -> ErrorLaw:
    """Return the Laplace error law ``exp(-|e|) / 2``.

    Returns:
        The law.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    return ErrorLaw("laplace")


@dataclass(frozen=True)
class LocationPrior:
    """Prior density of the location, flat or normal.

    Args:
        kind: ``flat`` or ``normal``.
        mean: Prior mean of the normal prior.
        sd: Prior standard deviation of the normal prior (positive).

    References:
        [EQ-MEAS-GUM-070].

    """

    kind: str = "flat"
    mean: float = 0.0
    sd: float = 1.0

    @_equation("EQ-MEAS-GUM-070")
    def __post_init__(self) -> None:
        """Validate the kind and the normal parameters.

        Raises:
            ValueError: If the kind is unknown or the normal prior has a
                non-positive or non-finite standard deviation.

        References:
            [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

        """
        if self.kind not in ("flat", "normal"):
            raise ValueError("kind must be 'flat' or 'normal'")
        if self.kind == "normal":
            require_finite_real(self.mean, name="mean")
            if require_finite_real(self.sd, name="sd") <= 0.0:
                raise ValueError("sd must be positive")

    @_equation("EQ-MEAS-GUM-070")
    def log_density(self, mu: float) -> float:
        """Return the log prior density at ``mu``, up to a constant.

        Args:
            mu: Location.

        Returns:
            ``0`` for the flat prior, ``-(mu - mean)^2 / (2 sd^2)`` otherwise.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-GUM-070].

        """
        known_number(mu, "mu")
        if self.kind == "flat":
            return 0.0
        z = (mu - self.mean) / self.sd
        return -0.5 * z * z


@_equation("EQ-MEAS-GUM-070")
def flat_location_prior() -> LocationPrior:
    """Return the flat prior on the location.

    Returns:
        The prior.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    return LocationPrior("flat")


@_equation("EQ-MEAS-GUM-070")
@_scientific_method(
    "uncertis.normal_location_prior", operation="uq.bayesian.location_prior"
)
def normal_location_prior(mean: float, sd: float) -> LocationPrior:
    """Return a normal prior on the location.

    Args:
        mean: Prior mean.
        sd: Positive prior standard deviation.

    Returns:
        The prior.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    return LocationPrior("normal", mean, sd)


@_equation("EQ-MEAS-GUM-070")
def _clean(readings: Sequence[float]) -> tuple[float, ...]:
    """Validate the readings.

    Args:
        readings: Finite real readings.

    Returns:
        The readings as a tuple.

    Raises:
        ValueError: If there is no reading.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    xs = tuple(require_finite_real(x, name="readings") for x in readings)
    if not xs:
        raise ValueError("at least one reading is required")
    return xs


@_equation("EQ-MEAS-GUM-070")
def _composite(
    a: float, b: float, width: float = _PANEL, order: int = _ORDER
) -> list[tuple[float, float]]:
    """Return composite Gauss-Legendre points and weights on ``[a, b]``.

    Args:
        a: Lower end.
        b: Upper end, above ``a``.
        width: Largest panel width.
        order: Nodes per panel.

    Returns:
        Pairs ``(point, weight)``.

    Equation:
        [EQ-MEAS-GUM-070].

    References:
        [EQ-MEAS-GUM-070].

    """
    count = max(1, math.ceil((b - a) / width))
    nodes, weights = gauss_legendre_rule(order)
    half = 0.5 * (b - a) / count
    out: list[tuple[float, float]] = []
    for k in range(count):
        mid = a + (2 * k + 1) * half
        out.extend(
            (mid + half * x, half * w) for x, w in zip(nodes, weights, strict=True)
        )
    return out


@_equation("EQ-MEAS-GUM-070")
def _scan_grid(start: float, end: float) -> list[float]:
    """Return the scan points of ``log sigma`` on ``[start, end]``.

    The ends are included. The spacing is at most the scan step, and there are
    at least five points, so that a prior support narrower than the step still
    has interior points: the ends themselves lie outside an open support,
    where the prior density is zero.

    Args:
        start: Lower end.
        end: Upper end, above ``start``.

    Returns:
        The points in increasing order.

    References:
        [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

    """
    count = max(_SCAN_MIN_POINTS, math.ceil((end - start) / _SCAN_STEP) + 1)
    return [start + (end - start) * i / (count - 1) for i in range(count)]


@_equation("EQ-MEAS-GUM-071")
def _tail_exponent(
    law: ErrorLaw,
    count: int,
    scale: float | ScalePrior,
    prior: LocationPrior,
) -> float:
    """Return ``e`` with ``p(mu | x) ~ |mu|^-e`` for large ``|mu|``.

    Args:
        law: Error law.
        count: Number of readings.
        scale: Known scale or its prior.
        prior: Location prior.

    Returns:
        Infinity when the tail is lighter than any power.

    Equation:
        [EQ-MEAS-GUM-071].

    References:
        [EQ-MEAS-GUM-071].

    """
    if prior.kind == "normal":
        return math.inf
    own = count * (law.df + 1.0) if law.kind == "student-t" else math.inf
    if isinstance(scale, ScalePrior):
        own = min(own, count + scale.tail_exponent - 1.0)
    return own


class _Joint:
    """Log joint density of ``(mu, u = log sigma)`` and its ``u`` mixture.

    References:
        [EQ-MEAS-GUM-070].

    """

    @_equation("EQ-MEAS-GUM-070")
    def __init__(
        self,
        xs: tuple[float, ...],
        law: ErrorLaw,
        scale: float | ScalePrior,
        prior: LocationPrior,
    ) -> None:
        """Store the model.

        Args:
            xs: Readings.
            law: ``student-t`` or ``laplace`` error law.
            scale: Known scale or a scale prior.
            prior: Location prior.

        References:
            [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

        """
        self.xs = xs
        self.law = law
        self.scale = scale
        self.prior = prior
        self.n = len(xs)
        self.half = 0.5 * (law.df + 1.0) if law.kind == "student-t" else 0.0
        self.inv_nu = 1.0 / law.df if law.kind == "student-t" else 0.0
        self.points: tuple[float, ...] = ()
        self.consts: tuple[float, ...] = ()
        self.sigmas: tuple[float, ...] = ()

    @_equation("EQ-MEAS-GUM-070")
    def kernel(self, mu: float, sigma: float) -> float:
        """Return ``sum log f_kernel((x_i - mu) / sigma)``.

        The standardized error is formed by a division, so that a scale near
        the ends of the double range does not need its reciprocal.

        Args:
            mu: Location.
            sigma: Scale, positive.

        Returns:
            The log likelihood without constants.

        Equation:
            [EQ-MEAS-GUM-070].

        References:
            [EQ-MEAS-GUM-070].

        """
        if self.law.kind == "student-t":
            total = 0.0
            for x in self.xs:
                z = (x - mu) / sigma
                total += math.log1p(z * z * self.inv_nu)
            return -self.half * total
        return -math.fsum(abs(x - mu) / sigma for x in self.xs)

    @_equation("EQ-MEAS-GUM-070")
    def sigma_part(self, u: float) -> float:
        """Return the part of the log joint that depends on ``u`` only.

        Args:
            u: Logarithm of the scale.

        Returns:
            ``-n u`` plus, for an unknown scale, ``log pi(e^u) + u``.

        Equation:
            [EQ-MEAS-GUM-070].

        References:
            [EQ-MEAS-GUM-070].

        """
        total = -self.n * u
        if isinstance(self.scale, ScalePrior):
            return total + self.scale.log_density(self.sigma_of(u)) + u
        return total

    @_equation("EQ-MEAS-GUM-070")
    def sigma_of(self, u: float) -> float:
        """Return the scale at the node ``u``.

        Args:
            u: Logarithm of the scale.

        Returns:
            The known scale itself, or ``exp(u)`` (zero or infinite when it
            leaves the double range) for a scale prior.

        References:
            [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

        """
        if not isinstance(self.scale, ScalePrior):
            return float(self.scale)
        try:
            return math.exp(u)
        except OverflowError:
            return math.inf

    @_equation("EQ-MEAS-GUM-070")
    def log_joint(self, mu: float, u: float) -> float:
        """Return the log joint density of ``(mu, u)`` up to a constant.

        Args:
            mu: Location.
            u: Logarithm of the scale.

        Returns:
            The log density, ``-inf`` where it vanishes.

        Equation:
            [EQ-MEAS-GUM-070].

        References:
            [EQ-MEAS-GUM-070].

        """
        part = self.sigma_part(u)
        if part == -math.inf:
            return -math.inf
        return part + self.prior.log_density(mu) + self.kernel(mu, self.sigma_of(u))

    @_equation("EQ-MEAS-GUM-070")
    def set_nodes(self, nodes: Sequence[tuple[float, float]], reference: float) -> None:
        """Store the quadrature nodes of ``u`` with their constants.

        Args:
            nodes: Pairs ``(u, weight)``.
            reference: Log level subtracted to avoid overflow.

        References:
            [EQ-MEAS-GUM-070]. No mathematical equation is evaluated.

        """
        keep = [(u, w) for u, w in nodes if self.sigma_part(u) > -math.inf]
        self.points = tuple(u for u, _ in keep)
        self.consts = tuple(
            self.sigma_part(u) + math.log(w) - reference for u, w in keep
        )
        self.sigmas = tuple(self.sigma_of(u) for u in self.points)

    @_equation("EQ-MEAS-GUM-070")
    def marginal(self, mu: float) -> float:
        """Return the unnormalized marginal density of ``mu``.

        Args:
            mu: Location.

        Returns:
            ``sum_j q_j exp(log_joint(mu, u_j) - reference)``.

        Equation:
            [EQ-MEAS-GUM-070].

        References:
            [EQ-MEAS-GUM-070].

        """
        lp = self.prior.log_density(mu)
        total = 0.0
        for const, sigma in zip(self.consts, self.sigmas, strict=True):
            total += math.exp(const + lp + self.kernel(mu, sigma))
        return total


@_equation("EQ-MEAS-GUM-070")
def _scale_nodes(
    joint: _Joint, centre_candidates: Sequence[float], s_eff: float, variance: bool
) -> tuple[list[tuple[float, float]], float]:
    """Return Gauss-Legendre nodes of ``log sigma`` and the reference level.

    The window contains every scan point where the profile of the joint over
    the candidate locations, plus ``u`` for the width of the conditional
    law, is within 45 nats of its maximum (and, when the variance of ``mu``
    is needed, the same with ``2 u`` added); it is cut at the ends of the
    prior support.

    Args:
        joint: The model.
        centre_candidates: Locations at which the profile is evaluated.
        s_eff: Scale of the readings, centre of the scan.
        variance: Whether the second moment of ``mu`` is needed.

    Returns:
        ``(nodes, reference)`` with the nodes as pairs ``(u, weight)``.

    Raises:
        ValueError: If the prior support is too far from the readings or the
            posterior is improper.

    Equation:
        [EQ-MEAS-GUM-070].

    References:
        [EQ-MEAS-GUM-070].

    """
    prior = joint.scale
    assert isinstance(prior, ScalePrior)
    uc = math.log(s_eff)
    start, end = uc - 60.0, uc + 120.0
    if prior.lower > 0.0:
        start = max(start, math.log(prior.lower))
    if math.isfinite(prior.upper):
        end = min(end, math.log(prior.upper))
    if not start < end:
        raise ValueError("the prior support is too far from the readings")
    grid = _scan_grid(start, end)
    count = len(grid)
    prof = []
    for u in grid:
        best = max(joint.log_joint(mu, u) for mu in centre_candidates)
        prof.append(best + u if best > -math.inf else -math.inf)
    peak = max(prof)
    if peak == -math.inf:
        raise ValueError("the posterior of sigma vanishes on the window")
    keep = [i for i, v in enumerate(prof) if v >= peak - _DROP_NATS]
    if variance:
        shifted = [v + 2.0 * u for v, u in zip(prof, grid, strict=True)]
        top = max(shifted)
        keep += [i for i, v in enumerate(shifted) if v >= top - _DROP_NATS]
    first, last = min(keep), max(keep)
    if last == count - 1 and not math.isfinite(prior.upper):
        raise ValueError("the posterior of sigma is not integrable on the window")
    a = grid[max(0, first - 1)]
    b = grid[min(count - 1, last + 1)]
    width = _PANEL / max(1, math.ceil((joint.n + 2) / 10.0))
    return _composite(a, b, width), peak


@_equation("EQ-MEAS-GUM-071")
def _hermite_cell(
    x0: float, x1: float, f0: float, f1: float, d0: float, d1: float
) -> Callable[[float], float]:
    """Return the distribution function on one cell.

    Monotone cubic Hermite interpolation of the values ``f0``, ``f1`` with
    the end slopes ``d0``, ``d1`` (the density); linear interpolation when
    the slopes violate the monotonicity condition ``d <= 3 (f1 - f0) / h``.

    Args:
        x0: Left end.
        x1: Right end.
        f0: Distribution function at ``x0``.
        f1: Distribution function at ``x1``.
        d0: Density at ``x0``.
        d1: Density at ``x1``.

    Returns:
        A function of ``x`` in ``[x0, x1]``.

    Equation:
        [EQ-MEAS-GUM-071].

    References:
        [EQ-MEAS-GUM-071].

    """
    h = x1 - x0
    delta = (f1 - f0) / h if h > 0.0 else 0.0
    linear = d0 > 3.0 * delta or d1 > 3.0 * delta

    def value(x: float) -> float:
        """Evaluate the interpolant at ``x``.

        Args:
            x: Point in the cell.

        Returns:
            The distribution function.

        References:
            [EQ-MEAS-GUM-071].

        """
        if h <= 0.0:
            return f1
        t = (x - x0) / h
        if linear:
            return f0 + (f1 - f0) * t
        t2, t3 = t * t, t * t * t
        return (
            (2 * t3 - 3 * t2 + 1) * f0
            + (t3 - 2 * t2 + t) * h * d0
            + (-2 * t3 + 3 * t2) * f1
            + (t3 - t2) * h * d1
        )

    return value


@_equation("EQ-MEAS-GUM-071")
def _shortest_level(quantile: Callable[[float], float], probability: float) -> float:
    """Return the lower probability level of the shortest interval.

    The length ``q(a + p) - q(a)`` is scanned on 1000 points of ``a`` in
    ``[0, 1 - p]`` and refined by golden-section search.

    Args:
        quantile: Quantile function.
        probability: Coverage in ``(0, 1)``.

    Returns:
        The level ``a`` that minimizes ``q(a + p) - q(a)``.

    Raises:
        ValueError: If ``probability`` is not strictly between 0 and 1.

    Equation:
        [EQ-MEAS-GUM-071].

    References:
        [EQ-MEAS-GUM-071].

    """
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie strictly between 0 and 1")
    room = 1.0 - probability

    def length(a: float) -> float:
        """Return the interval length from quantile level ``a``.

        Args:
            a: Lower probability level.

        Returns:
            ``q(a + p) - q(a)``.

        References:
            [EQ-MEAS-GUM-071]. No mathematical equation is evaluated.

        """
        lo = min(1.0 - _EDGE, max(_EDGE, a))
        hi = min(1.0 - _EDGE, max(_EDGE, a + probability))
        return quantile(hi) - quantile(lo)

    grid = [room * i / _SCAN_POINTS for i in range(_SCAN_POINTS + 1)]
    values = [length(a) for a in grid]
    best = min(range(len(grid)), key=values.__getitem__)
    low = grid[max(0, best - 1)]
    high = grid[min(_SCAN_POINTS, best + 1)]
    ratio = 0.5 * (math.sqrt(5.0) - 1.0)
    c = high - ratio * (high - low)
    d = low + ratio * (high - low)
    fc, fd = length(c), length(d)
    for _ in range(60):
        if fc < fd:
            high, d, fd = d, c, fc
            c = high - ratio * (high - low)
            fc = length(c)
        else:
            low, c, fc = c, d, fd
            d = low + ratio * (high - low)
            fd = length(d)
    a = 0.5 * (low + high)
    if length(a) > values[best]:
        a = grid[best]
    return a


@_equation("EQ-MEAS-GUM-071")
def _shortest(
    quantile: Callable[[float], float], probability: float
) -> tuple[float, float]:
    """Return the shortest interval of the given probability.

    Args:
        quantile: Quantile function.
        probability: Coverage in ``(0, 1)``.

    Returns:
        ``(low, high)``.

    Raises:
        ValueError: If ``probability`` is not strictly between 0 and 1.

    Equation:
        [EQ-MEAS-GUM-071].

    References:
        [EQ-MEAS-GUM-071].

    """
    a = _shortest_level(quantile, probability)
    lo = min(1.0 - _EDGE, max(_EDGE, a))
    hi = min(1.0 - _EDGE, max(_EDGE, a + probability))
    return quantile(lo), quantile(hi)


@dataclass(frozen=True)
class LocationPosterior:
    """Posterior of the location under a Student ``t`` or Laplace error law.

    Args:
        law: The error law.
        count: Number of readings.
        centre: Centre of the tabulation grid.
        mean: Posterior mean, ``None`` if it does not exist.
        standard_deviation: Posterior standard deviation, ``None`` if it
            does not exist.
        tail_exponent: ``e`` with ``p(mu | x) ~ |mu|^-e`` (infinity for a
            tail lighter than any power).
        truncated_mass: Estimated posterior mass beyond the tabulated grid.
        edges: Grid points of the tabulation.
        cumulative: Distribution function at the grid points.
        density: Density at the grid points.
        sigma_nodes: Quadrature nodes of ``log sigma`` (one for a known
            scale).
        model: The joint density, kept for pointwise evaluation.

    References:
        [EQ-MEAS-GUM-070], [EQ-MEAS-GUM-071].

    """

    law: ErrorLaw
    count: int
    centre: float
    mean: float | None
    standard_deviation: float | None
    tail_exponent: float
    truncated_mass: float
    edges: tuple[float, ...]
    cumulative: tuple[float, ...]
    density: tuple[float, ...]
    sigma_nodes: tuple[float, ...]
    model: _Joint = field(repr=False, compare=False)
    total: float = field(repr=False, compare=False, default=1.0)

    @_equation("EQ-MEAS-GUM-070")
    def pdf(self, x: float) -> float:
        """Return the posterior density of the location at ``x``.

        Args:
            x: Point.

        Returns:
            The mixture over the scale nodes, normalized on the grid.

        Equation:
            [EQ-MEAS-GUM-070].

        References:
            [EQ-MEAS-GUM-070].

        """
        return self.model.marginal(x) / self.total

    @_equation("EQ-MEAS-GUM-071")
    def _cell(self, x: float) -> int:
        """Return the index of the grid cell that contains ``x``.

        Args:
            x: Point inside the grid.

        Returns:
            The index ``k`` with ``edges[k] <= x <= edges[k + 1]``.

        References:
            [EQ-MEAS-GUM-071]. No mathematical equation is evaluated.

        """
        return min(len(self.edges) - 2, bisect.bisect_right(self.edges, x) - 1)

    @_equation("EQ-MEAS-GUM-071")
    def _hermite(self, k: int) -> Callable[[float], float]:
        """Return the interpolant of the distribution function in cell ``k``.

        Args:
            k: Cell index.

        Returns:
            A function of ``x`` in the cell.

        Equation:
            [EQ-MEAS-GUM-071].

        References:
            [EQ-MEAS-GUM-071].

        """
        return _hermite_cell(
            self.edges[k],
            self.edges[k + 1],
            self.cumulative[k],
            self.cumulative[k + 1],
            self.density[k],
            self.density[k + 1],
        )

    @_equation("EQ-MEAS-GUM-071")
    def cdf(self, x: float) -> float:
        """Return ``P(mu <= x | readings)``.

        The tabulated value at the left end of the cell containing ``x`` plus
        the integral of the density over the part of the cell to the left of
        ``x`` (an 8-point Gauss-Legendre rule on one smooth piece).

        Args:
            x: Point.

        Returns:
            The distribution function.

        Raises:
            ValueError: If a number is missing.

        Equation:
            [EQ-MEAS-GUM-071].

        References:
            [EQ-MEAS-GUM-071].

        """
        known_number(x, "x")
        if x <= self.edges[0]:
            return 0.0
        if x >= self.edges[-1]:
            return 1.0
        k = self._cell(x)
        x0 = self.edges[k]
        nodes, weights = gauss_legendre_rule(_ORDER)
        half = 0.5 * (x - x0)
        part = math.fsum(
            half * w * self.model.marginal(x0 + half * (g + 1.0))
            for g, w in zip(nodes, weights, strict=True)
        )
        return min(1.0, max(0.0, self.cumulative[k] + part / self.total))

    @_equation("EQ-MEAS-GUM-071")
    def _fast_quantile(self, p: float) -> float:
        """Return the quantile of the Hermite interpolant of the table.

        Args:
            p: Probability strictly between 0 and 1.

        Returns:
            The point where the interpolant equals ``p``.

        Equation:
            [EQ-MEAS-GUM-071].

        References:
            [EQ-MEAS-GUM-071].

        """
        k = min(
            len(self.edges) - 2, max(0, bisect.bisect_right(self.cumulative, p) - 1)
        )
        cell = self._hermite(k)
        low, high = self.edges[k], self.edges[k + 1]
        for _ in range(70):
            mid = 0.5 * (low + high)
            if cell(mid) < p:
                low = mid
            else:
                high = mid
        return 0.5 * (low + high)

    @_equation("EQ-MEAS-GUM-071")
    def quantile(self, p: float) -> float:
        """Return the posterior quantile of probability ``p``.

        The root of the interpolated table is polished by three Newton steps
        on the integrated density, confined to its cell.

        Args:
            p: Probability strictly between 0 and 1.

        Returns:
            The point ``x`` with ``cdf(x) = p``.

        Raises:
            ValueError: If ``p`` is not strictly between 0 and 1.

        Equation:
            [EQ-MEAS-GUM-071].

        References:
            [EQ-MEAS-GUM-071].

        """
        if not 0.0 < p < 1.0:
            raise ValueError("p must lie strictly between 0 and 1")
        x = self._fast_quantile(p)
        k = self._cell(x)
        low, high = self.edges[k], self.edges[k + 1]
        for _ in range(3):
            slope = self.pdf(x)
            if not slope > 0.0:
                break
            x = min(high, max(low, x - (self.cdf(x) - p) / slope))
        return x

    @_equation("EQ-MEAS-GUM-071")
    def interval(self, probability: float = 0.95) -> tuple[float, float]:
        """Return the shortest interval with the given posterior probability.

        The lower probability level of the shortest interval is found on the
        interpolated table; the ends are polished to the exact distribution
        function and then moved by a secant iteration to the point where the
        two end densities are equal (the condition of an interior optimum).

        Args:
            probability: Coverage in ``(0, 1)``.

        Returns:
            ``(low, high)``.

        Equation:
            [EQ-MEAS-GUM-071].

        References:
            [EQ-MEAS-GUM-071].

        """
        level = _shortest_level(self._fast_quantile, probability)
        lo = min(1.0 - _EDGE, max(_EDGE, level))
        hi = min(1.0 - _EDGE, max(_EDGE, level + probability))
        low, high = self.quantile(lo), self.quantile(hi)
        width = high - low

        def gap(x: float) -> float:
            """Return ``pdf(upper end) - pdf(x)`` for the interval from ``x``.

            Args:
                x: Lower end.

            Returns:
                The difference of the densities at the two ends, zero at the
                shortest interval of an interior optimum.

            References:
                [EQ-MEAS-GUM-071].

            """
            level_up = min(1.0 - _EDGE, self.cdf(x) + probability)
            return self.pdf(self.quantile(level_up)) - self.pdf(x)

        x0, x1 = low, low + 1e-5 * width
        g0, g1 = gap(x0), gap(x1)
        for _ in range(8):
            if g1 == g0 or abs(x1 - x0) < 1e-12 * width:
                break
            x0, x1, g0 = x1, x1 - g1 * (x1 - x0) / (g1 - g0), g1
            if abs(x1 - low) > 1e-2 * width:
                return low, high
            g1 = gap(x1)
        if abs(x1 - low) > 1e-2 * width or not math.isfinite(g1):
            return low, high
        level_up = min(1.0 - _EDGE, self.cdf(x1) + probability)
        return x1, self.quantile(level_up)

    @_equation("EQ-MEAS-GUM-071")
    def sample(
        self, size: int, seed: int | RandomStream, label: str = "nonnormal"
    ) -> tuple[float, ...]:
        """Draw the location by the inverse of the tabulated distribution.

        Args:
            size: Number of draws.
            seed: Root seed or stream.
            label: Child-stream key.

        Returns:
            ``size`` draws.

        Raises:
            ValueError: If ``size`` is not a positive integer.

        Equation:
            [EQ-MEAS-GUM-071].

        References:
            [EQ-MEAS-GUM-071].

        """
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("size must be a positive integer")
        gen = resolve_stream(seed).child(label).generator()
        out = []
        for _ in range(size):
            p = min(1.0 - 1e-15, max(1e-15, gen.random()))
            out.append(self._fast_quantile(p))
        return tuple(out)


@_equation("EQ-MEAS-GUM-070")
@_equation("EQ-MEAS-GUM-071")
@_scientific_method(
    "uncertis.location_posterior", operation="uq.bayesian.measurand_posterior"
)
def location_posterior(
    readings: Sequence[float],
    law: ErrorLaw,
    scale: float | ScalePrior,
    prior: LocationPrior | None = None,
    *,
    cells_per_unit: int = 16,
) -> LocationPosterior:
    """Return the posterior of the location for ``t`` or Laplace readings.

    ``x_i = mu + sigma e_i`` with ``e_i`` iid with the standardized law. The
    scale ``sigma`` is a number (known) or a :class:`ScalePrior` (unknown,
    prior density of ``sigma``); the location prior defaults to flat. The
    marginal posterior of ``mu`` is tabulated on the grid
    ``centre + s sinh(w)``, ``|w| <= W``, with ``cells_per_unit`` cells per
    unit of ``w`` and the extent ``W`` chosen so that the tail beyond the grid
    is below ``1e-13`` of the central mass (at most ``W = 50``); the
    Laplace law has a breakpoint at every reading.

    Args:
        readings: One or more finite readings (two or more, not all equal,
            for an unknown scale).
        law: ``student-t`` or ``laplace`` error law.
        scale: Known scale or a prior of the scale.
        prior: Location prior; flat if ``None``.
        cells_per_unit: Cells per unit of ``w``, at least 2.

    Returns:
        The posterior.

    The problem is scale free: readings and a known scale multiplied by ``s``
    give the distribution function of the original problem at the point
    divided by ``s``, for every ``s`` for which the tabulation can be
    represented. The cells near the centre are about ``s_mu / cells_per_unit``
    wide (``s_mu`` the scale of the location, the scale divided by the square
    root of the number of readings, for an unknown scale that of the readings),
    and a scale for which they would fall below the smallest normal double is
    refused. At the other end, a grid that would pass the largest double is
    cut short; ``truncated_mass`` then reports the mass beyond it.

    Raises:
        ValueError: For a rectangular law (use :func:`rectangular_posterior`),
            a non-positive known scale, too few readings, an improper
            posterior (tail exponent at most one), a scale of the location
            below ``cells_per_unit`` times the smallest normal double, or
            readings so close to the largest double that no grid fits.

    Equation:
        [EQ-MEAS-GUM-070], [EQ-MEAS-GUM-071].

    References:
        [EQ-MEAS-GUM-070], [EQ-MEAS-GUM-071].

    """
    xs = _clean(readings)
    if law.kind == "rectangular":
        raise ValueError("use rectangular_posterior for the rectangular law")
    if isinstance(cells_per_unit, bool) or not isinstance(cells_per_unit, int):
        raise ValueError("cells_per_unit must be an integer")
    if cells_per_unit < 2:
        raise ValueError("cells_per_unit must be at least 2")
    pri = prior if prior is not None else flat_location_prior()
    n = len(xs)
    unknown = isinstance(scale, ScalePrior)
    if unknown:
        if n < 2:
            raise ValueError("an unknown scale needs at least two readings")
        s_eff = stdev(xs)
        if not s_eff > 0.0:
            raise ValueError("the readings must not all be equal")
        sigma_known = math.nan
    else:
        sigma_known = require_finite_real(scale, name="scale")
        if sigma_known <= 0.0:
            raise ValueError("scale must be positive")
        s_eff = sigma_known
    exponent = _tail_exponent(law, n, scale, pri)
    if not exponent > 1.0:
        raise ValueError("the posterior of the location is improper")
    c = float(median(xs))
    s_mu = s_eff / math.sqrt(n)
    if pri.kind == "normal":
        prec = 1.0 / (s_mu * s_mu) + 1.0 / (pri.sd * pri.sd)
        centre = (c / (s_mu * s_mu) + pri.mean / (pri.sd * pri.sd)) / prec
        s_mu = 1.0 / math.sqrt(prec)
    else:
        centre = c
    smallest = sys.float_info.min * cells_per_unit
    if s_mu < smallest:
        raise ValueError(
            f"the scale of the location, {s_mu:.3g}, is below {smallest:.3g}: "
            "the cells of the tabulation would fall below the smallest normal "
            "double and the posterior cannot be represented"
        )
    joint = _Joint(xs, law, scale, pri)
    if unknown:
        ordered = sorted(xs)
        cand = {centre, c, *ordered}
        cand.update(0.5 * (a + b) for a, b in zip(ordered, ordered[1:], strict=False))
        nodes, ref = _scale_nodes(
            joint, sorted(cand), s_eff, exponent > 3.0 and pri.kind == "flat"
        )
        joint.set_nodes(nodes, ref)
    else:
        u0 = math.log(sigma_known)
        joint.set_nodes([(u0, 1.0)], joint.log_joint(centre, u0))
    top = joint.marginal(centre)
    power = 3.0 if exponent > 3.0 else 2.0 if exponent > 2.0 else 1.0
    room = _EDGE_ROOM * (sys.float_info.max - abs(centre))
    limit = min(_W_MAX, math.asinh(room / s_mu))
    if limit < 1.0:
        raise ValueError(
            "the readings are too close to the largest double for a "
            "tabulation of the posterior"
        )
    extent = min(8.0, limit)
    while extent < limit:
        ok = True
        for sign in (-1.0, 1.0):
            reach = math.sinh(extent)
            val = joint.marginal(centre + sign * s_mu * reach)
            if val * reach**power > _TAIL_TOLERANCE * top:
                ok = False
        if ok:
            break
        extent += 2.0
    extent = min(extent, limit)
    steps = math.ceil(2.0 * extent * cells_per_unit)
    steps += steps % 2
    ws = [-extent + 2.0 * extent * k / steps for k in range(steps + 1)]
    edges = [centre + s_mu * math.sinh(w) for w in ws]
    if law.kind == "laplace":
        inside = [x for x in xs if edges[0] < x < edges[-1]]
        edges = sorted(set(edges) | set(inside))
    nodes_g, weights_g = gauss_legendre_rule(_CELL_ORDER)
    masses: list[float] = []
    first = 0.0
    second = 0.0
    for x0, x1 in zip(edges, edges[1:], strict=False):
        half = 0.5 * (x1 - x0)
        mid = 0.5 * (x0 + x1)
        mass = 0.0
        for g, wg in zip(nodes_g, weights_g, strict=True):
            x = mid + half * g
            f = joint.marginal(x) * (half / s_mu) * wg
            mass += f
            offset = (x - centre) / s_mu
            first += f * offset
            second += f * offset * offset
        masses.append(mass)
    unit_total = math.fsum(masses)
    total = unit_total * s_mu
    if not (math.isfinite(total) and total > 0.0 and math.isfinite(unit_total)):
        raise ValueError("the tabulated posterior mass is not a finite positive number")
    cumulative = [0.0]
    for m in masses:
        cumulative.append(cumulative[-1] + m / unit_total)
    density = [joint.marginal(x) / total for x in edges]
    decay = min(exponent, 60.0) - 1.0
    truncated = min(
        1.0,
        (density[0] * abs(edges[0] - centre) + density[-1] * abs(edges[-1] - centre))
        / decay,
    )
    mean: float | None = None
    sd: float | None = None
    if exponent > 2.0:
        mean = centre + s_mu * (first / unit_total)
    if exponent > 3.0:
        sd = s_mu * math.sqrt(max(0.0, second / unit_total - (first / unit_total) ** 2))
    return LocationPosterior(
        law,
        n,
        centre,
        mean,
        sd,
        exponent,
        truncated,
        tuple(edges),
        tuple(cumulative),
        tuple(density),
        tuple(joint.points),
        joint,
        total,
    )


@_equation("EQ-MEAS-GUM-072")
def _phi_mass(zl: float, zu: float) -> float:
    """Return the standard normal mass of ``[zl, zu]`` without cancellation.

    Args:
        zl: Lower standardized end.
        zu: Upper standardized end, at least ``zl``.

    Returns:
        ``Phi(zu) - Phi(zl)``, computed from upper tails when ``zl > 0``.

    Equation:
        [EQ-MEAS-GUM-072].

    References:
        [EQ-MEAS-GUM-072].

    """
    root = math.sqrt(2.0)
    if zl > 0.0:
        return 0.5 * (math.erfc(zl / root) - math.erfc(zu / root))
    if zu < 0.0:
        return 0.5 * (math.erfc(-zu / root) - math.erfc(-zl / root))
    return NormalDist().cdf(zu) - NormalDist().cdf(zl)


@dataclass(frozen=True)
class RectangularPosterior:
    """Posterior of the location from readings with a rectangular error.

    Every reading lies in ``[mu - a, mu + a]``; ``c`` is the midrange and
    ``R`` the half-range of the readings. Given ``a >= R`` the location is
    supported on ``[c - t, c + t]`` with ``t = a - R``. For a known ``a`` and
    a flat prior the law is uniform, for a normal prior truncated normal. For
    an unknown ``a`` with a scale prior ``pi`` and a flat prior on ``mu``
    the density is ``G(R + |mu - c|) / (2 Z)`` with ``G(r) = int_r^inf pi(a)
    a^-n da``; a power prior ``a^-k`` gives the closed form
    ``(R + |mu - c|)^-m`` with ``m = n + k - 1`` [EQ-MEAS-GUM-072].

    Args:
        count: Number of readings.
        centre: Midrange ``c``.
        radius: Half-range ``R``.
        half_width: The known half-width, ``None`` if it is unknown.
        scale_prior: Prior of the half-width, ``None`` if it is known.
        location_prior: Prior of the location.
        mean: Posterior mean, ``None`` if it does not exist.
        standard_deviation: Posterior standard deviation, ``None`` if it does
            not exist.
        tail_exponent: ``e`` with ``p(mu | x) ~ |mu|^-e``.
        normaliser: ``Z = int t h(R + t) dt`` of the unknown-width case.
        reference: Log level used in the integrals.
        window: Window of ``log t`` of the integrals.
        t_support: Smallest and largest ``t`` allowed by the prior.

    References:
        [EQ-MEAS-GUM-072].

    """

    count: int
    centre: float
    radius: float
    half_width: float | None
    scale_prior: ScalePrior | None
    location_prior: LocationPrior
    mean: float | None
    standard_deviation: float | None
    tail_exponent: float
    normaliser: float = 1.0
    reference: float = 0.0
    window: tuple[float, float] = (0.0, 0.0)
    t_support: tuple[float, float] = (0.0, math.inf)

    @_equation("EQ-MEAS-GUM-072")
    def _integral(self, q: float, t0: float, t1: float) -> float:
        """Return ``int t^q h(R + t) dt`` over ``[t0, t1]`` (unknown width).

        The integral is taken in ``v = log t`` by composite Gauss-Legendre
        panels over the stored window and the support of the prior.

        Args:
            q: Power of ``t``.
            t0: Lower end, non-negative.
            t1: Upper end, possibly infinite.

        Returns:
            The integral with the stored reference level removed.

        Equation:
            [EQ-MEAS-GUM-072].

        References:
            [EQ-MEAS-GUM-072].

        """
        prior = self.scale_prior
        assert prior is not None
        lo = max(t0, self.t_support[0])
        hi = min(t1, self.t_support[1])
        if hi <= 0.0 or hi <= lo:
            return 0.0
        v0 = self.window[0] if lo <= 0.0 else max(self.window[0], math.log(lo))
        v1 = self.window[1] if math.isinf(hi) else min(self.window[1], math.log(hi))
        if not v0 < v1:
            return 0.0
        total = 0.0
        for v, w in _composite(v0, v1):
            t = math.exp(v)
            lp = prior.log_density(self.radius + t)
            if lp == -math.inf:
                continue
            log_h = lp - self.count * math.log(self.radius + t)
            total += w * math.exp((q + 1.0) * v + log_h - self.reference)
        return total

    @_equation("EQ-MEAS-GUM-072")
    def _half_mass(self, d: float) -> float:
        """Return ``P(c <= mu <= c + d)`` for an unknown half-width.

        Args:
            d: Distance from the midrange, non-negative.

        Returns:
            ``(A(d) + d G(d)) / (2 Z)`` of EQ-MEAS-GUM-072.

        Equation:
            [EQ-MEAS-GUM-072].

        References:
            [EQ-MEAS-GUM-072].

        """
        below = self._integral(1.0, 0.0, d)
        above = self._integral(0.0, d, math.inf)
        return (below + d * above) / (2.0 * self.normaliser)

    @_equation("EQ-MEAS-GUM-072")
    def _bounds(self) -> tuple[float, float]:
        """Return the support of the known-width posterior.

        Returns:
            ``(c - t, c + t)`` with ``t = a - R``.

        References:
            [EQ-MEAS-GUM-072]. No mathematical equation is evaluated.

        """
        assert self.half_width is not None
        t = self.half_width - self.radius
        return self.centre - t, self.centre + t

    @_equation("EQ-MEAS-GUM-072")
    def pdf(self, x: float) -> float:
        """Return the posterior density at ``x``.

        Args:
            x: Point.

        Returns:
            The density (zero outside the support of a known width).

        Raises:
            ValueError: If a number is missing.

        Equation:
            [EQ-MEAS-GUM-072].

        References:
            [EQ-MEAS-GUM-072].

        """
        known_number(x, "x")
        if self.half_width is not None:
            lo, hi = self._bounds()
            if not lo <= x <= hi:
                return 0.0
            if self.location_prior.kind == "flat":
                return 1.0 / (hi - lo)
            pr = self.location_prior
            mass = _phi_mass((lo - pr.mean) / pr.sd, (hi - pr.mean) / pr.sd)
            z = (x - pr.mean) / pr.sd
            return math.exp(-0.5 * z * z) / (pr.sd * math.sqrt(2.0 * math.pi) * mass)
        d = abs(x - self.centre)
        return self._integral(0.0, d, math.inf) / (2.0 * self.normaliser)

    @_equation("EQ-MEAS-GUM-072")
    def cdf(self, x: float) -> float:
        """Return ``P(mu <= x | readings)``.

        Args:
            x: Point.

        Returns:
            The distribution function.

        Equation:
            [EQ-MEAS-GUM-072].

        References:
            [EQ-MEAS-GUM-072].

        """
        if self.half_width is not None:
            lo, hi = self._bounds()
            if x <= lo:
                return 0.0
            if x >= hi:
                return 1.0
            if self.location_prior.kind == "flat":
                return (x - lo) / (hi - lo)
            pr = self.location_prior
            zl, zu = (lo - pr.mean) / pr.sd, (hi - pr.mean) / pr.sd
            return _phi_mass(zl, (x - pr.mean) / pr.sd) / _phi_mass(zl, zu)
        d = x - self.centre
        half = self._half_mass(abs(d))
        return 0.5 + half if d >= 0.0 else 0.5 - half

    @_equation("EQ-MEAS-GUM-072")
    def quantile(self, p: float) -> float:
        """Return the posterior quantile of probability ``p``.

        Args:
            p: Probability strictly between 0 and 1.

        Returns:
            The point ``x`` with ``cdf(x) = p`` (bisection).

        Raises:
            ValueError: If ``p`` is not strictly between 0 and 1.

        Equation:
            [EQ-MEAS-GUM-072].

        References:
            [EQ-MEAS-GUM-072].

        """
        if not 0.0 < p < 1.0:
            raise ValueError("p must lie strictly between 0 and 1")
        if self.half_width is not None:
            lo, hi = self._bounds()
            if self.location_prior.kind == "flat":
                return lo + p * (hi - lo)
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if self.cdf(mid) < p:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        if p == 0.5:
            return self.centre
        target = abs(p - 0.5)
        high = max(self.radius, 1e-300)
        for _ in range(4000):
            if self._half_mass(high) >= target:
                break
            high *= 2.0
        low = 0.0
        for _ in range(100):
            mid = 0.5 * (low + high)
            if self._half_mass(mid) < target:
                low = mid
            else:
                high = mid
        d = 0.5 * (low + high)
        return self.centre + d if p > 0.5 else self.centre - d

    @_equation("EQ-MEAS-GUM-072")
    def interval(self, probability: float = 0.95) -> tuple[float, float]:
        """Return the shortest interval with the given posterior probability.

        For a flat prior the density is symmetric about ``c`` and does not
        increase away from it, so the shortest interval is symmetric; for a
        known width and a normal prior it is found by a scan.

        Args:
            probability: Coverage in ``(0, 1)``.

        Returns:
            ``(low, high)``.

        Raises:
            ValueError: If ``probability`` is not strictly between 0 and 1.

        Equation:
            [EQ-MEAS-GUM-072].

        References:
            [EQ-MEAS-GUM-072].

        """
        if not 0.0 < probability < 1.0:
            raise ValueError("probability must lie strictly between 0 and 1")
        if self.location_prior.kind == "flat":
            if self.half_width is not None:
                t = self.half_width - self.radius
                return self.centre - probability * t, self.centre + probability * t
            d = self.quantile(0.5 * (1.0 + probability)) - self.centre
            return self.centre - d, self.centre + d
        return _shortest(self.quantile, probability)

    @_equation("EQ-MEAS-GUM-072")
    def sample(
        self, size: int, seed: int | RandomStream, label: str = "rectangular"
    ) -> tuple[float, ...]:
        """Draw the location by the inverse distribution function.

        Args:
            size: Number of draws.
            seed: Root seed or stream.
            label: Child-stream key.

        Returns:
            ``size`` draws.

        Raises:
            ValueError: If ``size`` is not a positive integer.

        Equation:
            [EQ-MEAS-GUM-072].

        References:
            [EQ-MEAS-GUM-072].

        """
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("size must be a positive integer")
        gen = resolve_stream(seed).child(label).generator()
        if self.half_width is None:
            return self._sample_mixture(size, gen)
        return tuple(
            self.quantile(min(1.0 - 1e-15, max(1e-15, gen.random())))
            for _ in range(size)
        )

    @_equation("EQ-MEAS-GUM-072")
    def _sample_mixture(self, size: int, gen: random.Random) -> tuple[float, ...]:
        """Draw ``t = a - R`` from its posterior, then ``mu`` uniformly.

        The density of ``v = log t`` is ``t^2 h(R + t)``, tabulated with a
        step of 0.01 and inverted piecewise linearly; given ``t`` the
        location is uniform on ``[c - t, c + t]``.

        Args:
            size: Number of draws.
            gen: Random generator.

        Returns:
            The draws of ``mu``.

        Equation:
            [EQ-MEAS-GUM-072].

        References:
            [EQ-MEAS-GUM-072].

        """
        prior = self.scale_prior
        assert prior is not None
        a, b = self.window
        cells = max(2, math.ceil((b - a) / 0.01))
        edges = [a + (b - a) * i / cells for i in range(cells + 1)]
        dens = []
        for v in edges:
            lp = prior.log_density(self.radius + math.exp(v))
            dens.append(
                0.0
                if lp == -math.inf
                else math.exp(
                    2.0 * v
                    + lp
                    - self.count * math.log(self.radius + math.exp(v))
                    - self.reference
                )
            )
        cum = [0.0]
        for i in range(cells):
            cum.append(cum[-1] + 0.5 * (dens[i] + dens[i + 1]))
        total = cum[-1]
        out = []
        for _ in range(size):
            target = gen.random() * total
            k = min(cells - 1, max(0, bisect.bisect_right(cum, target) - 1))
            span = cum[k + 1] - cum[k]
            frac = (target - cum[k]) / span if span > 0.0 else 0.5
            t = math.exp(edges[k] + (b - a) / cells * frac)
            out.append(self.centre + t * (2.0 * gen.random() - 1.0))
        return tuple(out)


@_equation("EQ-MEAS-GUM-072")
def _unknown_window(
    prior: ScalePrior,
    n: int,
    radius: float,
    t_support: tuple[float, float],
    var: bool,
) -> tuple[tuple[float, float], float]:
    """Return the window of ``log t`` and the reference level of the integrals.

    Every scan point where the kernel ``(q + 1) v + log h(R + e^v)`` for
    ``q = 0`` and ``q = 1`` (and ``q = 3`` when the variance is needed) is
    within 45 nats of its maximum is inside the window, which is cut at the
    support of the prior.

    Args:
        prior: Prior of the half-width.
        n: Number of readings.
        radius: Half-range ``R`` of the readings, positive.
        t_support: Smallest and largest ``t = a - R`` allowed by the prior.
        var: Whether the second moment is needed.

    Returns:
        ``(window, reference)``.

    Raises:
        ValueError: If the posterior is improper or the support of the prior
            is far from the readings.

    Equation:
        [EQ-MEAS-GUM-072].

    References:
        [EQ-MEAS-GUM-072].

    """
    start = math.log(radius) - 60.0
    end = math.log(radius) + 120.0
    if t_support[0] > 0.0:
        start = max(start, math.log(t_support[0]))
    if math.isfinite(t_support[1]):
        end = min(end, math.log(t_support[1]))
    if not start < end:
        raise ValueError("the prior support is too far from the readings")
    grid = _scan_grid(start, end)
    count = len(grid)
    base = []
    for v in grid:
        lp = prior.log_density(radius + math.exp(v))
        if lp == -math.inf:
            base.append(-math.inf)
        else:
            base.append(lp - n * math.log(radius + math.exp(v)))
    keep: list[int] = []
    for q in (0.0, 1.0, 3.0) if var else (0.0, 1.0):
        kern = [(q + 1.0) * v + b for v, b in zip(grid, base, strict=True)]
        top = max(kern)
        if top == -math.inf:
            raise ValueError("the posterior vanishes on the window")
        keep += [i for i, k in enumerate(kern) if k >= top - _DROP_NATS]
    first, last = min(keep), max(keep)
    if last == count - 1 and not math.isfinite(t_support[1]):
        raise ValueError("the posterior of the half-width is not integrable")
    ref = max(v + b for v, b in zip(grid, base, strict=True))
    return (grid[max(0, first - 1)], grid[min(count - 1, last + 1)]), ref


@_equation("EQ-MEAS-GUM-072")
@_scientific_method(
    "uncertis.rectangular_posterior", operation="uq.bayesian.measurand_posterior"
)
def rectangular_posterior(
    readings: Sequence[float],
    half_width: float | ScalePrior,
    prior: LocationPrior | None = None,
) -> RectangularPosterior:
    """Return the exact posterior of the location for rectangular errors.

    Args:
        readings: Two or more finite readings (not all equal for an unknown
            half-width).
        half_width: The known half-width ``a`` (strictly above the half-range
            of the readings) or a :class:`ScalePrior` for ``a``.
        prior: Location prior, flat by default. A normal prior is available
            for a known half-width only.

    Returns:
        The posterior.

    Raises:
        ValueError: If the half-width is not above the half-range, the
            readings are all equal for an unknown half-width, a normal
            location prior is combined with an unknown half-width, or the
            posterior is improper.

    Equation:
        [EQ-MEAS-GUM-072].

    References:
        [EQ-MEAS-GUM-072].

    """
    xs = _clean(readings)
    n = len(xs)
    pri = prior if prior is not None else flat_location_prior()
    c = 0.5 * (min(xs) + max(xs))
    radius = 0.5 * (max(xs) - min(xs))
    if not isinstance(half_width, ScalePrior):
        a = require_finite_real(half_width, name="half_width")
        if not a > radius:
            raise ValueError("half_width must exceed the half-range of the readings")
        t = a - radius
        if pri.kind == "flat":
            return RectangularPosterior(
                n, c, radius, a, None, pri, c, t / math.sqrt(3.0), math.inf
            )
        lo, hi = c - t, c + t
        zl, zu = (lo - pri.mean) / pri.sd, (hi - pri.mean) / pri.sd
        mass = _phi_mass(zl, zu)
        pts = _composite(lo, hi, width=(hi - lo) / 16.0, order=_ORDER)
        norm = pri.sd * math.sqrt(2.0 * math.pi) * mass
        dens = [math.exp(-0.5 * ((x - pri.mean) / pri.sd) ** 2) / norm for x, _ in pts]
        m1 = math.fsum(w * f * x for (x, w), f in zip(pts, dens, strict=True))
        m2 = math.fsum(
            w * f * (x - m1) ** 2 for (x, w), f in zip(pts, dens, strict=True)
        )
        return RectangularPosterior(
            n, c, radius, a, None, pri, m1, math.sqrt(m2), math.inf
        )
    if pri.kind != "flat":
        raise ValueError("a normal location prior needs a known half-width")
    if not radius > 0.0:
        raise ValueError("the readings must not all be equal")
    k = half_width.tail_exponent
    exponent = n + k - 1.0 if math.isfinite(k) else math.inf
    if not exponent > 1.0:
        raise ValueError("the posterior of the location is improper")
    t_support = (max(0.0, half_width.lower - radius), half_width.upper - radius)
    window, ref = _unknown_window(half_width, n, radius, t_support, exponent > 3.0)
    probe = RectangularPosterior(
        n,
        c,
        radius,
        None,
        half_width,
        pri,
        None,
        None,
        exponent,
        1.0,
        ref,
        window,
        t_support,
    )
    z = probe._integral(1.0, 0.0, math.inf)
    mean = c if exponent > 2.0 else None
    sd = None
    if exponent > 3.0:
        sd = math.sqrt(probe._integral(3.0, 0.0, math.inf) / (3.0 * z))
    return RectangularPosterior(
        n,
        c,
        radius,
        None,
        half_width,
        pri,
        mean,
        sd,
        exponent,
        z,
        ref,
        window,
        t_support,
    )
