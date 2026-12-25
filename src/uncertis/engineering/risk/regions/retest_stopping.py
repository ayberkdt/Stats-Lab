"""A retest rule for shaped regions and stopping with a heavy-tailed error.

Two results extend :mod:`uncertis.engineering.risk.regions.bivariate` and
:mod:`uncertis.engineering.risk.conformity.nonnormal`; both are derived here.

*A retest rule for a bivariate reading.* A true value ``q ~ N(mu, Sq)`` in the
plane is read as ``y1 = q + e1`` with ``e1 ~ N(0, Se)``. With ``A`` the
acceptance region and ``A_in`` and ``A_out`` its shrunk and enlarged copies
(``A_in`` inside ``A`` inside ``A_out``), an item is accepted at once when
``y1`` lies in ``A_in``, rejected at once when it lies outside ``A_out`` and
otherwise measured again; the second reading ``y2 = q + e2`` has an
independent error of the same law and the item is accepted when the mean
``ybar = (y1 + y2) / 2`` lies in ``A`` [EQ-MEAS-CONF-090]. With an empty doubt
zone (both scales equal to one) the rule is the single-reading rule of
:func:`uncertis.engineering.risk.region_global_risks`.

The risks use the independent pair ``ybar ~ N(mu, Sq + Se / 2)`` and
``d / 2 = (y1 - y2) / 2 ~ N(0, Se / 2)``, which is independent of ``(q, ybar)``, so that
``y1 = ybar + d / 2``. Given ``ybar`` the chance that the first reading was in the doubt
zone is a difference of two region probabilities, and ``P(q in T | y1, y2)`` is the
specific conformance probability of the mean reading with the error covariance
``Se / 2``. Both are integrated over ``ybar`` in ``A`` by the nested rule of
:mod:`uncertis.engineering.risk.regions.bivariate` [EQ-MEAS-CONF-091]. The expected
number of readings is ``1 + P(y1 in A_out) - P(y1 in A_in)``.

*Stopping with a Student-t or Laplace error.* A scalar true value ``q ~
N(m0, s0^2)`` is read repeatedly with independent errors of a Student-t or
Laplace law with a stated standard deviation. After ``k`` readings the
posterior probability of conformity ``p_k = P(L <= q <= U | y_1..y_k)`` is
compared with two bounds: the rule accepts when ``p_k >= a``, rejects when
``p_k <= r`` and otherwise reads again, and after the largest count ``K``
accepts when ``p_K`` is at least a final cut [EQ-MEAS-CONF-092]. The
posterior has no sufficient statistic of fixed size, so the unnormalised
posterior on a grid of ``q`` is the state; the readings are integrated by a
composite Gauss-Legendre rule in the angle ``y = c + s tan(theta)``, giving
the probability of accepting and rejecting, the distribution of the number of
readings, the consumer's and producer's risks and, for a fixed true value,
the operating characteristic and the expected count. As the degrees of
freedom of a Student-t error grow with its standard deviation fixed the law
tends to the normal law, and the rule and all its results tend to those of
the normal-error rule, with a difference of order ``1 / nu``
[EQ-MEAS-CONF-093].

References:
    [EQ-MEAS-CONF-090], [EQ-MEAS-CONF-091], [EQ-MEAS-CONF-092],
    [EQ-MEAS-CONF-093], [REF-JCGM-106-2012, Section 9.5], [REF-JKB-1995,
    Chapter 28].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_real, seeded_generator
from uncertis.engineering.risk.conformity.scalar import _legendre_rule
from uncertis.engineering.risk.regions.bivariate import (
    _SQRT_2PI,
    _TRUNCATION,
    _WIDTH,
    Matrix,
    Point,
    Region,
    _joint,
    _mass,
    _matrix,
    _pair,
    _posterior,
)

__all__ = [
    "ReadingErrorLaw",
    "RegionRetestRisks",
    "SimulatedRegionRetest",
    "SimulatedStopping",
    "StoppingAtTrueValue",
    "StoppingOutcome",
    "laplace_reading_error",
    "normal_reading_error",
    "region_retest_risks",
    "simulate_region_retest",
    "simulate_stopping_rule",
    "stopping_operating_characteristic",
    "stopping_rule_risks",
    "student_t_reading_error",
]

_MAX_PANELS = 400
_MAX_READINGS = 5


# ------------------------------------------------ retest rule for regions


@dataclass(frozen=True)
class RegionRetestRisks:
    """Global risks and expected readings of a retest rule for a region.

    Args:
        consumer_risk: ``P(accept and not conform)``.
        producer_risk: ``P(reject and conform)``.
        probability_accept: ``P(accept)``.
        probability_conform: ``P(q in T)``.
        accept_and_conform: ``P(accept and q in T)``.
        probability_retest: ``P(y1 in A_out) - P(y1 in A_in)``.
        expected_readings: ``1 + probability_retest``.
        accept_at_first: ``P(y1 in A_in)``.
        accept_after_retest: ``P(retest and ybar in A)``.

    References:
        [EQ-MEAS-CONF-090], [EQ-MEAS-CONF-091].

    """

    consumer_risk: float
    producer_risk: float
    probability_accept: float
    probability_conform: float
    accept_and_conform: float
    probability_retest: float
    expected_readings: float
    accept_at_first: float
    accept_after_retest: float


@_equation("EQ-MEAS-CONF-090")
def _half(m: Matrix) -> Matrix:
    """Return half of a two by two matrix.

    Args:
        m: A matrix.

    Returns:
        ``m / 2``.

    References:
        [EQ-MEAS-CONF-090]. No mathematical equation is evaluated.

    """
    return (
        (0.5 * m[0][0], 0.5 * m[0][1]),
        (0.5 * m[1][0], 0.5 * m[1][1]),
    )


@_equation("EQ-MEAS-CONF-091")
def _over_region(
    region: Region,
    mean: Point,
    cov: Matrix,
    h: Callable[[float, float], tuple[float, float]],
    scale: float,
    order: int,
    refine: int,
) -> tuple[float, float]:
    """Integrate a pair of functions against a normal density over a region.

    Args:
        region: Convex region.
        mean: Mean of the normal density.
        cov: Its covariance.
        h: Function of the point returning two numbers.
        scale: Smallest length on which ``h`` varies.
        order: Gauss-Legendre nodes per panel.
        refine: Multiplier of the number of panels.

    Returns:
        ``(int_R f h_1, int_R f h_2)``.

    References:
        [EQ-MEAS-CONF-091].

    """
    sx = math.sqrt(cov[0][0])
    beta = cov[0][1] / cov[0][0]
    cs = math.sqrt(cov[1][1] - cov[0][1] ** 2 / cov[0][0])
    lo, hi = mean[0] - _TRUNCATION * sx, mean[0] + _TRUNCATION * sx
    first: list[float] = []
    second: list[float] = []
    for piece in region.pieces(lo, hi):
        t0, t1, g = piece[0], piece[1], piece[2]
        dxdt, dydt = piece[3], piece[4]

        def outer(
            t: float, g: Callable[..., tuple[float, ...]] = g
        ) -> tuple[float, float]:
            """Return the outer density times the inner integrals.

            References:
                [EQ-MEAS-CONF-091].

            """
            x, w, ylo, yhi = g(t)
            cm = mean[1] + beta * (x - mean[0])
            a, c = max(ylo, cm - _TRUNCATION * cs), min(yhi, cm + _TRUNCATION * cs)
            if c <= a:
                return (0.0, 0.0)
            z0 = (x - mean[0]) / sx
            lead = w * math.exp(-0.5 * z0 * z0) / (_SQRT_2PI * sx)
            panels = min(
                _MAX_PANELS * refine,
                max(1, math.ceil(refine * (c - a) / (_WIDTH * min(cs, scale)))),
            )

            def inner(y: float) -> tuple[float, float]:
                """Return the conditional density times ``h``.

                References:
                    [EQ-MEAS-CONF-091].

                """
                z = (y - cm) / cs
                d = math.exp(-0.5 * z * z) / (_SQRT_2PI * cs)
                u, v = h(x, y)
                return (d * u, d * v)

            r0, r1 = _composite_pair(inner, a, c, order, panels)
            return (lead * r0, lead * r1)

        step = min(
            _WIDTH * sx / dxdt,
            _WIDTH * scale / dxdt,
            _WIDTH * cs / max(dydt + abs(beta) * dxdt, 1e-12),
        )
        panels = min(_MAX_PANELS * refine, max(1, math.ceil(refine * (t1 - t0) / step)))
        r0, r1 = _composite_pair(outer, t0, t1, order, panels)
        first.append(r0)
        second.append(r1)
    return (
        min(1.0, max(0.0, math.fsum(first))),
        min(1.0, max(0.0, math.fsum(second))),
    )


@_source("REF-DAVIS-RABINOWITZ-1984", where="Section 2.7", relation="background")
def _composite_pair(
    f: Callable[[float], tuple[float, float]],
    a: float,
    b: float,
    order: int,
    panels: int,
) -> tuple[float, float]:
    """Integrate a pair-valued function over ``[a, b]`` by Gauss-Legendre panels.

    Args:
        f: Integrand returning two numbers.
        a: Lower end.
        b: Upper end.
        order: Nodes per panel.
        panels: Number of equal panels.

    Returns:
        The two integrals (zeros when ``b <= a``).

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7]. No mathematical equation of
        the registry is evaluated.

    """
    if b <= a:
        return (0.0, 0.0)
    nodes, weights = _rule_nodes(order)
    h = (b - a) / panels
    half = 0.5 * h
    first: list[float] = []
    second: list[float] = []
    for k in range(panels):
        mid = a + (k + 0.5) * h
        for x, w in zip(nodes, weights, strict=True):
            u, v = f(mid + half * x)
            first.append(w * u)
            second.append(w * v)
    return (half * math.fsum(first), half * math.fsum(second))


@_equation("EQ-MEAS-CONF-090")
def _scaled(region: Region, factor: float, about: Point | None) -> Region:
    """Return a region shrunk or stretched about a point.

    Args:
        region: A polygon or an ellipse.
        factor: Positive factor; one returns the region itself.
        about: Fixed point or ``None`` for the default reference point.

    Returns:
        The scaled region.

    References:
        [EQ-MEAS-CONF-090]. No mathematical equation is evaluated.

    """
    if factor == 1.0:
        return region
    return region.scaled(factor, about)


@_equation("EQ-MEAS-CONF-090")
@_equation("EQ-MEAS-CONF-091")
@_scientific_method(
    "uncertis.region_retest_risks", operation="engineering.risk.retest_rule_risks"
)
def region_retest_risks(
    tolerance: Region,
    acceptance: Region,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    error_covariance: Sequence[Sequence[float]],
    *,
    inner_scale: float = 1.0,
    outer_scale: float = 1.0,
    about: Sequence[float] | None = None,
    order: int = 12,
    refine: int = 1,
) -> RegionRetestRisks:
    """Return the global risks and readings of a retest rule for a region.

    The doubt zone is the part of ``A_out`` outside ``A_in``, the copies of the
    acceptance region scaled by ``outer_scale >= 1`` and ``inner_scale <= 1``
    about ``about``. With ``S1 = Sq + Se`` and ``Sb = Sq + Se / 2``,
    ``P(y1 in A_in)``, ``P(y1 in A_out)`` and ``P(accept and conform)`` are
    sums of region probabilities and of the nested integrals
    ``int_(ybar in A) f_(Sb)(ybar) g(ybar) [1, c(ybar)] d ybar``, where
    ``g(ybar) = P(N(ybar, Se / 2) in A_out) - P(N(ybar, Se / 2) in A_in)`` and
    ``c`` is the specific conformance probability of the mean reading with the
    error covariance ``Se / 2`` [EQ-MEAS-CONF-090], [EQ-MEAS-CONF-091].

    Args:
        tolerance: Tolerance region ``T``.
        acceptance: Acceptance region ``A``.
        prior_mean: Mean of the true values.
        prior_covariance: Covariance of the true values.
        error_covariance: Covariance of one reading error.
        inner_scale: Scale of ``A_in``, in ``(0, 1]``.
        outer_scale: Scale of ``A_out``, at least one.
        about: Fixed point of the scaling (default: the reference point of
            the acceptance region).
        order: Gauss-Legendre nodes per panel.
        refine: Multiplier of the number of panels (a convergence check).

    Returns:
        The risks, the retest probability and the expected readings.

    Raises:
        ValueError: If an input is invalid or the scales are out of range.

    References:
        [EQ-MEAS-CONF-090], [EQ-MEAS-CONF-091].

    """
    if not 0.0 < inner_scale <= 1.0 or not outer_scale >= 1.0:
        raise ValueError("need 0 < inner_scale <= 1 <= outer_scale")
    if order < 2 or refine < 1:
        raise ValueError("order must be at least 2 and refine at least 1")
    mu = _pair(prior_mean, "prior_mean")
    sq = _matrix(prior_covariance, "prior_covariance")
    se = _matrix(error_covariance, "error_covariance")
    pivot = acceptance.reference_point() if about is None else _pair(about, "about")
    a_in = _scaled(acceptance, inner_scale, pivot)
    a_out = _scaled(acceptance, outer_scale, pivot)
    s1 = (
        (sq[0][0] + se[0][0], sq[0][1] + se[0][1]),
        (sq[1][0] + se[1][0], sq[1][1] + se[1][1]),
    )
    se2 = _half(se)
    sb = (
        (sq[0][0] + se2[0][0], sq[0][1] + se2[0][1]),
        (sq[1][0] + se2[1][0], sq[1][1] + se2[1][1]),
    )
    p_in = _mass(a_in, mu, s1, order, refine)
    p_out = _mass(a_out, mu, s1, order, refine)
    p_conf = _mass(tolerance, mu, sq, order, refine)
    s2, k2, b2 = _posterior(mu, sq, se2)
    kmax = max(abs(k2[i][j]) for i in range(2) for j in range(2))
    scale = min(
        math.sqrt(min(se2[0][0], se2[1][1])),
        math.sqrt(min(s2[0][0], s2[1][1])) / max(kmax, 1e-300),
    )

    def h(x: float, y: float) -> tuple[float, float]:
        """Return ``g`` and ``g c`` at a mean reading.

        References:
            [EQ-MEAS-CONF-091].

        """
        g = _mass(a_out, (x, y), se2, order, 1) - _mass(a_in, (x, y), se2, order, 1)
        g = max(g, 0.0)
        m = (
            k2[0][0] * x + k2[0][1] * y + b2[0],
            k2[1][0] * x + k2[1][1] * y + b2[1],
        )
        return (g, g * _mass(tolerance, m, s2, order, 1))

    if outer_scale == 1.0 and inner_scale == 1.0:
        later, later_conf = 0.0, 0.0
        first_conf = _joint(a_in, tolerance, mu, sq, se, order, refine)
    else:
        later, later_conf = _over_region(acceptance, mu, sb, h, scale, order, refine)
        first_conf = _joint(a_in, tolerance, mu, sq, se, order, refine)
    accept = p_in + later
    both = first_conf + later_conf
    return RegionRetestRisks(
        accept - both,
        p_conf - both,
        accept,
        p_conf,
        both,
        p_out - p_in,
        1.0 + p_out - p_in,
        p_in,
        later,
    )


@dataclass(frozen=True)
class SimulatedRegionRetest:
    """Seeded simulation of the retest rule for a region.

    Args:
        consumer_risk: Estimate of ``P(accept and not conform)``.
        consumer_se: Its standard error.
        producer_risk: Estimate of ``P(reject and conform)``.
        producer_se: Its standard error.
        probability_accept: Estimate of ``P(accept)``.
        accept_se: Its standard error.
        expected_readings: Mean number of readings.
        readings_se: Its standard error.
        n: Number of simulated items.

    References:
        [EQ-MEAS-CONF-090].

    """

    consumer_risk: float
    consumer_se: float
    producer_risk: float
    producer_se: float
    probability_accept: float
    accept_se: float
    expected_readings: float
    readings_se: float
    n: int


@_equation("EQ-MEAS-CONF-090")
def _draw_pair(rng: random.Random, mean: Point, cov: Matrix) -> Point:
    """Draw one bivariate normal vector.

    Args:
        rng: Random generator.
        mean: Mean.
        cov: Covariance.

    Returns:
        The draw.

    References:
        [EQ-MEAS-CONF-090]. No mathematical equation is evaluated.

    """
    l11 = math.sqrt(cov[0][0])
    l21 = cov[0][1] / l11
    l22 = math.sqrt(cov[1][1] - l21 * l21)
    z1, z2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
    return (mean[0] + l11 * z1, mean[1] + l21 * z1 + l22 * z2)


@_equation("EQ-MEAS-CONF-090")
def _mean_se(total: float, total_sq: float, n: int) -> tuple[float, float]:
    """Return a mean and its standard error from two sums.

    Args:
        total: Sum of the values.
        total_sq: Sum of squares.
        n: Number of values, at least 2.

    Returns:
        The mean and the standard error of the mean.

    References:
        [EQ-MEAS-CONF-090]. No mathematical equation is evaluated.

    """
    mean = total / n
    var = max(total_sq / n - mean * mean, 0.0) * n / (n - 1)
    return mean, math.sqrt(var / n)


@_equation("EQ-MEAS-CONF-090")
@_scientific_method(
    "uncertis.simulate_region_retest",
    operation="engineering.risk.retest_rule_simulation",
)
def simulate_region_retest(
    tolerance: Region,
    acceptance: Region,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    error_covariance: Sequence[Sequence[float]],
    n: int,
    seed: int,
    *,
    inner_scale: float = 1.0,
    outer_scale: float = 1.0,
    about: Sequence[float] | None = None,
) -> SimulatedRegionRetest:
    """Simulate the retest rule of :func:`region_retest_risks`.

    Each item draws ``q``, a first reading and, if it falls in the doubt zone,
    a second reading, and applies the rule [EQ-MEAS-CONF-090].

    Args:
        tolerance: Tolerance region.
        acceptance: Acceptance region.
        prior_mean: Mean of the true values.
        prior_covariance: Covariance of the true values.
        error_covariance: Covariance of one reading error.
        n: Number of items, at least 2.
        seed: Seed of the generator.
        inner_scale: Scale of the inner region.
        outer_scale: Scale of the outer region.
        about: Fixed point of the scaling.

    Returns:
        The estimates with their standard errors.

    Raises:
        ValueError: If ``n`` is below 2 or a scale is out of range.

    References:
        [EQ-MEAS-CONF-090].

    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if not 0.0 < inner_scale <= 1.0 or not outer_scale >= 1.0:
        raise ValueError("need 0 < inner_scale <= 1 <= outer_scale")
    mu = _pair(prior_mean, "prior_mean")
    sq = _matrix(prior_covariance, "prior_covariance")
    se = _matrix(error_covariance, "error_covariance")
    pivot = acceptance.reference_point() if about is None else _pair(about, "about")
    a_in = _scaled(acceptance, inner_scale, pivot)
    a_out = _scaled(acceptance, outer_scale, pivot)
    rng = seeded_generator(seed)
    zero = (0.0, 0.0)
    sums = [0.0] * 4
    squares = [0.0] * 4
    for _ in range(n):
        q = _draw_pair(rng, mu, sq)
        e1 = _draw_pair(rng, zero, se)
        y1 = (q[0] + e1[0], q[1] + e1[1])
        readings = 1
        if a_in.contains(*y1):
            accept = True
        elif not a_out.contains(*y1):
            accept = False
        else:
            e2 = _draw_pair(rng, zero, se)
            readings = 2
            accept = acceptance.contains(
                0.5 * (y1[0] + q[0] + e2[0]), 0.5 * (y1[1] + q[1] + e2[1])
            )
        conform = tolerance.contains(*q)
        values = (
            1.0 if accept and not conform else 0.0,
            1.0 if not accept and conform else 0.0,
            1.0 if accept else 0.0,
            float(readings),
        )
        for i, v in enumerate(values):
            sums[i] += v
            squares[i] += v * v
    stats = [_mean_se(s, q2, n) for s, q2 in zip(sums, squares, strict=True)]
    return SimulatedRegionRetest(
        stats[0][0],
        stats[0][1],
        stats[1][0],
        stats[1][1],
        stats[2][0],
        stats[2][1],
        stats[3][0],
        stats[3][1],
        n,
    )


# ----------------------------------------- stopping with a heavy-tailed error


@dataclass(frozen=True)
class ReadingErrorLaw:
    """A symmetric reading-error law with a stated standard deviation.

    Build one with :func:`normal_reading_error`,
    :func:`student_t_reading_error` or :func:`laplace_reading_error`.

    Args:
        kind: ``"normal"``, ``"student_t"`` or ``"laplace"``.
        sd: Positive standard deviation.
        dof: Degrees of freedom above 2 for ``"student_t"``.

    Raises:
        ValueError: If a field is out of range for its kind.

    References:
        [EQ-MEAS-CONF-092], [REF-JKB-1995, Chapter 28].

    """

    kind: str
    sd: float
    dof: float | None = None

    @_equation("EQ-MEAS-CONF-092")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is out of range.

        References:
            [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

        """
        if self.kind not in ("normal", "student_t", "laplace"):
            raise ValueError("kind must be normal, student_t or laplace")
        if not require_finite_real(self.sd, name="sd") > 0.0:
            raise ValueError("sd must be positive")
        if self.kind == "student_t" and (
            self.dof is None or not require_finite_real(self.dof, name="dof") > 2.0
        ):
            raise ValueError("student_t needs dof above 2")

    @_equation("EQ-MEAS-CONF-092")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def pdf(self, x: float) -> float:
        """Return the density of the error.

        Args:
            x: Evaluation point.

        Returns:
            The density at ``x``.

        References:
            [EQ-MEAS-CONF-092], [REF-JKB-1995, Chapter 28].

        """
        if self.kind == "normal":
            z = x / self.sd
            return math.exp(-0.5 * z * z) / (_SQRT_2PI * self.sd)
        if self.kind == "laplace":
            b = self.sd / math.sqrt(2.0)
            return math.exp(-abs(x) / b) / (2.0 * b)
        nu = float(self.dof or 0.0)
        s = self.sd * math.sqrt((nu - 2.0) / nu)
        log_c = (
            math.lgamma(0.5 * (nu + 1.0))
            - math.lgamma(0.5 * nu)
            - 0.5 * math.log(nu * math.pi)
            - math.log(s)
        )
        z = x / s
        return math.exp(log_c - 0.5 * (nu + 1.0) * math.log1p(z * z / nu))

    @_equation("EQ-MEAS-CONF-092")
    def draw(self, rng: random.Random) -> float:
        """Draw one error.

        Args:
            rng: Random generator.

        Returns:
            A draw from the law.

        References:
            [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

        """
        if self.kind == "normal":
            return rng.gauss(0.0, self.sd)
        if self.kind == "laplace":
            b = self.sd / math.sqrt(2.0)
            return b * rng.expovariate(1.0) * (1.0 if rng.random() < 0.5 else -1.0)
        nu = float(self.dof or 0.0)
        s = self.sd * math.sqrt((nu - 2.0) / nu)
        return s * rng.gauss(0.0, 1.0) / math.sqrt(rng.gammavariate(0.5 * nu, 2.0) / nu)


@_equation("EQ-MEAS-CONF-092")
def normal_reading_error(sd: float) -> ReadingErrorLaw:
    """Return the normal error law with standard deviation ``sd``.

    Args:
        sd: Positive standard deviation.

    Returns:
        The law.

    References:
        [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

    """
    return ReadingErrorLaw("normal", sd)


@_equation("EQ-MEAS-CONF-092")
def student_t_reading_error(sd: float, dof: float) -> ReadingErrorLaw:
    """Return the Student-t error law with standard deviation ``sd``.

    Args:
        sd: Positive standard deviation.
        dof: Degrees of freedom above 2.

    Returns:
        The law with scale ``sd sqrt((dof - 2) / dof)``.

    References:
        [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

    """
    return ReadingErrorLaw("student_t", sd, dof)


@_equation("EQ-MEAS-CONF-092")
def laplace_reading_error(sd: float) -> ReadingErrorLaw:
    """Return the Laplace error law with standard deviation ``sd``.

    Args:
        sd: Positive standard deviation; the scale is ``sd / sqrt(2)``.

    Returns:
        The law.

    References:
        [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

    """
    return ReadingErrorLaw("laplace", sd)


@dataclass(frozen=True)
class StoppingOutcome:
    """Results of the stopping rule under the prior.

    Args:
        probability_accept: ``P(accept)``.
        probability_reject: ``P(reject)``.
        expected_readings: Expected number of readings.
        readings_distribution: ``P(N = k)`` for ``k = 1..K``.
        consumer_risk: ``P(accept and not conform)``.
        producer_risk: ``P(reject and conform)``.
        probability_conform: Prior probability that the item conforms.
        total_probability: ``P(accept) + P(reject)`` (one up to the
            quadrature error).

    References:
        [EQ-MEAS-CONF-092].

    """

    probability_accept: float
    probability_reject: float
    expected_readings: float
    readings_distribution: tuple[float, ...]
    consumer_risk: float
    producer_risk: float
    probability_conform: float
    total_probability: float


@dataclass(frozen=True)
class StoppingAtTrueValue:
    """Operating characteristic of the stopping rule at a true value.

    Args:
        true_value: The true value ``q``.
        probability_accept: ``P(accept | q)``.
        expected_readings: ``E[N | q]``.
        total_probability: ``P(accept | q) + P(reject | q)``.

    References:
        [EQ-MEAS-CONF-093].

    """

    true_value: float
    probability_accept: float
    expected_readings: float
    total_probability: float


@dataclass(frozen=True)
class _Rule:
    """Validated parameters of the stopping rule.

    References:
        [EQ-MEAS-CONF-092].

    """

    m0: float
    s0: float
    error: ReadingErrorLaw
    lower: float
    upper: float
    accept_bound: float
    reject_bound: float
    max_readings: int
    final_cut: float
    panels: int
    nodes: int
    grid_order: int


@_equation("EQ-MEAS-CONF-092")
def _check_rule(
    prior_mean: float,
    prior_sd: float,
    error: ReadingErrorLaw,
    lower: float,
    upper: float,
    accept_bound: float,
    reject_bound: float,
    max_readings: int,
    final_cut: float,
    reading_panels: int,
    reading_order: int,
    grid_order: int,
) -> _Rule:
    """Validate the arguments of the stopping rule.

    Args:
        prior_mean: ``m0``.
        prior_sd: ``s0``.
        error: Error law.
        lower: Lower tolerance limit.
        upper: Upper tolerance limit.
        accept_bound: Accept when ``p >= accept_bound``.
        reject_bound: Reject when ``p <= reject_bound``.
        max_readings: Largest number of readings.
        final_cut: Accept at the last reading when ``p >= final_cut``.
        reading_panels: Panels of the angle rule for a reading.
        reading_order: Nodes per panel.
        grid_order: Nodes per panel of the grid of ``q``.

    Returns:
        The validated rule.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

    """
    m0 = float(require_finite_real(prior_mean, name="prior_mean"))
    s0 = float(require_finite_real(prior_sd, name="prior_sd"))
    lo = float(require_finite_real(lower, name="lower"))
    hi = float(require_finite_real(upper, name="upper"))
    if s0 <= 0.0 or not lo < hi:
        raise ValueError("need prior_sd > 0 and lower < upper")
    if not 0.0 <= reject_bound < accept_bound <= 1.0:
        raise ValueError("need 0 <= reject_bound < accept_bound <= 1")
    if not 0.0 <= final_cut <= 1.0:
        raise ValueError("final_cut must be in [0, 1]")
    if not 1 <= max_readings <= _MAX_READINGS:
        raise ValueError(f"max_readings must be between 1 and {_MAX_READINGS}")
    if reading_panels < 1 or reading_order < 2 or grid_order < 2:
        raise ValueError("panels must be at least 1 and orders at least 2")
    return _Rule(
        m0,
        s0,
        error,
        lo,
        hi,
        accept_bound,
        reject_bound,
        max_readings,
        final_cut,
        reading_panels,
        reading_order,
        grid_order,
    )


@_equation("EQ-MEAS-CONF-092")
def _grid(rule: _Rule, refine: int = 1) -> tuple[list[float], list[float], int, int]:
    """Return the nodes and prior weights of the grid of the true value.

    Args:
        rule: The rule.
        refine: Multiplier of the number of panels.

    Returns:
        ``(nodes, prior weights, first conforming index, end index)``; the
        panels are cut at the tolerance limits so that the conforming nodes
        are a contiguous block.

    References:
        [EQ-MEAS-CONF-092].

    """
    a = rule.m0 - 7.0 * rule.s0
    b = rule.m0 + 7.0 * rule.s0
    cuts = sorted({a, b, *(x for x in (rule.lower, rule.upper) if a < x < b)})
    unit = 0.5 * min(rule.s0, rule.error.sd) / refine
    xs, ws = _rule_nodes(rule.grid_order)
    nodes: list[float] = []
    weights: list[float] = []
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        panels = max(1, min(_MAX_PANELS, math.ceil((right - left) / unit)))
        h = (right - left) / panels
        for k in range(panels):
            mid = left + (k + 0.5) * h
            for x, w in zip(xs, ws, strict=True):
                nodes.append(mid + 0.5 * h * x)
                weights.append(0.5 * h * w)
    prior = [
        w * math.exp(-0.5 * ((q - rule.m0) / rule.s0) ** 2) / (_SQRT_2PI * rule.s0)
        for q, w in zip(nodes, weights, strict=True)
    ]
    first = next((i for i, q in enumerate(nodes) if q >= rule.lower), len(nodes))
    end = next((i for i, q in enumerate(nodes) if q > rule.upper), len(nodes))
    return nodes, prior, first, end


@cache
@_source("REF-DAVIS-RABINOWITZ-1984", where="Section 2.7", relation="background")
def _rule_nodes(order: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the cached Gauss-Legendre rule.

    Args:
        order: Number of nodes.

    Returns:
        Nodes and weights on ``[-1, 1]``.

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7]. No mathematical equation of
        the registry is evaluated.

    """
    return _legendre_rule(order)


@_equation("EQ-MEAS-CONF-092")
def _angle_nodes(
    center: float, scale: float, panels: int, order: int
) -> tuple[list[float], list[float]]:
    """Return the nodes and weights of ``int g(y) dy`` in the angle.

    Args:
        center: Centre ``c`` of the substitution.
        scale: Scale ``s``.
        panels: Panels over ``(-pi / 2, pi / 2)``.
        order: Nodes per panel.

    Returns:
        Nodes ``y = c + s tan(theta)`` and weights ``s sec^2(theta) w``.

    References:
        [EQ-MEAS-CONF-092].

    """
    xs, ws = _rule_nodes(order)
    h = math.pi / panels
    ys: list[float] = []
    wy: list[float] = []
    for k in range(panels):
        mid = -0.5 * math.pi + (k + 0.5) * h
        for x, w in zip(xs, ws, strict=True):
            theta = mid + 0.5 * h * x
            t = math.tan(theta)
            ys.append(center + scale * t)
            wy.append(0.5 * h * w * scale * (1.0 + t * t))
    return ys, wy


@_equation("EQ-MEAS-CONF-092")
@_equation("EQ-MEAS-CONF-093")
def _run(
    rule: _Rule,
    grid: tuple[list[float], list[float], int, int],
    ys: list[float],
    wy: list[float],
    known_q: float | None,
) -> tuple[float, float, list[float], float, float]:
    """Run the recursion over the readings.

    Args:
        rule: The rule.
        grid: Nodes, prior weights and the conforming block of the grid.
        ys: Nodes of a reading.
        wy: Quadrature weights of a reading.
        known_q: The true value, or ``None`` to use the predictive density.

    Returns:
        ``(P(accept), P(reject), P(N = k), consumer, producer)`` where the
        risks are zero when ``known_q`` is given.

    References:
        [EQ-MEAS-CONF-092], [EQ-MEAS-CONF-093].

    """
    q, prior, g0, g1 = grid
    law = rule.error
    lik = [[law.pdf(y - qg) for qg in q] for y in ys]
    fixed = (
        None
        if known_q is None
        else [w * law.pdf(y - known_q) for y, w in zip(ys, wy, strict=True)]
    )
    out_n = [0.0] * rule.max_readings
    acc = [0.0, 0.0, 0.0, 0.0]  # accept, reject, consumer, producer
    total0 = math.fsum(prior)
    start = [p / total0 for p in prior]

    def step(w: list[float], k: int, mass: float) -> None:
        """Take reading ``k`` from the state ``w`` with path probability ``mass``.

        References:
            [EQ-MEAS-CONF-092].

        """
        last = k == rule.max_readings
        for j, row in enumerate(lik):
            if last:
                tot = sum(map(mul, w, row))
                con = sum(map(mul, w[g0:g1], row[g0:g1]))
                new: list[float] | None = None
            else:
                new = [a * b for a, b in zip(w, row, strict=True)]
                tot = sum(new)
                con = sum(new[g0:g1])
            if tot <= 0.0:
                continue
            p = min(1.0, con / tot)
            dens = wy[j] * tot if fixed is None else fixed[j]
            path = mass * dens
            if path == 0.0:
                continue
            if p >= rule.accept_bound or (last and p >= rule.final_cut):
                acc[0] += path
                acc[2] += path * (1.0 - p)
                out_n[k - 1] += path
            elif p <= rule.reject_bound or last:
                acc[1] += path
                acc[3] += path * p
                out_n[k - 1] += path
            else:
                assert new is not None
                step([v / tot for v in new], k + 1, path)

    step(start, 1, 1.0)
    return acc[0], acc[1], out_n, acc[2], acc[3]


@_equation("EQ-MEAS-CONF-092")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5",
    review="pending",
    relation="background",
    note=(
        "Sections 9.3 and 9.5 concern a binary decision on a measured"
        " item; a matching repeated-readings stopping rule was not located."
    ),
)
@_scientific_method(
    "uncertis.stopping_rule_risks", operation="engineering.risk.retest_stopping_rule"
)
def stopping_rule_risks(
    prior_mean: float,
    prior_sd: float,
    error: ReadingErrorLaw,
    lower: float,
    upper: float,
    *,
    accept_bound: float,
    reject_bound: float,
    max_readings: int,
    final_cut: float = 0.5,
    reading_panels: int = 6,
    reading_order: int = 6,
    grid_order: int = 5,
    grid_refine: int = 1,
) -> StoppingOutcome:
    """Return the risks and readings of the posterior-probability stopping rule.

    After reading ``k`` the posterior probability of conformity ``p_k`` is
    computed from the posterior on a grid of ``q``. The rule accepts at
    ``p_k >= accept_bound``, rejects at ``p_k <= reject_bound``, otherwise
    reads again, and at ``max_readings`` accepts if ``p >= final_cut``. The
    next reading is integrated against the posterior predictive density by a
    Gauss-Legendre rule in the angle ``y = m0 + s tan(theta)`` with
    ``s = sqrt(s0^2 + sd^2)``, and the grid is cut at the tolerance limits
    [EQ-MEAS-CONF-092]. The work grows like
    ``(reading_panels * reading_order)^max_readings``.

    Args:
        prior_mean: Mean ``m0`` of the true value.
        prior_sd: Standard deviation ``s0`` of the true value.
        error: Reading-error law.
        lower: Lower tolerance limit ``L``.
        upper: Upper tolerance limit ``U``.
        accept_bound: Upper bound ``a`` on the posterior probability.
        reject_bound: Lower bound ``r``, below ``accept_bound``.
        max_readings: Largest number of readings, 1 to 5.
        final_cut: Cut at the last reading.
        reading_panels: Panels of the angle rule.
        reading_order: Nodes per panel.
        grid_order: Nodes per panel of the grid of ``q``.
        grid_refine: Multiplier of the number of grid panels (a check).

    Returns:
        The probabilities, the distribution of the count and the risks.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-CONF-092], [REF-JCGM-106-2012, Section 9.5].

    """
    rule = _check_rule(
        prior_mean,
        prior_sd,
        error,
        lower,
        upper,
        accept_bound,
        reject_bound,
        max_readings,
        final_cut,
        reading_panels,
        reading_order,
        grid_order,
    )
    grid = _grid(rule, grid_refine)
    scale = math.hypot(rule.s0, error.sd)
    ys, wy = _angle_nodes(rule.m0, scale, rule.panels, rule.nodes)
    acc, rej, dist, cons, prod = _run(rule, grid, ys, wy, None)
    p_conf = sum(grid[1][grid[2] : grid[3]]) / sum(grid[1])
    return StoppingOutcome(
        acc,
        rej,
        sum((k + 1) * v for k, v in enumerate(dist)),
        tuple(dist),
        cons,
        prod,
        p_conf,
        acc + rej,
    )


@_equation("EQ-MEAS-CONF-093")
@_scientific_method(
    "uncertis.stopping_operating_characteristic",
    operation="engineering.risk.retest_stopping_rule",
)
def stopping_operating_characteristic(
    true_value: float,
    prior_mean: float,
    prior_sd: float,
    error: ReadingErrorLaw,
    lower: float,
    upper: float,
    *,
    accept_bound: float,
    reject_bound: float,
    max_readings: int,
    final_cut: float = 0.5,
    reading_panels: int = 6,
    reading_order: int = 6,
    grid_order: int = 5,
    grid_refine: int = 1,
) -> StoppingAtTrueValue:
    """Return ``P(accept | q)`` and ``E[N | q]`` of the stopping rule.

    The decisions are those of :func:`stopping_rule_risks` (the prior only
    enters the posterior); the readings are independent draws of ``q + e``,
    integrated with the nodes ``y = q + sd tan(theta)`` [EQ-MEAS-CONF-093].

    Args:
        true_value: The true value ``q``.
        prior_mean: Mean ``m0`` of the prior.
        prior_sd: Standard deviation ``s0`` of the prior.
        error: Reading-error law.
        lower: Lower tolerance limit.
        upper: Upper tolerance limit.
        accept_bound: Upper bound on the posterior probability.
        reject_bound: Lower bound.
        max_readings: Largest number of readings, 1 to 5.
        final_cut: Cut at the last reading.
        reading_panels: Panels of the angle rule.
        reading_order: Nodes per panel.
        grid_order: Nodes per panel of the grid of ``q``.
        grid_refine: Multiplier of the number of grid panels.

    Returns:
        The acceptance probability, the expected count and their check sum.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-CONF-093].

    """
    rule = _check_rule(
        prior_mean,
        prior_sd,
        error,
        lower,
        upper,
        accept_bound,
        reject_bound,
        max_readings,
        final_cut,
        reading_panels,
        reading_order,
        grid_order,
    )
    q = float(require_finite_real(true_value, name="true_value"))
    grid = _grid(rule, grid_refine)
    ys, wy = _angle_nodes(q, error.sd, rule.panels, rule.nodes)
    acc, rej, dist, _, _ = _run(rule, grid, ys, wy, q)
    return StoppingAtTrueValue(
        q, acc, sum((k + 1) * v for k, v in enumerate(dist)), acc + rej
    )


@dataclass(frozen=True)
class SimulatedStopping:
    """Seeded simulation of the stopping rule under the prior.

    Args:
        probability_accept: Estimate of ``P(accept)``.
        accept_se: Its standard error.
        consumer_risk: Estimate of ``P(accept and not conform)``.
        consumer_se: Its standard error.
        producer_risk: Estimate of ``P(reject and conform)``.
        producer_se: Its standard error.
        expected_readings: Mean number of readings.
        readings_se: Its standard error.
        n: Number of simulated items.

    References:
        [EQ-MEAS-CONF-092].

    """

    probability_accept: float
    accept_se: float
    consumer_risk: float
    consumer_se: float
    producer_risk: float
    producer_se: float
    expected_readings: float
    readings_se: float
    n: int


@_equation("EQ-MEAS-CONF-092")
@_equation("EQ-MEAS-CONF-093")
def simulate_stopping_rule(
    prior_mean: float,
    prior_sd: float,
    error: ReadingErrorLaw,
    lower: float,
    upper: float,
    n: int,
    seed: int,
    *,
    accept_bound: float,
    reject_bound: float,
    max_readings: int,
    final_cut: float = 0.5,
    grid_order: int = 5,
    grid_refine: int = 2,
    true_value: float | None = None,
) -> SimulatedStopping:
    """Simulate the stopping rule of :func:`stopping_rule_risks`.

    Each item draws ``q`` from the prior (or uses ``true_value``) and
    readings ``q + e``, and applies the rule with the posterior probability
    computed on a grid twice as fine as the default [EQ-MEAS-CONF-092],
    [EQ-MEAS-CONF-093].

    Args:
        prior_mean: Mean of the true value.
        prior_sd: Standard deviation of the true value.
        error: Reading-error law.
        lower: Lower tolerance limit.
        upper: Upper tolerance limit.
        n: Number of items, at least 2.
        seed: Seed of the generator.
        accept_bound: Upper bound on the posterior probability.
        reject_bound: Lower bound.
        max_readings: Largest number of readings, 1 to 5.
        final_cut: Cut at the last reading.
        grid_order: Nodes per panel of the posterior grid.
        grid_refine: Multiplier of the number of grid panels.
        true_value: Fixed true value, or ``None`` to draw it.

    Returns:
        The estimates with their standard errors.

    Raises:
        ValueError: If ``n`` is below 2 or an argument is out of range.

    References:
        [EQ-MEAS-CONF-092], [EQ-MEAS-CONF-093].

    """
    if true_value is not None:
        finite_real(true_value, "true_value")
    if n < 2:
        raise ValueError("n must be at least 2")
    rule = _check_rule(
        prior_mean,
        prior_sd,
        error,
        lower,
        upper,
        accept_bound,
        reject_bound,
        max_readings,
        final_cut,
        1,
        2,
        grid_order,
    )
    q, prior, g0, g1 = _grid(rule, grid_refine)
    rng = seeded_generator(seed)
    sums = [0.0] * 4
    squares = [0.0] * 4
    for _ in range(n):
        truth = (
            rule.m0 + rule.s0 * rng.gauss(0.0, 1.0)
            if true_value is None
            else true_value
        )
        w = list(prior)
        accept = False
        k = 0
        while True:
            k += 1
            y = truth + error.draw(rng)
            w = [a * error.pdf(y - qg) for a, qg in zip(w, q, strict=True)]
            tot = sum(w)
            p = sum(w[g0:g1]) / tot
            w = [v / tot for v in w]
            if p >= rule.accept_bound:
                accept = True
                break
            if p <= rule.reject_bound:
                break
            if k == rule.max_readings:
                accept = p >= rule.final_cut
                break
        conform = rule.lower <= truth <= rule.upper
        values = (
            1.0 if accept else 0.0,
            1.0 if accept and not conform else 0.0,
            1.0 if not accept and conform else 0.0,
            float(k),
        )
        for i, v in enumerate(values):
            sums[i] += v
            squares[i] += v * v
    stats = [_mean_se(s, q2, n) for s, q2 in zip(sums, squares, strict=True)]
    return SimulatedStopping(
        stats[0][0],
        stats[0][1],
        stats[1][0],
        stats[1][1],
        stats[2][0],
        stats[2][1],
        stats[3][0],
        stats[3][1],
        n,
    )
