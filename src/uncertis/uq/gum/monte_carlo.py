"""Monte Carlo companions of the GUM: vector outputs, regions and exact oracles.

The law of propagation of uncertainty in :mod:`uncertis.uq.gum.propagation` is a
first-order statement. This module supplies what the JCGM supplements and
NIST TN 1900 use to check it: input laws that JCGM 101 names (arcsine,
curvilinear trapezoid, a t law with a stated standard deviation), joint
sampling from a multivariate normal or multivariate t, propagation of the
sample through a model with a vector output [EQ-MEAS-GUM-007], coverage
regions that may consist of several intervals [EQ-MEAS-GUM-008], joint
coverage factors of the output [EQ-MEAS-GUM-009] and a check of the
Gaussian summary against the sample.

Three rules are built into the result of a propagation. A draw that the model
or the physical domain rejects is counted, never dropped silently. When a
t input has two degrees of freedom or fewer the variance of the input does
not exist, so the sample mean, standard deviation and covariance are withheld
and only quantile-based statements remain. A coverage region is returned with
its observed mass, not as ``mean +/- k u``.

Exact oracles for the Monte Carlo runs complete the module: the distribution
of a sum of rectangular inputs [EQ-MEAS-GUM-010], the moments of the Rice
distribution [EQ-MEAS-GUM-012], the exact coverage of a box under a bivariate
normal law and the Bonferroni bound [EQ-MEAS-GUM-009], and the endpoint
distances of the GUM-framework validation of JCGM 101 clause 8
[EQ-MEAS-GUM-015].

References:
    [REF-JCGM-101-2008], [REF-JCGM-102-2011], [REF-JCGM-GUM-5-2026],
    [REF-POSSOLO-2015].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from statistics import NormalDist
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RandomStream,
    require_finite_real,
    require_probability,
    resolve_stream,
)
from uncertis.core._checks import known_number
from uncertis.core._checks import positive_integer as _positive_integer
from uncertis.numerics import integrate
from uncertis.numerics.linalg import cholesky, cholesky_semidefinite, cholesky_solve
from uncertis.stats.distributions import StudentT
from uncertis.stats.inference.testing.rank_tests import signed_rank_distribution
from uncertis.uq.gum.budget import numerical_tolerance, sample_coverage_intervals
from uncertis.uq.gum.propagation import chi_square_radius

__all__ = [
    "ArcsineLaw",
    "CurvilinearTrapezoid",
    "DensityRegion",
    "GaussianSummaryCheck",
    "IntervalComparison",
    "JointCoverageFactors",
    "OutputSummary",
    "SampleSummary",
    "SignedRankInterval",
    "batch_standard_deviations",
    "bivariate_normal_box_factor",
    "bivariate_normal_box_probability",
    "bonferroni_box_factor",
    "compare_intervals",
    "draw_independent",
    "draw_multivariate_normal",
    "draw_multivariate_t",
    "gaussian_summary_check",
    "highest_density_region",
    "joint_coverage_factors",
    "monte_carlo_vector",
    "moments_exist",
    "propagate_samples",
    "rice_moments",
    "scaled_student_t",
    "signed_rank_interval",
    "smallest_degrees_of_freedom",
    "uniform_sum_cdf",
    "uniform_sum_quantile",
]

_NORMAL = NormalDist()
Matrix = tuple[tuple[float, ...], ...]
MIN_SAMPLE = 20


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _checked_probability(value: float, name: str = "probability") -> float:
    """Return a probability strictly between 0 and 1.

    Args:
        value: Candidate probability.
        name: Argument name for the message.

    Returns:
        ``value`` as a float.

    Raises:
        ValueError: If it is not strictly between 0 and 1.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No mathematical
        equation is evaluated.

    """
    p = require_probability(value, name=name)
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1")
    return p


# ------------------------------------------------------------------- laws


@dataclass(frozen=True, slots=True)
class ArcsineLaw:
    """U-shaped (arcsine) law on ``[center - halfwidth, center + halfwidth]``.

    Args:
        center: Midpoint of the support, also the mean.
        halfwidth: Half the width ``a > 0``; the standard deviation is
            ``a / sqrt(2)``.

    References:
        [EQ-MEAS-GUM-011], [REF-JCGM-100-2008, Section 4.3.7].

    """

    center: float
    halfwidth: float

    @_equation("EQ-MEAS-GUM-011")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If the center is not finite or the half-width is not
                positive.

        References:
            [EQ-MEAS-GUM-011]. No mathematical equation is evaluated.

        """
        require_finite_real(self.center, name="center")
        if not require_finite_real(self.halfwidth, name="halfwidth") > 0.0:
            raise ValueError("halfwidth must be positive")

    @property
    @_equation("EQ-MEAS-GUM-011")
    def variance(self) -> float:
        """Return the variance ``a^2 / 2``.

        Returns:
            The variance.

        References:
            [EQ-MEAS-GUM-011].

        """
        return 0.5 * self.halfwidth**2

    @_equation("EQ-MEAS-GUM-011")
    def quantile(self, probability: float) -> float:
        """Return the quantile ``center - a cos(pi p)``.

        Args:
            probability: Probability in ``[0, 1]``.

        Returns:
            The quantile.

        References:
            [EQ-MEAS-GUM-011].

        """
        p = require_probability(probability, name="probability")
        return self.center - self.halfwidth * math.cos(math.pi * p)

    @_equation("EQ-MEAS-GUM-011")
    @_source(
        "REF-JCGM-101-2008",
        where="Section 6.4.6",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (www.bipm.org). Earlier "
            "locator: Section 6.4."
        ),
    )
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible observations as ``center + a sin(2 pi U)``.

        Args:
            size: Number of observations.
            seed: Integer seed, stream, or ``None``.

        Returns:
            The observations.

        References:
            [EQ-MEAS-GUM-011], [REF-JCGM-101-2008, Section 6.4.6].

        """
        generator = resolve_stream(seed).generator()
        return tuple(
            self.center + self.halfwidth * math.sin(2.0 * math.pi * generator.random())
            for _ in range(_positive_integer(size, "size"))
        )


@dataclass(frozen=True, slots=True)
class CurvilinearTrapezoid:
    """Curvilinear trapezoidal law of JCGM 101 for an inexactly known width.

    A rectangle on ``[a, b]`` whose end points are themselves known only to
    within ``+/- d``: the lower end ``a_s`` is uniform on ``[a - d, a + d]``,
    the upper end is ``a + b - a_s`` and the value is uniform between them.

    Args:
        lower: ``a``.
        upper: ``b > a``.
        edge: ``d`` with ``0 <= d <= (b - a) / 2``.

    References:
        [EQ-MEAS-GUM-011], [REF-JCGM-101-2008, Section 6.4].

    """

    lower: float
    upper: float
    edge: float

    @_equation("EQ-MEAS-GUM-011")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If ``a >= b`` or ``d`` is outside ``[0, (b - a) / 2]``.

        References:
            [EQ-MEAS-GUM-011]. No mathematical equation is evaluated.

        """
        a = require_finite_real(self.lower, name="lower")
        b = require_finite_real(self.upper, name="upper")
        d = require_finite_real(self.edge, name="edge")
        if not a < b:
            raise ValueError("lower must be less than upper")
        if not 0.0 <= d <= 0.5 * (b - a):
            raise ValueError("edge must lie in [0, (upper - lower) / 2]")

    @property
    @_equation("EQ-MEAS-GUM-011")
    def center(self) -> float:
        """Return the mean ``(a + b) / 2``.

        Returns:
            The midpoint.

        References:
            [EQ-MEAS-GUM-011].

        """
        return 0.5 * (self.lower + self.upper)

    @property
    @_equation("EQ-MEAS-GUM-011")
    @_source(
        "REF-JCGM-101-2008",
        where="Section 6.4.3.3",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (www.bipm.org). Earlier "
            "locator: Section 6.4."
        ),
    )
    def variance(self) -> float:
        """Return the variance ``(b - a)^2 / 12 + d^2 / 9`` (JCGM 101 Eq. 4).

        Returns:
            The variance.

        References:
            [EQ-MEAS-GUM-011], [REF-JCGM-101-2008, Section 6.4.3.3].

        """
        return (self.upper - self.lower) ** 2 / 12.0 + self.edge**2 / 9.0

    @_equation("EQ-MEAS-GUM-011")
    def _half_mass(self, z: float) -> float:
        """Return the probability of ``[0, z]`` about the center, ``z >= 0``.

        Args:
            z: Distance from the center.

        Returns:
            ``integral_0^z f``, with ``f(z) = ln(w_hi / max(z, w_lo)) / (4 d)``
            for half-widths uniform on ``[w_lo, w_hi]``.

        References:
            [EQ-MEAS-GUM-011].

        """
        w0 = 0.5 * (self.upper - self.lower)
        d = self.edge
        if d == 0.0:
            return min(z / (2.0 * w0), 0.5)
        w_lo, w_hi = w0 - d, w0 + d
        if z >= w_hi:
            return 0.5

        def primitive(t: float) -> float:
            """Return ``t ln(w_hi) - t ln t + t``, the integral of ``ln(w_hi/t)``.

            References:
                [EQ-MEAS-GUM-011].

            """
            return 0.0 if t == 0.0 else t * math.log(w_hi) - t * math.log(t) + t

        flat = 0.0 if w_lo == 0.0 else w_lo * math.log(w_hi / w_lo)
        if z <= w_lo:
            return z * math.log(w_hi / w_lo) / (4.0 * d)
        return (flat + primitive(z) - primitive(w_lo)) / (4.0 * d)

    @_equation("EQ-MEAS-GUM-011")
    def cdf(self, x: float) -> float:
        """Return the distribution function.

        Args:
            x: Point.

        Returns:
            ``P(X <= x)``.

        References:
            [EQ-MEAS-GUM-011].

        """
        z = x - self.center
        mass = self._half_mass(abs(z))
        return 0.5 + mass if z >= 0.0 else 0.5 - mass

    @_equation("EQ-MEAS-GUM-011")
    def quantile(self, probability: float) -> float:
        """Return the quantile by bisection of :meth:`cdf`.

        Args:
            probability: Probability in ``[0, 1]``.

        Returns:
            The quantile.

        References:
            [EQ-MEAS-GUM-011].

        """
        p = require_probability(probability, name="probability")
        lo, hi = self.lower - self.edge, self.upper + self.edge
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if self.cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    @_equation("EQ-MEAS-GUM-011")
    @_source(
        "REF-JCGM-101-2008",
        where="Section 6.4.3.4",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (www.bipm.org). Earlier "
            "locator: Section 6.4."
        ),
    )
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible observations by the two-stage rule of JCGM 101.

        Args:
            size: Number of observations.
            seed: Integer seed, stream, or ``None``.

        Returns:
            The observations.

        References:
            [EQ-MEAS-GUM-011], [REF-JCGM-101-2008, Section 6.4.3.4].

        """
        generator = resolve_stream(seed).generator()
        a, b, d = self.lower, self.upper, self.edge
        out = []
        for _ in range(_positive_integer(size, "size")):
            lower_end = (a - d) + 2.0 * d * generator.random()
            upper_end = (a + b) - lower_end
            out.append(lower_end + (upper_end - lower_end) * generator.random())
        return tuple(out)


@_equation("EQ-MEAS-GUM-011")
@_source(
    "REF-POSSOLO-2015",
    where="Example E22, p. 70; Example E32, p. 87",
    review="locator_checked",
    relation="background",
    note=(
        "Explicitly uses a shifted Student-t distribution rescaled to a "
        "prescribed standard deviation. The function computes that rescaling."
    ),
)
@_scientific_method(
    "uncertis.scaled_student_t", operation="uq.input_law.t_with_standard_deviation"
)
def scaled_student_t(dof: float, mean: float, standard_deviation: float) -> StudentT:
    """Return the t law with a given mean and standard deviation.

    A scaled and shifted ``t_nu`` has standard deviation
    ``scale sqrt(nu / (nu - 2))``; this constructor sets the scale so that the
    law has the stated standard deviation, the convention of NIST TN 1900
    when the standard uncertainty of an input is given.

    Args:
        dof: Degrees of freedom, greater than 2.
        mean: Location.
        standard_deviation: Positive standard deviation.

    Returns:
        :class:`uncertis.stats.distributions.StudentT` with that mean and standard
        deviation.

    Raises:
        ValueError: If ``dof <= 2`` (no standard deviation exists) or the
            standard deviation is not positive.

    References:
        [EQ-MEAS-GUM-011], [REF-POSSOLO-2015].

    """
    nu = require_finite_real(dof, name="dof")
    sd = require_finite_real(standard_deviation, name="standard_deviation")
    if not moments_exist(nu):
        raise ValueError("a t law needs more than 2 degrees of freedom for a sd")
    if not sd > 0.0:
        raise ValueError("standard_deviation must be positive")
    return StudentT(
        nu, require_finite_real(mean, name="mean"), sd * math.sqrt((nu - 2.0) / nu)
    )


@_source(
    "REF-JCGM-101-2008",
    where="Section 6.4.9.4",
    review="equation_read",
    relation="background",
    note=(
        "The source supplies the existence condition for the assigned Student-t "
        "variance."
    ),
)
@_source(
    "REF-JCGM-102-2011",
    where="Section 5.3.2.3",
    review="equation_read",
    relation="background",
    note=(
        "The multivariate t covariance is defined only when the degrees of "
        "freedom exceed two."
    ),
)
@_scientific_method("uncertis.moments_exist", operation="uq.moments.variance_existence")
def moments_exist(dof: float) -> bool:
    """Return whether a t law with ``dof`` degrees of freedom has a variance.

    Args:
        dof: Degrees of freedom.

    Returns:
        ``dof > 2``. For integer degrees of freedom this is "three or more",
        the condition of JCGM 101 clause 6 for the use of the mean and the
        standard deviation of a propagated sample.

    References:
        [REF-JCGM-101-2008, Section 6.4], [REF-JCGM-102-2011].
        No mathematical equation is evaluated beyond the comparison.

    """
    return require_finite_real(dof, name="dof") > 2.0


@_source(
    "REF-JCGM-101-2008",
    where="Section 6.4",
    review="pending",
    relation="background",
    note=(
        "Section 6.4.9 states moment conditions for individual"
        " distributions. A minimum-over-inputs diagnostic was not located."
    ),
)
@_scientific_method(
    "uncertis.smallest_degrees_of_freedom", operation="uq.moments.degrees_of_freedom"
)
def smallest_degrees_of_freedom(laws: Sequence[object]) -> float | None:
    """Return the smallest ``nu`` among input laws that carry one.

    Args:
        laws: Input laws; a law with a numeric attribute ``nu`` (every
            :class:`uncertis.stats.distributions.StudentT`) counts.

    Returns:
        The smallest degrees of freedom, or ``None`` if no law has any.

    References:
        [REF-JCGM-101-2008, Section 6.4]. No mathematical equation is
        evaluated.

    """
    found = [
        float(nu)
        for law in laws
        if isinstance(nu := getattr(law, "nu", None), int | float)
        and not isinstance(nu, bool)
    ]
    return min(found) if found else None


# ---------------------------------------------------------------- sampling


@_equation("EQ-MEAS-GUM-007")
@_source(
    "REF-JCGM-101-2008",
    where="Section 7.3",
    review="locator_checked",
    relation="background",
    note="Directly draws independent input quantities from their assigned PDFs.",
)
def draw_independent(
    laws: Sequence[Any], size: int, seed: int | RandomStream
) -> list[tuple[float, ...]]:
    """Draw input vectors from independent laws.

    Each law is sampled from its own child stream ``("input", i)``, so the
    result is reproducible for a fixed seed.

    Args:
        laws: One law per input, each with ``sample(size, seed=...)``.
        size: Number of input vectors.
        seed: Root seed or stream.

    Returns:
        ``size`` vectors.

    Raises:
        ValueError: If no law is given or ``size`` is not positive.

    References:
        [EQ-MEAS-GUM-007], [REF-JCGM-101-2008, Section 7.3].

    """
    if len(laws) == 0:
        raise ValueError("at least one input law is required")
    m = _positive_integer(size, "size")
    stream = resolve_stream(seed)
    columns = [
        law.sample(m, seed=stream.child("input", i)) for i, law in enumerate(laws)
    ]
    return [tuple(column[t] for column in columns) for t in range(m)]


@_equation("EQ-MEAS-GUM-007")
@_source(
    "REF-JCGM-102-2011",
    where="Sections 5.3.1 and 7.3.2",
    review="locator_checked",
    relation="background",
    note=(
        "Documents normal vector input and the sampling reference; treatment of "
        "semidefinite covariance is local."
    ),
)
def draw_multivariate_normal(
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    size: int,
    seed: int | RandomStream,
) -> list[tuple[float, ...]]:
    """Draw vectors from a multivariate normal law with a PSD covariance.

    Args:
        mean: Mean vector.
        covariance: Positive-semidefinite covariance (singular is accepted).
        size: Number of vectors.
        seed: Root seed or stream.

    Returns:
        ``size`` vectors ``mean + L z``.

    Raises:
        ValueError: If the shapes disagree.

    References:
        [EQ-MEAS-GUM-007], [REF-JCGM-102-2011, Section 5.3].

    """
    mu = [require_finite_real(v, name="mean") for v in mean]
    n = len(mu)
    factor = cholesky_semidefinite(tuple(tuple(row) for row in covariance))
    if len(factor) != n:
        raise ValueError("covariance must match the mean")
    generator = resolve_stream(seed).child("normal").generator()
    out = []
    for _ in range(_positive_integer(size, "size")):
        z = [generator.gauss(0.0, 1.0) for _ in range(n)]
        out.append(
            tuple(
                mu[i] + math.fsum(factor[i][j] * z[j] for j in range(i + 1))
                for i in range(n)
            )
        )
    return out


@_equation("EQ-MEAS-GUM-007")
@_equation("EQ-MEAS-GUM-014")
@_source(
    "REF-JCGM-102-2011",
    where="Sections 5.3.2.4 and 7.3.3",
    review="equation_read",
    relation="background",
    note=(
        "A multivariate Gaussian draw is scaled using an independent "
        "chi-squared draw."
    ),
)
def draw_multivariate_t(
    location: Sequence[float],
    scale_matrix: Sequence[Sequence[float]],
    dof: float,
    size: int,
    seed: int | RandomStream,
) -> list[tuple[float, ...]]:
    """Draw vectors from a multivariate t law (JCGM 102 clause 5.3.2).

    The draw is ``location + L z / sqrt(w / nu)`` with ``z`` standard normal,
    ``w`` chi-square with ``nu`` degrees of freedom and ``L L^T`` the scale
    matrix. The covariance, when it exists (``nu > 2``), is the scale matrix
    times ``nu / (nu - 2)``.

    Args:
        location: Location vector.
        scale_matrix: Positive-semidefinite scale matrix.
        dof: Degrees of freedom ``nu > 0``.
        size: Number of vectors.
        seed: Root seed or stream.

    Returns:
        ``size`` vectors.

    Raises:
        ValueError: If the shapes disagree or ``dof`` is not positive.

    References:
        [EQ-MEAS-GUM-007], [EQ-MEAS-GUM-014], [REF-JCGM-102-2011].

    """
    mu = [require_finite_real(v, name="location") for v in location]
    n = len(mu)
    nu = require_finite_real(dof, name="dof")
    if not nu > 0.0:
        raise ValueError("dof must be positive")
    factor = cholesky_semidefinite(tuple(tuple(row) for row in scale_matrix))
    if len(factor) != n:
        raise ValueError("scale matrix must match the location")
    generator = resolve_stream(seed).child("t").generator()
    out = []
    for _ in range(_positive_integer(size, "size")):
        z = [generator.gauss(0.0, 1.0) for _ in range(n)]
        shrink = math.sqrt(generator.gammavariate(0.5 * nu, 2.0) / nu)
        out.append(
            tuple(
                mu[i] + math.fsum(factor[i][j] * z[j] for j in range(i + 1)) / shrink
                for i in range(n)
            )
        )
    return out


# ------------------------------------------------------------- propagation


@dataclass(frozen=True, slots=True)
class OutputSummary:
    """Summary of one output of a Monte Carlo propagation.

    Args:
        mean: Sample mean; ``None`` when moments are withheld.
        standard_uncertainty: Sample standard deviation (divisor ``M - 1``);
            ``None`` when moments are withheld.
        median: Sample median.
        symmetric_interval: Probabilistically symmetric coverage interval.
        shortest_interval: Shortest coverage interval.

    References:
        [EQ-MEAS-GUM-007], [REF-JCGM-101-2008, Section 7.7].

    """

    mean: float | None
    standard_uncertainty: float | None
    median: float
    symmetric_interval: tuple[float, float]
    shortest_interval: tuple[float, float]


@dataclass(frozen=True, slots=True)
class SampleSummary:
    """Result of propagating a sample of input vectors through a model.

    Args:
        outputs: One :class:`OutputSummary` per model output.
        covariance: Output covariance (divisor ``M - 1``); ``None`` when
            moments are withheld.
        correlation: Output correlation; ``None`` when moments are withheld.
        draws: Number of input vectors offered.
        retained: Number that produced an output and entered the summary.
        rejected_by_domain: Draws refused by the domain predicate (for
            example negative values of a quantity that must be positive).
        failures: Draws for which the model raised an arithmetic error or
            returned a non-finite value.
        coverage: Coverage probability of the intervals.
        moments_exist: ``False`` when the declared degrees of freedom are 2 or
            fewer, so the variance of the inputs does not exist.
        note: Reason moments are withheld, or an empty string.
        columns: The retained output values, one tuple per output.

    References:
        [EQ-MEAS-GUM-007], [REF-JCGM-101-2008, Section 7],
        [REF-JCGM-102-2011].

    """

    outputs: tuple[OutputSummary, ...]
    covariance: Matrix | None
    correlation: Matrix | None
    draws: int
    retained: int
    rejected_by_domain: int
    failures: int
    coverage: float
    moments_exist: bool
    note: str
    columns: tuple[tuple[float, ...], ...]

    @property
    @_equation("EQ-MEAS-GUM-007")
    def retained_fraction(self) -> float:
        """Return the fraction of draws that entered the summary.

        Returns:
            ``retained / draws``. A conditional distribution is not the
            unconditional one when this is below one.

        References:
            [EQ-MEAS-GUM-007].

        """
        return self.retained / self.draws


@_equation("EQ-MEAS-GUM-007")
def _as_floats(output: object) -> tuple[float, ...]:
    """Return a model output as a tuple of floats.

    Args:
        output: A number or a sequence.

    Returns:
        The output values.

    References:
        [EQ-MEAS-GUM-007]. No mathematical equation is evaluated.

    """
    if isinstance(output, Sequence) and not isinstance(output, str | bytes):
        return tuple(float(v) for v in output)
    return (float(output),)  # type: ignore[arg-type]


@_equation("EQ-MEAS-GUM-007")
def _quantile_sorted(ordered: Sequence[float], probability: float) -> float:
    """Return the linearly interpolated quantile of sorted values.

    Args:
        ordered: Sorted values.
        probability: Probability in ``[0, 1]``.

    Returns:
        ``y_(k) + (h - k) (y_(k+1) - y_(k))`` with ``h = (M - 1) p`` and
        ``k = floor(h)``.

    References:
        [EQ-MEAS-GUM-007]. The interpolation is the one most numerical
        libraries use by default; JCGM 101 clause 7.7 uses order statistics.

    """
    h = (len(ordered) - 1) * probability
    k = min(int(h), len(ordered) - 2)
    return ordered[k] + (h - k) * (ordered[k + 1] - ordered[k])


@_equation("EQ-MEAS-GUM-007")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 7.4-7.6",
    review="locator_checked",
    relation="background",
    note=(
        "Supports pointwise evaluation and scalar summary; vector covariance is "
        "handled in Supplement 2."
    ),
)
@_source(
    "REF-JCGM-102-2011",
    where="Sections 7.4.1 and 7.6",
    review="equation_read",
    relation="background",
    note=(
        "Evaluate the model on each input vector and retain covariance among "
        "output coordinates."
    ),
)
@_scientific_method(
    "uncertis.monte_carlo.propagate_samples", operation="uq.propagation.sample_summary"
)
def propagate_samples(
    model: Callable[[Sequence[float]], Any],
    points: Sequence[Sequence[float]],
    *,
    coverage: float = 0.95,
    domain: Callable[[Sequence[float]], bool] | None = None,
    moment_dof: float | None = None,
) -> SampleSummary:
    """Propagate input vectors through a model with a scalar or vector output.

    Every draw is accounted for: it is retained, rejected by ``domain``, or a
    failure of the model (an arithmetic error or a non-finite output). None is
    dropped silently. When ``moment_dof`` is 2 or less the mean, standard
    deviation and covariance are withheld and only medians and coverage
    intervals are reported, because the variance of the inputs does not
    exist and the sample values would not converge.

    Args:
        model: Function of an input vector returning a number or a sequence.
        points: Input vectors, for example from :func:`draw_independent`.
        coverage: Coverage probability of the intervals.
        domain: Predicate on the input vector; ``False`` rejects the draw.
        moment_dof: Smallest degrees of freedom among the t-distributed
            inputs, or ``None``. See :func:`smallest_degrees_of_freedom`.

    Returns:
        A :class:`SampleSummary`.

    Raises:
        ValueError: If fewer than 20 draws are retained or the model output
            changes length.

    References:
        [EQ-MEAS-GUM-007], [REF-JCGM-101-2008, Sections 7.4-7.7],
        [REF-JCGM-102-2011].

    """
    p = _checked_probability(coverage, "coverage")
    columns: list[list[float]] = []
    rejected = failures = 0
    for point in points:
        if domain is not None and not domain(point):
            rejected += 1
            continue
        try:
            values = _as_floats(model(point))
        except (ArithmeticError, ValueError):
            failures += 1
            continue
        if not all(math.isfinite(v) for v in values):
            failures += 1
            continue
        if not columns:
            columns = [[] for _ in values]
        elif len(values) != len(columns):
            raise ValueError("the model output changed length")
        for column, v in zip(columns, values, strict=True):
            column.append(v)
    draws = len(points)
    retained = draws - rejected - failures
    if retained < MIN_SAMPLE:
        raise ValueError("fewer than 20 draws were retained")
    exists = moment_dof is None or moments_exist(moment_dof)
    note = (
        ""
        if exists
        else "the inputs include a t law with 2 or fewer degrees of freedom: "
        "the variance does not exist, so the mean, standard deviation and "
        "covariance are not reported; use the quantile-based results"
    )
    summaries = []
    means = []
    for column in columns:
        ordered = sorted(column)
        symmetric, shortest = sample_coverage_intervals(ordered, p)
        mean = math.fsum(column) / retained
        means.append(mean)
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in column) / (retained - 1))
        summaries.append(
            OutputSummary(
                mean if exists else None,
                sd if exists else None,
                _quantile_sorted(ordered, 0.5),
                symmetric,
                shortest,
            )
        )
    cov: Matrix | None = None
    corr: Matrix | None = None
    if exists:
        m = len(columns)
        cov = tuple(
            tuple(
                math.fsum(
                    (columns[a][t] - means[a]) * (columns[b][t] - means[b])
                    for t in range(retained)
                )
                / (retained - 1)
                for b in range(m)
            )
            for a in range(m)
        )
        corr = tuple(
            tuple(
                cov[a][b] / math.sqrt(cov[a][a] * cov[b][b])
                if cov[a][a] > 0.0 and cov[b][b] > 0.0
                else (1.0 if a == b else 0.0)
                for b in range(m)
            )
            for a in range(m)
        )
    return SampleSummary(
        tuple(summaries),
        cov,
        corr,
        draws,
        retained,
        rejected,
        failures,
        p,
        exists,
        note,
        tuple(tuple(c) for c in columns),
    )


@_equation("EQ-MEAS-GUM-007")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 7.3-7.4",
    review="locator_checked",
    relation="background",
    note=(
        "Supports independent sampling and model evaluation; vector-specific "
        "covariance is in Supplement 2."
    ),
)
@_source(
    "REF-JCGM-102-2011",
    where="Sections 7.3.1, 7.4.1 and 7.6",
    review="equation_read",
    relation="background",
    note=(
        "Independent input draws produce vectors whose mean and covariance "
        "summarize the output."
    ),
)
@_scientific_method(
    "uncertis.monte_carlo_vector", operation="uq.propagation.uncertainty_budget"
)
def monte_carlo_vector(
    model: Callable[[Sequence[float]], Any],
    laws: Sequence[Any],
    *,
    size: int,
    seed: int | RandomStream,
    coverage: float = 0.95,
    domain: Callable[[Sequence[float]], bool] | None = None,
) -> SampleSummary:
    """Propagate independent input laws through a vector-valued model.

    The degrees of freedom of t-distributed inputs are read from the laws, so
    a run with a 1-degree-of-freedom input reports quantiles only.

    Args:
        model: Function of an input vector returning a number or a sequence.
        laws: One law per input (``sample``; ``nu`` is read when present).
        size: Number of trials.
        seed: Root seed or stream.
        coverage: Coverage probability.
        domain: Optional predicate refusing draws.

    Returns:
        A :class:`SampleSummary`.

    References:
        [EQ-MEAS-GUM-007], [REF-JCGM-101-2008, Section 7],
        [REF-JCGM-102-2011].

    """
    points = draw_independent(laws, size, seed)
    return propagate_samples(
        model,
        points,
        coverage=coverage,
        domain=domain,
        moment_dof=smallest_degrees_of_freedom(laws),
    )


@_equation("EQ-MEAS-GUM-007")
@_source("REF-JCGM-GUM-5-2026", where=None, relation="background")
def batch_standard_deviations(
    values: Sequence[float], batches: int
) -> tuple[float, ...]:
    """Return the standard deviation of each of ``batches`` equal batches.

    A standard deviation that keeps changing by a large factor from batch to
    batch is the sign of a distribution without a variance.

    Args:
        values: Sample values in draw order.
        batches: Number of equal consecutive batches (at least 2).

    Returns:
        One standard deviation (divisor ``m - 1``) per batch.

    Raises:
        ValueError: If a batch would hold fewer than two values.

    References:
        [EQ-MEAS-GUM-007], [REF-JCGM-GUM-5-2026]. The batch rule follows the
        diagnostic of the benzo[a]pyrene example.

    """
    b = _positive_integer(batches, "batches")
    size = len(values) // b
    if b < 2 or size < 2:
        raise ValueError("at least two batches of two values are required")
    out = []
    for k in range(b):
        chunk = values[k * size : (k + 1) * size]
        mean = math.fsum(chunk) / size
        out.append(math.sqrt(math.fsum((v - mean) ** 2 for v in chunk) / (size - 1)))
    return tuple(out)


# ---------------------------------------------------------------- regions


@dataclass(frozen=True, slots=True)
class DensityRegion:
    """Highest-density coverage region made of one or more intervals.

    Args:
        intervals: Disjoint intervals in increasing order.
        probability: Requested coverage.
        mass: Observed fraction of the sample inside the intervals.
        bins: Histogram bins used.
        smoothing_bins: Standard deviation of the Gaussian kernel, in bins.
        lower: Left end of the histogram range.
        upper: Right end of the histogram range.

    References:
        [EQ-MEAS-GUM-008].

    """

    intervals: tuple[tuple[float, float], ...]
    probability: float
    mass: float
    bins: int
    smoothing_bins: float
    lower: float
    upper: float

    @property
    @_equation("EQ-MEAS-GUM-008")
    def components(self) -> int:
        """Return the number of disjoint intervals.

        Returns:
            The count. More than one means the region is not an interval.

        References:
            [EQ-MEAS-GUM-008]. No mathematical equation is evaluated.

        """
        return len(self.intervals)

    @_equation("EQ-MEAS-GUM-008")
    def contains(self, value: float) -> bool:
        """Return whether ``value`` lies in the region.

        Args:
            value: Point to test.

        Returns:
            ``True`` if it is inside one of the intervals.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-GUM-008]. No mathematical equation is evaluated.

        """
        known_number(value, "value")
        return any(lo <= value <= hi for lo, hi in self.intervals)


@_equation("EQ-MEAS-GUM-008")
@_source(
    "REF-POSSOLO-2015",
    where="Section 8(c), p. 26; Example E11, Exhibit 17, p. 46",
    review="locator_checked",
    relation="background",
    note=(
        "Describes shortest coverage sets and illustrates disconnected regions "
        "for a bimodal density. The smoothed histogram algorithm is local."
    ),
)
@_scientific_method(
    "uncertis.highest_density_region", operation="uq.coverage.density_region"
)
def highest_density_region(
    values: Sequence[float],
    probability: float,
    *,
    lower: float,
    upper: float,
    bins: int = 400,
    smoothing_bins: float = 4.0,
) -> DensityRegion:
    """Return the highest-density region of a sample from a smoothed histogram.

    The sample is binned on ``[lower, upper]``, the counts are smoothed with a
    Gaussian kernel of ``smoothing_bins`` bins (radius three standard
    deviations, zero padding), and the bins of highest smoothed count are
    kept until the kept count reaches ``probability`` times the sample size.
    Adjacent kept bins form one interval; a bimodal output gives several.
    Labelling is by density, so the region is not the central interval and
    need not contain the mean.

    Args:
        values: Sample values.
        probability: Coverage probability in ``(0, 1)``.
        lower: Left end of the histogram range.
        upper: Right end of the histogram range.
        bins: Number of bins.
        smoothing_bins: Kernel standard deviation in bins; 0 gives no
            smoothing.

    Returns:
        The region with its observed mass.

    Raises:
        ValueError: If the range or the number of bins is invalid.

    References:
        [EQ-MEAS-GUM-008], [REF-POSSOLO-2015].

    """
    p = _checked_probability(probability)
    lo = require_finite_real(lower, name="lower")
    hi = require_finite_real(upper, name="upper")
    n_bins = _positive_integer(bins, "bins")
    sigma = require_finite_real(smoothing_bins, name="smoothing_bins")
    if not lo < hi or sigma < 0.0:
        raise ValueError("the range must be increasing and smoothing non-negative")
    data = [require_finite_real(v, name="value") for v in values]
    total = len(data)
    if total == 0:
        raise ValueError("a sample is required")
    width = (hi - lo) / n_bins
    counts = [0.0] * n_bins
    for v in data:
        if lo <= v <= hi:
            counts[min(int((v - lo) / width), n_bins - 1)] += 1.0
    if sigma > 0.0:
        radius = math.ceil(3.0 * sigma)
        kernel = [math.exp(-0.5 * (k / sigma) ** 2) for k in range(-radius, radius + 1)]
        norm = math.fsum(kernel)
        smooth = [
            math.fsum(
                counts[i + k] * kernel[k + radius] / norm
                for k in range(-radius, radius + 1)
                if 0 <= i + k < n_bins
            )
            for i in range(n_bins)
        ]
    else:
        smooth = counts
    order = sorted(range(n_bins), key=lambda i: smooth[i], reverse=True)
    target = p * total
    kept = [False] * n_bins
    running = 0.0
    for i in order:
        kept[i] = True
        running += smooth[i]
        if running >= target:
            break
    intervals: list[tuple[float, float]] = []
    start: int | None = None
    for i in range(n_bins + 1):
        on = i < n_bins and kept[i]
        if on and start is None:
            start = i
        elif not on and start is not None:
            intervals.append((lo + start * width, lo + i * width))
            start = None
    inside = sum(1 for v in data if any(a <= v <= b for a, b in intervals))
    return DensityRegion(tuple(intervals), p, inside / total, n_bins, sigma, lo, hi)


# -------------------------------------------------------- joint coverage


@_equation("EQ-MEAS-GUM-009")
def _mahalanobis_squared(
    columns: Sequence[Sequence[float]],
) -> tuple[list[float], Matrix, list[float]]:
    """Return squared Mahalanobis distances, the covariance and the means.

    Args:
        columns: Output columns of equal length.

    Returns:
        ``(d2, covariance, means)`` with the sample covariance (divisor
        ``M - 1``).

    Raises:
        ValueError: If the columns are ragged or the covariance is singular.

    References:
        [EQ-MEAS-GUM-009].

    """
    m = len(columns)
    size = len(columns[0]) if m else 0
    if m == 0 or size < 3 or any(len(c) != size for c in columns):
        raise ValueError("equal-length columns with at least 3 values are required")
    means = [math.fsum(c) / size for c in columns]
    dev = [[v - means[i] for v in columns[i]] for i in range(m)]
    cov = tuple(
        tuple(
            math.fsum(dev[a][t] * dev[b][t] for t in range(size)) / (size - 1)
            for b in range(m)
        )
        for a in range(m)
    )
    try:
        lower = cholesky(cov)
    except ValueError as error:
        raise ValueError("the sample covariance is singular") from error
    d2 = []
    for t in range(size):
        vector = tuple(dev[a][t] for a in range(m))
        solved = cholesky_solve(lower, vector)
        d2.append(math.fsum(vector[a] * solved[a] for a in range(m)))
    return d2, cov, means


@dataclass(frozen=True, slots=True)
class JointCoverageFactors:
    """Coverage factors of a sampled output for a joint region.

    Args:
        probability: Joint coverage.
        dimension: Number of outputs.
        kp: ``sqrt`` of the ``p`` quantile of the squared Mahalanobis
            distance: the radius of the coverage ellipsoid.
        kq: ``p`` quantile of ``max_i |y_i - mean_i| / u(y_i)``: the
            half-width, in standard uncertainties, of the coverage box.
        covariance: Sample covariance of the outputs.
        standard_uncertainties: Square roots of its diagonal.
        correlation: Sample correlation.

    References:
        [EQ-MEAS-GUM-009], [REF-JCGM-102-2011].

    """

    probability: float
    dimension: int
    kp: float
    kq: float
    covariance: Matrix
    standard_uncertainties: tuple[float, ...]
    correlation: Matrix


@_equation("EQ-MEAS-GUM-009")
@_source(
    "REF-JCGM-102-2011",
    where="Sections 7.7.2-7.7.3",
    review="equation_read",
    relation="background",
    note=(
        "Both coverage constructions use quantiles of radii over common vector "
        "trials."
    ),
)
@_scientific_method(
    "uncertis.joint_coverage_factors", operation="uq.coverage.joint_factors"
)
def joint_coverage_factors(
    columns: Sequence[Sequence[float]], probability: float = 0.95
) -> JointCoverageFactors:
    """Return the ellipsoid and box coverage factors of a sampled output.

    Args:
        columns: Output values, one sequence per output.
        probability: Joint coverage probability.

    Returns:
        ``kp`` and ``kq`` computed from the joint sample with the sample
        covariance. Quantiles are linearly interpolated.

    Raises:
        ValueError: If the columns are ragged or the covariance is singular.

    References:
        [EQ-MEAS-GUM-009], [REF-JCGM-102-2011, Sections 7.7 and 9.2].

    """
    p = _checked_probability(probability)
    d2, cov, means = _mahalanobis_squared(columns)
    m = len(columns)
    sds = tuple(math.sqrt(cov[a][a]) for a in range(m))
    maxdev = [
        max(abs(columns[a][t] - means[a]) / sds[a] for a in range(m))
        for t in range(len(columns[0]))
    ]
    corr = tuple(
        tuple(cov[a][b] / (sds[a] * sds[b]) for b in range(m)) for a in range(m)
    )
    return JointCoverageFactors(
        p,
        m,
        math.sqrt(_quantile_sorted(sorted(d2), p)),
        _quantile_sorted(sorted(maxdev), p),
        cov,
        sds,
        corr,
    )


@_equation("EQ-MEAS-GUM-009")
@_source(
    "REF-JCGM-102-2011",
    where="Sections 6.5.2.3(b) and 6.5.3(b), Eq. (19)",
    review="equation_read",
    relation="background",
    note=(
        "Bonferroni marginal coverage determines the dimension-dependent normal "
        "factor."
    ),
)
@_scientific_method(
    "uncertis.bonferroni_box_factor", operation="uq.coverage.joint_box_factor"
)
def bonferroni_box_factor(probability: float, dimension: int) -> float:
    """Return the Bonferroni box factor of JCGM 102 clause 6.5.2.3.

    Args:
        probability: Joint coverage ``p``.
        dimension: Number of outputs ``m``.

    Returns:
        ``z`` at ``1 - (1 - p) / (2 m)``; valid for any dependence between
        the outputs, hence conservative.

    References:
        [EQ-MEAS-GUM-009], [REF-JCGM-102-2011].

    """
    p = _checked_probability(probability)
    m = _positive_integer(dimension, "dimension")
    return _NORMAL.inv_cdf(1.0 - (1.0 - p) / (2.0 * m))


@_equation("EQ-MEAS-GUM-009")
@_source(
    "REF-JCGM-102-2011",
    where="Sections 6.5.2.3(b) and 9.2.2.7",
    review="locator_checked",
    relation="background",
    note=(
        "The probability is joint Gaussian mass inside the rectangular coverage "
        "region discussed there."
    ),
)
@_scientific_method(
    "uncertis.bivariate_normal_box_probability",
    operation="uq.coverage.joint_box_probability",
)
def bivariate_normal_box_probability(halfwidth: float, correlation: float) -> float:
    """Return ``P(|Z1| <= k, |Z2| <= k)`` for standard bivariate normal ``Z``.

    Args:
        halfwidth: ``k > 0`` in standard deviations.
        correlation: Correlation ``r`` in ``[-1, 1]``.

    Returns:
        ``integral_{-k}^{k} phi(x) [Phi((k - r x) / s) - Phi((-k - r x) / s)] dx``
        with ``s = sqrt(1 - r^2)``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-GUM-009], [REF-JCGM-102-2011, Section 9.2].

    """
    k = require_finite_real(halfwidth, name="halfwidth")
    r = require_finite_real(correlation, name="correlation")
    if not k > 0.0 or abs(r) > 1.0:
        raise ValueError("halfwidth must be positive and |correlation| at most 1")
    if abs(r) == 1.0:
        return 2.0 * _NORMAL.cdf(k) - 1.0
    s = math.sqrt(1.0 - r * r)

    def integrand(x: float) -> float:
        """Return ``phi(x) P(|Z2| <= k | Z1 = x)``.

        References:
            [EQ-MEAS-GUM-009].

        """
        return _NORMAL.pdf(x) * (
            _NORMAL.cdf((k - r * x) / s) - _NORMAL.cdf((-k - r * x) / s)
        )

    return float(integrate(integrand, -k, k, rel_tol=1e-13).value)


@_equation("EQ-MEAS-GUM-009")
@_source(
    "REF-JCGM-102-2011",
    where="Sections 6.5.2.3(b) and 9.2.2.7",
    review="locator_checked",
    relation="background",
    note=(
        "The source describes a bivariate hyper-rectangle prescribed by its "
        "coverage; the inversion routine is local."
    ),
)
@_scientific_method(
    "uncertis.bivariate_normal_box_factor", operation="uq.coverage.joint_box_factor"
)
def bivariate_normal_box_factor(probability: float, correlation: float) -> float:
    """Return the box half-width ``k`` with the stated bivariate normal coverage.

    Args:
        probability: Joint coverage.
        correlation: Correlation of the two outputs.

    Returns:
        ``k`` such that ``P(|Z1| <= k, |Z2| <= k) = p``, by bisection.

    References:
        [EQ-MEAS-GUM-009], [REF-JCGM-102-2011, Section 9.2].

    """
    p = _checked_probability(probability)
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bivariate_normal_box_probability(max(mid, 1e-300), correlation) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True, slots=True)
class GaussianSummaryCheck:
    """Whether Gaussian statements about a sampled output hold.

    Args:
        probability: Nominal coverage of the Gaussian statements.
        marginal_coverages: Observed coverage of ``mean +/- k u`` for each
            output, with ``k`` the normal quantile at ``(1 + p) / 2``.
        ellipse_coverage: Observed coverage of the Gaussian ellipsoid of the
            same nominal probability (equal to the marginal coverage for one
            output).
        largest_deviation: Largest ``|observed - nominal|`` of the above.
        tolerance: Deviation above which the summary is called invalid.
        valid: ``largest_deviation <= tolerance``.

    References:
        [EQ-MEAS-GUM-009], [REF-JCGM-102-2011, Section 9.3].

    """

    probability: float
    marginal_coverages: tuple[float, ...]
    ellipse_coverage: float
    largest_deviation: float
    tolerance: float
    valid: bool


@_equation("EQ-MEAS-GUM-009")
@_source(
    "REF-JCGM-102-2011",
    where="Sections 6.5.2.3 and 8",
    review="locator_checked",
    relation="background",
    note=(
        "Gaussian coverage regions are compared with Monte Carlo output under "
        "the validation procedure."
    ),
)
@_scientific_method(
    "uncertis.gaussian_summary_check",
    operation="uq.coverage.gaussian_region_validation",
)
def gaussian_summary_check(
    columns: Sequence[Sequence[float]],
    probability: float = 0.95,
    *,
    tolerance: float = 0.02,
) -> GaussianSummaryCheck:
    """Check mean +/- k u and the Gaussian ellipsoid against a sample.

    A summary that states ``mean +/- k u`` or an ellipse as a coverage region
    is valid only if the sample bears it out; a bimodal or heavy-tailed output
    does not. The check reports the observed coverages, not only a verdict.

    Args:
        columns: Output values, one sequence per output.
        probability: Nominal coverage.
        tolerance: Largest acceptable ``|observed - nominal|``. It must be
            chosen against the Monte Carlo error (about
            ``sqrt(p (1 - p) / M)``) of the run.

    Returns:
        A :class:`GaussianSummaryCheck`.

    Raises:
        ValueError: If the columns are ragged or the covariance is singular.

    References:
        [EQ-MEAS-GUM-009], [REF-JCGM-102-2011, Sections 6.5.2.3 and 8; Section 9.3].

    """
    p = _checked_probability(probability)
    tol = require_finite_real(tolerance, name="tolerance")
    d2, cov, means = _mahalanobis_squared(columns)
    m = len(columns)
    size = len(columns[0])
    z = _NORMAL.inv_cdf(0.5 * (1.0 + p))
    marginals = tuple(
        sum(1 for v in columns[a] if abs(v - means[a]) <= z * math.sqrt(cov[a][a]))
        / size
        for a in range(m)
    )
    radius = chi_square_radius(p, m)
    ellipse = sum(1 for d in d2 if d <= radius) / size
    deviation = max(abs(c - p) for c in (*marginals, ellipse))
    return GaussianSummaryCheck(p, marginals, ellipse, deviation, tol, deviation <= tol)


@dataclass(frozen=True, slots=True)
class SignedRankInterval:
    """Distribution-free interval for the centre of a symmetric sample.

    Args:
        lower: Lower end, a Walsh average.
        upper: Upper end, a Walsh average.
        critical_value: Largest ``C`` with ``P(W+ <= C) <= (1 - p) / 2``.
        achieved_coverage: ``1 - 2 P(W+ <= C)``, at least the requested ``p``.
        count: Number of Walsh averages ``n (n + 1) / 2``.

    References:
        [EQ-MEAS-GUM-019], [REF-WILCOXON-1945].

    """

    lower: float
    upper: float
    critical_value: int
    achieved_coverage: float
    count: int


@_equation("EQ-MEAS-GUM-019")
@_source(
    "REF-POSSOLO-2015",
    where="Example E2, p. 30",
    review="locator_checked",
    relation="background",
    note=(
        "Names and applies the Wilcoxon interval. It does not give the "
        "Walsh-average order statistics or critical index calculation."
    ),
)
@_source("REF-WILCOXON-1945", where=None, relation="background")
@_scientific_method(
    "uncertis.signed_rank_interval", operation="stats.inference.location_interval"
)
def signed_rank_interval(
    values: Sequence[float], probability: float = 0.95
) -> SignedRankInterval:
    """Return the Wilcoxon signed-rank (Walsh average) interval for the centre.

    The interval runs from the ``(C + 1)``-th smallest to the ``(C + 1)``-th
    largest of the ``n (n + 1) / 2`` Walsh averages ``(x_i + x_j) / 2``,
    ``i <= j``, where ``C`` comes from the exact null distribution of the
    signed-rank sum. It assumes the readings are symmetric about the centre
    and independent; it is the distribution-free companion of the Student t
    interval of a Type A evaluation.

    Args:
        values: At least two readings.
        probability: Requested coverage in ``(0, 1)``.

    Returns:
        The interval, ``C`` and the exactly achieved coverage.

    Raises:
        ValueError: If the sample is too small for the coverage.

    References:
        [EQ-MEAS-GUM-019], [REF-WILCOXON-1945], [REF-POSSOLO-2015].

    """
    p = _checked_probability(probability)
    data = [require_finite_real(v, name="value") for v in values]
    n = len(data)
    if n < 2:
        raise ValueError("at least two readings are required")
    counts = signed_rank_distribution(n)
    total = 2.0**n
    alpha = 0.5 * (1.0 - p)
    cumulative = 0.0
    critical = -1
    for w, count in enumerate(counts):
        cumulative += count / total
        if cumulative <= alpha:
            critical = w
        else:
            break
    if critical < 0:
        raise ValueError("the sample is too small for the requested coverage")
    walsh = sorted(0.5 * (data[i] + data[j]) for i in range(n) for j in range(i, n))
    achieved = 1.0 - 2.0 * math.fsum(counts[: critical + 1]) / total
    return SignedRankInterval(
        walsh[critical],
        walsh[len(walsh) - 1 - critical],
        critical,
        achieved,
        len(walsh),
    )


# ------------------------------------------------------- exact oracles


@_equation("EQ-MEAS-GUM-010")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 9.2.3-9.2.4",
    review="locator_checked",
    relation="background",
    note=(
        "Documents additive examples with rectangular inputs; the general "
        "closed form is a local extension."
    ),
)
@_scientific_method(
    "uncertis.uniform_sum_cdf", operation="uq.distribution.rectangular_sum_cdf"
)
def uniform_sum_cdf(halfwidths: Sequence[float], x: float) -> float:
    """Return the distribution function of a sum of centred rectangular inputs.

    For independent ``U_i`` uniform on ``[-a_i, a_i]``,
    ``F(s) = 1 / (n! prod 2 a_i) sum_eps (prod eps_i) (s + sum eps_i a_i)_+^n``
    over all sign vectors ``eps``; with two terms the sum is a trapezoid and
    with equal terms it is the Irwin-Hall (B-spline) law.

    Args:
        halfwidths: Half-widths ``a_i > 0``.
        x: Point.

    Returns:
        ``P(sum U_i <= x)``.

    Raises:
        ValueError: If a half-width is not positive.

    References:
        [EQ-MEAS-GUM-010], [REF-JCGM-101-2008, Section 9.2].

    """
    a = [require_finite_real(v, name="halfwidth") for v in halfwidths]
    if not a or any(not v > 0.0 for v in a):
        raise ValueError("half-widths must be positive")
    s = require_finite_real(x, name="x")
    total = math.fsum(a)
    if s <= -total:
        return 0.0
    if s >= total:
        return 1.0
    n = len(a)
    terms = []
    for signs in product((1.0, -1.0), repeat=n):
        shift = s + math.fsum(e * v for e, v in zip(signs, a, strict=True))
        if shift > 0.0:
            terms.append(math.prod(signs) * shift**n)
    scale = math.factorial(n) * math.prod(2.0 * v for v in a)
    return min(max(math.fsum(terms) / scale, 0.0), 1.0)


@_equation("EQ-MEAS-GUM-010")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 5.3.2 and 9.2.3-9.2.4",
    review="locator_checked",
    relation="background",
    note=(
        "Defines quantiles through the output distribution and gives additive "
        "rectangular examples; the general solver is local."
    ),
)
@_scientific_method(
    "uncertis.uniform_sum_quantile",
    operation="uq.distribution.rectangular_sum_quantile",
)
def uniform_sum_quantile(halfwidths: Sequence[float], probability: float) -> float:
    """Return the quantile of a sum of centred rectangular inputs.

    Args:
        halfwidths: Half-widths ``a_i > 0``.
        probability: Probability in ``(0, 1)``.

    Returns:
        The ``p`` quantile, by bisection of :func:`uniform_sum_cdf`.

    References:
        [EQ-MEAS-GUM-010], [REF-JCGM-101-2008, Section 9.2].

    """
    p = _checked_probability(probability)
    total = math.fsum(abs(v) for v in halfwidths)
    lo, hi = -total, total
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if uniform_sum_cdf(halfwidths, mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@_equation("EQ-MEAS-GUM-012")
@_source(
    "REF-JCGM-102-2011",
    where="Annex C.2.4, Eq. (C.2), Note 1",
    review="equation_read",
    relation="background",
    note=(
        "Identifies the Rice marginal and parameters; the closed-form moment "
        "formula is not supplied there."
    ),
)
@_source("REF-RICE-1945", where=None, relation="background")
@_scientific_method("uncertis.rice_moments", operation="uq.moments.magnitude_moments")
def rice_moments(nu: float, sigma: float) -> tuple[float, float]:
    """Return the mean and standard deviation of a Rice-distributed magnitude.

    The magnitude ``R = hypot(X1, X2)`` of independent normals with means
    ``(nu, 0)`` and common standard deviation ``sigma`` has
    ``E[R] = sigma sqrt(pi/2) L_{1/2}(-t)`` with ``t = nu^2 / (2 sigma^2)``,
    ``L_{1/2}(-t) = exp(-t/2) [(1 + t) I_0(t/2) + t I_1(t/2)]``, and
    ``E[R^2] = nu^2 + 2 sigma^2``.

    Args:
        nu: Distance of the mean from the origin, non-negative.
        sigma: Standard deviation ``> 0`` of each component.

    Returns:
        ``(mean, standard deviation)``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-GUM-012], [REF-RICE-1945], [REF-JCGM-102-2011, Annex C.2.4, Eq. (C.2),
        Note 1; Section 9.3].

    """
    v = require_finite_real(nu, name="nu")
    s = require_finite_real(sigma, name="sigma")
    if v < 0.0 or not s > 0.0:
        raise ValueError("nu must be non-negative and sigma positive")
    t = v * v / (2.0 * s * s)
    z = 0.5 * t

    def scaled_bessel(order: int) -> float:
        """Return ``exp(-z) I_order(z)`` from its power series.

        References:
            [EQ-MEAS-GUM-012], [REF-NIST-DLMF-ELEMENTARY].

        """
        if z == 0.0:
            return 1.0 if order == 0 else 0.0
        total = 0.0
        k = 0
        while True:
            log_term = (
                (2 * k + order) * math.log(0.5 * z)
                - math.lgamma(k + 1)
                - math.lgamma(k + order + 1)
                - z
            )
            term = math.exp(log_term)
            total += term
            if k > z and term < 1e-18 * total:
                return total
            k += 1

    laguerre = (1.0 + t) * scaled_bessel(0) + t * scaled_bessel(1)
    mean = s * math.sqrt(0.5 * math.pi) * laguerre
    second = v * v + 2.0 * s * s
    return mean, math.sqrt(max(second - mean * mean, 0.0))


# ------------------------------------------------------------- validation


@dataclass(frozen=True, slots=True)
class IntervalComparison:
    """Distances between a GUM interval and a reference interval.

    Args:
        validated: Both distances are at most ``delta``.
        delta: Numerical tolerance of JCGM 101 clause 7.9.2 for ``u``.
        d_low: ``|y - U - low|``.
        d_high: ``|y + U - high|``.
        margin: ``delta - max(d_low, d_high)``; small values mean the verdict
            is close to the threshold and itself uncertain.
        guf_interval: ``(y - U, y + U)``.
        reference_interval: The interval compared with.
        significant_digits: ``ndig`` used for ``delta``.

    References:
        [EQ-MEAS-GUM-015], [REF-JCGM-101-2008, Section 8].

    """

    validated: bool
    delta: float
    d_low: float
    d_high: float
    margin: float
    guf_interval: tuple[float, float]
    reference_interval: tuple[float, float]
    significant_digits: int


@_equation("EQ-MEAS-GUM-015")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 7.9.2 and 8.1.3",
    review="equation_read",
    relation="background",
    note=(
        "The two discrepancies of corresponding endpoints are individually "
        "compared with tolerance."
    ),
)
@_scientific_method(
    "uncertis.compare_intervals", operation="uq.validation.interval_comparison"
)
def compare_intervals(
    estimate: float,
    standard_uncertainty: float,
    coverage_factor: float,
    reference_interval: tuple[float, float],
    *,
    significant_digits: int = 2,
) -> IntervalComparison:
    """Compare ``y +/- k u`` with a reference interval, as JCGM 101 clause 8.

    The reference may be an exact interval, a numerical convolution or a
    Monte Carlo interval. The distances and the tolerance are returned, not
    only a verdict.

    Args:
        estimate: GUM estimate ``y``.
        standard_uncertainty: GUM ``u(y) > 0``.
        coverage_factor: ``k > 0``.
        reference_interval: ``(low, high)``.
        significant_digits: ``ndig`` for the tolerance.

    Returns:
        An :class:`IntervalComparison`.

    Raises:
        ValueError: If ``u`` or ``k`` is not positive or the reference is
            not an increasing pair.

    References:
        [EQ-MEAS-GUM-015], [REF-JCGM-101-2008, Sections 7.9.2 and 8.1.3].

    """
    y = require_finite_real(estimate, name="estimate")
    u = require_finite_real(standard_uncertainty, name="standard_uncertainty")
    k = require_finite_real(coverage_factor, name="coverage_factor")
    low, high = reference_interval
    if not u > 0.0 or not k > 0.0 or not low < high:
        raise ValueError("u and k must be positive and the reference increasing")
    delta = numerical_tolerance(u, significant_digits)
    guf = (y - k * u, y + k * u)
    d_low, d_high = abs(guf[0] - low), abs(guf[1] - high)
    return IntervalComparison(
        d_low <= delta and d_high <= delta,
        delta,
        d_low,
        d_high,
        delta - max(d_low, d_high),
        guf,
        (low, high),
        significant_digits,
    )
