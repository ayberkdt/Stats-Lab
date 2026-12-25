"""Non-normal inputs for curve Monte Carlo, interval propagation and p-boxes.

Three tools for a measurand that is not a smooth function of normal inputs.

* **Non-normal input laws for a curve** [EQ-MEAS-GUM-040]. The curve Monte
  Carlo of :mod:`uncertis.uq.gum.functional` draws normal inputs;
  :func:`propagate_functional_laws` draws independent rectangular,
  triangular, arcsine or Student-t inputs (the assignments of JCGM 101
  clause 6.4) and returns the same record. For a curve that is linear in the
  inputs the mean and covariance are known in closed form
  (:func:`linear_curve_moments`), which is the reference the Monte Carlo is
  checked against.
* **Interval propagation** [EQ-MEAS-GUM-041], [EQ-MEAS-GUM-042]. An
  :class:`Interval` with outward rounding gives the natural interval
  extension of any measurement function written with its operators; a
  function that is monotone in every input is evaluated exactly at two
  corners; a branch-and-bound subdivision tightens the natural extension to a
  stated tolerance and returns an enclosure with an inner bound.
* **Probability boxes** [EQ-MEAS-GUM-043] to [EQ-MEAS-GUM-045]. A
  :class:`PBox` is a discretised pair of distribution-function bounds with
  ``n`` cells of equal probability, outward in both directions. Sums and
  products of independent inputs are bounded by pairing the cells; the
  Frechet bounds hold for any dependence.

Knowing only bounds is not the same as a uniform law: an interval input
should enter as an interval or a p-box, not as a rectangle, unless the user
declares the rectangle.

References:
    [EQ-MEAS-GUM-040], [EQ-MEAS-GUM-041], [EQ-MEAS-GUM-042],
    [EQ-MEAS-GUM-043], [EQ-MEAS-GUM-044], [EQ-MEAS-GUM-045],
    [REF-JCGM-101-2008], [REF-JCGM-100-2008], [REF-JCGM-102-2011].

"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import count_at_least, finite_real, known_number
from uncertis.stats.distributions import StudentT, Triangular, Uniform
from uncertis.uq.gum.functional import Curve, FunctionalPropagation
from uncertis.uq.gum.monte_carlo import (
    ArcsineLaw,
    draw_independent,
    scaled_student_t,
)

__all__ = [
    "CdfBounds",
    "Interval",
    "IntervalEnclosure",
    "LinearCurveMoments",
    "MomentComparison",
    "PBox",
    "check_against_moments",
    "frechet_cdf_bounds",
    "interval_abs",
    "interval_cos",
    "interval_exp",
    "interval_log",
    "interval_sin",
    "interval_sqrt",
    "law_moments",
    "linear_curve_moments",
    "monotone_range",
    "monotonicity_violations",
    "natural_extension",
    "pbox_condense",
    "pbox_envelope",
    "pbox_from_interval",
    "pbox_from_law",
    "pbox_from_quantile_bounds",
    "pbox_negate",
    "pbox_product",
    "pbox_sum",
    "propagate_functional_laws",
    "rectangular_law",
    "refine_range",
    "student_t_law",
    "triangular_law",
]

_ULPS = 4
_MAX_CELLS = 1_000_000
_PERIOD_SLACK = 1e-9

Matrix = tuple[tuple[float, ...], ...]


# ------------------------------------------------------------ input laws


@_equation("EQ-MEAS-GUM-040")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 6.4.2.1-6.4.2.4",
    review="equation_read",
    relation="background",
    note=(
        "Gives the rectangular density, midpoint, spread and sampling "
        "transformation."
    ),
)
@_scientific_method("uncertis.rectangular_law", operation="uq.input.law_constructor")
def rectangular_law(center: float, halfwidth: float) -> Uniform:
    """Return the rectangular law on ``[center - a, center + a]``.

    Args:
        center: Midpoint, also the mean.
        halfwidth: Half-width ``a > 0``; the standard deviation is
            ``a / sqrt(3)``.

    Returns:
        A :class:`uncertis.stats.distributions.Uniform`.

    Raises:
        ValueError: If ``halfwidth`` is not positive.

    Equation:
        [EQ-MEAS-GUM-040].

    References:
        [REF-JCGM-101-2008, Section 6.4.2].

    """
    c = require_finite_real(center, name="center")
    a = require_finite_real(halfwidth, name="halfwidth")
    if not a > 0.0:
        raise ValueError("halfwidth must be positive")
    return Uniform(c - a, c + a)


@_equation("EQ-MEAS-GUM-040")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 6.4.5.1-6.4.5.4",
    review="equation_read",
    relation="background",
    note=(
        "Gives the symmetric triangular density, variance and sampling via two "
        "uniform draws."
    ),
)
@_scientific_method("uncertis.triangular_law", operation="uq.input.law_constructor")
def triangular_law(center: float, halfwidth: float) -> Triangular:
    """Return the symmetric triangular law on ``[center - a, center + a]``.

    Args:
        center: Midpoint, also the mean and the mode.
        halfwidth: Half-width ``a > 0``; the standard deviation is
            ``a / sqrt(6)``.

    Returns:
        A :class:`uncertis.stats.distributions.Triangular`.

    Raises:
        ValueError: If ``halfwidth`` is not positive.

    Equation:
        [EQ-MEAS-GUM-040].

    References:
        [REF-JCGM-101-2008, Section 6.4.5].

    """
    c = require_finite_real(center, name="center")
    a = require_finite_real(halfwidth, name="halfwidth")
    if not a > 0.0:
        raise ValueError("halfwidth must be positive")
    return Triangular(c - a, c, c + a)


@_equation("EQ-MEAS-GUM-040")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 6.4.9.3-6.4.9.5",
    review="equation_read",
    relation="background",
    note=(
        "Gives the location-scale Student-t density and central t sampling with "
        "a scale transformation."
    ),
)
@_source(
    "REF-POSSOLO-2015",
    where="Example E22, p. 70; Example E32, p. 87",
    review="locator_checked",
    relation="background",
    note=(
        "Specifies shifting and rescaling a Student-t law to a prescribed "
        "spread. No probability-box construction is asserted."
    ),
)
@_scientific_method(
    "uncertis.student_t_law", operation="stats.distribution.scaled_student_t"
)
def student_t_law(dof: float, mean: float, standard_deviation: float) -> StudentT:
    """Return the scaled and shifted ``t`` law with a given spread.

    Args:
        dof: Degrees of freedom, above 2 so that the standard deviation
            exists.
        mean: Location.
        standard_deviation: Positive standard deviation of the law.

    Returns:
        A :class:`uncertis.stats.distributions.StudentT`.

    Raises:
        ValueError: If ``dof <= 2`` or the spread is not positive.

    Equation:
        [EQ-MEAS-GUM-040].

    References:
        [REF-JCGM-101-2008, Section 6.4.9], [REF-POSSOLO-2015].

    """
    return scaled_student_t(dof, mean, standard_deviation)


@_equation("EQ-MEAS-GUM-040")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 6.4.2.3, 6.4.5.3 and 6.4.9.4",
    review="equation_read",
    relation="background",
    note=(
        "Gives the expectations and variances for the rectangular, triangular "
        "and t input laws."
    ),
)
@_scientific_method("uncertis.law_moments", operation="uq.pbox.input_moments")
def law_moments(law: Any) -> tuple[float, float]:
    """Return the mean and variance of an input law.

    Args:
        law: An :class:`~uncertis.uq.ArcsineLaw` or any distribution with
            ``mean`` and ``variance`` attributes.

    Returns:
        ``(mean, variance)``.

    Raises:
        ValueError: If the mean or the variance is not finite (a ``t`` law
            on at most 2 degrees of freedom has no variance).
        TypeError: If the law has no moments.

    Equation:
        [EQ-MEAS-GUM-040].

    References:
        [REF-JCGM-101-2008, Section 6.4].

    """
    if isinstance(law, ArcsineLaw):
        return law.center, law.variance
    mean = getattr(law, "mean", None)
    variance = getattr(law, "variance", None)
    if not isinstance(mean, (int, float)) or not isinstance(variance, (int, float)):
        raise TypeError("the law must provide a numeric mean and variance")
    if not (math.isfinite(mean) and math.isfinite(variance)):
        raise ValueError("the law has no finite mean and variance")
    return float(mean), float(variance)


@dataclass(frozen=True, slots=True)
class LinearCurveMoments:
    """Exact mean and covariance of a curve that is linear in its inputs.

    Attributes:
        mean: ``offset_j + sum_i c_ji m_i``.
        covariance: ``sum_i c_ji c_ki v_i`` for independent inputs.
        standard_uncertainties: Square roots of the diagonal.

    References:
        [EQ-MEAS-GUM-040]. No mathematical equation is evaluated.

    """

    mean: tuple[float, ...]
    covariance: Matrix
    standard_uncertainties: tuple[float, ...]


@_equation("EQ-MEAS-GUM-040")
@_source(
    "REF-JCGM-100-2008",
    where="Sections 5.1.2 and 5.2.2, Eqs. (10), (16)",
    review="equation_read",
    relation="background",
    note=(
        "The uncertainty laws supply linear variance propagation used for the "
        "specified curve model."
    ),
)
@_source(
    "REF-JCGM-101-2008",
    where="Sections 6.4.2.3, 6.4.5.3, 6.4.9.4 and 9.2.1",
    review="locator_checked",
    relation="background",
    note=(
        "The input moment formulas and additive model support the local "
        "coefficient-wise propagation."
    ),
)
@_scientific_method(
    "uncertis.linear_curve_moments", operation="uq.linear_curve.closed_form_moments"
)
def linear_curve_moments(
    coefficients: Sequence[Sequence[float]],
    laws: Sequence[Any],
    offset: Sequence[float] | None = None,
) -> LinearCurveMoments:
    """Return the closed-form moments of ``y_j = offset_j + c_j . X``.

    Args:
        coefficients: Rows ``c_j`` of the coefficient matrix, one per grid
            point, each with one entry per input.
        laws: One law per input; the inputs are independent.
        offset: Constant term per grid point (zero by default).

    Returns:
        The mean, the covariance and the standard uncertainties.

    Raises:
        ValueError: If the shapes disagree or a law has no finite variance.

    Equation:
        [EQ-MEAS-GUM-040].

    References:
        [REF-JCGM-100-2008, Section 5.1.2], [REF-JCGM-101-2008, Section 6.4].

    """
    moments = [law_moments(law) for law in laws]
    k = len(moments)
    rows = tuple(
        tuple(require_finite_real(v, name="coefficients") for v in row)
        for row in coefficients
    )
    if k == 0 or not rows or any(len(row) != k for row in rows):
        raise ValueError("coefficients must have one column per law")
    m = len(rows)
    off = (
        (0.0,) * m
        if offset is None
        else tuple(require_finite_real(v, name="offset") for v in offset)
    )
    if len(off) != m:
        raise ValueError("offset must have one entry per row")
    mean = tuple(
        off[j] + math.fsum(rows[j][i] * moments[i][0] for i in range(k))
        for j in range(m)
    )
    cov = tuple(
        tuple(
            math.fsum(rows[j][i] * rows[q][i] * moments[i][1] for i in range(k))
            for q in range(m)
        )
        for j in range(m)
    )
    return LinearCurveMoments(
        mean, cov, tuple(math.sqrt(max(cov[j][j], 0.0)) for j in range(m))
    )


@_equation("EQ-MEAS-GUM-040")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 6.4 and 7.3-7.4",
    review="locator_checked",
    relation="background",
    note=(
        "Draws from assigned input distributions followed by model evaluation; "
        "the output curve is a local application."
    ),
)
@_source(
    "REF-JCGM-102-2011",
    where="Sections 7.3.1, 7.4.1 and 7.6",
    review="locator_checked",
    relation="background",
    note=(
        "The independent-input Monte Carlo rule is used with curve values as "
        "vector outputs."
    ),
)
@_scientific_method(
    "uncertis.propagate_functional_laws", operation="uq.propagation.monte_carlo_curve"
)
def propagate_functional_laws(
    curve: Curve,
    laws: Sequence[Any],
    grid: Sequence[float],
    size: int,
    seed: int | RandomStream,
) -> FunctionalPropagation:
    """Propagate independent non-normal input laws to a curve by Monte Carlo.

    Every input is drawn from its own law (a child stream per input), the
    curve is evaluated at every grid point of every draw, and the sample
    mean, the covariance with divisor ``N - 1`` and their Monte Carlo
    standard errors are returned, as in ``propagate_functional_mc``.

    Args:
        curve: ``y(x, t)`` evaluated with plain floats.
        laws: One law per input with ``sample(size, seed=...)``
            (rectangular, triangular, arcsine, Student-t, normal, ...).
        grid: Evaluation points.
        size: Number of draws, at least 2.
        seed: Root seed or stream.

    Returns:
        A :class:`~uncertis.uq.FunctionalPropagation`.

    Raises:
        ValueError: If ``size`` is below 2, the grid is empty or the curve
            returns a non-finite value (no draw is dropped).

    Equation:
        [EQ-MEAS-GUM-040].

    References:
        [REF-JCGM-101-2008, Sections 6.4 and 7.3], [REF-JCGM-102-2011].

    """
    points = tuple(require_finite_real(t, name="grid") for t in grid)
    if not points:
        raise ValueError("grid must not be empty")
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise ValueError("size must be an integer of at least 2")
    curves: list[tuple[float, ...]] = []
    for point in draw_independent(laws, size, seed):
        row = tuple(float(curve(point, t)) for t in points)
        if not all(math.isfinite(v) for v in row):
            raise ValueError("the curve returned a non-finite value")
        curves.append(row)
    m = len(points)
    mean = tuple(math.fsum(row[j] for row in curves) / size for j in range(m))
    dev = [tuple(row[j] - mean[j] for j in range(m)) for row in curves]
    half = tuple(
        tuple(
            math.fsum(d[j] * d[k] for d in dev) / (size - 1) if k >= j else 0.0
            for k in range(m)
        )
        for j in range(m)
    )
    full = tuple(tuple(half[min(j, k)][max(j, k)] for k in range(m)) for j in range(m))
    u = tuple(math.sqrt(full[j][j]) for j in range(m))
    u_se = []
    for j in range(m):
        if u[j] > 0.0:
            kurt = math.fsum(d[j] ** 4 for d in dev) / size / (u[j] ** 4)
            u_se.append(u[j] * math.sqrt(max(kurt - 1.0, 0.0) / (4.0 * size)))
        else:
            u_se.append(0.0)
    return FunctionalPropagation(
        grid=points,
        estimate=mean,
        covariance=full,
        standard_uncertainties=u,
        method="monte_carlo",
        size=size,
        mean_mcse=tuple(u[j] / math.sqrt(size) for j in range(m)),
        u_mcse=tuple(u_se),
        draws=tuple(curves),
    )


@dataclass(frozen=True, slots=True)
class MomentComparison:
    """Monte Carlo moments of a curve against their closed forms.

    Attributes:
        z_mean: ``(mean_mc - mean_exact) / mcse`` per grid point.
        z_u: ``(u_mc - u_exact) / mcse(u)`` per grid point.
        max_abs_z_mean: Largest ``|z_mean|``.
        max_abs_z_u: Largest ``|z_u|``.

    References:
        [EQ-MEAS-GUM-040]. No mathematical equation is evaluated.

    """

    z_mean: tuple[float, ...]
    z_u: tuple[float, ...]
    max_abs_z_mean: float
    max_abs_z_u: float


@_equation("EQ-MEAS-GUM-040")
def _z(difference: float, error: float) -> float:
    """Return ``difference / error`` with the zero-error conventions.

    Args:
        difference: Estimate minus reference.
        error: Standard error.

    Returns:
        The ratio, ``0`` for an exact match with zero error and ``inf``
        for a mismatch with zero error.

    References:
        [EQ-MEAS-GUM-040]. The standardized difference is evaluated.

    """
    if error > 0.0:
        return difference / error
    return 0.0 if difference == 0.0 else math.inf


@_equation("EQ-MEAS-GUM-040")
@_source(
    "REF-JCGM-101-2008",
    where="Section 7.9",
    review="pending",
    relation="background",
    note=(
        "Section 7.9 monitors batch stabilization. The specific z-score"
        " check against known curve moments was not located."
    ),
)
@_scientific_method(
    "uncertis.check_against_moments", operation="uq.pbox.moment_consistency_check"
)
def check_against_moments(
    propagation: FunctionalPropagation, moments: LinearCurveMoments
) -> MomentComparison:
    """Standardize the Monte Carlo mean and ``u`` against closed forms.

    Args:
        propagation: A Monte Carlo propagation with standard errors.
        moments: Closed-form moments on the same grid.

    Returns:
        The standardized differences; the Monte Carlo is consistent with
        the closed form when they stay within a few units.

    Raises:
        ValueError: If the propagation has no standard errors or the sizes
            disagree.

    Equation:
        [EQ-MEAS-GUM-040].

    References:
        [REF-JCGM-101-2008, Section 7.9].

    """
    if propagation.mean_mcse is None or propagation.u_mcse is None:
        raise ValueError("the propagation carries no Monte Carlo standard errors")
    m = len(propagation.estimate)
    if len(moments.mean) != m:
        raise ValueError("moments must be on the same grid")
    zm = tuple(
        _z(propagation.estimate[j] - moments.mean[j], propagation.mean_mcse[j])
        for j in range(m)
    )
    zu = tuple(
        _z(
            propagation.standard_uncertainties[j] - moments.standard_uncertainties[j],
            propagation.u_mcse[j],
        )
        for j in range(m)
    )
    return MomentComparison(zm, zu, max(abs(v) for v in zm), max(abs(v) for v in zu))


# ------------------------------------------------------ interval arithmetic


@_equation("EQ-MEAS-GUM-041")
def _down(x: float, steps: int = 1) -> float:
    """Return ``x`` moved down by ``steps`` units in the last place.

    Args:
        x: A float.
        steps: Number of steps.

    Returns:
        The lowered float.

    References:
        [EQ-MEAS-GUM-041]. No mathematical equation is evaluated.

    """
    for _ in range(steps):
        x = math.nextafter(x, -math.inf)
    return x


@_equation("EQ-MEAS-GUM-041")
def _up(x: float, steps: int = 1) -> float:
    """Return ``x`` moved up by ``steps`` units in the last place.

    Args:
        x: A float.
        steps: Number of steps.

    Returns:
        The raised float.

    References:
        [EQ-MEAS-GUM-041]. No mathematical equation is evaluated.

    """
    for _ in range(steps):
        x = math.nextafter(x, math.inf)
    return x


@dataclass(frozen=True, slots=True)
class Interval:
    """A closed real interval with outward-rounded arithmetic.

    Addition, subtraction, multiplication, division and integer powers
    round the lower end down and the upper end up by one unit in the last
    place, which encloses the exact result because the float operations are
    correctly rounded. The functions :func:`interval_exp`,
    :func:`interval_log`, :func:`interval_sin` and :func:`interval_cos`
    widen by four units in the last place; that margin is a practical choice
    for the platform's libm, not a proven bound. A point interval therefore
    grows by an ulp per operation even when the result is exact.

    Attributes:
        lo: Lower end.
        hi: Upper end, at least ``lo``.

    References:
        [EQ-MEAS-GUM-041]. No mathematical equation is evaluated.

    """

    lo: float
    hi: float

    @_equation("EQ-MEAS-GUM-041")
    def __post_init__(self) -> None:
        """Validate the ends.

        Raises:
            ValueError: If an end is not finite or ``lo > hi``.

        References:
            [EQ-MEAS-GUM-041]. No mathematical equation is evaluated.

        """
        lo = require_finite_real(self.lo, name="lo")
        hi = require_finite_real(self.hi, name="hi")
        if lo > hi:
            raise ValueError("lo must not exceed hi")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    @property
    @_equation("EQ-MEAS-GUM-041")
    def width(self) -> float:
        """Return ``hi - lo``.

        Returns:
            The width.

        References:
            [EQ-MEAS-GUM-041]. The width is evaluated.

        """
        return self.hi - self.lo

    @property
    @_equation("EQ-MEAS-GUM-041")
    def midpoint(self) -> float:
        """Return the midpoint.

        Returns:
            ``lo + (hi - lo) / 2``.

        References:
            [EQ-MEAS-GUM-041]. The midpoint is evaluated.

        """
        return self.lo + (self.hi - self.lo) / 2.0

    @_equation("EQ-MEAS-GUM-041")
    def contains(self, x: float) -> bool:
        """Return whether ``x`` lies in the interval.

        Args:
            x: A real number.

        Returns:
            ``lo <= x <= hi``.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-GUM-041]. No mathematical equation is evaluated.

        """
        known_number(x, "x")
        return self.lo <= x <= self.hi

    @_equation("EQ-MEAS-GUM-042")
    def hull(self, other: Interval) -> Interval:
        """Return the smallest interval holding both.

        Args:
            other: Another interval.

        Returns:
            The convex hull of the union.

        References:
            [EQ-MEAS-GUM-042]. No mathematical equation is evaluated.

        """
        return Interval(min(self.lo, other.lo), max(self.hi, other.hi))

    @_equation("EQ-MEAS-GUM-041")
    def __neg__(self) -> Interval:
        """Return the exact negation.

        Returns:
            ``[-hi, -lo]``.

        References:
            [EQ-MEAS-GUM-041]. The negation is evaluated.

        """
        return Interval(-self.hi, -self.lo)

    @_equation("EQ-MEAS-GUM-041")
    def __add__(self, other: object) -> Interval:
        """Add an interval or a number with outward rounding.

        Args:
            other: Interval or real number.

        Returns:
            An interval enclosing every sum.

        References:
            [EQ-MEAS-GUM-041]. The interval sum is evaluated.

        """
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return _checked(_down(self.lo + o.lo), _up(self.hi + o.hi))

    __radd__ = __add__

    @_equation("EQ-MEAS-GUM-041")
    def __sub__(self, other: object) -> Interval:
        """Subtract an interval or a number with outward rounding.

        Args:
            other: Interval or real number.

        Returns:
            An interval enclosing every difference.

        References:
            [EQ-MEAS-GUM-041]. The interval difference is evaluated.

        """
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return _checked(_down(self.lo - o.hi), _up(self.hi - o.lo))

    @_equation("EQ-MEAS-GUM-041")
    def __rsub__(self, other: object) -> Interval:
        """Subtract this interval from a number.

        Args:
            other: Real number or interval.

        Returns:
            ``other - self``.

        References:
            [EQ-MEAS-GUM-041]. The interval difference is evaluated.

        """
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return o - self

    @_equation("EQ-MEAS-GUM-041")
    def __mul__(self, other: object) -> Interval:
        """Multiply by an interval or a number with outward rounding.

        Args:
            other: Interval or real number.

        Returns:
            An interval enclosing every product.

        References:
            [EQ-MEAS-GUM-041]. The interval product is evaluated.

        """
        o = _coerce(other)
        if o is None:
            return NotImplemented
        p = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return _checked(_down(min(p)), _up(max(p)))

    __rmul__ = __mul__

    @_equation("EQ-MEAS-GUM-041")
    def __truediv__(self, other: object) -> Interval:
        """Divide by an interval or a number with outward rounding.

        Args:
            other: Interval or real number whose range excludes zero.

        Returns:
            An interval enclosing every quotient.

        Raises:
            ValueError: If the divisor contains zero.

        References:
            [EQ-MEAS-GUM-041]. The interval quotient is evaluated.

        """
        o = _coerce(other)
        if o is None:
            return NotImplemented
        if o.lo <= 0.0 <= o.hi:
            raise ValueError("the divisor interval contains zero")
        q = (self.lo / o.lo, self.lo / o.hi, self.hi / o.lo, self.hi / o.hi)
        return _checked(_down(min(q)), _up(max(q)))

    @_equation("EQ-MEAS-GUM-041")
    def __rtruediv__(self, other: object) -> Interval:
        """Divide a number by this interval.

        Args:
            other: Real number or interval.

        Returns:
            ``other / self``.

        Raises:
            ValueError: If this interval contains zero.

        References:
            [EQ-MEAS-GUM-041]. The interval quotient is evaluated.

        """
        o = _coerce(other)
        if o is None:
            return NotImplemented
        return o / self

    @_equation("EQ-MEAS-GUM-041")
    def __pow__(self, n: int) -> Interval:
        """Raise to an integer power.

        An even power of an interval that straddles zero has lower end 0.

        Args:
            n: Integer exponent; a negative exponent needs a divisor
                interval that excludes zero.

        Returns:
            An interval enclosing ``x ** n`` for every ``x`` in it.

        Raises:
            TypeError: If ``n`` is not an integer.
            ValueError: If a negative power meets an interval holding zero.

        References:
            [EQ-MEAS-GUM-041]. The interval power is evaluated.

        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError("the exponent must be an integer")
        if n < 0:
            return 1.0 / (self ** (-n))
        if n == 0:
            return Interval(1.0, 1.0)
        a, b = self.lo**n, self.hi**n
        if n % 2 == 1:
            return _checked(_down(a), _up(b))
        if self.lo >= 0.0:
            return _checked(_down(a), _up(b))
        if self.hi <= 0.0:
            return _checked(_down(b), _up(a))
        return _checked(0.0, _up(max(a, b)))


@_equation("EQ-MEAS-GUM-041")
def _coerce(value: object) -> Interval | None:
    """Return a point interval for a real number, or ``None``.

    Args:
        value: An interval, a real number or anything else.

    Returns:
        The interval, a point interval, or ``None`` for other types.

    References:
        [EQ-MEAS-GUM-041]. No mathematical equation is evaluated.

    """
    if isinstance(value, Interval):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return Interval(float(value), float(value))


@_equation("EQ-MEAS-GUM-041")
def _checked(lo: float, hi: float) -> Interval:
    """Build an interval, refusing an overflow to infinity.

    Args:
        lo: Lower end.
        hi: Upper end.

    Returns:
        The interval.

    Raises:
        ValueError: If an end is not finite.

    References:
        [EQ-MEAS-GUM-041]. No mathematical equation is evaluated.

    """
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("interval arithmetic overflowed")
    return Interval(lo, hi)


@_equation("EQ-MEAS-GUM-041")
def _as_interval(value: object, name: str = "x") -> Interval:
    """Return an interval for an interval or a real number.

    Args:
        value: Interval or real.
        name: Argument name for messages.

    Returns:
        The interval.

    Raises:
        TypeError: If ``value`` is neither.

    References:
        [EQ-MEAS-GUM-041]. No mathematical equation is evaluated.

    """
    out = _coerce(value)
    if out is None:
        raise TypeError(f"{name} must be an Interval or a real number")
    return out


@_equation("EQ-MEAS-GUM-041")
@_scientific_method("uncertis.interval_abs", operation="uq.interval.absolute_value")
def interval_abs(x: Interval | float) -> Interval:
    """Return the exact range of ``|x|``.

    Args:
        x: Interval or real.

    Returns:
        ``[0, max |.|]`` if ``x`` straddles zero, else the ordered ends.

    Equation:
        [EQ-MEAS-GUM-041].

    References:
        [EQ-MEAS-GUM-041].

    """
    v = _as_interval(x)
    if v.lo >= 0.0:
        return v
    if v.hi <= 0.0:
        return -v
    return Interval(0.0, max(-v.lo, v.hi))


@_equation("EQ-MEAS-GUM-041")
@_scientific_method(
    "uncertis.interval_sqrt", operation="uq.interval.elementary_enclosure"
)
def interval_sqrt(x: Interval | float) -> Interval:
    """Return an enclosure of the square root.

    Args:
        x: Interval or real, nonnegative.

    Returns:
        ``[sqrt(lo), sqrt(hi)]`` rounded outward by one place.

    Raises:
        ValueError: If ``x`` has a negative point.

    Equation:
        [EQ-MEAS-GUM-041].

    References:
        [EQ-MEAS-GUM-041].

    """
    v = _as_interval(x)
    if v.lo < 0.0:
        raise ValueError("the square root needs a nonnegative interval")
    return Interval(max(0.0, _down(math.sqrt(v.lo))), _up(math.sqrt(v.hi)))


@_equation("EQ-MEAS-GUM-041")
def interval_exp(x: Interval | float) -> Interval:
    """Return an enclosure of the exponential.

    Args:
        x: Interval or real.

    Returns:
        ``[exp(lo), exp(hi)]`` widened by four places, never below 0.

    Equation:
        [EQ-MEAS-GUM-041].

    References:
        [EQ-MEAS-GUM-041].

    """
    v = _as_interval(x)
    return _checked(max(0.0, _down(math.exp(v.lo), _ULPS)), _up(math.exp(v.hi), _ULPS))


@_equation("EQ-MEAS-GUM-041")
@_scientific_method(
    "uncertis.interval_log", operation="uq.interval.elementary_enclosure"
)
def interval_log(x: Interval | float) -> Interval:
    """Return an enclosure of the natural logarithm.

    Args:
        x: Interval or real, positive.

    Returns:
        ``[log(lo), log(hi)]`` widened by four places.

    Raises:
        ValueError: If ``x`` has a non-positive point.

    Equation:
        [EQ-MEAS-GUM-041].

    References:
        [EQ-MEAS-GUM-041].

    """
    v = _as_interval(x)
    if not v.lo > 0.0:
        raise ValueError("the logarithm needs a positive interval")
    return Interval(_down(math.log(v.lo), _ULPS), _up(math.log(v.hi), _ULPS))


@_equation("EQ-MEAS-GUM-041")
def _periodic_range(
    v: Interval, fn: Callable[[float], float], shift: float
) -> Interval:
    """Return an enclosure of ``sin`` or ``cos`` over an interval.

    Args:
        v: The interval.
        fn: ``math.sin`` or ``math.cos``.
        shift: Position of the first extremum, ``pi / 2`` for the sine and
            ``0`` for the cosine; the extrema are at ``shift + k pi`` with
            value ``(-1)^k``.

    Returns:
        The enclosure, from the end values and every extremum inside a
        slightly enlarged interval.

    References:
        [EQ-MEAS-GUM-041]. The end values are evaluated.

    """
    if v.width >= 2.0 * math.pi:
        return Interval(-1.0, 1.0)
    a, b = fn(v.lo), fn(v.hi)
    lo, hi = min(a, b), max(a, b)
    k_first = math.ceil((v.lo - shift) / math.pi - _PERIOD_SLACK)
    k_last = math.floor((v.hi - shift) / math.pi + _PERIOD_SLACK)
    for k in range(k_first, k_last + 1):
        extremum = -1.0 if k % 2 else 1.0
        lo, hi = min(lo, extremum), max(hi, extremum)
    return Interval(max(-1.0, _down(lo, _ULPS)), min(1.0, _up(hi, _ULPS)))


@_equation("EQ-MEAS-GUM-041")
@_scientific_method("uncertis.interval_sin", operation="uq.interval.elementary_range")
def interval_sin(x: Interval | float) -> Interval:
    """Return an enclosure of the sine.

    Args:
        x: Interval or real.

    Returns:
        The range from the end values and the extrema inside, widened by
        four places and kept in ``[-1, 1]``.

    Equation:
        [EQ-MEAS-GUM-041].

    References:
        [EQ-MEAS-GUM-041].

    """
    return _periodic_range(_as_interval(x), math.sin, math.pi / 2.0)


@_equation("EQ-MEAS-GUM-041")
@_scientific_method("uncertis.interval_cos", operation="uq.interval.elementary_range")
def interval_cos(x: Interval | float) -> Interval:
    """Return an enclosure of the cosine.

    Args:
        x: Interval or real.

    Returns:
        The range from the end values and the extrema inside, widened by
        four places and kept in ``[-1, 1]``.

    Equation:
        [EQ-MEAS-GUM-041].

    References:
        [EQ-MEAS-GUM-041].

    """
    return _periodic_range(_as_interval(x), math.cos, 0.0)


@_equation("EQ-MEAS-GUM-041")
def _box(box: Sequence[Interval | tuple[float, float]]) -> tuple[Interval, ...]:
    """Normalise a box of input intervals.

    Args:
        box: Intervals or ``(lo, hi)`` pairs, one per input.

    Returns:
        The box as a tuple of intervals.

    Raises:
        ValueError: If the box is empty.

    References:
        [EQ-MEAS-GUM-041]. No mathematical equation is evaluated.

    """
    out = tuple(v if isinstance(v, Interval) else Interval(*v) for v in box)
    if not out:
        raise ValueError("the box needs at least one input")
    return out


@dataclass(frozen=True, slots=True)
class IntervalEnclosure:
    """An enclosure of the range of a measurement function over a box.

    Attributes:
        lower: Lower end of the enclosure; the minimum is at least this.
        upper: Upper end of the enclosure; the maximum is at most this.
        inner_lower: A value at least the minimum (the best point value
            found), or ``None`` for the natural extension.
        inner_upper: A value at most the maximum, or ``None``.
        method: ``"natural"``, ``"monotone"`` or ``"branch_and_bound"``.
        evaluations: Calls of the function.
        boxes: Boxes still open when the search stopped.
        converged: Whether the stated tolerance was reached (always true
            for the exact methods).

    References:
        [EQ-MEAS-GUM-041], [EQ-MEAS-GUM-042]. No mathematical equation is
        evaluated.

    """

    lower: float
    upper: float
    inner_lower: float | None
    inner_upper: float | None
    method: str
    evaluations: int
    boxes: int
    converged: bool

    @property
    @_equation("EQ-MEAS-GUM-041")
    def width(self) -> float:
        """Return ``upper - lower``.

        Returns:
            The width of the enclosure.

        References:
            [EQ-MEAS-GUM-041]. The width is evaluated.

        """
        return self.upper - self.lower


@_equation("EQ-MEAS-GUM-041")
@_scientific_method(
    "uncertis.natural_extension", operation="uq.interval.range_enclosure"
)
def natural_extension(
    f: Callable[[Sequence[Interval]], Interval | float],
    box: Sequence[Interval | tuple[float, float]],
) -> IntervalEnclosure:
    """Evaluate a function on interval inputs (natural interval extension).

    The function is written with the operators of :class:`Interval` and the
    ``interval_*`` functions; the result encloses its range over the box.
    It can be wide when an input occurs more than once (the dependency
    problem), which :func:`refine_range` reduces.

    Args:
        f: Function of a sequence of intervals.
        box: One interval per input.

    Returns:
        The enclosure with ``method="natural"``.

    Raises:
        ValueError: If the box is empty.

    Equation:
        [EQ-MEAS-GUM-041].

    References:
        [EQ-MEAS-GUM-041]; derived here (inclusion property of the
        interval operations).

    """
    out = _as_interval(f(_box(box)), "f(box)")
    return IntervalEnclosure(out.lo, out.hi, None, None, "natural", 1, 1, True)


@_equation("EQ-MEAS-GUM-042")
@_scientific_method(
    "uncertis.monotone_range", operation="uq.interval.range_of_monotone_function"
)
def monotone_range(
    f: Callable[[Sequence[float]], float],
    box: Sequence[Interval | tuple[float, float]],
    increasing: Sequence[int],
) -> IntervalEnclosure:
    """Return the exact range of a function that is monotone in every input.

    Args:
        f: Function of a sequence of floats.
        box: One interval per input.
        increasing: ``+1`` for an input the function increases with, ``-1``
            for one it decreases with, ``0`` for one it does not depend on.

    Returns:
        The range ``[f(lower corner), f(upper corner)]`` with
        ``method="monotone"`` and two evaluations. The monotonicity is the
        caller's claim; :func:`monotonicity_violations` looks for a
        counterexample.

    Raises:
        ValueError: If the sizes disagree or a direction is not -1, 0 or 1.

    Equation:
        [EQ-MEAS-GUM-042].

    References:
        [EQ-MEAS-GUM-042]; derived here.

    """
    b = _box(box)
    if len(increasing) != len(b) or any(d not in (-1, 0, 1) for d in increasing):
        raise ValueError("increasing needs one of -1, 0, 1 per input")
    low = [v.hi if d < 0 else v.lo for v, d in zip(b, increasing, strict=True)]
    high = [v.lo if d < 0 else v.hi for v, d in zip(b, increasing, strict=True)]
    lo, hi = float(f(low)), float(f(high))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("f returned a non-finite value")
    return IntervalEnclosure(lo, hi, lo, hi, "monotone", 2, 1, True)


@_equation("EQ-MEAS-GUM-042")
@_scientific_method(
    "uncertis.monotonicity_violations", operation="uq.monotone.violation_search"
)
def monotonicity_violations(
    f: Callable[[Sequence[float]], float],
    box: Sequence[Interval | tuple[float, float]],
    increasing: Sequence[int],
    *,
    points: int = 9,
    settings: int = 50,
    seed: int | RandomStream = 0,
) -> tuple[int, ...]:
    """Look for a counterexample to a claimed monotonicity.

    For each input with a nonzero direction the function is scanned over
    ``points`` equally spaced values with the other inputs at ``settings``
    seeded random points of the box; a step against the claimed direction
    beyond rounding is a violation. This is a search, not a proof: finding
    nothing does not establish monotonicity.

    Args:
        f: Function of a sequence of floats.
        box: One interval per input.
        increasing: Claimed directions, as in :func:`monotone_range`.
        points: Scan points per input, at least 2.
        settings: Random settings of the other inputs.
        seed: Root seed or stream.

    Returns:
        The sorted indices of inputs with a detected violation.

    Raises:
        ValueError: If an argument is invalid.

    Equation:
        [EQ-MEAS-GUM-042].

    References:
        [EQ-MEAS-GUM-042]; derived here.

    """
    b = _box(box)
    if len(increasing) != len(b) or any(d not in (-1, 0, 1) for d in increasing):
        raise ValueError("increasing needs one of -1, 0, 1 per input")
    if points < 2 or settings < 1:
        raise ValueError("points must be at least 2 and settings at least 1")
    generator = resolve_stream(seed).child("monotone").generator()
    bad: set[int] = set()
    for axis, direction in enumerate(increasing):
        if direction == 0:
            continue
        for _ in range(settings):
            x = [v.lo + v.width * generator.random() for v in b]
            previous: float | None = None
            for i in range(points):
                x[axis] = b[axis].lo + b[axis].width * i / (points - 1)
                value = finite_real(f(x), "f")
                if previous is not None:
                    tol = 1e-12 * max(1.0, abs(value), abs(previous))
                    if direction * (value - previous) < -tol:
                        bad.add(axis)
                previous = value
    return tuple(sorted(bad))


@_equation("EQ-MEAS-GUM-042")
def _split(box: tuple[Interval, ...]) -> tuple[tuple[Interval, ...], ...] | None:
    """Bisect a box along its widest input.

    Args:
        box: The box.

    Returns:
        Two boxes, or ``None`` when the widest side cannot be split.

    References:
        [EQ-MEAS-GUM-042]. No mathematical equation is evaluated.

    """
    axis = max(range(len(box)), key=lambda i: box[i].width)
    side = box[axis]
    mid = side.midpoint
    if not side.lo < mid < side.hi:
        return None
    left = box[:axis] + (Interval(side.lo, mid),) + box[axis + 1 :]
    right = box[:axis] + (Interval(mid, side.hi),) + box[axis + 1 :]
    return left, right


@_equation("EQ-MEAS-GUM-042")
def _minimise(
    f: Callable[[Sequence[Interval]], Interval | float],
    box: tuple[Interval, ...],
    tolerance: float,
    max_evaluations: int,
) -> tuple[float, float, int, int, bool]:
    """Branch and bound for a certified lower bound of the minimum.

    Args:
        f: Interval-valued function.
        box: The root box.
        tolerance: Stop when the best point value exceeds the smallest
            lower bound by at most this.
        max_evaluations: Budget of calls of ``f``.

    Returns:
        ``(lower bound, best upper bound, evaluations, open boxes,
        converged)``: the minimum lies in ``[lower, upper]``.

    References:
        [EQ-MEAS-GUM-042]; derived here.

    """

    def point(b: tuple[Interval, ...]) -> float:
        """Return a rigorous upper bound of ``f`` at the midpoint.

        Args:
            b: A box.

        Returns:
            The upper end of the point evaluation.

        References:
            [EQ-MEAS-GUM-042]. The midpoint evaluation is computed.

        """
        mids = tuple(Interval(v.midpoint, v.midpoint) for v in b)
        return _as_interval(f(mids), "f(point)").hi

    evaluations = 2
    root = _as_interval(f(box), "f(box)")
    best = point(box)
    counter = 0
    heap: list[tuple[float, int, tuple[Interval, ...]]] = [(root.lo, counter, box)]
    converged = False
    while heap:
        lowest = heap[0][0]
        if best - lowest <= tolerance:
            converged = True
            break
        if evaluations + 4 > max_evaluations:
            break
        _, _, current = heapq.heappop(heap)
        children = _split(current)
        if children is None:
            heapq.heappush(heap, (lowest, counter + 1, current))
            break
        for child in children:
            enclosure = _as_interval(f(child), "f(box)")
            evaluations += 1
            if enclosure.lo > best:
                continue
            best = min(best, point(child))
            evaluations += 1
            counter += 1
            heapq.heappush(heap, (enclosure.lo, counter, child))
    lower = heap[0][0] if heap else best
    return min(lower, best), best, evaluations, len(heap), converged


@_equation("EQ-MEAS-GUM-042")
@_scientific_method("uncertis.refine_range", operation="uq.interval.range_enclosure")
def refine_range(
    f: Callable[[Sequence[Interval]], Interval | float],
    box: Sequence[Interval | tuple[float, float]],
    *,
    tolerance: float = 1e-6,
    max_evaluations: int = 20000,
) -> IntervalEnclosure:
    """Tighten the natural extension by bisection and pruning.

    The box is bisected along its widest input; a sub-box is dropped when
    its lower (upper) bound lies above (below) a point value already found,
    for the minimum (maximum) separately. The union of the remaining
    sub-boxes still encloses the range, so the enclosure stays valid however
    early the search stops; ``converged`` says whether the gap between the
    enclosure end and the best point value reached the tolerance.

    Args:
        f: Function of a sequence of intervals (see
            :func:`natural_extension`).
        box: One interval per input.
        tolerance: Gap between an enclosure end and a point value at which
            an end is accepted.
        max_evaluations: Budget of calls of ``f`` for each end.

    Returns:
        The enclosure with ``method="branch_and_bound"``; the true minimum
        lies in ``[lower, inner_lower]`` and the true maximum in
        ``[inner_upper, upper]``.

    Raises:
        ValueError: If the tolerance is negative or the budget is below 8.

    Equation:
        [EQ-MEAS-GUM-042].

    References:
        [EQ-MEAS-GUM-042]; derived here (inclusion isotonicity and
        subdivision of the box).

    """
    b = _box(box)
    tol = require_finite_real(tolerance, name="tolerance")
    if tol < 0.0:
        raise ValueError("tolerance must be nonnegative")
    count_at_least(max_evaluations, "max_evaluations", 8)

    def negated(boxes: Sequence[Interval]) -> Interval:
        """Return ``-f`` so that the maximum is found as a minimum.

        Args:
            boxes: A box.

        Returns:
            The negated enclosure.

        References:
            [EQ-MEAS-GUM-042]. The negation is evaluated.

        """
        return -_as_interval(f(boxes), "f(box)")

    lo, lo_best, n1, open1, ok1 = _minimise(f, b, tol, max_evaluations)
    neg_lo, neg_best, n2, open2, ok2 = _minimise(negated, b, tol, max_evaluations)
    return IntervalEnclosure(
        lo,
        -neg_lo,
        lo_best,
        -neg_best,
        "branch_and_bound",
        n1 + n2,
        open1 + open2,
        ok1 and ok2,
    )


# ------------------------------------------------------------- p-boxes


@_equation("EQ-MEAS-GUM-043")
def _is_sorted(values: Sequence[float]) -> bool:
    """Return whether a sequence is nondecreasing.

    Args:
        values: Numbers.

    Returns:
        ``True`` if each value is at least its predecessor.

    References:
        [EQ-MEAS-GUM-043]. No mathematical equation is evaluated.

    """
    return all(b >= a for a, b in zip(values, values[1:], strict=False))


@dataclass(frozen=True, slots=True)
class CdfBounds:
    """Bounds of a distribution function at a set of points.

    Attributes:
        points: Evaluation points.
        lower: Lower bound of ``P(Z <= point)``.
        upper: Upper bound of ``P(Z <= point)``.

    References:
        [EQ-MEAS-GUM-043], [EQ-MEAS-GUM-045]. No mathematical equation is
        evaluated.

    """

    points: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PBox:
    """A discretised probability box with ``n`` cells of equal probability.

    Cell ``i`` is the interval ``[lower_i, upper_i]`` with probability
    ``1 / n``: the unknown variable lies, in a stochastic-dominance sense,
    between the variable that takes the value ``lower_i`` and the one that
    takes ``upper_i`` with probability ``1 / n`` each. The two arrays are
    sorted separately. The distribution function ``F`` of the variable
    satisfies ``#{upper_i <= x} / n <= F(x) <= #{lower_i <= x} / n`` for every
    ``x`` that the construction covers (outward discretisation).

    Attributes:
        lower: Sorted left ends (the smaller bounding variable).
        upper: Sorted right ends (the larger bounding variable), with
            ``lower_i <= upper_i``.

    References:
        [EQ-MEAS-GUM-043]. No mathematical equation is evaluated.

    """

    lower: tuple[float, ...]
    upper: tuple[float, ...]

    @_equation("EQ-MEAS-GUM-043")
    def __post_init__(self) -> None:
        """Validate the cells.

        Raises:
            ValueError: If the arrays are empty, of different lengths, not
                sorted, contain NaN or break ``lower_i <= upper_i``.

        References:
            [EQ-MEAS-GUM-043]. No mathematical equation is evaluated.

        """
        lo = tuple(float(v) for v in self.lower)
        hi = tuple(float(v) for v in self.upper)
        if not lo or len(lo) != len(hi):
            raise ValueError("lower and upper need the same positive length")
        if any(math.isnan(v) for v in lo + hi):
            raise ValueError("a cell end is NaN")
        if not (_is_sorted(lo) and _is_sorted(hi)):
            raise ValueError("cell ends must be sorted")
        if any(a > b for a, b in zip(lo, hi, strict=True)):
            raise ValueError("a left end exceeds the matching right end")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)

    @property
    @_equation("EQ-MEAS-GUM-043")
    def n(self) -> int:
        """Return the number of cells.

        Returns:
            ``n``.

        References:
            [EQ-MEAS-GUM-043]. No mathematical equation is evaluated.

        """
        return len(self.lower)

    @_equation("EQ-MEAS-GUM-043")
    def cdf_bounds(self, x: float) -> tuple[float, float]:
        """Return the bounds of the distribution function at ``x``.

        Args:
            x: Evaluation point.

        Returns:
            ``(#{upper_i <= x} / n, #{lower_i <= x} / n)``.

        Raises:
            ValueError: If a number is missing.

        Equation:
            [EQ-MEAS-GUM-043].

        References:
            [EQ-MEAS-GUM-043].

        """
        known_number(x, "x")
        n = self.n
        return bisect_right(self.upper, x) / n, bisect_right(self.lower, x) / n

    @_equation("EQ-MEAS-GUM-043")
    def cdf_table(self, points: Sequence[float]) -> CdfBounds:
        """Return the distribution-function bounds at several points.

        Args:
            points: Evaluation points.

        Returns:
            The bounds as a :class:`CdfBounds`.

        Equation:
            [EQ-MEAS-GUM-043].

        References:
            [EQ-MEAS-GUM-043].

        """
        pts = tuple(float(x) for x in points)
        pairs = [self.cdf_bounds(x) for x in pts]
        return CdfBounds(pts, tuple(p[0] for p in pairs), tuple(p[1] for p in pairs))

    @_equation("EQ-MEAS-GUM-043")
    def quantile_bounds(self, probability: float) -> tuple[float, float]:
        """Return an interval holding the ``p`` quantile of the variable.

        Args:
            probability: Level in ``[0, 1]``.

        Returns:
            ``(lower_k, upper_j)`` with ``k = floor(n p)`` and
            ``j = ceil(n p) - 1``, each moved one cell outward when the
            product is within 1e-9 of an integer.

        Raises:
            ValueError: If the level is outside ``[0, 1]``.

        Equation:
            [EQ-MEAS-GUM-043].

        References:
            [EQ-MEAS-GUM-043]; derived here.

        """
        p = require_finite_real(probability, name="probability")
        if not 0.0 <= p <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        n = self.n
        k = min(n - 1, max(0, math.floor(n * p - 1e-9)))
        j = min(n - 1, max(0, math.ceil(n * p + 1e-9) - 1))
        return self.lower[k], self.upper[j]

    @_equation("EQ-MEAS-GUM-043")
    def mean_bounds(self) -> tuple[float, float]:
        """Return bounds of the mean of the variable.

        Returns:
            The means of the left and the right ends; infinite when an end
            is unbounded.

        Equation:
            [EQ-MEAS-GUM-043].

        References:
            [EQ-MEAS-GUM-043]; derived here (stochastic dominance).

        """
        n = self.n
        return math.fsum(self.lower) / n, math.fsum(self.upper) / n


@_equation("EQ-MEAS-GUM-043")
@_scientific_method(
    "uncertis.pbox_from_quantile_bounds",
    operation="uq.pbox.quantile_bound_discretisation",
)
def pbox_from_quantile_bounds(
    q_small: Callable[[float], float], q_large: Callable[[float], float], n: int
) -> PBox:
    """Discretise the p-box between two quantile functions.

    ``q_small`` is the quantile function of the stochastically smaller
    bounding law (its distribution function is the upper bound ``F_up``) and
    ``q_large`` that of the larger one (``F_lo``). The cells are
    ``[q_small(i / n), q_large((i + 1) / n)]`` for ``i = 0, .., n - 1``;
    the end levels 0 and 1 may return infinities.

    Args:
        q_small: Quantile function of the smaller law.
        q_large: Quantile function of the larger law, at least ``q_small``.
        n: Number of cells, at least 1.

    Returns:
        The :class:`PBox`.

    Raises:
        ValueError: If ``n`` is invalid or the quantile functions are not
            nondecreasing or not ordered.

    Equation:
        [EQ-MEAS-GUM-043].

    References:
        [EQ-MEAS-GUM-043]; derived here: with ``F_lo <= F <= F_up`` the
        counts ``floor(n F_lo(x)) / n`` and ``(floor(n F_up(x)) + 1) / n``
        bound ``F(x)`` from below and above.

    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    lower = tuple(float(q_small(i / n)) for i in range(n))
    upper = tuple(float(q_large((i + 1) / n)) for i in range(n))
    if not (_is_sorted(lower) and _is_sorted(upper)):
        raise ValueError("the quantile functions must be nondecreasing")
    return PBox(lower, upper)


@_equation("EQ-MEAS-GUM-043")
def pbox_from_law(law: Any, n: int) -> PBox:
    """Discretise a precisely known law (both bounds equal).

    Args:
        law: A distribution with ``quantile``.
        n: Number of cells.

    Returns:
        The :class:`PBox`.

    Raises:
        ValueError: If ``n`` is invalid.

    Equation:
        [EQ-MEAS-GUM-043].

    References:
        [EQ-MEAS-GUM-043].

    """
    return pbox_from_quantile_bounds(law.quantile, law.quantile, n)


@_equation("EQ-MEAS-GUM-043")
@_scientific_method("uncertis.pbox_envelope", operation="uq.pbox.family_envelope")
def pbox_envelope(laws: Sequence[Any], n: int) -> PBox:
    """Discretise the envelope of a finite family of laws.

    The bounds are the pointwise minimum and maximum of the distribution
    functions, which for quantile functions are the pointwise smallest and
    largest quantile. A parameter that varies over an interval needs a
    family fine enough for the caller's purpose; the result is exact for
    the laws given only.

    Args:
        laws: Distributions with ``quantile``.
        n: Number of cells.

    Returns:
        The :class:`PBox`.

    Raises:
        ValueError: If no law is given or ``n`` is invalid.

    Equation:
        [EQ-MEAS-GUM-043].

    References:
        [EQ-MEAS-GUM-043].

    """
    family = tuple(laws)
    if not family:
        raise ValueError("at least one law is required")
    return pbox_from_quantile_bounds(
        lambda p: min(law.quantile(p) for law in family),
        lambda p: max(law.quantile(p) for law in family),
        n,
    )


@_equation("EQ-MEAS-GUM-043")
@_scientific_method(
    "uncertis.pbox_from_interval", operation="uq.pbox.vacuous_from_interval"
)
def pbox_from_interval(lo: float, hi: float, n: int) -> PBox:
    """Return the vacuous p-box of a variable known only to lie in ``[lo, hi]``.

    Args:
        lo: Lower end.
        hi: Upper end, at least ``lo``.
        n: Number of cells.

    Returns:
        A :class:`PBox` whose every cell is ``[lo, hi]``.

    Raises:
        ValueError: If the ends or ``n`` are invalid.

    Equation:
        [EQ-MEAS-GUM-043].

    References:
        [EQ-MEAS-GUM-043]; the roadmap asks that bounds-only knowledge is
        not turned into a uniform law.

    """
    a = require_finite_real(lo, name="lo")
    b = require_finite_real(hi, name="hi")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if a > b:
        raise ValueError("lo must not exceed hi")
    return PBox((a,) * n, (b,) * n)


@_equation("EQ-MEAS-GUM-043")
@_scientific_method("uncertis.pbox_condense", operation="uq.pbox.condense_cells")
def pbox_condense(box: PBox, cells: int) -> PBox:
    """Reduce the number of cells, keeping the bounds outward.

    Args:
        box: The p-box.
        cells: New number of cells, between 1 and ``box.n``.

    Returns:
        A :class:`PBox` with ``cells`` cells: the new left end ``j`` is the
        old left end at level ``j / cells`` and the right end the old one at
        level ``(j + 1) / cells`` rounded outward.

    Raises:
        ValueError: If ``cells`` is out of range.

    Equation:
        [EQ-MEAS-GUM-043].

    References:
        [EQ-MEAS-GUM-043]; derived here.

    """
    n = box.n
    if isinstance(cells, bool) or not isinstance(cells, int) or not 1 <= cells <= n:
        raise ValueError("cells must be an integer between 1 and n")
    lower = tuple(box.lower[(j * n) // cells] for j in range(cells))
    upper = tuple(box.upper[-(-((j + 1) * n) // cells) - 1] for j in range(cells))
    return PBox(lower, upper)


@_equation("EQ-MEAS-GUM-043")
@_scientific_method("uncertis.pbox_negate", operation="uq.pbox.negation")
def pbox_negate(box: PBox) -> PBox:
    """Return the p-box of ``-X``.

    Args:
        box: The p-box of ``X``.

    Returns:
        ``-X`` has the left ends ``-upper`` and the right ends ``-lower``,
        reversed to keep them sorted.

    Equation:
        [EQ-MEAS-GUM-043].

    References:
        [EQ-MEAS-GUM-043].

    """
    return PBox(
        tuple(-v for v in reversed(box.upper)), tuple(-v for v in reversed(box.lower))
    )


@_equation("EQ-MEAS-GUM-044")
def _paired(x: PBox, y: PBox, cells: int | None) -> int:
    """Check the size of a pairing of two p-boxes.

    Args:
        x: First p-box.
        y: Second p-box.
        cells: Requested number of cells of the result or ``None``.

    Returns:
        The number of pairs.

    Raises:
        ValueError: If the pairing is too large or ``cells`` is invalid.

    References:
        [EQ-MEAS-GUM-044]. No mathematical equation is evaluated.

    """
    pairs = x.n * y.n
    if pairs > _MAX_CELLS:
        raise ValueError(
            f"{pairs} cell pairs exceed {_MAX_CELLS}; condense the operands first"
        )
    if cells is not None and (
        isinstance(cells, bool) or not isinstance(cells, int) or not 1 <= cells <= pairs
    ):
        raise ValueError("cells must be an integer between 1 and the number of pairs")
    return pairs


@_equation("EQ-MEAS-GUM-044")
@_scientific_method("uncertis.pbox_sum", operation="uq.pbox.independent_sum")
def pbox_sum(x: PBox, y: PBox, *, cells: int | None = None) -> PBox:
    """Bound ``X + Y`` for independent ``X`` and ``Y``.

    Every pair of cells has probability ``1 / (n_x n_y)`` and gives the cell
    ``[a_i + c_j, b_i + d_j]``. For any independent pair whose distribution
    functions lie in the two p-boxes, the distribution function of the sum
    lies between the two bounds returned.

    Args:
        x: P-box of ``X``.
        y: P-box of ``Y``.
        cells: Condense the result to this many cells (all pairs if
            ``None``).

    Returns:
        The p-box of the sum.

    Raises:
        ValueError: If the pairing is too large or an end would be NaN.

    Equation:
        [EQ-MEAS-GUM-044].

    References:
        [EQ-MEAS-GUM-044]; derived here: the sum is nondecreasing in both
        arguments, so stochastic dominance of ``X`` and ``Y`` by the
        bounding variables carries over to independent sums.

    """
    _paired(x, y, cells)
    lo = sorted(a + c for a in x.lower for c in y.lower)
    hi = sorted(b + d for b in x.upper for d in y.upper)
    if any(math.isnan(v) for v in lo + hi):
        raise ValueError("the sum of opposite infinite ends is undefined")
    out = PBox(tuple(lo), tuple(hi))
    return out if cells is None else pbox_condense(out, cells)


@_equation("EQ-MEAS-GUM-044")
@_scientific_method("uncertis.pbox_product", operation="uq.pbox.independent_product")
def pbox_product(x: PBox, y: PBox, *, cells: int | None = None) -> PBox:
    """Bound ``X Y`` for independent ``X`` and ``Y``.

    Every pair of cells gives the interval product of
    ``[a_i, b_i]`` and ``[c_j, d_j]`` (minimum and maximum of the four end
    products). For nonnegative variables this is ``[a_i c_j, b_i d_j]``.

    Args:
        x: P-box of ``X``, with finite ends.
        y: P-box of ``Y``, with finite ends.
        cells: Condense the result to this many cells (all pairs if
            ``None``).

    Returns:
        The p-box of the product.

    Raises:
        ValueError: If an end is infinite or the pairing is too large.

    Equation:
        [EQ-MEAS-GUM-044].

    References:
        [EQ-MEAS-GUM-044]; derived here (random-set independence with the
        interval product of each pair of cells).

    """
    _paired(x, y, cells)
    ends = x.lower + x.upper + y.lower + y.upper
    if not all(math.isfinite(v) for v in ends):
        raise ValueError("the product needs finite cell ends")
    lo: list[float] = []
    hi: list[float] = []
    for a, b in zip(x.lower, x.upper, strict=True):
        for c, d in zip(y.lower, y.upper, strict=True):
            p = (a * c, a * d, b * c, b * d)
            lo.append(min(p))
            hi.append(max(p))
    lo.sort()
    hi.sort()
    out = PBox(tuple(lo), tuple(hi))
    return out if cells is None else pbox_condense(out, cells)


# ------------------------------------------------------------- Frechet


@_equation("EQ-MEAS-GUM-045")
def _candidates(breaks: Sequence[float]) -> list[float]:
    """Return one point in every constant piece of a set of step functions.

    Args:
        breaks: Finite breakpoints.

    Returns:
        The breakpoints, the midpoints between neighbours and a point
        beyond each end; every constant piece of the step functions (and
        every breakpoint) contains one of them.

    References:
        [EQ-MEAS-GUM-045]. No mathematical equation is evaluated.

    """
    pts = sorted(set(breaks))
    if not pts:
        return [0.0]
    out = list(pts)
    out.extend(0.5 * (a + b) for a, b in zip(pts, pts[1:], strict=False))
    out.append(pts[0] - 1.0)
    out.append(pts[-1] + 1.0)
    return out


@_equation("EQ-MEAS-GUM-045")
def _partner(s: float, t: float, *, product: bool, up: bool) -> float:
    """Return ``s - t`` or ``s / t`` rounded outward only if it is inexact.

    Args:
        s: Threshold.
        t: Point of the first variable.
        product: Quotient instead of difference.
        up: Round up (for the upper bound) instead of down.

    Returns:
        The float result when it is exact, else its neighbour in the
        direction that keeps the Frechet bound valid.

    References:
        [EQ-MEAS-GUM-045]. The difference or quotient is evaluated.

    """
    if product:
        q = s / t
        exact = Fraction(q) * Fraction(t) == Fraction(s)
    else:
        q = s - t
        exact = math.fsum((s, -t, -q)) == 0.0
    if exact:
        return q
    return _up(q) if up else _down(q)


@_equation("EQ-MEAS-GUM-045")
def _frechet_sum(x: PBox, y: PBox, s: float) -> tuple[float, float]:
    """Return the Frechet bounds of ``P(X + Y <= s)`` for p-box marginals.

    Args:
        x: P-box of ``X``.
        y: P-box of ``Y``.
        s: Threshold.

    Returns:
        ``(lower, upper)``: ``sup_t max(0, F_lo(t) + G_lo(s - t) - 1)`` and
        ``inf_t min(1, F_up(t) + G_up(s - t))`` over the constant pieces.

    References:
        [EQ-MEAS-GUM-045]. The bounds are evaluated.

    """
    nx, ny = x.n, y.n
    lower = 0.0
    for t in _candidates(
        [v for v in x.upper if math.isfinite(v)]
        + [s - v for v in y.upper if math.isfinite(v)]
    ):
        g = bisect_right(y.upper, _partner(s, t, product=False, up=False)) / ny
        lower = max(lower, bisect_right(x.upper, t) / nx + g - 1.0)
    upper = 1.0
    for t in _candidates(
        [v for v in x.lower if math.isfinite(v)]
        + [s - v for v in y.lower if math.isfinite(v)]
    ):
        g = bisect_right(y.lower, _partner(s, t, product=False, up=True)) / ny
        upper = min(upper, bisect_right(x.lower, t) / nx + g)
    return lower, upper


@_equation("EQ-MEAS-GUM-045")
def _frechet_product(x: PBox, y: PBox, s: float) -> tuple[float, float]:
    """Return the Frechet bounds of ``P(X Y <= s)`` for nonnegative variables.

    Args:
        x: P-box of ``X`` with nonnegative ends.
        y: P-box of ``Y`` with nonnegative ends.
        s: Threshold.

    Returns:
        ``(lower, upper)``; for ``s < 0`` both are 0.

    References:
        [EQ-MEAS-GUM-045]. The bounds are evaluated.

    """
    nx, ny = x.n, y.n
    if s < 0.0:
        return 0.0, 0.0
    f0, g0 = bisect_right(x.upper, 0.0) / nx, bisect_right(y.upper, 0.0) / ny
    lower = max(f0, g0)
    if s == 0.0:
        return lower, min(
            1.0, bisect_right(x.lower, 0.0) / nx + bisect_right(y.lower, 0.0) / ny
        )

    def pieces(a: PBox, b: PBox) -> list[float]:
        """Return test points for the pieces of ``F(t)`` and ``G(s / t)``.

        Args:
            a: The p-box in ``t``.
            b: The p-box in ``s / t``.

        Returns:
            Positive test points.

        References:
            [EQ-MEAS-GUM-045]. No mathematical equation is evaluated.

        """
        brk = [v for v in a.upper + a.lower if 0.0 < v < math.inf]
        brk += [s / v for v in b.upper + b.lower if 0.0 < v < math.inf]
        pts = _candidates(brk)
        positive = [t for t in pts if t > 0.0]
        floor = min(brk) / 2.0 if brk else 1.0
        return positive + [floor]

    for t in pieces(x, y):
        g = bisect_right(y.upper, _partner(s, t, product=True, up=False)) / ny
        lower = max(lower, bisect_right(x.upper, t) / nx + g - 1.0)
    upper = 1.0
    for t in pieces(x, y):
        g = bisect_right(y.lower, _partner(s, t, product=True, up=True)) / ny
        upper = min(upper, bisect_right(x.lower, t) / nx + g)
    return lower, upper


@_equation("EQ-MEAS-GUM-045")
@_scientific_method(
    "uncertis.frechet_cdf_bounds", operation="uq.pbox.dependence_free_bounds"
)
def frechet_cdf_bounds(
    x: PBox, y: PBox, points: Sequence[float], *, operation: str = "sum"
) -> CdfBounds:
    """Bound the distribution function of ``X + Y`` or ``X Y`` under any dependence.

    For every ``t``, ``F_Z(s) >= F(t) + G(s - t) - 1`` and
    ``F_Z(s) <= F(t) + G(s - t)`` (sum), and the same with ``G(s / t)`` for
    the product of nonnegative variables, whatever the dependence between
    ``X`` and ``Y``. The bounds use the lower bounds of the p-box
    distribution functions for the lower bound and the upper bounds for the
    upper one, and the supremum or infimum over ``t`` is taken exactly over
    the finitely many constant pieces of the discretised functions.

    Args:
        x: P-box of ``X``.
        y: P-box of ``Y``.
        points: Thresholds ``s``.
        operation: ``"sum"`` or ``"product"`` (nonnegative ends only).

    Returns:
        The bounds at each threshold; they enclose the independence bounds
        of :func:`pbox_sum` and :func:`pbox_product`.

    Raises:
        ValueError: If the operation is unknown or a product operand has a
            negative end.

    Equation:
        [EQ-MEAS-GUM-045].

    References:
        [EQ-MEAS-GUM-045]; derived here from the Frechet inequalities
        ``P(A and B) >= P(A) + P(B) - 1`` and
        ``P(A or B) <= P(A) + P(B)``.

    """
    if operation not in ("sum", "product"):
        raise ValueError("operation must be 'sum' or 'product'")
    if operation == "product" and (x.lower[0] < 0.0 or y.lower[0] < 0.0):
        raise ValueError("the product bounds need nonnegative operands")
    pts = tuple(float(s) for s in points)
    fn = _frechet_sum if operation == "sum" else _frechet_product
    pairs = [fn(x, y, s) for s in pts]
    return CdfBounds(pts, tuple(p[0] for p in pairs), tuple(p[1] for p in pairs))
