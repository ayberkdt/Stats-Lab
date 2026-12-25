"""Posterior of a location for triangular and arcsine readings and a t prior.

Readings ``x_i = mu + a e_i`` carry independent errors ``e_i`` with a
standardized law on ``[-1, 1]`` and a known half-width ``a``: the symmetric
triangular law ``1 - |e|`` or the arcsine (U-shaped) law
``1 / (pi sqrt(1 - e^2))``. Every reading must lie in ``[mu - a, mu + a]``, so
the likelihood of ``mu`` lives on the intersection of the supports,
``(max x - a, min x + a)``, the same interval as for rectangular readings
[EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101]. Inside it the likelihood is a product
of ``n`` factors; the posterior is integrated by adaptive Gauss-Legendre
panels in a variable that removes the end-point singularities of the arcsine
law [EQ-MEAS-GUM-104].

The location prior may be flat, normal (:class:`LocationPrior` of the
existing module) or a Student ``t`` prior with a location, a scale and
degrees of freedom. The same engine gives the posterior for the readings of
:mod:`uncertis.uq.bayesian.nonnormal` (Student ``t``, Laplace and
rectangular, known scale) with any of the three priors [EQ-MEAS-GUM-102]. As
the prior scale grows the posterior tends to the flat-prior posterior and as
the degrees of freedom grow to the normal-prior posterior; the rates are
those of EQ-MEAS-GUM-103. A moment that does not exist is ``None``.

References:
    [EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102],
    [EQ-MEAS-GUM-103], [EQ-MEAS-GUM-104].

"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from statistics import median

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import known_number
from uncertis.uq.bayesian.nonnormal import ErrorLaw, LocationPrior
from uncertis.uq.bayesian.scale_priors import gauss_legendre_rule

__all__ = [
    "ReadingLaw",
    "ReadingPosterior",
    "StudentTLocationPrior",
    "arcsine_reading_law",
    "arcsine_posterior",
    "laplace_reading_law",
    "reading_law",
    "reading_posterior",
    "rectangular_reading_law",
    "student_t_reading_law",
    "student_t_location_prior",
    "triangular_reading_law",
    "triangular_posterior",
]

_KINDS = ("triangular", "arcsine", "student-t", "laplace", "rectangular")
_BOUNDED = ("triangular", "arcsine", "rectangular")
_ORDER = 8
_REL_TOL = 1e-13
_MAX_SPLITS = 44
_W_CAP = 300.0
_DROP_NATS = 40.0
_NEWTON_STEPS = 60


@dataclass(frozen=True)
class ReadingLaw:
    """Standardized law of one reading error.

    Args:
        kind: ``triangular``, ``arcsine``, ``student-t``, ``laplace`` or
            ``rectangular``.
        df: Degrees of freedom of the ``student-t`` law (positive, finite).

    References:
        [EQ-MEAS-GUM-102].

    """

    kind: str
    df: float = math.nan

    @_equation("EQ-MEAS-GUM-102")
    def __post_init__(self) -> None:
        """Validate the kind and the degrees of freedom.

        Raises:
            ValueError: If the kind is unknown or a ``student-t`` law has no
                positive finite ``df``.

        References:
            [EQ-MEAS-GUM-102]. No mathematical equation is evaluated.

        """
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}")
        if self.kind == "student-t" and not (
            require_finite_real(self.df, name="df") > 0.0
        ):
            raise ValueError("df must be positive")


@_equation("EQ-MEAS-GUM-100")
def triangular_reading_law() -> ReadingLaw:
    """Return the symmetric triangular law ``1 - |e|`` on ``[-1, 1]``.

    Returns:
        The law.

    References:
        [EQ-MEAS-GUM-100]. No mathematical equation is evaluated.

    """
    return ReadingLaw("triangular")


@_equation("EQ-MEAS-GUM-101")
def arcsine_reading_law() -> ReadingLaw:
    """Return the arcsine law ``1 / (pi sqrt(1 - e^2))`` on ``(-1, 1)``.

    Returns:
        The law.

    References:
        [EQ-MEAS-GUM-101]. No mathematical equation is evaluated.

    """
    return ReadingLaw("arcsine")


@_equation("EQ-MEAS-GUM-102")
def student_t_reading_law(df: float) -> ReadingLaw:
    """Return the Student ``t`` reading law with ``df`` degrees of freedom.

    Args:
        df: Positive degrees of freedom.

    Returns:
        The law.

    References:
        [EQ-MEAS-GUM-102]. No mathematical equation is evaluated.

    """
    return ReadingLaw("student-t", df)


@_equation("EQ-MEAS-GUM-102")
def laplace_reading_law() -> ReadingLaw:
    """Return the Laplace reading law ``exp(-|e|) / 2``.

    Returns:
        The law.

    References:
        [EQ-MEAS-GUM-102]. No mathematical equation is evaluated.

    """
    return ReadingLaw("laplace")


@_equation("EQ-MEAS-GUM-102")
def rectangular_reading_law() -> ReadingLaw:
    """Return the rectangular reading law on ``[-1, 1]``.

    Returns:
        The law.

    References:
        [EQ-MEAS-GUM-102]. No mathematical equation is evaluated.

    """
    return ReadingLaw("rectangular")


@_equation("EQ-MEAS-GUM-102")
@_scientific_method("uncertis.reading_law", operation="uq.bayesian.error_law")
def reading_law(law: ErrorLaw | ReadingLaw) -> ReadingLaw:
    """Convert a law of the existing module to a :class:`ReadingLaw`.

    Args:
        law: An :class:`ErrorLaw` or a :class:`ReadingLaw`.

    Returns:
        The law of this module.

    References:
        [EQ-MEAS-GUM-102]. No mathematical equation is evaluated.

    """
    if isinstance(law, ReadingLaw):
        return law
    return ReadingLaw(law.kind, law.df)


@dataclass(frozen=True)
class StudentTLocationPrior:
    """Student ``t`` prior of the location.

    The density is proportional to ``(1 + z^2 / df)^(-(df + 1) / 2)`` with
    ``z = (mu - mean) / scale``.

    Args:
        mean: Location of the prior.
        scale: Positive scale of the prior.
        df: Positive degrees of freedom.

    References:
        [EQ-MEAS-GUM-102].

    """

    mean: float
    scale: float
    df: float

    @_equation("EQ-MEAS-GUM-102")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If ``scale`` or ``df`` is not positive and finite.

        References:
            [EQ-MEAS-GUM-102]. No mathematical equation is evaluated.

        """
        require_finite_real(self.mean, name="mean")
        if not require_finite_real(self.scale, name="scale") > 0.0:
            raise ValueError("scale must be positive")
        if not require_finite_real(self.df, name="df") > 0.0:
            raise ValueError("df must be positive")

    @_equation("EQ-MEAS-GUM-102")
    def log_density(self, mu: float) -> float:
        """Return the log prior density at ``mu``, up to a constant.

        Args:
            mu: Location.

        Returns:
            ``-(df + 1) / 2 log(1 + z^2 / df)``.

        References:
            [EQ-MEAS-GUM-102].

        """
        z = (mu - self.mean) / self.scale
        return -0.5 * (self.df + 1.0) * math.log1p(z * z / self.df)


@_equation("EQ-MEAS-GUM-102")
@_scientific_method(
    "uncertis.student_t_location_prior", operation="uq.bayesian.location_prior"
)
def student_t_location_prior(
    mean: float, scale: float, df: float
) -> StudentTLocationPrior:
    """Return a Student ``t`` prior of the location.

    Args:
        mean: Location of the prior.
        scale: Positive scale.
        df: Positive degrees of freedom.

    Returns:
        The prior.

    References:
        [EQ-MEAS-GUM-102]. No mathematical equation is evaluated.

    """
    return StudentTLocationPrior(mean, scale, df)


@lru_cache(maxsize=1)
@_equation("EQ-MEAS-GUM-104")
def _rule() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the cached Gauss-Legendre rule of the module.

    Returns:
        Nodes and weights on ``[-1, 1]``.

    References:
        [EQ-MEAS-GUM-104]. No mathematical equation is evaluated.

    """
    return gauss_legendre_rule(_ORDER)


Vector = tuple[float, ...]


class _Model:
    """Unnormalized posterior of the location in an integration variable.

    References:
        [EQ-MEAS-GUM-104].

    """

    @_equation("EQ-MEAS-GUM-100")
    @_equation("EQ-MEAS-GUM-101")
    @_equation("EQ-MEAS-GUM-102")
    def __init__(
        self,
        xs: tuple[float, ...],
        law: ReadingLaw,
        scale: float,
        prior: LocationPrior | StudentTLocationPrior,
    ) -> None:
        """Validate the model and set the variable and the support.

        Args:
            xs: Readings.
            law: Reading law.
            scale: Known scale or half-width.
            prior: Location prior.

        Raises:
            ValueError: If the half-width does not exceed the half-range, an
                arcsine reading is tied at an extreme (the posterior is then
                not integrable) or the posterior is improper.

        References:
            [EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102].
            No mathematical equation is evaluated.

        """
        self.xs = xs
        self.law = law
        self.sigma = scale
        self.prior = prior
        self.n = len(xs)
        self.xmin, self.xmax = min(xs), max(xs)
        self.bounded = law.kind in _BOUNDED
        self.tail = self._tail_exponent()
        if not self.tail > 1.0:
            raise ValueError("the posterior of the location is improper")
        if self.bounded:
            radius = 0.5 * (self.xmax - self.xmin)
            if not scale > radius:
                raise ValueError(
                    "half_width must exceed the half-range of the readings"
                )
            self.h = scale - radius
            self.lo = self.xmax - scale
            self.hi = self.xmin + scale
            self.centre = 0.5 * (self.lo + self.hi)
            if law.kind == "arcsine" and (
                sum(1 for x in xs if x == self.xmax) > 1
                or sum(1 for x in xs if x == self.xmin) > 1
            ):
                raise ValueError(
                    "tied extreme readings make the arcsine posterior improper"
                )
            self.span = (0.0, math.pi) if law.kind == "arcsine" else (0.0, 1.0)
            self.window = self.span
        else:
            self.h = math.nan
            self.lo, self.hi = -math.inf, math.inf
            self.centre = median(xs)
            self.window = (-_W_CAP, _W_CAP)
            self.span = self.window
        self.ncomp = 1 + (1 if self.tail > 2.0 else 0) + (1 if self.tail > 3.0 else 0)
        self.ref = 0.0

    @_equation("EQ-MEAS-GUM-102")
    def _tail_exponent(self) -> float:
        """Return the exponent ``e`` of the tail ``|mu|^-e`` of the posterior.

        Returns:
            ``n (nu + 1)`` for ``t`` readings, plus ``nu_prior + 1`` for a
            ``t`` prior, ``nu_prior + 1`` for Laplace readings with a ``t``
            prior and infinity otherwise.

        References:
            [EQ-MEAS-GUM-102]. No mathematical equation is evaluated.

        """
        if self.bounded:
            return math.inf
        prior_part = 0.0
        if isinstance(self.prior, StudentTLocationPrior):
            prior_part = self.prior.df + 1.0
        elif self.prior.kind == "normal":
            return math.inf
        if self.law.kind == "student-t":
            return self.n * (self.law.df + 1.0) + prior_part
        return prior_part if prior_part > 0.0 else math.inf

    @_equation("EQ-MEAS-GUM-104")
    def mu_of(self, theta: float) -> float:
        """Return the location at the integration variable ``theta``.

        Args:
            theta: Integration variable.

        Returns:
            The location.

        References:
            [EQ-MEAS-GUM-104]. No mathematical equation is evaluated.

        """
        if not self.bounded:
            return self.centre + self.sigma * math.sinh(theta)
        if self.law.kind == "arcsine":
            return self.lo + 2.0 * self.h * math.sin(0.5 * theta) ** 2
        return self.lo + 2.0 * self.h * theta

    @_equation("EQ-MEAS-GUM-104")
    def theta_of(self, mu: float) -> float:
        """Return the integration variable of the location ``mu``.

        Args:
            mu: Location inside the support.

        Returns:
            The variable.

        References:
            [EQ-MEAS-GUM-104]. No mathematical equation is evaluated.

        """
        if not self.bounded:
            return math.asinh((mu - self.centre) / self.sigma)
        tau = min(1.0, max(0.0, (mu - self.lo) / (2.0 * self.h)))
        if self.law.kind == "arcsine":
            return 2.0 * math.asin(math.sqrt(tau))
        return tau

    @_equation("EQ-MEAS-GUM-104")
    def jacobian(self, theta: float) -> float:
        """Return ``d mu / d theta``.

        Args:
            theta: Integration variable.

        Returns:
            The derivative.

        References:
            [EQ-MEAS-GUM-104]. No mathematical equation is evaluated.

        """
        if not self.bounded:
            return self.sigma * math.cosh(theta)
        if self.law.kind == "arcsine":
            return self.h * math.sin(theta)
        return 2.0 * self.h

    @_equation("EQ-MEAS-GUM-101")
    @_equation("EQ-MEAS-GUM-102")
    def log_g(self, theta: float) -> tuple[float, float]:
        """Return the log integrand and the offset ``mu - centre``.

        Args:
            theta: Integration variable.

        Returns:
            The logarithm of ``posterior(mu(theta)) |d mu / d theta|`` up to
            a constant, with the end-point factors of the arcsine law
            cancelled analytically, and ``mu - centre``.

        Equation:
            [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102].

        References:
            [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102].

        """
        kind = self.law.kind
        if not self.bounded:
            offset = self.sigma * math.sinh(theta)
            mu = self.centre + offset
            total = math.log(self.sigma * math.cosh(theta))
            if kind == "student-t":
                nu = self.law.df
                half = 0.5 * (nu + 1.0)
                for x in self.xs:
                    z = ((x - self.centre) - offset) / self.sigma
                    total -= half * math.log1p(z * z / nu)
            else:
                total -= (
                    math.fsum(abs((x - self.centre) - offset) for x in self.xs)
                    / self.sigma
                )
            return total + self.prior.log_density(mu), offset
        if kind == "arcsine":
            d_lo = 2.0 * self.h * math.sin(0.5 * theta) ** 2
            d_hi = 2.0 * self.h * math.cos(0.5 * theta) ** 2
        else:
            d_lo = 2.0 * self.h * theta
            d_hi = 2.0 * self.h * (1.0 - theta)
        offset = 0.5 * (d_lo - d_hi)
        mu = self.centre + offset
        total = math.log(2.0 * self.h) if kind != "arcsine" else 0.0
        if kind != "rectangular":
            for x in self.xs:
                u = d_lo + (self.xmax - x)
                v = d_hi + (x - self.xmin)
                if kind == "triangular":
                    f = u if mu < x else v
                    if not f > 0.0:
                        return -math.inf, offset
                    total += math.log(f)
                else:
                    if x != self.xmax:
                        total -= 0.5 * math.log(u)
                    if x != self.xmin:
                        total -= 0.5 * math.log(v)
        return total + self.prior.log_density(mu), offset

    @_equation("EQ-MEAS-GUM-104")
    def breakpoints(self) -> list[float]:
        """Return the kinks of the integrand in the integration variable.

        Returns:
            Sorted interior points: the readings for triangular and Laplace
            readings (and the mapped readings of the other free laws, which
            only help the scan).

        References:
            [EQ-MEAS-GUM-104]. No mathematical equation is evaluated.

        """
        if self.law.kind in ("arcsine", "rectangular"):
            return []
        points = {self.theta_of(x) for x in self.xs if self.lo < x < self.hi}
        a, b = self.window
        return sorted(p for p in points if a < p < b)

    @_equation("EQ-MEAS-GUM-104")
    def fun(self, theta: float) -> Vector:
        """Return the integrand and its first two moment integrands.

        Args:
            theta: Integration variable.

        Returns:
            ``(g, g d, g d^2)`` truncated to the existing moments, with the
            reference level removed.

        References:
            [EQ-MEAS-GUM-104].

        """
        lg, offset = self.log_g(theta)
        g = math.exp(lg - self.ref) if lg > -math.inf else 0.0
        out = (g, g * offset, g * offset * offset)
        return out[: self.ncomp]


@_equation("EQ-MEAS-GUM-104")
def _split(
    fun: Callable[[float], Vector], a: float, b: float
) -> tuple[Vector, Vector, Vector]:
    """Return the rule on ``[a, b]`` and on its two halves.

    Args:
        fun: Vector integrand.
        a: Lower end.
        b: Upper end.

    Returns:
        The integrals over the whole interval, the left half and the right
        half.

    Equation:
        [EQ-MEAS-GUM-104].

    References:
        [EQ-MEAS-GUM-104].

    """
    nodes, weights = _rule()

    def rule(lo: float, hi: float) -> Vector:
        """Apply the Gauss-Legendre rule on ``[lo, hi]``.

        Args:
            lo: Lower end.
            hi: Upper end.

        Returns:
            The integral of every component.

        Equation:
            [EQ-MEAS-GUM-104].

        References:
            [EQ-MEAS-GUM-104].

        """
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        acc: list[float] = []
        values = [fun(mid + half * x) for x in nodes]
        for k in range(len(values[0])):
            acc.append(
                half * math.fsum(w * v[k] for w, v in zip(weights, values, strict=True))
            )
        return tuple(acc)

    mid = 0.5 * (a + b)
    return rule(a, b), rule(a, mid), rule(mid, b)


@_equation("EQ-MEAS-GUM-104")
def _adaptive(
    fun: Callable[[float], Vector],
    segments: Sequence[tuple[float, float]],
    width: float,
) -> list[tuple[float, float, Vector]]:
    """Integrate adaptively and return the accepted panels.

    Every segment is cut into panels no wider than ``width``; a panel is
    accepted when the 8-point rule on it and on its two halves agree in every
    component to ``1e-13`` of the sum of the absolute panel integrals, scaled
    by the panel's share of the whole range, and is bisected otherwise.

    Args:
        fun: Vector integrand.
        segments: Pieces of the range between the kinks.
        width: Largest initial panel width.

    Returns:
        Panels ``(a, b, integral)`` in increasing order; the integral is the
        sum over the two halves.

    Equation:
        [EQ-MEAS-GUM-104].

    References:
        [EQ-MEAS-GUM-104].

    """
    total_span = math.fsum(b - a for a, b in segments)
    todo: list[tuple[float, float, Vector, Vector, Vector]] = []
    for a, b in segments:
        count = max(1, math.ceil((b - a) / width))
        step = (b - a) / count
        for k in range(count):
            lo, hi = a + k * step, a + (k + 1) * step
            todo.append((lo, hi, *_split(fun, lo, hi)))
    ncomp = len(todo[0][2])
    scale = [
        math.fsum(abs(t[3][k] + t[4][k]) for t in todo) + 1e-300 for k in range(ncomp)
    ]
    out: list[tuple[float, float, Vector]] = []
    floor = total_span * 2.0 ** (-_MAX_SPLITS)
    while todo:
        lo, hi, whole, left, right = todo.pop()
        share = (hi - lo) / total_span
        ok = all(
            abs(left[k] + right[k] - whole[k]) <= _REL_TOL * scale[k] * share
            for k in range(ncomp)
        )
        mid = 0.5 * (lo + hi)
        if ok or hi - lo < floor:
            out.append((lo, mid, left))
            out.append((mid, hi, right))
        else:
            todo.append((lo, mid, *_split(fun, lo, mid)))
            todo.append((mid, hi, *_split(fun, mid, hi)))
    out.sort(key=lambda p: p[0])
    return out


@_equation("EQ-MEAS-GUM-102")
def _free_window(model: _Model) -> tuple[float, float]:
    """Find the window of ``w`` that carries the posterior of a free law.

    The window ends where the integrand (times the weight of the highest
    moment that exists) has fallen 40 nats below its maximum, at most 300.

    Args:
        model: A model with an unbounded location.

    Returns:
        The lower and upper end of the window; the reference level is stored
        in ``model.ref``.

    Equation:
        [EQ-MEAS-GUM-102].

    References:
        [EQ-MEAS-GUM-102].

    """
    grid = {k * 0.05 for k in range(-400, 401)}
    grid |= {k * 0.5 for k in range(-600, 601)}
    for x in model.xs:
        w = math.asinh((x - model.centre) / model.sigma)
        grid |= {w - 0.02, w, w + 0.02}
    pts = sorted(p for p in grid if abs(p) <= _W_CAP)
    top = 1 if model.tail > 2.0 else 0
    top = 2 if model.tail > 3.0 else top
    values = []
    for w in pts:
        lg, _ = model.log_g(w)
        values.append((lg, lg + top * math.log(math.cosh(min(abs(w), 700.0)))))
    model.ref = max(v for v, _ in values)
    peak = max(v for _, v in values)
    keep = [w for w, (_, v) in zip(pts, values, strict=True) if v >= peak - _DROP_NATS]
    return min(-1.0, min(keep) - 1.5), max(1.0, max(keep) + 1.5)


@_equation("EQ-MEAS-GUM-104")
def _bounded_reference(model: _Model) -> None:
    """Set the reference level of a bounded model by a scan.

    Args:
        model: A model with a bounded location.

    Equation:
        [EQ-MEAS-GUM-104].

    References:
        [EQ-MEAS-GUM-104].

    """
    a, b = model.span
    best = -math.inf
    for k in range(1, 400):
        lg, _ = model.log_g(a + (b - a) * k / 400.0)
        best = max(best, lg)
    for p in model.breakpoints():
        for e in (-1e-9, 0.0, 1e-9):
            lg, _ = model.log_g(p + e * (b - a))
            best = max(best, lg)
    model.ref = best if best > -math.inf else 0.0


@dataclass(frozen=True)
class ReadingPosterior:
    """Posterior of a location with a known reading scale.

    Args:
        law: The reading law.
        count: Number of readings.
        scale: Known scale or half-width.
        prior: Location prior.
        centre: Reference point of the moments (the midpoint of the support
            or the median of the readings).
        mean: Posterior mean, ``None`` if it does not exist.
        standard_deviation: Posterior standard deviation, ``None`` if it
            does not exist.
        tail_exponent: ``e`` with ``p(mu | x) ~ |mu|^-e`` (infinity for a
            bounded support or a tail lighter than any power).
        support: Lower and upper end of the support (infinite for a free
            law).
        truncated_mass: Estimated posterior mass beyond the window of a free
            law (zero for a bounded support or an exponential tail).
        panels: Number of accepted quadrature panels.
        model: The model, kept for pointwise evaluation.

    References:
        [EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102],
        [EQ-MEAS-GUM-104].

    """

    law: ReadingLaw
    count: int
    scale: float
    prior: LocationPrior | StudentTLocationPrior
    centre: float
    mean: float | None
    standard_deviation: float | None
    tail_exponent: float
    support: tuple[float, float]
    truncated_mass: float
    panels: int
    model: _Model = field(repr=False, compare=False)
    starts: tuple[float, ...] = field(repr=False, compare=False, default=())
    ends: tuple[float, ...] = field(repr=False, compare=False, default=())
    cumulative: tuple[float, ...] = field(repr=False, compare=False, default=())

    @_equation("EQ-MEAS-GUM-104")
    def _total(self) -> float:
        """Return the total mass of the tabulated integrand.

        Returns:
            The last cumulative value.

        References:
            [EQ-MEAS-GUM-104]. No mathematical equation is evaluated.

        """
        return self.cumulative[-1]

    @_equation("EQ-MEAS-GUM-104")
    def _mass(self, a: float, b: float) -> float:
        """Return the integral of the integrand over ``[a, b]``.

        Args:
            a: Lower end.
            b: Upper end.

        Returns:
            The 8-point rule on the interval.

        Equation:
            [EQ-MEAS-GUM-104].

        References:
            [EQ-MEAS-GUM-104].

        """
        nodes, weights = _rule()
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        return half * math.fsum(
            w * self.model.fun(mid + half * x)[0]
            for x, w in zip(nodes, weights, strict=True)
        )

    @_equation("EQ-MEAS-GUM-104")
    def _locate(self, theta: float) -> int:
        """Return the index of the panel that contains ``theta``.

        Args:
            theta: Integration variable.

        Returns:
            The panel index.

        References:
            [EQ-MEAS-GUM-104]. No mathematical equation is evaluated.

        """
        return min(
            len(self.starts) - 1, max(0, bisect.bisect_right(self.starts, theta) - 1)
        )

    @_equation("EQ-MEAS-GUM-104")
    def _cdf_theta(self, theta: float) -> float:
        """Return the distribution function at the variable ``theta``.

        Args:
            theta: Integration variable.

        Returns:
            The mass up to ``theta`` over the total.

        Equation:
            [EQ-MEAS-GUM-104].

        References:
            [EQ-MEAS-GUM-104].

        """
        if theta <= self.starts[0]:
            return 0.0
        if theta >= self.ends[-1]:
            return 1.0
        k = self._locate(theta)
        part = self.cumulative_before(k) + self._mass(self.starts[k], theta)
        return min(1.0, max(0.0, part / self._total()))

    @_equation("EQ-MEAS-GUM-104")
    def cumulative_before(self, k: int) -> float:
        """Return the mass of the panels before panel ``k``.

        Args:
            k: Panel index.

        Returns:
            The mass.

        References:
            [EQ-MEAS-GUM-104]. No mathematical equation is evaluated.

        """
        return self.cumulative[k - 1] if k > 0 else 0.0

    @_equation("EQ-MEAS-GUM-100")
    @_equation("EQ-MEAS-GUM-101")
    @_equation("EQ-MEAS-GUM-102")
    def pdf(self, x: float) -> float:
        """Return the posterior density of the location at ``x``.

        Args:
            x: Location.

        Returns:
            The normalized density (zero outside the support, infinite at an
            end point of the arcsine support).

        Raises:
            ValueError: If a number is missing.

        Equation:
            [EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102].

        References:
            [EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102].

        """
        known_number(x, "x")
        m = self.model
        if m.bounded and not m.lo < x < m.hi:
            return (
                math.inf if (x in (m.lo, m.hi) and self.law.kind == "arcsine") else 0.0
            )
        theta = m.theta_of(x)
        lg, _ = m.log_g(theta)
        return math.exp(lg - m.ref) / m.jacobian(theta) / self._total()

    @_equation("EQ-MEAS-GUM-104")
    def cdf(self, x: float) -> float:
        """Return the posterior distribution function at ``x``.

        Args:
            x: Location.

        Returns:
            ``P(mu <= x | readings)``.

        Raises:
            ValueError: If a number is missing.

        Equation:
            [EQ-MEAS-GUM-104].

        References:
            [EQ-MEAS-GUM-104].

        """
        known_number(x, "x")
        m = self.model
        if m.bounded:
            if x <= m.lo:
                return 0.0
            if x >= m.hi:
                return 1.0
        return self._cdf_theta(m.theta_of(x))

    @_equation("EQ-MEAS-GUM-104")
    def quantile(self, p: float) -> float:
        """Return the posterior quantile of level ``p``.

        The panel is found by bisection on the cumulative masses and the root
        inside it by Newton steps safeguarded by bisection.

        Args:
            p: Level in ``[0, 1]`` (strictly inside for a free law).

        Returns:
            The location with ``cdf = p``.

        Raises:
            ValueError: If ``p`` is outside the allowed range.

        Equation:
            [EQ-MEAS-GUM-104].

        References:
            [EQ-MEAS-GUM-104].

        """
        m = self.model
        lowest = 0.0 if m.bounded else 1e-300
        if not lowest <= p <= 1.0 or (not m.bounded and p >= 1.0):
            raise ValueError("p is outside the range of the quantile")
        if p <= 0.0:
            return m.lo
        if p >= 1.0:
            return m.hi
        total = self._total()
        target = p * total
        k = min(len(self.cumulative) - 1, bisect.bisect_left(self.cumulative, target))
        a, b = self.starts[k], self.ends[k]
        goal = target - self.cumulative_before(k)
        lo, hi = a, b
        theta = a + (b - a) * min(1.0, max(0.0, goal / max(self._mass(a, b), 1e-300)))
        for _ in range(_NEWTON_STEPS):
            err = self._mass(a, theta) - goal
            if err > 0.0:
                hi = theta
            else:
                lo = theta
            if abs(err) <= 1e-15 * total or hi - lo <= 1e-15 * max(1.0, abs(theta)):
                break
            slope = m.fun(theta)[0]
            step = theta - err / slope if slope > 0.0 else math.nan
            theta = step if lo < step < hi else 0.5 * (lo + hi)
        return m.mu_of(theta)

    @_equation("EQ-MEAS-GUM-104")
    def interval(self, probability: float = 0.95) -> tuple[float, float]:
        """Return the shortest credible interval of the stated probability.

        The width ``q(alpha + P) - q(alpha)`` is scanned over 25 levels
        ``alpha`` (the end points included for a bounded support, where the
        shortest interval of a U-shaped law sits at an end) and refined by a
        golden-section search around the best one.

        Args:
            probability: Mass of the interval, strictly between 0 and 1.

        Returns:
            The lower and upper end.

        Raises:
            ValueError: If ``probability`` is not strictly between 0 and 1.

        Equation:
            [EQ-MEAS-GUM-104].

        References:
            [EQ-MEAS-GUM-104].

        """
        require_finite_real(probability, name="probability")
        if not 0.0 < probability < 1.0:
            raise ValueError("probability must lie strictly between 0 and 1")
        room = 1.0 - probability
        eps = 0.0 if self.model.bounded else room * 1e-4
        a0, a1 = eps, room - eps

        def width(alpha: float) -> float:
            """Return the width of the interval of mass ``P`` from ``alpha``.

            Args:
                alpha: Lower tail mass.

            Returns:
                ``q(alpha + P) - q(alpha)``.

            Equation:
                [EQ-MEAS-GUM-104].

            References:
                [EQ-MEAS-GUM-104].

            """
            return self.quantile(alpha + probability) - self.quantile(alpha)

        count = 24
        grid = [a0 + (a1 - a0) * k / count for k in range(count + 1)]
        widths = [width(a) for a in grid]
        best = min(range(count + 1), key=lambda k: widths[k])
        lo = grid[max(0, best - 1)]
        hi = grid[min(count, best + 1)]
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        x1, x2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
        f1, f2 = width(x1), width(x2)
        for _ in range(40):
            if f1 <= f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - phi * (hi - lo)
                f1 = width(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + phi * (hi - lo)
                f2 = width(x2)
        cands = [(widths[best], grid[best]), (f1, x1), (f2, x2)]
        alpha = min(cands)[1]
        return self.quantile(alpha), self.quantile(alpha + probability)


@_equation("EQ-MEAS-GUM-100")
@_equation("EQ-MEAS-GUM-101")
@_equation("EQ-MEAS-GUM-102")
@_equation("EQ-MEAS-GUM-104")
@_scientific_method(
    "uncertis.reading_posterior",
    operation="uq.bayesian.location_posterior_from_readings",
)
def reading_posterior(
    readings: Sequence[float],
    law: ErrorLaw | ReadingLaw,
    scale: float,
    prior: LocationPrior | StudentTLocationPrior | None = None,
) -> ReadingPosterior:
    """Return the posterior of the location by adaptive quadrature.

    ``x_i = mu + scale e_i`` with iid errors of the standardized law, a known
    ``scale`` (the half-width for the bounded laws) and a flat, normal or
    Student ``t`` prior of ``mu`` [EQ-MEAS-GUM-102]. The bounded laws live on
    ``(max x - a, min x + a)``; a free law is integrated in
    ``w = asinh((mu - m) / scale)`` over a window found by a scan
    [EQ-MEAS-GUM-104].

    Args:
        readings: One or more finite readings.
        law: A :class:`ReadingLaw` or an :class:`ErrorLaw`.
        scale: Positive known scale; for the triangular, arcsine and
            rectangular laws it must exceed the half-range of the readings.
        prior: Location prior; flat if ``None``.

    Returns:
        The posterior.

    Raises:
        ValueError: If there is no reading, the scale is not positive, the
            half-width does not exceed the half-range, an arcsine reading is
            tied at an extreme, or the posterior is improper.

    Equation:
        [EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102],
        [EQ-MEAS-GUM-104].

    References:
        [EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102],
        [EQ-MEAS-GUM-104].

    """
    xs = tuple(require_finite_real(x, name="readings") for x in readings)
    if not xs:
        raise ValueError("at least one reading is required")
    sigma = require_finite_real(scale, name="scale")
    if not sigma > 0.0:
        raise ValueError("scale must be positive")
    pri = prior if prior is not None else LocationPrior("flat")
    model = _Model(xs, reading_law(law), sigma, pri)
    if model.bounded:
        _bounded_reference(model)
        model.window = model.span
        width = (model.span[1] - model.span[0]) / 16.0
    else:
        model.window = _free_window(model)
        width = 0.5
    cuts = [model.window[0], *model.breakpoints(), model.window[1]]
    segments = [(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a]
    panels = _adaptive(model.fun, segments, width)
    cumulative: list[float] = []
    running = 0.0
    sums = [0.0] * model.ncomp
    for _, _, vec in panels:
        running += vec[0]
        cumulative.append(running)
        for k in range(model.ncomp):
            sums[k] += vec[k]
    mean: float | None = None
    sd: float | None = None
    if model.ncomp >= 2:
        m1 = sums[1] / sums[0]
        mean = model.centre + m1
        if model.ncomp >= 3:
            sd = math.sqrt(max(0.0, sums[2] / sums[0] - m1 * m1))
    lost = 0.0
    if not model.bounded and math.isfinite(model.tail):
        edge = model.fun(model.window[0])[0] + model.fun(model.window[1])[0]
        lost = edge / (model.tail - 1.0) / sums[0]
    return ReadingPosterior(
        model.law,
        len(xs),
        sigma,
        pri,
        model.centre,
        mean,
        sd,
        model.tail,
        (model.lo, model.hi),
        lost,
        len(panels),
        model,
        tuple(p[0] for p in panels),
        tuple(p[1] for p in panels),
        tuple(cumulative),
    )


@_equation("EQ-MEAS-GUM-100")
@_scientific_method(
    "uncertis.triangular_posterior", operation="uq.bayesian.measurand_posterior"
)
def triangular_posterior(
    readings: Sequence[float],
    half_width: float,
    prior: LocationPrior | StudentTLocationPrior | None = None,
) -> ReadingPosterior:
    """Return the posterior of the location for triangular readings.

    Args:
        readings: One or more finite readings.
        half_width: Known half-width, above the half-range of the readings.
        prior: Location prior; flat if ``None``.

    Returns:
        The posterior, supported on ``(max x - a, min x + a)``.

    Equation:
        [EQ-MEAS-GUM-100].

    References:
        [EQ-MEAS-GUM-100].

    """
    return reading_posterior(readings, triangular_reading_law(), half_width, prior)


@_equation("EQ-MEAS-GUM-101")
@_scientific_method(
    "uncertis.arcsine_posterior", operation="uq.bayesian.measurand_posterior"
)
def arcsine_posterior(
    readings: Sequence[float],
    half_width: float,
    prior: LocationPrior | StudentTLocationPrior | None = None,
) -> ReadingPosterior:
    """Return the posterior of the location for arcsine readings.

    Args:
        readings: One or more finite readings, with no tie at the smallest
            or at the largest value (the posterior would not be integrable).
        half_width: Known half-width, above the half-range of the readings.
        prior: Location prior; flat if ``None``.

    Returns:
        The posterior, supported on ``(max x - a, min x + a)``.

    Equation:
        [EQ-MEAS-GUM-101].

    References:
        [EQ-MEAS-GUM-101].

    """
    return reading_posterior(readings, arcsine_reading_law(), half_width, prior)
