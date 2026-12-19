"""Gumbel (extreme-value type I) laws for maxima and minima."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_non_negative_integer,
    require_probability,
)
from uncertis.numerics.special.polygamma import EULER_GAMMA
from uncertis.stats.distributions._autodiff import admath, real_argument
from uncertis.stats.distributions._base import (
    ContinuousDistribution,
    finite_or_overflow,
)
from uncertis.stats.distributions._continuous import density_from_log, open_unit
from uncertis.stats.distributions.constraints import FINITE_REAL, POSITIVE_FINITE
from uncertis.stats.distributions.support import RealSupport

_EXP_LIMIT = 709.0


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.inf",
    review="locator_checked",
    relation="background",
)
def _exp_capped(value: float) -> float:
    """Return ``exp(value)`` with overflow mapped to infinity.

    Args:
        value: Real exponent.

    Returns:
        ``exp(value)`` or ``inf`` beyond the float range.

    References:
        [REF-PYTHON-MATH]. No probability equation is evaluated.

    """
    return math.inf if value > _EXP_LIMIT else admath.exp(value)


@dataclass(frozen=True, slots=True)
class Gumbel(ContinuousDistribution):
    """A Gumbel law for maxima (``kind="max"``) or minima (``kind="min"``).

    Maximum: ``F(x) = exp(-exp(-z))``. Minimum: ``F(x) = 1 - exp(-exp(z))``,
    with ``z = (x - mu)/beta``. The minimum law is the reflection ``-Y`` of a
    maximum law ``Y`` with location ``-mu``.

    Args:
        mu: Finite location (mode).
        beta: Finite positive scale.
        kind: ``"max"`` (right-skewed, largest-extreme) or ``"min"``
            (left-skewed, smallest-extreme).

    References:
        [REF-JKB-1995, Chapter 22], [REF-NIST-DISTRIBUTIONS, Gumbel
        Distribution], [REF-COLES-2001, Chapter 3].

    """

    mu: float = 0.0
    beta: float = 1.0
    kind: Literal["max", "min"] = "max"

    @_equation("EQ-DIST-GUM-001")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def __post_init__(self) -> None:
        """Validate location, scale, and extreme kind.

        Raises:
            TypeError: If a numeric parameter is not real.
            ValueError: If a parameter is non-finite, ``beta <= 0``, or
                ``kind`` is not ``"max"`` or ``"min"``.

        References:
            [EQ-DIST-GUM-001], [REF-JKB-1995, Chapter 22].

        """
        object.__setattr__(
            self, "mu", FINITE_REAL.validate_parameter(self.mu, name="mu")
        )
        object.__setattr__(
            self, "beta", POSITIVE_FINITE.validate_parameter(self.beta, name="beta")
        )
        if self.kind not in ("max", "min"):
            raise ValueError("kind must be 'max' or 'min'")

    @property
    @_equation("EQ-DIST-GUM-001")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def support(self) -> RealSupport:
        """Return the entire real line.

        References:
            [EQ-DIST-GUM-001], [REF-JKB-1995, Chapter 22].

        """
        return RealSupport()

    @_equation("EQ-DIST-GUM-001")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def _reflected(self, x: float) -> float:
        """Return the maximum-form standardized point ``w``.

        ``w = z`` for maxima and ``w = -z`` for minima, so every evaluation
        reduces to ``G(w) = exp(-exp(-w))`` and its complement.

        Args:
            x: Finite real evaluation point.

        Returns:
            Reflected standardized point.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        References:
            [EQ-DIST-GUM-001], [REF-JKB-1995, Chapter 22].

        """
        z = (real_argument(x, name="x") - self.mu) / self.beta
        return z if self.kind == "max" else -z

    @_equation("EQ-DIST-GUM-001")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def log_pdf(self, x: float) -> float:
        """Evaluate ``-log beta - w - exp(-w)`` in the reflected coordinate.

        Args:
            x: Finite real evaluation point.

        Returns:
            Natural log density, ``-inf`` where it underflows completely.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-GUM-001].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        w = self._reflected(x)
        return -admath.log(self.beta) - w - _exp_capped(-w)

    @_equation("EQ-DIST-GUM-001")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def pdf(self, x: float) -> float:
        """Evaluate the Gumbel density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Density value.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-GUM-001].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        log_density = self.log_pdf(x)
        return density_from_log(log_density)

    @_equation("EQ-DIST-GUM-001")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def _maximum_lower(self, w: float) -> float:
        """Return ``exp(-exp(-w))``.

        Args:
            w: Reflected standardized point.

        Returns:
            Lower tail of the standard maximum law.

        Equation:
            [EQ-DIST-GUM-001].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        return math.exp(-_exp_capped(-w))

    @_equation("EQ-DIST-GUM-001")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def _maximum_upper(self, w: float) -> float:
        """Return ``1 - exp(-exp(-w))`` through ``expm1``.

        Args:
            w: Reflected standardized point.

        Returns:
            Upper tail of the standard maximum law.

        Equation:
            [EQ-DIST-GUM-001].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        return -math.expm1(-_exp_capped(-w))

    @_equation("EQ-DIST-GUM-001")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def cdf(self, x: float) -> float:
        """Evaluate the Gumbel CDF for the configured extreme kind.

        Args:
            x: Finite real evaluation point.

        Returns:
            Lower-tail probability.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-GUM-001].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        w = self._reflected(x)
        if self.kind == "max":
            return self._maximum_lower(w)
        return self._maximum_upper(w)

    @_equation("EQ-DIST-GUM-001")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def sf(self, x: float) -> float:
        """Evaluate the direct Gumbel survival function.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability without subtracting the CDF from one.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-GUM-001].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        w = self._reflected(x)
        if self.kind == "max":
            return self._maximum_upper(w)
        return self._maximum_lower(w)

    @_equation("EQ-DIST-GUM-002")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def _from_maximum_tails(self, lower: float, upper: float) -> float:
        """Return ``x`` whose maximum-form tails are ``lower`` and ``upper``.

        Uses ``w = -log(-log G)`` with ``-log G`` computed as ``-log(lower)``
        or ``-log1p(-upper)``, whichever argument is smaller.

        Args:
            lower: Maximum-form lower-tail probability in ``(0, 1)``.
            upper: Complementary maximum-form upper-tail probability.

        Returns:
            Physical quantile.

        Equation:
            [EQ-DIST-GUM-002].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        exponent = -math.log(lower) if lower <= upper else -math.log1p(-upper)
        w = -math.log(exponent)
        return self.mu + self.beta * (w if self.kind == "max" else -w)

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log F(x)`` through the maximum-form tails.

        For the maximum law ``log F = -exp(-w)`` exactly; for the minimum
        law ``F`` is the maximum form's upper tail, whose logarithm is
        ``-w`` to double precision where it is below ``LOG_TAIL_SWITCH``.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` at or below the support.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        w = self._reflected(x)
        if self.kind == "max":
            return -_exp_capped(-w)
        return -w - 0.5 * _exp_capped(-w)

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x)`` through the maximum-form tails.

        The mirror of :meth:`_log_cdf_deep`.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        w = self._reflected(x)
        if self.kind == "max":
            return -w - 0.5 * _exp_capped(-w)
        return -_exp_capped(-w)

    @_equation("EQ-DIST-GUM-002")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def quantile(self, probability: float) -> float:
        """Return the closed-form Gumbel quantile.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Real quantile, with infinite endpoints at zero and one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-GUM-002].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        p = require_probability(probability, name="probability")
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        if self.kind == "max":
            return self._from_maximum_tails(p, 1.0 - p)
        return self._from_maximum_tails(1.0 - p, p)

    @_equation("EQ-DIST-GUM-002")
    @_equation("EQ-DIST-ISF-001")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def isf(self, probability: float) -> float:
        """Return the inverse survival function without forming ``1 - q``.

        Args:
            probability: Upper-tail probability ``q`` in ``[0, 1]``.

        Returns:
            Real quantile, with infinite endpoints at zero and one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If ``probability`` lies outside ``[0, 1]``.

        Equation:
            [EQ-DIST-ISF-001], [EQ-DIST-GUM-002].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        q = require_probability(probability, name="probability")
        if q == 0.0:
            return math.inf
        if q == 1.0:
            return -math.inf
        if self.kind == "max":
            return self._from_maximum_tails(1.0 - q, q)
        return self._from_maximum_tails(q, 1.0 - q)

    @property
    @_equation("EQ-DIST-GUM-003")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def mean(self) -> float:
        """Return ``mu + beta gamma_E`` (max) or ``mu - beta gamma_E`` (min).

        Equation:
            [EQ-DIST-GUM-003].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        shift = self.beta * EULER_GAMMA
        return self.mu + shift if self.kind == "max" else self.mu - shift

    @property
    @_equation("EQ-DIST-GUM-003")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def variance(self) -> float:
        """Return ``Var(X) = pi^2 beta^2 / 6``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned). A variance below the smallest
                double is returned rounded, as ``0.0`` or a subnormal.

        Equation:
            [EQ-DIST-GUM-003].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        return finite_or_overflow(
            math.pi * math.pi / 6.0 * self.beta * self.beta, "Gumbel", "variance"
        )

    @property
    @_equation("EQ-DIST-GUM-003")
    @_source("REF-JKB-1995", where="Chapter 22", relation="background")
    def std(self) -> float:
        """Return the standard deviation ``pi beta / sqrt(6)``.

        Equation:
            [EQ-DIST-GUM-003].

        References:
            [REF-JKB-1995, Chapter 22].

        """
        return math.pi / math.sqrt(6.0) * self.beta

    @_equation("EQ-DIST-GUM-002")
    @_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible Gumbel observations by inverse transform.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of pseudo-random observations.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.

        Equation:
            [EQ-DIST-GUM-002].

        References:
            [REF-DEVROYE-1986, Chapter II].

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        observations: list[float] = []
        for _ in range(checked_size):
            u = open_unit(generator)
            observations.append(self._from_maximum_tails(u, 1.0 - u))
        return tuple(observations)
