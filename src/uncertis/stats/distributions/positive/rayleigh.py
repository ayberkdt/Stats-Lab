"""Rayleigh law on the non-negative half-line in closed form.

The distribution function, quantile, and inverse survival function have
elementary closed forms written so that the tails keep relative accuracy.
Sampling is by inversion of an open-interval uniform from the call-local
stream.

References:
    [REF-JKB-1994, Chapter 18].

"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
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
from uncertis.stats.distributions.constraints import POSITIVE_FINITE
from uncertis.stats.distributions.support import RealSupport


@dataclass(frozen=True, slots=True)
class Rayleigh(ContinuousDistribution):
    """The Rayleigh law ``f(x) = x / s^2 exp(-x^2 / (2 s^2))`` on ``x >= 0``.

    Args:
        scale: Finite positive scale ``s`` (the mode).

    References:
        [REF-JKB-1994, Chapter 18].

    """

    scale: float = 1.0

    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def __post_init__(self) -> None:
        """Validate the scale.

        Raises:
            TypeError: If ``scale`` is not real.
            ValueError: If ``scale`` is non-finite or non-positive.

        References:
            [EQ-DIST-RAYLEIGH-001], [REF-JKB-1994, Chapter 18].

        """
        object.__setattr__(
            self, "scale", POSITIVE_FINITE.validate_parameter(self.scale, name="scale")
        )

    @property
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def support(self) -> RealSupport:
        """Return ``[0, inf)``.

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return RealSupport(0.0, None, lower_closed=True)

    @_equation("EQ-DIST-RAYLEIGH-001")
    def _half_square(self, x: float) -> float:
        """Return ``x^2 / (2 s^2)`` (``0`` below the support).

        References:
            [EQ-DIST-RAYLEIGH-001]. No new equation.

        """
        point = real_argument(x, name="x")
        if point <= 0.0:
            return 0.0
        ratio = point / self.scale
        return 0.5 * ratio * ratio

    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def log_pdf(self, x: float) -> float:
        """Return ``log x - 2 log s - x^2/(2 s^2)`` (``-inf`` for ``x <= 0``).

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        point = real_argument(x, name="x")
        if point <= 0.0:
            return -math.inf
        return (
            admath.log(point)
            - 2.0 * admath.log(self.scale)
            - self._half_square(point)
        )

    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def pdf(self, x: float) -> float:
        """Return the Rayleigh density.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        value = self.log_pdf(x)
        return density_from_log(value)

    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def cdf(self, x: float) -> float:
        """Return ``-expm1(-x^2/(2 s^2))``.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return -math.expm1(-self._half_square(x))

    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def sf(self, x: float) -> float:
        """Return ``exp(-x^2/(2 s^2))``.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return math.exp(-self._half_square(x))

    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def log_sf(self, x: float) -> float:
        """Return ``-x^2/(2 s^2)``.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return -self._half_square(x)

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log(1 - exp(-h))`` as ``log h`` for ``h = x^2/(2 s^2)``.

        Used where ``cdf`` is below ``LOG_TAIL_SWITCH``. The cumulative hazard ``h``
        may underflow while ``log h = 2 (log x - log s) - log 2`` does not.
        ``log_sf`` is already ``-h`` and needs no deep route.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` at or below the support.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        if x <= 0.0:
            return -math.inf
        return 2.0 * (math.log(x) - math.log(self.scale)) - math.log(2.0)

    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def quantile(self, probability: float) -> float:
        """Return ``s sqrt(-2 log(1 - p))``.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        p = require_probability(probability, name="probability")
        if p == 1.0:
            return math.inf
        return self.scale * math.sqrt(-2.0 * math.log1p(-p))

    @_equation("EQ-DIST-ISF-001")
    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    @_scientific_method(
        "uncertis.rayleigh.isf", operation="stats.distribution.quantile"
    )
    def isf(self, probability: float) -> float:
        """Return ``s sqrt(-2 log q)``.

        Equation:
            [EQ-DIST-RAYLEIGH-001], [EQ-DIST-ISF-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        q = require_probability(probability, name="probability")
        if q == 0.0:
            return math.inf
        if q == 1.0:
            return 0.0
        return self.scale * math.sqrt(-2.0 * math.log(q))

    @property
    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def mean(self) -> float:
        """Return ``s sqrt(pi/2)``.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return self.scale * math.sqrt(0.5 * math.pi)

    @property
    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def variance(self) -> float:
        """Return ``(4 - pi) s^2 / 2``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned). A variance below the smallest
                double is returned rounded, as ``0.0`` or a subnormal.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return finite_or_overflow(
            0.5 * (4.0 - math.pi) * self.scale * self.scale, "Rayleigh", "variance"
        )

    @property
    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def std(self) -> float:
        """Return the standard deviation ``s sqrt((4 - pi) / 2)``.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return math.sqrt(0.5 * (4.0 - math.pi)) * self.scale

    @property
    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def skewness(self) -> float:
        """Return ``2 sqrt(pi) (pi - 3) / (4 - pi)^(3/2)``.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return 2.0 * math.sqrt(math.pi) * (math.pi - 3.0) / math.pow(4.0 - math.pi, 1.5)

    @property
    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def kurtosis(self) -> float:
        """Return the excess kurtosis ``-(6 pi^2 - 24 pi + 16) / (4 - pi)^2``.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        pi = math.pi
        return -(6.0 * pi * pi - 24.0 * pi + 16.0) / (4.0 - pi) ** 2

    @property
    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def entropy(self) -> float:
        """Return ``1 + log(s / sqrt 2) + gamma_E / 2``.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return 1.0 + math.log(self.scale / math.sqrt(2.0)) + 0.5 * EULER_GAMMA

    @_equation("EQ-DIST-RAYLEIGH-001")
    @_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw Rayleigh variates ``s sqrt(-2 log U)``.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of pseudo-random observations.

        Raises:
            TypeError: If ``size`` or ``seed`` has the wrong type.
            ValueError: If ``size`` or an integer seed is negative.

        Equation:
            [EQ-DIST-RAYLEIGH-001].

        References:
            [REF-DEVROYE-1986, Chapter II].

        """
        count = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        return tuple(self.isf(open_unit(generator)) for _ in range(count))
