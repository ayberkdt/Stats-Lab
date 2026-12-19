"""Laplace (double exponential) law in closed form.

The distribution function, quantile, and inverse survival function have
elementary closed forms written so that each tail keeps relative accuracy.
Sampling is by inversion of an open-interval uniform from the call-local
stream.

References:
    [REF-JKB-1995, Chapter 24].

"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_non_negative_integer,
    require_probability,
)
from uncertis.stats.distributions._autodiff import admath, real_argument
from uncertis.stats.distributions._base import (
    ContinuousDistribution,
    finite_or_overflow,
)
from uncertis.stats.distributions._continuous import density_from_log, open_unit
from uncertis.stats.distributions.constraints import FINITE_REAL, POSITIVE_FINITE
from uncertis.stats.distributions.support import RealSupport


@dataclass(frozen=True, slots=True)
class Laplace(ContinuousDistribution):
    """The Laplace (double exponential) law ``f = exp(-|x - loc|/b) / (2 b)``.

    Args:
        loc: Finite location (mean, median, and mode).
        scale: Finite positive scale ``b``.

    References:
        [REF-JKB-1995, Chapter 24].

    """

    loc: float = 0.0
    scale: float = 1.0

    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def __post_init__(self) -> None:
        """Validate location and scale.

        Raises:
            TypeError: If a parameter is not real.
            ValueError: If a parameter is non-finite or ``scale <= 0``.

        References:
            [EQ-DIST-LAPLACE-001], [REF-JKB-1995, Chapter 24].

        """
        object.__setattr__(
            self, "loc", FINITE_REAL.validate_parameter(self.loc, name="loc")
        )
        object.__setattr__(
            self, "scale", POSITIVE_FINITE.validate_parameter(self.scale, name="scale")
        )

    @property
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def support(self) -> RealSupport:
        """Return the real line.

        References:
            [REF-JKB-1995, Chapter 24].

        """
        return RealSupport()

    @_equation("EQ-DIST-LAPLACE-001")
    def _z(self, x: float) -> float:
        """Return the validated standardized point.

        References:
            [EQ-DIST-LAPLACE-001]. No new equation.

        """
        return (real_argument(x, name="x") - self.loc) / self.scale

    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def log_pdf(self, x: float) -> float:
        """Return ``-|z| - log(2 b)``.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        return -abs(self._z(x)) - admath.log(2.0 * self.scale)

    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def pdf(self, x: float) -> float:
        """Return the Laplace density.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        return density_from_log(self.log_pdf(x))

    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def log_cdf(self, x: float) -> float:
        """Return ``log F``: ``z - log 2`` below the median.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        z = self._z(x)
        if z <= 0.0:
            return z - math.log(2.0)
        return math.log1p(-0.5 * math.exp(-z))

    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def log_sf(self, x: float) -> float:
        """Return ``log S``: ``-z - log 2`` above the median.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        z = self._z(x)
        if z >= 0.0:
            return -z - math.log(2.0)
        return math.log1p(-0.5 * math.exp(z))

    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def cdf(self, x: float) -> float:
        """Return ``exp(z)/2`` for ``z <= 0`` and ``1 - exp(-z)/2`` otherwise.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        z = self._z(x)
        return 0.5 * math.exp(z) if z <= 0.0 else 1.0 - 0.5 * math.exp(-z)

    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def sf(self, x: float) -> float:
        """Return ``exp(-z)/2`` for ``z >= 0`` and ``1 - exp(z)/2`` otherwise.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        z = self._z(x)
        return 0.5 * math.exp(-z) if z >= 0.0 else 1.0 - 0.5 * math.exp(z)

    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def quantile(self, probability: float) -> float:
        """Return ``loc + b log(2p)`` (``p <= 1/2``) or ``loc - b log(2(1-p))``.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        p = require_probability(probability, name="probability")
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        if p <= 0.5:
            return self.loc + self.scale * math.log(2.0 * p)
        return self.loc - self.scale * math.log(2.0 * (1.0 - p))

    @_equation("EQ-DIST-ISF-001")
    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def isf(self, probability: float) -> float:
        """Return ``loc - b log(2q)`` (``q <= 1/2``) or ``loc + b log(2(1-q))``.

        Equation:
            [EQ-DIST-LAPLACE-001], [EQ-DIST-ISF-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        q = require_probability(probability, name="probability")
        if q == 0.0:
            return math.inf
        if q == 1.0:
            return -math.inf
        if q <= 0.5:
            return self.loc - self.scale * math.log(2.0 * q)
        return self.loc + self.scale * math.log(2.0 * (1.0 - q))

    @property
    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def mean(self) -> float:
        """Return ``loc``.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        return self.loc

    @property
    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def variance(self) -> float:
        """Return ``2 b^2``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned). A variance below the smallest
                double is returned rounded, as ``0.0`` or a subnormal.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        return finite_or_overflow(2.0 * self.scale * self.scale, "Laplace", "variance")

    @property
    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def std(self) -> float:
        """Return the standard deviation ``sqrt(2) b``, read from the scale.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        return math.sqrt(2.0) * self.scale

    @property
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def skewness(self) -> float:
        """Return ``0``.

        References:
            [REF-JKB-1995, Chapter 24].

        """
        return 0.0

    @property
    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-JKB-1995", where="Chapter 24", relation="background")
    def kurtosis(self) -> float:
        """Return the excess kurtosis ``3``.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-JKB-1995, Chapter 24].

        """
        return 3.0

    @property
    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-COVER-THOMAS-2006", where="Chapter 8", relation="background")
    def entropy(self) -> float:
        """Return ``1 + log(2 b)``.

        Equation:
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-COVER-THOMAS-2006, Chapter 8].

        """
        return 1.0 + math.log(2.0 * self.scale)

    @_equation("EQ-DIST-LAPLACE-001")
    @_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw Laplace variates by inversion.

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
            [EQ-DIST-LAPLACE-001].

        References:
            [REF-DEVROYE-1986, Chapter II].

        """
        count = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        return tuple(self.quantile(open_unit(generator)) for _ in range(count))
