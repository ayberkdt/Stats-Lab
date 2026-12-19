"""Cauchy law with a tail-accurate closed-form distribution function.

The distribution function, quantile, and inverse survival function have
elementary closed forms written so that the tails keep relative accuracy
(``F(x) = atan2(1, -z)/pi`` instead of ``1/2 + atan(z)/pi``, which cancels
for ``z << 0``). Sampling is by inversion of an open-interval uniform from
the call-local stream.

References:
    [REF-JKB-1994, Chapter 16].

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
from uncertis.stats.distributions._base import ContinuousDistribution
from uncertis.stats.distributions._continuous import (
    density_from_log,
    open_unit,
    safe_log,
)
from uncertis.stats.distributions.constraints import FINITE_REAL, POSITIVE_FINITE
from uncertis.stats.distributions.support import RealSupport


@dataclass(frozen=True, slots=True)
class Cauchy(ContinuousDistribution):
    """The Cauchy law with location ``loc`` and scale ``scale``.

    ``f(x) = 1 / (pi s (1 + z^2))`` with ``z = (x - loc)/s``. No moment of
    order one or higher exists: ``mean``, ``variance``, ``skewness`` and
    ``kurtosis`` are ``nan`` (undefined), the median is ``loc``. It equals
    ``StudentT(1, loc, scale)``.

    Args:
        loc: Finite location (median).
        scale: Finite positive scale (half the interquartile range).

    References:
        [REF-JKB-1994, Chapter 16].

    """

    loc: float = 0.0
    scale: float = 1.0

    @_equation("EQ-DIST-CAUCHY-001")
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def __post_init__(self) -> None:
        """Validate location and scale.

        Raises:
            TypeError: If a parameter is not real.
            ValueError: If a parameter is non-finite or ``scale <= 0``.

        References:
            [EQ-DIST-CAUCHY-001], [REF-JKB-1994, Chapter 16].

        """
        object.__setattr__(
            self, "loc", FINITE_REAL.validate_parameter(self.loc, name="loc")
        )
        object.__setattr__(
            self, "scale", POSITIVE_FINITE.validate_parameter(self.scale, name="scale")
        )

    @property
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def support(self) -> RealSupport:
        """Return the real line.

        References:
            [REF-JKB-1994, Chapter 16].

        """
        return RealSupport()

    @_equation("EQ-DIST-CAUCHY-001")
    def _z(self, x: float) -> float:
        """Return the validated standardized point.

        References:
            [EQ-DIST-CAUCHY-001]. No new equation.

        """
        return (real_argument(x, name="x") - self.loc) / self.scale

    @_equation("EQ-DIST-CAUCHY-001")
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def log_pdf(self, x: float) -> float:
        """Return ``-log(pi s) - log(1 + z^2)``.

        Equation:
            [EQ-DIST-CAUCHY-001].

        References:
            [REF-JKB-1994, Chapter 16].

        """
        z = abs(self._z(x))
        if z > 1e8:
            tail = 2.0 * admath.log(z) + admath.log1p(1.0 / (z * z))
        else:
            tail = admath.log1p(z * z)
        return -admath.log(math.pi * self.scale) - tail

    @_equation("EQ-DIST-CAUCHY-001")
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def pdf(self, x: float) -> float:
        """Return the Cauchy density.

        Equation:
            [EQ-DIST-CAUCHY-001].

        References:
            [REF-JKB-1994, Chapter 16].

        """
        return density_from_log(self.log_pdf(x))

    @_equation("EQ-DIST-CAUCHY-001")
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def cdf(self, x: float) -> float:
        """Return ``F(x) = atan2(1, -z) / pi`` (accurate in the lower tail).

        Equation:
            [EQ-DIST-CAUCHY-001].

        References:
            [REF-JKB-1994, Chapter 16].

        """
        return math.atan2(1.0, -self._z(x)) / math.pi

    @_equation("EQ-DIST-CAUCHY-001")
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def sf(self, x: float) -> float:
        """Return ``S(x) = atan2(1, z) / pi`` (accurate in the upper tail).

        Equation:
            [EQ-DIST-CAUCHY-001].

        References:
            [REF-JKB-1994, Chapter 16].

        """
        return math.atan2(1.0, self._z(x)) / math.pi

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log F(x)`` from the asymptotic form of the lower tail.

        Where ``cdf`` is below ``LOG_TAIL_SWITCH`` the standardized distance is above
        ``1e307`` and ``F = 1/(pi |z|)`` to double precision. The logarithm
        ``-log(pi) - log|x - loc| + log(scale)`` is formed from the two
        logarithms, so ``|z|`` may overflow (a scale near ``1e-300``). The
        distance ``loc - x`` itself must be a double.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` at or below the support.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-JKB-1994, Chapter 16].

        """
        distance = self.loc - x
        if distance <= 0.0:
            return safe_log(value)
        return -math.log(math.pi) - math.log(distance) + math.log(self.scale)

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x)`` from the asymptotic form of the upper tail.

        The mirror of :meth:`_log_cdf_deep`.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-JKB-1994, Chapter 16].

        """
        distance = x - self.loc
        if distance <= 0.0:
            return safe_log(value)
        return -math.log(math.pi) - math.log(distance) + math.log(self.scale)

    @_equation("EQ-DIST-CAUCHY-001")
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def quantile(self, probability: float) -> float:
        """Return ``loc - s / tan(pi p)`` (``p < 1/2``) or ``loc + s / tan(pi (1-p))``.

        Equation:
            [EQ-DIST-CAUCHY-001].

        References:
            [REF-JKB-1994, Chapter 16].

        """
        p = require_probability(probability, name="probability")
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        if p == 0.5:
            return self.loc
        if p < 0.5:
            return self.loc - self.scale / math.tan(math.pi * p)
        return self.loc + self.scale / math.tan(math.pi * (1.0 - p))

    @_equation("EQ-DIST-CAUCHY-001")
    @_equation("EQ-DIST-ISF-001")
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def isf(self, probability: float) -> float:
        """Return ``loc + s / tan(pi q)``.

        Equation:
            [EQ-DIST-CAUCHY-001], [EQ-DIST-ISF-001].

        References:
            [REF-JKB-1994, Chapter 16].

        """
        q = require_probability(probability, name="probability")
        if q == 0.0:
            return math.inf
        if q == 1.0:
            return -math.inf
        if q == 0.5:
            return self.loc
        if q < 0.5:
            return self.loc + self.scale / math.tan(math.pi * q)
        return self.loc - self.scale / math.tan(math.pi * (1.0 - q))

    @property
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def mean(self) -> float:
        """Return ``nan``: the Cauchy mean is undefined.

        References:
            [REF-JKB-1994, Chapter 16].

        """
        return math.nan

    @property
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def variance(self) -> float:
        """Return ``nan``: the variance about an undefined mean is undefined.

        References:
            [REF-JKB-1994, Chapter 16].

        """
        return math.nan

    @property
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def skewness(self) -> float:
        """Return ``nan`` (undefined).

        References:
            [REF-JKB-1994, Chapter 16].

        """
        return math.nan

    @property
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def kurtosis(self) -> float:
        """Return ``nan`` (undefined).

        References:
            [REF-JKB-1994, Chapter 16].

        """
        return math.nan

    @property
    @_source("REF-JKB-1994", where="Chapter 16", relation="background")
    def median(self) -> float:
        """Return the median ``loc``.

        References:
            [REF-JKB-1994, Chapter 16].

        """
        return self.loc

    @property
    @_equation("EQ-DIST-CAUCHY-001")
    @_source("REF-COVER-THOMAS-2006", where="Chapter 8", relation="background")
    def entropy(self) -> float:
        """Return ``log(4 pi s)``.

        Equation:
            [EQ-DIST-CAUCHY-001].

        References:
            [REF-COVER-THOMAS-2006, Chapter 8].

        """
        return math.log(4.0 * math.pi * self.scale)

    @_equation("EQ-DIST-CAUCHY-001")
    @_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw Cauchy variates by inversion.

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
            [EQ-DIST-CAUCHY-001].

        References:
            [REF-DEVROYE-1986, Chapter II].

        """
        count = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        return tuple(self.quantile(open_unit(generator)) for _ in range(count))
