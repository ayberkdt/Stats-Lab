"""Logistic distribution with location and positive scale."""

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
from uncertis.stats.distributions._autodiff import admath, real_argument
from uncertis.stats.distributions._base import (
    ContinuousDistribution,
    finite_or_overflow,
)
from uncertis.stats.distributions._continuous import density_from_log, expit, open_unit
from uncertis.stats.distributions.constraints import FINITE_REAL, POSITIVE_FINITE
from uncertis.stats.distributions.support import RealSupport


@dataclass(frozen=True, slots=True)
class Logistic(ContinuousDistribution):
    """A logistic law with ``F(x) = 1 / (1 + exp(-(x - mu)/s))``.

    Args:
        mu: Finite location (mean, median, and mode).
        s: Finite positive scale; the standard deviation is ``s pi / sqrt 3``.

    References:
        [REF-JKB-1995, Chapter 23].

    """

    mu: float = 0.0
    s: float = 1.0

    @_equation("EQ-DIST-LOGIS-001")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def __post_init__(self) -> None:
        """Validate location and scale.

        Raises:
            TypeError: If a parameter is not real.
            ValueError: If a parameter is non-finite or ``s <= 0``.

        References:
            [EQ-DIST-LOGIS-001], [REF-JKB-1995, Chapter 23].

        """
        object.__setattr__(
            self, "mu", FINITE_REAL.validate_parameter(self.mu, name="mu")
        )
        object.__setattr__(
            self, "s", POSITIVE_FINITE.validate_parameter(self.s, name="s")
        )

    @property
    @_equation("EQ-DIST-LOGIS-001")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def support(self) -> RealSupport:
        """Return the entire real line.

        References:
            [EQ-DIST-LOGIS-001], [REF-JKB-1995, Chapter 23].

        """
        return RealSupport()

    @_equation("EQ-DIST-LOGIS-001")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def _standardized(self, x: float) -> float:
        """Validate ``x`` and return ``z = (x - mu) / s``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Standardized point.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        References:
            [EQ-DIST-LOGIS-001], [REF-JKB-1995, Chapter 23].

        """
        return (real_argument(x, name="x") - self.mu) / self.s

    @_equation("EQ-DIST-LOGIS-001")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def log_pdf(self, x: float) -> float:
        """Evaluate ``-|z| - log s - 2 log(1 + exp(-|z|))``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Natural log density, using the law's symmetry for stability.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-LOGIS-001].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        magnitude = abs(self._standardized(x))
        return (
            -magnitude
            - admath.log(self.s)
            - 2.0 * admath.log1p(admath.exp(-magnitude))
        )

    @_equation("EQ-DIST-LOGIS-001")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def pdf(self, x: float) -> float:
        """Evaluate the logistic density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Density value.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-LOGIS-001].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        log_density = self.log_pdf(x)
        return density_from_log(log_density)

    @_equation("EQ-DIST-LOGIS-002")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def cdf(self, x: float) -> float:
        """Evaluate the logistic CDF ``expit(z)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Lower-tail probability with relative accuracy for ``z < 0``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-LOGIS-002].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        return expit(max(self._standardized(x), -800.0))

    @_equation("EQ-DIST-LOGIS-002")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def sf(self, x: float) -> float:
        """Evaluate the direct logistic survival function ``expit(-z)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability with relative accuracy for ``z > 0``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-LOGIS-002].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        return expit(max(-self._standardized(x), -800.0))

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log F(x) = -softplus(-z)`` for ``z = (x - mu)/s``.

        ``softplus(t) = max(t, 0) + log1p(exp(-|t|))``; unlike ``cdf`` the
        argument is not clamped at ``-800``.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` at or below the support.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        z = self._standardized(x)
        return -(max(-z, 0.0) + math.log1p(math.exp(-abs(z))))

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x) = -softplus(z)`` for ``z = (x - mu)/s``.

        The mirror of :meth:`_log_cdf_deep`.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        z = self._standardized(x)
        return -(max(z, 0.0) + math.log1p(math.exp(-abs(z))))

    @_equation("EQ-DIST-LOGIS-003")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    @_scientific_method(
        "uncertis.logistic.quantile", operation="stats.distributions.inverse_cdf"
    )
    def quantile(self, probability: float) -> float:
        """Return ``mu + s (log p - log(1 - p))``.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Real quantile, with infinite endpoints at zero and one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-LOGIS-003].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        p = require_probability(probability, name="probability")
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        return self.mu + self.s * (math.log(p) - math.log1p(-p))

    @_equation("EQ-DIST-ISF-001")
    @_equation("EQ-DIST-LOGIS-003")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    @_scientific_method(
        "uncertis.logistic.isf", operation="stats.distributions.quantile"
    )
    def isf(self, probability: float) -> float:
        """Return ``mu + s (log(1 - q) - log q)`` without forming ``1 - q``.

        Args:
            probability: Upper-tail probability ``q`` in ``[0, 1]``.

        Returns:
            Real quantile, with infinite endpoints at zero and one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If ``probability`` lies outside ``[0, 1]``.

        Equation:
            [EQ-DIST-ISF-001], [EQ-DIST-LOGIS-003].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        q = require_probability(probability, name="probability")
        if q == 0.0:
            return math.inf
        if q == 1.0:
            return -math.inf
        return self.mu + self.s * (math.log1p(-q) - math.log(q))

    @property
    @_equation("EQ-DIST-LOGIS-004")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def mean(self) -> float:
        """Return ``E[X] = mu``.

        Equation:
            [EQ-DIST-LOGIS-004].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        return self.mu

    @property
    @_equation("EQ-DIST-LOGIS-004")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def variance(self) -> float:
        """Return ``Var(X) = s^2 pi^2 / 3``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned). A variance below the smallest
                double is returned rounded, as ``0.0`` or a subnormal.

        Equation:
            [EQ-DIST-LOGIS-004].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        return finite_or_overflow(
            math.pi * math.pi / 3.0 * self.s * self.s, "Logistic", "variance"
        )

    @property
    @_equation("EQ-DIST-LOGIS-004")
    @_source("REF-JKB-1995", where="Chapter 23", relation="background")
    def std(self) -> float:
        """Return the standard deviation ``pi s / sqrt(3)``, read from the scale.

        Equation:
            [EQ-DIST-LOGIS-004].

        References:
            [REF-JKB-1995, Chapter 23].

        """
        return math.pi / math.sqrt(3.0) * self.s

    @_equation("EQ-DIST-LOGIS-003")
    @_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
    @_scientific_method(
        "uncertis.logistic.sample", operation="stats.distributions.random_draws"
    )
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible logistic observations by inverse transform.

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
            [EQ-DIST-LOGIS-003].

        References:
            [REF-DEVROYE-1986, Chapter II].

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        observations: list[float] = []
        for _ in range(checked_size):
            u = open_unit(generator)
            observations.append(self.mu + self.s * (math.log(u) - math.log1p(-u)))
        return tuple(observations)
