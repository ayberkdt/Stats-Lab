"""Chi-square distribution as the gamma law ``Gamma(nu/2, 1/2)``."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream
from uncertis.stats.distributions._base import (
    ContinuousDistribution,
    finite_or_overflow,
)
from uncertis.stats.distributions.constraints import POSITIVE_FINITE
from uncertis.stats.distributions.positive.gamma import Gamma
from uncertis.stats.distributions.support import RealSupport


@dataclass(frozen=True, slots=True)
class ChiSquare(ContinuousDistribution):
    """A chi-square law with ``nu`` degrees of freedom.

    ``X ~ chi2(nu)`` is ``Gamma(shape=nu/2, rate=1/2)``; for integer ``nu`` it
    is the law of a sum of ``nu`` squared independent standard normals.

    Args:
        nu: Finite positive degrees of freedom (need not be an integer).

    References:
        [REF-JKB-1994, Chapter 18], [REF-NIST-DISTRIBUTIONS, Chi-Square
        Distribution].

    """

    nu: float
    _gamma: Gamma = field(init=False, repr=False, compare=False)

    @_equation("EQ-DIST-CHI2-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def __post_init__(self) -> None:
        """Validate ``nu`` and cache the equivalent gamma law.

        Raises:
            TypeError: If ``nu`` is not real.
            ValueError: If ``nu`` is non-finite or non-positive.

        References:
            [EQ-DIST-CHI2-001], [REF-JKB-1994, Chapter 18].

        """
        checked = POSITIVE_FINITE.validate_parameter(self.nu, name="nu")
        object.__setattr__(self, "nu", checked)
        object.__setattr__(self, "_gamma", Gamma(0.5 * checked, 0.5))

    @property
    @_equation("EQ-DIST-CHI2-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def support(self) -> RealSupport:
        """Return non-negative real support.

        References:
            [EQ-DIST-CHI2-001], [REF-JKB-1994, Chapter 18].

        """
        return RealSupport(0.0, None, lower_closed=True)

    @_equation("EQ-DIST-CHI2-001")
    @_equation("EQ-DIST-GAM-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def log_pdf(self, x: float) -> float:
        """Evaluate the chi-square log-density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Log density of ``Gamma(nu/2, 1/2)``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-CHI2-001], [EQ-DIST-GAM-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return self._gamma.log_pdf(x)

    @_equation("EQ-DIST-CHI2-001")
    @_equation("EQ-DIST-GAM-001")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def pdf(self, x: float) -> float:
        """Evaluate the chi-square density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Density of ``Gamma(nu/2, 1/2)``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-CHI2-001], [EQ-DIST-GAM-001].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return self._gamma.pdf(x)

    @_equation("EQ-DIST-CHI2-001")
    @_equation("EQ-DIST-GAM-002")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.2", relation="background")
    def cdf(self, x: float) -> float:
        """Evaluate the chi-square CDF ``P(nu/2, x/2)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Lower-tail probability.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-CHI2-001], [EQ-DIST-GAM-002].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.2].

        """
        return self._gamma.cdf(x)

    @_equation("EQ-DIST-CHI2-001")
    @_equation("EQ-DIST-GAM-002")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.2", relation="background")
    def sf(self, x: float) -> float:
        """Evaluate the direct chi-square survival function ``Q(nu/2, x/2)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-CHI2-001], [EQ-DIST-GAM-002].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.2].

        """
        return self._gamma.sf(x)

    @_equation("EQ-NUM-LOGTAIL-001")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.2", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log F(x)`` through the gamma law with shape ``nu/2``.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` at or below the support.

        Raises:
            ArithmeticError: If the gamma series does not converge.

        Equation:
            [EQ-NUM-LOGTAIL-001].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.2].

        """
        return self._gamma._log_cdf_deep(x, value)

    @_equation("EQ-NUM-LOGTAIL-001")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.2", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x)`` through the gamma law with shape ``nu/2``.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``.

        Raises:
            ArithmeticError: If the gamma continued fraction does not converge.

        Equation:
            [EQ-NUM-LOGTAIL-001].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.2].

        """
        return self._gamma._log_sf_deep(x, value)

    @_equation("EQ-DIST-GAM-003")
    @_equation("EQ-DIST-INV-001")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.10", relation="background")
    def quantile(self, probability: float) -> float:
        """Return the chi-square quantile.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Non-negative quantile, ``inf`` at one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-GAM-003], [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.10], [REF-BRENT-1973, Chapter 4].

        """
        return self._gamma.quantile(probability)

    @_equation("EQ-DIST-INV-001")
    @_equation("EQ-DIST-ISF-001")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.10", relation="background")
    def isf(self, probability: float) -> float:
        """Return the chi-square inverse survival function.

        Args:
            probability: Upper-tail probability ``q`` in ``[0, 1]``.

        Returns:
            Critical value ``x`` with ``P(X > x) = q``.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If ``probability`` lies outside ``[0, 1]``.

        Equation:
            [EQ-DIST-ISF-001], [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.10], [REF-BRENT-1973, Chapter 4].

        """
        return self._gamma.isf(probability)

    @property
    @_equation("EQ-DIST-CHI2-002")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def mean(self) -> float:
        """Return ``E[X] = nu``.

        Equation:
            [EQ-DIST-CHI2-002].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return self.nu

    @property
    @_equation("EQ-DIST-CHI2-002")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def variance(self) -> float:
        """Return ``Var(X) = 2 nu``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned). A variance below the smallest
                double is returned rounded, as ``0.0`` or a subnormal.

        Equation:
            [EQ-DIST-CHI2-002].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return finite_or_overflow(2.0 * self.nu, "ChiSquare", "variance")

    @property
    @_equation("EQ-DIST-CHI2-002")
    @_source("REF-JKB-1994", where="Chapter 18", relation="background")
    def std(self) -> float:
        """Return the standard deviation ``sqrt(2) sqrt(nu)``.

        Equation:
            [EQ-DIST-CHI2-002].

        References:
            [REF-JKB-1994, Chapter 18].

        """
        return math.sqrt(2.0) * math.sqrt(self.nu)

    @_equation("EQ-DIST-CHI2-001")
    @_equation("EQ-DIST-GAM-005")
    @_source("REF-MARSAGLIA-TSANG-2000", where=None, relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible chi-square observations as ``2 Gamma(nu/2, 1)``.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of non-negative pseudo-random observations.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.

        Equation:
            [EQ-DIST-CHI2-001], [EQ-DIST-GAM-005].

        References:
            [REF-MARSAGLIA-TSANG-2000].

        """
        return self._gamma.sample(size, seed=seed)
