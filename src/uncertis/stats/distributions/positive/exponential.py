"""Exponential waiting-time distribution parameterized by rate."""

from __future__ import annotations

import math
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
    require_probability,
)
from uncertis.stats.distributions._autodiff import admath, real_argument
from uncertis.stats.distributions._base import (
    ContinuousDistribution,
    finite_or_overflow,
)
from uncertis.stats.distributions._continuous import density_from_log
from uncertis.stats.distributions.constraints import POSITIVE_FINITE
from uncertis.stats.distributions.support import RealSupport


@dataclass(frozen=True, slots=True)
class Exponential(ContinuousDistribution):
    """An exponential waiting-time law with positive rate ``rate``.

    Args:
        rate: Finite rate parameter ``lambda > 0``; the scale is ``1/rate``.

    References:
        [REF-ROSS-2019, Chapter 5].

    """

    rate: float = 1.0

    @_equation("EQ-DIST-EXP-001")
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def __post_init__(self) -> None:
        """Validate and normalize the positive rate.

        Raises:
            TypeError: If ``rate`` is not real.
            ValueError: If ``rate`` is non-finite or non-positive.

        References:
            [EQ-DIST-EXP-001], [REF-ROSS-2019, Chapter 5].

        """
        object.__setattr__(
            self, "rate", POSITIVE_FINITE.validate_parameter(self.rate, name="rate")
        )

    @property
    @_equation("EQ-DIST-EXP-001")
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def support(self) -> RealSupport:
        """Return non-negative real support.

        References:
            [EQ-DIST-EXP-001], [REF-ROSS-2019, Chapter 5].

        """
        return RealSupport(0.0, None, lower_closed=True)

    @_equation("EQ-DIST-EXP-001")
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def log_pdf(self, x: float) -> float:
        """Evaluate natural log exponential density at ``x``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Log density on support and negative infinity below zero.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-EXP-001].

        References:
            [REF-ROSS-2019, Chapter 5].

        """
        point = real_argument(x, name="x")
        if point < 0.0:
            return -math.inf
        return admath.log(self.rate) - self.rate * point

    @_equation("EQ-DIST-EXP-001")
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def pdf(self, x: float) -> float:
        """Evaluate exponential probability density at ``x``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Density on non-negative support and zero below it.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-EXP-001].

        References:
            [REF-ROSS-2019, Chapter 5].

        """
        log_density = self.log_pdf(x)
        return density_from_log(log_density)

    @_equation("EQ-DIST-EXP-002")
    @_source(
        "REF-PYTHON-MATH",
        where="Python 3.12 math: math.expm1",
        review="locator_checked",
        relation="background",
        note="Documented behavior of directly called math primitives.",
    )
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def cdf(self, x: float) -> float:
        """Evaluate the exponential cumulative distribution stably.

        Args:
            x: Finite real evaluation point.

        Returns:
            ``1-exp(-rate*x)`` on support and zero below it.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-EXP-002].

        References:
            [REF-ROSS-2019, Chapter 5], [REF-PYTHON-MATH].

        """
        point = require_finite_real(x, name="x")
        if point < 0.0:
            return 0.0
        return -math.expm1(-self.rate * point)

    @_equation("EQ-DIST-EXP-002")
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def sf(self, x: float) -> float:
        """Evaluate the direct exponential survival function.

        Args:
            x: Finite real evaluation point.

        Returns:
            ``exp(-rate*x)`` on support and one below it.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-EXP-002].

        References:
            [REF-ROSS-2019, Chapter 5].

        """
        point = require_finite_real(x, name="x")
        if point < 0.0:
            return 1.0
        return math.exp(-self.rate * point)

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log(1 - exp(-rate x))`` as ``log(rate) + log(x)``.

        Used where ``cdf`` is below ``LOG_TAIL_SWITCH``. Then ``rate x`` is below the
        same bound and ``1 - exp(-rate x) = rate x`` to double precision, but
        the product itself may underflow while its logarithm does not.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` at or below the support.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-ROSS-2019, Chapter 5].

        """
        if x <= 0.0:
            return -math.inf
        return math.log(self.rate) + math.log(x)

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x) = -rate x`` without forming ``S``.

        Used where ``sf`` is below ``LOG_TAIL_SWITCH`` (``S`` underflows near
        ``rate x = 745``; ``log S`` is exact for every finite ``rate x``).

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-ROSS-2019, Chapter 5].

        """
        return -self.rate * x

    @_equation("EQ-DIST-EXP-005")
    @_source("REF-CASELLA-BERGER-2002", where="Chapter 2", relation="background")
    @_scientific_method(
        "uncertis.exponential.quantile", operation="stats.distributions.inverse_cdf"
    )
    def quantile(self, probability: float) -> float:
        """Return the closed-form generalized inverse CDF.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Non-negative waiting time, including positive infinity at one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-EXP-005].

        References:
            [REF-CASELLA-BERGER-2002, Chapter 2].

        """
        target = require_probability(probability, name="probability")
        if target == 1.0:
            return math.inf
        return -math.log1p(-target) / self.rate

    @_equation("EQ-DIST-EXP-006")
    @_source("REF-KLEIN-MOESCHBERGER-2003", where="Chapter 2", relation="background")
    def hazard(self, x: float) -> float:
        """Return the exponential law's memoryless constant hazard.

        Args:
            x: Finite real evaluation point.

        Returns:
            Zero below support and ``rate`` on support.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-EXP-006].

        References:
            [REF-KLEIN-MOESCHBERGER-2003, Chapter 2].

        """
        point = require_finite_real(x, name="x")
        return 0.0 if point < 0.0 else self.rate

    @_equation("EQ-DIST-ISF-001")
    @_source("REF-NIST-DLMF", where="Section 7.17", relation="background")
    @_source("REF-PYTHON-STATISTICS", where=None, relation="background")
    @_scientific_method(
        "uncertis.exponential.isf", operation="stats.distributions.quantile"
    )
    def isf(self, probability: float) -> float:
        """Return the inverse survival function ``x`` with ``S(x) = q``.

        Evaluated directly from ``q`` so that upper-tail quantiles keep full
        relative accuracy where ``1 - q`` would round to one.

        Args:
            probability: Upper-tail probability ``q`` in ``[0, 1]``.

        Returns:
            ``S^-1(q) = F^-1(1 - q)``.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If ``probability`` lies outside ``[0, 1]``.

        Equation:
            [EQ-DIST-ISF-001].

        References:
            [REF-NIST-DLMF, Section 7.17], [REF-PYTHON-STATISTICS].

        """
        q = require_probability(probability, name="probability")
        if q == 0.0:
            return math.inf
        if q == 1.0:
            return 0.0
        return -math.log(q) / self.rate

    @property
    @_equation("EQ-DIST-EXP-003")
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def mean(self) -> float:
        """Return mean waiting time ``1/rate``.

        Equation:
            [EQ-DIST-EXP-003].

        References:
            [REF-ROSS-2019, Chapter 5].

        """
        return 1.0 / self.rate

    @property
    @_equation("EQ-DIST-EXP-004")
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def variance(self) -> float:
        """Return waiting-time variance ``1/rate^2``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned). A variance below the smallest
                double is returned rounded, as ``0.0`` or a subnormal.

        Equation:
            [EQ-DIST-EXP-004].

        References:
            [REF-ROSS-2019, Chapter 5].

        """
        mean = 1.0 / self.rate
        return finite_or_overflow(mean * mean, "Exponential", "variance")

    @property
    @_equation("EQ-DIST-EXP-004")
    @_source("REF-ROSS-2019", where="Chapter 5", relation="background")
    def std(self) -> float:
        """Return the standard deviation ``1/rate``, equal to the mean.

        Raises:
            OverflowError: If the standard deviation exceeds float range.

        Equation:
            [EQ-DIST-EXP-004].

        References:
            [REF-ROSS-2019, Chapter 5].

        """
        return finite_or_overflow(1.0 / self.rate, "Exponential", "standard deviation")

    @_equation("EQ-DIST-EXP-005")
    @_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible observations by inverse transformation.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of non-negative waiting times.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.

        References:
            [REF-DEVROYE-1986, Chapter II]. Sampling inverts
            [EQ-DIST-EXP-005].

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        return tuple(
            -math.log1p(-generator.random()) / self.rate
            for _ in range(checked_size)
        )
