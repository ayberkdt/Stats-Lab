"""Continuous uniform distribution on a finite closed interval."""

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
from uncertis.stats.distributions.constraints import FINITE_REAL
from uncertis.stats.distributions.support import RealSupport


@dataclass(frozen=True, slots=True)
class Uniform(ContinuousDistribution):
    """A continuous uniform law on ``[lower, upper]``.

    Args:
        lower: Finite lower endpoint.
        upper: Finite upper endpoint strictly greater than ``lower``.

    References:
        [REF-CASELLA-BERGER-2002, Section 3.3].

    """

    lower: float = 0.0
    upper: float = 1.0

    @_equation("EQ-DIST-UNIF-001")
    @_source("REF-CASELLA-BERGER-2002", where="Section 3.3", relation="background")
    def __post_init__(self) -> None:
        """Validate and normalize interval endpoints.

        Raises:
            TypeError: If an endpoint is not real.
            ValueError: If an endpoint is non-finite or ``upper <= lower``.

        References:
            [EQ-DIST-UNIF-001], [REF-CASELLA-BERGER-2002, Section 3.3].

        """
        lower = FINITE_REAL.validate_parameter(self.lower, name="lower")
        upper = FINITE_REAL.validate_parameter(self.upper, name="upper")
        if upper <= lower:
            raise ValueError("upper must be strictly greater than lower")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    @_equation("EQ-DIST-UNIF-001")
    @_source("REF-CASELLA-BERGER-2002", where="Section 3.3", relation="background")
    def support(self) -> RealSupport:
        """Return the closed finite interval support.

        References:
            [EQ-DIST-UNIF-001], [REF-CASELLA-BERGER-2002, Section 3.3].

        """
        return RealSupport(self.lower, self.upper, lower_closed=True, upper_closed=True)

    @property
    @_equation("EQ-DIST-UNIF-001")
    @_source("REF-CASELLA-BERGER-2002", where="Section 3.3", relation="background")
    def width(self) -> float:
        """Return interval width ``upper-lower``.

        References:
            [EQ-DIST-UNIF-001], [REF-CASELLA-BERGER-2002, Section 3.3].

        """
        return self.upper - self.lower

    @_equation("EQ-DIST-UNIF-001")
    @_source("REF-CASELLA-BERGER-2002", where="Section 3.3", relation="background")
    def log_pdf(self, x: float) -> float:
        """Evaluate natural log density at ``x``.

        Args:
            x: Finite real evaluation point.

        Returns:
            ``-log(width)`` on support and negative infinity elsewhere.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-UNIF-001].

        References:
            [REF-CASELLA-BERGER-2002, Section 3.3].

        """
        point = real_argument(x, name="x")
        if point < self.lower or point > self.upper:
            return -math.inf
        return -admath.log(self.width)

    @_equation("EQ-DIST-UNIF-001")
    @_source("REF-CASELLA-BERGER-2002", where="Section 3.3", relation="background")
    def pdf(self, x: float) -> float:
        """Evaluate the continuous uniform density at ``x``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Constant density on support and zero outside it.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-UNIF-001].

        References:
            [REF-CASELLA-BERGER-2002, Section 3.3].

        """
        log_density = self.log_pdf(x)
        return density_from_log(log_density)

    @_equation("EQ-DIST-UNIF-002")
    @_source("REF-CASELLA-BERGER-2002", where="Section 3.3", relation="background")
    def cdf(self, x: float) -> float:
        """Evaluate the continuous uniform cumulative distribution.

        Args:
            x: Finite real evaluation point.

        Returns:
            Accumulated probability through ``x``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-UNIF-002].

        References:
            [REF-CASELLA-BERGER-2002, Section 3.3].

        """
        point = require_finite_real(x, name="x")
        if point <= self.lower:
            return 0.0
        if point >= self.upper:
            return 1.0
        return (point - self.lower) / self.width

    @_equation("EQ-DIST-UNIF-002")
    @_source("REF-CASELLA-BERGER-2002", where="Section 3.3", relation="background")
    def sf(self, x: float) -> float:
        """Evaluate the direct survival probability ``P(X>x)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability without CDF subtraction.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-UNIF-002].

        References:
            [REF-CASELLA-BERGER-2002, Section 3.3].

        """
        point = require_finite_real(x, name="x")
        if point < self.lower:
            return 1.0
        if point >= self.upper:
            return 0.0
        return (self.upper - point) / self.width

    @_equation("EQ-DIST-UNIF-005")
    @_source("REF-CASELLA-BERGER-2002", where="Chapter 2", relation="background")
    @_scientific_method(
        "uncertis.uniform.quantile", operation="stats.distribution.inverse_cdf"
    )
    def quantile(self, probability: float) -> float:
        """Return the closed-form generalized inverse CDF.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Corresponding point in the closed support interval.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-UNIF-005].

        References:
            [REF-CASELLA-BERGER-2002, Chapter 2].

        """
        target = (
            probability
            if type(probability) is float and 0.0 <= probability <= 1.0
            else require_probability(probability, name="probability")
        )
        if target == 1.0:
            # ``lower + width`` need not round to ``upper``.
            return self.upper
        return min(self.lower + target * self.width, self.upper)

    @_equation("EQ-DIST-UNIF-006")
    @_source("REF-KLEIN-MOESCHBERGER-2003", where="Chapter 2", relation="background")
    @_scientific_method(
        "uncertis.uniform.hazard", operation="stats.survival.failure_rate"
    )
    def hazard(self, x: float) -> float:
        """Return uniform hazard where survival probability is positive.

        Args:
            x: Finite real evaluation point below ``upper``.

        Returns:
            Zero below support or ``1/(upper-x)`` inside support.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite or survival is zero.

        Equation:
            [EQ-DIST-UNIF-006].

        References:
            [REF-KLEIN-MOESCHBERGER-2003, Chapter 2].

        """
        point = require_finite_real(x, name="x")
        if point < self.lower:
            return 0.0
        if point >= self.upper:
            raise ValueError("hazard requires positive survival probability")
        return 1.0 / (self.upper - point)

    @_equation("EQ-DIST-ISF-001")
    @_source("REF-NIST-DLMF", where="Section 7.17", relation="background")
    @_source("REF-PYTHON-STATISTICS", where=None, relation="background")
    @_scientific_method(
        "uncertis.uniform.isf", operation="stats.survival.inverse_survival"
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
        q = (
            probability
            if type(probability) is float and 0.0 <= probability <= 1.0
            else require_probability(probability, name="probability")
        )
        if q == 1.0:
            # ``upper - (upper - lower)`` need not round to ``lower``.
            return self.lower
        return max(self.upper - q * (self.upper - self.lower), self.lower)

    @property
    @_equation("EQ-DIST-UNIF-003")
    @_source("REF-CASELLA-BERGER-2002", where="Section 3.3", relation="background")
    def mean(self) -> float:
        """Return midpoint expectation ``(lower+upper)/2``.

        Equation:
            [EQ-DIST-UNIF-003].

        References:
            [REF-CASELLA-BERGER-2002, Section 3.3].

        """
        total = self.lower + self.upper
        if not math.isfinite(total):
            return 0.5 * self.lower + 0.5 * self.upper
        return 0.5 * total

    @property
    @_equation("EQ-DIST-UNIF-004")
    @_source("REF-CASELLA-BERGER-2002", where="Section 3.3", relation="background")
    def variance(self) -> float:
        """Return variance ``width^2/12``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned). A variance below the smallest
                double is returned rounded, as ``0.0`` or a subnormal.

        Equation:
            [EQ-DIST-UNIF-004].

        References:
            [REF-CASELLA-BERGER-2002, Section 3.3].

        """
        return finite_or_overflow(
            self.width * (self.width / 12.0), "Uniform", "variance"
        )

    @property
    @_equation("EQ-DIST-UNIF-004")
    @_source("REF-CASELLA-BERGER-2002", where="Section 3.3", relation="background")
    def std(self) -> float:
        """Return the standard deviation ``width / sqrt(12)``.

        Equation:
            [EQ-DIST-UNIF-004].

        References:
            [REF-CASELLA-BERGER-2002, Section 3.3].

        """
        root = math.sqrt(12.0)
        width = self.width
        if not math.isfinite(width):
            return self.upper / root - self.lower / root
        return width / root

    @_equation("EQ-DIST-UNIF-005")
    @_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible continuous uniform observations.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of observations in the support interval.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.

        References:
            [REF-DEVROYE-1986, Chapter II]. Sampling inverts
            [EQ-DIST-UNIF-005].

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        return tuple(
            self.lower + generator.random() * self.width for _ in range(checked_size)
        )
