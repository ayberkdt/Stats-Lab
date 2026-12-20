"""Two-parameter Weibull distribution with positive shape and scale."""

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
class Weibull(ContinuousDistribution):
    """A Weibull law with shape ``k`` and scale ``scale``.

    Args:
        shape: Finite positive shape parameter ``k``.
        scale: Finite positive scale parameter ``lambda``.

    References:
        [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

    """

    shape: float
    scale: float = 1.0

    @_equation("EQ-DIST-WEIB-001")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Section 1.3.6.6.8",
        review="locator_checked",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate and normalize shape and scale.

        Raises:
            TypeError: If a parameter is not real.
            ValueError: If a parameter is non-finite or non-positive.

        References:
            [EQ-DIST-WEIB-001], [REF-NIST-DISTRIBUTIONS].

        """
        object.__setattr__(
            self, "shape", POSITIVE_FINITE.validate_parameter(self.shape, name="shape")
        )
        object.__setattr__(
            self, "scale", POSITIVE_FINITE.validate_parameter(self.scale, name="scale")
        )

    @property
    @_equation("EQ-DIST-WEIB-001")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Section 1.3.6.6.8",
        review="locator_checked",
        relation="background",
    )
    def support(self) -> RealSupport:
        """Return non-negative real support.

        References:
            [EQ-DIST-WEIB-001], [REF-NIST-DISTRIBUTIONS].

        """
        return RealSupport(0.0, None, lower_closed=True)

    @_equation("EQ-DIST-WEIB-001")
    @_source(
        "REF-PYTHON-MATH",
        where="Python 3.12 math: math.inf",
        review="locator_checked",
        relation="background",
    )
    def _powered_ratio(self, point: float) -> float:
        """Return ``(point/scale)^shape`` with overflow mapped to infinity.

        Args:
            point: A validated positive point.

        Returns:
            Non-negative power or positive infinity on floating-point overflow.

        References:
            [EQ-DIST-WEIB-001], [REF-PYTHON-MATH].

        """
        try:
            return admath.pow(point / self.scale, self.shape)
        except OverflowError:
            return math.inf

    @_equation("EQ-DIST-WEIB-001")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    def log_pdf(self, x: float) -> float:
        """Evaluate the Weibull log-density, including its endpoint limit.

        Args:
            x: Finite real evaluation point.

        Returns:
            Log density; the value at zero may be infinite when ``shape < 1``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-WEIB-001].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        point = real_argument(x, name="x")
        if point < 0.0:
            return -math.inf
        if point == 0.0:
            if self.shape < 1.0:
                return math.inf
            if self.shape == 1.0:
                return -admath.log(self.scale)
            return -math.inf
        powered = self._powered_ratio(point)
        return (
            admath.log(self.shape)
            - admath.log(self.scale)
            + (self.shape - 1.0) * admath.log(point / self.scale)
            - powered
        )

    @_equation("EQ-DIST-WEIB-001")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    def pdf(self, x: float) -> float:
        """Evaluate the Weibull probability density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Density on non-negative support and zero below support.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-WEIB-001].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        log_density = self.log_pdf(x)
        return density_from_log(log_density)

    @_equation("EQ-DIST-WEIB-002")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Section 1.3.6.6.8",
        review="locator_checked",
        relation="background",
    )
    @_source(
        "REF-PYTHON-MATH",
        where="Python 3.12 math: math.expm1",
        review="locator_checked",
        relation="background",
        note="Documented behavior of directly called math primitives.",
    )
    def cdf(self, x: float) -> float:
        """Evaluate the Weibull CDF with stable near-zero subtraction.

        Args:
            x: Finite real evaluation point.

        Returns:
            Cumulative probability at ``x``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-WEIB-002].

        References:
            [REF-NIST-DISTRIBUTIONS], [REF-PYTHON-MATH].

        """
        point = require_finite_real(x, name="x")
        if point <= 0.0:
            return 0.0
        powered = self._powered_ratio(point)
        return 1.0 if powered == math.inf else -math.expm1(-powered)

    @_equation("EQ-DIST-WEIB-002")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    def sf(self, x: float) -> float:
        """Evaluate the direct Weibull survival function.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability without subtracting the CDF from one.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-WEIB-002].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        point = require_finite_real(x, name="x")
        if point <= 0.0:
            return 1.0
        return math.exp(-self._powered_ratio(point))

    @_equation("EQ-DIST-BASE-006")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log(1 - exp(-u))`` as ``log u`` for ``u = (x/scale)^shape``.

        Used where ``cdf`` is below ``LOG_TAIL_SWITCH``. Then ``1 - exp(-u) = u`` to
        double precision and ``log u = shape (log x - log scale)`` is formed
        directly, because ``u`` itself may underflow.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` at or below the support.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        if x <= 0.0:
            return -math.inf
        return self.shape * (math.log(x) - math.log(self.scale))

    @_equation("EQ-DIST-BASE-006")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x) = -u`` for ``u = (x/scale)^shape``.

        Used where ``sf`` is below ``LOG_TAIL_SWITCH``; ``-inf`` when ``u`` exceeds
        the double range (the exact value is then not a double).

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        powered = self._powered_ratio(x)
        return -powered

    @_equation("EQ-DIST-WEIB-003")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    @_scientific_method(
        "uncertis.weibull.quantile", operation="stats.distribution.inverse_cdf"
    )
    def quantile(self, probability: float) -> float:
        """Return the Weibull generalized inverse CDF.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Non-negative quantile, with positive infinity at one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.
            OverflowError: If a finite mathematical quantile exceeds float range.

        Equation:
            [EQ-DIST-WEIB-003].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        target = require_probability(probability, name="probability")
        if target == 1.0:
            return math.inf
        powered = math.pow(-math.log1p(-target), 1.0 / self.shape)
        result = self.scale * powered
        if not math.isfinite(result):
            raise OverflowError("Weibull quantile exceeds float range")
        return result

    @_equation("EQ-DIST-ISF-001")
    @_source("REF-NIST-DLMF", where="Section 7.17", relation="background")
    @_source("REF-PYTHON-STATISTICS", where=None, relation="background")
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
        result = float(self.scale * (-math.log(q)) ** (1.0 / self.shape))
        if not math.isfinite(result):
            raise OverflowError("Weibull quantile exceeds float range")
        return result

    @property
    @_equation("EQ-DIST-WEIB-004")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    def mean(self) -> float:
        """Return the Weibull expected value.

        Raises:
            OverflowError: If the mathematical mean exceeds float range.

        Equation:
            [EQ-DIST-WEIB-004].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        try:
            result = self.scale * math.gamma(1.0 + 1.0 / self.shape)
        except (OverflowError, ValueError) as error:
            raise OverflowError("Weibull mean exceeds float range") from error
        if not math.isfinite(result):
            raise OverflowError("Weibull mean exceeds float range")
        return result

    @property
    @_equation("EQ-DIST-WEIB-005")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    def variance(self) -> float:
        """Return the Weibull variance.

        Raises:
            OverflowError: If the mathematical variance exceeds float range.
                A variance below the smallest double is returned rounded, as
                ``0.0`` or a subnormal; ``std`` is still returned.

        Equation:
            [EQ-DIST-WEIB-005].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        factor = self._variance_factor()
        return finite_or_overflow(
            self.scale * (self.scale * factor), "Weibull", "variance"
        )

    @property
    @_equation("EQ-DIST-WEIB-005")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    def std(self) -> float:
        """Return the standard deviation ``scale sqrt(g2 - g1^2)``.

        Raises:
            OverflowError: If the standard deviation (or the variance factor)
                exceeds float range.

        Equation:
            [EQ-DIST-WEIB-005].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        return finite_or_overflow(
            self.scale * math.sqrt(self._variance_factor()),
            "Weibull",
            "standard deviation",
        )

    @_equation("EQ-DIST-WEIB-005")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    def _variance_factor(self) -> float:
        """Return ``Gamma(1 + 2/k) - Gamma(1 + 1/k)^2``, the variance over ``scale^2``.

        Raises:
            OverflowError: If a gamma factor exceeds float range.

        Equation:
            [EQ-DIST-WEIB-005].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        try:
            first = math.gamma(1.0 + 1.0 / self.shape)
            second = math.gamma(1.0 + 2.0 / self.shape)
            result = second - first**2
        except (OverflowError, ValueError) as error:
            raise OverflowError("Weibull variance exceeds float range") from error
        if not math.isfinite(result):
            raise OverflowError("Weibull variance exceeds float range")
        return max(0.0, result)

    @_equation("EQ-DIST-WEIB-006")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Weibull Distribution",
        relation="background",
    )
    @_scientific_method(
        "uncertis.weibull.hazard", operation="stats.distribution.hazard_rate"
    )
    def hazard(self, x: float) -> float:
        """Evaluate the Weibull hazard rate, including its zero limit.

        Args:
            x: Finite real point on or above the support boundary.

        Returns:
            Instantaneous failure rate.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite or below zero.

        Equation:
            [EQ-DIST-WEIB-006].

        References:
            [REF-NIST-DISTRIBUTIONS, Weibull Distribution].

        """
        point = require_finite_real(x, name="x")
        if point < 0.0:
            raise ValueError("hazard is undefined below support")
        if point == 0.0:
            if self.shape < 1.0:
                return math.inf
            if self.shape == 1.0:
                return 1.0 / self.scale
            return 0.0
        try:
            return (self.shape / self.scale) * math.pow(
                point / self.scale, self.shape - 1.0
            )
        except OverflowError:
            return math.inf

    @_equation("EQ-DIST-WEIB-003")
    @_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible inverse-transform Weibull observations.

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
            [EQ-DIST-WEIB-003].

        References:
            [REF-DEVROYE-1986, Chapter II].

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        observations: list[float] = []
        for _ in range(checked_size):
            observation = self.scale * math.pow(
                -math.log1p(-generator.random()), 1.0 / self.shape
            )
            if not math.isfinite(observation):
                raise OverflowError("Weibull sample exceeds float range")
            observations.append(observation)
        return tuple(observations)
