"""Gamma distribution in the shape-rate parameterization."""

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
from uncertis.stats.distributions._autodiff import (
    admath,
    any_variable,
    primal,
    real_argument,
    with_value,
)
from uncertis.stats.distributions._base import (
    ContinuousDistribution,
    finite_or_overflow,
)
from uncertis.stats.distributions._continuous import (
    LOG_MAX,
    LOG_MIN,
    bounded_exp,
    density_from_log,
    log_standard_gamma_variate,
    safe_log,
    solve_tail_quantile,
)
from uncertis.stats.distributions._log_tails import (
    log_gamma_lower_tail,
    log_gamma_upper_tail,
)
from uncertis.stats.distributions._special import (
    LARGE_SHAPE,
    log_gamma_kernel,
    regularized_gamma_p,
    regularized_gamma_q,
)
from uncertis.stats.distributions.constraints import POSITIVE_FINITE
from uncertis.stats.distributions.support import RealSupport


@dataclass(frozen=True, slots=True)
class Gamma(ContinuousDistribution):
    """A gamma law with shape ``k`` and rate ``lambda`` (scale ``1/lambda``).

    Density ``f(x) = lambda^k x^(k-1) exp(-lambda x) / Gamma(k)`` on ``x >= 0``.
    ``Gamma(1, lambda)`` is ``Exponential(lambda)`` and ``Gamma(nu/2, 1/2)``
    is the chi-square law with ``nu`` degrees of freedom.

    Args:
        shape: Finite positive shape ``k``.
        rate: Finite positive rate ``lambda``.

    References:
        [REF-JKB-1994, Chapter 17], [REF-NIST-DISTRIBUTIONS, Gamma
        Distribution].

    """

    shape: float
    rate: float = 1.0

    @_equation("EQ-DIST-GAM-001")
    @_source("REF-JKB-1994", where="Chapter 17", relation="background")
    def __post_init__(self) -> None:
        """Validate and normalize shape and rate.

        Raises:
            TypeError: If a parameter is not real.
            ValueError: If a parameter is non-finite or non-positive.

        References:
            [EQ-DIST-GAM-001], [REF-JKB-1994, Chapter 17].

        """
        object.__setattr__(
            self, "shape", POSITIVE_FINITE.validate_parameter(self.shape, name="shape")
        )
        object.__setattr__(
            self, "rate", POSITIVE_FINITE.validate_parameter(self.rate, name="rate")
        )

    @classmethod
    @_equation("EQ-DIST-GAM-001")
    @_source("REF-JKB-1994", where="Chapter 17", relation="background")
    def from_scale(cls, shape: float, scale: float) -> Gamma:
        """Build a gamma law from shape and scale ``theta = 1/rate``.

        Args:
            shape: Finite positive shape ``k``.
            scale: Finite positive scale ``theta``.

        Returns:
            ``Gamma(shape, 1/scale)``.

        Raises:
            TypeError: If a parameter is not real.
            ValueError: If a parameter is non-finite or non-positive.

        Equation:
            [EQ-DIST-GAM-001].

        References:
            [REF-JKB-1994, Chapter 17].

        """
        checked = POSITIVE_FINITE.validate(scale, name="scale")
        return cls(shape, 1.0 / checked)

    @property
    @_equation("EQ-DIST-GAM-001")
    @_source("REF-JKB-1994", where="Chapter 17", relation="background")
    def scale(self) -> float:
        """Return the scale ``theta = 1/rate``.

        References:
            [EQ-DIST-GAM-001], [REF-JKB-1994, Chapter 17].

        """
        return 1.0 / self.rate

    @property
    @_equation("EQ-DIST-GAM-001")
    @_source("REF-JKB-1994", where="Chapter 17", relation="background")
    def support(self) -> RealSupport:
        """Return non-negative real support.

        References:
            [EQ-DIST-GAM-001], [REF-JKB-1994, Chapter 17].

        """
        return RealSupport(0.0, None, lower_closed=True)

    @_equation("EQ-DIST-GAM-002")
    @_source("REF-PYTHON-MATH", where=None, relation="background")
    def _scaled(self, point: float) -> float:
        """Return ``lambda x`` with overflow mapped to infinity.

        Args:
            point: Validated non-negative point.

        Returns:
            Scaled point, possibly infinite.

        References:
            [EQ-DIST-GAM-002], [REF-PYTHON-MATH].

        """
        return self.rate * point

    @_equation("EQ-DIST-AD-001")
    @_equation("EQ-DIST-GAM-001")
    @_equation("EQ-NUM-STIRLING-001")
    @_source("REF-JKB-1994", where="Chapter 17", relation="background")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 5.11", relation="background")
    def log_pdf(self, x: float) -> float:
        """Evaluate the gamma log-density, including its endpoint limit.

        Args:
            x: Finite real evaluation point.

        Returns:
            Log density; at zero it is ``inf`` for ``k < 1``, ``log lambda``
            for ``k = 1``, and ``-inf`` for ``k > 1``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-GAM-001], [EQ-NUM-STIRLING-001], [EQ-DIST-AD-001].

        References:
            [REF-JKB-1994, Chapter 17], [REF-NIST-DLMF-GAMMA, Section 5.11].

        """
        point = real_argument(x, name="x")
        if point < 0.0:
            return -math.inf
        if point == 0.0:
            if self.shape < 1.0:
                return math.inf
            if self.shape == 1.0:
                return admath.log(self.rate)
            return -math.inf
        scaled = self._scaled(point)
        if scaled == math.inf:
            return -math.inf
        closed_form = not (self.shape >= LARGE_SHAPE and scaled > 0.0)
        if closed_form or any_variable(self.shape, self.rate, point):
            log_density = (
                self.shape * admath.log(self.rate)
                + (self.shape - 1.0) * admath.log(point)
                - scaled
                - admath.lgamma(self.shape)
            )
            if closed_form:
                return log_density
        else:
            log_density = 0.0
        # k log(lambda x) - lambda x - lgamma(k) without differencing
        # lgamma(k) (size k log k) against k log(lambda x); variables take
        # their derivatives from the closed form ([EQ-DIST-AD-001]).
        shape, rate, value = primal(self.shape), primal(self.rate), primal(point)
        accurate = log_gamma_kernel(shape, value, rate) - math.log(value)
        return with_value(accurate, log_density)

    @_equation("EQ-DIST-GAM-001")
    @_source("REF-JKB-1994", where="Chapter 17", relation="background")
    def pdf(self, x: float) -> float:
        """Evaluate the gamma probability density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Density value, possibly infinite at zero when ``k < 1``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-GAM-001].

        References:
            [REF-JKB-1994, Chapter 17].

        """
        log_density = self.log_pdf(x)
        if log_density == math.inf:
            return math.inf
        return density_from_log(log_density)

    @_equation("EQ-DIST-GAM-002")
    @_equation("EQ-NUM-GAMMA-001")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.2", relation="background")
    def cdf(self, x: float) -> float:
        """Evaluate the gamma CDF as ``P(k, lambda x)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Lower regularized incomplete gamma probability.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-GAM-002], [EQ-NUM-GAMMA-001].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.2].

        """
        point = require_finite_real(x, name="x")
        if point <= 0.0:
            return 0.0
        scaled = self._scaled(point)
        if scaled == math.inf:
            return 1.0
        return regularized_gamma_p(self.shape, scaled)

    @_equation("EQ-DIST-GAM-002")
    @_equation("EQ-NUM-GAMMA-001")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.2", relation="background")
    def sf(self, x: float) -> float:
        """Evaluate the direct gamma survival function ``Q(k, lambda x)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability without subtracting the CDF from one.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-GAM-002], [EQ-NUM-GAMMA-001].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.2].

        """
        point = require_finite_real(x, name="x")
        if point <= 0.0:
            return 1.0
        scaled = self._scaled(point)
        if scaled == math.inf:
            return 0.0
        return regularized_gamma_q(self.shape, scaled)

    @_equation("EQ-DIST-GAM-003")
    @_equation("EQ-DIST-INV-001")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.10", relation="background")
    def _invert(self, lower: float, upper: float) -> float:
        """Solve the tail equation on the log-coordinate ``t = log x``.

        Args:
            lower: Target lower-tail probability in ``(0, 1)``.
            upper: Complementary target upper-tail probability.

        Returns:
            Positive quantile.

        Equation:
            [EQ-DIST-INV-001], [EQ-DIST-GAM-003].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.10], [REF-BRENT-1973, Chapter 4].

        """
        return solve_tail_quantile(
            lower,
            upper,
            log_cdf=lambda point: safe_log(self.cdf(point)),
            log_sf=lambda point: safe_log(self.sf(point)),
            to_x=bounded_exp,
            start=math.log(self.shape / self.rate),
            minimum=LOG_MIN,
            maximum=LOG_MAX,
        )

    @_equation("EQ-NUM-LOGTAIL-001")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.2", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log P(shape, rate x)`` from the log-space series.

        Used where ``cdf`` is below ``LOG_TAIL_SWITCH``; see
        :func:`~uncertis.stats.distributions._log_tails.log_gamma_lower_tail`.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` at or below the support.

        Raises:
            ArithmeticError: If the series does not converge.

        Equation:
            [EQ-NUM-LOGTAIL-001].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.2].

        """
        if x <= 0.0:
            return -math.inf
        return log_gamma_lower_tail(self.shape, x, self.rate)

    @_equation("EQ-NUM-LOGTAIL-001")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.2", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log Q(shape, rate x)`` from the log-space continued fraction.

        Used where ``sf`` is below ``LOG_TAIL_SWITCH``; see
        :func:`~uncertis.stats.distributions._log_tails.log_gamma_upper_tail`.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``.

        Raises:
            ArithmeticError: If the continued fraction does not converge.

        Equation:
            [EQ-NUM-LOGTAIL-001].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.2].

        """
        return log_gamma_upper_tail(self.shape, x, self.rate)

    @_equation("EQ-DIST-GAM-003")
    @_equation("EQ-DIST-INV-001")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.10", relation="background")
    @_scientific_method(
        "uncertis.gamma.quantile", operation="stats.distributions.inverse_cdf"
    )
    def quantile(self, probability: float) -> float:
        """Return the gamma quantile by tail-aware numerical inversion.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Non-negative quantile, ``0`` at zero and ``inf`` at one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-GAM-003], [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.10], [REF-BRENT-1973, Chapter 4].

        """
        target = require_probability(probability, name="probability")
        if target == 0.0:
            return 0.0
        if target == 1.0:
            return math.inf
        return self._invert(target, 1.0 - target)

    @_equation("EQ-DIST-INV-001")
    @_equation("EQ-DIST-ISF-001")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 8.10", relation="background")
    def isf(self, probability: float) -> float:
        """Return the inverse survival function ``x`` with ``S(x) = q``.

        Args:
            probability: Upper-tail probability ``q`` in ``[0, 1]``.

        Returns:
            Quantile matched through ``log Q(k, lambda x) = log q``.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If ``probability`` lies outside ``[0, 1]``.

        Equation:
            [EQ-DIST-ISF-001], [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-GAMMA, Section 8.10], [REF-BRENT-1973, Chapter 4].

        """
        q = require_probability(probability, name="probability")
        if q == 0.0:
            return math.inf
        if q == 1.0:
            return 0.0
        return self._invert(1.0 - q, q)

    @property
    @_equation("EQ-DIST-GAM-004")
    @_source("REF-JKB-1994", where="Chapter 17", relation="background")
    def mean(self) -> float:
        """Return ``E[X] = k / lambda``.

        Equation:
            [EQ-DIST-GAM-004].

        References:
            [REF-JKB-1994, Chapter 17].

        """
        return self.shape / self.rate

    @property
    @_equation("EQ-DIST-GAM-004")
    @_source("REF-JKB-1994", where="Chapter 17", relation="background")
    def variance(self) -> float:
        """Return ``Var(X) = k / lambda^2``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned). A variance below the smallest
                double is returned rounded, as ``0.0`` or a subnormal.

        Equation:
            [EQ-DIST-GAM-004].

        References:
            [REF-JKB-1994, Chapter 17].

        """
        return finite_or_overflow(
            self.shape / self.rate / self.rate, "Gamma", "variance"
        )

    @property
    @_equation("EQ-DIST-GAM-004")
    @_source("REF-JKB-1994", where="Chapter 17", relation="background")
    def std(self) -> float:
        """Return the standard deviation ``sqrt(k) / lambda``.

        Raises:
            OverflowError: If the standard deviation exceeds float range.

        Equation:
            [EQ-DIST-GAM-004].

        References:
            [REF-JKB-1994, Chapter 17].

        """
        return finite_or_overflow(
            math.sqrt(self.shape) / self.rate, "Gamma", "standard deviation"
        )

    @_equation("EQ-DIST-GAM-005")
    @_source("REF-MARSAGLIA-TSANG-2000", where=None, relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible gamma observations by Marsaglia-Tsang.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of non-negative pseudo-random observations; for very small
            shapes a variate may underflow to ``0.0``.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.

        Equation:
            [EQ-DIST-GAM-005].

        References:
            [REF-MARSAGLIA-TSANG-2000].

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        log_scale = -math.log(self.rate)
        observations: list[float] = []
        for _ in range(checked_size):
            logarithm = log_standard_gamma_variate(self.shape, generator) + log_scale
            if logarithm > LOG_MAX:
                raise OverflowError("gamma sample exceeds float range")
            observations.append(math.exp(logarithm) if logarithm > -745.2 else 0.0)
        return tuple(observations)
