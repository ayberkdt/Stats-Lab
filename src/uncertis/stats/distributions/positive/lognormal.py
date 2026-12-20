"""Lognormal distribution with explicit log-location parameterization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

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
from uncertis.stats.distributions.constraints import FINITE_REAL, POSITIVE_FINITE
from uncertis.stats.distributions.location_scale.normal import Normal
from uncertis.stats.distributions.support import RealSupport

_STANDARD_NORMAL = NormalDist()


@dataclass(frozen=True, slots=True)
class LogNormal(ContinuousDistribution):
    """A lognormal law parameterized by ``log(X) ~ Normal(mu, sigma)``.

    Args:
        mu: Finite mean of the natural logarithm of ``X``.
        sigma: Finite positive standard deviation of the natural logarithm.

    References:
        [REF-NIST-DISTRIBUTIONS, Lognormal Distribution].

    """

    mu: float = 0.0
    sigma: float = 1.0

    @_equation("EQ-DIST-LN-001")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Section 1.3.6.6.9",
        review="locator_checked",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate and normalize log-location and log-scale parameters.

        Raises:
            TypeError: If a parameter is not real.
            ValueError: If a parameter is non-finite or ``sigma <= 0``.

        References:
            [EQ-DIST-LN-001], [REF-NIST-DISTRIBUTIONS].

        """
        object.__setattr__(
            self, "mu", FINITE_REAL.validate_parameter(self.mu, name="mu")
        )
        object.__setattr__(
            self, "sigma", POSITIVE_FINITE.validate_parameter(self.sigma, name="sigma")
        )

    @property
    @_equation("EQ-DIST-LN-001")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Section 1.3.6.6.9",
        review="locator_checked",
        relation="background",
    )
    def support(self) -> RealSupport:
        """Return strictly positive real support.

        References:
            [EQ-DIST-LN-001], [REF-NIST-DISTRIBUTIONS].

        """
        return RealSupport(0.0, None, lower_closed=False)

    @_equation("EQ-DIST-LN-001")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Lognormal Distribution",
        relation="background",
    )
    def log_pdf(self, x: float) -> float:
        """Evaluate the natural logarithm of the lognormal density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Log density on positive support and negative infinity otherwise.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-LN-001].

        References:
            [REF-NIST-DISTRIBUTIONS, Lognormal Distribution].

        """
        point = real_argument(x, name="x")
        if point <= 0.0:
            return -math.inf
        logarithm = admath.log(point)
        z = (logarithm - self.mu) / self.sigma
        return (
            -0.5 * z * z
            - admath.log(point)
            - admath.log(self.sigma)
            - 0.5 * admath.log(2.0 * math.pi)
        )

    @_equation("EQ-DIST-LN-001")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Lognormal Distribution",
        relation="background",
    )
    def pdf(self, x: float) -> float:
        """Evaluate the lognormal probability density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Density on positive support and zero otherwise.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-LN-001].

        References:
            [REF-NIST-DISTRIBUTIONS, Lognormal Distribution].

        """
        log_density = self.log_pdf(x)
        return density_from_log(log_density)

    @_equation("EQ-DIST-LN-002")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Section 1.3.6.6.9",
        review="locator_checked",
        relation="background",
    )
    @_source("REF-NIST-DLMF", where="Equation 7.2.2", relation="background")
    def cdf(self, x: float) -> float:
        """Evaluate the lognormal cumulative distribution function.

        Args:
            x: Finite real evaluation point.

        Returns:
            ``P(X <= x)`` with a stable error-function branch.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-LN-002].

        References:
            [REF-NIST-DISTRIBUTIONS], [REF-NIST-DLMF, Equation 7.2.2].

        """
        point = require_finite_real(x, name="x")
        if point <= 0.0:
            return 0.0
        z = (math.log(point) - self.mu) / (self.sigma * math.sqrt(2.0))
        return 0.5 * math.erfc(-z)

    @_equation("EQ-DIST-LN-002")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Section 1.3.6.6.9",
        review="locator_checked",
        relation="background",
    )
    @_source("REF-NIST-DLMF", where="Equation 7.2.2", relation="background")
    def sf(self, x: float) -> float:
        """Evaluate the direct lognormal survival function.

        Args:
            x: Finite real evaluation point.

        Returns:
            ``P(X > x)`` without subtracting a near-one CDF.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-LN-002].

        References:
            [REF-NIST-DISTRIBUTIONS], [REF-NIST-DLMF, Equation 7.2.2].

        """
        point = require_finite_real(x, name="x")
        if point <= 0.0:
            return 1.0
        z = (math.log(point) - self.mu) / (self.sigma * math.sqrt(2.0))
        return 0.5 * math.erfc(z)

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-NIST-DLMF", where="Equation 7.2.2", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log F(x)`` from the normal law of ``log x``.

        ``F(x) = Phi((log x - mu)/sigma)``; the accurate log tail of the
        normal law (which does not underflow) is used.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` at or below the support.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-NIST-DLMF, Equation 7.2.2].

        """
        if x <= 0.0:
            return -math.inf
        return Normal(self.mu, self.sigma).log_cdf(math.log(x))

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-NIST-DLMF", where="Equation 7.2.2", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x)`` from the normal law of ``log x``.

        The mirror of :meth:`_log_cdf_deep`.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-NIST-DLMF, Equation 7.2.2].

        """
        return Normal(self.mu, self.sigma).log_sf(math.log(x))

    @_equation("EQ-DIST-LN-003")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Section 1.3.6.6.9",
        review="locator_checked",
        relation="background",
    )
    @_source(
        "REF-PYTHON-STATISTICS",
        where="Python 3.12 statistics: statistics.NormalDist",
        review="locator_checked",
        relation="background",
        note="Statistics primitives used directly by the implementation.",
    )
    @_scientific_method(
        "uncertis.log_normal.quantile", operation="stats.distribution.inverse_cdf"
    )
    def quantile(self, probability: float) -> float:
        """Return the lognormal generalized inverse CDF.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Positive quantile, with endpoints zero and positive infinity.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.
            OverflowError: If a finite mathematical quantile exceeds float range.

        Equation:
            [EQ-DIST-LN-003].

        References:
            [REF-NIST-DISTRIBUTIONS], [REF-PYTHON-STATISTICS].

        """
        target = (
            probability
            if type(probability) is float and 0.0 <= probability <= 1.0
            else require_probability(probability, name="probability")
        )
        if target == 0.0:
            return 0.0
        if target == 1.0:
            return math.inf
        normal_quantile = NormalDist(mu=self.mu, sigma=self.sigma).inv_cdf(target)
        try:
            return math.exp(normal_quantile)
        except OverflowError as error:
            raise OverflowError("lognormal quantile exceeds float range") from error

    @_equation("EQ-DIST-ISF-001")
    @_source("REF-NIST-DLMF", where="Section 7.17", relation="background")
    @_source(
        "REF-PYTHON-STATISTICS",
        where='Section "NormalDist objects": NormalDist.inv_cdf',
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (docs.python.org).",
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
            [REF-NIST-DLMF, Section 7.17],
            [REF-PYTHON-STATISTICS, Section "NormalDist objects": NormalDist.inv_cdf].

        """
        q = (
            probability
            if type(probability) is float and 0.0 <= probability <= 1.0
            else require_probability(probability, name="probability")
        )
        if q == 0.0:
            return math.inf
        if q == 1.0:
            return 0.0
        try:
            return math.exp(self.mu - self.sigma * _STANDARD_NORMAL.inv_cdf(q))
        except OverflowError as error:
            raise OverflowError("lognormal quantile exceeds float range") from error

    @property
    @_equation("EQ-DIST-LN-004")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Lognormal Distribution",
        relation="background",
    )
    def mean(self) -> float:
        """Return the lognormal expected value.

        Raises:
            OverflowError: If the mathematical mean exceeds float range.

        Equation:
            [EQ-DIST-LN-004].

        References:
            [REF-NIST-DISTRIBUTIONS, Lognormal Distribution].

        """
        try:
            result = math.exp(self.mu + 0.5 * self.sigma**2)
        except OverflowError as error:
            raise OverflowError("lognormal mean exceeds float range") from error
        if not math.isfinite(result):
            raise OverflowError("lognormal mean exceeds float range")
        return result

    @property
    @_equation("EQ-DIST-LN-004")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Lognormal Distribution",
        relation="background",
    )
    def variance(self) -> float:
        """Return the lognormal variance.

        The variance is ``exp(2 log std)``, with the logarithm of the
        standard deviation formed first, so ``exp(2 mu + sigma^2)`` and
        ``expm1(sigma^2)`` are never formed separately (either of them can
        leave the float range while their product stays in it).

        Raises:
            OverflowError: If the mathematical variance exceeds float range.
                A variance below the smallest double is returned rounded, as
                ``0.0`` or a subnormal; ``std`` is still returned.

        Equation:
            [EQ-DIST-LN-004].

        References:
            [REF-NIST-DISTRIBUTIONS, Lognormal Distribution].

        """
        try:
            result = math.exp(2.0 * self._log_std())
        except OverflowError as error:
            raise OverflowError("lognormal variance exceeds float range") from error
        return finite_or_overflow(result, "lognormal", "variance")

    @property
    @_equation("EQ-DIST-LN-004")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Lognormal Distribution",
        relation="background",
    )
    def std(self) -> float:
        """Return the standard deviation ``exp(mu + sigma^2 / 2) sqrt(expm1(sigma^2))``.

        Raises:
            OverflowError: If the standard deviation exceeds float range.

        Equation:
            [EQ-DIST-LN-004].

        References:
            [REF-NIST-DISTRIBUTIONS, Lognormal Distribution].

        """
        try:
            result = math.exp(self._log_std())
        except OverflowError as error:
            raise OverflowError(
                "lognormal standard deviation exceeds float range"
            ) from error
        return finite_or_overflow(result, "lognormal", "standard deviation")

    @_equation("EQ-DIST-LN-004")
    @_source(
        "REF-NIST-DISTRIBUTIONS",
        where="Lognormal Distribution",
        relation="background",
    )
    def _log_std(self) -> float:
        """Return ``mu + sigma^2 / 2 + log(expm1(sigma^2)) / 2``.

        ``log(expm1(x))`` is ``x + log1p(-exp(-x))`` for ``x`` above 0.7 and
        ``log(x) + log(expm1(x) / x)`` below, so it neither overflows for
        large ``x`` nor loses the logarithm when ``sigma^2`` underflows.

        Equation:
            [EQ-DIST-LN-004].

        References:
            [REF-NIST-DISTRIBUTIONS, Lognormal Distribution].

        """
        squared_scale = self.sigma * self.sigma
        if squared_scale > 0.7:
            log_expm1 = squared_scale + math.log1p(-math.exp(-squared_scale))
        else:
            ratio = math.expm1(squared_scale) / squared_scale if squared_scale else 1.0
            log_expm1 = 2.0 * math.log(self.sigma) + math.log(ratio)
        return self.mu + 0.5 * squared_scale + 0.5 * log_expm1

    @_equation("EQ-DIST-LN-003")
    @_source("REF-DEVROYE-1986", where="Chapter IX", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible pseudo-random lognormal observations.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of strictly positive pseudo-random observations.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.
            OverflowError: If a generated logarithm exceeds float range.

        Equation:
            [EQ-DIST-LN-003].

        References:
            [REF-DEVROYE-1986, Chapter IX].

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        observations: list[float] = []
        for _ in range(checked_size):
            try:
                observation = math.exp(generator.gauss(self.mu, self.sigma))
            except OverflowError as error:
                raise OverflowError("lognormal sample exceeds float range") from error
            if observation == 0.0 or not math.isfinite(observation):
                raise OverflowError("lognormal sample is outside positive float range")
            observations.append(observation)
        return tuple(observations)
