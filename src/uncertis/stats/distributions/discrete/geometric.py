"""Geometric distribution for failures before the first success."""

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
from uncertis.stats.distributions._autodiff import admath
from uncertis.stats.distributions._base import (
    DiscreteDistribution,
    finite_or_overflow,
)
from uncertis.stats.distributions._continuous import safe_log
from uncertis.stats.distributions._log_tails import log_one_minus_exp_neg
from uncertis.stats.distributions.constraints import POSITIVE_FINITE
from uncertis.stats.distributions.support import IntegerSupport


@dataclass(frozen=True, slots=True)
class Geometric(DiscreteDistribution):
    """Failures before the first success in independent Bernoulli trials.

    This zero-based parameterization has support ``{0, 1, ...}``. It is not the
    alternate convention that counts the successful trial itself.

    Args:
        p: Success probability satisfying ``0 < p <= 1``.

    References:
        [REF-ROSS-2019, Section 4.5].

    """

    p: float

    @_equation("EQ-DIST-GEOM-001")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def __post_init__(self) -> None:
        """Validate and normalize the success probability.

        Raises:
            TypeError: If ``p`` is not real.
            ValueError: If ``p`` is non-finite or outside ``(0, 1]``.

        References:
            [EQ-DIST-GEOM-001], [REF-ROSS-2019, Section 4.5].

        """
        checked = POSITIVE_FINITE.validate_parameter(self.p, name="p")
        if checked > 1.0:
            raise ValueError("p must not exceed one")
        object.__setattr__(self, "p", checked)

    @property
    @_equation("EQ-DIST-GEOM-001")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def support(self) -> IntegerSupport:
        """Return unbounded non-negative integer support.

        References:
            [EQ-DIST-GEOM-001], [REF-ROSS-2019, Section 4.5].

        """
        return IntegerSupport(0, None)

    @_equation("EQ-DIST-GEOM-001")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def log_pmf(self, k: int) -> float:
        """Evaluate natural log mass at failure count ``k``.

        Args:
            k: Candidate failure count.

        Returns:
            Log mass, or negative infinity outside the support.

        Raises:
            TypeError: If ``k`` is not an integer.

        Equation:
            [EQ-DIST-GEOM-001].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k < 0:
            return -math.inf
        if self.p == 1.0:
            return 0.0 if k == 0 else -math.inf
        return admath.log(self.p) + k * admath.log1p(-self.p)

    @_equation("EQ-DIST-GEOM-001")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def pmf(self, k: int) -> float:
        """Evaluate probability of exactly ``k`` failures before success.

        Args:
            k: Candidate failure count.

        Returns:
            ``P(X=k)``; zero outside the support.

        Raises:
            TypeError: If ``k`` is not an integer.

        Equation:
            [EQ-DIST-GEOM-001].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        log_mass = self.log_pmf(k)
        return 0.0 if log_mass == -math.inf else math.exp(log_mass)

    @_equation("EQ-DIST-GEOM-002")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def cdf(self, x: float) -> float:
        """Evaluate probability of at most ``floor(x)`` failures.

        Args:
            x: Finite real evaluation point.

        Returns:
            Cumulative probability in ``[0, 1]``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-GEOM-002].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        point = require_finite_real(x, name="x")
        cutoff = math.floor(point)
        if cutoff < 0:
            return 0.0
        if self.p == 1.0:
            return 1.0
        if cutoff == 0:
            return self.p
        return -math.expm1((cutoff + 1) * math.log1p(-self.p))

    @_equation("EQ-DIST-GEOM-002")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def sf(self, x: float) -> float:
        """Evaluate the direct survival probability ``P(X > x)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability without subtracting a near-one CDF.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-GEOM-002].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        point = require_finite_real(x, name="x")
        cutoff = math.floor(point)
        if cutoff < 0:
            return 1.0
        if self.p == 1.0:
            return 0.0
        return math.exp((cutoff + 1) * math.log1p(-self.p))

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log F(x) = log(1 - (1-p)^(k+1))`` with ``k = floor(x)``.

        Used where ``cdf`` is below ``LOG_TAIL_SWITCH`` (a success probability below
        that bound). The cumulative hazard ``h = -(k+1) log1p(-p)`` may
        underflow, so its logarithm ``log(k+1) + log(-log1p(-p))`` is used.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` below the support.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        cutoff = math.floor(x)
        if cutoff < 0 or self.p == 1.0:
            return safe_log(value)
        if cutoff == 0:
            return math.log(self.p)
        return log_one_minus_exp_neg(
            math.log(cutoff + 1) + math.log(-math.log1p(-self.p))
        )

    @_equation("EQ-DIST-BASE-006")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x) = (k+1) log1p(-p)`` with ``k = floor(x)``.

        Used where ``sf`` is below ``LOG_TAIL_SWITCH``; ``-inf`` where the product
        exceeds the double range.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``; ``-inf`` at the top of the support.

        Equation:
            [EQ-DIST-BASE-006].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        cutoff = math.floor(x)
        if cutoff < 0:
            return safe_log(value)
        if self.p == 1.0:
            return -math.inf
        try:
            return (cutoff + 1) * math.log1p(-self.p)
        except OverflowError:
            return -math.inf

    @_equation("EQ-DIST-GEOM-005")
    @_source("REF-CASELLA-BERGER-2002", where="Chapter 2", relation="background")
    @_scientific_method(
        "uncertis.geometric.quantile", operation="stats.distribution.inverse_cdf"
    )
    def quantile(self, probability: float) -> float:
        """Return the generalized inverse CDF at ``probability``.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Smallest supported count whose CDF reaches ``probability``;
            positive infinity at probability one for a non-degenerate law.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-GEOM-005].

        References:
            [REF-CASELLA-BERGER-2002, Chapter 2].

        """
        target = require_probability(probability, name="probability")
        if target == 0.0 or self.p == 1.0:
            return 0.0
        if target == 1.0:
            return math.inf
        estimate = math.ceil(math.log1p(-target) / math.log1p(-self.p) - 1.0)
        return float(max(0, estimate))

    @property
    @_equation("EQ-DIST-GEOM-003")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def mean(self) -> float:
        """Return expected failures ``(1-p)/p``.

        Equation:
            [EQ-DIST-GEOM-003].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        return (1.0 - self.p) / self.p

    @property
    @_equation("EQ-DIST-GEOM-004")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def variance(self) -> float:
        """Return failure-count variance ``(1-p)/p^2``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned where it is representable). A
                variance below the smallest double is returned rounded.

        Equation:
            [EQ-DIST-GEOM-004].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        return finite_or_overflow(
            (1.0 - self.p) / self.p / self.p, "Geometric", "variance"
        )

    @property
    @_equation("EQ-DIST-GEOM-004")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def std(self) -> float:
        """Return the standard deviation ``sqrt(1-p) / p``.

        Raises:
            OverflowError: If the standard deviation exceeds float range.

        Equation:
            [EQ-DIST-GEOM-004].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        return finite_or_overflow(
            math.sqrt(1.0 - self.p) / self.p, "Geometric", "standard deviation"
        )

    @_equation("EQ-DIST-GEOM-002")
    @_source("REF-DEVROYE-1986", where="Chapter III", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[int, ...]:
        """Draw reproducible failure counts by inverse transformation.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of non-negative failure counts.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.

        References:
            [REF-DEVROYE-1986, Chapter III]. Sampling inverts
            [EQ-DIST-GEOM-002].

        """
        stream = resolve_stream(seed)  # also where no number is drawn
        checked_size = require_non_negative_integer(size, name="size")
        if self.p == 1.0:
            return (0,) * checked_size
        generator = stream.generator()
        log_failure = math.log1p(-self.p)
        return tuple(
            math.floor(math.log1p(-generator.random()) / log_failure)
            for _ in range(checked_size)
        )
