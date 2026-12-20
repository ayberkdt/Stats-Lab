"""Binomial distribution with stable log-mass and finite-support operations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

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
    is_variable,
    primal,
    transfer_derivatives,
)
from uncertis.stats.distributions._base import DiscreteDistribution
from uncertis.stats.distributions._continuous import safe_log
from uncertis.stats.distributions._log_tails import (
    guarded_log_tail,
    log_beta_tail,
    log_unit_pair,
)
from uncertis.stats.distributions._saddle import binomial_log_mass
from uncertis.stats.distributions._special import regularized_beta_pair
from uncertis.stats.distributions.constraints import NON_NEGATIVE_INTEGER, PROBABILITY
from uncertis.stats.distributions.support import IntegerSupport

# Largest trial count whose distribution function is a direct mass sum;
# above it the regularized incomplete beta function is used.
_DIRECT_SUM_MAX_TRIALS = 256


@dataclass(frozen=True, slots=True)
class Binomial(DiscreteDistribution):
    """The number of successes in ``n`` independent Bernoulli trials.

    Args:
        n: Non-negative integer trial count.
        p: Success probability in ``[0, 1]``.

    References:
        [REF-ROSS-2019, Section 4.3].

    """

    n: int
    p: float

    @_equation("EQ-DIST-BIN-001")
    @_source("REF-ROSS-2019", where="Section 4.3", relation="background")
    def __post_init__(self) -> None:
        """Validate and normalize trial count and success probability.

        Raises:
            TypeError: If ``n`` is not an integer or ``p`` is not real.
            ValueError: If ``n < 0`` or ``p`` is outside ``[0, 1]``.

        References:
            [EQ-DIST-BIN-001], [REF-ROSS-2019, Section 4.3].

        """
        object.__setattr__(self, "n", NON_NEGATIVE_INTEGER.validate(self.n, name="n"))
        object.__setattr__(self, "p", PROBABILITY.validate_parameter(self.p, name="p"))

    @property
    @_equation("EQ-DIST-BIN-001")
    @_source("REF-ROSS-2019", where="Section 4.3", relation="background")
    def support(self) -> IntegerSupport:
        """Return the finite integer support ``{0, ..., n}``.

        References:
            [EQ-DIST-BIN-001], [REF-ROSS-2019, Section 4.3].

        """
        return IntegerSupport(0, self.n)

    @_equation("EQ-DIST-BIN-001")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 5.2", relation="background")
    @_source("REF-ROSS-2019", where="Section 4.3", relation="background")
    def log_pmf(self, k: int) -> float:
        """Evaluate the natural logarithm of binomial probability mass.

        For ``0 < k < n`` the value is the saddle-point form
        ``delta(n) - delta(k) - delta(n - k) - D0(k, n p) - D0(n - k, n q)
        + log(n / (2 pi k (n - k))) / 2`` with ``k - n p`` formed exactly from
        the float ``p``; the edges are ``n log(q)`` and ``n log(p)``. No large
        logarithms are subtracted, so the error stays at a few units in the
        last place for trial counts up to the float range. Variables carry
        the derivatives of the ``lgamma`` expression.

        Args:
            k: Candidate integer success count.

        Returns:
            ``log(P(X=k))`` or negative infinity outside the support.

        Raises:
            TypeError: If ``k`` is not an integer.

        Equation:
            [EQ-DIST-BIN-001].

        References:
            [REF-ROSS-2019, Section 4.3], [REF-NIST-DLMF-GAMMA, Section 5.2].

        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if not self.support.contains(k):
            return -math.inf
        if self.p == 0.0:
            return 0.0 if k == 0 else -math.inf
        if self.p == 1.0:
            return 0.0 if k == self.n else -math.inf
        numerator, denominator = primal(self.p).as_integer_ratio()
        accurate = binomial_log_mass(k, self.n, numerator, denominator)
        if not is_variable(self.p):
            return accurate

        def closed_form() -> float:
            """Return the ``lgamma`` form of the log mass for its derivatives.

            References:
                [REF-ROSS-2019, Section 4.3], [REF-NIST-DLMF-GAMMA, Section 5.2].

            """
            log_coefficient = (
                admath.lgamma(self.n + 1.0)
                - admath.lgamma(k + 1.0)
                - admath.lgamma(self.n - k + 1.0)
            )
            return (
                log_coefficient
                + k * admath.log(self.p)
                + (self.n - k) * admath.log1p(-self.p)
            )

        return transfer_derivatives(accurate, closed_form)

    @_equation("EQ-DIST-BIN-001")
    @_source("REF-ROSS-2019", where="Section 4.3", relation="background")
    def pmf(self, k: int) -> float:
        """Evaluate binomial probability mass at integer ``k``.

        Args:
            k: Candidate integer success count.

        Returns:
            ``P(X=k)``; zero outside ``{0, ..., n}``.

        Raises:
            TypeError: If ``k`` is not an integer.

        Equation:
            [EQ-DIST-BIN-001].

        References:
            [REF-ROSS-2019, Section 4.3].

        """
        log_mass = self.log_pmf(k)
        return 0.0 if log_mass == -math.inf else math.exp(log_mass)

    @_equation("EQ-DIST-BIN-002")
    @_equation("EQ-NUM-BETA-001")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17(i), Eq. (8.17.5)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (dlmf.nist.gov). Earlier "
            "locator: Section 8.17."
        ),
    )
    @_source("REF-ROSS-2019", where="Section 4.3", relation="background")
    def cdf(self, x: float) -> float:
        """Evaluate the binomial cumulative distribution function.

        For ``n <= 256`` the lower tail is summed below the mean and the
        complementary upper tail above it (``math.fsum``, near-exact). For
        larger ``n`` the identity ``F(k) = I_(1-p)(n - k, k + 1)`` is used:
        the regularized incomplete beta function selects the smaller tail
        before any complement and needs a bounded number of
        continued-fraction terms instead of the ``O(n)`` terms of a sum.

        Args:
            x: Finite real evaluation point.

        Returns:
            ``P(X <= x)`` in ``[0, 1]``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-BIN-002], [EQ-NUM-BETA-001].

        References:
            [REF-ROSS-2019, Section 4.3], [REF-NIST-DLMF-BETA, Section 8.17].

        """
        point = require_finite_real(x, name="x")
        cutoff = math.floor(point)
        if cutoff < 0:
            return 0.0
        if cutoff >= self.n:
            return 1.0
        if self.n <= _DIRECT_SUM_MAX_TRIALS:
            if cutoff < self.mean:
                result = math.fsum(self.pmf(k) for k in range(cutoff + 1))
            else:
                upper_tail = math.fsum(
                    self.pmf(k) for k in range(cutoff + 1, self.n + 1)
                )
                result = 1.0 - upper_tail
            return max(0.0, min(1.0, result))
        if self.p == 0.0:
            return 1.0
        if self.p == 1.0:
            return 0.0
        return regularized_beta_pair(
            1.0 - self.p, self.p, float(self.n - cutoff), cutoff + 1.0
        )

    @_equation("EQ-DIST-BIN-002")
    @_equation("EQ-NUM-BETA-001")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17(i), Eq. (8.17.5)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (dlmf.nist.gov). Earlier "
            "locator: Section 8.17."
        ),
    )
    @_source("REF-ROSS-2019", where="Section 4.3", relation="background")
    def sf(self, x: float) -> float:
        """Evaluate the direct binomial survival probability ``P(X>x)``.

        The upper-tail masses are summed for ``n <= 256``; for larger ``n``
        ``S(k) = I_p(k + 1, n - k)`` is evaluated directly. Neither form
        subtracts the CDF from one, so small upper tails keep their relative
        accuracy.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability without CDF subtraction.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-BIN-002], [EQ-NUM-BETA-001].

        References:
            [REF-ROSS-2019, Section 4.3], [REF-NIST-DLMF-BETA, Section 8.17].

        """
        point = require_finite_real(x, name="x")
        cutoff = math.floor(point)
        if cutoff < 0:
            return 1.0
        if cutoff >= self.n:
            return 0.0
        if self.n <= _DIRECT_SUM_MAX_TRIALS:
            # Each mass carries the rounding of exp(log mass), so the sum can
            # exceed one by a few units in the last place; clamp it as the
            # CDF is clamped (an unclamped S(0) > 1 made isf(1) wrong).
            upper_tail = math.fsum(self.pmf(k) for k in range(cutoff + 1, self.n + 1))
            return max(0.0, min(1.0, upper_tail))
        if self.p == 0.0:
            return 0.0
        if self.p == 1.0:
            return 1.0
        return regularized_beta_pair(
            self.p, 1.0 - self.p, cutoff + 1.0, float(self.n - cutoff)
        )

    @_equation("EQ-DIST-BASE-007")
    @_source("REF-ROSS-2019", where="Section 4.8", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log F(x)`` from the incomplete function of the identity below.

        ``F(k) = I_(1-p)(n-k, k+1)``, the regularized incomplete beta function.
        Used where ``cdf`` is below ``LOG_TAIL_SWITCH``. If the
        routine does not converge or the point is not in the tail it
        handles, the old value ``safe_log(value)`` is returned.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` below the support.

        Equation:
            [EQ-DIST-BASE-007].

        References:
            [REF-ROSS-2019, Section 4.8].

        """
        cutoff = math.floor(x)
        if cutoff < 0 or cutoff >= self.n or self.p in (0.0, 1.0):
            return safe_log(value)
        log_p, log_q = log_unit_pair(self.p)
        # Exact x (a + b) - a for x = 1 - p, a = n - k, b = k + 1, from the
        # float p itself (exp(log p) is a unit in the last place away from p).
        offset = (cutoff + 1) - Fraction(self.p) * (self.n + 1)
        return guarded_log_tail(
            lambda: log_beta_tail(self.n - cutoff, cutoff + 1.0, log_q, log_p, offset),
            value,
        )

    @_equation("EQ-DIST-BASE-007")
    @_source("REF-ROSS-2019", where="Section 4.8", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x)`` from the incomplete function of the identity below.

        ``S(k) = I_p(k+1, n-k)``, the regularized incomplete beta function.
        Used where ``sf`` is below ``LOG_TAIL_SWITCH``; otherwise as
        :meth:`_log_cdf_deep`.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``; ``-inf`` at the top of the support.

        Equation:
            [EQ-DIST-BASE-007].

        References:
            [REF-ROSS-2019, Section 4.8].

        """
        cutoff = math.floor(x)
        if cutoff < 0 or self.p == 1.0:
            return safe_log(value)
        if cutoff >= self.n or self.p == 0.0:
            return -math.inf
        log_p, log_q = log_unit_pair(self.p)
        # Exact x (a + b) - a for x = p, a = k + 1, b = n - k.
        offset = Fraction(self.p) * (self.n + 1) - (cutoff + 1)
        return guarded_log_tail(
            lambda: log_beta_tail(cutoff + 1.0, self.n - cutoff, log_p, log_q, offset),
            value,
        )

    @_equation("EQ-DIST-BIN-005")
    @_source("REF-CASELLA-BERGER-2002", where="Chapter 2", relation="background")
    @_scientific_method(
        "uncertis.binomial.quantile", operation="stats.distribution.inverse_cdf"
    )
    def quantile(self, probability: float) -> float:
        """Return the binomial generalized inverse CDF by binary search.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Smallest supported count whose CDF reaches the target; at
            probability one the largest count with positive mass (``n``, or
            ``0`` when ``p = 0``), even where the floating-point CDF rounds
            to one at a smaller count.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-BIN-005].

        References:
            [REF-CASELLA-BERGER-2002, Chapter 2].

        """
        target = require_probability(probability, name="probability")
        if target == 1.0:
            return 0.0 if self.p == 0.0 else float(self.n)
        lower = 0
        upper = self.n
        while lower < upper:
            midpoint = (lower + upper) // 2
            if self.cdf(midpoint) >= target:
                upper = midpoint
            else:
                lower = midpoint + 1
        return float(lower)

    @property
    @_equation("EQ-DIST-BIN-003")
    @_source("REF-ROSS-2019", where="Section 4.3", relation="background")
    def mean(self) -> float:
        """Return expected success count ``n p``.

        Equation:
            [EQ-DIST-BIN-003].

        References:
            [REF-ROSS-2019, Section 4.3].

        """
        return self.n * self.p

    @property
    @_equation("EQ-DIST-BIN-004")
    @_source("REF-ROSS-2019", where="Section 4.3", relation="background")
    def variance(self) -> float:
        """Return success-count variance ``n p (1-p)``.

        Equation:
            [EQ-DIST-BIN-004].

        References:
            [REF-ROSS-2019, Section 4.3].

        """
        return self.n * self.p * (1.0 - self.p)

    @_source("REF-DEVROYE-1986", where="Chapter X", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[int, ...]:
        """Draw reproducible binomial observations by Bernoulli aggregation.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of success counts.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.

        References:
            [REF-DEVROYE-1986, Chapter X]. Sampling uses the defining Bernoulli-
            sum construction and introduces no new equation.

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        return tuple(
            sum(generator.random() < self.p for _ in range(self.n))
            for _ in range(checked_size)
        )

