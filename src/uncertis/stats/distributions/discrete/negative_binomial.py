"""Negative binomial distribution for failures before a target success."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, check_seed, resolve_stream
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
from uncertis.stats.distributions._base import (
    DiscreteDistribution,
    finite_or_overflow,
)
from uncertis.stats.distributions._continuous import safe_log
from uncertis.stats.distributions._log_tails import (
    guarded_log_tail,
    log_beta_tail,
    log_unit_pair,
)
from uncertis.stats.distributions._saddle import binomial_log_mass
from uncertis.stats.distributions._special import (
    regularized_beta,
    regularized_beta_pair,
)
from uncertis.stats.distributions.constraints import POSITIVE_FINITE, POSITIVE_INTEGER
from uncertis.stats.distributions.support import IntegerSupport


@dataclass(frozen=True, slots=True)
class NegativeBinomial(DiscreteDistribution):
    """Failures before the ``r``-th success in independent Bernoulli trials.

    Args:
        r: Positive integer target number of successes.
        p: Common success probability satisfying ``0 < p <= 1``.

    References:
        [REF-ROSS-2019, Section 4.5].

    """

    r: int
    p: float

    @_equation("EQ-DIST-NBIN-001")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def __post_init__(self) -> None:
        """Validate and normalize the success target and probability.

        Raises:
            TypeError: If ``r`` is not an integer or ``p`` is not real.
            ValueError: If ``r < 1`` or ``p`` is outside ``(0, 1]``.

        References:
            [EQ-DIST-NBIN-001], [REF-ROSS-2019, Section 4.5].

        """
        target = POSITIVE_INTEGER.validate(self.r, name="r")
        probability = POSITIVE_FINITE.validate_parameter(self.p, name="p")
        if probability > 1.0:
            raise ValueError("p must not exceed one")
        object.__setattr__(self, "r", target)
        object.__setattr__(self, "p", probability)

    @property
    @_equation("EQ-DIST-NBIN-001")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def support(self) -> IntegerSupport:
        """Return unbounded non-negative integer support.

        References:
            [EQ-DIST-NBIN-001], [REF-ROSS-2019, Section 4.5].

        """
        return IntegerSupport(0, None)

    @_equation("EQ-DIST-NBIN-001")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 5.2", relation="background")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def log_pmf(self, k: int) -> float:
        """Evaluate natural log mass at failure count ``k``.

        The mass is ``r / (r + k)`` times the binomial mass of ``r`` successes
        in ``r + k`` trials, evaluated in the saddle-point form of
        :meth:`Binomial.log_pmf` (no large logarithms are subtracted, so the
        error stays at a few units in the last place for counts up to the
        float range). Variables carry the derivatives of the ``lgamma``
        expression.

        Args:
            k: Candidate failure count before the ``r``-th success.

        Returns:
            Log mass, or negative infinity outside the support.

        Raises:
            TypeError: If ``k`` is not an integer.

        Equation:
            [EQ-DIST-NBIN-001].

        References:
            [REF-ROSS-2019, Section 4.5], [REF-NIST-DLMF-GAMMA, Section 5.2].

        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k < 0:
            return -math.inf
        if self.p == 1.0:
            return 0.0 if k == 0 else -math.inf
        numerator, denominator = primal(self.p).as_integer_ratio()
        accurate = math.log(self.r / (self.r + k)) + binomial_log_mass(
            self.r, self.r + k, numerator, denominator
        )
        if not is_variable(self.p):
            return accurate

        def closed_form() -> float:
            """Return the ``lgamma`` form of the log mass for its derivatives.

            References:
                [REF-ROSS-2019, Section 4.5], [REF-NIST-DLMF-GAMMA, Section 5.2].

            """
            log_coefficient = (
                admath.lgamma(k + self.r)
                - admath.lgamma(k + 1.0)
                - admath.lgamma(self.r)
            )
            return (
                log_coefficient
                + self.r * admath.log(self.p)
                + k * admath.log1p(-self.p)
            )

        return transfer_derivatives(accurate, closed_form)

    @_equation("EQ-DIST-NBIN-001")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def pmf(self, k: int) -> float:
        """Evaluate probability of ``k`` failures before the ``r``-th success.

        Args:
            k: Candidate failure count.

        Returns:
            Point mass, or zero outside the support.

        Raises:
            TypeError: If ``k`` is not an integer.

        Equation:
            [EQ-DIST-NBIN-001].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        log_mass = self.log_pmf(k)
        return 0.0 if log_mass == -math.inf else math.exp(log_mass)

    @_equation("EQ-DIST-NBIN-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def cdf(self, x: float) -> float:
        """Evaluate cumulative probability through ``floor(x)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Cumulative probability evaluated by a regularized beta function.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.
            ArithmeticError: If the beta continued fraction does not converge.

        Equation:
            [EQ-DIST-NBIN-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        point = require_finite_real(x, name="x")
        cutoff = math.floor(point)
        if cutoff < 0:
            return 0.0
        return regularized_beta(self.p, float(self.r), cutoff + 1.0)

    @_equation("EQ-DIST-NBIN-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def sf(self, x: float) -> float:
        """Evaluate the direct survival probability ``P(X > x)``.

        ``S(k) = I_(1-p)(k+1, r)``; the argument and its complement ``p`` are
        both passed to the incomplete beta function, so the small ``p`` is not
        recovered from a difference with one.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability evaluated without CDF subtraction.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.
            ArithmeticError: If the beta continued fraction does not converge.

        Equation:
            [EQ-DIST-NBIN-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        point = require_finite_real(x, name="x")
        cutoff = math.floor(point)
        if cutoff < 0:
            return 1.0
        return regularized_beta_pair(
            1.0 - self.p, self.p, cutoff + 1.0, float(self.r)
        )

    @_equation("EQ-DIST-BASE-007")
    @_source("REF-ROSS-2019", where="Section 4.8", relation="background")
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log F(x)`` from the incomplete function of the identity below.

        ``F(k) = I_p(r, k+1)``, the regularized incomplete beta function.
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
        if cutoff < 0 or self.p == 1.0:
            return safe_log(value)
        log_p, log_q = log_unit_pair(self.p)
        # Exact x (a + b) - a for x = p, a = r, b = k + 1, from the float p.
        offset = Fraction(self.p) * (self.r + cutoff + 1) - self.r
        return guarded_log_tail(
            lambda: log_beta_tail(float(self.r), cutoff + 1.0, log_p, log_q, offset),
            value,
        )

    @_equation("EQ-DIST-BASE-007")
    @_source("REF-ROSS-2019", where="Section 4.8", relation="background")
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x)`` from the incomplete function of the identity below.

        ``S(k) = I_(1-p)(k+1, r)``, the regularized incomplete beta function.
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
        if cutoff < 0:
            return safe_log(value)
        if self.p == 1.0:
            return -math.inf
        log_p, log_q = log_unit_pair(self.p)
        # Exact x (a + b) - a for x = 1 - p, a = k + 1, b = r.
        offset = self.r - Fraction(self.p) * (cutoff + 1 + self.r)
        return guarded_log_tail(
            lambda: log_beta_tail(cutoff + 1.0, float(self.r), log_q, log_p, offset),
            value,
        )

    @_equation("EQ-DIST-NBIN-005")
    @_source("REF-CASELLA-BERGER-2002", where="Chapter 2", relation="background")
    @_scientific_method(
        "uncertis.negative_binomial.quantile",
        operation="stats.distribution.inverse_cdf",
    )
    def quantile(self, probability: float) -> float:
        """Return the generalized inverse CDF by bracketing and bisection.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Smallest supported count whose CDF reaches the target; positive
            infinity at probability one for a non-degenerate law.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.
            ArithmeticError: If beta evaluation fails to converge.

        Equation:
            [EQ-DIST-NBIN-005].

        References:
            [REF-CASELLA-BERGER-2002, Chapter 2].

        """
        target = require_probability(probability, name="probability")
        if target == 0.0 or self.p == 1.0:
            return 0.0
        if target == 1.0:
            return math.inf
        lower = -1
        upper = max(1, math.ceil(self.mean))
        while self.cdf(upper) < target:
            lower = upper
            upper *= 2
        while upper - lower > 1:
            midpoint = (lower + upper) // 2
            if self.cdf(midpoint) >= target:
                upper = midpoint
            else:
                lower = midpoint
        return float(upper)

    @property
    @_equation("EQ-DIST-NBIN-003")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def mean(self) -> float:
        """Return expected failures ``r(1-p)/p``.

        Equation:
            [EQ-DIST-NBIN-003].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        return self.r * (1.0 - self.p) / self.p

    @property
    @_equation("EQ-DIST-NBIN-004")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def variance(self) -> float:
        """Return failure-count variance ``r(1-p)/p^2``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned where it is representable). A
                variance below the smallest double is returned rounded.

        Equation:
            [EQ-DIST-NBIN-004].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        return finite_or_overflow(
            self.r * (1.0 - self.p) / self.p / self.p, "NegativeBinomial", "variance"
        )

    @property
    @_equation("EQ-DIST-NBIN-004")
    @_source("REF-ROSS-2019", where="Section 4.5", relation="background")
    def std(self) -> float:
        """Return the standard deviation ``sqrt(r (1-p)) / p``.

        Raises:
            OverflowError: If the standard deviation exceeds float range.

        Equation:
            [EQ-DIST-NBIN-004].

        References:
            [REF-ROSS-2019, Section 4.5].

        """
        return finite_or_overflow(
            math.sqrt(self.r * (1.0 - self.p)) / self.p,
            "NegativeBinomial",
            "standard deviation",
        )

    @_equation("EQ-DIST-NBIN-001")
    @_source("REF-DEVROYE-1986", where="Chapter III", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[int, ...]:
        """Draw reproducible counts as sums of geometric waiting counts.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of failures before the ``r``-th success.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.

        References:
            [REF-DEVROYE-1986, Chapter III]. Sampling uses the independent-sum
            construction implied by [EQ-DIST-NBIN-001].

        """
        check_seed(seed)
        checked_size = require_non_negative_integer(size, name="size")
        if self.p == 1.0:
            return (0,) * checked_size
        generator = resolve_stream(seed).generator()
        log_failure = math.log1p(-self.p)
        return tuple(
            sum(
                math.floor(math.log1p(-generator.random()) / log_failure)
                for _ in range(self.r)
            )
            for _ in range(checked_size)
        )
