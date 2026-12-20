"""Location-scale Student-t distribution with positive real degrees of freedom."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_non_negative_integer,
    require_probability,
)
from uncertis.numerics.special.polygamma import digamma
from uncertis.stats.distributions._autodiff import (
    admath,
    is_variable,
    primal,
    real_argument,
    with_value,
)
from uncertis.stats.distributions._base import (
    ContinuousDistribution,
    finite_or_overflow,
)
from uncertis.stats.distributions._continuous import (
    SINH_LIMIT,
    density_from_log,
    log_standard_gamma_variate,
    safe_log,
    solve_tail_quantile,
)
from uncertis.stats.distributions._log_tails import log1pexp, log_beta_tail
from uncertis.stats.distributions._special import (
    LARGE_SHAPE,
    log_beta_function,
    log_gamma_ratio,
    regularized_beta_pair,
)
from uncertis.stats.distributions.constraints import FINITE_REAL, POSITIVE_FINITE
from uncertis.stats.distributions.support import RealSupport

_DEEP_MAX_NU = 1e8
"""Largest ``nu`` for which the log-space tail is used at every point.

Above it the continued fraction of the incomplete beta function, evaluated at
``x = nu/(nu + t^2)`` within ``1e-6`` of one, loses more digits (1e-12 at
``nu = 1e10``) than the old route keeps in the band just above the switch, so
the old value is returned instead, except where
``t^2 >= _DEEP_MIN_RATIO nu`` (``x`` at least ``1e-4`` from one).
"""

_DEEP_MIN_RATIO = 1e-4


@dataclass(frozen=True, slots=True)
class StudentT(ContinuousDistribution):
    """A Student-t law ``X = mu + sigma T`` with ``T ~ t(nu)``.

    The standard density is ``Gamma((nu+1)/2) / (sqrt(nu pi) Gamma(nu/2))
    (1 + t^2/nu)^(-(nu+1)/2)``. ``nu = 1`` is the Cauchy law and
    ``nu -> inf`` approaches ``Normal(mu, sigma)``.

    Args:
        nu: Finite positive degrees of freedom (need not be an integer).
        mu: Finite location.
        sigma: Finite positive scale.

    References:
        [REF-JKB-1995, Chapter 28], [REF-NIST-DISTRIBUTIONS, t Distribution].

    """

    nu: float
    mu: float = 0.0
    sigma: float = 1.0

    @_equation("EQ-DIST-STT-001")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def __post_init__(self) -> None:
        """Validate degrees of freedom, location, and scale.

        Raises:
            TypeError: If a parameter is not real.
            ValueError: If a parameter is non-finite or ``nu, sigma <= 0``.

        References:
            [EQ-DIST-STT-001], [REF-JKB-1995, Chapter 28].

        """
        object.__setattr__(
            self, "nu", POSITIVE_FINITE.validate_parameter(self.nu, name="nu")
        )
        object.__setattr__(
            self, "mu", FINITE_REAL.validate_parameter(self.mu, name="mu")
        )
        object.__setattr__(
            self, "sigma", POSITIVE_FINITE.validate_parameter(self.sigma, name="sigma")
        )

    @property
    @_equation("EQ-DIST-STT-001")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def support(self) -> RealSupport:
        """Return the entire real line.

        References:
            [EQ-DIST-STT-001], [REF-JKB-1995, Chapter 28].

        """
        return RealSupport()

    @_equation("EQ-DIST-STT-002")
    @_equation("EQ-DIST-T-001")
    @_equation("EQ-NUM-BETA-001")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def _upper_standard_tail(self, magnitude: float) -> float:
        """Return ``P(T > |t|)`` for the standard t law.

        Uses ``I_(nu/(nu+t^2))(nu/2, 1/2)/2`` with both ``nu/(nu+t^2)`` and
        its complement ``t^2/(nu+t^2)`` formed directly, so neither the centre
        nor the tails (nor ``nu -> inf``) lose accuracy to ``1 - x``. When
        ``t^2`` or ``nu + t^2`` would overflow, the same ratios are formed
        from ``r = sqrt(nu)/|t|`` as ``r^2/(1+r^2)`` and ``1/(1+r^2)``; when
        even ``r^2`` underflows (``x < 1e-300``) the leading term
        ``x^(nu/2) / (nu B(nu/2, 1/2))`` of the incomplete-beta series is
        used in log space, whose relative error ``O(x)`` is far below
        rounding. Hence ``StudentT(1).cdf(-1e200) = 1/(pi 1e200)``.

        Args:
            magnitude: Non-negative standardized point ``|t|``.

        Returns:
            Upper-tail probability in ``[0, 1/2]``.

        Equation:
            [EQ-DIST-STT-002], [EQ-DIST-T-001], [EQ-NUM-BETA-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17], [REF-JKB-1995, Chapter 28].

        """
        if magnitude == math.inf:
            return 0.0
        squared = magnitude * magnitude
        denominator = self.nu + squared
        if denominator != math.inf:
            return 0.5 * regularized_beta_pair(
                self.nu / denominator, squared / denominator, 0.5 * self.nu, 0.5
            )
        ratio = math.sqrt(self.nu) / magnitude
        ratio_squared = ratio * ratio
        if ratio_squared >= 1e-300:
            scale = 1.0 + ratio_squared
            return 0.5 * regularized_beta_pair(
                ratio_squared / scale, 1.0 / scale, 0.5 * self.nu, 0.5
            )
        # I_x(nu/2, 1/2) = x^(nu/2) (1-x)^(1/2) / ((nu/2) B(nu/2, 1/2)) (1 + O(x))
        # with log x = 2 log r - log1p(r^2) and x < 1e-300.
        log_tail = (
            self.nu * math.log(ratio)
            - math.log(self.nu)
            - log_beta_function(0.5 * self.nu, 0.5)
        )
        return math.exp(log_tail) if log_tail > -745.2 else 0.0

    @_equation("EQ-DIST-STT-001")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def _standardized(self, x: float) -> float:
        """Validate ``x`` and return ``(x - mu) / sigma``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Standardized point.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        References:
            [EQ-DIST-STT-001], [REF-JKB-1995, Chapter 28].

        """
        return (real_argument(x, name="x") - self.mu) / self.sigma

    @_equation("EQ-DIST-AD-001")
    @_equation("EQ-DIST-STT-001")
    @_equation("EQ-NUM-STIRLING-001")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 5.11", relation="background")
    def log_pdf(self, x: float) -> float:
        """Evaluate the location-scale Student-t log-density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Natural log density.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-STT-001], [EQ-NUM-STIRLING-001], [EQ-DIST-AD-001].

        References:
            [REF-JKB-1995, Chapter 28], [REF-NIST-DLMF-GAMMA, Section 5.11].

        """
        z = self._standardized(x)
        ratio = abs(z) / admath.sqrt(self.nu)
        if ratio > 1e150:
            log_term = 2.0 * admath.log(ratio)
        else:
            log_term = admath.log1p(ratio * ratio)
        if 0.5 * self.nu >= LARGE_SHAPE:
            # lgamma((nu+1)/2) - lgamma(nu/2) from Stirling differences.
            log_ratio = log_gamma_ratio(0.5 * primal(self.nu), 0.5)
            if is_variable(self.nu):
                # Value from the Stirling form, derivatives from the
                # log-gamma difference ([EQ-DIST-AD-001]).
                difference = admath.lgamma(0.5 * (self.nu + 1.0)) - admath.lgamma(
                    0.5 * self.nu
                )
                log_ratio = with_value(log_ratio, difference)
        else:
            log_ratio = admath.lgamma(0.5 * (self.nu + 1.0)) - admath.lgamma(
                0.5 * self.nu
            )
        return (
            log_ratio
            - 0.5 * admath.log(self.nu * math.pi)
            - admath.log(self.sigma)
            - 0.5 * (self.nu + 1.0) * log_term
        )

    @_equation("EQ-DIST-STT-001")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def pdf(self, x: float) -> float:
        """Evaluate the location-scale Student-t density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Positive density value.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-STT-001].

        References:
            [REF-JKB-1995, Chapter 28].

        """
        log_density = self.log_pdf(x)
        return density_from_log(log_density)

    @_equation("EQ-DIST-STT-002")
    @_equation("EQ-DIST-T-001")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def cdf(self, x: float) -> float:
        """Evaluate the Student-t CDF through the incomplete beta function.

        Args:
            x: Finite real evaluation point.

        Returns:
            ``P(X <= x)`` with relative accuracy in the lower tail.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-STT-002], [EQ-DIST-T-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        z = self._standardized(x)
        if z < 0.0:
            return self._upper_standard_tail(-z)
        return 1.0 - self._upper_standard_tail(z)

    @_equation("EQ-DIST-STT-002")
    @_equation("EQ-DIST-T-001")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def sf(self, x: float) -> float:
        """Evaluate the direct Student-t survival function.

        Args:
            x: Finite real evaluation point.

        Returns:
            ``P(X > x)`` with relative accuracy in the upper tail.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-STT-002], [EQ-DIST-T-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        z = self._standardized(x)
        if z > 0.0:
            return self._upper_standard_tail(z)
        return 1.0 - self._upper_standard_tail(-z)

    @_equation("EQ-DIST-INV-001")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def _invert(self, lower: float, upper: float) -> float:
        """Solve the tail equation on the coordinate ``t = asinh(z)``.

        Args:
            lower: Target lower-tail probability in ``(0, 1)``.
            upper: Complementary target upper-tail probability.

        Returns:
            Real quantile.

        Equation:
            [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17], [REF-BRENT-1973, Chapter 4].

        """
        if lower == upper:
            return self.mu
        return solve_tail_quantile(
            lower,
            upper,
            log_cdf=lambda point: safe_log(self.cdf(point)),
            log_sf=lambda point: safe_log(self.sf(point)),
            to_x=lambda t: self.mu + self.sigma * math.sinh(t),
            start=0.0,
            minimum=-SINH_LIMIT,
            maximum=SINH_LIMIT,
        )

    @_equation("EQ-NUM-LOGTAIL-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log F(x)`` for the lower tail through the beta relation.

        ``F = I_w(nu/2, 1/2)/2`` with ``w = nu/(nu + z^2)`` for ``z < 0``;
        ``log w = log nu - 2 log|z| - log1p(nu/z^2)`` stays in log space
        (``w`` underflows near ``|z| = 1e200``) and
        ``log(1 - w) = -log1p(nu/z^2)``.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log F(x)``; ``-inf`` at or below the support.

        Raises:
            ArithmeticError: If the continued fraction does not converge.

        Equation:
            [EQ-NUM-LOGTAIL-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        z = self._standardized(x)
        if z >= 0.0:
            return safe_log(value)
        return self._log_standard_tail(-z, value)

    @_equation("EQ-NUM-LOGTAIL-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log S(x)`` for the upper tail through the beta relation.

        The mirror of :meth:`_log_cdf_deep`.

        Args:
            x: Finite real point.
            value: The family's own value, below ``LOG_TAIL_SWITCH``.

        Returns:
            ``log S(x)``.

        Raises:
            ArithmeticError: If the continued fraction does not converge.

        Equation:
            [EQ-NUM-LOGTAIL-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        z = self._standardized(x)
        if z <= 0.0:
            return safe_log(value)
        return self._log_standard_tail(z, value)

    @_equation("EQ-NUM-LOGTAIL-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def _log_standard_tail(self, magnitude: float, value: float) -> float:
        """Return ``log P(T > |t|)`` for the standard t law, in log space.

        Args:
            magnitude: Positive standardized point ``|t|``.
            value: The family's own probability, used if the beta route is
                not applicable.

        Returns:
            ``log(1/2) + log I_w(nu/2, 1/2)`` with ``log w`` and
            ``log(1 - w)`` formed from ``log(t^2/nu)`` by softplus.

        Raises:
            ArithmeticError: If the continued fraction does not converge.

        Equation:
            [EQ-NUM-LOGTAIL-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        if self.nu > _DEEP_MAX_NU and magnitude * magnitude < _DEEP_MIN_RATIO * self.nu:
            return safe_log(value)
        log_ratio = 2.0 * math.log(magnitude) - math.log(self.nu)
        # w = nu/(nu + t^2) and 1 - w = t^2/(nu + t^2) through softplus of
        # log(t^2/nu): neither logarithm cancels, whichever of w and 1 - w is
        # the larger.
        log_w = -log1pexp(log_ratio)
        log_complement = -log1pexp(-log_ratio)
        nu, squared = Fraction(self.nu), Fraction(magnitude) ** 2
        offset = nu * (1 - squared) / (2 * (nu + squared))
        result = log_beta_tail(0.5 * self.nu, 0.5, log_w, log_complement, offset)
        if math.isnan(result):
            return safe_log(value)
        return math.log(0.5) + result

    @_equation("EQ-DIST-INV-001")
    @_equation("EQ-DIST-STT-002")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def quantile(self, probability: float) -> float:
        """Return the Student-t quantile by tail-aware numerical inversion.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Real quantile, with infinite endpoints at zero and one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-INV-001], [EQ-DIST-STT-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17], [REF-BRENT-1973, Chapter 4].

        """
        target = require_probability(probability, name="probability")
        if target == 0.0:
            return -math.inf
        if target == 1.0:
            return math.inf
        return self._invert(target, 1.0 - target)

    @_equation("EQ-DIST-INV-001")
    @_equation("EQ-DIST-ISF-001")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def isf(self, probability: float) -> float:
        """Return the inverse survival function ``x`` with ``S(x) = q``.

        Args:
            probability: Upper-tail probability ``q`` in ``[0, 1]``.

        Returns:
            Real quantile, with infinite endpoints at zero and one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If ``probability`` lies outside ``[0, 1]``.

        Equation:
            [EQ-DIST-ISF-001], [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17], [REF-BRENT-1973, Chapter 4].

        """
        q = require_probability(probability, name="probability")
        if q == 0.0:
            return math.inf
        if q == 1.0:
            return -math.inf
        return self._invert(1.0 - q, q)

    @property
    @_equation("EQ-DIST-STT-003")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def mean(self) -> float:
        """Return ``E[X] = mu`` for ``nu > 1``.

        Returns:
            ``mu``, or ``nan`` for ``nu <= 1`` where the mean is undefined
            (the integral is of the form ``inf - inf``).

        Equation:
            [EQ-DIST-STT-003].

        References:
            [REF-JKB-1995, Chapter 28].

        """
        if self.nu <= 1.0:
            return math.nan
        return self.mu

    @property
    @_equation("EQ-DIST-STT-003")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def variance(self) -> float:
        """Return ``sigma^2 nu / (nu - 2)`` for ``nu > 2``.

        Returns:
            Variance, ``inf`` for ``1 < nu <= 2``, and ``nan`` for ``nu <= 1``
            (a central moment about an undefined mean).

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned). A variance below the smallest
                double is returned rounded, as ``0.0`` or a subnormal.

        Equation:
            [EQ-DIST-STT-003].

        References:
            [REF-JKB-1995, Chapter 28].

        """
        if self.nu <= 1.0:
            return math.nan
        if self.nu <= 2.0:
            return math.inf
        return finite_or_overflow(
            self.sigma * (self.sigma * (self.nu / (self.nu - 2.0))),
            "StudentT",
            "variance",
        )

    @property
    @_equation("EQ-DIST-STT-003")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def std(self) -> float:
        """Return ``sigma sqrt(nu / (nu - 2))`` for ``nu > 2``.

        Returns:
            Standard deviation, ``inf`` for ``1 < nu <= 2``, and ``nan`` for
            ``nu <= 1``.

        Equation:
            [EQ-DIST-STT-003].

        References:
            [REF-JKB-1995, Chapter 28].

        """
        if self.nu <= 1.0:
            return math.nan
        if self.nu <= 2.0:
            return math.inf
        return self.sigma * math.sqrt(self.nu / (self.nu - 2.0))

    @property
    @_equation("EQ-DIST-STT-005")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def skewness(self) -> float:
        """Return ``0`` for ``nu > 3`` and ``nan`` otherwise.

        Equation:
            [EQ-DIST-STT-005].

        References:
            [REF-JKB-1995, Chapter 28].

        """
        return 0.0 if self.nu > 3.0 else math.nan

    @property
    @_equation("EQ-DIST-STT-005")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def kurtosis(self) -> float:
        """Return the excess kurtosis ``6 / (nu - 4)`` for ``nu > 4``.

        Returns:
            ``6/(nu - 4)``; ``inf`` for ``2 < nu <= 4`` (divergent fourth
            moment, finite variance); ``nan`` for ``nu <= 2``.

        Equation:
            [EQ-DIST-STT-005].

        References:
            [REF-JKB-1995, Chapter 28].

        """
        if self.nu > 4.0:
            return 6.0 / (self.nu - 4.0)
        return math.inf if self.nu > 2.0 else math.nan

    @property
    @_equation("EQ-DIST-STT-005")
    @_source("REF-COVER-THOMAS-2006", where="Chapter 8", relation="background")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def entropy(self) -> float:
        """Return the differential entropy of the location-scale t law.

        ``H = (nu+1)/2 [psi((nu+1)/2) - psi(nu/2)] + log(sqrt(nu)
        B(nu/2, 1/2)) + log sigma``.

        Equation:
            [EQ-DIST-STT-005].

        References:
            [REF-JKB-1995, Chapter 28], [REF-COVER-THOMAS-2006, Chapter 8].

        """
        half = 0.5 * self.nu
        return (
            0.5
            * (self.nu + 1.0)
            * (digamma(half + 0.5) - digamma(half))
            + 0.5 * math.log(self.nu)
            + log_beta_function(half, 0.5)
            + math.log(self.sigma)
        )

    @_equation("EQ-DIST-GAM-005")
    @_equation("EQ-DIST-STT-004")
    @_source("REF-DEVROYE-1986", where="Chapter IX", relation="background")
    @_source("REF-MARSAGLIA-TSANG-2000", where=None, relation="background")
    @_scientific_method(
        "uncertis.student_t.sample", operation="stats.distributions.random_draws"
    )
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible Student-t observations as normal/chi ratios.

        ``T = Z / sqrt(V / nu)`` with ``Z ~ N(0, 1)`` and
        ``V = 2 G``, ``G ~ Gamma(nu/2, 1)``.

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
            [EQ-DIST-STT-004], [EQ-DIST-GAM-005].

        References:
            [REF-DEVROYE-1986, Chapter IX], [REF-MARSAGLIA-TSANG-2000].

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        log_half_nu = math.log(0.5 * self.nu)
        observations: list[float] = []
        for _ in range(checked_size):
            normal = generator.gauss(0.0, 1.0)
            log_gamma = log_standard_gamma_variate(0.5 * self.nu, generator)
            factor = math.exp(min(0.5 * (log_half_nu - log_gamma), 709.0))
            observations.append(self.mu + self.sigma * normal * factor)
        return tuple(observations)
