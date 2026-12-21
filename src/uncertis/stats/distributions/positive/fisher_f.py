"""Fisher-Snedecor F distribution with two positive degrees of freedom."""

from __future__ import annotations

import math
import sys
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
    any_variable,
    primal,
    real_argument,
    transfer_derivatives,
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
    snap_to_double_grid,
    solve_tail_quantile,
)
from uncertis.stats.distributions._log_tails import log1pexp, log_beta_tail
from uncertis.stats.distributions._special import (
    LARGE_SHAPE,
    log_beta_function,
    log_beta_kernel,
    regularized_beta_pair,
)
from uncertis.stats.distributions.constraints import POSITIVE_FINITE
from uncertis.stats.distributions.support import RealSupport

# Below this one ratio is negligible beside the other: the density is a
# power of x times a factor that log1p resolves, and the form with a single
# log x is exact to rounding. The general form subtracts log x from a
# multiple of it there, and loses the logarithm altogether once the ratio is
# subnormal or zero.
_NEGLIGIBLE_RATIO = 2.0**-52


@dataclass(frozen=True, slots=True)
class FisherF(ContinuousDistribution):
    """The F law of ``(V_1/nu1) / (V_2/nu2)`` for independent chi-squares.

    Args:
        nu1: Finite positive numerator degrees of freedom.
        nu2: Finite positive denominator degrees of freedom.

    References:
        [REF-JKB-1995, Chapter 27], [REF-NIST-DISTRIBUTIONS, F Distribution].

    """

    nu1: float
    nu2: float

    @_equation("EQ-DIST-F-001")
    @_source("REF-JKB-1995", where="Chapter 27", relation="background")
    def __post_init__(self) -> None:
        """Validate both degrees of freedom.

        Raises:
            TypeError: If a parameter is not real.
            ValueError: If a parameter is non-finite or non-positive.

        References:
            [EQ-DIST-F-001], [REF-JKB-1995, Chapter 27].

        """
        object.__setattr__(
            self, "nu1", POSITIVE_FINITE.validate_parameter(self.nu1, name="nu1")
        )
        object.__setattr__(
            self, "nu2", POSITIVE_FINITE.validate_parameter(self.nu2, name="nu2")
        )

    @property
    @_equation("EQ-DIST-F-001")
    @_source("REF-JKB-1995", where="Chapter 27", relation="background")
    def support(self) -> RealSupport:
        """Return non-negative real support.

        References:
            [EQ-DIST-F-001], [REF-JKB-1995, Chapter 27].

        """
        return RealSupport(0.0, None, lower_closed=True)

    @_equation("EQ-DIST-F-002")
    @_source("REF-NIST-DLMF-BETA", where="Section 8.17", relation="background")
    def _ratios(self, point: float) -> tuple[float, float]:
        """Return ``y = nu1 x/(nu1 x + nu2)`` and ``1 - y`` without subtraction.

        Args:
            point: Validated positive point.

        Returns:
            The incomplete-beta argument and its complement.

        Equation:
            [EQ-DIST-F-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        numerator = self.nu1 * point
        if numerator == math.inf:
            return 1.0, 0.0
        denominator = numerator + self.nu2
        return numerator / denominator, self.nu2 / denominator

    @_equation("EQ-DIST-F-001")
    @_source("REF-JKB-1995", where="Chapter 27", relation="background")
    def _log_density_from_logs(self, point: float) -> float:
        """Return ``log f(x) + log B(nu1/2, nu2/2)`` from ``log x`` alone.

        With ``a = nu1/2``, ``b = nu2/2`` and ``w = log(nu1 x / nu2)``,
        ``f(x) B = (nu1/nu2)^a x^(a - 1) (1 + e^w)^(-(a + b))``. For
        ``w > 0`` the factor ``e^w`` is taken out,
        ``f(x) B = (nu2/nu1)^b x^(-(b + 1)) (1 + e^(-w))^(-(a + b))``. Each
        form contains ``log x`` once, so no product overflows, no ratio
        underflows and nothing cancels.

        Args:
            point: Validated positive point.

        Returns:
            The log-density without the beta-function term.

        Equation:
            [EQ-DIST-F-001].

        References:
            [REF-JKB-1995, Chapter 27].

        """
        half1, half2 = 0.5 * self.nu1, 0.5 * self.nu2
        log_point = math.log(point)
        log_scale = math.log(self.nu1) - math.log(self.nu2)
        w = log_scale + log_point
        if w <= 0.0:
            return (
                half1 * log_scale
                + (half1 - 1.0) * log_point
                - (half1 + half2) * math.log1p(math.exp(w))
            )
        return (
            -half2 * log_scale
            - (half2 + 1.0) * log_point
            - (half1 + half2) * math.log1p(math.exp(-w))
        )

    @_equation("EQ-DIST-AD-001")
    @_equation("EQ-DIST-F-001")
    @_source("REF-JKB-1995", where="Chapter 27", relation="background")
    def _variable_log_pdf(self, point: float) -> float:
        """Return the log-density when a degree of freedom or the point is a variable.

        The value is the float log-density at the primal values; the
        derivatives are those of ``(nu1/2) log y + (nu2/2) log(1 - y) - log x
        - log B(nu1/2, nu2/2)`` with ``y = nu1 x / (nu1 x + nu2)``
        ([EQ-DIST-AD-001]).

        References:
            [EQ-DIST-F-001], [EQ-DIST-AD-001], [REF-JKB-1995, Chapter 27].

        """
        nu1, nu2 = self.nu1, self.nu2
        accurate = FisherF(primal(nu1), primal(nu2)).log_pdf(primal(point))

        def closed_form() -> float:
            """Return the log-density written with ``admath``.

            References:
                [EQ-DIST-F-001], [REF-JKB-1995, Chapter 27].

            """
            if primal(point) == 0.0:
                return accurate
            half1, half2 = 0.5 * nu1, 0.5 * nu2
            denominator = nu1 * point + nu2
            log_beta = admath.lgamma(half1) + admath.lgamma(half2) - admath.lgamma(
                half1 + half2
            )
            return (
                half1 * admath.log(nu1 * point / denominator)
                + half2 * admath.log(nu2 / denominator)
                - admath.log(point)
                - log_beta
            )

        return transfer_derivatives(accurate, closed_form)

    @_equation("EQ-DIST-AD-001")
    @_equation("EQ-DIST-F-001")
    @_equation("EQ-NUM-STIRLING-001")
    @_source("REF-JKB-1995", where="Chapter 27", relation="background")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 5.11", relation="background")
    def log_pdf(self, x: float) -> float:
        """Evaluate the F log-density, including its endpoint limit.

        Args:
            x: Finite real evaluation point.

        Returns:
            Log density; at zero it is ``inf`` for ``nu1 < 2``, ``0`` for
            ``nu1 = 2``, and ``-inf`` for ``nu1 > 2``.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-F-001], [EQ-NUM-STIRLING-001], [EQ-DIST-AD-001].

        References:
            [REF-JKB-1995, Chapter 27], [REF-NIST-DLMF-GAMMA, Section 5.11].

        """
        point = real_argument(x, name="x")
        if any_variable(self.nu1, self.nu2, point):
            return self._variable_log_pdf(point)
        if point < 0.0:
            return -math.inf
        half1, half2 = 0.5 * self.nu1, 0.5 * self.nu2
        log_beta = log_beta_function(half1, half2)
        if point == 0.0:
            if self.nu1 < 2.0:
                return math.inf
            if self.nu1 > 2.0:
                return -math.inf
            return 0.0
        first, second = self._ratios(point)
        if min(first, second) < _NEGLIGIBLE_RATIO:
            return self._log_density_from_logs(point) - log_beta
        if max(half1, half2) >= LARGE_SHAPE and first > 0.0:
            # Exact offset y (a+b) - a = a b (x - 1) / (a x + b) keeps the
            # cancellation-free kernel independent of the rounding of y.
            a, b, value = Fraction(half1), Fraction(half2), Fraction(point)
            offset = a * b * (value - 1) / (a * value + b)
            return (
                log_beta_kernel(half1, half2, first, second, offset)
                - math.log(point)
            )
        # f(x) = y^(nu1/2) (1-y)^(nu2/2) / (x B(nu1/2, nu2/2)).
        return (
            half1 * math.log(first)
            + half2 * math.log(second)
            - math.log(point)
            - log_beta
        )

    @_equation("EQ-DIST-F-001")
    @_source("REF-JKB-1995", where="Chapter 27", relation="background")
    def pdf(self, x: float) -> float:
        """Evaluate the F probability density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Density value, possibly infinite at zero.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-F-001].

        References:
            [REF-JKB-1995, Chapter 27].

        """
        log_density = self.log_pdf(x)
        if log_density == math.inf:
            return math.inf
        return density_from_log(log_density)

    @_equation("EQ-DIST-F-002")
    @_equation("EQ-NUM-BETA-001")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def cdf(self, x: float) -> float:
        """Evaluate the F CDF ``I_y(nu1/2, nu2/2)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Lower-tail probability.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-F-002], [EQ-NUM-BETA-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        point = require_finite_real(x, name="x")
        if point <= 0.0:
            return 0.0
        first, second = self._ratios(point)
        return regularized_beta_pair(first, second, 0.5 * self.nu1, 0.5 * self.nu2)

    @_equation("EQ-DIST-F-002")
    @_equation("EQ-NUM-BETA-001")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def sf(self, x: float) -> float:
        """Evaluate the direct F survival function ``I_(1-y)(nu2/2, nu1/2)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability without subtracting the CDF from one.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-F-002], [EQ-NUM-BETA-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        point = require_finite_real(x, name="x")
        if point <= 0.0:
            return 1.0
        first, second = self._ratios(point)
        return regularized_beta_pair(second, first, 0.5 * self.nu2, 0.5 * self.nu1)

    @_equation("EQ-DIST-F-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def _solver_log_cdf(self, point: float) -> float:
        """Return ``log F(point)`` for the inversion, past the limits of the CDF.

        Args:
            point: Positive finite point.

        Returns:
            ``log`` of the CDF. Where the scaled point ``nu1 x`` overflows the
            CDF evaluates to one although ``F`` may be far below it, and the
            value is taken as ``log(1 - S)`` from the log-space survival
            function; where the CDF underflows to zero for a positive point
            the log-space tail evaluation takes over.

        Equation:
            [EQ-DIST-F-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        if self.nu1 * point == math.inf:
            tail = math.exp(self.log_sf(point))
            return math.log1p(-tail) if tail < 1.0 else -math.inf
        value = self.cdf(point)
        return safe_log(value) if value > 0.0 else self.log_cdf(point)

    @_equation("EQ-DIST-F-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def _solver_log_sf(self, point: float) -> float:
        """Return ``log S(point)`` for the inversion, past the overflow of ``nu1 x``.

        Args:
            point: Positive finite point.

        Returns:
            ``log`` of the survival function; the log-space tail evaluation
            takes over where ``S`` evaluates to zero for a finite point (the
            scaled point ``nu1 x`` overflows although ``S`` does not underflow).

        Equation:
            [EQ-DIST-F-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        value = self.sf(point)
        return safe_log(value) if value > 0.0 else self.log_sf(point)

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
        """Solve the tail equation on the log-coordinate ``t = log x``.

        A point of the solver in the subnormals or above ``2^1020`` is replaced
        by the smallest double ``x`` with ``F(x) >= p`` (``S(x) <= q``), compared
        on the smaller tail in log space; see
        :func:`~uncertis.stats.distributions._continuous.snap_to_double_grid`.
        A target that even the largest finite double does not reach gives
        ``inf``, and one reached by the smallest subnormal gives that
        subnormal rather than ``0.0`` (``F(0) = 0``).

        Args:
            lower: Target lower-tail probability in ``(0, 1)``.
            upper: Complementary target upper-tail probability.

        Returns:
            Positive quantile, possibly ``inf``.

        Equation:
            [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17], [REF-BRENT-1973, Chapter 4].

        """
        point = solve_tail_quantile(
            lower,
            upper,
            log_cdf=self._solver_log_cdf,
            log_sf=self._solver_log_sf,
            to_x=bounded_exp,
            start=0.0,
            minimum=LOG_MIN,
            maximum=LOG_MAX,
        )
        return snap_to_double_grid(
            point,
            lower,
            upper,
            log_cdf=self._solver_log_cdf,
            log_sf=self._solver_log_sf,
            small=sys.float_info.min,
            large=2.0**1020,
            top=sys.float_info.max,
            beyond=math.inf,
        )

    @_equation("EQ-NUM-LOGTAIL-002")
    @_source("REF-NIST-DLMF-BETA", where="Section 8.17", relation="background")
    def _exact_offset(self, x: float) -> Fraction | None:
        """Return the exact ``y (a + b) - a`` of the beta variable of ``F``.

        With ``a = nu1/2``, ``b = nu2/2`` and ``y = a x/(a x + b)`` the offset
        is ``a b (x - 1)/(a x + b)``, formed in rational arithmetic so that the
        rounding of ``y`` does not enter the kernel.

        Args:
            x: Positive finite point.

        Returns:
            The offset, or ``None`` when the shapes are small (not needed).

        Equation:
            [EQ-NUM-LOGTAIL-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        half1, half2 = 0.5 * self.nu1, 0.5 * self.nu2
        if max(half1, half2) < LARGE_SHAPE:
            return None
        a, b, point = Fraction(half1), Fraction(half2), Fraction(x)
        return a * b * (point - 1) / (a * point + b)

    @_equation("EQ-NUM-LOGTAIL-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log I_y(nu1/2, nu2/2)`` for ``y = nu1 x/(nu1 x + nu2)``.

        With ``t = log(nu1 x/nu2)``, ``log y = t - softplus(t)`` and
        ``log(1 - y) = -softplus(t)`` are formed without cancellation or
        underflow, then passed to
        :func:`~uncertis.stats.distributions._log_tails.log_beta_tail`.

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
        if x <= 0.0:
            return -math.inf
        log_ratio = math.log(self.nu1) + math.log(x) - math.log(self.nu2)
        log_softplus = log1pexp(log_ratio)
        result = log_beta_tail(
            0.5 * self.nu1,
            0.5 * self.nu2,
            log_ratio - log_softplus,
            -log_softplus,
            self._exact_offset(x),
        )
        return safe_log(value) if math.isnan(result) else result

    @_equation("EQ-NUM-LOGTAIL-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log I_(1-y)(nu2/2, nu1/2)`` for ``y = nu1 x/(nu1 x + nu2)``.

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
        if x <= 0.0:
            return safe_log(value)
        log_ratio = math.log(self.nu1) + math.log(x) - math.log(self.nu2)
        log_softplus = log1pexp(log_ratio)
        offset = self._exact_offset(x)
        result = log_beta_tail(
            0.5 * self.nu2,
            0.5 * self.nu1,
            -log_softplus,
            log_ratio - log_softplus,
            None if offset is None else -offset,
        )
        return safe_log(value) if math.isnan(result) else result

    @_equation("EQ-DIST-INV-001")
    @_source("REF-BRENT-1973", where="Chapter 4", relation="background")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def quantile(self, probability: float) -> float:
        """Return the F quantile by tail-aware numerical inversion.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            The smallest double ``x`` with ``F(x) >= p``: ``0.0`` only at
            ``p = 0``, the smallest subnormal when the target is reached
            there, and ``inf`` at one or when the largest finite double does
            not reach it.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17], [REF-BRENT-1973, Chapter 4].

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
            Critical value of the F law: the smallest double with
            ``S(x) <= q``, ``inf`` at ``q = 0`` or when the largest finite
            double does not reach ``q``.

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
            return 0.0
        return self._invert(1.0 - q, q)

    @property
    @_equation("EQ-DIST-F-003")
    @_source("REF-JKB-1995", where="Chapter 27", relation="background")
    def mean(self) -> float:
        """Return ``E[X] = nu2 / (nu2 - 2)``.

        Returns:
            Mean, or ``inf`` when ``nu2 <= 2``.

        Equation:
            [EQ-DIST-F-003].

        References:
            [REF-JKB-1995, Chapter 27].

        """
        if self.nu2 <= 2.0:
            return math.inf
        return self.nu2 / (self.nu2 - 2.0)

    @property
    @_equation("EQ-DIST-F-003")
    @_source("REF-JKB-1995", where="Chapter 27", relation="background")
    def variance(self) -> float:
        """Return ``2 nu2^2 (nu1+nu2-2) / (nu1 (nu2-2)^2 (nu2-4))``.

        Returns:
            Variance, or ``inf`` when ``nu2 <= 4``.

        Raises:
            OverflowError: If the variance is finite but exceeds float range
                (``std`` is still returned). A variance below the smallest
                double is returned rounded, as ``0.0`` or a subnormal.

        Equation:
            [EQ-DIST-F-003].

        References:
            [REF-JKB-1995, Chapter 27].

        """
        if self.nu2 <= 4.0:
            return math.inf
        ratio = self.nu2 / (self.nu2 - 2.0)
        spread = (self.nu1 + self.nu2 - 2.0) / self.nu1 / (self.nu2 - 4.0)
        return finite_or_overflow(2.0 * ratio * ratio * spread, "FisherF", "variance")

    @property
    @_equation("EQ-DIST-F-003")
    @_source("REF-JKB-1995", where="Chapter 27", relation="background")
    def std(self) -> float:
        """Return the standard deviation, ``inf`` when ``nu2 <= 4``.

        The square of ``nu2 / (nu2 - 2)`` and the product ``nu1 (nu2 - 4)``
        are never formed, so huge degrees of freedom stay in range.

        Raises:
            OverflowError: If the standard deviation exceeds float range.

        Equation:
            [EQ-DIST-F-003].

        References:
            [REF-JKB-1995, Chapter 27].

        """
        if self.nu2 <= 4.0:
            return math.inf
        ratio = self.nu2 / (self.nu2 - 2.0)
        spread = (self.nu1 + self.nu2 - 2.0) / self.nu1 / (self.nu2 - 4.0)
        return finite_or_overflow(
            ratio * math.sqrt(2.0 * spread), "FisherF", "standard deviation"
        )

    @_equation("EQ-DIST-F-004")
    @_equation("EQ-DIST-GAM-005")
    @_source("REF-DEVROYE-1986", where="Chapter IX", relation="background")
    @_source("REF-MARSAGLIA-TSANG-2000", where=None, relation="background")
    @_scientific_method(
        "uncertis.fisher_f.sample", operation="stats.distributions.random_draws"
    )
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible F observations as scaled chi-square ratios.

        ``X = (G_1 / (nu1/2)) / (G_2 / (nu2/2))`` with independent
        ``G_i ~ Gamma(nu_i/2, 1)``, combined in log space.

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
            [EQ-DIST-F-004], [EQ-DIST-GAM-005].

        References:
            [REF-DEVROYE-1986, Chapter IX], [REF-MARSAGLIA-TSANG-2000].

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        half1, half2 = 0.5 * self.nu1, 0.5 * self.nu2
        offset = math.log(half2) - math.log(half1)
        observations: list[float] = []
        for _ in range(checked_size):
            logarithm = (
                log_standard_gamma_variate(half1, generator)
                - log_standard_gamma_variate(half2, generator)
                + offset
            )
            if logarithm > LOG_MAX:
                raise OverflowError("F sample exceeds float range")
            observations.append(math.exp(logarithm) if logarithm > -745.2 else 0.0)
        return tuple(observations)
