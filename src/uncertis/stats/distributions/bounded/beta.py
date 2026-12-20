"""Beta distribution on the unit interval with two positive shapes."""

from __future__ import annotations

import math
import sys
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
    transfer_derivatives,
)
from uncertis.stats.distributions._base import ContinuousDistribution
from uncertis.stats.distributions._continuous import (
    LOGIT_LIMIT,
    density_from_log,
    expit,
    log_standard_gamma_variate,
    safe_log,
    snap_to_double_grid,
    solve_tail_quantile,
)
from uncertis.stats.distributions._log_tails import log_beta_tail, log_unit_pair
from uncertis.stats.distributions._special import (
    LARGE_SHAPE,
    beta_entropy_nats,
    log_beta_function,
    log_beta_kernel,
    regularized_beta_pair,
)
from uncertis.stats.distributions.constraints import POSITIVE_FINITE
from uncertis.stats.distributions.support import RealSupport

# Below this value the unit-shape closed form replaces the reflected fraction.
_SHAPE_ONE_SWITCH = 1e-3
# The logit coordinate cannot resolve doubles above this point or subnormals;
# there the quantile is taken from the grid of doubles itself.
_UPPER_GRID_WINDOW = 1.0 - 2.0**-40


@dataclass(frozen=True, slots=True)
class Beta(ContinuousDistribution):
    """A beta law with shapes ``alpha`` and ``beta`` on ``[0, 1]``.

    Density ``f(x) = x^(alpha-1) (1-x)^(beta-1) / B(alpha, beta)``.
    ``Beta(1, 1)`` is ``Uniform(0, 1)``.

    Args:
        alpha: Finite positive first shape.
        beta: Finite positive second shape.

    References:
        [REF-JKB-1995, Chapter 25], [REF-NIST-DISTRIBUTIONS, Beta
        Distribution].

    """

    alpha: float
    beta: float

    @_equation("EQ-DIST-BETA-001")
    @_source("REF-JKB-1995", where="Chapter 25", relation="background")
    def __post_init__(self) -> None:
        """Validate and normalize both shapes.

        Raises:
            TypeError: If a shape is not real.
            ValueError: If a shape is non-finite or non-positive.

        References:
            [EQ-DIST-BETA-001], [REF-JKB-1995, Chapter 25].

        """
        object.__setattr__(
            self, "alpha", POSITIVE_FINITE.validate_parameter(self.alpha, name="alpha")
        )
        object.__setattr__(
            self, "beta", POSITIVE_FINITE.validate_parameter(self.beta, name="beta")
        )

    @property
    @_equation("EQ-DIST-BETA-001")
    @_source("REF-JKB-1995", where="Chapter 25", relation="background")
    def support(self) -> RealSupport:
        """Return the closed unit interval.

        References:
            [EQ-DIST-BETA-001], [REF-JKB-1995, Chapter 25].

        """
        return RealSupport(0.0, 1.0, lower_closed=True, upper_closed=True)

    @_equation("EQ-NUM-STIRLING-001")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 5.12", relation="background")
    def _log_beta_function(self) -> float:
        """Return ``log B(alpha, beta)``, via Stirling differences when large.

        References:
            [EQ-NUM-STIRLING-001], [REF-NIST-DLMF-GAMMA, Section 5.12].

        """
        return log_beta_function(self.alpha, self.beta)

    @_equation("EQ-DIST-AD-001")
    @_equation("EQ-DIST-BETA-001")
    @_equation("EQ-NUM-STIRLING-001")
    @_source("REF-JKB-1995", where="Chapter 25", relation="background")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 5.11", relation="background")
    def log_pdf(self, x: float) -> float:
        """Evaluate the beta log-density, including endpoint limits.

        Args:
            x: Finite real evaluation point.

        Returns:
            Log density; ``-inf`` outside ``[0, 1]`` and possibly ``inf`` at an
            endpoint whose shape is below one.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-BETA-001], [EQ-NUM-STIRLING-001], [EQ-DIST-AD-001].

        References:
            [REF-JKB-1995, Chapter 25], [REF-NIST-DLMF-GAMMA, Section 5.11].

        """
        point = real_argument(x, name="x")
        if any_variable(self.alpha, self.beta, point):
            return self._variable_log_pdf(point)
        if point < 0.0 or point > 1.0:
            return -math.inf
        normalizer = self._log_beta_function()
        if point == 0.0 or point == 1.0:
            shape = self.alpha if point == 0.0 else self.beta
            if shape < 1.0:
                return math.inf
            if shape > 1.0:
                return -math.inf
            return -normalizer
        if max(self.alpha, self.beta) >= LARGE_SHAPE:
            # alpha log x + beta log(1-x) - log B as one cancellation-free
            # kernel, then remove one power of x and of 1 - x.
            return (
                log_beta_kernel(self.alpha, self.beta, point, 1.0 - point)
                - math.log(point)
                - math.log1p(-point)
            )
        return (
            (self.alpha - 1.0) * math.log(point)
            + (self.beta - 1.0) * math.log1p(-point)
            - normalizer
        )

    @_equation("EQ-DIST-AD-001")
    @_equation("EQ-DIST-BETA-001")
    @_source("REF-JKB-1995", where="Chapter 25", relation="background")
    def _variable_log_pdf(self, point: float) -> float:
        """Return the log-density when a shape or the point is a variable.

        The value is the float log-density at the primal values; the
        derivatives are those of ``(alpha - 1) log x + (beta - 1) log(1 - x)
        - log B(alpha, beta)`` ([EQ-DIST-AD-001]).

        References:
            [EQ-DIST-BETA-001], [EQ-DIST-AD-001], [REF-JKB-1995, Chapter 25].

        """
        a, b = self.alpha, self.beta
        accurate = Beta(primal(a), primal(b)).log_pdf(primal(point))

        def closed_form() -> float:
            """Return the log-density written with ``admath``.

            References:
                [EQ-DIST-BETA-001], [REF-JKB-1995, Chapter 25].

            """
            normalizer = admath.lgamma(a) + admath.lgamma(b) - admath.lgamma(a + b)
            value = primal(point)
            if value == 0.0 or value == 1.0:
                return -normalizer
            return (
                (a - 1.0) * admath.log(point)
                + (b - 1.0) * admath.log1p(-point)
                - normalizer
            )

        return transfer_derivatives(accurate, closed_form)

    @_equation("EQ-DIST-BETA-001")
    @_source("REF-JKB-1995", where="Chapter 25", relation="background")
    def pdf(self, x: float) -> float:
        """Evaluate the beta probability density.

        Args:
            x: Finite real evaluation point.

        Returns:
            Density value, possibly infinite at an endpoint.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-BETA-001].

        References:
            [REF-JKB-1995, Chapter 25].

        """
        log_density = self.log_pdf(x)
        if log_density == math.inf:
            return math.inf
        return density_from_log(log_density)

    @_equation("EQ-DIST-BETA-002")
    @_equation("EQ-NUM-BETA-001")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="DLMF 8.17.2",
        review="equation_read",
        relation="background",
        note="Regularized incomplete beta definition.",
    )
    def cdf(self, x: float) -> float:
        """Evaluate the beta CDF ``I_x(alpha, beta)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Regularized incomplete beta probability.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-BETA-002], [EQ-NUM-BETA-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        point = require_finite_real(x, name="x")
        if point <= 0.0:
            return 0.0
        if point >= 1.0:
            return 1.0
        if self.alpha == 1.0 and not any_variable(self.alpha, self.beta):
            closed = self._unit_shape_tail(math.log1p(-point), self.beta, point)
            if closed is not None:
                return closed
        return regularized_beta_pair(point, 1.0 - point, self.alpha, self.beta)

    @_equation("EQ-DIST-BETA-002")
    @_equation("EQ-NUM-BETA-001")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="DLMF 8.17.4",
        review="equation_read",
        relation="background",
        note="Complementary beta probability by argument reflection.",
    )
    def sf(self, x: float) -> float:
        """Evaluate the direct beta survival function ``I_(1-x)(beta, alpha)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability without subtracting the CDF from one.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-BETA-002], [EQ-NUM-BETA-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        point = require_finite_real(x, name="x")
        if point <= 0.0:
            return 1.0
        if point >= 1.0:
            return 0.0
        if self.beta == 1.0 and not any_variable(self.alpha, self.beta):
            closed = self._unit_shape_tail(math.log(point), self.alpha, 1.0 - point)
            if closed is not None:
                return closed
        return regularized_beta_pair(1.0 - point, point, self.beta, self.alpha)

    @staticmethod
    @_equation("EQ-DIST-BETA-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (dlmf.nist.gov).",
    )
    def _unit_shape_tail(
        log_base: float, shape: float, fraction_point: float
    ) -> float | None:
        """Return ``-expm1(shape * log_base)`` where the reflected fraction cancels.

        With one shape equal to one, a tail that the reflected continued
        fraction of :func:`~uncertis.stats.distributions._special.regularized_beta_pair`
        forms as ``1 - y`` with ``y`` near one is ``1 - y = -expm1(shape log b)``
        for ``y = b^shape``. The closed form is returned only when that branch
        is taken (``fraction_point`` is not below the split ``2 / (shape + 3)``)
        and the value is below ``1e-3``; elsewhere ``None`` is returned and the
        established route stands, bit for bit.

        Args:
            log_base: ``log(1 - x)`` for the CDF with first shape one,
                ``log(x)`` for the survival function with second shape one.
            shape: The shape that is not one.
            fraction_point: The point the pair routine receives (``x`` for the
                CDF, ``1 - x`` for the survival function).

        Returns:
            The tail probability, or ``None`` when the established route
            applies.

        Equation:
            [EQ-DIST-BETA-002].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17].

        """
        if fraction_point < 2.0 / (shape + 3.0):
            return None
        value = -math.expm1(shape * log_base)
        return value if value < _SHAPE_ONE_SWITCH else None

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
        """Solve the tail equation on the logit coordinate.

        The logit coordinate resolves neither the last doubles below one
        (``expit(t)`` rounds to ``1 - 2^-53`` or ``1`` and ``F`` jumps between
        them) nor the subnormals. A point of the solver that lands in either
        window is therefore replaced by the smallest double ``x`` with
        ``F(x) >= p`` (``S(x) <= q``), compared on the smaller tail in log
        space; see ``snap_to_double_grid`` in the shared continuous helpers.
        Both ends are legitimate results: ``1.0`` when no double below one
        reaches the target, and the smallest subnormal rather than ``0.0``
        when the target is reached there (``F(0) = 0``).

        Args:
            lower: Target lower-tail probability in ``(0, 1)``.
            upper: Complementary target upper-tail probability.

        Returns:
            Quantile in ``[0, 1]``.

        Equation:
            [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17], [REF-BRENT-1973, Chapter 4].

        """
        center = self.alpha / (self.alpha + self.beta)
        if 0.0 < center < 1.0:
            start = math.log(center) - math.log1p(-center)
        elif self.alpha == 1.0 or self.beta == 1.0:
            # center rounds to 0 or 1 when one shape is below 1e-16 times the
            # other; its logit is log(alpha / beta) exactly. Only a unit shape
            # has a closed-form tail there (``_unit_shape_tail``).
            start = math.log(self.alpha) - math.log(self.beta)
        else:
            raise ValueError(
                "quantile is not available when one shape is below 1e-16 times "
                "the other and neither shape is one"
            )
        point = solve_tail_quantile(
            lower,
            upper,
            log_cdf=lambda point: safe_log(self.cdf(point)),
            log_sf=lambda point: safe_log(self.sf(point)),
            to_x=expit,
            start=start,
            minimum=-LOGIT_LIMIT,
            maximum=LOGIT_LIMIT,
        )
        return snap_to_double_grid(
            point,
            lower,
            upper,
            log_cdf=self.log_cdf,
            log_sf=self.log_sf,
            small=sys.float_info.min,
            large=_UPPER_GRID_WINDOW,
            top=1.0,
            beyond=1.0,
        )

    @_equation("EQ-NUM-LOGTAIL-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17(v), Eq. (8.17.22)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (dlmf.nist.gov). Earlier "
            "locator: Section 8.17."
        ),
    )
    def _log_cdf_deep(self, x: float, value: float) -> float:
        """Return ``log I_x(alpha, beta)`` from the log-space continued fraction.

        Used where ``cdf`` is below ``LOG_TAIL_SWITCH``; see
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
            [REF-NIST-DLMF-BETA, Section 8.17(v), Eq. (8.17.22)].

        """
        if x <= 0.0:
            return -math.inf
        if x >= 1.0:
            return safe_log(value)
        log_point, log_other = log_unit_pair(x)
        result = log_beta_tail(self.alpha, self.beta, log_point, log_other)
        return safe_log(value) if math.isnan(result) else result

    @_equation("EQ-NUM-LOGTAIL-002")
    @_source(
        "REF-NIST-DLMF-BETA",
        where="Section 8.17(v), Eq. (8.17.22)",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (dlmf.nist.gov). Earlier "
            "locator: Section 8.17."
        ),
    )
    def _log_sf_deep(self, x: float, value: float) -> float:
        """Return ``log I_(1-x)(beta, alpha)`` from the log-space continued fraction.

        Used where ``sf`` is below ``LOG_TAIL_SWITCH``; see
        :func:`~uncertis.stats.distributions._log_tails.log_beta_tail`.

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
            [REF-NIST-DLMF-BETA, Section 8.17(v), Eq. (8.17.22)].

        """
        if x >= 1.0:
            return -math.inf
        if x <= 0.0:
            return safe_log(value)
        log_point, log_other = log_unit_pair(x)
        result = log_beta_tail(self.beta, self.alpha, log_other, log_point)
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
        """Return the beta quantile by tail-aware numerical inversion.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            The smallest double ``x`` with ``F(x) >= p``: ``0.0`` only at
            ``p = 0``, ``1.0`` when no double below one reaches ``p``.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.
            Also if one shape is below 1e-16 times the other and neither is one.

        Equation:
            [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17], [REF-BRENT-1973, Chapter 4].

        """
        target = require_probability(probability, name="probability")
        if target == 0.0:
            return 0.0
        if target == 1.0:
            return 1.0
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
            The smallest double with ``S(x) <= q``, matched through
            ``log S(x) = log q`` (never through ``1 - q``); ``1.0`` when no
            double below one reaches ``q``.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If ``probability`` lies outside ``[0, 1]``.
            Also if one shape is below 1e-16 times the other and neither is one.

        Equation:
            [EQ-DIST-ISF-001], [EQ-DIST-INV-001].

        References:
            [REF-NIST-DLMF-BETA, Section 8.17], [REF-BRENT-1973, Chapter 4].

        """
        q = require_probability(probability, name="probability")
        if q == 0.0:
            return 1.0
        if q == 1.0:
            return 0.0
        return self._invert(1.0 - q, q)

    @property
    @_equation("EQ-DIST-BETA-003")
    @_source("REF-JKB-1995", where="Chapter 25", relation="background")
    def mean(self) -> float:
        """Return ``E[X] = alpha / (alpha + beta)``.

        Equation:
            [EQ-DIST-BETA-003].

        References:
            [REF-JKB-1995, Chapter 25].

        """
        return self.alpha / (self.alpha + self.beta)

    @property
    @_equation("EQ-DIST-BETA-003")
    @_source("REF-JKB-1995", where="Chapter 25", relation="background")
    def variance(self) -> float:
        """Return ``alpha beta / ((alpha+beta)^2 (alpha+beta+1))``.

        Equation:
            [EQ-DIST-BETA-003].

        References:
            [REF-JKB-1995, Chapter 25].

        """
        total = self.alpha + self.beta
        return (self.alpha / total) * (self.beta / total) / (total + 1.0)

    @property
    @_equation("EQ-INFO-DH-003")
    @_source("REF-COVER-THOMAS-2006", where="Chapter 8", relation="background")
    @_source("REF-NIST-DLMF-GAMMA", where="Section 5.2", relation="background")
    def entropy(self) -> float:
        """Return the differential entropy in closed form (nats).

        ``h = log B(a, b) - (a - 1) psi(a) - (b - 1) psi(b) + (a + b - 2)
        psi(a + b)``, with the large-shape cancellation done analytically.
        The generic probability-space quadrature returned ``nan`` for shapes
        below one combined with a large second shape.

        Equation:
            [EQ-INFO-DH-003].

        References:
            [REF-COVER-THOMAS-2006, Chapter 8], [REF-NIST-DLMF-GAMMA, Section 5.2].

        """
        return beta_entropy_nats(self.alpha, self.beta)

    @_equation("EQ-DIST-BETA-004")
    @_equation("EQ-DIST-GAM-005")
    @_source("REF-DEVROYE-1986", where="Chapter IX", relation="background")
    @_source("REF-MARSAGLIA-TSANG-2000", where=None, relation="background")
    @_scientific_method(
        "uncertis.beta.sample", operation="stats.distributions.random_variates"
    )
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[float, ...]:
        """Draw reproducible beta observations as gamma ratios.

        ``X = G_a / (G_a + G_b)`` with independent ``G_a ~ Gamma(alpha, 1)``
        and ``G_b ~ Gamma(beta, 1)``, combined in log space as
        ``expit(log G_a - log G_b)``.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of observations in ``[0, 1]``.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.

        Equation:
            [EQ-DIST-BETA-004], [EQ-DIST-GAM-005].

        References:
            [REF-DEVROYE-1986, Chapter IX], [REF-MARSAGLIA-TSANG-2000].

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        observations: list[float] = []
        for _ in range(checked_size):
            first = log_standard_gamma_variate(self.alpha, generator)
            second = log_standard_gamma_variate(self.beta, generator)
            observations.append(expit(first - second))
        return tuple(observations)
