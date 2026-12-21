"""Bernoulli distribution for a single binary trial."""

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
from uncertis.stats.distributions._base import DiscreteDistribution
from uncertis.stats.distributions.constraints import PROBABILITY
from uncertis.stats.distributions.support import IntegerSupport


@dataclass(frozen=True, slots=True)
class Bernoulli(DiscreteDistribution):
    """A Bernoulli distribution with success probability ``p``.

    Args:
        p: Probability of outcome one, constrained to ``[0, 1]``.

    References:
        [REF-ROSS-2019, Section 4.2].

    """

    p: float

    @_equation("EQ-PROB-001")
    @_source("REF-KOLMOGOROV-1956", where="Chapter I, Section 2", relation="background")
    def __post_init__(self) -> None:
        """Validate and normalize the success probability.

        Raises:
            TypeError: If ``p`` is not real.
            ValueError: If ``p`` is non-finite or outside ``[0, 1]``.

        References:
            [EQ-PROB-001], [REF-KOLMOGOROV-1956].

        """
        object.__setattr__(self, "p", PROBABILITY.validate_parameter(self.p, name="p"))

    @property
    @_equation("EQ-DIST-BER-001")
    @_source("REF-ROSS-2019", where="Section 4.2", relation="background")
    def support(self) -> IntegerSupport:
        """Return binary integer support ``{0, 1}``.

        References:
            [EQ-DIST-BER-001], [REF-ROSS-2019, Section 4.2].

        """
        return IntegerSupport(0, 1)

    @_equation("EQ-DIST-BER-001")
    @_source("REF-ROSS-2019", where="Section 4.2", relation="background")
    def log_pmf(self, k: int) -> float:
        """Evaluate natural log Bernoulli mass at integer ``k``.

        Args:
            k: Candidate binary outcome.

        Returns:
            Log mass, or negative infinity for zero or out-of-support mass.

        Raises:
            TypeError: If ``k`` is not an integer.

        Equation:
            [EQ-DIST-BER-001].

        References:
            [REF-ROSS-2019, Section 4.2].

        """
        mass = self.pmf(k)
        return -math.inf if mass == 0.0 else admath.log(mass)

    @_equation("EQ-DIST-BER-001")
    @_source("REF-ROSS-2019", where="Section 4.2", relation="background")
    def pmf(self, k: int) -> float:
        """Evaluate probability mass at integer outcome ``k``.

        Args:
            k: Candidate outcome. Outcomes outside ``{0, 1}`` have mass zero.

        Returns:
            ``P(X = k)``.

        Raises:
            TypeError: If ``k`` is not an integer.

        Equation:
            [EQ-DIST-BER-001].

        References:
            [REF-ROSS-2019, Section 4.2].

        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k == 0:
            return 1.0 - self.p
        if k == 1:
            return self.p
        return 0.0

    @_equation("EQ-DIST-BER-002")
    @_source("REF-ROSS-2019", where="Section 4.2", relation="background")
    def cdf(self, x: float) -> float:
        """Evaluate the Bernoulli cumulative distribution function at ``x``.

        Args:
            x: Real-valued evaluation point.

        Returns:
            ``P(X <= x)`` as a right-continuous step function.

        Raises:
            TypeError: If ``x`` is not a real number.
            ValueError: If ``x`` is not finite.

        Equation:
            [EQ-DIST-BER-002].

        References:
            [REF-ROSS-2019, Section 4.2].

        """
        point = require_finite_real(x, name="x")
        if point < 0.0:
            return 0.0
        if point < 1.0:
            return 1.0 - self.p
        return 1.0

    @_equation("EQ-DIST-BER-002")
    @_source("REF-ROSS-2019", where="Section 4.2", relation="background")
    def sf(self, x: float) -> float:
        """Evaluate the direct Bernoulli survival probability ``P(X>x)``.

        Args:
            x: Finite real evaluation point.

        Returns:
            Upper-tail probability as a right-continuous step complement.

        Raises:
            TypeError: If ``x`` is not real.
            ValueError: If ``x`` is non-finite.

        Equation:
            [EQ-DIST-BER-002].

        References:
            [REF-ROSS-2019, Section 4.2].

        """
        point = require_finite_real(x, name="x")
        if point < 0.0:
            return 1.0
        if point < 1.0:
            return self.p
        return 0.0

    @_equation("EQ-DIST-BER-005")
    @_source("REF-CASELLA-BERGER-2002", where="Chapter 2", relation="background")
    @_scientific_method(
        "uncertis.bernoulli.quantile", operation="stats.distribution.inverse_cdf"
    )
    def quantile(self, probability: float) -> float:
        """Return the Bernoulli generalized inverse CDF.

        Args:
            probability: Cumulative probability in ``[0, 1]``.

        Returns:
            Zero until the target exceeds ``1-p``, then one.

        Raises:
            TypeError: If ``probability`` is not real.
            ValueError: If it is non-finite or outside ``[0, 1]``.

        Equation:
            [EQ-DIST-BER-005].

        References:
            [REF-CASELLA-BERGER-2002, Chapter 2].

        """
        target = require_probability(probability, name="probability")
        return 0.0 if target <= 1.0 - self.p else 1.0

    @property
    @_equation("EQ-DIST-BER-003")
    @_source("REF-ROSS-2019", where="Section 4.2", relation="background")
    def mean(self) -> float:
        """Return expected value ``E[X]``.

        Equation:
            [EQ-DIST-BER-003].

        References:
            [REF-ROSS-2019, Section 4.2].

        """
        return self.p

    @property
    @_equation("EQ-DIST-BER-004")
    @_source("REF-ROSS-2019", where="Section 4.2", relation="background")
    def variance(self) -> float:
        """Return variance ``Var(X)``.

        Equation:
            [EQ-DIST-BER-004].

        References:
            [REF-ROSS-2019, Section 4.2].

        """
        return self.p * (1.0 - self.p)

    @_source("REF-DEVROYE-1986", where="Chapter II", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[int, ...]:
        """Draw reproducible pseudo-random Bernoulli observations.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            A tuple containing ``size`` zeros and ones.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is negative.

        References:
            [REF-DEVROYE-1986, Chapter II]. Sampling uses inverse comparison
            with independent uniforms and does not introduce a new equation.

        """
        checked_size = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        return tuple(int(generator.random() < self.p) for _ in range(checked_size))

