"""Hypergeometric law of successes drawn without replacement.

The support uses exact integer arithmetic; masses are exact rationals for
small populations and use a saddle-point (deviance) form otherwise.

References:
    [REF-JKB-2005, Chapter 6].

"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
    require_probability,
)
from uncertis.stats.distributions._base import DiscreteDistribution
from uncertis.stats.distributions._saddle import binomial_log_mass
from uncertis.stats.distributions.support import IntegerSupport

_EXACT_POPULATION = 5000

# Number of consecutive masses taken from the ratio recurrence before the next
# one is re-evaluated directly.
_RE_ANCHOR = 64


@dataclass(frozen=True, slots=True)
class Hypergeometric(DiscreteDistribution):
    """Successes in ``draws`` draws without replacement from a finite population.

    ``P(X = k) = C(K, k) C(N - K, n - k) / C(N, n)`` on
    ``max(0, n + K - N) <= k <= min(n, K)``. For ``N <= 5000`` the masses
    are exact rationals rounded once; larger populations use the saddle-point
    form of the binomial masses (see :meth:`log_pmf`).

    Args:
        population: Population size ``N >= 0``.
        successes: Success states ``0 <= K <= N``.
        draws: Draws ``0 <= n <= N``.

    References:
        [REF-JKB-2005, Chapter 6].

    """

    population: int
    successes: int
    draws: int

    @_equation("EQ-DIST-HYPERGEOM-001")
    @_source("REF-JKB-2005", where="Chapter 6", relation="background")
    def __post_init__(self) -> None:
        """Validate the integer parameters.

        Raises:
            TypeError: If a parameter is not an integer.
            ValueError: If ``K`` or ``n`` lies outside ``[0, N]``.

        References:
            [EQ-DIST-HYPERGEOM-001], [REF-JKB-2005, Chapter 6].

        """
        total = require_non_negative_integer(self.population, name="population")
        good = require_non_negative_integer(self.successes, name="successes")
        draws = require_non_negative_integer(self.draws, name="draws")
        if good > total or draws > total:
            raise ValueError("successes and draws must not exceed population")

    @property
    @_equation("EQ-DIST-HYPERGEOM-001")
    def support(self) -> IntegerSupport:
        """Return ``[max(0, n + K - N), min(n, K)]``.

        References:
            [EQ-DIST-HYPERGEOM-001]. No new equation.

        """
        low = max(0, self.draws + self.successes - self.population)
        return IntegerSupport(low, min(self.draws, self.successes))

    @_equation("EQ-DIST-HYPERGEOM-001")
    @_source("REF-JKB-2005", where="Chapter 6", relation="background")
    def log_pmf(self, k: int) -> float:
        """Return ``log C(K, k) + log C(N - K, n - k) - log C(N, n)``.

        Above the exact-arithmetic population limit the identity
        ``C(K, k) C(N - K, n - k) / C(N, n) = b(k; K, p) b(n - k; N - K, p)
        / b(n; N, p)`` with ``p = n / N`` and the binomial masses ``b`` is
        used, each factor in the saddle-point form of
        :meth:`Binomial.log_pmf` with ``k - K p`` formed exactly in integer
        arithmetic; no large logarithms are subtracted.

        Raises:
            TypeError: If ``k`` is not an integer.

        Equation:
            [EQ-DIST-HYPERGEOM-001].

        References:
            [REF-JKB-2005, Chapter 6].

        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        support = self.support
        if not support.contains(k):
            return -math.inf
        n_total, good, n = self.population, self.successes, self.draws
        if n_total <= _EXACT_POPULATION:
            numerator = math.comb(good, k) * math.comb(n_total - good, n - k)
            return math.log(numerator) - math.log(math.comb(n_total, n))
        if support.lower == support.upper:
            return 0.0
        return math.fsum(
            (
                binomial_log_mass(k, good, n, n_total),
                binomial_log_mass(n - k, n_total - good, n, n_total),
                -binomial_log_mass(n, n_total, n, n_total),
            )
        )

    @_equation("EQ-DIST-HYPERGEOM-001")
    @_source("REF-JKB-2005", where="Chapter 6", relation="background")
    def pmf(self, k: int) -> float:
        """Return the hypergeometric mass.

        Raises:
            TypeError: If ``k`` is not an integer.

        Equation:
            [EQ-DIST-HYPERGEOM-001].

        References:
            [REF-JKB-2005, Chapter 6].

        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if self.population <= _EXACT_POPULATION and self.support.contains(k):
            numerator = math.comb(self.successes, k) * math.comb(
                self.population - self.successes, self.draws - k
            )
            return float(Fraction(numerator, math.comb(self.population, self.draws)))
        value = self.log_pmf(k)
        return math.exp(value) if value > -745.2 else 0.0

    @_equation("EQ-DIST-HYPERGEOM-001")
    @_source("REF-JKB-2005", where="Chapter 6", relation="background")
    def _tail(self, first: int, last: int) -> float:
        """Return ``sum_(k=first..last) p_k`` (empty sums are zero).

        The callers pass a range on one side of the mode. The masses are
        summed from the end nearest the mode outwards; the hypergeometric
        law is log-concave, so once the ratio of consecutive masses is at
        most ``1/2`` the remainder is below the last mass, and the sum stops
        when that mass is under ``1e-20`` of the total. The cost is then
        ``O(sd)`` mass evaluations instead of ``O(N)``.

        References:
            [EQ-DIST-HYPERGEOM-001], [REF-JKB-2005, Chapter 6].
            No new equation.

        """
        if last < first:
            return 0.0
        mode = self._mode()
        if last <= mode:
            points = range(last, first - 1, -1)
        elif first >= mode:
            points = range(first, last + 1)
        else:
            return math.fsum(self.pmf(k) for k in range(first, last + 1))
        terms: list[float] = []
        total = 0.0
        previous = 0.0
        for mass in self._masses(points):
            terms.append(mass)
            total += mass
            # Masses only decrease away from the mode, so a zero (underflowed)
            # mass ends the sum.
            if mass == 0.0 or (
                mass <= 0.5 * previous and mass <= 1e-20 * total
            ):
                break
            previous = mass
        return math.fsum(terms)

    @_equation("EQ-DIST-HYPERGEOM-001")
    @_source("REF-JKB-2005", where="Chapter 6", relation="background")
    def _masses(self, points: range) -> Iterator[float]:
        """Yield the masses at consecutive ``points`` (step ``+1`` or ``-1``).

        Up to the exact-arithmetic population limit every mass is evaluated
        directly. Above it the first mass and every ``_RE_ANCHOR``-th one after
        it are evaluated by :meth:`pmf`, and the ones between follow from the
        ratio ``p(k+1)/p(k) = (K-k)(n-k) / ((k+1)(N-K-n+k+1))`` (or its
        inverse), so the accumulated rounding is that of at most
        ``_RE_ANCHOR`` multiplications.

        References:
            [EQ-DIST-HYPERGEOM-001], [REF-JKB-2005, Chapter 6].
            No new equation.

        """
        if self.population <= _EXACT_POPULATION:
            for k in points:
                yield self.pmf(k)
            return
        total, good, n = self.population, self.successes, self.draws
        mass = 0.0
        for index, k in enumerate(points):
            if index % _RE_ANCHOR == 0 or mass == 0.0:
                mass = self.pmf(k)
            elif points.step > 0:
                j = k - 1
                mass *= ((good - j) * (n - j)) / ((j + 1) * (total - good - n + j + 1))
            else:
                j = k + 1
                mass *= (j * (total - good - n + j)) / ((good - j + 1) * (n - j + 1))
            yield mass

    @_source("REF-JKB-2005", where="Chapter 6", relation="background")
    def _mode(self) -> int:
        """Return ``floor((n + 1)(K + 1) / (N + 2))``, the mode.

        References:
            [REF-JKB-2005, Chapter 6].

        """
        return (self.draws + 1) * (self.successes + 1) // (self.population + 2)

    @_equation("EQ-DIST-HYPERGEOM-001")
    @_source("REF-JKB-2005", where="Chapter 6", relation="background")
    def cdf(self, x: float) -> float:
        """Return ``P(X <= x)`` by summing the smaller side of the mode.

        Equation:
            [EQ-DIST-HYPERGEOM-001].

        References:
            [REF-JKB-2005, Chapter 6].

        """
        point = math.floor(require_finite_real(x, name="x"))
        support = self.support
        upper = support.upper if support.upper is not None else support.lower
        if point < support.lower:
            return 0.0
        if point >= upper:
            return 1.0
        if point < self._mode():
            return min(1.0, self._tail(support.lower, point))
        return max(0.0, 1.0 - self._tail(point + 1, upper))

    @_equation("EQ-DIST-HYPERGEOM-001")
    @_source("REF-JKB-2005", where="Chapter 6", relation="background")
    def sf(self, x: float) -> float:
        """Return ``P(X > x)`` by summing the smaller side of the mode.

        Equation:
            [EQ-DIST-HYPERGEOM-001].

        References:
            [REF-JKB-2005, Chapter 6].

        """
        point = math.floor(require_finite_real(x, name="x"))
        support = self.support
        upper = support.upper if support.upper is not None else support.lower
        if point < support.lower:
            return 1.0
        if point >= upper:
            return 0.0
        if point >= self._mode():
            return min(1.0, self._tail(point + 1, upper))
        return max(0.0, 1.0 - self._tail(support.lower, point))

    @_equation("EQ-DIST-HYPERGEOM-001")
    @_source("REF-CASELLA-BERGER-2002", where="Chapter 2", relation="background")
    def quantile(self, probability: float) -> float:
        """Return the smallest ``k`` with ``F(k) >= p`` by bisection.

        At ``p = 1`` the result is the upper end of the support (every point
        of the support carries positive mass), even where the floating-point
        CDF rounds to one at a smaller count.

        Equation:
            [EQ-DIST-HYPERGEOM-001].

        References:
            [REF-CASELLA-BERGER-2002, Chapter 2].

        """
        p = require_probability(probability, name="probability")
        support = self.support
        low = support.lower
        high = support.upper if support.upper is not None else low
        if p == 1.0:
            return float(high)
        if self.cdf(low) >= p:
            return float(low)
        while high - low > 1:
            middle = (low + high) // 2
            if self.cdf(middle) >= p:
                high = middle
            else:
                low = middle
        return float(high)

    @property
    @_equation("EQ-DIST-HYPERGEOM-002")
    @_source("REF-JKB-2005", where="Chapter 6", relation="background")
    def mean(self) -> float:
        """Return ``n K / N`` (``0`` for an empty population).

        Equation:
            [EQ-DIST-HYPERGEOM-002].

        References:
            [REF-JKB-2005, Chapter 6].

        """
        if self.population == 0:
            return 0.0
        return self.draws * self.successes / self.population

    @property
    @_equation("EQ-DIST-HYPERGEOM-002")
    @_source("REF-JKB-2005", where="Chapter 6", relation="background")
    def variance(self) -> float:
        """Return ``n K (N - K)(N - n) / (N^2 (N - 1))``.

        Equation:
            [EQ-DIST-HYPERGEOM-002].

        References:
            [REF-JKB-2005, Chapter 6].

        """
        total = self.population
        if total <= 1:
            return 0.0
        good, n = self.successes, self.draws
        return n * good * (total - good) * (total - n) / (total * total * (total - 1))

    @_equation("EQ-DIST-HYPERGEOM-001")
    @_source("REF-DEVROYE-1986", where="Chapter X", relation="background")
    def sample(
        self, size: int = 1, *, seed: int | RandomStream | None = None
    ) -> tuple[int, ...]:
        """Draw variates by sequential sampling without replacement.

        Each of the ``n`` draws succeeds with probability (remaining
        successes)/(remaining population); the work is ``O(n)`` per variate.

        Args:
            size: Number of observations, with ``size >= 0``.
            seed: Integer seed, :class:`~uncertis.core.RandomStream`, or
                ``None`` for fresh operating-system entropy.

        Returns:
            Tuple of success counts.

        Raises:
            TypeError: If ``size`` or ``seed`` has the wrong type.
            ValueError: If ``size`` or an integer seed is negative.

        Equation:
            [EQ-DIST-HYPERGEOM-001].

        References:
            [REF-DEVROYE-1986, Chapter X].

        """
        count = require_non_negative_integer(size, name="size")
        generator = resolve_stream(seed).generator()
        results: list[int] = []
        for _ in range(count):
            remaining, good, hits = self.population, self.successes, 0
            for _ in range(self.draws):
                if generator.random() * remaining < good:
                    good -= 1
                    hits += 1
                remaining -= 1
            results.append(hits)
        return tuple(results)
