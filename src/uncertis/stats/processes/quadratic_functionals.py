"""The law of the energy ``integral X(t)^2 dt`` of a Gaussian process.

The energy is a sum of independent squares of normal variables, weighted with the
eigenvalues of the covariance function. Its characteristic function is a determinant of
Fredholm to the power ``-1/2``, and one integral in the complex plane gives
probabilities with a small relative error in both tails.

References:
    [REF-KAC-SIEGERT-1947], [REF-IMHOF-1961], [REF-ANDERSON-DARLING-1952].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, finite_real, positive_real
from uncertis.numerics.integral_equations import SampledKernel
from uncertis.numerics.quadrature.gauss import power_gauss_rule


class SquaredPathLaw:
    """The law of ``sum m_k Z_k^2`` with independent standard normal ``Z_k``.

    Args:
        eigenvalues: The positive weights ``m_k`` by size. An infinite sum is cut where
            the traces take over.
        trace: The sum of all weights; that of the given ones if it is left out.
        square_trace: The sum of the squares of all weights.

    Raises:
        ValueError: If a weight is not positive, or a trace is smaller than the sum of
            the given weights.

    References:
        [EQ-PROC-ENERGY-001], [REF-KAC-SIEGERT-1947], [REF-ANDERSON-DARLING-1952]. No
        other equation is evaluated.

    """

    @_equation("EQ-PROC-ENERGY-001")
    def __init__(
        self,
        eigenvalues: Sequence[float],
        *,
        trace: float | None = None,
        square_trace: float | None = None,
    ) -> None:
        """Store the weights and describe the rest of the sum by a power law.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        given = [float(v) for v in eigenvalues]
        finite_entries(given, "the eigenvalues")
        self.weights = tuple(sorted(given, reverse=True))
        if not self.weights or not self.weights[-1] > 0.0:
            raise ValueError("the eigenvalues must be positive")
        first, second = math.fsum(self.weights), math.fsum(v * v for v in self.weights)
        self.trace = first if trace is None else positive_real(trace, "trace")
        self.square_trace = (
            second
            if square_trace is None
            else positive_real(square_trace, "square_trace")
        )
        one, two = self.trace - first, self.square_trace - second
        if one < -1e-12 * first or two < -1e-12 * second:
            raise ValueError("a trace is smaller than the sum of the given eigenvalues")
        self._terms = [(v, 1.0) for v in self.weights]
        self._terms += _rest(max(one, 0.0), max(two, 0.0), len(self.weights))
        self._coarse: SquaredPathLaw | None = None

    @classmethod
    @_equation("EQ-PROC-ENERGY-001")
    def from_covariance(
        cls,
        covariance: Callable[[float, float], float],
        interval: tuple[float, float],
        *,
        nodes: int = 60,
        smooth: bool = False,
    ) -> SquaredPathLaw:
        """Return the law of ``integral X(t)^2 dt`` for a covariance function.

        Args:
            covariance: The function ``E X(s) X(t)`` of a process with mean zero. For a
                weight ``w(t)`` in the integral multiply it by ``(w(s) w(t))^(1/2)``.
            interval: Start and end of the integral.
            nodes: Number of polynomials for the eigenfunctions.
            smooth: Whether the covariance has no kink at ``s = t``. Paths of most
                processes in use are not differentiable, and their covariance has one.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        laws = []
        for count in (nodes, (2 * nodes) // 3):
            kernel = SampledKernel(covariance, interval, nodes=count, split=not smooth)
            first, second = kernel.traces()
            pairs = kernel.eigenvalues((2 * count) // 3)
            top = pairs[0][0]
            # Rounding makes small negative numbers, a wrong covariance large ones.
            if min(v for v, _ in pairs) < -1e-9 * abs(top):
                raise ValueError("the covariance function is not positive")
            found = [v for v, _ in pairs if v > 1e-14 * top]
            laws.append(
                cls(
                    found,
                    trace=max(first, math.fsum(found)),
                    square_trace=max(second, math.fsum(v * v for v in found)),
                )
            )
        laws[0]._coarse = laws[1]
        return laws[0]

    @_equation("EQ-PROC-ENERGY-001")
    def error(self, x: float) -> float:
        """Return an estimate of the error of both probabilities at ``x``.

        It is the difference to a law with two thirds of the weights.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        if self._coarse is None:
            count = max(1, (2 * len(self.weights)) // 3)
            self._coarse = SquaredPathLaw(
                self.weights[:count], trace=self.trace, square_trace=self.square_trace
            )
        return abs(self.cdf(x) - self._coarse.cdf(x))

    @property
    @_equation("EQ-PROC-ENERGY-001")
    def mean(self) -> float:
        """Return the mean, the sum of the weights.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        return self.trace

    @property
    @_equation("EQ-PROC-ENERGY-001")
    def variance(self) -> float:
        """Return the variance, twice the sum of the squares.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        return 2.0 * self.square_trace

    @_equation("EQ-PROC-ENERGY-001")
    def cdf(self, x: float) -> float:
        """Return the probability of an energy up to ``x``.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        z = finite_real(x, "x")
        if z <= 0.0:
            return 0.0
        return self._tail(z) if z <= self.mean else 1.0 - self._tail(z)

    @_equation("EQ-PROC-ENERGY-001")
    def sf(self, x: float) -> float:
        """Return the probability of an energy above ``x``.

        Above the mean the relative error is small, however small the probability is.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        z = finite_real(x, "x")
        if z <= 0.0:
            return 1.0
        return self._tail(z) if z > self.mean else 1.0 - self._tail(z)

    @_equation("EQ-PROC-ENERGY-001")
    def quantile(self, probability: float) -> float:
        """Return the energy that is exceeded with one minus the probability.

        Raises:
            ValueError: If the probability is not between zero and one.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        p = finite_real(probability, "probability")
        if not 0.0 < p < 1.0:
            raise ValueError("probability must be between zero and one")
        low = high = self.mean
        while self.cdf(low) > p:
            low *= 0.5
        while self.sf(high) > 1.0 - p:
            high *= 1.5
        for _ in range(200):
            middle = 0.5 * (low + high)
            if not low < middle < high or high - low <= 1e-14 * high:
                break
            if self.cdf(middle) > p:
                high = middle
            else:
                low = middle
        return 0.5 * (low + high)

    @_equation("EQ-PROC-ENERGY-001")
    def _logarithm(self, s: complex) -> complex:
        """Return ``log E exp(-s Q) = -1/2 sum log(1 + 2 s m_k)``.

        References:
            [EQ-PROC-ENERGY-001]. No other equation is evaluated.

        """
        return -0.5 * sum(
            (c * cmath.log(1.0 + 2.0 * s * m) for m, c in self._terms), 0.0j
        )

    @_equation("EQ-PROC-ENERGY-002")
    def _slopes(self, s: float) -> tuple[float, float]:
        """Return the first two derivatives of the logarithm for a real number.

        References:
            [EQ-PROC-ENERGY-002]. No other equation is evaluated.

        """
        first = second = 0.0
        for m, c in self._terms:
            share = m / (1.0 + 2.0 * s * m)
            first -= c * share
            second += 2.0 * c * share * share
        return first, second

    @_equation("EQ-PROC-ENERGY-002")
    @_source("REF-IMHOF-1961", where=None, relation="background")
    def _tail(self, x: float) -> float:
        """Return the probability on the side of ``x`` that does not hold the mean.

        The integral of ``exp(s x) E exp(-s Q)/s`` runs along a parabola through the
        point of the real line where the integrand is smallest.

        References:
            [EQ-PROC-ENERGY-002], [REF-IMHOF-1961]. No other equation is evaluated.

        """
        edge = -0.5 / self.weights[0]
        low, high = edge, 1.0 / x
        while x + self._slopes(high)[0] < 0.0:
            high *= 2.0
        for _ in range(200):
            place = 0.5 * (low + high)
            if not low < place < high:
                break
            if x + self._slopes(place)[0] < 0.0:
                low = place
            else:
                high = place
        place = 0.5 * (low + high)
        bend = self._slopes(place)[1]
        # Near the mean the point would lie at the pole; it is moved to one side.
        width = 1.0 / math.sqrt(max(bend, x * x * 1e-6))
        above = x > self.mean
        nearest = 0.3 * width
        if above and place > -nearest:
            place = max(-nearest, 0.5 * edge)
        elif not above:
            place = max(place, nearest)
        top = place * x + self._logarithm(complex(place)).real

        @_equation("EQ-PROC-ENERGY-001")
        def integrand(u: float) -> float:
            """Return the integrand on the parabola, divided by its largest value.

            References:
                [EQ-PROC-ENERGY-001]. No other equation is evaluated.

            """
            z = complex(place - 0.15 * width * u * u, width * u)
            slope = complex(-0.3 * width * u, width)
            value = cmath.exp(z * x + self._logarithm(z) - top) / z * slope
            return (value / 1j).real

        reach = 1.0
        while abs(integrand(reach)) > 1e-18 * abs(integrand(0.0)) and reach < 1e4:
            reach *= 1.4
        step, middle = 1.0, 0.5 * integrand(0.0)
        total = middle + _sum(integrand, step, reach, first=1, stride=1)
        for _ in range(12):
            # The rule converges like ``exp(-c/h)``: each halving squares the error.
            fresh = total + _sum(integrand, 0.5 * step, reach, first=1, stride=2)
            change = abs(0.5 * fresh - total)
            total, step = fresh, 0.5 * step
            if change <= 1e-9 * abs(total):
                break
        found = math.exp(top) * total * step / math.pi
        return min(max(-found if above else found, 0.0), 1.0)


@_equation("EQ-PROC-ENERGY-002")
def _sum(
    function: Callable[[float], float],
    step: float,
    reach: float,
    *,
    first: int,
    stride: int,
) -> float:
    """Return the sum of a function over multiples of a step.

    References:
        [EQ-PROC-ENERGY-002]. No other equation is evaluated.

    """
    return math.fsum(
        function(k * step) for k in range(first, math.ceil(reach / step) + 1, stride)
    )


@_equation("EQ-PROC-ENERGY-001")
def _rest(first: float, second: float, count: int) -> list[tuple[float, float]]:
    """Return a few weights with multiplicities for all weights beyond the given ones.

    For ``m_k = A k^(-v)``, ``k > n``, a sum over ``k`` is nearly an integral. In the
    variable ``y = (n/k)^(v - 1)`` it is ``S integral_0^1 g(m(y))/m(y) dy`` for the sum
    ``S`` of the weights, with ``m(y) = S (v - 1)/n y^(v/(v - 1))``. Sum and sum of the
    squares fix ``v``.

    References:
        [EQ-PROC-ENERGY-001]. No other equation is evaluated.

    """
    if first <= 0.0:
        return []
    n = count + 0.5
    # ``n second/first^2 = (v - 1)^2/(2 v - 1)`` is a quadratic equation for ``v``.
    ratio = n * second / (first * first)
    v = 1.0 + ratio + math.sqrt(ratio * ratio + ratio) if ratio > 0.0 else 2.0
    nodes, shares = power_gauss_rule(12)
    found = []
    for y, w in zip(nodes, shares, strict=True):
        m = first * (v - 1.0) / n * y ** (v / (v - 1.0))
        if m > 0.0:
            found.append((m, first * w / m))
    return found
