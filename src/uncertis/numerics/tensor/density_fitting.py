"""Densities from a function that is known up to a factor.

The root of the density is interpolated at the points of a grid, and samples of the
result are compared with the function ([EQ-TEN-PDF-005]). A density with a narrow peak
is approximated relative to a simpler one, the first layer.

Main entry points:
    ``approximate_density``: from the logarithm of a density without its constant.
    ``LayeredDensity``, ``ProductLaw``: a density relative to a simpler one.

Assumptions:
    The variables lie in a box, or a first layer is given. What lies outside of the box
    is not part of the result.

Common pitfalls:
    - ``distance`` is estimated with samples of the approximation. Places that the
      approximation has missed cannot show up in it. Give the peaks that are known as
      ``starts``.
    - An approximation of a table with a small error in the mean square says nothing
      about the error of a probability. ``distance`` is a bound of the latter, up to
      the error of its estimate.

References:
    [EQ-TEN-PDF-003], [EQ-TEN-PDF-004], [EQ-TEN-PDF-005], [REF-DOLGOV-ETAL-2020],
    [REF-CUI-DOLGOV-2022].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import seeded_generator
from uncertis.numerics.tensor.cross import interpolate_tensor
from uncertis.numerics.tensor.densities import (
    TensorDensity,
    mean_and_error,
    uniform_points,
)
from uncertis.numerics.tensor.piecewise import PiecewiseGrid, PiecewiseLaw
from uncertis.numerics.tensor.train import TensorTrain

__all__ = [
    "DensityApproximation",
    "LayeredDensity",
    "LayeredMargin",
    "MarginalLaw",
    "ProductLaw",
    "SampledDensity",
    "approximate_density",
]

Vector = tuple[float, ...]


class SampledDensity(Protocol):
    """What the methods of this module need from a density.

    References:
        [EQ-TEN-PDF-004].

    """

    @property
    @_equation("EQ-TEN-PDF-004")
    def dimension(self) -> int:
        """Return the number of variables.

        References:
            [EQ-TEN-PDF-004]. No equation is evaluated.

        """
        ...

    @_equation("EQ-TEN-PDF-004")
    def log_density(self, x: Sequence[float]) -> float:
        """Return the logarithm of the density.

        References:
            [EQ-TEN-PDF-004].

        """
        ...

    @_equation("EQ-TEN-PDF-004")
    def from_unit(self, u: Sequence[float]) -> Vector:
        """Return the point for independent uniform numbers.

        References:
            [EQ-TEN-PDF-004].

        """
        ...

    @_equation("EQ-TEN-PDF-004")
    def to_unit(self, x: Sequence[float]) -> Vector:
        """Return the uniform numbers for a point.

        References:
            [EQ-TEN-PDF-004].

        """
        ...


class MarginalLaw(Protocol):
    """A law of one variable with a density.

    References:
        [EQ-TEN-PDF-004].

    """

    @_equation("EQ-TEN-PDF-004")
    def pdf(self, x: float) -> float:
        """Return the density.

        References:
            [EQ-TEN-PDF-004].

        """
        ...

    @_equation("EQ-TEN-PDF-004")
    def cdf(self, x: float) -> float:
        """Return the distribution function.

        References:
            [EQ-TEN-PDF-004].

        """
        ...

    @_equation("EQ-TEN-PDF-004")
    def quantile(self, probability: float) -> float:
        """Return a quantile.

        References:
            [EQ-TEN-PDF-004].

        """
        ...


class ProductLaw:
    """Independent variables with given laws, the simplest first layer.

    Args:
        laws: One law per variable with ``pdf``, ``cdf`` and ``quantile``.

    References:
        [EQ-TEN-PDF-004].

    """

    __slots__ = ("laws",)

    @_equation("EQ-TEN-PDF-004")
    def __init__(self, laws: Sequence[MarginalLaw]) -> None:
        """Store the laws.

        Raises:
            ValueError: If there is none.

        References:
            [EQ-TEN-PDF-004]. No equation is evaluated.

        """
        if not laws:
            raise ValueError("at least one law is needed")
        self.laws = tuple(laws)

    @property
    @_equation("EQ-TEN-PDF-004")
    def dimension(self) -> int:
        """Return the number of variables.

        References:
            [EQ-TEN-PDF-004]. No equation is evaluated.

        """
        return len(self.laws)

    @_equation("EQ-TEN-PDF-004")
    def log_density(self, x: Sequence[float]) -> float:
        """Return the logarithm of the product of the densities.

        References:
            [EQ-TEN-PDF-004].

        """
        total = 0.0
        for law, value in zip(self.laws, x, strict=True):
            density = law.pdf(value)
            if density <= 0.0:
                return -math.inf
            total += math.log(density)
        return total

    @_equation("EQ-TEN-PDF-004")
    def from_unit(self, u: Sequence[float]) -> Vector:
        """Return the quantiles.

        References:
            [EQ-TEN-PDF-004].

        """
        # A quantile at zero or one can be infinite.
        return tuple(
            law.quantile(min(1.0 - 2.0**-53, max(2.0**-60, v)))
            for law, v in zip(self.laws, u, strict=True)
        )

    @_equation("EQ-TEN-PDF-004")
    def to_unit(self, x: Sequence[float]) -> Vector:
        """Return the probabilities up to the values.

        References:
            [EQ-TEN-PDF-004].

        """
        return tuple(law.cdf(v) for law, v in zip(self.laws, x, strict=True))


class LayeredMargin:
    """The law of a variable whose uniform number has a piecewise law.

    References:
        [EQ-TEN-PDF-002], [EQ-TEN-PDF-004].

    """

    __slots__ = ("first", "second")

    @_equation("EQ-TEN-PDF-004")
    def __init__(self, first: MarginalLaw, second: PiecewiseLaw) -> None:
        """Store both laws.

        References:
            [EQ-TEN-PDF-004]. No equation is evaluated.

        """
        self.first, self.second = first, second

    @_equation("EQ-TEN-PDF-004")
    def pdf(self, x: float) -> float:
        """Return the density.

        References:
            [EQ-TEN-PDF-004]. ``f(x) q(F(x))``.

        """
        return self.first.pdf(x) * self.second.pdf(self.first.cdf(x))

    @_equation("EQ-TEN-PDF-004")
    def cdf(self, x: float) -> float:
        """Return the probability up to ``x``.

        References:
            [EQ-TEN-PDF-004]. ``Q(F(x))``.

        """
        return self.second.cdf(self.first.cdf(x))

    @_equation("EQ-TEN-PDF-004")
    def quantile(self, probability: float) -> float:
        """Return the point with a given probability up to it.

        References:
            [EQ-TEN-PDF-004].

        """
        u = self.second.quantile(probability)
        return self.first.quantile(min(1.0 - 2.0**-53, max(2.0**-60, u)))

    @property
    @_equation("EQ-TEN-PDF-002")
    def mean(self) -> float:
        """Return the mean value.

        References:
            [EQ-TEN-PDF-002]. A Gauss rule on every part of the uniform number.

        """
        return self.second.expectation(self.first.quantile)

    @property
    @_equation("EQ-TEN-PDF-002")
    def variance(self) -> float:
        """Return the variance.

        References:
            [EQ-TEN-PDF-002]. As for the mean value.

        """
        centre = self.mean
        return self.second.expectation(lambda u: (self.first.quantile(u) - centre) ** 2)


class LayeredDensity:
    """A density that is given relative to a simpler one.

    The first layer maps uniform numbers to points. The second one is a density of
    these uniform numbers. A density with a narrow peak becomes a flat one in the
    coordinates of a first layer that is near to it.

    Attributes:
        base: The first layer.
        ratio: The density of the uniform numbers of the first layer.

    References:
        [EQ-TEN-PDF-004], [REF-CUI-DOLGOV-2022].

    """

    __slots__ = ("base", "ratio")

    @_equation("EQ-TEN-PDF-004")
    def __init__(self, base: SampledDensity, ratio: TensorDensity) -> None:
        """Join the two layers.

        Raises:
            ValueError: If the second one does not live on the unit cube.

        References:
            [EQ-TEN-PDF-004].

        """
        if ratio.dimension != base.dimension or any(
            r != (0.0, 1.0) for r in ratio.ranges
        ):
            raise ValueError("the second layer must be a density on the unit cube")
        self.base, self.ratio = base, ratio

    @property
    @_equation("EQ-TEN-PDF-004")
    def dimension(self) -> int:
        """Return the number of variables.

        References:
            [EQ-TEN-PDF-004]. No equation is evaluated.

        """
        return self.base.dimension

    @_equation("EQ-TEN-PDF-004")
    def log_density(self, x: Sequence[float]) -> float:
        """Return the logarithm of the density.

        References:
            [EQ-TEN-PDF-004]. ``log p_1(x) + log p_2(u(x))``.

        """
        first = self.base.log_density(x)
        if first == -math.inf:
            return first
        return first + self.ratio.log_density(self.base.to_unit(x))

    @_equation("EQ-TEN-PDF-004")
    def from_unit(self, u: Sequence[float]) -> Vector:
        """Return the point that belongs to independent uniform numbers.

        References:
            [EQ-TEN-PDF-004].

        """
        return self.base.from_unit(self.ratio.from_unit(u))

    @_equation("EQ-TEN-PDF-004")
    def to_unit(self, x: Sequence[float]) -> Vector:
        """Return the uniform numbers that belong to a point.

        References:
            [EQ-TEN-PDF-004].

        """
        return self.ratio.to_unit(self.base.to_unit(x))

    @_equation("EQ-TEN-PDF-004")
    def margin(self, k: int) -> LayeredMargin:
        """Return the law of one variable if the first layer is a product law.

        Raises:
            ValueError: If the first layer is not a product law or the position is
                out of range. Use samples then.

        References:
            [EQ-TEN-PDF-004]. ``F(x) = Q_k(F_k(x))``.

        """
        if not isinstance(self.base, ProductLaw):
            raise ValueError("the first layer is not a product law; use samples")
        second = self.ratio.margin(k)
        return LayeredMargin(self.base.laws[k], second)

    @_equation("EQ-TEN-PDF-004")
    def mapped(
        self, points: Sequence[Sequence[float]]
    ) -> tuple[tuple[Vector, ...], Vector]:
        """Return the points for many sets of uniform numbers with their densities.

        References:
            [EQ-TEN-PDF-004].

        """
        between, second = self.ratio.mapped(points)
        if isinstance(self.base, TensorDensity | LayeredDensity):
            found, first = self.base.mapped(between)
        else:
            found = tuple(self.base.from_unit(u) for u in between)
            first = tuple(self.base.log_density(x) for x in found)
        return found, tuple(a + b for a, b in zip(first, second, strict=True))

    @_equation("EQ-TEN-PDF-004")
    def sample(self, count: int, *, seed: int = 0) -> tuple[Vector, ...]:
        """Return independent points of the density.

        References:
            [EQ-TEN-PDF-004].

        """
        return self.mapped(uniform_points(count, self.dimension, seed))[0]


@dataclass(frozen=True, slots=True)
class DensityApproximation:
    """An approximation of a density and what samples say about it.

    Attributes:
        density: The approximation.
        log_evidence: Estimate of the logarithm of the integral of the given function,
            from samples of the approximation.
        evidence_error: Its standard error.
        distance: Estimated bound of the total variation distance: no probability of
            any event differs by more. It is an estimate from samples.
        effective_share: Estimated effective sample size of importance sampling with
            the approximation, divided by the number of samples.
        converged: Whether ``distance`` is within the tolerance and no given peak was
            missed.
        evaluations: Number of evaluations of the given function.
        reason: Why the approximation has not converged, or an empty text.

    References:
        [EQ-TEN-PDF-005].

    """

    density: TensorDensity | LayeredDensity
    log_evidence: float
    evidence_error: float
    distance: float
    effective_share: float
    converged: bool
    evaluations: int
    reason: str = ""


@_equation("EQ-TEN-PDF-005")
@_equation("EQ-TEN-PDF-003")
@_source("REF-DOLGOV-ETAL-2020", where=None, relation="background")
@_source("REF-CUI-DOLGOV-2022", where=None, relation="background")
def approximate_density(
    log_target: Callable[[Vector], float],
    ranges: Sequence[tuple[float, float]] | None = None,
    *,
    base: SampledDensity | None = None,
    tolerance: float = 0.05,
    parts: int = 8,
    order: int = 4,
    floor: float | None = None,
    starts: Sequence[Sequence[float]] = (),
    max_rank: int = 40,
    samples: int = 400,
    refinements: int = 3,
    seed: int = 0,
) -> DensityApproximation:
    """Approximate a density that is known up to a factor.

    The root of the density is interpolated at the points of a grid. Samples of the
    result are compared with the given function. If the distance is too large, the grid
    and the interpolation are refined.

    Args:
        log_target: The logarithm of the density without its constant. Minus infinity
            is allowed.
        ranges: The box, one pair per variable. It can be left out with ``base``.
        base: A first layer. The result is then the density relative to it, and the
            box is the unit cube of its uniform numbers.
        tolerance: Largest total variation distance.
        parts: Number of parts of every variable at first.
        order: Number of points on every part.
        floor: Share of the uniform law. The default is the square of the tolerance
            divided by ten.
        starts: Points that must not be missed, for example the peaks.
        max_rank: Largest rank.
        samples: Number of samples for the comparison.
        refinements: Largest number of refinements. Each one doubles the parts.
        seed: Seed of the random numbers.

    Returns:
        The approximation with its estimated distance.

    Raises:
        ValueError: If neither or both of ``ranges`` and ``base`` are given, a value
            is out of range, or the function is minus infinity wherever it was tried.

    Equation:
        [EQ-TEN-PDF-005].

    References:
        [EQ-TEN-PDF-003], [EQ-TEN-PDF-005], [REF-DOLGOV-ETAL-2020],
        [REF-CUI-DOLGOV-2022].

    """
    if (ranges is None) == (base is None):
        raise ValueError("either ranges or base is needed")
    if not 0.0 < tolerance < 1.0 or samples < 10 or refinements < 0:
        raise ValueError("tolerance, samples or refinements are out of range")
    share = 0.1 * tolerance**2 if floor is None else floor
    ratios = _Ratio(log_target, base)
    box = [(0.0, 1.0)] * base.dimension if base is not None else list(ranges or ())
    peaks = [tuple(map(float, x)) for x in starts]
    if base is not None:
        peaks = [base.to_unit(x) for x in peaks]
    rng = seeded_generator(seed)
    seeds = [tuple(rng.uniform(a, b) for a, b in box) for _ in range(50)]
    level = max(ratios.many([*peaks, *seeds]))
    if level == -math.inf:
        raise ValueError("the density is zero at all points that were tried")
    best: DensityApproximation | None = None
    for attempt in range(refinements + 1):
        grids = [PiecewiseGrid.uniform(a, b, parts * 2**attempt, order) for a, b in box]
        root, level, settled = _root(
            ratios, grids, peaks, level, 0.3 * tolerance / 4**attempt, max_rank, seed
        )
        own = TensorDensity(root, grids, floor=share)
        points, logs = own.mapped(uniform_points(samples, len(box), seed + 1 + attempt))
        weights = [a - b for a, b in zip(ratios.many(points), logs, strict=True)]
        found = _compared(weights)
        missed = [
            x
            for x in peaks
            if ratios.many([x])[0] - own.log_density(x)
            > found.log_evidence + math.log(10.0)
        ]
        reason = ""
        if found.distance > tolerance:
            reason = "the estimated distance is larger than the tolerance"
            if not settled:
                reason += "; the interpolation has not converged"
        if missed:
            reason = f"the approximation misses the given point {missed[0]}"
        result = DensityApproximation(
            density=own if base is None else LayeredDensity(base, own),
            log_evidence=found.log_evidence,
            evidence_error=found.evidence_error,
            distance=found.distance,
            effective_share=found.effective_share,
            converged=not reason,
            evaluations=ratios.count,
            reason=reason,
        )
        if best is None or result.converged or result.distance < best.distance:
            best = result
        if result.converged:
            break
    assert best is not None
    return best


class _Ratio:
    """The logarithm of a function relative to the first layer.

    References:
        [EQ-TEN-PDF-004].

    """

    __slots__ = ("base", "count", "target")

    @_equation("EQ-TEN-PDF-004")
    def __init__(
        self, target: Callable[[Vector], float], base: SampledDensity | None
    ) -> None:
        """Store the function and the layer.

        References:
            [EQ-TEN-PDF-004]. No equation is evaluated.

        """
        self.target, self.base, self.count = target, base, 0

    @_equation("EQ-TEN-PDF-004")
    def many(self, points: Sequence[Vector]) -> list[float]:
        """Return the values at some points of the box.

        Raises:
            ValueError: If a value is not a number or infinite.

        References:
            [EQ-TEN-PDF-004]. ``log f(x(u)) - log p_1(x(u))`` with a first layer.

        """
        self.count += len(points)
        places: Sequence[Vector] = points
        first: Sequence[float] = [0.0] * len(points)
        if isinstance(self.base, TensorDensity | LayeredDensity):
            places, first = self.base.mapped(points)
        elif self.base is not None:
            places = [self.base.from_unit(u) for u in points]
            first = [self.base.log_density(x) for x in places]
        found = []
        for x, own in zip(places, first, strict=True):
            value = float(self.target(x))
            if math.isnan(value) or value == math.inf:
                raise ValueError(f"the logarithm of the density at {x} is {value}")
            found.append(value - own)
        return found


@_equation("EQ-TEN-PDF-003")
@_equation("EQ-TEN-CROSS-001")
def _root(
    ratios: _Ratio,
    grids: Sequence[PiecewiseGrid],
    peaks: Sequence[Vector],
    level: float,
    tolerance: float,
    max_rank: int,
    seed: int,
) -> tuple[TensorTrain, float, bool]:
    """Return the root of a density at the points of the grids.

    References:
        [EQ-TEN-PDF-003], [EQ-TEN-CROSS-001]. The values are divided by the largest
        one that is known; the interpolation starts again if a much larger one is met.

    """
    starts = [
        tuple(grid.nearest(v) for grid, v in zip(grids, x, strict=True)) for x in peaks
    ]
    while True:
        scale = level

        @_equation("EQ-TEN-PDF-003")
        def values(indices: Sequence[tuple[int, ...]], scale: float = scale) -> Vector:
            """Return the roots of the density at grid points.

            References:
                [EQ-TEN-PDF-003].

            """
            logs = ratios.many(
                [
                    tuple(g.nodes[i] for g, i in zip(grids, index, strict=True))
                    for index in indices
                ]
            )
            if max(logs) > scale + 100.0:
                raise _HigherValueError(max(logs))
            return tuple(
                math.exp(0.5 * (v - scale)) if v > scale - 1400.0 else 0.0 for v in logs
            )

        try:
            found = interpolate_tensor(
                lambda index: values([index])[0],
                [len(g.nodes) for g in grids],
                tolerance=tolerance,
                max_rank=max_rank,
                starts=starts,
                batch=values,
                seed=seed,
            )
        except _HigherValueError as higher:
            level = higher.args[0]
            continue
        return found.train, level, found.converged


class _HigherValueError(Exception):
    """A value of the density is much larger than all values before it.

    References:
        [EQ-TEN-PDF-003]. No equation is evaluated.

    """


@dataclass(frozen=True, slots=True)
class _Comparison:
    """What importance weights say about an approximation.

    References:
        [EQ-TEN-PDF-005].

    """

    log_evidence: float
    evidence_error: float
    distance: float
    effective_share: float


@_equation("EQ-TEN-PDF-005")
def _compared(log_weights: Sequence[float]) -> _Comparison:
    """Return the evidence, the distance and the effective share.

    References:
        [EQ-TEN-PDF-005]. ``(1 - (mean w^(1/2))^2 / mean w)^(1/2)``.

    """
    count, top = len(log_weights), max(log_weights)
    if top == -math.inf:
        return _Comparison(-math.inf, math.inf, 1.0, 0.0)
    weights = [math.exp(v - top) for v in log_weights]
    mean, error = mean_and_error(weights)
    roots = [math.sqrt(w) for w in weights]
    first = math.fsum(roots) / count
    # The variance of the roots keeps its digits for weights that are almost equal.
    spread = math.fsum((r - first) ** 2 for r in roots) / count
    square = math.fsum(w * w for w in weights) / count
    return _Comparison(
        log_evidence=top + math.log(mean),
        evidence_error=error / mean,
        distance=math.sqrt(spread / mean),
        effective_share=mean * mean / square,
    )
