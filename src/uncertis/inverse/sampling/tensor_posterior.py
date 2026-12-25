"""Bayesian inversion with densities in train format.

The prior is the first layer, so that the ratio of posterior and prior, the likelihood,
is what has to be approximated, on the unit cube and without a cut of the range of the
parameters. A narrow likelihood is raised to small powers first; every power gives a
layer in whose coordinates the next one is moderate ([EQ-INV-TEN-001]). The result is an
approximation. Independent samples of it with importance weights, or a chain that uses
it for its proposals, give estimates for the exact posterior ([EQ-INV-TEN-002]).

Main entry points:
    ``tensor_posterior``: from a log likelihood and a prior.
    ``TensorPosterior``: samples with weights, chains and updates with new data.

Assumptions:
    The likelihood can be evaluated tens of thousands of times. For expensive models a
    surrogate comes first, for example ``fit_function_train``.

Common pitfalls:
    - ``distance`` and the effective sample size are estimated from samples of the
      approximation. A peak that it has missed does not show. Give known peaks as
      ``starts``, or compare with a sampler that starts from the prior.

References:
    [EQ-INV-TEN-001], [EQ-INV-TEN-002], [REF-DOLGOV-ETAL-2020], [REF-CUI-DOLGOV-2022],
    [REF-VEHTARI-ETAL-2024].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_seed, seeded_generator
from uncertis.numerics.linalg import Vector
from uncertis.numerics.tensor import (
    DensityApproximation,
    LayeredDensity,
    MarginalLaw,
    ProductLaw,
    SampledDensity,
    TensorDensity,
    approximate_density,
)
from uncertis.stats.inference import (
    ImportanceEstimate,
    PSISResult,
    effective_sample_size,
    pareto_smooth,
)
from uncertis.uq.modeling import JointInput

__all__ = [
    "ProposalChain",
    "TensorPosterior",
    "WeightedSample",
    "tensor_posterior",
]

LogFunction = Callable[[Vector], float]


class _PriorLayer:
    """A joint input law with the methods of a first layer.

    References:
        [EQ-INV-TEN-001].

    """

    __slots__ = ("prior",)

    @_equation("EQ-INV-TEN-001")
    def __init__(self, prior: JointInput) -> None:
        """Store the law.

        References:
            [EQ-INV-TEN-001]. No equation is evaluated.

        """
        self.prior = prior

    @property
    @_equation("EQ-INV-TEN-001")
    def dimension(self) -> int:
        """Return the number of parameters.

        References:
            [EQ-INV-TEN-001]. No equation is evaluated.

        """
        return self.prior.dimension

    @_equation("EQ-INV-TEN-001")
    def log_density(self, x: Sequence[float]) -> float:
        """Return the logarithm of the prior density.

        References:
            [EQ-INV-TEN-001].

        """
        return self.prior.log_pdf(x)

    @_equation("EQ-INV-TEN-001")
    def from_unit(self, u: Sequence[float]) -> Vector:
        """Return the parameters for uniform numbers.

        References:
            [EQ-INV-TEN-001].

        """
        return self.prior.from_unit([min(1.0 - 2.0**-53, max(2.0**-60, v)) for v in u])

    @_equation("EQ-INV-TEN-001")
    def to_unit(self, x: Sequence[float]) -> Vector:
        """Return the uniform numbers for parameters.

        References:
            [EQ-INV-TEN-001].

        """
        normal = NormalDist()
        return tuple(normal.cdf(z) for z in self.prior.to_standard_normal(x))


@dataclass(frozen=True, slots=True)
class WeightedSample:
    """Independent points of an approximation with weights for the exact posterior.

    Attributes:
        points: The points.
        log_weights: Logarithms of posterior without constant over approximation.
        log_evidence: Logarithm of the mean weight, the evidence.
        evidence_error: Its standard error.
        smoothed: The normalized weights with a smoothed tail and their diagnostics.

    References:
        [EQ-INV-TEN-002], [REF-VEHTARI-ETAL-2024].

    """

    points: tuple[Vector, ...] = field(repr=False)
    log_weights: Vector = field(repr=False)
    log_evidence: float
    evidence_error: float
    smoothed: PSISResult = field(repr=False)

    @property
    @_equation("EQ-INV-TEN-002")
    def effective_size(self) -> float:
        """Return the effective number of points.

        References:
            [EQ-INV-TEN-002].

        """
        return self.smoothed.effective_sample_size

    @_equation("EQ-INV-TEN-002")
    def expectation(self, function: Callable[[Vector], float]) -> ImportanceEstimate:
        """Return the posterior mean of a function with its standard error.

        Args:
            function: A function of the parameters, for example a prediction.

        Equation:
            [EQ-INV-TEN-002].

        References:
            [EQ-INV-TEN-002]. ``reliable`` is false if a few weights dominate.

        """
        return self.smoothed.expectation([float(function(x)) for x in self.points])

    @_equation("EQ-INV-TEN-002")
    def probability(self, event: Callable[[Vector], bool]) -> ImportanceEstimate:
        """Return the posterior probability of an event with its standard error.

        References:
            [EQ-INV-TEN-002]. The mean of an indicator.

        """
        return self.expectation(lambda x: float(bool(event(x))))

    @_equation("EQ-INV-TEN-002")
    def quantile(
        self, function: Callable[[Vector], float], probability: float
    ) -> tuple[float, float, float]:
        """Return a posterior quantile with a 95 % interval.

        Args:
            function: A function of the parameters.
            probability: Between zero and one.

        Returns:
            The quantile and the ends of the interval.

        Raises:
            ValueError: If the probability is out of range.

        References:
            [EQ-INV-TEN-002]. The interval holds the quantiles for the probability
            plus and minus 1.96 standard errors of the distribution function.

        """
        if not 0.0 < probability < 1.0:
            raise ValueError("a probability must be between 0 and 1")
        weights = [math.exp(v) for v in self.smoothed.log_weights]
        pairs = sorted(
            (float(function(x)), w) for x, w in zip(self.points, weights, strict=True)
        )

        @_equation("EQ-INV-TEN-002")
        def level(target: float) -> float:
            """Return the smallest value whose weights add to the target.

            References:
                [EQ-INV-TEN-002].

            """
            running = 0.0
            for value, weight in pairs:
                running += weight
                if running >= target:
                    return value
            return pairs[-1][0]

        middle = level(probability)
        variance = math.fsum(
            (w * (float(value <= middle) - probability)) ** 2 for value, w in pairs
        )
        reach = 1.959963984540054 * math.sqrt(variance)
        return middle, level(probability - reach), level(probability + reach)

    @_equation("EQ-INV-TEN-002")
    def covariance(self) -> tuple[Vector, ...]:
        """Return the posterior covariance matrix.

        References:
            [EQ-INV-TEN-002].

        """
        weights = [math.exp(v) for v in self.smoothed.log_weights]
        size = len(self.points[0])
        means = [
            math.fsum(w * x[k] for w, x in zip(weights, self.points, strict=True))
            for k in range(size)
        ]
        return tuple(
            tuple(
                math.fsum(
                    w * (x[i] - means[i]) * (x[j] - means[j])
                    for w, x in zip(weights, self.points, strict=True)
                )
                for j in range(size)
            )
            for i in range(size)
        )

    @_equation("EQ-INV-TEN-002")
    def resampled(self, count: int, *, seed: int = 0) -> tuple[Vector, ...]:
        """Return points of equal weight, drawn with the weights.

        References:
            [EQ-INV-TEN-002]. Points can appear several times.

        """
        weights = [math.exp(v) for v in self.smoothed.log_weights]
        return tuple(seeded_generator(seed).choices(self.points, weights, k=count))


@dataclass(frozen=True, slots=True)
class ProposalChain:
    """A Markov chain for the exact posterior with proposals of an approximation.

    Attributes:
        points: The states.
        acceptance: Share of accepted proposals.
        effective_size: Smallest effective number of states over the parameters.

    References:
        [EQ-INV-TEN-002].

    """

    points: tuple[Vector, ...] = field(repr=False)
    acceptance: float
    effective_size: float


@dataclass(frozen=True, slots=True)
class TensorPosterior:
    """An approximate posterior and the function that it approximates.

    Attributes:
        density: The approximation.
        layers: What samples say about every layer. The last one is that of the
            posterior.
        powers: The powers of the likelihood that belong to the layers.

    References:
        [EQ-INV-TEN-001].

    """

    density: TensorDensity | LayeredDensity
    layers: tuple[DensityApproximation, ...] = field(repr=False)
    powers: Vector
    _log_target: LogFunction = field(repr=False)

    @property
    @_equation("EQ-INV-TEN-001")
    def distance(self) -> float:
        """Return the estimated bound of the total variation distance.

        References:
            [EQ-INV-TEN-001].

        """
        return self.layers[-1].distance

    @property
    @_equation("EQ-INV-TEN-001")
    def converged(self) -> bool:
        """Return whether the last layer meets its tolerance.

        References:
            [EQ-INV-TEN-001].

        """
        return self.layers[-1].converged

    @property
    @_equation("EQ-INV-TEN-001")
    def log_evidence(self) -> float:
        """Return the estimated logarithm of the evidence.

        References:
            [EQ-INV-TEN-001].

        """
        return self.layers[-1].log_evidence

    @_equation("EQ-INV-TEN-002")
    def sample(self, count: int, *, seed: int = 0) -> WeightedSample:
        """Return independent points with weights for the exact posterior.

        Args:
            count: Number of points, at least two.
            seed: Seed of the random numbers.

        Raises:
            ValueError: If ``count`` is too small.

        Equation:
            [EQ-INV-TEN-002].

        References:
            [EQ-INV-TEN-002].

        """
        if count < 2:
            raise ValueError("count must be at least 2")
        points, logs = self._drawn(count, seed)
        weights = tuple(
            self._log_target(x) - v for x, v in zip(points, logs, strict=True)
        )
        top = max(weights)
        parts = [math.exp(v - top) for v in weights]
        mean = math.fsum(parts) / count
        spread = math.fsum((p - mean) ** 2 for p in parts) / (count - 1)
        return WeightedSample(
            points=points,
            log_weights=weights,
            log_evidence=top + math.log(mean),
            evidence_error=math.sqrt(spread / count) / mean,
            smoothed=pareto_smooth(weights),
        )

    @_equation("EQ-INV-TEN-001")
    def _drawn(self, count: int, seed: int) -> tuple[tuple[Vector, ...], Vector]:
        """Return points of the approximation and the logarithms of its density.

        References:
            [EQ-INV-TEN-001].

        """
        rng = seeded_generator(seed)
        size = self.density.dimension
        return self.density.mapped(
            [[rng.random() for _ in range(size)] for _ in range(count)]
        )

    @_equation("EQ-INV-TEN-002")
    def chain(self, count: int, *, seed: int = 0) -> ProposalChain:
        """Return a Markov chain whose stationary law is the exact posterior.

        Args:
            count: Number of states, at least four.
            seed: Seed of the random numbers.

        Raises:
            ValueError: If ``count`` is too small.

        Equation:
            [EQ-INV-TEN-002].

        References:
            [EQ-INV-TEN-002]. The proposals do not depend on the present state. With a
            constant part in the density the weights are bounded, so that the chain
            forgets its start at a geometric rate.

        """
        if count < 4:
            raise ValueError("count must be at least 4")
        points, logs = self._drawn(count, seed)
        rng = random.Random(f"{integer_seed(seed)}/chain")
        states, accepted = [points[0]], 0
        present = self._log_target(points[0]) - logs[0]
        for x, own in zip(points[1:], logs[1:], strict=True):
            weight = self._log_target(x) - own
            if weight >= present or rng.random() < math.exp(weight - present):
                present = weight
                accepted += 1
                states.append(x)
            else:
                states.append(states[-1])
        sizes = [
            effective_sample_size([[x[k] for x in states]])
            for k in range(self.density.dimension)
        ]
        return ProposalChain(tuple(states), accepted / (count - 1), min(sizes))

    @_equation("EQ-INV-TEN-001")
    def updated(
        self,
        log_likelihood: LogFunction,
        *,
        tolerance: float = 0.05,
        parts: int = 8,
        order: int = 6,
        max_rank: int = 40,
        starts: Sequence[Sequence[float]] = (),
        samples: int = 400,
        seed: int = 0,
    ) -> TensorPosterior:
        """Return the posterior after more data.

        The present approximation is the first layer for the new likelihood. The exact
        functions are multiplied, so that errors of the approximations do not add up
        in the weights.

        Args:
            log_likelihood: Logarithm of the likelihood of the new data.
            tolerance: As for ``tensor_posterior``.
            parts: As for ``tensor_posterior``.
            order: As for ``tensor_posterior``.
            max_rank: As for ``tensor_posterior``.
            starts: As for ``tensor_posterior``.
            samples: As for ``tensor_posterior``.
            seed: As for ``tensor_posterior``.

        References:
            [EQ-INV-TEN-001].

        """
        before = self._log_target

        @_equation("EQ-INV-TEN-001")
        def target(x: Vector) -> float:
            """Return the logarithm of the product of all factors.

            References:
                [EQ-INV-TEN-001].

            """
            return before(x) + log_likelihood(x)

        layer = approximate_density(
            target,
            base=self.density,
            tolerance=tolerance,
            parts=parts,
            order=order,
            max_rank=max_rank,
            starts=starts,
            samples=samples,
            seed=seed,
        )
        return TensorPosterior(
            density=layer.density,
            layers=(*self.layers, layer),
            powers=(*self.powers, 1.0),
            _log_target=target,
        )


@_equation("EQ-INV-TEN-001")
@_source("REF-DOLGOV-ETAL-2020", where=None, relation="background")
@_source("REF-CUI-DOLGOV-2022", where=None, relation="background")
def tensor_posterior(
    log_likelihood: LogFunction,
    prior: JointInput | SampledDensity,
    *,
    tolerance: float = 0.05,
    powers: Sequence[float] | None = None,
    parts: int = 8,
    order: int = 6,
    max_rank: int = 40,
    starts: Sequence[Sequence[float]] = (),
    samples: int = 400,
    seed: int = 0,
) -> TensorPosterior:
    """Approximate a posterior density in train format.

    Args:
        log_likelihood: Logarithm of the likelihood, a constant may be missing.
        prior: The prior, a joint law of continuous inputs or a density with the
            methods of ``SampledDensity``.
        tolerance: Largest estimated total variation distance.
        powers: Increasing powers of the likelihood, the last one is one. By default
            they are chosen so that a fifth of the samples of one layer stays
            effective for the next one.
        parts: Number of parts of every parameter at first.
        order: Number of points on every part.
        max_rank: Largest rank.
        starts: Points that must not be missed, for example the known peaks.
        samples: Number of samples for the comparison.
        seed: Seed of the random numbers.

    Returns:
        The approximation.

    Raises:
        ValueError: If the powers do not increase to one, or the prior has a discrete
            input.

    Equation:
        [EQ-INV-TEN-001].

    References:
        [EQ-INV-TEN-001], [REF-DOLGOV-ETAL-2020], [REF-CUI-DOLGOV-2022].

    """
    base: SampledDensity
    if isinstance(prior, JointInput):
        prior.require_continuous("the tensor posterior")
        if prior.is_independent:
            laws = [cast(MarginalLaw, item.distribution) for item in prior.inputs]
            base = ProductLaw(laws)
        else:
            base = _PriorLayer(prior)
    else:
        base = prior
    if powers is not None:
        steps = [0.0, *map(float, powers)]
        if steps[-1] != 1.0 or any(
            b <= a for a, b in zip(steps, steps[1:], strict=False)
        ):
            raise ValueError("the powers must increase to one")
    first = base
    present = 0.0
    layers: list[DensityApproximation] = []
    used: list[float] = []
    while present < 1.0:
        if powers is None:
            power = _next_power(
                log_likelihood, base, present, samples, seed + len(used)
            )
        else:
            power = float(powers[len(used)])

        @_equation("EQ-INV-TEN-001")
        def target(x: Vector, power: float = power) -> float:
            """Return the logarithm of prior times a power of the likelihood.

            References:
                [EQ-INV-TEN-001].

            """
            own = first.log_density(x)
            return own + power * log_likelihood(x) if own > -math.inf else own

        layer = approximate_density(
            target,
            base=base,
            tolerance=tolerance if power == 1.0 else max(tolerance, 0.3),
            parts=parts,
            order=order,
            max_rank=max_rank,
            starts=starts,
            samples=samples,
            seed=seed + len(used),
        )
        base, present = layer.density, power
        layers.append(layer)
        used.append(power)
    return TensorPosterior(
        density=layers[-1].density,
        layers=tuple(layers),
        powers=tuple(used),
        _log_target=target,
    )


@_equation("EQ-INV-TEN-001")
def _next_power(
    log_likelihood: LogFunction,
    base: SampledDensity,
    present: float,
    samples: int,
    seed: int,
) -> float:
    """Return the next power of the likelihood.

    References:
        [EQ-INV-TEN-001]. The largest one for which a fifth of the samples of the last
        layer is effective, found by bisection.

    """
    rng = random.Random(f"{integer_seed(seed)}/power")
    size = base.dimension
    units = [[rng.random() for _ in range(size)] for _ in range(samples)]
    if isinstance(base, TensorDensity | LayeredDensity):
        points, _ = base.mapped(units)
    else:
        points = tuple(base.from_unit(u) for u in units)
    values = [log_likelihood(x) for x in points]
    top = max(values)
    if top == -math.inf:
        raise ValueError("the likelihood is zero at all samples of the prior")

    @_equation("EQ-INV-TEN-001")
    def share(step: float) -> float:
        """Return the effective share of the samples for a step of the power.

        References:
            [EQ-INV-TEN-001].

        """
        parts = [math.exp(step * (v - top)) if v > -math.inf else 0.0 for v in values]
        square = math.fsum(p * p for p in parts)
        return math.fsum(parts) ** 2 / (square * len(parts))

    whole = 1.0 - present
    if share(whole) >= 0.2:
        return 1.0
    low, high = 0.0, whole
    for _ in range(50):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if share(middle) >= 0.2 else (low, middle)
    return present + max(low, 1e-12 * whole)
