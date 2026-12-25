"""Proved statements about a model with ten uncertain inputs and more.

``certify_probability`` divides the space of the inputs into boxes; with more than four
inputs that matter there are too many of them. Here the whole space is one box. On it
the model is a train of polynomials with a proved error
(:class:`~uncertis.numerics.tensor.TrainModel`). Mean value, standard deviation,
sensitivity indices and moments of this train are exact sums, and the error of the train
bounds the rest ([EQ-CERT-TEN-001]).

For the probability of an event the mean values of powers of the model are used: a
polynomial that is above the indicator of the event everywhere gives an upper bound of
its probability ([EQ-CERT-TEN-002]). No sample is drawn.

An error that is known in the mean square only, as for solutions of differential
equations with uncertain coefficients, also gives proved bounds, but weaker ones
([EQ-CERT-TEN-003]).

Main entry points:
    ``certify_response``: the train of a model and its error.
    ``CertifiedResponse``: bounds of mean value, standard deviation, moments,
        sensitivity indices and probabilities.
    ``response_from_coefficients``: the same for a train that is known already, for
        example the quantity of an equation from ``solve_box_problem``.
    ``ErrorBudget``: the parts of an error with their kinds.

Assumptions:
    Independent inputs with one of the laws normal, lognormal, uniform and
    exponential. A smooth model of operators and
    :class:`~uncertis.numerics.admath` whose trains have small ranks.

Common pitfalls:
    - The proof is about the model as it is written. Errors of the model itself, for
      example of a time step, are given with ``known_errors``.
    - Bounds of probabilities from moments are proved but not sharp: a probability of
      one in a thousand is bounded by a few in a thousand. ``sampled_probability``
      is sharper and holds with a stated confidence.
    - The bound of the error of the train is useless if a formula has poles near the
      box or differences of large numbers. ``converged`` says whether it is not.

References:
    [EQ-CERT-TEN-001], [EQ-CERT-TEN-002], [EQ-CERT-TEN-003], [EQ-CERT-TEN-004],
    [REF-BERTSIMAS-POPESCU-2005], [REF-RAJYAGURU-ETAL-2017].

"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real, integer_at_least, seeded_generator
from uncertis.numerics.linalg import get_backend
from uncertis.numerics.optimize.polynomial import bound_exceedance
from uncertis.numerics.tensor import (
    TensorTrain,
    TrainModel,
    ValueMoments,
    train_model,
    train_model_from_coefficients,
)
from uncertis.numerics.verified import Interval
from uncertis.stats.distributions import Uniform
from uncertis.stats.inference import clopper_pearson_bound
from uncertis.uq.propagation.certified import (
    _as_input,
    _Base,
    _Input,
    _StandardExponential,
    _StandardNormal,
)

__all__ = [
    "CertifiedResponse",
    "CertifiedValue",
    "ErrorBudget",
    "ErrorPart",
    "certify_response",
    "response_from_coefficients",
]

Pair = tuple[float, float]
Model = Callable[[Sequence[Any]], Any]
Moments = tuple[Interval, ...]

# From the strongest statement to the weakest one.
KINDS: Final = ("proved", "bounded", "statistical", "estimated", "assumed")
# Largest rank of the square of a model for its third and fourth moments.
_SQUARE: Final = 128


@dataclass(frozen=True, slots=True)
class ErrorPart:
    """One part of an error.

    Attributes:
        name: Where it comes from, for example ``"truncation"`` or ``"time step"``.
        size: A number that is not negative.
        kind: ``"proved"`` (holds with all rounding errors), ``"bounded"`` (follows from
            a theorem, but was evaluated with an allowance for rounding errors),
            ``"statistical"`` (holds with a stated confidence), ``"estimated"`` or
            ``"assumed"``.

    References:
        [EQ-CERT-TEN-004].

    """

    name: str
    size: float
    kind: str = "proved"

    @_equation("EQ-CERT-TEN-004")
    def __post_init__(self) -> None:
        """Check the size and the kind.

        Raises:
            ValueError: If the size is negative or the kind is unknown.

        References:
            [EQ-CERT-TEN-004]. No equation is evaluated.

        """
        if not self.size >= 0.0:
            raise ValueError("the size of an error must not be negative")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be among {KINDS}")


@dataclass(frozen=True, slots=True)
class ErrorBudget:
    """The parts of an error. Their sum bounds the whole.

    Attributes:
        parts: The parts.

    References:
        [EQ-CERT-TEN-004].

    """

    parts: tuple[ErrorPart, ...]

    @property
    @_equation("EQ-CERT-TEN-004")
    def total(self) -> float:
        """Return the sum of all parts, rounded up.

        References:
            [EQ-CERT-TEN-004]. The triangle inequality.

        """
        return math.nextafter(math.fsum(part.size for part in self.parts), math.inf)

    @property
    @_equation("EQ-CERT-TEN-004")
    def kind(self) -> str:
        """Return the weakest kind of all parts that are not zero.

        References:
            [EQ-CERT-TEN-004]. A sum is proved only if every part is.

        """
        found = [KINDS.index(part.kind) for part in self.parts if part.size > 0.0]
        return KINDS[max(found, default=0)]

    @_equation("EQ-CERT-TEN-004")
    def size(self, name: str) -> float:
        """Return the sum of the parts with a name.

        References:
            [EQ-CERT-TEN-004].

        """
        return math.fsum(part.size for part in self.parts if part.name == name)


@dataclass(frozen=True, slots=True)
class CertifiedValue:
    """Two numbers with the true value between them.

    Attributes:
        lower: Lower bound.
        upper: Upper bound.
        kind: ``"proved"`` if no weaker statement was used, otherwise the weakest kind
            among the parts of the budget.
        budget: Where the distance of the bounds comes from.
        confidence: Probability with which a statistical statement holds, otherwise
            one.

    References:
        [EQ-CERT-TEN-001], [EQ-CERT-TEN-004].

    """

    lower: float
    upper: float
    kind: str
    budget: ErrorBudget
    confidence: float = 1.0

    @property
    @_equation("EQ-CERT-TEN-001")
    def width(self) -> float:
        """Return the distance of the bounds.

        References:
            [EQ-CERT-TEN-001]. A difference.

        """
        return self.upper - self.lower

    @property
    @_equation("EQ-CERT-TEN-001")
    def middle(self) -> float:
        """Return the number between the bounds.

        References:
            [EQ-CERT-TEN-001]. The mean of both.

        """
        return 0.5 * (self.lower + self.upper)

    @_equation("EQ-CERT-TEN-001")
    def __contains__(self, value: float) -> bool:
        """Return whether a number lies between the bounds.

        References:
            [EQ-CERT-TEN-001]. No equation is evaluated.

        """
        return self.lower <= value <= self.upper


@dataclass(frozen=True, slots=True)
class CertifiedResponse:
    """A model of uncertain inputs as a train with bounds of its errors.

    Attributes:
        model: The train in the standard variables of the inputs, with its error.
        outside: Probability of the inputs outside of the box. Mean values and
            sensitivity indices belong to the law on the box.
        converged: Whether the error of the train is within the tolerance. The bounds
            hold also if it is not.
        known_errors: Bounds of further errors of the model.
        scatter: Bound of an error in the mean square, or ``None``.

    References:
        [EQ-CERT-TEN-001].

    """

    model: TrainModel
    outside: float
    converged: bool
    known_errors: tuple[ErrorPart, ...]
    scatter: ErrorPart | None
    _moments: tuple[Moments, ...] = field(repr=False)
    _draws: tuple[Callable[[random.Random], float], ...] = field(repr=False)
    # Moments of the values, which do not depend on a threshold.
    _laws: dict[tuple[int, float, float, int], ValueMoments] = field(
        default_factory=dict, repr=False, compare=False
    )

    # Parts of the errors.

    @_equation("EQ-CERT-TEN-004")
    def _budget(self, more: Sequence[ErrorPart] = ()) -> ErrorBudget:
        """Return the bounds of the error at every point, and further parts.

        References:
            [EQ-CERT-TEN-004].

        """
        error = self.model.error
        return ErrorBudget(
            (
                ErrorPart("series", error.series),
                ErrorPart("truncation", error.truncation),
                ErrorPart("rounding", error.rounding),
                *self.known_errors,
                *([self.scatter] if self.scatter is not None else []),
                *more,
            )
        )

    @_equation("EQ-CERT-TEN-001")
    def _value(self, found: Interval, floor: float = -math.inf) -> CertifiedValue:
        """Return the bounds of a number whose error is that of the model.

        ``found`` contains the errors of the train already. The other parts are added,
        and what is left of the width comes from the moments of the laws.

        References:
            [EQ-CERT-TEN-001].

        """
        more = math.fsum(part.size for part in self.known_errors)
        more += self.scatter.size if self.scatter is not None else 0.0
        rest = max(0.0, found.radius - self.model.error.total)
        budget = self._budget([ErrorPart("moments of the laws", rest)])
        return CertifiedValue(
            max(floor, _down(found.lo - more)),
            _up(found.hi + more),
            budget.kind,
            budget,
        )

    # Statements.

    @_equation("EQ-CERT-TEN-001")
    @_equation("EQ-TEN-ENC-004")
    def bounds(self) -> CertifiedValue:
        """Return bounds of all values of the model on the box.

        Raises:
            ValueError: If an error is known in the mean square only.

        Equation:
            [EQ-CERT-TEN-001].

        References:
            [EQ-CERT-TEN-001], [EQ-TEN-ENC-004].

        """
        if self.scatter is not None:
            raise ValueError("an error in the mean square does not bound the values")
        whole = self.model.bound()
        budget = self._budget()
        more = math.fsum(part.size for part in self.known_errors)
        return CertifiedValue(
            _down(whole.lo - more), _up(whole.hi + more), budget.kind, budget
        )

    @_equation("EQ-CERT-TEN-001")
    @_equation("EQ-TEN-ENC-006")
    def mean(self) -> CertifiedValue:
        """Return bounds of the mean value.

        Equation:
            [EQ-CERT-TEN-001].

        References:
            [EQ-CERT-TEN-001], [EQ-TEN-ENC-006].

        """
        return self._value(self.model.integral(self._moments))

    @_equation("EQ-CERT-TEN-001")
    def _centred(self) -> TrainModel:
        """Return the model minus a number near its mean value.

        References:
            [EQ-CERT-TEN-001]. The subtraction of a constant.

        """
        return self.model - self.model.integral(self._moments).midpoint

    @_equation("EQ-CERT-TEN-001")
    def standard_deviation(self) -> CertifiedValue:
        """Return bounds of the standard deviation.

        Equation:
            [EQ-CERT-TEN-001].

        References:
            [EQ-CERT-TEN-001]. The distance to the constants in the mean square changes
            by at most the error.

        """
        centred = self._centred()
        square = centred.product_integral(centred, self._moments)
        shift = centred.integral(self._moments)
        found = square - shift.square()
        low = math.sqrt(max(0.0, found.lo)) * (1.0 - 1e-15)
        high = math.sqrt(max(0.0, found.hi)) * (1.0 + 1e-15)
        return self._value(Interval(low, high), floor=0.0)

    @_equation("EQ-TEN-ENC-007")
    def _law(
        self, count: int, tolerance: float, scatter: float, max_rank: int
    ) -> ValueMoments:
        """Return the moments of the values of the train, and keep them.

        References:
            [EQ-TEN-ENC-007].

        """
        key = count, tolerance, scatter, max_rank
        if key not in self._laws:
            self._laws[key] = self.model.value_moments(
                self._moments,
                count,
                tolerance=tolerance,
                scatter=scatter,
                max_rank=max_rank,
            )
        return self._laws[key]

    @_equation("EQ-CERT-TEN-001")
    @_equation("EQ-TEN-ENC-007")
    def central_moment(self, order: int) -> CertifiedValue:
        """Return bounds of the mean value of ``(Q - E Q)^order``.

        Args:
            order: Three or four.

        Returns:
            The bounds. If the square of the model needs too many ranks or degrees they
            follow from the range and the standard deviation, and the budget says so.

        Raises:
            ValueError: If the order is another one or if an error is known in the
                mean square only.

        Equation:
            [EQ-CERT-TEN-001].

        References:
            [EQ-CERT-TEN-001], [EQ-TEN-ENC-007]. The moments of a train that is near in
            the mean square, and the terms with the errors in the power of a sum.

        """
        if order not in (3, 4):
            raise ValueError("order must be three or four")
        if self.scatter is not None:
            raise ValueError("this needs a bound of the error at every point")
        simple = self._simple_moment(order)
        budget, whole = self._budget(), self.model.bound()
        # The first shortening shall change less than the error of the model does.
        share = 1e-3 * budget.total / (whole.radius or 1.0)
        share = min(max(share, 1e-12), 1e-6)
        while len((law := self._law(2, share, share, _SQUARE)).means) < 5:
            if share >= 1e-4:
                return simple
            share *= 100.0
        one, first, second, third, fourth = law.means
        # Powers of y from T_1, ..., T_4, and the powers of y minus its mean value.
        square = 0.5 * (second + one)
        cube = 0.25 * (third + 3.0 * first)
        variance = square - first.square()
        found = cube - 3.0 * first * square + 2.0 * first**3
        e = law.distance + math.fsum(part.size for part in self.known_errors)
        s = law.scatter
        deviation = law.radius * math.sqrt(max(0.0, variance.hi)) * (1.0 + 1e-15)
        # Both functions minus their mean values, at any point.
        reach = 2.0 * (law.radius + whole.radius + self.model.error.total + e)
        rough = s * reach * (2.0 * deviation + s)
        deviation += s
        spread = deviation**2
        if order == 3:
            slack = 6.0 * e * spread + 6.0 * e**2 * deviation + 2.0 * e**3
        else:
            fourth = 0.125 * (fourth + 4.0 * second + 3.0 * one)
            found = (
                fourth
                - 4.0 * first * cube
                + 6.0 * first.square() * square
                - 3.0 * first**4
            )
            rough *= reach
            top = law.radius**4 * max(0.0, found.hi) + rough
            cubic = math.sqrt(spread * top) * (1.0 + 1e-15)
            slack = (
                8.0 * e * cubic
                + 24.0 * e**2 * spread
                + 16.0 * e**3 * deviation
                + 4.0 * e**4
            )
        slack, rough = slack * (1.0 + 1e-12), rough * (1.0 + 1e-12)
        found = Interval(law.radius) ** order * found
        parts = ErrorBudget(
            (
                ErrorPart("errors of the model", slack, budget.kind),
                ErrorPart("mean square error", rough),
                ErrorPart("moments of the laws", found.radius),
            )
        )
        slack += rough
        low, high = _down(found.lo - slack), _up(found.hi + slack)
        return CertifiedValue(
            max(low, simple.lower),
            min(high, simple.upper),
            budget.kind,
            parts if high - low < simple.width else simple.budget,
        )

    @_equation("EQ-CERT-TEN-001")
    def _simple_moment(self, order: int) -> CertifiedValue:
        """Return bounds of a central moment from the range and the deviation.

        References:
            [EQ-CERT-TEN-001]. ``|E h^3| <= b E h^2`` and
            ``(E h^2)^2 <= E h^4 <= b^2 E h^2`` for ``|h| <= b``.

        """
        reach = _up(self.bounds().width)
        spread = self.standard_deviation()
        square = Interval(spread.lower, spread.upper).square()
        if order == 3:
            high = (reach * square).hi
            low = -high
        else:
            high = (Interval(reach).square() * square).hi
            low = square.square().lo
        name = "polynomials up to degree 2"
        part = ErrorPart(name, _up(0.5 * high - 0.5 * low), self._budget().kind)
        return CertifiedValue(low, high, part.kind, ErrorBudget((part,)))

    @_equation("EQ-CERT-TEN-001")
    @_equation("EQ-TEN-ENC-006")
    def sensitivity_indices(self) -> tuple[tuple[CertifiedValue, CertifiedValue], ...]:
        """Return bounds of the first and the total index of Sobol for every input.

        Raises:
            ArithmeticError: If the standard deviation may be zero.

        Equation:
            [EQ-CERT-TEN-001].

        References:
            [EQ-CERT-TEN-001], [EQ-TEN-ENC-006]. Conditional mean values are projections
            and do not enlarge an error in the mean square.

        """
        centred, rows = self._centred(), self._moments
        every = range(len(rows))
        more = math.fsum(part.size for part in self.known_errors)
        more += self.scatter.size if self.scatter is not None else 0.0
        shift = centred.integral(rows).square()
        whole = centred.product_integral(centred, rows)
        deviation = _root(whole - shift, more)
        if not deviation.lo > 0.0:
            raise ArithmeticError("the standard deviation may be zero")
        budget = self._budget()
        found = []
        for k in every:
            others = [i for i in every if i != k]
            first = centred.product_integral(centred, rows, alone=others) - shift
            total = whole - centred.product_integral(centred, rows, alone=[k])
            pair = []
            for part in (first, total):
                ratio = (_root(part, more) / deviation).square()
                pair.append(
                    CertifiedValue(
                        max(0.0, ratio.lo), min(1.0, ratio.hi), budget.kind, budget
                    )
                )
            found.append((pair[0], pair[1]))
        return tuple(found)

    @_equation("EQ-CERT-TEN-002")
    @_equation("EQ-CERT-TEN-003")
    @_source("REF-BERTSIMAS-POPESCU-2005", where=None, relation="background")
    def probability_above(
        self,
        threshold: float,
        *,
        count: int = 8,
        tolerance: float = 1e-6,
        scatter: float = 1e-5,
        max_rank: int = 64,
    ) -> CertifiedValue:
        """Return bounds of the probability that the model exceeds a threshold.

        They follow from the mean values of polynomials up to the degree
        ``2 count`` of the model. The bounds are the best ones for these mean values,
        up to the errors.

        Args:
            threshold: The threshold.
            count: Half of the degree. Twice the number halves the distance of the
                bounds roughly and takes about eight times as long. The mean values
                are kept, so that further thresholds are cheap.
            tolerance: What the train of every polynomial may drop in the mean square.
            scatter: Error in the mean square that a first shortening of the train may
                make, as a share of the standard deviation. It saves a lot of time; its
                part of the bounds is in the budget. Zero leaves the train as it is.
            max_rank: Largest rank of the polynomials. If one of them needs more, the
                bounds follow from the polynomials before it. They hold all the same,
                and the budget names the degree that was reached.

        Raises:
            ValueError: If an argument is out of range.

        Equation:
            [EQ-CERT-TEN-002], [EQ-CERT-TEN-003].

        References:
            [EQ-CERT-TEN-002], [EQ-CERT-TEN-003], [REF-BERTSIMAS-POPESCU-2005].

        """
        integer_at_least(count, "count")
        integer_at_least(max_rank, "max_rank")
        if not math.isfinite(threshold):
            raise ValueError("threshold must be a finite number")
        if not 0.0 <= scatter <= 0.1:
            raise ValueError("scatter must be between zero and 0.1")
        spread = self.standard_deviation().middle
        share = min(scatter * spread / (self.model.bound().radius or 1.0), 0.01)
        law = self._law(count, tolerance, share, max_rank)
        distance = law.distance + math.fsum(part.size for part in self.known_errors)
        known = self.scatter
        rough = ErrorPart(
            "mean square error",
            law.scatter + (known.size if known is not None else 0.0),
            known.kind if known is not None and known.size > 0.0 else "proved",
        )
        middle, radius = law.centre, law.radius

        @_equation("EQ-CERT-TEN-002")
        def above(level: float) -> float:
            """Return an upper bound for the train to be at least at a level.

            References:
                [EQ-CERT-TEN-002].

            """
            scaled = (Interval(level) - distance - middle) / radius
            return bound_exceedance(law.means, scaled.lo)

        @_equation("EQ-CERT-TEN-002")
        def below(level: float) -> float:
            """Return an upper bound for the train to be at most at a level.

            References:
                [EQ-CERT-TEN-002]. The same with the signs changed.

            """
            scaled = (Interval(level) + distance - middle) / radius
            turned = tuple(-v if k % 2 else v for k, v in enumerate(law.means))
            return bound_exceedance(turned, -scaled.hi)

        square = 0.5 * (law.means[0] + law.means[2]) - law.means[1] ** 2
        width = radius * math.sqrt(max(0.0, square.midpoint))
        high, reason = _scattered(above, threshold, -1.0, rough, width)
        low, other = _scattered(below, threshold, 1.0, rough, width)
        upper = min(1.0, _up(high + self.outside))
        lower = max(0.0, _down(1.0 - low - self.outside))
        chance = reason + other
        parts = [ErrorPart("outside of the box", self.outside)]
        if rough.size > 0.0:
            parts.append(ErrorPart("mean square error", chance, rough.kind))
        parts += [
            ErrorPart(part.name, 0.0 if part.kind == "proved" else part.size, part.kind)
            for part in self.known_errors
        ]
        gap = max(0.0, upper - lower - self.outside - chance)
        name = f"polynomials up to degree {len(law.means) - 1}"
        budget = ErrorBudget((ErrorPart(name, gap), *parts))
        return CertifiedValue(lower, upper, budget.kind, budget)

    @_equation("EQ-CERT-TEN-002")
    @_source("REF-CLOPPER-PEARSON-1934", where=None, relation="background")
    def sampled_probability(
        self,
        threshold: float,
        *,
        samples: int = 10_000,
        confidence: float = 0.999,
        seed: int = 0,
    ) -> CertifiedValue:
        """Return bounds of the same probability from evaluations of the train.

        Points where the train is nearer to the threshold than its proved error count
        for the upper bound only. The bounds hold with the stated confidence.

        Args:
            threshold: The threshold.
            samples: Number of points.
            confidence: Probability with which the bounds hold.
            seed: Seed of the random numbers.

        Raises:
            ValueError: If an argument is out of range or if an error is known in the
                mean square only.

        Equation:
            [EQ-CERT-TEN-002].

        References:
            [EQ-CERT-TEN-002], [REF-CLOPPER-PEARSON-1934]. Exact binomial limits.

        """
        integer_at_least(samples, "samples")
        finite_real(threshold, "threshold")
        if samples < 1 or not 0.0 < confidence < 1.0:
            raise ValueError("samples must be positive and confidence below one")
        if self.scatter is not None:
            raise ValueError("this needs a bound of the error at every point")
        rng = seeded_generator(seed)
        more = math.fsum(part.size for part in self.known_errors)
        more = (more + self.model.error.total) * (1.0 + 1e-15)
        sure = possible = left = 0
        while left < samples:
            points = []
            for _ in range(min(500, samples - left)):
                drawn = [draw(rng) for draw in self._draws]
                if all(-1.0 <= s <= 1.0 for s in drawn):
                    points.append(drawn)
                else:
                    # Nothing is known outside of the box.
                    possible += 1
            left += min(500, samples - left)
            if not points:
                continue
            values, slip = self.model.values(points)
            distance = _up(more + slip)
            sure += sum(v - distance > threshold for v in values)
            possible += sum(v + distance > threshold for v in values)
        level = 0.5 * (1.0 + confidence)
        lower = clopper_pearson_bound(sure, samples, confidence=level, side="lower")
        upper = clopper_pearson_bound(possible, samples, confidence=level, side="upper")
        doubt = (possible - sure) / samples
        noise = max(0.0, upper - lower - doubt)
        budget = ErrorBudget(
            (
                ErrorPart("undecided points", doubt),
                ErrorPart("sampling", noise, "statistical"),
                *(part for part in self.known_errors if part.kind != "proved"),
            )
        )
        return CertifiedValue(lower, upper, budget.kind, budget, confidence)


@_equation("EQ-CERT-TEN-001")
def _down(value: float) -> float:
    """Return the next smaller float.

    References:
        [EQ-CERT-TEN-001]. No equation is evaluated.

    """
    return math.nextafter(value, -math.inf)


@_equation("EQ-CERT-TEN-001")
def _up(value: float) -> float:
    """Return the next larger float.

    References:
        [EQ-CERT-TEN-001]. No equation is evaluated.

    """
    return math.nextafter(value, math.inf)


@_equation("EQ-CERT-TEN-001")
def _root(square: Interval, more: float) -> Interval:
    """Return a root whose value may change by an error.

    References:
        [EQ-CERT-TEN-001].

    """
    low = math.sqrt(max(0.0, square.lo)) * (1.0 - 1e-15) - more
    high = math.sqrt(max(0.0, square.hi)) * (1.0 + 1e-15) + more
    return Interval(max(0.0, low), high)


@_equation("EQ-CERT-TEN-003")
def _scattered(
    tail: Callable[[float], float],
    threshold: float,
    sign: float,
    scatter: ErrorPart | None,
    width: float,
) -> tuple[float, float]:
    """Return a bound of a probability for a value with an error in the mean square.

    Args:
        tail: Bounds of the probability for the value without the error.
        threshold: The threshold.
        sign: Direction in which the threshold must be moved.
        scatter: The error, if there is one.
        width: Standard deviation of the value, for the choice of the shift.

    Returns:
        The bound and the part of it that comes from this error.

    References:
        [EQ-CERT-TEN-003]. The inequality of Chebyshev for the error, with the best of
        three shifts of the threshold. For a density ``f`` the sum of ``f s`` and
        ``(e / s)^2`` is smallest where the second one is ``(e f / 2)^(2/3)``.

    """
    first = tail(threshold)
    if scatter is None or scatter.size == 0.0 or first >= 1.0:
        return first, 0.0
    best = 1.0, 0.0
    guess = (0.5 * scatter.size * first / max(width, scatter.size)) ** (2.0 / 3.0)
    for factor in (0.25, 1.0, 4.0):
        # The error exceeds the shift with this chance at most.
        chance = max(factor * guess, 1e-15)
        shift = scatter.size / math.sqrt(chance) * (1.0 + 1e-12)
        found = _up(tail(threshold + sign * shift) + _up(chance))
        if found < best[0]:
            best = found, chance
    return best


# Laws.


@lru_cache(maxsize=256)
@_equation("EQ-TEN-ENC-006")
def _flat_moments(count: int) -> Moments:
    """Return the mean values of Chebyshev polynomials for the uniform law.

    References:
        [EQ-TEN-ENC-006]. ``1 / (1 - j^2)`` for even ``j`` and zero for odd ones.

    """
    return tuple(
        Interval(1.0) / (1 - j * j) if j % 2 == 0 else Interval(0.0)
        for j in range(count)
    )


@_equation("EQ-TEN-ENC-006")
def _law_moments(base: _Base, low: float, high: float, count: int) -> Moments:
    """Return the mean values of Chebyshev polynomials for a law on an interval.

    Args:
        base: The law.
        low: Lower end.
        high: Upper end.
        count: Number of mean values.

    References:
        [EQ-TEN-ENC-006]. The density is a sum of Chebyshev polynomials with a proved
        error, whose products with ``T_j`` are integrated exactly.

    """
    density = train_model(
        lambda z: base.density(z[0]), [(low, high)], tolerance=1e-14, max_degree=160
    )
    parts = [float(block[0][0]) for block in density.coefficients.cores[0]]
    flat = _flat_moments(count + len(parts))
    slack = density.error.total
    found = []
    for j in range(count):
        total = Interval(-slack, slack)
        for i, v in enumerate(parts):
            total = total + v * 0.5 * (flat[i + j] + flat[abs(i - j)])
        found.append(total)
    return tuple(v / found[0] if j else Interval(1.0) for j, v in enumerate(found))


@_equation("EQ-CERT-TEN-001")
def _usual_ranks() -> tuple[int, ...]:
    """Return the limits of the ranks that are tried if the caller gives none.

    References:
        [EQ-CERT-TEN-001]. No equation is evaluated. A rank of 96 takes seconds with
        NumPy and hours in plain Python. If a product of such trains is too large, the
        smaller limit is used.

    """
    return (96, 32) if get_backend().name == "numpy" else (32,)


@_equation("EQ-CERT-TEN-001")
def _searched(
    function: Callable[[Sequence[Any]], Any],
    box: Sequence[Pair],
    tolerance: float,
    limit: int,
    max_degree: int,
) -> tuple[TrainModel | None, Exception | None]:
    """Return the train that has the smallest error, or is good enough.

    Args:
        function: The model of the standard variables.
        box: The intervals of the variables.
        tolerance: Wanted error relative to half of the range of the values.
        limit: Largest rank of a train.
        max_degree: Largest degree in one variable.

    Returns:
        The train, or ``None`` with the last reason why there is none.

    References:
        [EQ-CERT-TEN-001]. The tolerance of the single steps is chosen by trial.

    """
    best: TrainModel | None = None
    reason: Exception | None = None

    @_equation("EQ-CERT-TEN-001")
    def attempt(step: float) -> TrainModel:
        """Return the train for one tolerance of the single steps.

        References:
            [EQ-CERT-TEN-001]. No equation is evaluated.

        """
        return train_model(
            function, box, tolerance=step, max_rank=limit, max_degree=max_degree
        )

    largest, smallest = 1e-4, 1e-13
    step = first = min(0.01 * tolerance, largest)
    for _ in range(8):
        try:
            found = attempt(step)
        except (ArithmeticError, ValueError) as problem:
            reason = problem
            if best is not None or step <= smallest:
                break
            step = max(0.01 * step, smallest)
            continue
        wanted = tolerance * found.bound().radius
        gain = math.inf if best is None else best.error.total / found.error.total
        if gain > 1.0:
            best = found
        # Smaller steps need more ranks. At the limit they cost time and bring nothing.
        full = max(found.ranks, default=1) >= limit
        useless = gain < 2.0 or step <= smallest or full
        if found.error.total <= wanted or useless:
            break
        ratio = wanted / found.error.total
        step = max(0.1 * step * max(0.01, ratio), smallest)
    # If a limit of the ranks is in the way, larger steps can have a smaller error.
    while (
        best is None or best.error.total > tolerance * best.bound().radius
    ) and 100.0 * first <= largest:
        first *= 100.0
        try:
            found = attempt(first)
        except (ArithmeticError, ValueError):
            continue
        if best is not None and found.error.total >= best.error.total:
            break
        best = found
    return best, reason


@_equation("EQ-CERT-TEN-001")
@_source("REF-RAJYAGURU-ETAL-2017", where=None, relation="background")
def certify_response(
    model: Model,
    inputs: Sequence[object],
    *,
    tolerance: float = 1e-6,
    outside: float = 1e-9,
    known_errors: Sequence[ErrorPart] = (),
    max_rank: int | None = None,
    max_degree: int = 60,
) -> CertifiedResponse:
    """Return a model of uncertain inputs as a train with a proved error.

    Args:
        model: ``g(x)`` for the list ``x`` of all inputs, written with operators and
            ``admath``.
        inputs: One law per input: ``Uniform``, ``Normal``, ``LogNormal`` or
            ``Exponential``. The inputs are independent.
        tolerance: Wanted error of the train relative to half of the range of the
            values.
        outside: Probability that may be left out of the box of the inputs.
        known_errors: Bounds of further errors of the model that hold at every point.
        max_rank: Largest rank of a train, by default 32 in plain Python and 96 with
            NumPy (32 if a product of two trains is too large then). If the limit is
            reached the error grows quickly, and ``converged`` is false. A larger limit
            costs time.
        max_degree: Largest degree in one variable.

    Returns:
        The response. Its statements hold also if it has not converged.

    Raises:
        ArithmeticError: If no train of these ranks and degrees has a useful error, for
            example because a divisor may be zero.
        TypeError: If an input has no law of this kind.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-CERT-TEN-001].

    References:
        [EQ-CERT-TEN-001], [REF-RAJYAGURU-ETAL-2017].

    """
    if not inputs:
        raise ValueError("a model needs an input")
    if not 0.0 < tolerance < 1.0 or not 0.0 < outside < 0.5:
        raise ValueError("tolerance or outside is out of range")
    laws = [
        _as_input(given, k, outside / len(inputs)) for k, given in enumerate(inputs)
    ]
    if any(law.base is None for law in laws):
        raise TypeError("every input needs a law; see certify_mean for intervals")
    box = [law.box for law in laws]

    @_equation("EQ-CERT-TEN-001")
    def composed(z: Sequence[Any]) -> Any:
        """Return the model of the standard variables.

        References:
            [EQ-CERT-TEN-001]. No equation is evaluated.

        """
        return model([law.physical(v) for law, v in zip(laws, z, strict=True)])

    best: TrainModel | None = None
    reason: Exception | None = None
    for limit in _usual_ranks() if max_rank is None else (max_rank,):
        best, reason = _searched(composed, box, tolerance, limit, max_degree)
        if best is not None:
            break
    left_out = math.fsum(_outside(law) for law in laws)
    if best is None:
        raise ArithmeticError(f"the model has no train with a bound: {reason}")
    return CertifiedResponse(
        model=best,
        outside=left_out if left_out == 0.0 else _up(left_out),
        converged=best.error.total <= tolerance * best.bound().radius,
        known_errors=tuple(known_errors),
        scatter=None,
        _moments=tuple(_rows(law, 4 * max_degree + 1) for law in laws),
        _draws=tuple(map(_draw_of, laws)),
    )


@_equation("EQ-CERT-PROB-001")
def _outside(law: _Input) -> float:
    """Return a bound of the probability that an input is outside of its interval.

    References:
        [EQ-CERT-PROB-001].

    """
    return law.base.outside(*law.box) if law.base is not None else 0.0


@_equation("EQ-CERT-TEN-002")
def _draw_of(law: _Input) -> Callable[[random.Random], float]:
    """Return a function that draws the scaled variable of an input.

    References:
        [EQ-CERT-TEN-002]. The values from -1 to 1 belong to the box.

    """
    low, high = law.box
    middle, half = 0.5 * (low + high), 0.5 * (high - low)
    if isinstance(law.base, _StandardNormal):
        return lambda rng: (rng.gauss(0.0, 1.0) - middle) / half
    if isinstance(law.base, _StandardExponential):
        return lambda rng: (rng.expovariate(1.0) - middle) / half
    return lambda rng: rng.uniform(-1.0, 1.0)


@_equation("EQ-TEN-ENC-006")
def _rows(law: _Input, count: int) -> Moments:
    """Return the moments of an input.

    References:
        [EQ-TEN-ENC-006].

    """
    if law.base is None or not law.base.outside(*law.box):
        return _flat_moments(count)
    return _law_moments(law.base, *law.box, count)


@_equation("EQ-CERT-TEN-003")
@_equation("EQ-CERT-TEN-001")
def response_from_coefficients(
    coefficients: TensorTrain,
    *,
    error: ErrorPart | None = None,
    mean_square_error: ErrorPart | None = None,
    max_rank: int | None = None,
    max_degree: int = 60,
) -> CertifiedResponse:
    """Return the response of a train of Legendre coefficients.

    The inputs are uniform from -1 to 1. A quantity of the solution of an equation from
    ``solve_box_problem`` has this form as a function of the parameters. Its error is
    known in the mean square.

    Args:
        coefficients: Coefficients for products of Legendre polynomials whose mean
            square is one.
        error: Bound of the error at every point.
        mean_square_error: Bound of the error in the mean square.
        max_rank: Largest rank of a train, by default as in ``certify_response`` or the
            largest rank of the coefficients if it is higher. A smaller limit cuts the
            coefficients. All bounds count what was cut, and ``converged`` is false if
            it is more than a millionth of their norm.
        max_degree: Largest degree in one variable.

    Returns:
        The response.

    Raises:
        ValueError: If the degrees are too large.

    Equation:
        [EQ-CERT-TEN-003].

    References:
        [EQ-CERT-TEN-001], [EQ-CERT-TEN-003].

    """
    if max(coefficients.shape) > max_degree + 1:
        raise ValueError("max_degree is smaller than the degree of the coefficients")
    laws = [
        _as_input(Uniform(-1.0, 1.0), k, 1.0) for k in range(len(coefficients.shape))
    ]
    if max_rank is None:
        max_rank = max((_usual_ranks()[0], *coefficients.ranks))
    model = train_model_from_coefficients(
        coefficients,
        [(-1.0, 1.0)] * len(coefficients.shape),
        polynomials="legendre",
        tolerance=1e-13,
        max_rank=max_rank,
        max_degree=max_degree,
    )
    return CertifiedResponse(
        model=model,
        outside=0.0,
        converged=model.error.total <= 1e-6 * coefficients.norm,
        known_errors=() if error is None else (error,),
        scatter=mean_square_error,
        _moments=tuple(_rows(law, 4 * max_degree + 1) for law in laws),
        _draws=tuple(map(_draw_of, laws)),
    )
