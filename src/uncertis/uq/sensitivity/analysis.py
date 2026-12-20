"""Local and variance-based global sensitivity analysis."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import repeat
from operator import mul, sub
from typing import Any, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.uq.sensitivity._sobol_estimators import (
    alternative_indices,
    check_estimator,
    closed_index,
)


@dataclass(frozen=True, slots=True)
class LocalSensitivityResult:
    """Central finite-difference gradient and model-evaluation cost.

    References:
        [REF-SALTELLI-2008, Chapter 1].

    """

    point: tuple[float, ...]
    gradient: tuple[float, ...]
    steps: tuple[float, ...]
    evaluations: int

    @_equation("EQ-SENS-LOCAL-001")
    @_source("REF-FORNBERG-1988", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate aligned finite vectors and exact evaluation accounting.

        Raises:
            TypeError: If fields contain invalid types.
            ValueError: If vector dimensions or evaluation counts disagree.

        References:
            [EQ-SENS-LOCAL-001], [REF-FORNBERG-1988].

        """
        if not self.point or not (
            len(self.point) == len(self.gradient) == len(self.steps)
        ):
            raise ValueError("point, gradient, and steps must align and be non-empty")
        point = _finite_tuple(self.point, "point")
        gradient = _finite_tuple(self.gradient, "gradient")
        steps = _finite_tuple(self.steps, "steps")
        if any(step <= 0.0 for step in steps):
            raise ValueError("steps must be positive")
        evaluations = require_non_negative_integer(self.evaluations, name="evaluations")
        if evaluations != 2 * len(point):
            raise ValueError("evaluations must equal two per coordinate")
        object.__setattr__(self, "point", point)
        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "evaluations", evaluations)


@dataclass(frozen=True, slots=True)
class SensitivityDecision:
    """Transparent ranking and reduction advice derived from total effects.

    References:
        [REF-SALTELLI-2008, Chapters 1 and 6].

    """

    priority_inputs: tuple[int, ...]
    fix_candidates: tuple[int, ...]
    threshold: float

    @_equation("EQ-SENS-DECISION-001")
    @_source("REF-SALTELLI-2008", where="Chapter 6", relation="background")
    def __post_init__(self) -> None:
        """Validate disjoint decision groups and a non-negative threshold.

        Raises:
            TypeError: If indices or threshold have invalid types.
            ValueError: If groups overlap, repeat indices, or threshold is negative.

        References:
            [EQ-SENS-DECISION-001], [REF-SALTELLI-2008, Chapter 6].

        """
        threshold = require_finite_real(self.threshold, name="threshold")
        if threshold < 0.0:
            raise ValueError("threshold must be non-negative")
        priorities = _index_tuple(self.priority_inputs, "priority_inputs")
        candidates = _index_tuple(self.fix_candidates, "fix_candidates")
        if set(priorities) & set(candidates):
            raise ValueError("priority_inputs and fix_candidates must be disjoint")
        object.__setattr__(self, "priority_inputs", priorities)
        object.__setattr__(self, "fix_candidates", candidates)
        object.__setattr__(self, "threshold", threshold)


@dataclass(frozen=True, slots=True)
class SobolResult:
    """Pick-freeze Sobol indices, ranking, and evaluation cost.

    Monte Carlo estimates may lie slightly outside ``[0,1]`` and are retained
    rather than silently clipped. ``second_order`` is ``None`` when the
    estimator did not compute second-order indices (a matrix of zeros would
    wrongly claim "no interaction").

    ``first_order_standard_errors`` and ``total_effect_standard_errors`` hold
    one delta-method standard error per input (the indices are ratios of two
    means over the ``N`` design rows). They are empty tuples when the
    estimator has no direct ratio form (``"martinez"``, a correlation) or the
    result was built without them. They are first-order errors: a bias of
    order ``1/N`` is not part of them. For an input without any effect the
    pick-freeze rows coincide, the error is zero or nearly so, and an
    estimator with such a bias (``"saltelli2002"``) returns a value of that
    order rather than zero.

    ``sample_size`` is the number of base rows of the design and
    ``evaluations`` the number of forward-model runs actually performed. The
    two differ when an evaluation cache answers some design points: a repeated
    analysis under one cache may report fewer runs than rows, down to zero.

    References:
        [REF-SOBOL-1993], [REF-SALTELLI-2010].

    """

    first_order: tuple[float, ...]
    total_effect: tuple[float, ...]
    second_order: tuple[tuple[float, ...], ...] | None
    output_variance: float
    sample_size: int
    evaluations: int
    first_order_standard_errors: tuple[float, ...] = ()
    total_effect_standard_errors: tuple[float, ...] = ()

    @_equation("EQ-SENS-ANOVA-001")
    @_source("REF-SALTELLI-2010", where=None, relation="background")
    @_source("REF-SOBOL-1993", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate dimensions, finite indices, variance, and work metadata.

        Raises:
            TypeError: If fields have invalid types.
            ValueError: If dimensions, variance, sample size, or work are invalid.

        References:
            [EQ-SENS-ANOVA-001], [REF-SOBOL-1993], [REF-SALTELLI-2010].

        """
        dimension = len(self.first_order)
        if dimension == 0 or len(self.total_effect) != dimension:
            raise ValueError("first and total indices must align and be non-empty")
        first = _finite_tuple(self.first_order, "first_order")
        total = _finite_tuple(self.total_effect, "total_effect")
        second: tuple[tuple[float, ...], ...] | None = None
        if self.second_order is not None:
            if len(self.second_order) != dimension or any(
                len(row) != dimension for row in self.second_order
            ):
                raise ValueError("second_order must be a square matrix")
            second = tuple(
                _finite_tuple(row, f"second_order[{index}]")
                for index, row in enumerate(self.second_order)
            )
        variance = require_finite_real(self.output_variance, name="output_variance")
        if variance <= 0.0:
            raise ValueError("output_variance must be positive")
        sample_size = require_non_negative_integer(self.sample_size, name="sample_size")
        evaluations = require_non_negative_integer(self.evaluations, name="evaluations")
        # Cached design points are not new runs, so ``evaluations`` may be
        # below ``sample_size``; only the design size has a lower bound.
        if sample_size < 2:
            raise ValueError("sample_size must be at least two")
        first_errors = _error_tuple(
            self.first_order_standard_errors, dimension, "first_order_standard_errors"
        )
        total_errors = _error_tuple(
            self.total_effect_standard_errors,
            dimension,
            "total_effect_standard_errors",
        )
        object.__setattr__(self, "first_order_standard_errors", first_errors)
        object.__setattr__(self, "total_effect_standard_errors", total_errors)
        object.__setattr__(self, "first_order", first)
        object.__setattr__(self, "total_effect", total)
        object.__setattr__(self, "second_order", second)
        object.__setattr__(self, "output_variance", variance)
        object.__setattr__(self, "sample_size", sample_size)
        object.__setattr__(self, "evaluations", evaluations)

    @_equation("EQ-SENS-TOTAL-001")
    @_source(
        "REF-SALTELLI-2010",
        where="Section 2, Eq. (4)",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def ranking(self) -> tuple[int, ...]:
        """Return input indices in descending total-effect order.

        References:
            [EQ-SENS-TOTAL-001], [REF-SALTELLI-2010, Section 2, Eq. (4)].

        """
        return tuple(
            sorted(
                range(len(self.total_effect)),
                key=self.total_effect.__getitem__,
                reverse=True,
            )
        )

    @_equation("EQ-SENS-TOTAL-001")
    @_source("REF-SALTELLI-2008", where="Chapter 1", relation="background")
    def negligible_inputs(self, *, threshold: float = 0.01) -> tuple[int, ...]:
        """Return inputs whose estimated total effect does not exceed a threshold.

        References:
            [EQ-SENS-TOTAL-001], [REF-SALTELLI-2008, Chapter 1].

        """
        checked = require_finite_real(threshold, name="threshold")
        if checked < 0.0:
            raise ValueError("threshold must be non-negative")
        return tuple(i for i, value in enumerate(self.total_effect) if value <= checked)

    @_equation("EQ-SENS-DECISION-001")
    @_source("REF-SALTELLI-2008", where="Chapter 6", relation="background")
    def decision(self, *, threshold: float = 0.01) -> SensitivityDecision:
        """Separate measurement priorities from dimension-reduction candidates.

        Inputs above the total-effect threshold are ordered as candidates for
        uncertainty reduction; inputs at or below it are candidates for fixing.
        This is a screening rule, not a claim of causal or economic optimality.

        References:
            [EQ-SENS-DECISION-001], [REF-SALTELLI-2008, Chapter 6].

        """
        checked = require_finite_real(threshold, name="threshold")
        if checked < 0.0:
            raise ValueError("threshold must be non-negative")
        candidates = self.negligible_inputs(threshold=checked)
        candidate_set = set(candidates)
        priorities = tuple(i for i in self.ranking() if i not in candidate_set)
        return SensitivityDecision(priorities, candidates, checked)


@_equation("EQ-SENS-LOCAL-001")
@_source("REF-FORNBERG-1988", where=None, relation="background")
@_scientific_method(
    "uncertis.central_difference_gradient", operation="uq.sensitivity.local_gradient"
)
def central_difference_gradient(
    model: Callable[[tuple[float, ...]], float],
    point: Sequence[object],
    steps: Sequence[object],
) -> LocalSensitivityResult:
    """Estimate a local gradient with coordinatewise central differences.

    Args:
        model: Deterministic scalar model.
        point: Finite evaluation vector.
        steps: Matching finite positive perturbations.

    Returns:
        Gradient and exact count of two model evaluations per coordinate.

    Equation:
        [EQ-SENS-LOCAL-001].

    References:
        [REF-FORNBERG-1988].

    """
    if not callable(model):
        raise TypeError("model must be callable")
    x = tuple(require_finite_real(v, name=f"point[{i}]") for i, v in enumerate(point))
    h = tuple(require_finite_real(v, name=f"steps[{i}]") for i, v in enumerate(steps))
    if not x or len(x) != len(h):
        raise ValueError("point and steps must be non-empty and equally sized")
    if any(value <= 0.0 for value in h):
        raise ValueError("steps must be positive")
    gradient: list[float] = []
    for i, step in enumerate(h):
        plus = list(x)
        minus = list(x)
        plus[i] += step
        minus[i] -= step
        upper = require_finite_real(model(tuple(plus)), name=f"model(plus {i})")
        lower = require_finite_real(model(tuple(minus)), name=f"model(minus {i})")
        gradient.append((upper - lower) / (2.0 * step))
    return LocalSensitivityResult(x, tuple(gradient), h, 2 * len(x))


@_equation("EQ-SENS-ANOVA-001")
@_equation("EQ-SENS-EST-001")
@_equation("EQ-SENS-EST-002")
@_equation("EQ-SENS-EST-003")
@_equation("EQ-SENS-EST-004")
@_equation("EQ-SENS-EST-006")
@_equation("EQ-SENS-FIRST-001")
@_equation("EQ-SENS-SECOND-001")
@_equation("EQ-SENS-TOTAL-001")
@_source("REF-BAUDIN-ETAL-2016", where=None, relation="background")
@_source(
    "REF-JANON-ETAL-2014",
    where="arXiv:1303.6451, Section 1.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source("REF-JANSEN-1999", where=None, relation="background")
@_source("REF-R-SENSITIVITY", where=None, relation="background")
@_source(
    "REF-SALTELLI-2002",
    where="Section 1, Eq. (11)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (hal.science).",
)
@_source(
    "REF-SALTELLI-2010",
    where="Section 3, Eq. (19) and Table 2(b) and (f), p. 262",
    review="equation_read",
    relation="background",
    note=(
        "The default first-order estimator uses the B times mixed-minus-A "
        "product. The total effect uses the squared A-minus-mixed difference. "
        "Other estimators have separate sources."
    ),
)
@_source("REF-SOBOL-1993", where=None, relation="background")
@_source("REF-SOBOL-ETAL-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.estimate_sobol_indices", operation="uq.sensitivity.sobol_indices"
)
def estimate_sobol_indices(
    model: Callable[[tuple[float, ...]], float],
    sample_a: Iterable[Sequence[object]],
    sample_b: Iterable[Sequence[object]],
    *,
    estimator: str = "saltelli2010",
) -> SobolResult:
    """Estimate first-, second-, and total-effect Sobol indices by pick-freeze.

    With ``y_A = f(A)``, ``y_B = f(B)`` and ``y_i = f(A_B^(i))`` (``A`` with
    column ``i`` from ``B``), every estimator uses the same ``N (d + 2)``
    runs plus ``N`` runs per input pair for the second-order indices:

    * ``"saltelli2010"`` (default): ``S_i = mean((y_B - m)(y_i - y_A)) / V``
      with ``m`` and ``V`` the mean and population variance of the pooled
      ``y_A, y_B``; ``S_Ti = mean((y_A - y_i)^2) / (2 V)`` (Jansen).
    * ``"saltelli2002"``: ``S_i = [sum y_B y_i / (N-1) - mean(y_A y_B)] / V_A``,
      ``S_Ti = 1 - [sum y_A y_i / (N-1) - mean(y_A)^2] / V_A``.
    * ``"sobol2007"``: ``S_i = sum y_B (y_i - y_A) / ((N-1) V_A)``,
      ``S_Ti = sum y_A (y_A - y_i) / ((N-1) V_A)``.
    * ``"jansen"``: ``S_i = 1 - sum (y_B - y_i)^2 / ((2N-1) V_A)``,
      ``S_Ti = sum (y_A - y_i)^2 / ((2N-1) V_A)``.
    * ``"martinez"``: ``S_i = corr(y_B, y_i)``, ``S_Ti = 1 - corr(y_A, y_i)``.
    * ``"janon"``: ``S_i = J(y_B, y_i)``, ``S_Ti = 1 - J(y_A, y_i)`` with
      ``J(y, y') = [mean(y y') - c^2] / [mean((y^2 + y'^2) / 2) - c^2]`` and
      ``c = mean((y + y') / 2)``.

    ``V_A`` is the sample variance (denominator ``N - 1``) of ``y_A``, as in
    the R package ``sensitivity``, and is the reported ``output_variance`` of
    the non-default estimators.

    Every output is first scaled by an exact power of two when its largest
    magnitude lies outside ``2**+-200`` (so squares and products stay finite),
    and the ``"saltelli2002"`` and ``"sobol2007"`` sums are formed from outputs
    centred on the mean of the pooled ``y_A, y_B``: their raw sums carry the
    output mean times a zero-mean quantity, which loses all accuracy for a
    large additive offset. The other four estimators already depend only on
    centred differences and are evaluated on the raw outputs for ordinary data.

    ``first_order_standard_errors`` and ``total_effect_standard_errors`` apply
    the delta method to each index written as a ratio of two means over the
    ``N`` rows, ``se = sd(q - R v) / (sqrt(N) mean(v))``, with ``q`` and ``v``
    the per-row numerator and denominator terms. They are available for every
    estimator except ``"martinez"`` (a correlation, no direct ratio of means),
    for which they are empty tuples. They account for sampling noise of the
    design only, treat the rows as independent, and ignore the ``O(1/N)``
    bias of the ratio. Second-order indices apply the estimator's
    first-order formula to the pair hybrid and subtract both main effects.

    Args:
        model: Deterministic scalar model of mutually independent inputs.
        sample_a: Independent base sample matrix.
        sample_b: Equally shaped independent base sample matrix.
        estimator: One of ``"saltelli2010"``, ``"saltelli2002"``,
            ``"sobol2007"``, ``"jansen"``, ``"martinez"``, ``"janon"``.

    Returns:
        Unclipped indices, output variance, sample size, full model-call cost,
        and the delta-method standard errors of the first-order and total
        indices.

    Raises:
        TypeError: If ``model`` is not callable.
        ValueError: If the matrices are invalid, the estimator is unknown, or
            the output variance is zero, or it is not representable as a
            positive finite double.

    Equation:
        [EQ-SENS-ANOVA-001], [EQ-SENS-FIRST-001], [EQ-SENS-SECOND-001],
        [EQ-SENS-TOTAL-001], [EQ-SENS-EST-001], [EQ-SENS-EST-002],
        [EQ-SENS-EST-003], [EQ-SENS-EST-004], [EQ-SENS-EST-006].

    References:
        [REF-SOBOL-1993], [REF-SALTELLI-2010], [REF-SALTELLI-2002, Section 1, Eq. (11)],
        [REF-SOBOL-ETAL-2007], [REF-JANSEN-1999], [REF-BAUDIN-ETAL-2016],
        [REF-JANON-ETAL-2014], [REF-R-SENSITIVITY].

    """
    if not callable(model):
        raise TypeError("model must be callable")
    estimator = check_estimator(estimator)
    a = _matrix(sample_a, "sample_a")
    b = _matrix(sample_b, "sample_b")
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise ValueError("sample matrices must have equal shape")
    if len(a) < 2:
        raise ValueError("at least two rows are required")
    n, dimension = len(a), len(a[0])
    ya = _evaluate_rows(model, a)
    yb = _evaluate_rows(model, b)
    shift = _output_shift(ya, yb)
    if estimator != "saltelli2010":
        return _alternative_sobol(model, a, b, ya, yb, estimator, shift)
    ya = _working_outputs(ya, shift)
    yb = _working_outputs(yb, shift)
    variance = statistics.pvariance(ya + yb)
    # Centre f_B before the Saltelli product: adding a constant c to the
    # model adds c * mean(f_ABi - f_A) to the raw estimator, whose variance
    # grows like c^2; centring removes that dependence on the output mean.
    centres = _centres(ya + yb)
    if variance == 0.0:
        raise ValueError("Sobol indices require positive output variance")
    # The same products as the original generator expressions, formed by C
    # iterators; ``fsum`` sees identical operands in identical order.
    centred_b = _working_outputs(yb, 0, centres)
    # Per-row terms of the variance in the denominator: the pooled variance
    # equals the mean of these N terms, so each index is a ratio of two means.
    denominator = [
        0.5 * (u * u + w * w)
        for u, w in zip(_working_outputs(ya, 0, centres), centred_b, strict=True)
    ]
    first: list[float] = []
    total: list[float] = []
    first_errors: list[float] = []
    total_errors: list[float] = []
    for i in range(dimension):
        values = _working_outputs(_evaluate_rows(model, _hybrid_rows(a, b, i)), shift)
        differences = list(map(sub, values, ya))
        products = list(map(mul, centred_b, differences))
        squares = list(map(pow, map(sub, ya, values), repeat(2)))
        first.append(math.fsum(products) / n / variance)
        total.append(0.5 * math.fsum(squares) / n / variance)
        first_errors.append(_ratio_error(products, denominator, first[-1]))
        total_errors.append(
            _ratio_error([0.5 * v for v in squares], denominator, total[-1])
        )
    second = [[0.0] * dimension for _ in range(dimension)]
    pair_evaluations = 0
    for i in range(dimension):
        for j in range(i + 1, dimension):
            values = _working_outputs(
                _evaluate_rows(model, _pair_rows(a, b, i, j)), shift
            )
            closed = math.fsum(map(mul, centred_b, map(sub, values, ya))) / n / variance
            second[i][j] = second[j][i] = closed - first[i] - first[j]
            pair_evaluations += n
    evaluations = n * (2 + dimension) + pair_evaluations
    return SobolResult(
        tuple(first),
        tuple(total),
        tuple(tuple(row) for row in second),
        _unscaled_variance(variance, shift),
        n,
        evaluations,
        tuple(first_errors),
        tuple(total_errors),
    )


_ORDINARY_EXPONENT = 200
"""Binary exponents of the output peak up to which no rescaling is applied.

Squares and products of outputs below ``2**200`` in size, summed over any
realistic number of rows, neither overflow nor underflow in doubles.
"""

_RECENTRE_RATIO = 2.0**20
"""Offset-to-spread ratio above which the mean is refined by a residual pass."""

_CENTRED_ESTIMATORS = ("saltelli2002", "sobol2007")
"""Estimators whose raw sums are not translation invariant in floating point."""


@_source("REF-SALTELLI-2010", where=None, relation="background")
def _output_shift(ya: Sequence[float], yb: Sequence[float]) -> int:
    """Return the binary exponent that brings extreme outputs to unit size.

    Outputs whose largest magnitude lies within ``2**+-200`` need no change
    (the result is ``0``). Otherwise the exponent ``e`` of the largest
    magnitude is returned, and the outputs are multiplied by the exact power
    of two ``2**-e`` before any square or product is formed.

    References:
        [REF-SALTELLI-2010]. No new equation is introduced.

    """
    peak = max(max(map(abs, ya)), max(map(abs, yb)))
    if peak == 0.0:
        return 0
    exponent = math.frexp(peak)[1]
    return exponent if abs(exponent) > _ORDINARY_EXPONENT else 0


@_source("REF-SALTELLI-2010", where=None, relation="background")
def _centres(values: Sequence[float]) -> tuple[float, ...]:
    """Return the centring constants of the pooled outputs: the mean, then a residual.

    The rounded mean ``c`` of data near a large offset is off by up to half a
    unit in the last place of ``c``, a constant shift of every centred value
    that re-enters the estimators as ``shift * sum(zero-mean term)``. When
    ``|c|`` exceeds ``2**20`` times the largest deviation from ``c`` this shift
    is no longer negligible against the indices, and the (tiny, finely
    resolved) mean of the centred values is returned as a second constant to
    subtract. Otherwise only ``c`` is returned, so that results for data of
    ordinary offset are bit-identical to centring on the mean alone.

    References:
        [REF-SALTELLI-2010]. No new equation is introduced.

    """
    centre = statistics.fmean(values)
    deviations = [v - centre for v in values]
    if abs(centre) <= _RECENTRE_RATIO * max(map(abs, deviations)):
        return (centre,)
    return centre, statistics.fmean(deviations)


@_source("REF-SALTELLI-2010", where=None, relation="background")
def _working_outputs(
    values: Sequence[float], shift: int, centres: tuple[float, ...] = ()
) -> tuple[float, ...]:
    """Return outputs scaled by ``2**-shift`` and then centred in turn.

    With ``shift == 0`` and no centres the input is returned unchanged, so the
    results for ordinary data are bit-identical to the unscaled formulas.

    References:
        [REF-SALTELLI-2010]. No new equation is introduced.

    """
    scaled = (
        tuple(values) if shift == 0 else tuple(math.ldexp(v, -shift) for v in values)
    )
    for centre in centres:
        scaled = tuple(v - centre for v in scaled)
    return scaled


@_source("REF-SALTELLI-2010", where=None, relation="background")
def _unscaled_variance(variance: float, shift: int) -> float:
    """Return the variance of the original outputs from the scaled variance.

    Raises:
        ValueError: If the variance is not a positive finite double.

    References:
        [REF-SALTELLI-2010]. No new equation is introduced.

    """
    if shift == 0:
        return variance
    try:
        value = math.ldexp(variance, 2 * shift)
    except OverflowError:
        value = math.inf
    if not 0.0 < value < math.inf:
        raise ValueError(
            "the output variance is not representable as a positive finite double"
        )
    return value


@_source(
    "REF-JANON-ETAL-2014",
    where="arXiv:1303.6451, Proposition 2.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source("REF-SALTELLI-2010", where=None, relation="background")
def _ratio_error(
    numerator: Sequence[float], denominator: Sequence[float], ratio: float
) -> float:
    """Return the delta-method standard error of a ratio of two row means.

    With per-row terms ``q_r`` and ``v_r`` and ``R = mean(q) / mean(v)``, the
    first-order expansion gives ``se(R) = sd(q - R v) / (sqrt(N) mean(v))``,
    where ``sd`` is the sample standard deviation over the ``N`` rows.

    Args:
        numerator: Row terms of the numerator mean.
        denominator: Row terms of the denominator mean.
        ratio: The reported ratio (or ``1 - index`` for complemented forms).

    Returns:
        The standard error, finite and non-negative.

    References:
        [REF-SALTELLI-2010], [REF-JANON-ETAL-2014, arXiv:1303.6451, Proposition 2.2].

    """
    n = len(numerator)
    influence = [q - ratio * v for q, v in zip(numerator, denominator, strict=True)]
    centre = math.fsum(influence) / n
    spread = math.fsum((u - centre) ** 2 for u in influence) / (n - 1)
    return math.sqrt(spread / n) / abs(math.fsum(denominator) / n)


@_equation("EQ-SENS-EST-001")
@_equation("EQ-SENS-EST-002")
@_equation("EQ-SENS-EST-003")
@_equation("EQ-SENS-EST-006")
@_source("REF-JANON-ETAL-2014", where=None, relation="background")
@_source("REF-JANSEN-1999", where=None, relation="background")
@_source("REF-SALTELLI-2002", where=None, relation="background")
@_source("REF-SOBOL-ETAL-2007", where=None, relation="background")
def _alternative_errors(
    estimator: str,
    ya: Sequence[float],
    yb: Sequence[float],
    yab: Sequence[Sequence[float]],
    first: Sequence[float],
    total: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return delta-method errors of the ratio-form non-default estimators.

    Every estimator except ``"martinez"`` is a ratio of two row means (a pair
    cross-moment over a variance term); the row terms are::

        saltelli2002  first: y_B y_i - y_A y_B       total: 1 - [y_A y_i - 2 m_A y_A]
        sobol2007     first: y_B (y_i - y_A)         total: y_A (y_A - y_i)
        jansen        first: 1 - (y_B - y_i)^2 / 2   total: (y_A - y_i)^2 / 2
        janon         first: a b                     total: 1 - a b

    over ``(y_A - m_A)^2`` for the first three and over ``(a^2 + b^2) / 2``
    for ``"janon"`` (``a, b`` the pair centred on its pooled mean). The
    correlation form of ``"martinez"`` is not a ratio of means and returns
    empty tuples.

    Returns:
        First-order and total-effect errors, one per input, or two empty
        tuples for ``"martinez"``.

    Equation:
        [EQ-SENS-EST-001], [EQ-SENS-EST-002], [EQ-SENS-EST-003],
        [EQ-SENS-EST-006].

    References:
        [REF-SALTELLI-2002], [REF-SOBOL-ETAL-2007], [REF-JANSEN-1999],
        [REF-JANON-ETAL-2014].

    """
    if estimator == "martinez":
        return (), ()
    n = len(ya)
    first_errors: list[float] = []
    total_errors: list[float] = []
    if estimator == "janon":
        for column, f_value, t_value in zip(yab, first, total, strict=True):
            for left, estimate, errors in (
                (yb, f_value, first_errors),
                (ya, 1.0 - t_value, total_errors),
            ):
                pair_centre = 0.5 * (math.fsum(left) / n + math.fsum(column) / n)
                a = [v - pair_centre for v in left]
                c = [v - pair_centre for v in column]
                errors.append(
                    _ratio_error(
                        list(map(mul, a, c)),
                        [0.5 * (x * x + y * y) for x, y in zip(a, c, strict=True)],
                        estimate,
                    )
                )
        return tuple(first_errors), tuple(total_errors)
    mean_a = math.fsum(ya) / n
    denominator = [(v - mean_a) ** 2 for v in ya]
    for column, f_value, t_value in zip(yab, first, total, strict=True):
        if estimator == "saltelli2002":
            q_first = [b * c - a * b for a, b, c in zip(ya, yb, column, strict=True)]
            q_total = [
                a * c - 2.0 * mean_a * a for a, c in zip(ya, column, strict=True)
            ]
            r_first, r_total = f_value, 1.0 - t_value
        elif estimator == "sobol2007":
            q_first = [b * (c - a) for a, b, c in zip(ya, yb, column, strict=True)]
            q_total = [a * (a - c) for a, c in zip(ya, column, strict=True)]
            r_first, r_total = f_value, t_value
        else:
            q_first = [0.5 * (b - c) ** 2 for b, c in zip(yb, column, strict=True)]
            q_total = [0.5 * (a - c) ** 2 for a, c in zip(ya, column, strict=True)]
            r_first, r_total = 1.0 - f_value, t_value
        first_errors.append(_ratio_error(q_first, denominator, r_first))
        total_errors.append(_ratio_error(q_total, denominator, r_total))
    return tuple(first_errors), tuple(total_errors)


@_equation("EQ-SENS-EST-001")
@_equation("EQ-SENS-EST-002")
@_equation("EQ-SENS-EST-003")
@_equation("EQ-SENS-EST-004")
@_equation("EQ-SENS-EST-006")
@_equation("EQ-SENS-SECOND-001")
@_source("REF-BAUDIN-ETAL-2016", where=None, relation="background")
@_source("REF-JANON-ETAL-2014", where=None, relation="background")
@_source("REF-JANSEN-1999", where=None, relation="background")
@_source("REF-R-SENSITIVITY", where=None, relation="background")
@_source(
    "REF-SALTELLI-2002",
    where="Section 1, Eq. (21)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (hal.science).",
)
@_source("REF-SOBOL-ETAL-2007", where=None, relation="background")
def _alternative_sobol(
    model: Callable[[tuple[float, ...]], float],
    a: tuple[tuple[float, ...], ...],
    b: tuple[tuple[float, ...], ...],
    ya: tuple[float, ...],
    yb: tuple[float, ...],
    estimator: str,
    shift: int | None = None,
) -> SobolResult:
    """Score a pick-freeze design with a non-default Sobol estimator.

    The ``"saltelli2002"`` and ``"sobol2007"`` sums contain the output mean
    times a zero-mean quantity, so every output is centred on the mean of the
    pooled ``y_A, y_B`` first; the other estimators are centred internally and
    are centred here only when extreme outputs are rescaled.

    Args:
        model: Deterministic scalar model.
        a: Validated matrix A.
        b: Validated matrix B.
        ya: Outputs on A.
        yb: Outputs on B.
        estimator: Validated name other than ``"saltelli2010"``.
        shift: Binary exponent of the output rescaling (``0`` for none);
            derived from ``ya`` and ``yb`` when omitted.

    Returns:
        First, second-order, and total indices with the sample variance of
        ``ya`` and the full evaluation count, plus delta-method standard
        errors for every estimator but ``"martinez"``.

    Raises:
        ValueError: If the output variance is zero, a pair is constant, or
            rescaled outputs span more orders of magnitude than the sums
            resolve.

    Equation:
        [EQ-SENS-SECOND-001], [EQ-SENS-EST-001], [EQ-SENS-EST-002],
        [EQ-SENS-EST-003], [EQ-SENS-EST-004], [EQ-SENS-EST-006].

    References:
        [REF-R-SENSITIVITY], [REF-SALTELLI-2002, Section 1, Eq. (21)],
        [REF-SOBOL-ETAL-2007], [REF-JANSEN-1999], [REF-BAUDIN-ETAL-2016],
        [REF-JANON-ETAL-2014].

    """
    n, dimension = len(a), len(a[0])
    if shift is None:
        shift = _output_shift(ya, yb)
    centres: tuple[float, ...] = ()
    if shift != 0 or estimator in _CENTRED_ESTIMATORS:
        centres = _centres(_working_outputs(ya, shift) + _working_outputs(yb, shift))
    ya = _working_outputs(ya, shift, centres)
    yb = _working_outputs(yb, shift, centres)
    yab = [
        _working_outputs(_evaluate_rows(model, _hybrid_rows(a, b, i)), shift, centres)
        for i in range(dimension)
    ]
    try:
        first, total, variance = alternative_indices(estimator, ya, yb, yab)
    except ValueError as error:
        if shift == 0:
            raise
        # Scaled to the largest output, the others underflowed: they are not
        # constant, they are below what the sums can resolve.
        raise ValueError(
            "the outputs span more orders of magnitude than double arithmetic "
            f"resolves after scaling to the largest one ({error})"
        ) from error
    first_errors, total_errors = _alternative_errors(
        estimator, ya, yb, yab, first, total
    )
    second = [[0.0] * dimension for _ in range(dimension)]
    for i in range(dimension):
        for j in range(i + 1, dimension):
            values = _working_outputs(
                _evaluate_rows(model, _pair_rows(a, b, i, j)), shift, centres
            )
            closed = closed_index(estimator, ya, yb, values, variance)
            second[i][j] = second[j][i] = closed - first[i] - first[j]
    pairs = dimension * (dimension - 1) // 2
    return SobolResult(
        tuple(first),
        tuple(total),
        tuple(tuple(row) for row in second),
        _unscaled_variance(variance, shift),
        n,
        n * (2 + dimension) + n * pairs,
        first_errors,
        total_errors,
    )


_FLOAT_ONLY = {float}


@_source("REF-SALTELLI-2010", where=None, relation="background")
def _matrix(
    rows: Iterable[Sequence[object]], name: str
) -> tuple[tuple[float, ...], ...]:
    """Validate a non-empty rectangular finite matrix.

    References:
        [REF-SALTELLI-2010]. No sensitivity equation is evaluated.

    """
    isfinite: Callable[[Any], bool] = math.isfinite
    built: list[tuple[float, ...]] = []
    for i, row in enumerate(rows):
        if (
            type(row) in (tuple, list)
            and set(map(type, row)) <= _FLOAT_ONLY
            and all(map(isfinite, row))
        ):
            # fast path: exact finite floats only
            built.append(tuple(cast("Sequence[float]", row)))
        else:
            built.append(
                tuple(
                    require_finite_real(v, name=f"{name}[{i}][{j}]")
                    for j, v in enumerate(row)
                )
            )
    result = tuple(built)
    if not result or not result[0] or any(len(row) != len(result[0]) for row in result):
        raise ValueError(f"{name} must be a non-empty rectangular matrix")
    return result


@_source("REF-SALTELLI-2010", where=None, relation="background")
def _evaluate(
    model: Callable[[tuple[float, ...]], float], row: tuple[float, ...]
) -> float:
    """Evaluate one finite scalar model response.

    References:
        [REF-SALTELLI-2010]. No new equation is introduced.

    """
    return require_finite_real(model(row), name="model output")


@_source(
    "REF-SALTELLI-2010",
    where="Section 3, Table 2(b), p. 262",
    review="locator_checked",
    relation="background",
)
def _hybrid_rows(
    a: tuple[tuple[float, ...], ...], b: tuple[tuple[float, ...], ...], i: int
) -> Iterator[tuple[float, ...]]:
    """Yield the rows of ``A`` with column ``i`` taken from ``B``.

    References:
        [REF-SALTELLI-2010]. No new equation is introduced.

    """
    for a_row, b_row in zip(a, b, strict=True):
        yield a_row[:i] + (b_row[i],) + a_row[i + 1 :]


@_source(
    "REF-SALTELLI-2010",
    where="Section 3, Fig. 1 and Eq. (20), p. 262",
    review="locator_checked",
    relation="background",
)
def _pair_rows(
    a: tuple[tuple[float, ...], ...],
    b: tuple[tuple[float, ...], ...],
    i: int,
    j: int,
) -> Iterator[tuple[float, ...]]:
    """Yield the rows of ``A`` with columns ``i < j`` taken from ``B``.

    References:
        [REF-SALTELLI-2010]. No new equation is introduced.

    """
    for a_row, b_row in zip(a, b, strict=True):
        row = list(a_row)
        row[i] = b_row[i]
        row[j] = b_row[j]
        yield tuple(row)


@_source("REF-SALTELLI-2010", where=None, relation="background")
def _evaluate_rows(
    model: Callable[[tuple[float, ...]], float], rows: Iterable[tuple[float, ...]]
) -> tuple[float, ...]:
    """Evaluate the model on every row in order and validate each response.

    The common case, a finite built-in ``float``, is accepted inline; any other
    response goes through :func:`require_finite_real` so errors are unchanged.

    References:
        [REF-SALTELLI-2010]. No new equation is introduced.

    """
    result: list[float] = []
    append = result.append
    isfinite = math.isfinite
    for row in rows:
        value = model(row)
        if type(value) is float and isfinite(value):
            append(value)
        else:
            append(require_finite_real(value, name="model output"))
    return tuple(result)


@_source("REF-SALTELLI-2010", where=None, relation="background")
def _error_tuple(
    values: Iterable[object], dimension: int, name: str
) -> tuple[float, ...]:
    """Return validated standard errors: empty, or one finite value >= 0 per input.

    References:
        [REF-SALTELLI-2010]. No sensitivity equation is evaluated.

    """
    checked = _finite_tuple(values, name)
    if checked and len(checked) != dimension:
        raise ValueError(f"{name} must be empty or have one value per input")
    if any(value < 0.0 for value in checked):
        raise ValueError(f"{name} must be non-negative")
    return checked


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.isfinite",
    review="locator_checked",
    relation="background",
)
def _finite_tuple(values: Iterable[object], name: str) -> tuple[float, ...]:
    """Return a validated tuple of finite real values.

    References:
        [REF-PYTHON-MATH]. No sensitivity equation is evaluated.

    """
    return tuple(
        require_finite_real(value, name=f"{name}[{index}]")
        for index, value in enumerate(values)
    )


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _index_tuple(values: Iterable[object], name: str) -> tuple[int, ...]:
    """Return distinct non-negative integer indices in declared order.

    References:
        [REF-PYTHON-DATAMODEL]. No sensitivity equation is evaluated.

    """
    result = tuple(
        require_non_negative_integer(value, name=f"{name}[{index}]")
        for index, value in enumerate(values)
    )
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not repeat indices")
    return result
