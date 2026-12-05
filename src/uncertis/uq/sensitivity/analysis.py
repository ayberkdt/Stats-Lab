"""Local and variance-based global sensitivity analysis."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import repeat
from operator import mul, sub
from typing import Any, cast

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
        object.__setattr__(self, "first_order", first)
        object.__setattr__(self, "total_effect", total)
        object.__setattr__(self, "second_order", second)
        object.__setattr__(self, "output_variance", variance)
        object.__setattr__(self, "sample_size", sample_size)
        object.__setattr__(self, "evaluations", evaluations)

    def ranking(self) -> tuple[int, ...]:
        """Return input indices in descending total-effect order.

        References:
            [EQ-SENS-TOTAL-001], [REF-SALTELLI-2010].

        """
        return tuple(
            sorted(
                range(len(self.total_effect)),
                key=self.total_effect.__getitem__,
                reverse=True,
            )
        )

    def negligible_inputs(self, *, threshold: float = 0.01) -> tuple[int, ...]:
        """Return inputs whose estimated total effect does not exceed a threshold.

        References:
            [EQ-SENS-TOTAL-001], [REF-SALTELLI-2008, Chapter 1].

        """
        checked = require_finite_real(threshold, name="threshold")
        if checked < 0.0:
            raise ValueError("threshold must be non-negative")
        return tuple(i for i, value in enumerate(self.total_effect) if value <= checked)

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
    the non-default estimators. Second-order indices apply the estimator's
    first-order formula to the pair hybrid and subtract both main effects.

    Args:
        model: Deterministic scalar model of mutually independent inputs.
        sample_a: Independent base sample matrix.
        sample_b: Equally shaped independent base sample matrix.
        estimator: One of ``"saltelli2010"``, ``"saltelli2002"``,
            ``"sobol2007"``, ``"jansen"``, ``"martinez"``, ``"janon"``.

    Returns:
        Unclipped indices, output variance, sample size, and full model-call cost.

    Raises:
        TypeError: If ``model`` is not callable.
        ValueError: If the matrices are invalid, the estimator is unknown, or
            the output variance is zero.

    Equation:
        [EQ-SENS-ANOVA-001], [EQ-SENS-FIRST-001], [EQ-SENS-SECOND-001],
        [EQ-SENS-TOTAL-001], [EQ-SENS-EST-001], [EQ-SENS-EST-002],
        [EQ-SENS-EST-003], [EQ-SENS-EST-004], [EQ-SENS-EST-006].

    References:
        [REF-SOBOL-1993], [REF-SALTELLI-2010], [REF-SALTELLI-2002],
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
    if estimator != "saltelli2010":
        return _alternative_sobol(model, a, b, ya, yb, estimator)
    variance = statistics.pvariance(ya + yb)
    # Centre f_B before the Saltelli product: adding a constant c to the
    # model adds c * mean(f_ABi - f_A) to the raw estimator, whose variance
    # grows like c^2; centring removes that dependence on the output mean.
    centre = statistics.fmean(ya + yb)
    if variance == 0.0:
        raise ValueError("Sobol indices require positive output variance")
    # The same products as the original generator expressions, formed by C
    # iterators; ``fsum`` sees identical operands in identical order.
    centred_b = [v - centre for v in yb]
    first: list[float] = []
    total: list[float] = []
    for i in range(dimension):
        values = _evaluate_rows(model, _hybrid_rows(a, b, i))
        differences = list(map(sub, values, ya))
        first.append(math.fsum(map(mul, centred_b, differences)) / n / variance)
        total.append(
            0.5 * math.fsum(map(pow, map(sub, ya, values), repeat(2))) / n / variance
        )
    second = [[0.0] * dimension for _ in range(dimension)]
    pair_evaluations = 0
    for i in range(dimension):
        for j in range(i + 1, dimension):
            values = _evaluate_rows(model, _pair_rows(a, b, i, j))
            closed = math.fsum(map(mul, centred_b, map(sub, values, ya))) / n / variance
            second[i][j] = second[j][i] = closed - first[i] - first[j]
            pair_evaluations += n
    evaluations = n * (2 + dimension) + pair_evaluations
    return SobolResult(
        tuple(first),
        tuple(total),
        tuple(tuple(row) for row in second),
        variance,
        n,
        evaluations,
    )


def _alternative_sobol(
    model: Callable[[tuple[float, ...]], float],
    a: tuple[tuple[float, ...], ...],
    b: tuple[tuple[float, ...], ...],
    ya: tuple[float, ...],
    yb: tuple[float, ...],
    estimator: str,
) -> SobolResult:
    """Score a pick-freeze design with a non-default Sobol estimator.

    Args:
        model: Deterministic scalar model.
        a: Validated matrix A.
        b: Validated matrix B.
        ya: Outputs on A.
        yb: Outputs on B.
        estimator: Validated name other than ``"saltelli2010"``.

    Returns:
        First, second-order, and total indices with the sample variance of
        ``ya`` and the full evaluation count.

    Raises:
        ValueError: If the output variance is zero or a pair is constant.

    Equation:
        [EQ-SENS-SECOND-001], [EQ-SENS-EST-001], [EQ-SENS-EST-002],
        [EQ-SENS-EST-003], [EQ-SENS-EST-004], [EQ-SENS-EST-006].

    References:
        [REF-R-SENSITIVITY], [REF-SALTELLI-2002], [REF-SOBOL-ETAL-2007],
        [REF-JANSEN-1999], [REF-BAUDIN-ETAL-2016], [REF-JANON-ETAL-2014].

    """
    n, dimension = len(a), len(a[0])
    yab = [_evaluate_rows(model, _hybrid_rows(a, b, i)) for i in range(dimension)]
    first, total, variance = alternative_indices(estimator, ya, yb, yab)
    second = [[0.0] * dimension for _ in range(dimension)]
    for i in range(dimension):
        for j in range(i + 1, dimension):
            values = _evaluate_rows(model, _pair_rows(a, b, i, j))
            closed = closed_index(estimator, ya, yb, values, variance)
            second[i][j] = second[j][i] = closed - first[i] - first[j]
    pairs = dimension * (dimension - 1) // 2
    return SobolResult(
        tuple(first),
        tuple(total),
        tuple(tuple(row) for row in second),
        variance,
        n,
        n * (2 + dimension) + n * pairs,
    )


_FLOAT_ONLY = {float}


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


def _evaluate(
    model: Callable[[tuple[float, ...]], float], row: tuple[float, ...]
) -> float:
    """Evaluate one finite scalar model response.

    References:
        [REF-SALTELLI-2010]. No new equation is introduced.

    """
    return require_finite_real(model(row), name="model output")


def _hybrid_rows(
    a: tuple[tuple[float, ...], ...], b: tuple[tuple[float, ...], ...], i: int
) -> Iterator[tuple[float, ...]]:
    """Yield the rows of ``A`` with column ``i`` taken from ``B``.

    References:
        [REF-SALTELLI-2010]. No new equation is introduced.

    """
    for a_row, b_row in zip(a, b, strict=True):
        yield a_row[:i] + (b_row[i],) + a_row[i + 1 :]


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


def _finite_tuple(values: Iterable[object], name: str) -> tuple[float, ...]:
    """Return a validated tuple of finite real values.

    References:
        [REF-PYTHON-MATH]. No sensitivity equation is evaluated.

    """
    return tuple(
        require_finite_real(value, name=f"{name}[{index}]")
        for index, value in enumerate(values)
    )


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
