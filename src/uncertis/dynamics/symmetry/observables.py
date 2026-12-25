"""Exact finite models of nonlinear systems on closed sets of observables.

The operator of Koopman is linear, but it acts on infinitely many functions. For some
nonlinear systems a *finite* set of functions is closed: the rate of change of each is a
combination of the others. Then ``v(x)' = A v(x)`` holds without any error, and the
nonlinear system is solved by one exponential of a matrix ([EQ-SYM-OBS-001]). Whether
such a set exists among the polynomials of a degree is decided here in fractions: the
largest closed set is found, or it is proved that only the constants are closed.

With noise the same model gives mean values, and with squares in the set covariances,
exactly and without samples ([EQ-SYM-OBS-002]). Eigenvectors of ``A`` are eigenfunctions
of the operator of Koopman ([EQ-SYM-OBS-003]).

Main entry points:
    ``closed_observables``: the largest closed set of polynomials of a degree.
    ``ClosedObservables.solution``: observables at a later time, with a bound.
    ``ClosedObservables.eigenfunctions``: exact eigenfunctions.
    ``ClosedObservables.stationary_mean``: long-time mean values.
    ``normal_start``, ``independent_start``: moments of a random start.

Assumptions:
    With noise, the solution exists for all times and the mean values of the observables
    are finite. This holds if ``f`` grows at most linearly and ``s s'`` at most
    quadratically; :attr:`ClosedObservables.moments_exist` says whether that was seen.

Common pitfalls:
    - The set can be closed without containing the states themselves. Ask with
      ``observable in closed``.
    - With additional variables the set is the largest one among polynomials in all
      variables, with the relations between them that the system lists.
    - Systems whose set is closed are special. For others use
      :func:`~uncertis.dynamics.operators.koopman_operator`, which reports residuals.

References:
    [EQ-SYM-OBS-001], [EQ-SYM-OBS-002], [EQ-SYM-OBS-003], [REF-KOOPMAN-1931],
    [REF-MEZIC-2005].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.dynamics.symmetry._exponential import exact_action
from uncertis.dynamics.symmetry._polynomials import combined
from uncertis.dynamics.symmetry.systems import PolynomialSystem
from uncertis.numerics.linalg import eigen_nonsymmetric
from uncertis.numerics.linalg._subspaces import (
    Echelon,
    Sparse,
    fraction_of,
    null_space,
    solved,
)
from uncertis.numerics.optimize.polynomial import Polynomial, monomials
from uncertis.numerics.verified import Interval

__all__ = [
    "ClosedObservables",
    "Eigenfunction",
    "ExactValue",
    "closed_observables",
    "independent_start",
    "normal_start",
]

Index = tuple[int, ...]
Moments = Callable[[Index], Any]

#: Largest number of monomials of one search.
_LARGEST = 4000

_ZERO = Fraction(0)

#: Functions with bounded values.
_BOUNDED = ("sin", "cos", "tanh", "atan", "asin", "acos", "atan2")


@dataclass(frozen=True, slots=True)
class ExactValue:
    """An observable at a later time.

    Attributes:
        value: The value, or the mean value with noise or a random start.
        error: Bound of the distance to the exact value, with all rounding errors.

    References:
        [EQ-SYM-OBS-001].

    """

    value: float
    error: float


@dataclass(frozen=True)
class Eigenfunction:
    """A function that is multiplied by ``exp(rate t)`` along every solution.

    Attributes:
        rate: The eigenvalue of the generator; a fraction if it is rational.
        exact: Whether rate and coefficients are exact.
        observables: The closed set.
        coefficients: Weights of its observables.
        polynomial: The function itself if it is exact.

    References:
        [EQ-SYM-OBS-003], [REF-KOOPMAN-1931].

    """

    rate: complex | Fraction
    exact: bool
    observables: tuple[Polynomial, ...] = field(repr=False)
    coefficients: tuple[complex | Fraction, ...]
    polynomial: Polynomial | None

    @_equation("EQ-SYM-OBS-003")
    def __call__(self, point: Sequence[Any]) -> Any:
        """Return the value at given values of all variables.

        References:
            [EQ-SYM-OBS-003]. The weighted sum.

        """
        if self.polynomial is not None:
            return self.polynomial(point)
        return sum(
            c * p(point)
            for c, p in zip(self.coefficients, self.observables, strict=True)
        )


@dataclass(frozen=True, eq=False)
class ClosedObservables:
    """A finite set of functions that a system maps into itself.

    Attributes:
        system: The system.
        degree: Largest degree of the polynomials that were searched.
        basis: The functions ``v``; the constant is the last one.
        matrix: The matrix ``A`` of ``v' = A v`` in fractions.
        moments_exist: Whether the growth of the coefficients proves that all mean
            values are finite. ``True`` without noise.

    References:
        [EQ-SYM-OBS-001].

    """

    system: PolynomialSystem = field(repr=False)
    degree: int
    basis: tuple[Polynomial, ...]
    matrix: tuple[tuple[Fraction, ...], ...] = field(repr=False)
    moments_exist: bool
    _places: Mapping[Index, int] = field(repr=False)
    _span: Echelon = field(repr=False)

    @_equation("EQ-SYM-OBS-001")
    def __len__(self) -> int:
        """Return the number of functions, with the constant.

        References:
            [EQ-SYM-OBS-001]. No equation is evaluated.

        """
        return len(self.basis)

    @_equation("EQ-SYM-OBS-001")
    def __contains__(self, observable: Any) -> bool:
        """Say whether an observable is a combination of the functions.

        References:
            [EQ-SYM-OBS-001]. Decided with fractions.

        """
        return self._weights(self.system.polynomial(observable)) is not None

    @property
    @_equation("EQ-SYM-OBS-001")
    def linearizes(self) -> bool:
        """Say whether all states belong to the set.

        If so, the nonlinear system is part of a linear one.

        References:
            [EQ-SYM-OBS-001]. Decided with fractions.

        """
        size = self.system.dimension
        return all(
            self._weights(self.system.ideal.normal(Polynomial.variable(size, i)))
            is not None
            for i in range(self.system.states)
        )

    @_equation("EQ-SYM-OBS-001")
    def written(self) -> tuple[str, ...]:
        """Return the functions as text.

        References:
            [EQ-SYM-OBS-001]. No equation is evaluated.

        """
        return tuple(self.system.written(p) for p in self.basis)

    @_equation("EQ-SYM-OBS-001")
    def _weights(self, value: Polynomial) -> tuple[Fraction, ...] | None:
        """Return the coordinates of a polynomial, or ``None`` outside of the set.

        References:
            [EQ-SYM-OBS-001]. Entries at the pivots of the echelon form.

        """
        row: Sparse = {}
        for index, number in value.coefficients.items():
            place = self._places.get(index)
            if place is None:
                return None
            row[place] = number
        return self._span.coordinates(row)

    @_equation("EQ-SYM-OBS-001")
    def coordinates(self, observable: Any) -> tuple[Fraction, ...]:
        """Return the weights of the functions in an observable.

        Raises:
            ValueError: If the observable does not belong to the set.

        References:
            [EQ-SYM-OBS-001]. Solved with fractions.

        """
        value = self.system.polynomial(observable)
        weights = self._weights(value)
        if weights is None:
            raise ValueError(
                f"{self.system.written(value)} is not in the closed set of degree "
                f"{self.degree}"
            )
        return weights

    @_equation("EQ-SYM-OBS-001")
    @_equation("EQ-SYM-OBS-002")
    def solution(
        self,
        observables: Sequence[Any],
        start: Sequence[float | Fraction] | Moments,
        time: float | Fraction,
    ) -> tuple[ExactValue, ...]:
        """Return observables at a later time, or their mean values.

        Args:
            observables: Functions of the states, or polynomials of all variables.
            start: The state at time zero, or for a random start a function that returns
                the mean value of a product of powers of all variables for a tuple of
                exponents. It may return an
                :class:`~uncertis.numerics.verified.Interval` if the mean value is known
                with an error.
            time: The time. It may be negative for systems without noise.

        Raises:
            ValueError: If an observable does not belong to the set or the time does not
                fit.
            ArithmeticError: If the time is too long for a set with many functions.

        References:
            [EQ-SYM-OBS-001], [EQ-SYM-OBS-002]. ``c . exp(t A) v(0)`` with fractions.

        """
        rows = [self.coordinates(item) for item in observables]
        return tuple(_rounded(v, e) for v, e in self._solved(rows, start, time))

    @_equation("EQ-SYM-OBS-001")
    def _solved(
        self,
        rows: Sequence[Sequence[Fraction]],
        start: Sequence[float | Fraction] | Moments,
        time: float | Fraction,
    ) -> list[tuple[Fraction, Fraction]]:
        """Return combinations of the functions at a time and bounds of the errors.

        References:
            [EQ-SYM-OBS-001]. The exponential acts on the weights, so that errors of the
            start enter with their true weight.

        """
        t = fraction_of(time, "time")
        if t < 0 and self.system.spread:
            raise ValueError("time must not be negative for a system with noise")
        size = len(self.basis)
        turned: list[Sparse] = [{} for _ in range(size)]
        for i, row in enumerate(self.matrix):
            for j, a in enumerate(row):
                if a and t:
                    turned[j][i] = a * t
        moved, slip = exact_action(turned, rows)
        values = self._at_start(start)
        most = sum((abs(v) + r for v, r in values), Fraction(0))
        return [
            (
                sum((w * v for w, (v, _) in zip(row, values, strict=True)), _ZERO),
                sum((abs(w) * r for w, (_, r) in zip(row, values, strict=True)), _ZERO)
                + slip * most,
            )
            for row in moved
        ]

    @_equation("EQ-SYM-OBS-001")
    def _at_start(
        self, start: Sequence[float | Fraction] | Moments
    ) -> list[tuple[Fraction, Fraction]]:
        """Return the functions at time zero and bounds of their errors.

        References:
            [EQ-SYM-OBS-001]. Without additional variables the values are exact; these
            are enclosed with interval arithmetic.

        """
        if callable(start):
            found = []
            for p in self.basis:
                middle = radius = _ZERO
                for index, number in p.coefficients.items():
                    value, error = _with_radius(start(index))
                    middle += number * value
                    radius += abs(number) * error
                found.append((middle, radius))
            return found
        if len(start) != self.system.states:
            raise ValueError(f"the state must have {self.system.states} entries")
        exact = [fraction_of(v, "start") for v in start]
        if not self.system.definitions:
            return [(Fraction(p(exact)), _ZERO) for p in self.basis]
        box = self.system.extended([Interval(v) for v in exact])
        return [_with_radius(p(box)) for p in self.basis]

    @_equation("EQ-SYM-OBS-002")
    def covariance(
        self,
        observables: Sequence[Any],
        start: Sequence[float | Fraction] | Moments,
        time: float | Fraction,
    ) -> tuple[tuple[ExactValue, ...], ...]:
        """Return the covariance matrix of observables at a later time.

        Raises:
            ValueError: If a product of two observables does not belong to the set.

        References:
            [EQ-SYM-OBS-002]. ``E[p q] - E[p] E[q]`` before any rounding.

        """
        items = [self.system.polynomial(p) for p in observables]
        count = len(items)
        products = [
            self.system.ideal.normal(items[i] * items[j])
            for i in range(count)
            for j in range(i, count)
        ]
        rows = [self.coordinates(p) for p in (*items, *products)]
        values = self._solved(rows, start, time)
        means, second = values[:count], iter(values[count:])
        table: list[list[ExactValue]] = [[] for _ in range(count)]
        for i in range(count):
            for j in range(count):
                if j < i:
                    table[i].append(table[j][i])
                    continue
                (joint, slip), (a, da), (b, db) = next(second), means[i], means[j]
                error = slip + abs(a) * db + abs(b) * da + da * db
                table[i].append(_rounded(joint - a * b, error))
        return tuple(tuple(row) for row in table)

    @_equation("EQ-SYM-OBS-002")
    def stationary_mean(self, observable: Any) -> Fraction | None:
        """Return the mean value of an observable under the stationary law.

        The mean value of ``A v`` is zero for a stationary law with finite moments. The
        result is ``None`` if these equations do not determine the observable.

        Raises:
            ValueError: If the observable does not belong to the set.

        References:
            [EQ-SYM-OBS-002]. ``A m = 0`` with the constant equal to one.

        """
        weights = self.coordinates(observable)
        size = len(self.basis)
        last = size - 1
        rows = [
            (
                {j: a for j, a in enumerate(row[:last]) if a},
                -row[last],
            )
            for row in self.matrix
        ]
        found = solved(rows, last)
        if found is None:
            return None
        homogeneous = null_space([row for row, _ in rows], last)
        for vector in homogeneous:
            if sum(w * v for w, v in zip(weights[:last], vector, strict=True)):
                return None
        known = sum((w * v for w, v in zip(weights[:last], found, strict=True)), 0)
        return Fraction(known + weights[last])

    @_equation("EQ-SYM-OBS-003")
    @_source("REF-KOOPMAN-1931", where=None, relation="background")
    @_source("REF-MEZIC-2005", where=None, relation="background")
    def eigenfunctions(self) -> tuple[Eigenfunction, ...]:
        """Return eigenfunctions, the exact ones first.

        Rational eigenvalues and their functions are confirmed with fractions. The
        others are eigenvectors in floats of the exact matrix.

        References:
            [EQ-SYM-OBS-003], [REF-KOOPMAN-1931], [REF-MEZIC-2005].

        """
        size = len(self.basis)
        flipped = [[float(self.matrix[i][j]) for i in range(size)] for j in range(size)]
        values, vectors = eigen_nonsymmetric(flipped)
        exact: list[Eigenfunction] = []
        others: list[Eigenfunction] = []
        seen: set[Fraction] = set()
        for value, vector in zip(values, vectors, strict=True):
            number = complex(value)
            guess = Fraction(number.real).limit_denominator(10_000)
            near = abs(number - float(guess)) <= 1e-6 * max(1.0, abs(number))
            if near and guess not in seen:
                found = null_space(
                    [
                        {
                            i: self.matrix[i][j] - (guess if i == j else 0)
                            for i in range(size)
                            if self.matrix[i][j] or i == j
                        }
                        for j in range(size)
                    ],
                    size,
                )
                if found:
                    seen.add(guess)
                    exact.extend(
                        Eigenfunction(
                            guess,
                            True,
                            self.basis,
                            row,
                            combined(row, self.basis, self.system.dimension),
                        )
                        for row in found
                    )
            if near and guess in seen:
                continue
            largest = max(vector, key=abs)
            others.append(
                Eigenfunction(
                    number,
                    False,
                    self.basis,
                    tuple(complex(v) / complex(largest) for v in vector),
                    None,
                )
            )
        return (*exact, *others)


@_equation("EQ-SYM-OBS-001")
def _with_radius(value: Any) -> tuple[Fraction, Fraction]:
    """Return a number or an interval as its middle and half its width.

    References:
        [EQ-SYM-OBS-001]. No other equation is evaluated.

    """
    if isinstance(value, Interval):
        low, high = Fraction(value.lo), Fraction(value.hi)
        return (low + high) / 2, (high - low) / 2
    return Fraction(value), _ZERO


@_equation("EQ-SYM-OBS-001")
def _rounded(value: Fraction, error: Fraction) -> ExactValue:
    """Return a value as a float with a bound that includes its rounding.

    References:
        [EQ-SYM-OBS-001]. The difference is computed with fractions and rounded up.

    """
    near = float(value)
    whole = abs(Fraction(near) - value) + error
    bound = float(whole)
    while Fraction(bound) < whole:
        bound = math.nextafter(bound, math.inf)
    return ExactValue(near, bound)


@_equation("EQ-SYM-OBS-001")
@_source("REF-KOOPMAN-1931", where=None, relation="background")
def closed_observables(system: PolynomialSystem, degree: int) -> ClosedObservables:
    """Return the largest set of polynomials of a degree that a system maps into itself.

    The search starts with all polynomials up to the degree and removes, step by step,
    those whose rate of change leaves the set. What remains is the largest closed set.
    All steps are done with fractions, so the answer is a fact and not a fit.

    Args:
        system: The system.
        degree: Largest degree in all variables.

    Raises:
        ValueError: If there are more than 4,000 monomials.

    References:
        [EQ-SYM-OBS-001], [REF-KOOPMAN-1931].

    """
    integer_at_least(degree, "degree")
    chosen, images = generator_table(system, degree)
    places = {index: i for i, index in enumerate(chosen)}
    columns = dict(places)
    table: list[Sparse] = []
    for image in images:
        row: Sparse = {}
        for index, value in image.coefficients.items():
            row[columns.setdefault(index, len(columns))] = value
        table.append(row)

    size = len(chosen)
    span = Echelon(size)
    for i in range(size):
        span.add({i: Fraction(1)})
    while True:
        pivots = sorted(span.rows)
        moved = [_moved(span.rows[p], table) for p in pivots]
        conditions: dict[int, Sparse] = {}
        for i, row in enumerate(moved):
            for column, value in span.reduced(row).items():
                conditions.setdefault(column, {})[i] = value
        kept = null_space(conditions.values(), len(pivots))
        if len(kept) == len(pivots):
            break
        smaller = Echelon(size)
        for weights in kept:
            total: Sparse = {}
            for weight, p in zip(weights, pivots, strict=True):
                if weight:
                    for column, value in span.rows[p].items():
                        total[column] = total.get(column, Fraction(0)) + weight * value
            smaller.add({k: v for k, v in total.items() if v})
        span = smaller
    basis = tuple(
        Polynomial(
            system.dimension, {chosen[column]: v for column, v in span.rows[p].items()}
        )
        for p in pivots
    )
    matrix = []
    for row in moved:
        weights_ = span.coordinates(row)
        assert weights_ is not None
        matrix.append(weights_)
    return ClosedObservables(
        system, degree, basis, tuple(matrix), _tame(system), places, span
    )


@_equation("EQ-SYM-GEN-001")
def generator_table(
    system: PolynomialSystem, degree: int
) -> tuple[list[Index], list[Polynomial]]:
    """Return the independent monomials up to a degree and their rates of change.

    Raises:
        ValueError: If there are too many monomials.

    References:
        [EQ-SYM-GEN-001]. The generator is applied to every monomial.

    """
    count = math.comb(system.dimension + degree, degree)
    if count > _LARGEST:
        raise ValueError(
            f"{count} monomials of degree {degree} in {system.dimension} variables are "
            f"more than {_LARGEST}"
        )
    chosen = [
        index
        for index in monomials(system.dimension, degree)
        if system.ideal.standard(index)
    ]
    chosen.sort(key=_falling)
    images = [
        system.generator(Polynomial(system.dimension, {index: 1})) for index in chosen
    ]
    return chosen, images


@_source("REF-PARRILO-2003", where=None, relation="background")
def _falling(index: Index) -> tuple[int, Index]:
    """Return a key that puts high degrees first and the constant last.

    References:
        [REF-PARRILO-2003]. No numbered equation is evaluated.

    """
    return -sum(index), tuple(-k for k in index)


@_equation("EQ-SYM-OBS-001")
def _moved(row: Sparse, table: Sequence[Sparse]) -> Sparse:
    """Return the rate of change of a combination of monomials.

    References:
        [EQ-SYM-OBS-001]. The generator is linear.

    """
    total: Sparse = {}
    for place, weight in row.items():
        for column, value in table[place].items():
            new = total.get(column, Fraction(0)) + weight * value
            if new:
                total[column] = new
            else:
                total.pop(column, None)
    return total


@_equation("EQ-SYM-OBS-002")
def _tame(system: PolynomialSystem) -> bool:
    """Say whether the growth of the coefficients keeps all mean values finite.

    References:
        [EQ-SYM-OBS-002]. Linear growth of ``f`` and quadratic growth of ``s s'``.

    """
    if not system.spread:
        return True
    if any(d.kind not in _BOUNDED for d in system.definitions):
        return False
    count = system.states

    @_equation("EQ-SYM-OBS-002")
    def growth(value: Polynomial) -> int:
        """Return the degree in the states; the other variables are bounded.

        References:
            [EQ-SYM-OBS-002]. No equation is evaluated.

        """
        return max((sum(index[:count]) for index in value.coefficients), default=0)

    return all(growth(p) <= 1 for p in system.rates[:count]) and all(
        growth(p) <= 2 for row in system.spread[:count] for p in row[:count]
    )


@_equation("EQ-SYM-OBS-002")
@_source("REF-ISSERLIS-1918", where=None, relation="background")
def normal_start(
    mean: Sequence[float | Fraction], covariance: Sequence[Sequence[float | Fraction]]
) -> Moments:
    """Return the moments of a normal law as a random start.

    The numbers are used with their exact binary values, and the moments are fractions.

    Args:
        mean: Mean value of the state.
        covariance: Its symmetric covariance matrix.

    Raises:
        ValueError: If the shapes do not fit or the matrix is not symmetric.

    References:
        [EQ-SYM-OBS-002], [REF-ISSERLIS-1918].
        ``E x_i g = m_i E g + sum_j P_ij E d_j g``.

    """
    center = [fraction_of(v, "mean") for v in mean]
    table = [[fraction_of(v, "covariance") for v in row] for row in covariance]
    size = len(center)
    if len(table) != size or any(len(row) != size for row in table):
        raise ValueError("the covariance must have one row and column per state")
    if any(table[i][j] != table[j][i] for i in range(size) for j in range(i)):
        raise ValueError("the covariance must be symmetric")
    if any(table[i][i] < 0 for i in range(size)):
        raise ValueError("variances must not be negative")
    known: dict[Index, Fraction] = {(0,) * size: Fraction(1)}

    @_equation("EQ-SYM-OBS-002")
    def moment(index: Index) -> Fraction:
        """Return the mean value of a product of powers of the states.

        References:
            [EQ-SYM-OBS-002]. One power is removed at a time.

        """
        if len(index) != size:
            raise ValueError(
                "a normal start gives moments of the states only; the system has "
                "additional variables"
            )
        if index not in known:
            i = next(k for k, power in enumerate(index) if power)
            less = tuple(p - (k == i) for k, p in enumerate(index))
            total = center[i] * moment(less)
            for j, power in enumerate(less):
                if power and table[i][j]:
                    lower = tuple(p - (k == j) for k, p in enumerate(less))
                    total += table[i][j] * power * moment(lower)
            known[index] = total
        return known[index]

    return moment


@_equation("EQ-SYM-OBS-002")
def independent_start(moments: Sequence[Callable[[int], Any]]) -> Moments:
    """Return the moments of independent states as a random start.

    Args:
        moments: For every state a function that returns the mean value of its power for
            a whole exponent.

    References:
        [EQ-SYM-OBS-002]. Mean values of products of independent numbers.

    """
    single = tuple(moments)

    @_equation("EQ-SYM-OBS-002")
    def moment(index: Index) -> Any:
        """Return the product of the moments of all states.

        References:
            [EQ-SYM-OBS-002]. No other equation is evaluated.

        """
        if len(index) != len(single):
            raise ValueError("one function per variable is needed")
        total: Any = Fraction(1)
        for function, power in zip(single, index, strict=True):
            if power:
                value = function(power)
                exact = (
                    value
                    if isinstance(value, Interval)
                    else fraction_of(value, "a moment")
                )
                total = total * exact
        return total

    return moment


__all__ += ["generator_table"]
