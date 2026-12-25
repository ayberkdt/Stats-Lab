"""Koopman operators and generators on the span of some functions, with residuals.

A map ``F`` moves states; the operator of Koopman moves functions:
``(K g)(x) = g(F(x))``. It is linear, whatever ``F`` is. A computer sees only its action
on a space ``V`` of finitely many functions, and ``K`` leaves that space. The matrix of
extended dynamic mode decomposition keeps the part that stays in ``V`` and forgets the
rest, so its eigenvalues may be numbers that have nothing to do with ``K``.

Here the part that leaves is kept too ([EQ-OPER-GAL-001]). For every number ``z`` and
every function ``g`` in ``V`` the residual ``|(K - z) g|/|g|`` is then known, not only
its projection ([EQ-OPER-RES-001]). An eigenvalue is believed if its residual is small.
Three errors are kept apart: that of the finite space is the residual, that of the data
is the standard error of the residual on new data ([EQ-OPER-RES-002]), and that of
rounding is known from the dependence of the functions.

The same description holds for generators ``L f = b . grad f + (1/2) sigma sigma^T :
grad^2 f`` of flows and diffusions ([EQ-OPER-GEN-001]).

Main entry points:
    ``koopman_operator``: from pairs of states.
    ``generator_operator``: from a vector field or a diffusion at points with weights.
    ``CompressedOperator``: modes with residuals, forecasts with a bound of the error,
        spectral densities.
    ``check_mode``: the residual on new data with its standard error.
    ``delay_vectors``: states from one measured series.

Assumptions:
    Norms are those of ``L^2(mu)``, where ``mu`` is the law of the points (or the
    measure of the weights). Statements about distances to the spectrum need a normal
    operator, for example a map that conserves ``mu`` and can be inverted. Bounds of
    forecasts and densities need ``|K| <= 1``, which holds if ``mu`` is conserved.

Common pitfalls:
    - A small residual proves an approximate eigenvalue. A large one proves nothing: the
      eigenfunction may be outside of the chosen space.
    - Residuals on the data of the fit are too small if there are few points for each
      function. Use new data.
    - Rates of decay of correlations are in general not eigenvalues of ``K`` on
      ``L^2(mu)``; their residuals stay large.

References:
    [EQ-OPER-GAL-001], [EQ-OPER-RES-001], [EQ-OPER-RES-002], [EQ-OPER-MP-001],
    [EQ-OPER-PRED-001], [EQ-OPER-DENS-001], [EQ-OPER-GEN-001], [REF-KOOPMAN-1931],
    [REF-COLBROOK-TOWNSEND-2024], [REF-COLBROOK-AYTON-SZOKE-2023], [REF-COLBROOK-2023].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.dynamics.operators._columns import (
    image,
    inner,
    length,
    less,
    smallest_stretch,
    stretch_floor,
    transposed,
    triangular_factor,
)
from uncertis.dynamics.stochastic import DiffusionProcess
from uncertis.numerics.differential_algebra import TruncatedSeries, series_variables
from uncertis.numerics.linalg import singular_value_decomposition
from uncertis.numerics.spectral import schur_form
from uncertis.stats.distributions import StudentT

__all__ = [
    "CompressedOperator",
    "Forecast",
    "OperatorMode",
    "ResidualCheck",
    "SpectralDensity",
    "check_mode",
    "delay_vectors",
    "generator_operator",
    "koopman_operator",
]

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
Functions = Callable[[Any], Sequence[Any]]


@dataclass(frozen=True, slots=True)
class OperatorMode:
    """A number and a function with ``K g = value g`` up to a residual.

    Attributes:
        value: The approximate eigenvalue.
        residual: ``|(K - value) g|/|g|`` for the points of the fit.
        coefficients: ``g`` as a combination of the given functions, with ``|g| = 1``.

    For a normal operator a point of the spectrum is within the residual of the value;
    for others the value is only in the pseudospectrum of this size.

    References:
        [EQ-OPER-RES-001].

    """

    value: complex
    residual: float
    coefficients: tuple[complex, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class ResidualCheck:
    """The residual of a mode on data that were not used to find it.

    Attributes:
        residual: ``|(K - value) g|/|g|`` on the new points.
        squared: Its square.
        standard_error: Standard error of the square.
        batches: Number of batches behind the standard error.

    References:
        [EQ-OPER-RES-002].

    """

    residual: float
    squared: float
    standard_error: float
    batches: int

    @_equation("EQ-OPER-RES-002")
    def upper(self, confidence: float = 0.99) -> float:
        """Return a number that the residual is below with the given confidence.

        Raises:
            ValueError: If the confidence is not between zero and one.

        References:
            [EQ-OPER-RES-002]. No other equation is evaluated.

        """
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be between zero and one")
        t = StudentT(self.batches - 1).quantile(confidence)
        return math.sqrt(self.squared + t * self.standard_error)


@dataclass(frozen=True, slots=True)
class Forecast:
    """A later mean value of a function as a function of the state now.

    Attributes:
        coefficients: The forecast as a combination of the given functions.
        error: Bound of the distance to the exact function in ``L^2(mu)``: the root of
            the mean square error if the state now has the law ``mu``.

    References:
        [EQ-OPER-PRED-001].

    """

    coefficients: Vector = field(repr=False)
    error: float


@dataclass(frozen=True, slots=True)
class SpectralDensity:
    """How the variance of a function is spread over the frequencies, smoothed.

    Attributes:
        angles: Angles ``theta`` on the unit circle, in radians per step.
        values: Smoothed density at the angles.
        errors: Bounds of the error from the finite space of functions.
        smoothing: Width of the smoothing in radians.
        order: Order of the kernel: the smoothing changes a smooth density by the power
            ``order`` of the width.

    References:
        [EQ-OPER-DENS-001].

    """

    angles: Vector = field(repr=False)
    values: Vector = field(repr=False)
    errors: Vector = field(repr=False)
    smoothing: float
    order: int


@dataclass(frozen=True, slots=True)
class CompressedOperator:
    """An operator on the span of some functions, together with what leaves the span.

    With an orthonormal basis ``q`` of the span and ``v`` the coordinates of ``g``,
    ``|(K - z) g|^2 = |(M - z) v|^2 + |S v|^2``.

    Attributes:
        functions: The given functions as one callable.
        change: Row ``i`` holds the coefficients of ``q_i`` in the given functions.
        matrix: ``M``, the part that stays in the span.
        leaving: ``S``, an upper triangular matrix for the part that leaves.
        generator: Whether the operator is a generator (rates per unit of time) and not
            the operator of one step.
        points: Number of points.
        dropped: Positions of functions that depend on earlier ones at the points.
        dependence: Largest loss of size when a function is freed from the earlier ones.
            Relative rounding errors are about ``2^-53`` times this number.

    References:
        [EQ-OPER-GAL-001].

    """

    functions: Functions = field(repr=False)
    change: Matrix = field(repr=False)
    matrix: Matrix = field(repr=False)
    leaving: Matrix = field(repr=False)
    generator: bool
    points: int
    dropped: tuple[int, ...]
    dependence: float

    @property
    @_equation("EQ-OPER-GAL-001")
    def size(self) -> int:
        """Return the dimension of the span.

        References:
            [EQ-OPER-GAL-001]. No other equation is evaluated.

        """
        return len(self.matrix)

    @_equation("EQ-OPER-GAL-001")
    def coordinates(self, coefficients: Sequence[float]) -> Vector:
        """Return the coordinates of a combination of the given functions.

        Raises:
            ValueError: If the number of coefficients is wrong, or if the combination
                uses a function that was dropped.

        References:
            [EQ-OPER-GAL-001]. No other equation is evaluated.

        """
        c = [float(v) for v in coefficients]
        if len(c) != len(self.change[0]):
            raise ValueError("one coefficient per function is needed")
        finite_entries(c, "the coefficients")
        if any(c[k] for k in self.dropped):
            raise ValueError("a function that depends on the others was dropped")
        kept = [k for k in range(len(c)) if k not in self.dropped]
        # ``change`` restricted to the kept functions is lower triangular.
        found = [0.0] * self.size
        left = [c[k] for k in kept]
        for i in reversed(range(self.size)):
            row = [self.change[i][k] for k in kept]
            found[i] = left[i] / row[i]
            left = less(left, found[i], row)
        return tuple(found)

    @_equation("EQ-OPER-GAL-001")
    def combination(self, coordinates: Sequence[Any]) -> tuple[Any, ...]:
        """Return the coefficients of a function in the given functions.

        Raises:
            ValueError: If the number of coordinates is wrong.

        References:
            [EQ-OPER-GAL-001]. No other equation is evaluated.

        """
        if len(coordinates) != self.size:
            raise ValueError(f"{self.size} coordinates are needed")
        return tuple(
            inner(coordinates, column) for column in zip(*self.change, strict=True)
        )

    @_equation("EQ-OPER-GAL-001")
    def evaluate(self, coefficients: Sequence[Any], state: Sequence[float]) -> Any:
        """Return the value of a combination of the functions at a state.

        Raises:
            ValueError: If the number of coefficients is wrong.

        References:
            [EQ-OPER-GAL-001]. No other equation is evaluated.

        """
        values = self.functions(state)
        if len(values) != len(coefficients):
            raise ValueError("one coefficient per function is needed")
        return inner(coefficients, values)

    @_equation("EQ-OPER-RES-001")
    def residual(self, value: complex, coefficients: Sequence[Any]) -> float:
        """Return ``|(K - z) g|/|g|`` for a combination ``g`` of the functions.

        Raises:
            ValueError: If the function is zero.

        References:
            [EQ-OPER-RES-001]. No other equation is evaluated.

        """
        finite_entries([value], "value")
        real = self.coordinates([complex(c).real for c in coefficients])
        other = self.coordinates([complex(c).imag for c in coefficients])
        v = [complex(a, b) for a, b in zip(real, other, strict=True)]
        size = length(v)
        if size == 0.0:
            raise ValueError("the function is zero")
        return self._residual(value, v) / size

    @_equation("EQ-OPER-RES-001")
    def _residual(self, value: complex, v: Sequence[complex]) -> float:
        """Return ``|(K - z) g|`` from coordinates.

        References:
            [EQ-OPER-RES-001]. No other equation is evaluated.

        """
        stay = [a - value * b for a, b in zip(image(self.matrix, v), v, strict=True)]
        return math.hypot(length(stay), length(image(self.leaving, v)))

    @_equation("EQ-OPER-RES-001")
    @_equation("EQ-OPER-MP-001")
    @_source("REF-COLBROOK-2023", where=None, relation="background")
    def modes(self, *, conserving: bool = False) -> tuple[OperatorMode, ...]:
        """Return the eigenvalues of the matrix with their residuals.

        Args:
            conserving: Replace the matrix by the nearest one that conserves the
                measure: for maps the nearest orthogonal matrix, with all eigenvalues
                on the unit circle, for generators the antisymmetric part, with
                imaginary ones. The residual is still that of the operator itself.

        Returns:
            The modes by increasing residual.

        Equation:
            [EQ-OPER-RES-001], [EQ-OPER-MP-001].

        References:
            [EQ-OPER-RES-001], [EQ-OPER-MP-001], [REF-COLBROOK-2023]. No other equation
            is evaluated.

        """
        pairs = _eigenpairs(self.matrix)
        if conserving:
            pairs = self._separated(
                _eigenpairs(_conserving(self.matrix, self.generator))
            )
        found = []
        for value, v in pairs:
            combination = tuple(complex(c) for c in self.combination(v))
            found.append(OperatorMode(value, self._residual(value, v), combination))
        found.sort(
            key=lambda mode: (mode.residual, -abs(mode.value), cmath.phase(mode.value))
        )
        return tuple(found)

    @_equation("EQ-OPER-MP-001")
    def _separated(
        self, pairs: list[tuple[complex, list[complex]]]
    ) -> list[tuple[complex, list[complex]]]:
        """Choose the functions of a repeated eigenvalue by their residuals.

        The nearest conserving matrix is not unique where the span is left, so it may
        repeat an eigenvalue that belongs to the operator and mix the two functions.

        References:
            [EQ-OPER-MP-001]. The residual is a quadratic form on the functions.

        """
        found: list[tuple[complex, list[complex]]] = []
        left = list(pairs)
        while left:
            value = left[0][0]
            group = [v for z, v in left if abs(z - value) <= 1e-7 * (1.0 + abs(value))]
            left = [
                (z, v) for z, v in left if abs(z - value) > 1e-7 * (1.0 + abs(value))
            ]
            if len(group) > 1:
                moved = [
                    [
                        a - value * b
                        for a, b in zip(image(self.matrix, v), v, strict=True)
                    ]
                    + image(self.leaving, v)
                    for v in group
                ]
                form = [
                    [inner([x.conjugate() for x in a], b) for b in moved] for a in moved
                ]
                turn = schur_form(form).unitary
                group = [
                    [
                        sum(turn[k][j] * group[k][i] for k in range(len(group)))
                        for i in range(self.size)
                    ]
                    for j in range(len(group))
                ]
            found += [(value, v) for v in group]
        return found

    @_equation("EQ-OPER-RES-001")
    def _stacked(self, value: complex) -> list[list[complex]]:
        """Return the columns of ``[M - z; S]``.

        References:
            [EQ-OPER-RES-001]. No other equation is evaluated.

        """
        finite_entries([value], "value")
        n = self.size
        return [
            [self.matrix[i][j] - (value if i == j else 0.0) for i in range(n)]
            + [complex(self.leaving[i][j]) for i in range(n)]
            for j in range(n)
        ]

    @_equation("EQ-OPER-RES-001")
    @_source("REF-COLBROOK-TOWNSEND-2024", where=None, relation="background")
    def best_mode(self, value: complex) -> OperatorMode:
        """Return the function of the span with the smallest residual for a number.

        References:
            [EQ-OPER-RES-001], [REF-COLBROOK-TOWNSEND-2024]. No other equation is
            evaluated.

        """
        _, v = smallest_stretch(self._stacked(complex(value)))
        combination = tuple(complex(c) for c in self.combination(v))
        return OperatorMode(complex(value), self._residual(value, v), combination)

    @_equation("EQ-OPER-RES-001")
    def residual_floor(self, value: complex) -> float:
        """Return a number that no residual in the span is below.

        It is within seven percent of the smallest residual for up to 64 functions.

        References:
            [EQ-OPER-RES-001]. No other equation is evaluated.

        """
        return stretch_floor(self._stacked(complex(value)))

    @_equation("EQ-OPER-RES-001")
    def least_residual(self, *, tolerance: float = 0.02) -> tuple[float, float]:
        """Return bounds of the smallest residual over all numbers that are allowed.

        Allowed are the unit circle for maps and, for generators, the imaginary axis up
        to the largest frequency in the span: the only places for eigenvalues of
            operators
        that conserve the measure. If the lower bound is well above zero, the span
        contains no function that is close to an eigenfunction. Remove the constants
        first, see :meth:`without_constants`.

        Args:
            tolerance: Wanted distance of the bounds.

        Raises:
            ValueError: If the tolerance is not positive.

        References:
            [EQ-OPER-RES-001]. No other equation is evaluated.

        """
        goal = positive_real(tolerance, "tolerance")
        reach = math.pi
        if self.generator:
            reach = length([v for row in self.matrix for v in row]) + 1.0
        # The residual changes by at most the change of the number.
        best, floor = math.inf, math.inf
        count = 8
        waiting = [
            (reach * (k + 0.5) / count, reach * 0.5 / count) for k in range(count)
        ]
        while waiting:
            middle, half = waiting.pop()
            z = complex(0.0, middle) if self.generator else cmath.exp(1j * middle)
            low = self.residual_floor(z)
            best = min(best, self.best_mode(z).residual)
            if low - half >= best - goal or half <= 0.25 * goal:
                floor = min(floor, max(low - half, 0.0))
            else:
                waiting += [
                    (middle - 0.5 * half, 0.5 * half),
                    (middle + 0.5 * half, 0.5 * half),
                ]
        return min(floor, best), best

    @_equation("EQ-OPER-GAL-001")
    def restricted(self, vectors: Sequence[Sequence[float]]) -> CompressedOperator:
        """Return the operator on a smaller span.

        Args:
            vectors: Orthonormal coordinate vectors that span it.

        Raises:
            ValueError: If the vectors are not orthonormal.

        References:
            [EQ-OPER-GAL-001]. No other equation is evaluated.

        """
        rows = [[float(x) for x in v] for v in vectors]
        if (
            not rows
            or any(len(v) != self.size for v in rows)
            or not all(
                abs(inner(u, v) - float(i == j)) <= 1e-8
                for i, u in enumerate(rows)
                for j, v in enumerate(rows[: i + 1])
            )
        ):
            raise ValueError("the coordinate vectors must be orthonormal")
        moved = [image(self.matrix, v) for v in rows]
        matrix = tuple(tuple(inner(u, w) for w in moved) for u in rows)
        # What leaves the smaller span: what stays in the old one, and what leaves it.
        columns = []
        for v, w in zip(rows, moved, strict=True):
            rest = list(w)
            for u in rows:
                rest = less(rest, inner(u, rest), u)
            columns.append(rest + image(self.leaving, v))
        change = tuple(tuple(self.combination(v)) for v in rows)
        return CompressedOperator(
            self.functions,
            change,
            matrix,
            _as_matrix(triangular_factor(columns)),
            self.generator,
            self.points,
            self.dropped,
            self.dependence,
        )

    @_equation("EQ-OPER-GAL-001")
    def without_constants(
        self, one: Sequence[float] | None = None
    ) -> CompressedOperator:
        """Return the operator on the functions of the span with mean zero.

        Args:
            one: The constant function as a combination of the given functions; the
                first function if it is left out.

        References:
            [EQ-OPER-GAL-001]. No other equation is evaluated.

        """
        count = len(self.change[0])
        start = self.coordinates(
            one if one is not None else [1.0] + [0.0] * (count - 1)
        )
        basis = [[x / length(start) for x in start]]
        for k in range(self.size):
            fresh = [float(i == k) for i in range(self.size)]
            for _ in range(2):
                for u in basis:
                    fresh = less(fresh, inner(u, fresh), u)
            size = length(fresh)
            if size > 1e-6:
                basis.append([x / size for x in fresh])
        return self.restricted(basis[1 : self.size])

    @property
    @_equation("EQ-OPER-MP-001")
    def conservation_defect(self) -> float:
        """Return how far the points are from a measure that the map conserves.

        For maps it is the norm of ``<K q_i, K q_j> - <q_i, q_j>``, for generators that
        of ``M + M^T``; both are zero if the measure is conserved and nothing diffuses.

        References:
            [EQ-OPER-MP-001]. No other equation is evaluated.

        """
        n = self.size
        if self.generator:
            rows = [
                [self.matrix[i][j] + self.matrix[j][i] for j in range(n)]
                for i in range(n)
            ]
        else:
            stay, gone = transposed(self.matrix), transposed(self.leaving)
            rows = [
                [
                    inner(stay[i], stay[j]) + inner(gone[i], gone[j]) - (i == j)
                    for j in range(n)
                ]
                for i in range(n)
            ]
        return singular_value_decomposition(_as_matrix(rows)).singular_values[0]

    @_equation("EQ-OPER-PRED-001")
    def forecast(self, coefficients: Sequence[float], time: float) -> Forecast:
        """Return the mean of a function at a later time as a function of the state now.

        For a map or a flow it is the value itself, for a diffusion the conditional
        mean.

        Args:
            coefficients: The function as a combination of the given functions.
            time: A number of steps for maps, a time for generators.

        Raises:
            ValueError: If the time is negative or, for maps, not whole.

        Equation:
            [EQ-OPER-PRED-001].

        References:
            [EQ-OPER-PRED-001]. No other equation is evaluated.

        """
        v = list(self.coordinates(coefficients))
        start = length(v)
        if self.generator:
            v, error = self._flowed(v, float(time))
        else:
            error = 0.0
            for _ in range(integer_at_least(time, "time", minimum=0)):
                error += length(image(self.leaving, v))
                v = image(self.matrix, v)
        # Both functions are at most as large as the first one.
        return Forecast(tuple(self.combination(v)), min(error, start + length(v)))

    @_equation("EQ-OPER-PRED-001")
    def _flowed(self, v: list[float], time: float) -> tuple[list[float], float]:
        """Return ``exp(t M) v`` and the integral of ``|S exp(s M) v|``, from above.

        References:
            [EQ-OPER-PRED-001]. No other equation is evaluated.

        """
        if not 0.0 <= time < math.inf:
            raise ValueError("time must be finite and not negative")
        norm = length([x for row in self.matrix for x in row])
        steps = max(1, math.ceil(4.0 * norm * time))
        h = time / steps
        slope = singular_value_decomposition(
            _as_matrix(
                [
                    [inner(row, c) for c in transposed(self.matrix)]
                    for row in self.leaving
                ]
            )
        ).singular_values[0]
        total, before = 0.0, length(image(self.leaving, v))
        size = length(v)
        for _ in range(steps):
            fresh, term = list(v), list(v)
            for k in range(1, 30):
                term = [x * h / k for x in image(self.matrix, term)]
                fresh = [a + b for a, b in zip(fresh, term, strict=True)]
                if length(term) <= 1e-17 * size:
                    break
            v = fresh
            after = length(image(self.leaving, v))
            # The integrand changes at most with the rate ``|S M| |v|``.
            total += 0.5 * h * (before + after) + 0.25 * h * h * slope * size
            before = after
        return v, total

    @_equation("EQ-OPER-DENS-001")
    @_source("REF-COLBROOK-AYTON-SZOKE-2023", where=None, relation="background")
    def spectral_density(
        self,
        coefficients: Sequence[float],
        angles: Sequence[float],
        *,
        smoothing: float = 0.1,
        order: int = 4,
        invertible: bool = False,
    ) -> SpectralDensity:
        """Return the smoothed spectral density of a function for a conserving map.

        The density at ``theta`` tells how much of the mean square of ``g`` moves with
        the angle ``theta`` per step. Eigenvalues appear as peaks of the width of the
        smoothing, mixing as a smooth curve. Its integral over the circle is the mean
        square of ``g``.

        Args:
            coefficients: ``g`` as a combination of the given functions.
            angles: Angles in radians.
            smoothing: Width of the smoothing.
            order: Order of the kernel, from one to eight. Orders above one have small
                negative parts next to peaks.
            invertible: Whether the map can be inverted. The equation with the adjoint
                is then solved too, and the bound is the product of two small errors.

        Raises:
            ValueError: If the operator is a generator or a setting is out of range.

        Equation:
            [EQ-OPER-DENS-001].

        References:
            [EQ-OPER-DENS-001], [REF-COLBROOK-AYTON-SZOKE-2023]. No other equation is
            evaluated.

        """
        if self.generator:
            raise ValueError(
                "spectral densities are for maps; use the map of a time step"
            )
        width = positive_real(smoothing, "smoothing")
        m = integer_at_least(order, "order")
        if m > 8:
            raise ValueError("order must be at most eight")
        c = self.coordinates(coefficients)
        finite_entries(angles, "angles")
        size = length(c)
        values, errors = [], []
        for angle in angles:
            value = error = 0.0
            for k in range(1, m + 1):
                share = (-1.0) ** (k - 1) * math.comb(m, k)
                z = cmath.exp(complex(-k * width, -float(angle)))
                pairing, rest = self._resolved(c, z, invertible)
                value += share * (2.0 * pairing.real - size * size)
                error += abs(share) * 2.0 * rest
            values.append(value / math.tau)
            errors.append(error / math.tau)
        return SpectralDensity(
            tuple(float(a) for a in angles), tuple(values), tuple(errors), width, m
        )

    @_equation("EQ-OPER-DENS-001")
    def _resolved(
        self, c: Vector, z: complex, invertible: bool
    ) -> tuple[complex, float]:
        """Return ``<(1 - z K)^(-1) g, g>`` for ``|z| < 1`` and a bound of the error.

        References:
            [EQ-OPER-DENS-001]. No other equation is evaluated.

        """
        n = self.size
        margin = 1.0 - abs(z)
        # (1 - z K) u = g in the sense of least squares, the leaving part included.
        columns = [
            [float(i == j) - z * self.matrix[i][j] for i in range(n)]
            + [-z * self.leaving[i][j] for i in range(n)]
            for j in range(n)
        ]
        u, rest = _least_squares(columns, [*c, *([0.0] * n)])
        pairing = inner(u, c)
        if not invertible:
            return pairing, rest * length(c) / margin
        # (1 - conj(z) K*) w = g has the same error as (K - conj(z)) w = K g.
        turned = z.conjugate()
        other = [
            [self.matrix[i][j] - (turned if i == j else 0.0) for i in range(n)]
            + [complex(self.leaving[i][j]) for i in range(n)]
            for j in range(n)
        ]
        w, second = _least_squares(
            other, [*image(self.matrix, c), *image(self.leaving, c)]
        )
        left = [
            a - b + z * d for a, b, d in zip(c, u, image(self.matrix, u), strict=True)
        ]
        pairing += inner(left, [x.conjugate() for x in w])
        return pairing, rest * second / margin


@_equation("EQ-OPER-GAL-001")
def _as_matrix(rows: Sequence[Sequence[float]]) -> Matrix:
    """Return rows as tuples.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    return tuple(tuple(row) for row in rows)


@_equation("EQ-OPER-MP-001")
@_source("REF-COLBROOK-2023", where=None, relation="background")
def _conserving(matrix: Matrix, generator: bool) -> Matrix:
    """Return the nearest matrix that conserves lengths, or its generator.

    References:
        [EQ-OPER-MP-001], [REF-COLBROOK-2023]. No other equation is evaluated.

    """
    n = len(matrix)
    if generator:
        return tuple(
            tuple(0.5 * (matrix[i][j] - matrix[j][i]) for j in range(n))
            for i in range(n)
        )
    parts = singular_value_decomposition(matrix)
    return tuple(tuple(inner(a, b) for b in parts.v) for a in parts.u)


@_equation("EQ-OPER-RES-001")
def _eigenpairs(matrix: Matrix) -> list[tuple[complex, list[complex]]]:
    """Return eigenvalues and unit eigenvectors, also for repeated eigenvalues.

    References:
        [EQ-OPER-RES-001]. No other equation is evaluated.

    """
    form = schur_form(matrix)
    t, q = form.triangular, form.unitary
    n = len(matrix)
    scale = max((abs(v) for row in t for v in row), default=0.0) or 1.0
    found = []
    for k in range(n):
        value = t[k][k]
        if abs(value.imag) <= 1e-13 * scale:
            value = complex(value.real, 0.0)
        x = [0.0j] * n
        x[k] = 1.0 + 0.0j
        for i in reversed(range(k)):
            gap = t[i][i] - t[k][k]
            if abs(gap) < 1e-15 * scale:
                gap = complex(1e-15 * scale)
            x[i] = -inner(t[i][i + 1 : k + 1], x[i + 1 : k + 1]) / gap
        size = length(x)
        v = [inner(row, x) / size for row in q]
        anchor = max(v, key=abs)
        turn = anchor.conjugate() / abs(anchor)
        found.append((value, [c * turn for c in v]))
    return found


@_equation("EQ-OPER-DENS-001")
def _least_squares(
    columns: Sequence[Sequence[complex]], right: Sequence[complex]
) -> tuple[list[complex], float]:
    """Return the solution of ``A u = b`` with the least error, and that error.

    References:
        [EQ-OPER-DENS-001]. No other equation is evaluated.

    """
    n = len(columns)
    r = triangular_factor([*columns, [complex(v) for v in right]])
    u = [r[i][n] for i in range(n)]
    for i in reversed(range(n)):
        u[i] = (u[i] - inner(r[i][i + 1 : n], u[i + 1 :])) / r[i][i]
    return u, abs(r[n][n])


@_equation("EQ-OPER-GAL-001")
def _compressed(
    functions: Functions,
    values: Sequence[Sequence[float]],
    images: Sequence[Sequence[float]],
    weights: Sequence[float] | None,
    tolerance: float,
    generator: bool,
) -> CompressedOperator:
    """Return the operator from the functions and their images at the points.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    if not 0.0 <= tolerance < 1.0:
        raise ValueError("tolerance must be in [0, 1)")
    count, width = len(values), len(values[0])
    shares = [1.0] * count if weights is None else [float(w) for w in weights]
    if len(shares) != count or not all(0.0 <= w < math.inf for w in shares):
        raise ValueError("one finite weight that is not negative per point is needed")
    total = math.fsum(shares)
    if total <= 0.0:
        raise ValueError("the weights must not all be zero")
    roots = [math.sqrt(w / total) for w in shares]
    flat = [v for rows in (values, images) for row in rows for v in row]
    if not all(map(math.isfinite, flat)):
        raise ValueError("the functions must be finite at all points")
    first = transposed(
        [[r * v for v in row] for r, row in zip(roots, values, strict=True)]
    )
    second = transposed(
        [[r * v for v in row] for r, row in zip(roots, images, strict=True)]
    )
    basis: list[list[float]] = []
    moved: list[list[float]] = []
    change: list[list[float]] = []
    dropped: list[int] = []
    dependence = 1.0
    for j in range(width):
        x, y = first[j], second[j]
        c = [float(k == j) for k in range(width)]
        start = length(x)
        for _ in range(2):
            for q, p, d in zip(basis, moved, change, strict=True):
                share = inner(q, x)
                x, y, c = less(x, share, q), less(y, share, p), less(c, share, d)
        size = length(x)
        if size <= tolerance * start or start == 0.0:
            dropped.append(j)
            continue
        dependence = max(dependence, start / size)
        basis.append([v / size for v in x])
        moved.append([v / size for v in y])
        change.append([v / size for v in c])
    if not basis:
        raise ValueError("all functions are zero at the points")
    matrix = [[inner(q, p) for p in moved] for q in basis]
    rest = []
    for p in moved:
        for q in basis:
            p = less(p, inner(q, p), q)
        rest.append(p)
    return CompressedOperator(
        functions,
        _as_matrix(change),
        _as_matrix(matrix),
        _as_matrix(triangular_factor(rest)),
        generator,
        count,
        tuple(dropped),
        dependence,
    )


@_equation("EQ-OPER-GAL-001")
def _states(states: Sequence[Sequence[float]], name: str) -> list[Vector]:
    """Return states as tuples of floats.

    Raises:
        ValueError: If there are none or their lengths differ.

    References:
        [EQ-OPER-GAL-001]. No other equation is evaluated.

    """
    found = [tuple(float(v) for v in row) for row in states]
    if not found or len({len(row) for row in found}) != 1:
        raise ValueError(f"{name} must hold states of one length")
    return found


@_equation("EQ-OPER-GAL-001")
@_source("REF-KOOPMAN-1931", where=None, relation="background")
@_source("REF-COLBROOK-TOWNSEND-2024", where=None, relation="background")
def koopman_operator(
    functions: Functions,
    current: Sequence[Sequence[float]],
    successor: Sequence[Sequence[float]] | Callable[[Vector], Sequence[float]],
    *,
    weights: Sequence[float] | None = None,
    tolerance: float = 1e-10,
) -> CompressedOperator:
    """Return the operator ``(K g)(x) = g(F(x))`` on the span of some functions.

    Args:
        functions: Returns the values of all functions at a state. Use real functions;
            sines and cosines span the same space as complex exponentials.
        current: States ``x_k``. Their law is the measure ``mu`` of the norms.
        successor: The states ``F(x_k)``, or the map ``F``.
        weights: Weights of a rule of integration; equal ones if left out.
        tolerance: A function is dropped if less than this share of it is left when the
            earlier functions are removed from it.

    Raises:
        ValueError: If shapes do not fit, a value is not finite or all functions are
            zero.

    Equation:
        [EQ-OPER-GAL-001].

    References:
        [EQ-OPER-GAL-001], [REF-KOOPMAN-1931], [REF-COLBROOK-TOWNSEND-2024]. No other
        equation is evaluated.

    """
    x = _states(current, "current")
    y = _states(
        [successor(v) for v in x] if callable(successor) else successor, "successor"
    )
    if len(x) != len(y) or len(x[0]) != len(y[0]):
        raise ValueError("current and successor must have the same shape")
    values = [[float(v) for v in functions(s)] for s in x]
    images = [[float(v) for v in functions(s)] for s in y]
    if len({len(row) for row in values + images}) != 1 or not values[0]:
        raise ValueError("functions must return the same number of values everywhere")
    return _compressed(functions, values, images, weights, tolerance, generator=False)


@_equation("EQ-OPER-GEN-001")
@_equation("EQ-OPER-GAL-001")
@_source("REF-KLUS-ETAL-2020", where=None, relation="background")
def generator_operator(
    functions: Functions,
    motion: DiffusionProcess | Callable[[Sequence[Any]], Sequence[Any]],
    points: Sequence[Sequence[float]],
    *,
    weights: Sequence[float] | None = None,
    tolerance: float = 1e-10,
) -> CompressedOperator:
    """Return the generator of a flow or of a diffusion on the span of some functions.

    Args:
        functions: Returns the values of all functions at a state, written with
            operators and :class:`~uncertis.numerics.admath`, because they are
            differentiated.
        motion: The vector field ``f(x)`` of ``x' = f(x)``, or a diffusion whose
            coefficients do not depend on the time.
        points: Points of the measure ``mu``: samples, or nodes of a rule.
        weights: Weights of the rule; equal ones if left out.
        tolerance: See :func:`koopman_operator`.

    Raises:
        ValueError: If shapes do not fit or a value is not finite.

    Equation:
        [EQ-OPER-GEN-001], [EQ-OPER-GAL-001].

    References:
        [EQ-OPER-GEN-001], [EQ-OPER-GAL-001], [REF-KLUS-ETAL-2020]. No other equation is
        evaluated.

    """
    states = _states(points, "points")
    n = len(states[0])
    diffusion = isinstance(motion, DiffusionProcess)
    values, images = [], []
    for x in states:
        found = functions(series_variables(x, 2 if diffusion else 1))
        if isinstance(motion, DiffusionProcess):
            drift, noise = motion.drift(0.0, x), motion.noise(0.0, x)
        else:
            drift, noise = [float(v) for v in motion(x)], []
        if len(drift) != n:
            raise ValueError(
                "the motion needs one component per coordinate of the points"
            )
        row, moved = [], []
        for g in found:
            if not isinstance(g, TruncatedSeries):
                row.append(float(g))
                moved.append(0.0)
                continue
            row.append(float(g.value))
            rate = inner(drift, g.gradient())
            if noise:
                bend = g.hessian()
                for column in zip(*noise, strict=True):
                    rate += 0.5 * inner(column, image(bend, column))
            moved.append(float(rate))
        values.append(row)
        images.append(moved)
    if len({len(row) for row in values}) != 1 or not values[0]:
        raise ValueError("functions must return the same number of values everywhere")
    return _compressed(functions, values, images, weights, tolerance, generator=True)


@_equation("EQ-OPER-RES-002")
def check_mode(
    operator: CompressedOperator,
    mode: OperatorMode,
    current: Sequence[Sequence[float]],
    successor: Sequence[Sequence[float]],
    *,
    batches: int = 20,
) -> ResidualCheck:
    """Return the residual of a mode on new pairs of states.

    The mode is fixed, so the residual on new data is not too small on average, in
    contrast to that on the data of the fit. The standard error comes from the means of
    consecutive batches and allows for dependence that is short compared with a batch.

    Args:
        operator: The operator of a map.
        mode: One of its modes.
        current: New states with the law ``mu``, in the order of time.
        successor: Their successors.
        batches: Number of batches.

    Raises:
        ValueError: If the operator is a generator, or if there are fewer pairs than
            batches.

    Equation:
        [EQ-OPER-RES-002].

    References:
        [EQ-OPER-RES-002]. No other equation is evaluated.

    """
    if operator.generator:
        raise ValueError("residuals on new data are for maps")
    x, y = _states(current, "current"), _states(successor, "successor")
    count = integer_at_least(batches, "batches", minimum=2)
    if len(x) != len(y) or len(x) < count:
        raise ValueError("equal numbers of states, at least one per batch, are needed")
    c = mode.coefficients
    before = [operator.evaluate(c, s) for s in x]
    after = [operator.evaluate(c, s) for s in y]
    gaps = [abs(b - mode.value * a) ** 2 for a, b in zip(before, after, strict=True)]
    sizes = [abs(a) ** 2 for a in before]
    squared = math.fsum(gaps) / math.fsum(sizes)
    edges = [len(x) * k // count for k in range(count + 1)]
    parts = [
        math.fsum(gaps[a:b]) - squared * math.fsum(sizes[a:b])
        for a, b in zip(edges, edges[1:], strict=False)
    ]
    spread = math.sqrt(count / (count - 1) * math.fsum(p * p for p in parts))
    return ResidualCheck(math.sqrt(squared), squared, spread / math.fsum(sizes), count)


@_source("REF-TAKENS-1981", where=None, relation="background")
def delay_vectors(
    series: Sequence[float], count: int, *, spacing: int = 1
) -> tuple[list[Vector], list[Vector]]:
    """Return pairs of states from one measured series.

    The state at step ``k`` is ``(s_k, s_(k-d), s_(k-2d), ...)`` with ``count`` entries;
    enough delays replace the coordinates that were not measured [REF-TAKENS-1981].

    Args:
        series: Measurements at equal steps.
        count: Number of delays, the present value included.
        spacing: Steps ``d`` between them.

    Raises:
        ValueError: If the series is too short.

    References:
        [REF-TAKENS-1981]. No numbered equation is evaluated.

    """
    values = [float(v) for v in series]
    n, d = integer_at_least(count, "count"), integer_at_least(spacing, "spacing")
    first = (n - 1) * d
    if len(values) < first + 2:
        raise ValueError("the series is too short for this number of delays")
    finite_entries(values, "the series")
    states = [
        tuple(values[k - i * d] for i in range(n)) for k in range(first, len(values))
    ]
    return states[:-1], states[1:]
