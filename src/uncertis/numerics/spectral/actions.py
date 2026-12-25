"""The exponential of a large matrix times a vector, with a bound of the error.

``exp(t A) v`` solves ``y' = A y``. For large sparse matrices ``exp(t A)`` itself is
dense and is never formed. A few products ``A v`` span a small space in which the
equation is solved; what is left over in the equation is known at every time. Together
with a bound of the growth of ``y' = A y`` this gives a bound of the error
([EQ-SPEC-ACT-001]).

The functions ``phi_k`` of exponential integrators are exponentials of a slightly larger
matrix. ``exponential_rosenbrock`` uses them to integrate stiff equations without
solving linear systems.

Main entry points:
    ``exponential_action``: ``exp(t A) v`` with a bound.
    ``phi_action``: solutions of ``y' = A y + b_1 + t b_2 + ...``.
    ``growth_rate_bound``: an upper bound of the logarithmic norm.
    ``exponential_rosenbrock``: stiff equations ``y' = f(y)``.

Assumptions:
    Real matrices or operators. The bound uses the Euclidean norm.

Common pitfalls:
    - For an operator without entries the growth rate has to be given. Zero is right for
      diffusion and for rotations; a value that is too small makes the bound wrong.
    - If the growth rate is large and the solution decays, the bound is much larger than
      the error.

References:
    [EQ-SPEC-ACT-001], [EQ-SPEC-ACT-002], [EQ-SPEC-ACT-003], [REF-SAAD-1992],
    [REF-HOCHBRUCK-OSTERMANN-2010], [REF-BOTCHEV-GRIMM-HOCHBRUCK-2013].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least
from uncertis.numerics.autodiff.forward import Dual
from uncertis.numerics.linalg import CSRMatrix, LinearOperator, symmetric_eigen

__all__ = [
    "ExponentialAction",
    "RosenbrockSolution",
    "exponential_action",
    "exponential_rosenbrock",
    "growth_rate_bound",
    "phi_action",
]

Vector = tuple[float, ...]
Dense = Sequence[Sequence[float]]
Product = Callable[[Sequence[float]], Sequence[float]]

_UNIT = 2.0**-53
_SMALL = 60


@dataclass(frozen=True)
class ExponentialAction:
    """The vector ``exp(t A) v`` with a bound of its error.

    Args:
        value: The vector.
        bound: Bound of the Euclidean norm of the error, with an allowance for rounding.
            Infinite if ``exp(growth * time)`` is too large for a float.
        products: Number of products with the matrix.
        steps: Number of steps in time.
        growth: The growth rate that was used in the bound.

    References:
        [EQ-SPEC-ACT-001], [REF-SAAD-1992].

    """

    value: Vector
    bound: float
    products: int
    steps: int
    growth: float


@_equation("EQ-SPEC-ACT-001")
@_source("REF-SODERLIND-2006", where=None, relation="background")
def growth_rate_bound(matrix: Dense | CSRMatrix) -> float:
    """Return an upper bound of the largest eigenvalue of ``(A + A') / 2``.

    ``|exp(t A)| <= exp(m t)`` holds with this number ``m`` for ``t >= 0``. Matrices
    with up to 60 rows use the eigenvalue itself with an allowance for rounding, others
    the discs of Gershgorin.

    Raises:
        ValueError: If the matrix is empty, not square or not finite.

    References:
        [EQ-SPEC-ACT-001], [REF-SODERLIND-2006].

    """
    if isinstance(matrix, CSRMatrix):
        n = matrix.shape[0]
        if not n or matrix.shape[1] != n:
            raise ValueError("the matrix must be square")
        finite_entries(matrix.data, "the matrix")
        if n <= _SMALL:
            full = [[0.0] * n for _ in range(n)]
            for i in range(n):
                for k in range(matrix.indptr[i], matrix.indptr[i + 1]):
                    full[i][matrix.indices[k]] = matrix.data[k]
            return growth_rate_bound(full)
        rows: list[dict[int, float]] = [{} for _ in range(n)]
        for i in range(n):
            for k in range(matrix.indptr[i], matrix.indptr[i + 1]):
                j, v = matrix.indices[k], 0.5 * matrix.data[k]
                rows[i][j] = rows[i].get(j, 0.0) + v
                rows[j][i] = rows[j].get(i, 0.0) + v
        best = -math.inf
        for i, row in enumerate(rows):
            others = math.fsum(abs(v) for j, v in row.items() if j != i)
            here = row.get(i, 0.0)
            best = max(best, here + others + 4.0 * _UNIT * (abs(here) + others))
        return best
    n = len(matrix)
    if not n or any(len(row) != n for row in matrix):
        raise ValueError("the matrix must be square")
    for entries in matrix:
        finite_entries(entries, "the matrix")
    half = tuple(
        tuple(0.5 * (float(matrix[i][j]) + float(matrix[j][i])) for j in range(n))
        for i in range(n)
    )
    discs = max(
        row[i] + math.fsum(abs(v) for j, v in enumerate(row) if j != i)
        for i, row in enumerate(half)
    )
    if n > _SMALL:
        return discs + 4.0 * n * _UNIT * abs(discs)
    size = math.hypot(*(v for row in half for v in row))
    return min(discs, max(symmetric_eigen(half)[0]) + 8.0 * n * _UNIT * size)


@_equation("EQ-SPEC-ACT-001")
@_source("REF-SAAD-1992", where=None, relation="background")
@_source("REF-BOTCHEV-GRIMM-HOCHBRUCK-2013", where=None, relation="background")
def exponential_action(
    matrix: Dense | CSRMatrix | LinearOperator,
    vector: Sequence[float],
    time: float = 1.0,
    *,
    tolerance: float = 1e-10,
    growth: float | None = None,
    space: int = 30,
) -> ExponentialAction:
    """Return ``exp(t A) v``.

    Args:
        matrix: A dense or sparse matrix, or an operator with ``matvec``.
        vector: The vector ``v``.
        time: The number ``t``, not negative.
        tolerance: Wanted bound of the error relative to the size of ``v``. The bound in
            the result can be larger if rounding errors do not allow it.
        growth: Upper bound of the growth rate of ``y' = A y``. Needed for operators.
        space: Largest number of products for one step.

    Raises:
        ValueError: If an argument does not fit.
        ArithmeticError: If the steps become too small or the result too large.

    References:
        [EQ-SPEC-ACT-001], [REF-SAAD-1992], [REF-BOTCHEV-GRIMM-HOCHBRUCK-2013].

    """
    integer_at_least(space, "space")
    product, size, rate, busy = _prepared(matrix, growth)
    start = [float(v) for v in vector]
    if len(start) != size:
        raise ValueError("the vector has another length than the matrix")
    if not 0.0 <= time < math.inf:
        raise ValueError("time must be finite and not negative")
    if not 0.0 < tolerance < math.inf or space < 2:
        raise ValueError("tolerance must be positive and space at least two")
    whole = math.hypot(*start)
    if whole == 0.0 or time == 0.0:
        return ExponentialAction(tuple(start), 0.0, 0, 0, rate)
    return _marched(product, start, time, tolerance * whole, rate, space, busy)


@_equation("EQ-SPEC-ACT-002")
@_source("REF-AL-MOHY-HIGHAM-2011", where=None, relation="background")
@_source("REF-NIESEN-WRIGHT-2012", where=None, relation="background")
def phi_action(
    matrix: Dense | CSRMatrix | LinearOperator,
    vectors: Sequence[Sequence[float]],
    time: float = 1.0,
    *,
    tolerance: float = 1e-10,
    growth: float | None = None,
    space: int = 30,
) -> ExponentialAction:
    """Return ``sum_k t^k phi_k(t A) b_k`` for the vectors ``b_0, b_1, ...``.

    This is the solution at the time ``t`` of
    ``y' = A y + b_1 + s b_2 + s^2 b_3/2 + ...`` with ``y(0) = b_0``. ``phi_0`` is the
    exponential and ``phi_(k+1)(z) = (phi_k(z) - 1/k!)/z``.

    Args:
        matrix: A dense or sparse matrix, or an operator with ``matvec``.
        vectors: The vectors ``b_0, b_1, ...``.
        time: The number ``t``.
        tolerance: Wanted bound of the error relative to the sizes of the ``t^k b_k``.
        growth: Upper bound of the growth rate of ``y' = A y``. Needed for operators.
        space: Largest number of products for one step.

    Raises:
        ValueError: If a number is missing or infinite.

    References:
        [EQ-SPEC-ACT-002], [REF-AL-MOHY-HIGHAM-2011], [REF-NIESEN-WRIGHT-2012].

    """
    integer_at_least(space, "space")
    if not vectors:
        raise ValueError("at least one vector is needed")
    finite_entries(vectors, "vectors")
    product, size, rate, busy = _prepared(matrix, growth)
    if not 0.0 <= time < math.inf:
        raise ValueError("time must be finite and not negative")
    if not 0.0 < tolerance < math.inf or space < 2:
        raise ValueError("tolerance must be positive and space at least two")
    terms = [[float(v) for v in b] for b in vectors]
    if any(len(b) != size for b in terms):
        raise ValueError("a vector has another length than the matrix")
    order = len(terms) - 1
    if order == 0 or time == 0.0:
        return exponential_action(
            matrix, terms[0], time, tolerance=tolerance, growth=rate, space=space
        )
    scaled = [[time**k * v for v in b] for k, b in enumerate(terms)]
    sizes = [math.hypot(*b) for b in scaled]
    whole = math.fsum(sizes)
    if whole == 0.0:
        return ExponentialAction((0.0,) * size, 0.0, 0, 0, rate)
    # In the time s/t from zero to one: y' = t A y + sum_j x_j t^j b_j with x_1 = 1 and
    # x_(j+1)' = x_j. With z_j = c_j x_j and c_j = c_1 / 2^(j-1) the larger matrix grows
    # at most as fast as t A or as exp(3 s / 4).
    first = 2.0 * math.fsum(2.0**j * v for j, v in enumerate(sizes[1:]))
    if first == 0.0:
        return exponential_action(
            matrix, terms[0], time, tolerance=tolerance, growth=rate, space=space
        )
    shares = [2.0**j / first for j in range(order)]

    @_equation("EQ-SPEC-ACT-002")
    def wider(state: Sequence[float]) -> list[float]:
        """Return the product with the larger matrix.

        References:
            [EQ-SPEC-ACT-002]. No other equation is evaluated.

        """
        rest = state[size:]
        found = [time * v for v in product(state[:size])]
        for b, x, part in zip(scaled[1:], rest, shares, strict=True):
            if x:
                factor = part * x
                found = [p + factor * q for p, q in zip(found, b, strict=True)]
        return [*found, 0.0, *(0.5 * x for x in rest[:-1])]

    begin = [*terms[0], first, *(0.0,) * (order - 1)]
    larger = max(time * rate, 0.5) + 0.25
    found = _marched(wider, begin, 1.0, tolerance * whole, larger, space, busy + order)
    return ExponentialAction(
        found.value[:size], found.bound, found.products, found.steps, rate
    )


@dataclass(frozen=True)
class RosenbrockSolution:
    """The solution of a stiff equation at the wanted times.

    Args:
        times: The times.
        states: The states at these times.
        steps: Number of accepted steps.
        rejected: Number of steps that were repeated with a shorter length.
        products: Number of products with derivatives of the function.

    References:
        [EQ-SPEC-ACT-003], [REF-HOCHBRUCK-OSTERMANN-2010].

    """

    times: tuple[float, ...]
    states: tuple[Vector, ...]
    steps: int
    rejected: int
    products: int


@_equation("EQ-SPEC-ACT-003")
@_source("REF-HOCHBRUCK-OSTERMANN-2010", where=None, relation="background")
def exponential_rosenbrock(
    function: Callable[[Sequence[Any]], Sequence[Any]],
    start: Sequence[float],
    times: Sequence[float],
    *,
    jacobian: Callable[[Sequence[float]], Any] | None = None,
    tolerance: float = 1e-6,
    first_step: float | None = None,
    space: int = 30,
) -> RosenbrockSolution:
    """Integrate ``y' = f(y)`` with exponentials of the derivative of ``f``.

    A step of the order four with a comparison of the order three. The linear part of
    the equation at the start of a step is solved with its exponential, so stiff linear
    parts do not limit the step.

    Args:
        function: The function ``f``. Without ``jacobian`` it must accept dual numbers.
        start: The state at the first time.
        times: Increasing times; the first one belongs to ``start``.
        jacobian: Returns the matrix or operator of the derivative at a state.
        tolerance: Wanted error of a step relative to the size of the state.
        first_step: Length of the first step.
        space: Largest number of products for one exponential.

    Raises:
        ArithmeticError: If the steps become too small.

    References:
        [EQ-SPEC-ACT-003], [REF-HOCHBRUCK-OSTERMANN-2010].

    """
    integer_at_least(space, "space")
    plan = [float(t) for t in times]
    finite_entries((plan, tuple(start)), "times and start")
    if len(plan) < 2 or any(b <= a for a, b in zip(plan[:-1], plan[1:], strict=True)):
        raise ValueError("at least two increasing times are needed")
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must be in (0, 1)")
    state = [float(v) for v in start]
    whole = max(math.hypot(*state), 1e-300)
    now = plan[0]
    step = first_step if first_step is not None else 0.01 * (plan[-1] - plan[0])
    if not step > 0.0:
        raise ValueError("the first step must be positive")
    states = [tuple(state)]
    accepted = rejected = products = 0
    shortest = 1e-14 * (plan[-1] - plan[0])
    for stop in plan[1:]:
        while now < stop:
            size = min(step, stop - now)
            new, error, used = _rosenbrock_step(
                function, jacobian, state, size, 0.01 * tolerance, space
            )
            products += used
            whole = max(whole, math.hypot(*new)) if math.isfinite(error) else whole
            quality = error / (tolerance * whole)
            if quality <= 1.0:
                state = new
                now = stop if size == stop - now else now + size
                accepted += 1
            else:
                rejected += 1
            change = 0.2
            if math.isfinite(quality):
                change = min(4.0, max(0.2, 0.9 * max(quality, 1e-10) ** -0.25))
            # A step that an output time cut short does not shorten the next one.
            wanted = size * change
            step = max(step, wanted) if quality <= 1.0 and size < step else wanted
            if step < shortest:
                raise ArithmeticError("the steps became too small")
        states.append(tuple(state))
    return RosenbrockSolution(tuple(plan), tuple(states), accepted, rejected, products)


# --------------------------------------------------------------------------


@_equation("EQ-SPEC-ACT-001")
def _prepared(matrix: Any, growth: float | None) -> tuple[Product, int, float, int]:
    """Return product, size, growth rate and entries per row of a matrix.

    References:
        [EQ-SPEC-ACT-001]. No other equation is evaluated.

    """
    if growth is not None:
        finite_entries([growth], "growth")
    if isinstance(matrix, CSRMatrix):
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError("the matrix must be square")
        busy = max(
            (b - a for a, b in zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True)),
            default=0,
        )
        rate = growth_rate_bound(matrix) if growth is None else growth
        return matrix.matvec, matrix.shape[0], rate, busy
    if hasattr(matrix, "matvec"):
        if growth is None:
            raise ValueError("an operator needs a bound of its growth rate")
        n = matrix.shape[0]
        if n != matrix.shape[1]:
            raise ValueError("the operator must be square")
        return matrix.matvec, n, growth, 16
    rows = [[float(v) for v in row] for row in matrix]
    n = len(rows)
    if not rows or any(len(row) != n for row in rows):
        raise ValueError("the matrix must be square")

    @_equation("EQ-SPEC-ACT-001")
    def product(v: Sequence[float]) -> list[float]:
        """Return the product with a dense matrix.

        References:
            [EQ-SPEC-ACT-001]. No other equation is evaluated.

        """
        return [sum(map(mul, row, v)) for row in rows]

    rate = growth_rate_bound(rows) if growth is None else growth
    return product, n, rate, n


@_equation("EQ-SPEC-ACT-001")
def _marched(
    product: Product,
    start: list[float],
    time: float,
    allowed: float,
    rate: float,
    space: int,
    busy: int,
) -> ExponentialAction:
    """Advance in time with steps whose errors have a bound.

    References:
        [EQ-SPEC-ACT-001]. No other equation is evaluated.

    """
    state = start
    now = bound = last = 0.0
    used = steps = 0
    while now < time:
        left = time - now
        size = math.hypot(*state)
        if size == 0.0:
            break
        krylov = _Krylov(product, state, size)
        step = 0.0
        while not step:
            krylov.extend(min(space, krylov.count + 5))
            full = krylov.closed or krylov.count >= min(space, len(state))
            trial = min(left, 1.5 * last) if full and last else left
            if rate > 0.0:
                # The bound of the growth must stay a finite number.
                trial = min(trial, 500.0 / rate)
            for _ in range(60):
                share = allowed * trial / time
                share *= math.exp(-max(rate, 0.0) * (left - trial))
                values, rest, noise = krylov.solved(trial, rate, busy)
                if rest <= share:
                    step = trial
                    break
                if not full:
                    break
                cut = 0.9 * (share / rest) ** (1.0 / krylov.count)
                trial *= min(0.8, max(0.1, cut))
                if trial < 1e-12 * time:
                    raise ArithmeticError("the steps became too small")
        used += krylov.count
        state = krylov.combined(values)
        if not all(map(math.isfinite, state)):
            raise ArithmeticError("the result is too large for a float")
        bound = math.exp(rate * step) * bound + rest + noise
        now = time if step == left else now + step
        last = step
        steps += 1
    return ExponentialAction(tuple(state), bound, used, steps, rate)


class _Krylov:
    """An orthonormal basis of ``v, A v, A^2 v, ...`` and the small matrix in it.

    References:
        [EQ-SPEC-ACT-001]. No other equation is evaluated.

    """

    @_equation("EQ-SPEC-ACT-001")
    def __init__(self, product: Product, vector: list[float], size: float) -> None:
        """Start with the vector alone.

        References:
            [EQ-SPEC-ACT-001]. No other equation is evaluated.

        """
        self.product = product
        self.size = size
        self.basis = [[v / size for v in vector]]
        self.columns: list[list[float]] = []
        self.next = 0.0
        self.closed = False

    @property
    @_equation("EQ-SPEC-ACT-001")
    def count(self) -> int:
        """Return the number of products.

        References:
            [EQ-SPEC-ACT-001]. No other equation is evaluated.

        """
        return len(self.columns)

    @_equation("EQ-SPEC-ACT-001")
    def extend(self, count: int) -> None:
        """Add vectors until the basis has a certain number of them.

        References:
            [EQ-SPEC-ACT-001]. No other equation is evaluated.

        """
        while self.count < count and not self.closed:
            if self.columns:
                self.columns[-1].append(self.next)
            new = [float(v) for v in self.product(self.basis[-1])]
            scale = math.hypot(*new)
            column = [0.0] * len(self.basis)
            for _ in range(2):
                for k, v in enumerate(self.basis):
                    share = sum(map(mul, v, new))
                    column[k] += share
                    new = [a - share * b for a, b in zip(new, v, strict=True)]
            self.columns.append(column)
            self.next = math.hypot(*new)
            if self.next <= 4.0 * _UNIT * scale or self.count == len(new):
                self.closed = True
                break
            self.basis.append([v / self.next for v in new])

    @_equation("EQ-SPEC-ACT-001")
    def solved(
        self, time: float, rate: float, busy: int
    ) -> tuple[list[float], float, float]:
        """Return the solution in the basis, the bound of its error, and of rounding.

        What is left in the equation at the time ``s`` is ``b h e_m' exp(s H) e_1``. Its
        modulus is integrated with bounds of the power series on short pieces.

        References:
            [EQ-SPEC-ACT-001]. No other equation is evaluated.

        """
        n = self.count
        rows = [[c[i] if i < len(c) else 0.0 for c in self.columns] for i in range(n)]
        norm = min(
            math.hypot(*(v for row in rows for v in row)),
            math.sqrt(
                max(math.fsum(map(abs, row)) for row in rows)
                * max(math.fsum(map(abs, c)) for c in self.columns)
            ),
        )
        pieces = max(1, math.ceil(time * norm))
        if pieces > 4000:
            return [0.0] * n, math.inf, 0.0
        short = time / pieces
        turn = _small_exponential(rows, short)
        order = n + 12
        last = [0.0] * (n - 1) + [1.0]
        slopes = []
        columns = list(zip(*rows, strict=True))
        for _ in range(order):
            slopes.append(last)
            last = [sum(map(mul, last, c)) for c in columns]
        factors = [short / (k + 1) for k in range(order)]
        for k in range(1, order):
            factors[k] = factors[k - 1] * short / (k + 1)
        tail = short * math.exp(
            short * norm
            + order * math.log(max(short * norm, 1e-300))
            - math.lgamma(order + 1.0)
        )
        state = [1.0] + [0.0] * (n - 1)
        rest = 0.0
        noise = math.exp(rate * time)
        for i in range(pieces):
            here = math.fsum(
                f * abs(sum(map(mul, g, state)))
                for f, g in zip(factors, slopes, strict=True)
            )
            length = math.hypot(*state)
            here += tail * length
            later = time - (i if rate >= 0.0 else i + 1) * short
            grown = math.exp(rate * max(later, 0.0))
            rest += grown * here
            # Rounding errors enter at every time and grow like the solution.
            noise += grown * short * norm * length
            state = [sum(map(mul, row, state)) for row in turn]
        if self.closed:
            rest = 0.0
        noise = (2.0 * n + busy + 8.0) * _UNIT * (noise + math.hypot(*state))
        scale = self.size
        return state, scale * self.next * rest, scale * noise

    @_equation("EQ-SPEC-ACT-001")
    def combined(self, values: Sequence[float]) -> list[float]:
        """Return the combination of the basis with the given factors.

        References:
            [EQ-SPEC-ACT-001]. No other equation is evaluated.

        """
        total = [0.0] * len(self.basis[0])
        for x, v in zip(values, self.basis, strict=False):
            share = self.size * x
            total = [a + share * b for a, b in zip(total, v, strict=True)]
        return total


@_equation("EQ-SPEC-ACT-001")
def _small_exponential(
    rows: Sequence[Sequence[float]], time: float
) -> list[list[float]]:
    """Return ``exp(t H)`` for ``|t H| <= 1`` from the power series.

    References:
        [EQ-SPEC-ACT-001]. No other equation is evaluated.

    """
    n = len(rows)
    scaled = [[time * v for v in row] for row in rows]
    columns = list(zip(*scaled, strict=True))
    total = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    power = [list(row) for row in total]
    for k in range(1, 20):
        power = [[sum(map(mul, row, c)) / k for c in columns] for row in power]
        total = [
            [a + b for a, b in zip(r, p, strict=True)]
            for r, p in zip(total, power, strict=True)
        ]
    return total


@_equation("EQ-SPEC-ACT-003")
def _rosenbrock_step(
    function: Callable[[Sequence[Any]], Sequence[Any]],
    jacobian: Callable[[Sequence[float]], Any] | None,
    state: list[float],
    step: float,
    tolerance: float,
    space: int,
) -> tuple[list[float], float, int]:
    """Return the next state, the size of the comparison, and the products.

    References:
        [EQ-SPEC-ACT-003]. No other equation is evaluated.

    """
    n = len(state)
    slope = [float(v) for v in function(state)]
    operator: Any = (
        _Derivative(function, state) if jacobian is None else jacobian(state)
    )
    apply, _, _, _ = _prepared(operator, 0.0)
    zero = [0.0] * n
    start = [a - b for a, b in zip(slope, apply(state), strict=True)]

    @_equation("EQ-SPEC-ACT-003")
    def rest(y: Sequence[float]) -> list[float]:
        """Return the part of the function that is not linear at the start.

        References:
            [EQ-SPEC-ACT-003]. No other equation is evaluated.

        """
        return [
            float(a) - b - c
            for a, b, c in zip(function(y), apply(y), start, strict=True)
        ]

    @_equation("EQ-SPEC-ACT-002")
    def moved(vectors: Sequence[Sequence[float]], time: float) -> tuple[Vector, int]:
        """Return a combination of phi functions.

        References:
            [EQ-SPEC-ACT-002]. No other equation is evaluated.

        """
        found = phi_action(
            operator, vectors, time, tolerance=tolerance, growth=0.0, space=space
        )
        return found.value, found.products

    move, used = moved([zero, slope], 0.5 * step)
    first = rest([a + b for a, b in zip(state, move, strict=True)])
    push = [a + b for a, b in zip(slope, first, strict=True)]
    move, more = moved([zero, push], step)
    used += more
    second = rest([a + b for a, b in zip(state, move, strict=True)])
    cubic = [(16.0 * a - 2.0 * b) / step**2 for a, b in zip(first, second, strict=True)]
    fourth = [
        (12.0 * b - 48.0 * a) / step**3 for a, b in zip(first, second, strict=True)
    ]
    move, more = moved([zero, slope, zero, cubic, fourth], step)
    used += more
    change, more = moved([zero, zero, zero, zero, fourth], step)
    used += more
    new = [a + b for a, b in zip(state, move, strict=True)]
    error = math.hypot(*change)
    if not all(map(math.isfinite, new)):
        return state, math.inf, used
    return new, error, used


class _Derivative:
    """The derivative of a function at a state as an operator, from dual numbers.

    References:
        [EQ-SPEC-ACT-003]. No other equation is evaluated.

    """

    @_equation("EQ-SPEC-ACT-003")
    def __init__(
        self, function: Callable[[Sequence[Any]], Sequence[Any]], state: Sequence[float]
    ) -> None:
        """Store the function and the state.

        References:
            [EQ-SPEC-ACT-003]. No other equation is evaluated.

        """
        self.function = function
        self.state = tuple(state)
        self.shape = (len(self.state), len(self.state))

    @_equation("EQ-SPEC-ACT-003")
    def matvec(self, vector: Sequence[float]) -> list[float]:
        """Return the derivative in a direction.

        References:
            [EQ-SPEC-ACT-003]. No other equation is evaluated.

        """
        found = self.function(
            [Dual(x, (v,)) for x, v in zip(self.state, vector, strict=True)]
        )
        return [
            float(y.tangent[0]) if isinstance(y, Dual) and y.tangent else 0.0
            for y in found
        ]
