"""Linear time-invariant stochastic systems: exponential, Lyapunov, discretization.

For the linear stochastic differential equation ``dx = F x dt + dw`` with
``E[dw dw'] = Q_c dt`` three objects connect the continuous model with its
values at discrete times:

- the transition matrix over a step ``h``, ``A(h) = exp(F h)``
  ([EQ-LINALG-LTI-001]);
- the covariance of the noise accumulated over the step,
  ``Q(h) = int_0^h exp(F s) Q_c exp(F' s) ds``, obtained from one exponential
  of a block matrix ([EQ-LINALG-LTI-002]);
- the stationary covariance ``P`` of a stable system, the solution of the
  Lyapunov equation ``F P + P F' + Q_c = 0`` ([EQ-LINALG-LTI-003]). For a
  stationary system ``Q(h) = P - A(h) P A(h)'``.

The matrices meant here are small (the state dimension of a model, not the
number of observations): the Lyapunov equation is solved as a dense linear
system in the ``n (n + 1) / 2`` entries of the symmetric unknown.

With ``exact=True`` the Lyapunov equation is solved in rational arithmetic.
The exponential of a rational matrix is rational only in special cases; the
exact route covers nilpotent matrices, whose exponential is a finite sum,
and refuses the others.

Main entry points:
    ``matrix_exponential``: ``exp(M)``.
    ``discretize_linear_sde``: ``A(h)`` and ``Q(h)``.
    ``solve_continuous_lyapunov``: the solution of ``F P + P F' + Q_c = 0``.
    ``stationary_covariance``: the same, refused unless positive
        semidefinite.
    ``lyapunov_residual``: the largest entry of ``F P + P F' + Q_c``.

Assumptions:
    ``Q_c`` is symmetric. A unique solution of the Lyapunov equation exists
    exactly when no two eigenvalues of ``F`` sum to zero; it is a covariance
    when ``F`` is stable and ``Q_c`` is positive semidefinite.

Common pitfalls:
    - The floating-point exponential scales the matrix, sums a Taylor
      polynomial and squares the result. No error bound is returned; for a
      strongly nonnormal matrix the squaring can amplify rounding.
    - ``Q(h)`` from the block exponential and ``P - A P A'`` agree in exact
      arithmetic. For a small step the second loses digits by cancellation
      and the first does not.
    - ``solve_continuous_lyapunov`` returns a solution whenever one exists;
      for an unstable ``F`` it is not a covariance. Use
      ``stationary_covariance`` when a covariance is meant.

Experimental (unreleased; ADR-0562).

References:
    [EQ-LINALG-LTI-001], [EQ-LINALG-LTI-002], [EQ-LINALG-LTI-003],
    [REF-MOLER-VAN-LOAN-2003], [REF-VAN-LOAN-1978], [REF-SARKKA-2013].

"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from fractions import Fraction
from numbers import Real
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source

__all__ = [
    "discretize_linear_sde",
    "lyapunov_residual",
    "matrix_exponential",
    "solve_continuous_lyapunov",
    "stationary_covariance",
]

Number = float | Fraction
_Rows = list[list[Number]]
MatrixResult = tuple[tuple[Number, ...], ...]

_TAYLOR_TERMS = 18
_EPSILON = sys.float_info.epsilon


@_source("REF-PYTHON-FRACTIONS", where=None, relation="background")
def _magnitude(value: Number) -> Number:
    """Return ``|value|`` with the type of the value kept.

    References:
        [REF-PYTHON-FRACTIONS]. No equation is evaluated.

    """
    return -value if value < 0 else value


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _square(matrix: object, exact: bool, name: str) -> _Rows:
    """Validate a square matrix and return it in the requested arithmetic.

    Raises:
        TypeError: If ``matrix`` is not a sequence of rows of real numbers.
        ValueError: If it is empty, not square or holds a nonfinite entry.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(matrix, str | bytes) or not isinstance(matrix, Sequence):
        raise TypeError(f"{name} must be a sequence of rows")
    size = len(matrix)
    if size == 0:
        raise ValueError(f"{name} must not be empty")
    rows: _Rows = []
    for i, row in enumerate(matrix):
        if isinstance(row, str | bytes) or not isinstance(row, Sequence):
            raise TypeError(f"{name}[{i}] must be a sequence of real numbers")
        if len(row) != size:
            raise ValueError(
                f"{name} must be square: row {i} has {len(row)} entries for {size} rows"
            )
        converted: list[Number] = []
        for j, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{name}[{i}][{j}] must be a real number, got "
                    f"{type(value).__name__}"
                )
            if exact:
                if isinstance(value, Fraction):
                    converted.append(value)
                    continue
                if isinstance(value, int):
                    converted.append(Fraction(value))
                    continue
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{name}[{i}][{j}] must be finite, got {number}")
            converted.append(Fraction(number) if exact else number)
        rows.append(converted)
    return rows


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.fsum",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def _total(terms: list[Number], exact: bool) -> Number:
    """Sum exactly, or with a compensated sum in floating point.

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    if exact:
        return sum(terms, Fraction(0))
    return math.fsum(cast(list[float], terms))


@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 1.1.12, Algorithm 1.1.6",
    review="locator_checked",
    relation="background",
)
def _matmul(left: _Rows, right: _Rows, exact: bool) -> _Rows:
    """Return the product of two square matrices of one size.

    References:
        [REF-GOLUB-VANLOAN-2013]. No equation of the registry is evaluated.

    """
    size = len(left)
    columns = [[right[k][j] for k in range(size)] for j in range(size)]
    return [
        [
            _total([a * b for a, b in zip(row, column, strict=True)], exact)
            for column in columns
        ]
        for row in left
    ]


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _freeze(matrix: _Rows) -> MatrixResult:
    """Return the matrix as a tuple of tuples.

    References:
        [REF-PYTHON-DATAMODEL]. No equation is evaluated.

    """
    return tuple(tuple(row) for row in matrix)


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_symmetric(matrix: _Rows, name: str) -> None:
    """Raise unless the matrix equals its transpose exactly.

    Raises:
        ValueError: Naming the first pair of unequal entries.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    for i in range(len(matrix)):
        for j in range(i):
            if matrix[i][j] != matrix[j][i]:
                raise ValueError(
                    f"{name} is not symmetric: entry ({i}, {j}) is "
                    f"{matrix[i][j]!r} and entry ({j}, {i}) is {matrix[j][i]!r}"
                )


@_equation("EQ-LINALG-LTI-001")
@_source("REF-MOLER-VAN-LOAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.matrix_exponential", operation="numerics.linalg.exponential_evaluation"
)
def matrix_exponential(
    matrix: Sequence[Sequence[float | Fraction]], *, exact: bool = False
) -> MatrixResult:
    """Return ``exp(M)`` of a small square matrix.

    In floating point the matrix is divided by a power of two that brings
    its infinity norm to at most one half, the Taylor polynomial of degree
    18 is summed (relative truncation below ``1e-22`` at that norm) and the
    result is squared back. In rational arithmetic the Taylor series is
    summed until a power of the matrix vanishes, which happens exactly for a
    nilpotent matrix.

    Args:
        matrix: ``M``, square.
        exact: Use rational arithmetic; the matrix must be nilpotent.

    Returns:
        ``exp(M)`` as rows. The floating-point result carries no error
        bound.

    Raises:
        TypeError: If ``matrix`` is not a sequence of rows of real numbers.
        ValueError: If it is not square, holds a nonfinite entry, or
            ``exact`` is set for a matrix that is not nilpotent.
        OverflowError: If the result leaves the range of floating point.

    Equation:
        [EQ-LINALG-LTI-001].

    References:
        [REF-MOLER-VAN-LOAN-2003].

    """
    use_exact = bool(exact)
    base = _square(matrix, use_exact, "matrix")
    size = len(base)
    if use_exact:
        one = Fraction(1)
        result: _Rows = [
            [one if i == j else Fraction(0) for j in range(size)] for i in range(size)
        ]
        term = [row[:] for row in result]
        for k in range(1, size + 1):
            term = [[value / k for value in row] for row in _matmul(term, base, True)]
            if all(value == 0 for row in term for value in row):
                return _freeze(result)
            result = [
                [a + b for a, b in zip(row, extra, strict=True)]
                for row, extra in zip(result, term, strict=True)
            ]
        raise ValueError(
            "the matrix is not nilpotent; its exponential is not computed in "
            "rational arithmetic"
        )
    floats = cast(list[list[float]], base)
    norm = max(math.fsum(abs(value) for value in row) for row in floats)
    squarings = 0
    if norm > 0.5:
        squarings = max(0, math.frexp(norm)[1] + 1)
    factor = math.ldexp(1.0, -squarings)
    scaled: _Rows = [[value * factor for value in row] for row in floats]
    result = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
    term = [row[:] for row in result]
    for k in range(1, _TAYLOR_TERMS + 1):
        term = [
            [cast(float, value) / k for value in row]
            for row in _matmul(term, scaled, False)
        ]
        result = [
            [a + b for a, b in zip(row, extra, strict=True)]
            for row, extra in zip(result, term, strict=True)
        ]
    for _ in range(squarings):
        result = _matmul(result, result, False)
    if not all(math.isfinite(cast(float, value)) for row in result for value in row):
        raise OverflowError("the matrix exponential leaves the range of floating point")
    return _freeze(result)


@_equation("EQ-LINALG-LTI-002")
@_source(
    "REF-SARKKA-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The cited edition formulates discrete-time transitions. No matching "
        "exponential-integral discretization for the continuous-time SDE was "
        "located."
    ),
)
@_source("REF-VAN-LOAN-1978", where=None, relation="background")
@_scientific_method(
    "uncertis.discretize_linear_sde", operation="numerics.lti.sde_discretization"
)
def discretize_linear_sde(
    drift: Sequence[Sequence[float | Fraction]],
    diffusion: Sequence[Sequence[float | Fraction]],
    step: float | Fraction,
    *,
    exact: bool = False,
) -> tuple[MatrixResult, MatrixResult]:
    """Return the transition matrix and the noise covariance over one step.

    The exponential of the block matrix ``[[F, Q_c], [0, -F']] h`` has the
    blocks ``[[A, B], [0, .]]`` with ``A = exp(F h)`` and
    ``B A' = int_0^h exp(F s) Q_c exp(F' s) ds``.

    Args:
        drift: ``F``, square.
        diffusion: ``Q_c``, symmetric, of the same size.
        step: ``h > 0``.
        exact: Use rational arithmetic; ``F`` must be nilpotent.

    Returns:
        ``(A, Q)``. In floating point ``Q`` is the mean of ``B A'`` and its
        transpose, which differ by rounding only.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the shapes do not fit, ``diffusion`` is not
            symmetric, ``step`` is not positive and finite, or ``exact`` is
            set for a drift that is not nilpotent.

    Equation:
        [EQ-LINALG-LTI-002].

    References:
        [REF-VAN-LOAN-1978], [REF-SARKKA-2013].

    """
    use_exact = bool(exact)
    f = _square(drift, use_exact, "drift")
    q = _square(diffusion, use_exact, "diffusion")
    size = len(f)
    if len(q) != size:
        raise ValueError(
            f"diffusion has {len(q)} rows, drift has {size}; the sizes must agree"
        )
    _check_symmetric(q, "diffusion")
    if isinstance(step, bool) or not isinstance(step, Real):
        raise TypeError("step must be a real number")
    h: Number = (
        (step if isinstance(step, Fraction) else Fraction(step))
        if use_exact
        else float(step)
    )
    if not (h > 0 and (use_exact or math.isfinite(cast(float, h)))):
        raise ValueError(f"step must be positive and finite, got {step!r}")
    zero: Number = Fraction(0) if use_exact else 0.0
    block: _Rows = [[zero] * (2 * size) for _ in range(2 * size)]
    for i in range(size):
        for j in range(size):
            block[i][j] = f[i][j] * h
            block[i][size + j] = q[i][j] * h
            block[size + i][size + j] = -f[j][i] * h
    exponential = matrix_exponential(block, exact=use_exact)
    transition: _Rows = [list(row[:size]) for row in exponential[:size]]
    upper: _Rows = [list(row[size:]) for row in exponential[:size]]
    transposed: _Rows = [[transition[j][i] for j in range(size)] for i in range(size)]
    product = _matmul(upper, transposed, use_exact)
    if use_exact:
        noise = product
    else:
        noise = [
            [
                0.5 * (cast(float, product[i][j]) + cast(float, product[j][i]))
                for j in range(size)
            ]
            for i in range(size)
        ]
    return _freeze(transition), _freeze(noise)


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _solve_linear(system: _Rows, rhs: list[Number], exact: bool) -> list[Number]:
    """Solve a square linear system by elimination with partial pivoting.

    Raises:
        ValueError: If a pivot vanishes (exactly, or relative to the largest
            entry of the matrix in floating point).

    References:
        [REF-GOLUB-VANLOAN-2013]. No equation of the registry is evaluated.

    """
    size = len(system)
    rows = [row[:] + [value] for row, value in zip(system, rhs, strict=True)]
    scale = max((_magnitude(value) for row in system for value in row), default=0)
    floor = 0 if exact else size * _EPSILON * cast(float, scale)
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda r: _magnitude(rows[r][column]))
        if _magnitude(rows[pivot_row][column]) <= floor:
            raise ValueError("the linear system is singular")
        if pivot_row != column:
            rows[column], rows[pivot_row] = rows[pivot_row], rows[column]
        pivot = rows[column][column]
        for r in range(column + 1, size):
            if rows[r][column] == 0:
                continue
            ratio = rows[r][column] / pivot
            for k in range(column, size + 1):
                rows[r][k] = rows[r][k] - ratio * rows[column][k]
    solution: list[Number] = [rows[0][0]] * size
    for index in range(size - 1, -1, -1):
        tail = _total(
            [rows[index][k] * solution[k] for k in range(index + 1, size)], exact
        )
        solution[index] = (rows[index][size] - tail) / rows[index][index]
    return solution


@_equation("EQ-LINALG-LTI-003")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 7.6, Algorithm 7.6.2 and pp. 398-400",
    review="locator_checked",
    relation="background",
    note=(
        "Discusses the Lyapunov equation as a special case of the Sylvester "
        "equation. The library uses its own linear-system reduction."
    ),
)
@_source(
    "REF-SARKKA-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "No continuous-time Lyapunov solver or matching equation-based "
        "algorithm was located in this edition."
    ),
)
@_scientific_method(
    "uncertis.solve_continuous_lyapunov",
    operation="numerics.lti.continuous_lyapunov_solve",
)
def solve_continuous_lyapunov(
    drift: Sequence[Sequence[float | Fraction]],
    diffusion: Sequence[Sequence[float | Fraction]],
    *,
    exact: bool = False,
) -> MatrixResult:
    """Return the symmetric solution ``P`` of ``F P + P F' + Q_c = 0``.

    The equation is written as a linear system in the entries ``P_ij`` with
    ``i <= j`` and solved by elimination with partial pivoting.

    Args:
        drift: ``F``, square.
        diffusion: ``Q_c``, symmetric, of the same size.
        exact: Use rational arithmetic.

    Returns:
        ``P`` as rows, symmetric by construction. It is a covariance only
        for a stable ``F`` and a positive semidefinite ``Q_c``; that is not
        checked here.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the shapes do not fit, ``diffusion`` is not
            symmetric, or the equation has no unique solution (two
            eigenvalues of ``F`` sum to zero).

    Equation:
        [EQ-LINALG-LTI-003].

    References:
        [REF-SARKKA-2013], [REF-GOLUB-VANLOAN-2013].

    """
    use_exact = bool(exact)
    f = _square(drift, use_exact, "drift")
    q = _square(diffusion, use_exact, "diffusion")
    size = len(f)
    if len(q) != size:
        raise ValueError(
            f"diffusion has {len(q)} rows, drift has {size}; the sizes must agree"
        )
    _check_symmetric(q, "diffusion")
    pairs = [(i, j) for i in range(size) for j in range(i, size)]
    position = {pair: index for index, pair in enumerate(pairs)}
    zero: Number = Fraction(0) if use_exact else 0.0
    system: _Rows = [[zero] * len(pairs) for _ in pairs]
    rhs: list[Number] = []
    for row, (i, j) in enumerate(pairs):
        # (F P)_ij = sum_k F_ik P_kj and (P F')_ij = sum_k P_ik F_jk.
        for k in range(size):
            first = position[(k, j) if k <= j else (j, k)]
            system[row][first] = system[row][first] + f[i][k]
            second = position[(i, k) if i <= k else (k, i)]
            system[row][second] = system[row][second] + f[j][k]
        rhs.append(-q[i][j])
    try:
        entries = _solve_linear(system, rhs, use_exact)
    except ValueError as error:
        raise ValueError(
            "the Lyapunov equation has no unique solution: two eigenvalues of "
            "the drift sum to zero"
        ) from error
    solution: _Rows = [[zero] * size for _ in range(size)]
    for (i, j), value in zip(pairs, entries, strict=True):
        solution[i][j] = value
        solution[j][i] = value
    return _freeze(solution)


@_equation("EQ-LINALG-LTI-003")
@_source(
    "REF-SARKKA-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The cited edition's discrete-time treatment does not establish this "
        "continuous-time Lyapunov residual."
    ),
)
@_scientific_method(
    "uncertis.lyapunov_residual", operation="numerics.lti.lyapunov_equation_residual"
)
def lyapunov_residual(
    drift: Sequence[Sequence[float | Fraction]],
    diffusion: Sequence[Sequence[float | Fraction]],
    solution: Sequence[Sequence[float | Fraction]],
    *,
    exact: bool = False,
) -> Number:
    """Return the largest absolute entry of ``F P + P F' + Q_c``.

    Args:
        drift: ``F``.
        diffusion: ``Q_c``.
        solution: ``P``.
        exact: Use rational arithmetic.

    Returns:
        The residual; zero for an exact solution in rational arithmetic.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the shapes do not fit.

    Equation:
        [EQ-LINALG-LTI-003].

    References:
        [REF-SARKKA-2013].

    """
    use_exact = bool(exact)
    f = _square(drift, use_exact, "drift")
    q = _square(diffusion, use_exact, "diffusion")
    p = _square(solution, use_exact, "solution")
    size = len(f)
    if len(q) != size or len(p) != size:
        raise ValueError("drift, diffusion and solution must have one size")
    worst: Number = Fraction(0) if use_exact else 0.0
    for i in range(size):
        for j in range(size):
            value = _total(
                [f[i][k] * p[k][j] for k in range(size)]
                + [p[i][k] * f[j][k] for k in range(size)]
                + [q[i][j]],
                use_exact,
            )
            worst = max(worst, _magnitude(value))
    return worst


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
@_source("REF-HIGHAM-2002", where=None, relation="background")
def _semidefinite_defect(matrix: _Rows, exact: bool) -> Number:
    """Return how far a symmetric matrix is from positive semidefinite.

    Symmetric elimination with the largest remaining diagonal entry as the
    pivot. The value returned is zero when every pivot is nonnegative and
    the block left after the last positive pivot vanishes (to the tolerance
    ``64 n eps max|P|`` in floating point), and otherwise the size of the
    violation found.

    References:
        [REF-GOLUB-VANLOAN-2013], [REF-HIGHAM-2002]. No equation of the
        registry is evaluated.

    """
    size = len(matrix)
    work = [row[:] for row in matrix]
    scale = max((_magnitude(value) for row in work for value in row), default=0)
    tolerance: Number = 0 if exact else 64 * size * _EPSILON * cast(float, scale)
    remaining = list(range(size))
    while remaining:
        best = max(remaining, key=lambda index: work[index][index])
        pivot = work[best][best]
        if pivot < -tolerance:
            return -pivot
        if pivot <= tolerance:
            worst = max(_magnitude(work[i][j]) for i in remaining for j in remaining)
            return worst if worst > tolerance else (Fraction(0) if exact else 0.0)
        remaining.remove(best)
        for i in remaining:
            ratio = work[i][best] / pivot
            for j in remaining:
                work[i][j] = work[i][j] - ratio * work[best][j]
    return Fraction(0) if exact else 0.0


@_equation("EQ-LINALG-LTI-003")
@_source(
    "REF-SARKKA-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The cited edition does not give the stationary covariance equation for "
        "the continuous-time diffusion used by this function."
    ),
)
@_scientific_method(
    "uncertis.stationary_covariance",
    operation="numerics.linalg.stationary_covariance_solve",
)
def stationary_covariance(
    drift: Sequence[Sequence[float | Fraction]],
    diffusion: Sequence[Sequence[float | Fraction]],
    *,
    exact: bool = False,
) -> MatrixResult:
    """Return the stationary covariance of ``dx = F x dt + dw``.

    The Lyapunov equation is solved and the solution is accepted only when
    it is positive semidefinite: exactly in rational arithmetic, to the
    tolerance ``64 n eps max|P|`` in floating point. A solution that is not
    is refused, never repaired.

    Args:
        drift: ``F``, square.
        diffusion: ``Q_c``, symmetric, of the same size.
        exact: Use rational arithmetic.

    Returns:
        ``P`` as rows.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the equation has no unique solution, or its solution
            is not positive semidefinite (the drift is not stable or the
            diffusion is not positive semidefinite).

    Equation:
        [EQ-LINALG-LTI-003].

    References:
        [REF-SARKKA-2013].

    """
    use_exact = bool(exact)
    solution = solve_continuous_lyapunov(drift, diffusion, exact=use_exact)
    defect = _semidefinite_defect([list(row) for row in solution], use_exact)
    if defect > 0:
        raise ValueError(
            "the solution of the Lyapunov equation is not positive "
            f"semidefinite (violation {defect!r}): the drift is not stable or "
            "the diffusion is not positive semidefinite, so the system has no "
            "stationary covariance"
        )
    return solution
