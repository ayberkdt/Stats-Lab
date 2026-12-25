"""Linear systems with one matrix and several shifts.

References:
    [REF-PENZL-1999], [REF-LU-WACHSPRESS-1991].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import (
    CSCMatrix,
    CSRMatrix,
    SparseCholeskyFactorization,
    from_dense,
    sparse_cholesky,
    sparse_identity,
)
from uncertis.numerics.matrix_equations._definite import smallest_ratio
from uncertis.numerics.matrix_equations._static import (
    ExchangedFactor,
    Pattern,
    StaticFactor,
)
from uncertis.numerics.matrix_equations.columns import (
    Column,
    Columns,
    gram,
    orthonormal,
    small_solution,
)
from uncertis.numerics.spectral.schur import triangularized

Rows = Sequence[Sequence[float]]
Sparse = CSRMatrix | CSCMatrix


@_equation("EQ-MATEQ-LU-001")
def as_sparse(matrix: Rows | Sparse, name: str) -> CSRMatrix:
    """Return a square matrix in the format of compressed rows.

    References:
        [EQ-MATEQ-LU-001]. No other equation is evaluated.

    """
    if isinstance(matrix, CSCMatrix):
        found: CSRMatrix = matrix.to_csr()
    elif isinstance(matrix, CSRMatrix):
        found = matrix
    else:
        found = from_dense(matrix).to_csr()
    if found.shape[0] != found.shape[1] or not found.shape[0]:
        raise ValueError(f"{name} must be square")
    return found


class ShiftedSystem:
    """Solutions of ``(A + p M) V = W`` for several numbers ``p``.

    The factorization of every shift is kept. ``turned`` selects the transposed
    matrices ``A'`` and ``M'``, which use the same factorizations.

    References:
        [EQ-MATEQ-LU-001]. No other equation is evaluated.

    """

    @_equation("EQ-MATEQ-LU-001")
    def __init__(self, state: Rows | Sparse, mass: Rows | Sparse | None = None) -> None:
        """Store the matrices.

        References:
            [EQ-MATEQ-LU-001]. No other equation is evaluated.

        """
        self.state = as_sparse(state, "the state matrix")
        self.size = self.state.shape[0]
        self.plain = mass is None
        self.mass = (
            sparse_identity(self.size) if mass is None else as_sparse(mass, "mass")
        )
        if self.mass.shape != self.state.shape:
            raise ValueError("the mass matrix does not fit")
        if not self.plain and not self.mass.symmetry_report().symmetric:
            raise ValueError("the mass matrix must be symmetric")
        self.reach = math.sqrt(
            max(self.state.row_norms(1)) * max(self.state.column_norms(1))
        )
        self.weight = max(self.mass.row_norms(1))
        # The number of terms in a row limits the rounding error of a product.
        pointers = (self.state.indptr, self.state.to_csc().indptr, self.mass.indptr)
        self.terms = 4 + max(
            b - a for p in pointers for a, b in zip(p, p[1:], strict=False)
        )
        self.factors: dict[complex, StaticFactor | ExchangedFactor] = {}
        self._pattern: Pattern | None = None
        self._rows: list[list[int]] = []
        self._root: SparseCholeskyFactorization | None = None
        self._lightest: float | None = None
        self.rate: float | None = None
        self.cycle: list[complex] = []

    @_equation("EQ-MATEQ-LU-001")
    def image(self, columns: Sequence[Column], turned: bool = False) -> Columns:
        """Return ``A V`` or ``A' V``.

        References:
            [EQ-MATEQ-LU-001]. No other equation is evaluated.

        """
        product = self.state.rmatvec if turned else self.state.matvec
        return [list(product(c)) for c in columns]

    @_equation("EQ-MATEQ-LU-001")
    def weighted(self, columns: Sequence[Column]) -> Columns:
        """Return ``M V``.

        References:
            [EQ-MATEQ-LU-001]. No other equation is evaluated.

        """
        if self.plain:
            return [list(c) for c in columns]
        return [list(self.mass.matvec(c)) for c in columns]

    @_equation("EQ-MATEQ-LU-001")
    def solve(
        self, shift: complex, columns: Sequence[Column], turned: bool = False
    ) -> tuple[Columns, Columns]:
        """Return real and imaginary parts of ``(A + p M)^(-1) W`` for real ``W``.

        The second part is empty for a real shift.

        Raises:
            ArithmeticError: If the matrix is singular or too close to it.

        References:
            [EQ-MATEQ-LU-001]. No other equation is evaluated.

        """
        factor = self.factors.get(shift)
        if factor is None:
            if self._pattern is None:
                self._pattern = Pattern(self.state, self.mass)
                self._rows = self._pattern.rows()
            try:
                factor = StaticFactor(self._pattern, self._rows, shift)
            except ArithmeticError:
                factor = ExchangedFactor(self.state, self.mass, shift)
            self.factors[shift] = factor
        found = [self._corrected(factor, shift, c, turned) for c in columns]
        if any(v is None for v in found) and isinstance(factor, StaticFactor):
            factor = ExchangedFactor(self.state, self.mass, shift)
            self.factors[shift] = factor
            found = [self._corrected(factor, shift, c, turned) for c in columns]
        real, imaginary = [], []
        for pair in found:
            if pair is None:
                raise ArithmeticError("a shifted matrix is close to a singular one")
            real.append(pair[0])
            imaginary.append(pair[1])
        return real, imaginary if shift.imag else []

    @_equation("EQ-MATEQ-LU-001")
    def _corrected(
        self,
        factor: StaticFactor | ExchangedFactor,
        shift: complex,
        goal: Column,
        turned: bool,
    ) -> tuple[Column, Column] | None:
        """Return a solution that is improved with its residual, or nothing.

        References:
            [EQ-MATEQ-LU-001]. No other equation is evaluated.

        """
        size = math.hypot(*goal)
        x, y = _split(factor.solve(goal, turned), shift)
        for _ in range(3):
            rest = self._gap(shift, goal, x, y, turned)
            gap = math.hypot(*(p for v in rest for p in (v.real, v.imag)))
            if gap <= 1e-12 * size:
                break
            more = _split(factor.solve(rest, turned), shift)
            x = [a + b for a, b in zip(x, more[0], strict=True)]
            y = [a + b for a, b in zip(y, more[1], strict=True)]
        else:
            if not gap <= 1e-6 * size:
                return None
        return x, y

    @_equation("EQ-MATEQ-LU-001")
    def _gap(
        self, shift: complex, goal: Column, x: Column, y: Column, turned: bool
    ) -> list[complex]:
        """Return ``w - (A + p M) v`` for ``v = x + i y``.

        References:
            [EQ-MATEQ-LU-001]. No other equation is evaluated.

        """
        a, b = shift.real, shift.imag
        first, heavy = self.image([x], turned)[0], self.weighted([x])[0]
        if not b:
            return [w - p - a * q for w, p, q in zip(goal, first, heavy, strict=True)]
        second, other = self.image([y], turned)[0], self.weighted([y])[0]
        return [
            complex(w - p - a * q + b * s, -r - a * s - b * q)
            for w, p, q, r, s in zip(goal, first, heavy, second, other, strict=True)
        ]

    @_equation("EQ-MATEQ-ADI-002")
    @_source("REF-PENZL-1999", where=None, relation="background")
    def poles(
        self, start: Sequence[Column], turned: bool, steps: tuple[int, int] = (10, 10)
    ) -> list[complex]:
        """Return approximate eigenvalues of ``M^(-1) A`` from both ends.

        The space holds products with the inverse of ``A`` and with ``A`` itself.

        References:
            [EQ-MATEQ-ADI-002], [REF-PENZL-1999]. No other equation is evaluated.

        """
        basis = orthonormal(start)
        fresh = list(basis)
        for _ in range(steps[0]):
            fresh = self.solve(0j, self.weighted(fresh), turned)[0]
            count = len(basis)
            orthonormal(fresh, basis)
            fresh = basis[count:]
            if not fresh:
                break
        fresh = orthonormal(start)
        for _ in range(steps[1]):
            fresh = self.image(fresh, turned)
            fresh = self.lightened(fresh)
            count = len(basis)
            orthonormal(fresh, basis)
            fresh = basis[count:]
            if not fresh:
                break
        return self.projected(basis, self.image(basis, turned))

    @_equation("EQ-MATEQ-ADI-002")
    def projected(self, basis: Columns, moved: Columns) -> list[complex]:
        """Return the eigenvalues of a matrix with the images ``moved`` in a space.

        References:
            [EQ-MATEQ-ADI-002]. No other equation is evaluated.

        """
        small = gram(basis, moved)
        if not self.plain:
            weights = gram(basis, self.weighted(basis))
            columns = zip(*small, strict=True)
            small = [
                list(row)
                for row in zip(
                    *(small_solution(weights, list(c)) for c in columns), strict=True
                )
            ]
        form = triangularized([[complex(v) for v in row] for row in small])[0]
        return [form[k][k] for k in range(len(form))]

    @_equation("EQ-MATEQ-LU-001")
    def lightened(self, columns: Sequence[Column]) -> Columns:
        """Return ``M^(-1) W``.

        References:
            [EQ-MATEQ-LU-001]. No other equation is evaluated.

        """
        if self.plain:
            return [list(c) for c in columns]
        if self._root is None:
            self._root = sparse_cholesky(self.mass, "min_degree")
            if not self._root.converged:
                raise ValueError("the mass matrix must be positive definite")
        return [self._root.solve(c) for c in columns]

    @_equation("EQ-MATEQ-LU-001")
    def lightest(self) -> float:
        """Return a lower bound of the smallest eigenvalue of ``M``.

        References:
            [EQ-MATEQ-LU-001]. No other equation is evaluated.

        """
        if self._lightest is None:
            if self.plain:
                self._lightest = 1.0
            else:
                diagonal = self.mass.diagonal()
                rows = self.mass.row_norms(1)
                # The theorem of Gershgorin is enough for most mass matrices.
                bound = min(2.0 * d - r for d, r in zip(diagonal, rows, strict=True))
                if bound <= 1e-3 * min(diagonal):
                    bound = smallest_ratio(self.mass)
                self._lightest = bound * (1.0 - 1e-12)
        return self._lightest


@_equation("EQ-MATEQ-LU-001")
def _split(vector: Sequence[complex], shift: complex) -> tuple[Column, Column]:
    """Return the real and the imaginary part of a solution.

    References:
        [EQ-MATEQ-LU-001]. No other equation is evaluated.

    """
    if not shift.imag:
        return [v.real for v in vector], []
    return [v.real for v in vector], [v.imag for v in vector]


@_equation("EQ-MATEQ-ADI-002")
@_source("REF-WACHSPRESS-1988", where=None, relation="background")
@_source("REF-PENZL-1999", where=None, relation="background")
def shift_cycle(values: Sequence[complex], count: int, goal: float) -> list[complex]:
    """Return numbers in the left half-plane that damp a set of eigenvalues.

    For real eigenvalues these are the best numbers for the interval between them
    if ``count`` is a power of two. Otherwise they are chosen from the set, each one
    where the product of the factors so far is largest. More than ``count`` are used if
    that lowers the cost of reducing the remainder by ``goal``. Of a pair of complex
    numbers only the one with a positive imaginary part is returned; it stands for both.

    References:
        [EQ-MATEQ-ADI-002], [REF-WACHSPRESS-1988], [REF-PENZL-1999]. No other equation
        is evaluated.

    """
    stable = [v for v in values if v.real < 0.0]
    if not stable:
        raise ValueError(
            "no stable eigenvalue was found; the matrix has to be stable for this "
            "equation"
        )
    if all(abs(v.imag) <= 1e-8 * abs(v) for v in stable):
        sizes = [-v.real for v in stable]
        return [complex(-p) for p in _interval(min(sizes), max(sizes), count)]
    # An eigenvalue that is nearly real counts as real, and others stand for pairs.
    candidates = list(
        dict.fromkeys(
            complex(v.real)
            if abs(v.imag) <= 1e-6 * abs(v)
            else complex(v.real, abs(v.imag))
            for v in stable
        )
    )
    first = min(candidates, key=lambda p: max(_damping(p, v) for v in candidates))
    chosen = [first]
    left = [_damping(first, v) for v in candidates]
    best, cost = 1, math.inf
    while True:
        used = sum(2 if p.imag else 1 for p in chosen)
        worst = max(left)
        # One factorization costs about as much as ten solutions.
        rounds = 1.0 if worst <= goal else math.log(goal) / math.log(worst)
        price = len(chosen) * (1.0 + 0.1 * rounds) if worst < 1.0 else math.inf
        if price < cost or used <= count:
            best, cost = len(chosen), price
        if len(chosen) >= min(len(candidates), 8 * count) or worst <= goal:
            return chosen[:best]
        chosen.append(candidates[left.index(worst)])
        left = [
            x * _damping(chosen[-1], v) for x, v in zip(left, candidates, strict=True)
        ]


@_equation("EQ-MATEQ-ADI-002")
def reused_cycle(
    system: ShiftedSystem, values: Sequence[complex], count: int, goal: float
) -> list[complex]:
    """Return the shifts of an earlier equation if they are nearly as good as new ones.

    Their factorizations are there already.

    References:
        [EQ-MATEQ-ADI-002]. No other equation is evaluated.

    """
    fresh = shift_cycle(values, count, goal)
    stable = [v for v in values if v.real < 0.0]

    @_equation("EQ-MATEQ-ADI-002")
    def worst(cycle: Sequence[complex]) -> float:
        """Return the largest factor of one round for the given eigenvalues.

        References:
            [EQ-MATEQ-ADI-002]. No other equation is evaluated.

        """
        return max(math.prod(_damping(p, v) for p in cycle) for v in stable)

    if system.cycle and worst(system.cycle) <= max(worst(fresh) ** 0.7, goal):
        return system.cycle
    system.cycle = fresh
    return fresh


@_equation("EQ-MATEQ-ADI-002")
def _damping(shift: complex, value: complex) -> float:
    """Return the factor of one step, or of the pair, for an eigenvalue.

    References:
        [EQ-MATEQ-ADI-002]. No other equation is evaluated.

    """
    found = abs((value - shift.conjugate()) / (value + shift))
    if not shift.imag:
        return found
    return found * abs((value - shift) / (value + shift.conjugate()))


@_equation("EQ-MATEQ-ADI-002")
@_source("REF-LU-WACHSPRESS-1991", where=None, relation="background")
def _interval(low: float, high: float, count: int) -> list[float]:
    """Return the numbers of Wachspress for an interval, a power of two of them.

    With ``low`` and ``high`` replaced by their geometric and arithmetic means the
    problem has half as many numbers.

    References:
        [EQ-MATEQ-ADI-002], [REF-LU-WACHSPRESS-1991]. No other equation is evaluated.

    """
    levels = max(0, round(math.log2(count)))
    pairs = [(low, high)]
    for _ in range(levels):
        a, b = pairs[-1]
        pairs.append((math.sqrt(a * b), 0.5 * (a + b)))
    found = [math.sqrt(pairs[-1][0] * pairs[-1][1])]
    for a, b in pairs[-2::-1]:
        product = a * b
        found = [
            v
            for x in found
            for r in (x + math.sqrt(max(x * x - product, 0.0)),)
            for v in (r, product / r)
        ]
    return sorted(found)
