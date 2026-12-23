"""The inverse of a Kronecker sum as a short sum of Kronecker products.

``A = A_1 + ... + A_d``, every part acting on its own index, is the matrix of a
Laplace operator on a box and of many other problems without coupling. Its inverse is
no Kronecker product, but ``1/x`` is nearly a short sum of exponentials, and the
exponential of a sum of commuting parts is a product:

``A^(-1) ~ sum_j w_j exp(-t_j A_1) x ... x exp(-t_j A_d)``.

The error of the sum for the numbers ``x`` between the smallest and the largest
eigenvalue is known in closed form ([EQ-TEN-EXP-001]), and it is the error of the
matrix ([EQ-TEN-EXP-002]). This makes a direct solver with an error bound that does
not contain the condition number, and a preconditioner for problems with coupling.

Main entry points:
    ``exponential_sum``: weights and exponents for ``1/x`` with a proved error.
    ``invert_kronecker_sum``: the inverse with its error bound.

Assumptions:
    The parts are symmetric, the sum is positive definite.

Common pitfalls:
    - The bounds cover the approximation of ``1/x`` and every truncation. Rounding
      errors of the small eigenvalue problems grow with the ratio of the eigenvalues;
      they enter with an allowance, not with a proof.

References:
    [EQ-TEN-EXP-001], [EQ-TEN-EXP-002], [REF-GRASEDYCK-2004],
    [REF-BEYLKIN-MONZON-2005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.tensor._kernels import active_kernels
from uncertis.numerics.tensor.matrix import TensorMatrix
from uncertis.numerics.tensor.train import TensorTrain

__all__ = [
    "ExponentialSum",
    "SeparableInverse",
    "SeparableSolution",
    "exponential_sum",
    "invert_kronecker_sum",
]

Rows = Sequence[Sequence[float]]
Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ExponentialSum:
    """``1/x ~ sum_j w_j exp(-t_j x)`` for ``1 <= x <= ratio``.

    Attributes:
        weights: ``w_j``, all positive.
        exponents: ``t_j``, all positive.
        ratio: The upper end of the range.
        error: A bound of ``|1 - x sum_j w_j exp(-t_j x)|`` on the whole range.

    References:
        [EQ-TEN-EXP-001].

    """

    weights: Vector
    exponents: Vector
    ratio: float
    error: float

    @_equation("EQ-TEN-EXP-001")
    def __call__(self, x: float) -> float:
        """Return the value of the sum.

        References:
            [EQ-TEN-EXP-001].

        """
        return math.fsum(
            w * math.exp(-t * x)
            for w, t in zip(self.weights, self.exponents, strict=True)
        )


@_equation("EQ-TEN-EXP-001")
@_source("REF-GRASEDYCK-2004", where=None, relation="background")
@_source("REF-BEYLKIN-MONZON-2005", where=None, relation="background")
def exponential_sum(ratio: float, tolerance: float = 1e-8) -> ExponentialSum:
    """Approximate ``1/x`` on ``[1, ratio]`` by exponentials.

    ``1/x`` is the integral of ``exp(s - x e^s)`` over all real ``s``. The trapezoidal
    rule converges exponentially for it, with an error that Poisson's formula gives in
    closed form. The terms for very small exponents are joined into one.

    Args:
        ratio: Upper end of the range, at least one.
        tolerance: Largest relative error, between ``1e-14`` and one.

    Returns:
        The sum with its proved error. The number of terms grows with the logarithms
        of the ratio and of the tolerance.

    Raises:
        ValueError: If an argument is out of range.

    Equation:
        [EQ-TEN-EXP-001].

    References:
        [EQ-TEN-EXP-001], [REF-GRASEDYCK-2004], [REF-BEYLKIN-MONZON-2005].

    """
    if not 1.0 <= ratio < math.inf:
        raise ValueError("ratio must be at least one and finite")
    if not 1e-14 <= tolerance < 1.0:
        raise ValueError("tolerance must lie between 1e-14 and one")
    low, high = 0.05, 4.0
    for _ in range(60):
        h = 0.5 * (low + high)
        low, high = (h, high) if _aliasing(h) <= 0.5 * tolerance else (low, h)
    h = low
    last = math.ceil(math.log(math.log(4.0 / tolerance)) / h)
    # The joined terms have an error that grows with the cube of their exponents.
    unit = 0.5 * _spread(1.0, h)
    first = math.floor((math.log(0.25 * tolerance / unit) / 3.0 - math.log(ratio)) / h)
    first = min(first, last)
    exponents = [math.exp(k * h) for k in range(first, last + 1)]
    weights = [h * t for t in exponents]
    front = exponents[0]
    mass = h * front / math.expm1(h)
    exponents.insert(0, h * front**2 / math.expm1(2.0 * h) / mass)
    weights.insert(0, mass)
    error = math.fsum(
        (
            _aliasing(h),
            math.exp(-exponents[-1]),
            0.5 * _spread(front * ratio, h),
        )
    )
    return ExponentialSum(tuple(weights), tuple(exponents), float(ratio), error)


@_equation("EQ-TEN-EXP-001")
def _aliasing(h: float) -> float:
    """Return the relative error of the trapezoidal rule without its cuts.

    References:
        [EQ-TEN-EXP-001]. ``2 sum_m |Gamma(1 + 2 pi i m / h)|``.

    """
    total = 0.0
    for m in range(1, 200):
        y = 2.0 * math.pi**2 * m / h
        # sqrt(y / sinh(y)) without overflow
        term = 2.0 * math.sqrt(2.0 * y / -math.expm1(-2.0 * y)) * math.exp(-0.5 * y)
        total += term
        if term <= 1e-18 * total:
            break
    return total


@_equation("EQ-TEN-EXP-001")
def _spread(front: float, h: float) -> float:
    """Return the weighted variance of the exponents that are joined.

    References:
        [EQ-TEN-EXP-001]. Geometric series below the exponent ``front``.

    """
    first, second, third = (h * front**j / math.expm1(j * h) for j in (1, 2, 3))
    return max(0.0, third - second**2 / first)


@dataclass(frozen=True, slots=True)
class SeparableSolution:
    """A solution with a bound of its error.

    Attributes:
        solution: The train ``y``.
        relative_error: A bound of ``|x - y| / |y|`` for the exact solution ``x``. The
            norm is Euclidean, or ``sqrt(x'Mx)`` with the product ``M`` of the mass
            matrices.
        limited: Bonds at which a rank limit made the error larger. The bound
            contains this part too.

    References:
        [EQ-TEN-EXP-002].

    """

    solution: TensorTrain
    relative_error: float
    limited: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SeparableInverse:
    """The inverse of a Kronecker sum, up to a known relative error.

    Attributes:
        sum: The approximation of ``1/x`` for the scaled eigenvalues.
        smallest: Smallest eigenvalue of the sum.
        largest: Largest eigenvalue of the sum.
        rounding: Allowance for the rounding errors of the eigenvalues, relative to
            the smallest one.
        bases: For every index the matrix ``V`` with ``V'M V = 1`` whose columns are
            the eigenvectors.
        eigenvalues: The eigenvalues that belong to them.

    References:
        [EQ-TEN-EXP-002].

    """

    sum: ExponentialSum = field(repr=False)
    smallest: float
    largest: float
    rounding: float
    bases: tuple[tuple[Vector, ...], ...] = field(repr=False)
    eigenvalues: tuple[Vector, ...] = field(repr=False)

    @property
    @_equation("EQ-TEN-EXP-002")
    def error(self) -> float:
        """Return a bound of ``|x - B b| / |x|`` for ``A x = b`` and the inverse ``B``.

        The norm is Euclidean. With mass matrices it is ``sqrt(x'Mx)`` with their
        product ``M``. The bound is the proved one of the exponential sum plus
        :attr:`rounding`.

        References:
            [EQ-TEN-EXP-002].

        """
        return self.sum.error + self.rounding

    @property
    @_equation("EQ-TEN-EXP-002")
    def terms(self) -> int:
        """Return the number of Kronecker products.

        References:
            [EQ-TEN-EXP-002]. No equation is evaluated.

        """
        return len(self.sum.weights)

    @_equation("EQ-TEN-EXP-002")
    def _factors(self) -> list[list[list[float]]]:
        """Return ``exp(-t_j l)`` for all terms, indices and eigenvalues ``l``.

        The smallest eigenvalue of every part is taken out, so that no factor is
        larger than one; the weights contain what was taken out.

        References:
            [EQ-TEN-EXP-002].

        """
        lows = [min(values) for values in self.eigenvalues]
        found = []
        for w, t in zip(self.sum.weights, self.sum.exponents, strict=True):
            rate = t / self.smallest
            # The smallest eigenvalue of the sum is exactly the sum of the lows.
            parts = [
                [math.exp(-rate * (v - low)) for v in values]
                for low, values in zip(lows, self.eigenvalues, strict=True)
            ]
            front = w / self.smallest * math.exp(-t)
            parts[0] = [front * v for v in parts[0]]
            found.append(parts)
        return found

    @_equation("EQ-TEN-EXP-002")
    @_equation("EQ-TEN-TT-002")
    def matrix(self, tolerance: float | None = None) -> TensorMatrix:
        """Return the inverse in train form.

        Args:
            tolerance: Allowed relative error of a truncation, in the Frobenius norm
                of the matrix in the eigenbasis. ``None`` keeps one rank per term.

        Returns:
            The matrix. After a truncation it is still a good preconditioner, but
            :attr:`error` does not hold for it any more.

        References:
            [EQ-TEN-EXP-002], [EQ-TEN-TT-002]. The truncation works on the diagonal in
            the eigenbasis.

        """
        table: TensorTrain | None = None
        for parts in self._factors():
            term = TensorTrain.from_vectors(parts)
            table = term if table is None else table + term
            if tolerance is not None and max(table.ranks, default=1) > 24:
                table = table.round(0.1 * tolerance)
        if table is None:  # pragma: no cover - there is always a term
            raise RuntimeError("an exponential sum has no terms")
        if tolerance is not None:
            table = table.round(tolerance)
        front = TensorMatrix.kronecker_product(self.bases)
        found: TensorMatrix = front @ TensorMatrix.diagonal(table) @ front.transposed()
        return found

    @_equation("EQ-TEN-EXP-002")
    @_equation("EQ-TEN-TT-002")
    def solve(
        self, right: TensorTrain, tolerance: float = 1e-10, max_rank: int | None = None
    ) -> SeparableSolution:
        """Solve ``A x = b`` directly, with a bound of the error.

        Args:
            right: The right-hand side ``b``.
            tolerance: Allowed relative error of the truncations, in addition to
                :attr:`error`.
            max_rank: Largest rank, or ``None``.

        Returns:
            The solution and the bound, which contains :attr:`error` and all
            truncations.

        Raises:
            ValueError: If the shape does not fit.

        Equation:
            [EQ-TEN-EXP-002].

        References:
            [EQ-TEN-EXP-002], [EQ-TEN-TT-002]. The errors of the partial sums are
            added.

        """
        if right.shape != tuple(map(len, self.eigenvalues)):
            raise ValueError("the shape of the right side does not fit")
        front = TensorMatrix.kronecker_product(self.bases)
        moved: TensorTrain = front.transposed() @ right
        lost, limited = 0.0, set[int]()
        total: TensorTrain | None = None
        for parts in self._factors():
            term = _scaled_by(moved, parts)
            report = (term if total is None else total + term).truncated(
                0.1 * tolerance, max_rank
            )
            lost += report.error
            limited.update(report.limited)
            total = report.train
        if total is None:  # pragma: no cover - there is always a term
            raise RuntimeError("an exponential sum has no terms")
        size = total.norm
        # |x - y| <= e |x| + lost and |x| <= |x - y| + |y|
        bound = (self.error * size + lost) / (1.0 - self.error)
        solution: TensorTrain = front @ total
        return SeparableSolution(
            solution=solution,
            relative_error=bound / size if size else 0.0,
            limited=tuple(sorted(limited)),
        )


@_equation("EQ-TEN-TT-001")
def _scaled_by(train: TensorTrain, vectors: Sequence[Sequence[float]]) -> TensorTrain:
    """Return the table with every entry multiplied by one factor per index.

    References:
        [EQ-TEN-TT-001]. The ranks do not change.

    """
    return TensorTrain(
        [
            [
                [[f * v for v in row] for row in m]
                for f, m in zip(own, core, strict=True)
            ]
            for own, core in zip(vectors, train.cores, strict=True)
        ]
    )


@_equation("EQ-TEN-EXP-002")
@_equation("EQ-TEN-EXP-001")
@_source("REF-GRASEDYCK-2004", where=None, relation="background")
def invert_kronecker_sum(
    matrices: Sequence[Rows],
    masses: Sequence[Rows] | None = None,
    *,
    tolerance: float = 1e-8,
) -> SeparableInverse:
    """Return the inverse of ``A_1 + ... + A_d`` as a sum of Kronecker products.

    Args:
        matrices: One symmetric matrix per index. A single one may be indefinite; the
            sum must be positive definite.
        masses: Symmetric positive definite matrices at the other indices, as in
            :meth:`~uncertis.numerics.tensor.TensorMatrix.kronecker_sum`.
        tolerance: Largest relative error of the solutions.

    Returns:
        The inverse with its error bound.

    Raises:
        ValueError: If a matrix is not symmetric or the sum is not positive definite.

    Equation:
        [EQ-TEN-EXP-002].

    References:
        [EQ-TEN-EXP-002], [EQ-TEN-EXP-001], [REF-GRASEDYCK-2004].

    """
    if not matrices or (masses is not None and len(masses) != len(matrices)):
        raise ValueError("one matrix per index is needed")
    bases, eigenvalues = [], []
    for k, a in enumerate(matrices):
        basis, values = _eigenbasis(a, None if masses is None else masses[k])
        bases.append(basis)
        eigenvalues.append(values)
    smallest = math.fsum(min(v) for v in eigenvalues)
    largest = math.fsum(max(v) for v in eigenvalues)
    size = math.fsum(max(map(abs, v)) for v in eigenvalues)
    if not smallest > 1e-13 * size:
        raise ValueError("the sum of the matrices is not positive definite")
    return SeparableInverse(
        sum=exponential_sum(max(1.0, largest / smallest), tolerance),
        smallest=smallest,
        largest=largest,
        rounding=8.0 * max(map(len, matrices)) * 2.0**-52 * size / smallest,
        bases=tuple(bases),
        eigenvalues=tuple(eigenvalues),
    )


@_equation("EQ-TEN-EXP-002")
@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _eigenbasis(a: Rows, mass: Rows | None) -> tuple[tuple[Vector, ...], Vector]:
    """Return ``V`` and ``l`` with ``A V = M V diag(l)`` and ``V'M V = 1``.

    Raises:
        ValueError: If a matrix is not symmetric, or the mass not positive definite.

    References:
        [EQ-TEN-EXP-002], [REF-GOLUB-VANLOAN-2013]. The mass matrix is reduced to the
        identity by its own eigenvectors.

    """
    kernels = active_kernels()
    n = len(a)
    for m in (a, mass or a):
        size = max(max(map(abs, row)) for row in m)
        if len(m) != n or any(
            len(m[i]) != n or abs(m[i][j] - m[j][i]) > 1e-12 * size
            for i in range(n)
            for j in range(i)
        ):
            raise ValueError("the matrices of a Kronecker sum must be symmetric")
    block = kernels.matrix([float(v) for row in a for v in row], n)
    front = None
    if mass is not None:
        values, vectors = kernels.eigh(
            kernels.matrix([float(v) for row in mass for v in row], n)
        )
        if not min(values) > 1e-14 * max(values):
            raise ValueError("a mass matrix is not positive definite")
        front = kernels.times_columns(vectors, [v**-0.5 for v in values])
        block = kernels.product(kernels.turned(front), kernels.product(block, front))
    values, vectors = kernels.eigh(block)
    if front is not None:
        vectors = kernels.product(front, vectors)
    numbers = kernels.numbers(vectors)
    rows = tuple(tuple(numbers[r * n : (r + 1) * n]) for r in range(n))
    return rows, tuple(values)
