"""Normal laws around a rotation or a pose, their products and their fusion.

``X = m exp(v)`` with a normal vector ``v`` is the usual description of an uncertain
pose: the mean ``m`` is a pose, and the covariance belongs to a small motion in the body
frame. This law is not normal in any coordinates of the pose itself. The well-known
banana of a robot that drives straight on with an uncertain heading is such a law,
exactly.

The product of two uncertain poses has again a mean and a covariance. Its logarithm is a
series of brackets, and the moments of a series of brackets of normal vectors are known.
The formula of the second order uses the adjoint matrix only. That of the fourth order
adds the products of two brackets and a small shift of the mean ([EQ-DIR-NORMAL-002]).

Main entry points:
    ``GroupNormal``: density, samples, products, images of points.
    ``fuse``: the law that several independent estimates of one element give together,
        with a test whether they agree.

Assumptions:
    The vector ``v`` is normal with mean zero. Products need independent factors.

Reference measure:
    The Haar measure that is the volume of the vectors near the identity. For motions it
    is the same from the left and from the right.

Common pitfalls:
    - The covariance belongs to the body frame of the mean. ``base_covariance`` returns
      the one for errors in the base frame.
    - For a standard deviation of the rotation above about half a radian the formulas of
      any order are poor. The Fourier series of
      :class:`~uncertis.numerics.lie.RotationFunction` are right there.

References:
    [EQ-DIR-NORMAL-001], [EQ-DIR-NORMAL-002], [EQ-DIR-NORMAL-003],
    [REF-BARFOOT-FURGALE-2014], [REF-WANG-CHIRIKJIAN-2008], [REF-CHIRIKJIAN-2012].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_real
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics import gaussian_moments_of_map, taylor_expand
from uncertis.numerics.lie import GroupElement, LieGroup, intrinsic_mean
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    add,
    as_matrix,
    cholesky,
    cholesky_semidefinite,
    inverse_spd,
    matmul,
    matvec,
    solve_lower,
    solve_spd,
    symmetrize,
    transpose,
)
from uncertis.stats.distributions import ChiSquare

__all__ = ["FusedNormal", "GroupNormal", "fuse"]


@dataclass(frozen=True)
class GroupNormal:
    """The law of ``m exp(v)`` with a normal vector ``v`` in the body frame.

    Reference measure: the Haar measure that is the volume of ``v`` near the identity.

    Args:
        mean: The element ``m``.
        covariance: The covariance matrix of ``v``, in the order of the vectors of the
            group: rotations first.

    Raises:
        ValueError: If the matrix has another size or a negative eigenvalue.

    References:
        [EQ-DIR-NORMAL-001], [REF-BARFOOT-FURGALE-2014], [REF-CHIRIKJIAN-2012].

    """

    mean: GroupElement
    covariance: Matrix

    @_equation("EQ-DIR-NORMAL-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-DIR-NORMAL-001]. No other equation is evaluated.

        """
        c = as_matrix(self.covariance, name="covariance", square=True)
        if len(c) != self.group.dimension:
            raise ValueError(
                f"the covariance of {self.group.name} has {self.group.dimension} rows"
            )
        object.__setattr__(self, "covariance", symmetrize(c))
        object.__setattr__(self, "_root", cholesky_semidefinite(self.covariance))

    @property
    @_equation("EQ-DIR-NORMAL-001")
    def group(self) -> LieGroup:
        """Return the group of the mean.

        References:
            [EQ-DIR-NORMAL-001]. No other equation is evaluated.

        """
        return self.mean.group

    @_equation("EQ-DIR-NORMAL-001")
    def base_covariance(self) -> Matrix:
        """Return the covariance of ``u`` in ``X = exp(u) m``, seen from the base.

        References:
            [EQ-DIR-NORMAL-001]. No other equation is evaluated.

        """
        return _turned(self.mean.adjoint(), self.covariance)

    @_equation("EQ-DIR-NORMAL-001")
    @_source("REF-CHIRIKJIAN-2012", where=None, relation="background")
    def log_density(self, element: GroupElement, *, turns: int = 1) -> float:
        """Return the logarithm of the density.

        Args:
            element: An element of the group.
            turns: Full turns that are added to the rotation on its way from the mean.
                They matter only for very wide laws.

        Raises:
            ValueError: If the covariance is singular.

        References:
            [EQ-DIR-NORMAL-001], [REF-CHIRIKJIAN-2012].

        """
        lower = cholesky(self.covariance)
        constant = 0.5 * self.group.dimension * math.log(2.0 * math.pi)
        constant += math.fsum(math.log(lower[i][i]) for i in range(len(lower)))
        parts = []
        for v in self.mean.between(element).logs(turns):
            volume = self.group.jacobian_determinant(v)
            if volume > 0.0:
                white = solve_lower(lower, tuple(v))
                square = math.fsum(w * w for w in white)
                parts.append(-0.5 * square - math.log(volume))
        if not parts:
            return math.inf
        top = max(parts)
        return top + math.log(math.fsum(math.exp(p - top) for p in parts)) - constant

    @_equation("EQ-DIR-NORMAL-001")
    def sample(self, count: int, seed: int | RandomStream) -> tuple[GroupElement, ...]:
        """Return independent elements.

        References:
            [EQ-DIR-NORMAL-001]. No other equation is evaluated.

        """
        if count < 1:
            raise ValueError("count must be positive")
        gauss = resolve_stream(seed).generator().gauss
        n = self.group.dimension
        root: Matrix = self._root  # type: ignore[attr-defined]
        return tuple(
            self.mean.plus(matvec(root, tuple(gauss(0.0, 1.0) for _ in range(n))))
            for _ in range(count)
        )

    @_equation("EQ-DIR-NORMAL-001")
    def inverse(self) -> GroupNormal:
        """Return the law of the inverse element; it is exact.

        References:
            [EQ-DIR-NORMAL-001]. No other equation is evaluated.

        """
        return GroupNormal(self.mean.inverse(), self.base_covariance())

    @_equation("EQ-DIR-NORMAL-001")
    def moved(
        self, left: GroupElement | None = None, right: GroupElement | None = None
    ) -> GroupNormal:
        """Return the law of ``left X right`` for fixed elements; it is exact.

        References:
            [EQ-DIR-NORMAL-001]. No other equation is evaluated.

        """
        mean, covariance = self.mean, self.covariance
        if left is not None:
            mean = left @ mean
        if right is not None:
            mean = mean @ right
            covariance = _turned(right.inverse().adjoint(), covariance)
        return GroupNormal(mean, covariance)

    @_equation("EQ-DIR-NORMAL-002")
    @_source("REF-BARFOOT-FURGALE-2014", where=None, relation="background")
    @_source("REF-WANG-CHIRIKJIAN-2008", where=None, relation="background")
    def product(self, other: GroupNormal, *, order: int = 4) -> GroupNormal:
        """Return mean and covariance of ``X Y`` for independent ``X`` and ``Y``.

        Args:
            other: The law of ``Y``.
            order: ``2`` or ``4``: the powers of the standard deviations that are right.

        References:
            [EQ-DIR-NORMAL-002], [REF-BARFOOT-FURGALE-2014], [REF-WANG-CHIRIKJIAN-2008].

        """
        if other.group != self.group:
            raise ValueError("the laws belong to different groups")
        if order not in (2, 4):
            raise ValueError("order must be 2 or 4")
        mean = self.mean @ other.mean
        # X Y = m_1 m_2 exp(x) exp(y) with x = Ad(m_2^(-1)) v_1 and y = v_2.
        first = _turned(other.mean.inverse().adjoint(), self.covariance)
        second = other.covariance
        total = add(first, second)
        if order == 4:
            shift, extra = _fourth_order(_brackets(self.group), first, second)
            mean = mean.plus(shift)
            total = add(total, extra)
        return GroupNormal(mean, total)

    @_equation("EQ-DIR-NORMAL-002")
    def relative(self, other: GroupNormal, *, order: int = 4) -> GroupNormal:
        """Return mean and covariance of ``X^(-1) Y`` for independent ``X`` and ``Y``.

        References:
            [EQ-DIR-NORMAL-002]. No other equation is evaluated.

        """
        return self.inverse().product(other, order=order)

    @_equation("EQ-DIR-NORMAL-003")
    @_source("REF-BARFOOT-FURGALE-2014", where=None, relation="background")
    def image(self, point: Sequence[float], *, order: int = 2) -> tuple[Vector, Matrix]:
        """Return mean and covariance of the image of a fixed point.

        Args:
            point: Coordinates in the body.
            order: Order of the Taylor polynomial of the image in the vector ``v``.

        References:
            [EQ-DIR-NORMAL-003], [REF-BARFOOT-FURGALE-2014].

        """
        polynomial = taylor_expand(
            lambda v: self.mean.plus(v).act(tuple(point)),
            (0.0,) * self.group.dimension,
            order,
        )
        found = gaussian_moments_of_map(polynomial, self.covariance)
        return (
            tuple(float(v) for v in found.mean),
            tuple(tuple(float(v) for v in row) for row in found.covariance),
        )

    @classmethod
    @_equation("EQ-LIE-MEAN-001")
    @_source("REF-PENNEC-ARSIGNY-2013", where=None, relation="background")
    def fit(
        cls, elements: Sequence[GroupElement], weights: Sequence[float] | None = None
    ) -> GroupNormal:
        """Return the law with the intrinsic mean and covariance of some elements.

        The covariance is the mean of the products, without a correction for the number
        of elements.

        Raises:
            ArithmeticError: If the mean was not found.

        References:
            [EQ-LIE-MEAN-001], [REF-PENNEC-ARSIGNY-2013].

        """
        found = intrinsic_mean(elements, weights)
        if not found.converged:
            raise ArithmeticError("the mean of the elements was not found")
        return cls(found.element, found.covariance)


@dataclass(frozen=True)
class FusedNormal:
    """One law for an element that was estimated several times.

    Args:
        law: Most likely element with the covariance of its error.
        statistic: Sum of the squared distances of the estimates from it, measured with
            their covariances.
        degrees_of_freedom: Number of coordinates that the estimates give too many.
        p_value: Probability of a larger statistic if all covariances are right.
        iterations: Number of steps.
        converged: Whether the last step was small.

    References:
        [EQ-DIR-NORMAL-004], [REF-BARFOOT-FURGALE-2014].

    """

    law: GroupNormal
    statistic: float
    degrees_of_freedom: int
    p_value: float
    iterations: int
    converged: bool


@_equation("EQ-DIR-NORMAL-004")
@_source("REF-BARFOOT-FURGALE-2014", where=None, relation="background")
def fuse(
    estimates: Sequence[GroupNormal],
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 50,
) -> FusedNormal:
    """Return the most likely element for independent estimates.

    The method of Gauss and Newton with the exact Jacobian of the logarithm is used.

    Args:
        estimates: Laws with covariances that are not singular.
        tolerance: Largest last step in standard deviations of the result.
        max_iterations: Largest number of steps.

    Returns:
        The result. A small ``p_value`` says that the estimates contradict each other.

    Raises:
        ValueError: If the estimates belong to different groups or a covariance is
            singular.

    References:
        [EQ-DIR-NORMAL-004], [REF-BARFOOT-FURGALE-2014].

    """
    if not estimates:
        raise ValueError("at least one estimate is needed")
    positive_real(tolerance, "tolerance")
    group = estimates[0].group
    if any(e.group != group for e in estimates):
        raise ValueError("the estimates belong to different groups")
    weights = [inverse_spd(e.covariance) for e in estimates]
    # Start with the most precise estimate.
    start = min(
        range(len(estimates)), key=lambda i: sum(_diagonal(estimates[i].covariance))
    )
    place = estimates[start].mean
    n = group.dimension
    converged = False
    count = 0
    for step in range(1, max_iterations + 1):
        count = step
        matrix: Matrix = ((0.0,) * n,) * n
        slope = [0.0] * n
        for e, w in zip(estimates, weights, strict=True):
            rest = tuple(place.minus(e.mean))
            jacobian = group.inverse_right_jacobian(rest)
            weighted = matmul(transpose(jacobian), w)
            matrix = add(matrix, matmul(weighted, jacobian))
            slope = [s - v for s, v in zip(slope, matvec(weighted, rest), strict=True)]
        matrix = symmetrize(matrix)
        move = solve_spd(matrix, tuple(slope))
        place = place.plus(move)
        if math.fsum(a * b for a, b in zip(move, slope, strict=True)) <= tolerance**2:
            converged = True
            break
    statistic = 0.0
    matrix = ((0.0,) * n,) * n
    for e, w in zip(estimates, weights, strict=True):
        rest = tuple(place.minus(e.mean))
        jacobian = group.inverse_right_jacobian(rest)
        matrix = add(matrix, matmul(matmul(transpose(jacobian), w), jacobian))
        statistic += math.fsum(
            a * b for a, b in zip(rest, matvec(w, rest), strict=True)
        )
    freedom = n * (len(estimates) - 1)
    p_value = 1.0 - ChiSquare(freedom).cdf(statistic) if freedom else 1.0
    law = GroupNormal(place, inverse_spd(symmetrize(matrix)))
    return FusedNormal(law, statistic, freedom, p_value, count, converged)


# --------------------------------------------------------------------------
# Moments of brackets.

Entry = tuple[int, int, int, float]


class _Brackets:
    """The brackets of a group as a short list of numbers.

    References:
        [EQ-LIE-ALG-001]. No other equation is evaluated.

    """

    @_equation("EQ-LIE-ALG-001")
    def __init__(self, group: LieGroup) -> None:
        """Store the arguments.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        self.size = group.dimension
        entries: list[Entry] = []
        for (i, j), row in group.algebra.table.items():
            for k, v in row.items():
                entries += [(i, j, k, float(v)), (j, i, k, -float(v))]
        self.entries = tuple(entries)

    @cached_property
    @_equation("EQ-LIE-ALG-001")
    def units(self) -> tuple[Matrix, ...]:
        """Return the matrices ``ad e_i``.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        n = self.size
        parts = [[[0.0] * n for _ in range(n)] for _ in range(n)]
        for i, j, k, v in self.entries:
            parts[i][k][j] += v
        return tuple(tuple(tuple(row) for row in part) for part in parts)


_KNOWN: dict[str, _Brackets] = {}


@_equation("EQ-LIE-ALG-001")
def _brackets(group: LieGroup) -> _Brackets:
    """Return the brackets of a group, computed once.

    References:
        [EQ-LIE-ALG-001]. No other equation is evaluated.

    """
    if group.name not in _KNOWN:
        _KNOWN[group.name] = _Brackets(group)
    return _KNOWN[group.name]


@_equation("EQ-DIR-NORMAL-002")
def _double(brackets: _Brackets, covariance: Matrix) -> Matrix:
    """Return ``E ad(x) ad(x)`` for a normal vector ``x``.

    References:
        [EQ-DIR-NORMAL-002]. No other equation is evaluated.

    """
    n = brackets.size
    # E ad(x) ad(x) = sum_ab C_ab ad(e_a) ad(e_b).
    result: Matrix = ((0.0,) * n,) * n
    for a, row in enumerate(covariance):
        mixed = [[0.0] * n for _ in range(n)]
        for c, unit in zip(row, brackets.units, strict=True):
            if c:
                for target, source in zip(mixed, unit, strict=True):
                    for j, v in enumerate(source):
                        if v:
                            target[j] += c * v
        result = add(result, matmul(brackets.units[a], tuple(tuple(r) for r in mixed)))
    return result


@_equation("EQ-DIR-NORMAL-002")
@_source("REF-BARFOOT-FURGALE-2014", where=None, relation="background")
def _fourth_order(
    brackets: _Brackets, first: Matrix, second: Matrix
) -> tuple[Vector, Matrix]:
    """Return the shift of the mean and the part of the covariance of the fourth order.

    ``z = x + y + [x, y]/2 + [x, [x, y]]/12 + [y, [y, x]]/12 - [y, [x, [x, y]]]/24``.

    References:
        [EQ-DIR-NORMAL-002], [REF-BARFOOT-FURGALE-2014]. No other equation is evaluated.

    """
    n = brackets.size
    a, b = _double(brackets, first), _double(brackets, second)
    left, right = matmul(a, second), matmul(b, first)
    # E [x, y][x, y]' = sum_ab A_ab ad(e_a) B ad(e_b)'.
    square: Matrix = ((0.0,) * n,) * n
    products = [matmul(unit, second) for unit in brackets.units]
    for i, row in enumerate(first):
        mixed = [[0.0] * n for _ in range(n)]
        for c, unit in zip(row, brackets.units, strict=True):
            if c:
                for target, source in zip(mixed, unit, strict=True):
                    for j, v in enumerate(source):
                        if v:
                            target[j] += c * v
        square = add(
            square,
            matmul(products[i], transpose(tuple(tuple(r) for r in mixed))),
        )
    extra = tuple(
        tuple(
            0.25 * square[i][j]
            + (left[i][j] + left[j][i] + right[i][j] + right[j][i]) / 12.0
            for j in range(n)
        )
        for i in range(n)
    )
    # -E [y, A y] / 24 with A = E ad(x) ad(x).
    shift = [0.0] * n
    moved = matmul(a, second)
    for i, j, k, v in brackets.entries:
        shift[k] -= v * moved[j][i] / 24.0
    return tuple(shift), extra


@_equation("EQ-DIR-NORMAL-001")
def _turned(matrix: Matrix, covariance: Matrix) -> Matrix:
    """Return ``A C A'``.

    References:
        [EQ-DIR-NORMAL-001]. No other equation is evaluated.

    """
    return symmetrize(matmul(matmul(matrix, covariance), transpose(matrix)))


@_equation("EQ-DIR-NORMAL-004")
def _diagonal(matrix: Matrix) -> list[float]:
    """Return the diagonal of a matrix.

    References:
        [EQ-DIR-NORMAL-004]. No other equation is evaluated.

    """
    return [row[i] for i, row in enumerate(matrix)]
