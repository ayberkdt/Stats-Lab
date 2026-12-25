"""Functions and operators on grids with a power of two points.

The points of a grid with ``2^L`` points are numbered by ``L`` binary digits. The values
of a function, seen as a table with ``L`` indices of length two, often have small ranks:
one for an exponential, two for a sine, ``p + 1`` for a polynomial of degree ``p``. A
grid with a billion points then costs thirty small matrices ([EQ-TEN-QTT-001]), and
sums over the grid are integrals with a very small error. In the same digits shifts and
second differences are matrices with ranks two and three ([EQ-TEN-QTT-002]).

Main entry points:
    ``QuanticsGrid``: points, digits and closed forms of simple functions.
    ``interpolate_on_grid``: any function, from a few of its values.
    ``quantics_shift``, ``quantics_laplacian``: operators.
    ``split_indices``, ``join_indices``: the way from long indices to digits and back.

Assumptions:
    The first digit is the most significant one.

Common pitfalls:
    - A function with a kink or a jump at a point that is no short binary fraction has
      larger ranks; ``converged`` tells whether they were found.
    - A second difference on a grid with ``2^L`` points has the condition number
      ``4^L``. The error of a linear system can be larger than its residual by this
      factor.

References:
    [EQ-TEN-QTT-001], [EQ-TEN-QTT-002], [EQ-TEN-QTT-003], [REF-KHOROMSKIJ-2011],
    [REF-OSELEDETS-2010], [REF-KAZEEV-KHOROMSKIJ-2012].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.tensor._kernels import active_kernels
from uncertis.numerics.tensor._sweeps import Working
from uncertis.numerics.tensor.cross import CrossResult, interpolate_tensor
from uncertis.numerics.tensor.matrix import TensorMatrix
from uncertis.numerics.tensor.train import TensorTrain, Truncation

# A core for binary digits: rows and columns of blocks, ``None`` for zero.
Blocks = list[list[list[list[float]] | None]]

__all__ = [
    "QuanticsGrid",
    "interpolate_on_grid",
    "join_indices",
    "quantics_laplacian",
    "quantics_shift",
    "split_indices",
]


@dataclass(frozen=True, slots=True)
class QuanticsGrid:
    """``2^levels`` points with equal distances, numbered by binary digits.

    Attributes:
        levels: Number of digits.
        start: The first point.
        step: Distance of neighbouring points.

    References:
        [EQ-TEN-QTT-001].

    """

    levels: int
    start: float
    step: float

    @_equation("EQ-TEN-QTT-001")
    def __post_init__(self) -> None:
        """Check the values.

        Raises:
            ValueError: If there is no digit, or if a number is not usable.

        References:
            [EQ-TEN-QTT-001]. No equation is evaluated.

        """
        integer_at_least(self.levels, "levels")
        if not math.isfinite(self.start) or not 0.0 < abs(self.step) < math.inf:
            raise ValueError("start must be finite and step a finite nonzero number")

    @classmethod
    @_equation("EQ-TEN-QTT-001")
    def midpoints(cls, levels: int, lower: float, upper: float) -> QuanticsGrid:
        """Return the midpoints of ``2^levels`` equal cells of an interval.

        Args:
            levels: Number of digits.
            lower: Lower end of the interval.
            upper: Upper end.

        Returns:
            The grid. The sum of the values times the step is the midpoint rule.

        Raises:
            ValueError: If the interval is empty.

        References:
            [EQ-TEN-QTT-001]. No equation is evaluated.

        """
        if not lower < upper:
            raise ValueError("lower must be below upper")
        step = (upper - lower) / 2.0 ** integer_at_least(levels, "levels")
        return cls(levels, lower + 0.5 * step, step)

    @property
    @_equation("EQ-TEN-QTT-001")
    def size(self) -> int:
        """Return the number of points.

        References:
            [EQ-TEN-QTT-001]. No equation is evaluated.

        """
        return 1 << self.levels

    @_equation("EQ-TEN-QTT-001")
    def digits(self, index: int) -> tuple[int, ...]:
        """Return the binary digits of a point, the most significant one first.

        Raises:
            IndexError: If there is no such point.

        References:
            [EQ-TEN-QTT-001].

        """
        if not 0 <= index < self.size:
            raise IndexError("the grid has no such point")
        return tuple(index >> k & 1 for k in reversed(range(self.levels)))

    @_equation("EQ-TEN-QTT-001")
    def point(self, digits: Sequence[int]) -> float:
        """Return the coordinate that belongs to digits.

        References:
            [EQ-TEN-QTT-001].

        """
        index = 0
        for digit in digits:
            index = 2 * index + digit
        return self.start + index * self.step

    @_equation("EQ-TEN-QTT-001")
    def exponential(self, rate: float, amplitude: float = 1.0) -> TensorTrain:
        """Return the values of ``amplitude exp(rate x)``; the rank is one.

        Raises:
            OverflowError: If a value is too large for a float.

        References:
            [EQ-TEN-QTT-001].

        """
        vectors = [
            [1.0, math.exp(rate * self.step * 2.0**k)]
            for k in reversed(range(self.levels))
        ]
        front = amplitude * math.exp(rate * self.start)
        vectors[0] = [front * v for v in vectors[0]]
        return TensorTrain.from_vectors(vectors)

    @_equation("EQ-TEN-QTT-001")
    def wave(self, frequency: float, phase: float = 0.0) -> TensorTrain:
        """Return the values of ``cos(frequency x + phase)``; the ranks are two.

        References:
            [EQ-TEN-QTT-001]. A digit turns a vector in the plane.

        """
        angle = frequency * self.start + phase
        cores: list[list[list[list[float]]]] = []
        for k in reversed(range(self.levels)):
            turn = frequency * self.step * 2.0**k
            cores.append(
                [
                    [[1.0, 0.0], [0.0, 1.0]],
                    [
                        [math.cos(turn), math.sin(turn)],
                        [-math.sin(turn), math.cos(turn)],
                    ],
                ]
            )
        front = [math.cos(angle), math.sin(angle)]
        return _closed(cores, front, [1.0, 0.0])

    @_equation("EQ-TEN-QTT-001")
    def polynomial(self, coefficients: Sequence[float]) -> TensorTrain:
        """Return the values of ``sum_p c_p x^p``; the ranks are its length at most.

        Args:
            coefficients: ``c_0, c_1, ...``.

        Raises:
            ValueError: If there is no coefficient.

        References:
            [EQ-TEN-QTT-001]. The powers of ``x + s`` follow from those of ``x`` by the
            binomial formula. The powers belong to the scaled variable that runs from
            zero to one, so that the entries stay moderate.

        """
        if not coefficients:
            raise ValueError("a polynomial needs a coefficient")
        count = len(coefficients)
        length = self.step * self.size
        # c(start + length t) as a polynomial in t.
        scaled = [
            length**p
            * math.fsum(
                coefficients[q] * math.comb(q, p) * self.start ** (q - p)
                for q in range(p, count)
            )
            for p in range(count)
        ]
        cores: list[list[list[list[float]]]] = []
        for k in range(1, self.levels + 1):
            shift = 0.5**k
            cores.append(
                [
                    [[float(a == b) for b in range(count)] for a in range(count)],
                    [
                        [
                            math.comb(b, a) * shift ** (b - a) if b >= a else 0.0
                            for b in range(count)
                        ]
                        for a in range(count)
                    ],
                ]
            )
        front = [float(p == 0) for p in range(count)]
        return _closed(cores, front, scaled).round(1e-15)

    @_equation("EQ-TEN-QTT-001")
    def integral(self, train: TensorTrain) -> float:
        """Return the sum of the values times the step.

        Raises:
            ValueError: If the train does not belong to the grid.

        References:
            [EQ-TEN-QTT-001]. For the grid of :meth:`midpoints` this is the midpoint
            rule.

        """
        return self.step * train.contracted([(1.0, 1.0)] * self.levels)


@_equation("EQ-TEN-TT-001")
def _closed(
    cores: Sequence[Sequence[Sequence[Sequence[float]]]],
    front: Sequence[float],
    back: Sequence[float],
) -> TensorTrain:
    """Return the train ``front' G_1[i_1] ... G_L[i_L] back``.

    References:
        [EQ-TEN-TT-001]. The first and the last core take the vectors.

    """
    found = [[[list(row) for row in m] for m in core] for core in cores]
    found[0] = [
        [
            [
                math.fsum(f * row[b] for f, row in zip(front, m, strict=True))
                for b in range(len(m[0]))
            ]
        ]
        for m in found[0]
    ]
    found[-1] = [
        [[math.fsum(v * b for v, b in zip(row, back, strict=True))] for row in m]
        for m in found[-1]
    ]
    return TensorTrain(found)


@_equation("EQ-TEN-QTT-001")
@_equation("EQ-TEN-CROSS-001")
@_source("REF-KHOROMSKIJ-2011", where=None, relation="background")
def interpolate_on_grid(
    function: Callable[..., float],
    grids: QuanticsGrid | Sequence[QuanticsGrid],
    *,
    tolerance: float = 1e-10,
    max_rank: int = 60,
    seed: int = 0,
) -> CrossResult:
    """Tabulate a function on fine grids from a few of its values.

    Args:
        function: A function of one number per grid.
        grids: One grid, or one per variable. The digits of the variables follow each
            other.
        tolerance: Largest error relative to the largest value.
        max_rank: Largest rank.
        seed: Seed of the random points for the test.

    Returns:
        The train over all digits with the number of values that were used.

    Raises:
        ValueError: If there is no grid.

    Equation:
        [EQ-TEN-QTT-001], [EQ-TEN-CROSS-001].

    References:
        [EQ-TEN-QTT-001], [EQ-TEN-CROSS-001], [REF-KHOROMSKIJ-2011].

    """
    own = (grids,) if isinstance(grids, QuanticsGrid) else tuple(grids)
    if not own:
        raise ValueError("a grid is needed")
    ends = [0]
    for grid in own:
        ends.append(ends[-1] + grid.levels)

    @_equation("EQ-TEN-QTT-001")
    def value(index: tuple[int, ...]) -> float:
        """Return the value at the point with these digits.

        References:
            [EQ-TEN-QTT-001].

        """
        return function(
            *(
                grid.point(index[a:b])
                for grid, a, b in zip(own, ends, ends[1:], strict=False)
            )
        )

    return interpolate_tensor(
        value, (2,) * ends[-1], tolerance=tolerance, max_rank=max_rank, seed=seed
    )


@_equation("EQ-TEN-QTT-002")
@_source("REF-KAZEEV-KHOROMSKIJ-2012", where=None, relation="background")
def quantics_shift(levels: int, periodic: bool = False) -> TensorMatrix:
    """Return the matrix ``(S u)[i] = u[i + 1]`` on ``2^levels`` points.

    Args:
        levels: Number of digits.
        periodic: Whether the last point is followed by the first one. Otherwise its
            value is zero.

    Returns:
        A matrix with ranks of two at most.

    Raises:
        ValueError: If there is no digit.

    Equation:
        [EQ-TEN-QTT-002].

    References:
        [EQ-TEN-QTT-002], [REF-KAZEEV-KHOROMSKIJ-2012].

    """
    integer_at_least(levels, "levels")
    unit, up, down = _digits()
    # Adding one: the last digits turn from one to zero until a zero becomes a one.
    carry = up if not periodic else [[0.0, 1.0], [1.0, 0.0]]
    if levels == 1:
        return TensorMatrix.kronecker_product([carry])
    first: Blocks = [[unit, carry]]
    middle: Blocks = [[unit, up], [None, down]]
    last: Blocks = [[up], [down]]
    return _assembled([first, *([middle] * (levels - 2)), last])


@_equation("EQ-TEN-QTT-002")
@_source("REF-KAZEEV-KHOROMSKIJ-2012", where=None, relation="background")
def quantics_laplacian(
    levels: int, step: float = 1.0, boundary: str = "dirichlet"
) -> TensorMatrix:
    """Return the matrix of ``-u''`` by second differences on ``2^levels`` points.

    Args:
        levels: Number of digits.
        step: Distance of the points.
        boundary: ``"dirichlet"``: zero one step outside of the grid. ``"neumann"``: no
            flux through the ends. ``"periodic"``.

    Returns:
        A symmetric matrix. The ranks are three at most for zero values at the ends and
        at most five otherwise.

    Raises:
        ValueError: If an option has no meaning.

    Equation:
        [EQ-TEN-QTT-002].

    References:
        [EQ-TEN-QTT-002], [REF-KAZEEV-KHOROMSKIJ-2012].

    """
    positive_real(step, "step")
    integer_at_least(levels, "levels")
    if boundary not in ("dirichlet", "neumann", "periodic") or not step > 0.0:
        raise ValueError("step must be positive and boundary one of the three names")
    unit, up, down = _digits()
    ends = [[2.0, -1.0], [-1.0, 2.0]]
    if levels == 1:
        found = TensorMatrix.kronecker_product([ends])
    else:
        first: Blocks = [[unit, down, up]]
        middle: Blocks = [[unit, down, up], [None, up, None], [None, None, down]]
        last: Blocks = [
            [ends],
            [[[-v for v in row] for row in up]],
            [[[-v for v in row] for row in down]],
        ]
        found = _assembled([first, *([middle] * (levels - 2)), last])
    if boundary != "dirichlet":
        low, high = [[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]
        if boundary == "neumann":
            corners = [[low] * levels, [high] * levels]
        else:
            corners = [[up] * levels, [down] * levels]
        found = found - TensorMatrix.sum_of_products(corners, (2,) * levels)
        found = found.round(1e-14)
    return found.scaled(1.0 / step**2)


@_equation("EQ-TEN-QTT-002")
def _digits() -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """Return the identity and the two shifts of a single digit.

    References:
        [EQ-TEN-QTT-002]. No equation is evaluated.

    """
    return (
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 1.0], [0.0, 0.0]],
        [[0.0, 0.0], [1.0, 0.0]],
    )


@_equation("EQ-TEN-QTT-002")
@_equation("EQ-TEN-MPO-001")
def _assembled(blocks: Sequence[Blocks]) -> TensorMatrix:
    """Return the matrix whose cores consist of blocks for single digits.

    References:
        [EQ-TEN-QTT-002], [EQ-TEN-MPO-001]. ``None`` stands for zero.

    """
    return TensorMatrix(
        [
            [
                [
                    [[0.0 if b is None else b[i][j] for b in row] for row in core]
                    for j in range(2)
                ]
                for i in range(2)
            ]
            for core in blocks
        ]
    )


@_equation("EQ-TEN-QTT-003")
@_equation("EQ-TEN-TT-002")
@_source("REF-OSELEDETS-2010", where=None, relation="background")
def split_indices(
    train: TensorTrain,
    factors: Sequence[Sequence[int]],
    tolerance: float | None = 1e-12,
    max_rank: int | None = None,
) -> Truncation:
    """Return a table with every index written by several shorter ones.

    Args:
        train: The table.
        factors: For every index the lengths of its parts, whose product is its
            length. The first part is the most significant one.
        tolerance: Largest error relative to the Frobenius norm, or ``None``.
        max_rank: Largest rank, or ``None``.

    Returns:
        The train over all parts with the error of the truncation.

    Raises:
        ValueError: If the lengths do not fit.

    Equation:
        [EQ-TEN-QTT-003].

    References:
        [EQ-TEN-QTT-003], [EQ-TEN-TT-002], [REF-OSELEDETS-2010].

    """
    if len(factors) != len(train.shape) or any(
        not own or min(own) < 1 or math.prod(own) != n
        for own, n in zip(factors, train.shape, strict=True)
    ):
        raise ValueError("the product of the parts must be the length of the index")
    kernels = active_kernels()
    work = Working.of(kernels, train.cores)
    cores, shape, ranks = [], [], [1]
    for core, own in zip(work.cores, factors, strict=True):
        rest = core
        for n in own[:-1]:
            # Exact factors; the truncation comes afterwards, for the whole table.
            q, r = kernels.qr(kernels.folded(rest, ranks[-1] * n))
            cores.append(kernels.folded(q, ranks[-1]))
            shape.append(n)
            ranks.append(kernels.size(q)[1])
            rest = r
        cores.append(kernels.folded(rest, ranks[-1]))
        shape.append(own[-1])
        ranks.append(kernels.size(cores[-1])[1] // own[-1])
    fine = Working(kernels, cores, shape, ranks, work.exponent)
    return TensorTrain(fine.nested()).truncated(tolerance, max_rank)


@_equation("EQ-TEN-QTT-003")
def join_indices(train: TensorTrain, groups: Sequence[int]) -> TensorTrain:
    """Return a table with neighbouring indices counted as one.

    Args:
        train: The table.
        groups: How many neighbours form each new index.

    Returns:
        The same table without any error. The first index of a group is the most
        significant one.

    Raises:
        ValueError: If the numbers do not add up to the number of indices.

    Equation:
        [EQ-TEN-QTT-003].

    References:
        [EQ-TEN-QTT-003].

    """
    if not groups or min(groups) < 1 or sum(groups) != len(train.cores):
        raise ValueError("the groups must cover all indices")
    kernels = active_kernels()
    work = Working.of(kernels, train.cores)
    cores, shape, ranks = [], [], [1]
    position = 0
    for count in groups:
        block = work.cores[position]
        n = work.shape[position]
        for k in range(position + 1, position + count):
            block = kernels.product(kernels.folded(block, ranks[-1] * n), work.cores[k])
            n *= work.shape[k]
        position += count
        cores.append(kernels.folded(block, ranks[-1]))
        shape.append(n)
        ranks.append(work.ranks[position])
    joined = Working(kernels, cores, shape, ranks, work.exponent)
    return TensorTrain(joined.nested())
