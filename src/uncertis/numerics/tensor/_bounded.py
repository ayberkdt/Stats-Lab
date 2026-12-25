"""Trains of Chebyshev coefficients whose compression has a proved error.

A train stands here for a function on a box: the entry with the indices ``a`` is the
coefficient of the product of the Chebyshev polynomials ``T_a1(s_1) ... T_ad(s_d)``.
Sums and products of such functions are trains with larger ranks. ``compressed`` makes
the ranks small again and returns a bound of the largest difference on the box. The
bound contains what is dropped and all rounding errors: after every step the
difference that it really made is computed, so that nothing depends on the quality of
a factorization ([EQ-TEN-ENC-002]).

Main entry points:
    ``joined``, ``multiplied``: sums and products before the compression.
    ``compressed``: the compression with a bound in the maximum norm.
    ``averaged``: the same with a bound in the mean square for given laws.
    ``outline``: a bound of the values from the coefficients.

Assumptions:
    Numbers are rounded to the nearest, and a matrix product is a sum of products in
    any order.

Common pitfalls:
    - ``Raw`` trains have bounds of the errors of their cores. An operation that
      changes the cores must update them.

References:
    [EQ-TEN-ENC-001], [EQ-TEN-ENC-002], [EQ-TEN-ENC-004], [EQ-TEN-ENC-007],
    [REF-HIGHAM-2002].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.tensor._kernels import (
    Block,
    Kernels,
    exponent_of,
    kernels_named,
)
from uncertis.numerics.tensor._shares import better_shares, by_degree, face
from uncertis.numerics.verified.interval import Interval, _make

__all__ = [
    "ADDED",
    "LARGEST",
    "LARGEST_TRAIN",
    "SAFE",
    "STEEPEST",
    "TINY",
    "UNIT",
    "Checked",
    "Form",
    "Frame",
    "ModelError",
    "Outline",
    "Plan",
    "Raw",
    "as_raw",
    "averaged",
    "combined_shares",
    "compressed",
    "constant_train",
    "degree_sizes",
    "framed",
    "gamma",
    "identity",
    "interface_bounds",
    "joined",
    "joint_part",
    "known_frame",
    "leading",
    "multiplied",
    "one_form",
    "outline",
    "span",
    "turned_to",
]

Pair = tuple[float, float]
Vector = list[float]

UNIT: Final = 2.0**-53
# Computed norms of at most so many numbers are multiplied by the factor.
LARGEST: Final = 2**25
# Numbers that a train may have before it is compressed. Copies of it exist at the same
# time, so that eight bytes for each of 100 million numbers are a few gigabytes.
LARGEST_TRAIN: Final = {"python": 20_000_000, "numpy": 100_000_000}
SAFE: Final = 1.0 + 2.0**-26
# More than what underflow can change in a norm of numbers up to one.
TINY: Final = 1e-150
# The largest weight of a coefficient is two to this power.
STEEPEST: Final = 7


@_source("REF-HIGHAM-2002", where=None, relation="background")
def gamma(n: int) -> float:
    """Return a bound of the relative error of a sum of ``n`` products.

    References:
        [REF-HIGHAM-2002]. No numbered equation is evaluated.

    """
    return 1.01 * n * UNIT


@dataclass(frozen=True, slots=True)
class ModelError:
    """The parts of the error of a model. Every part is a proved bound.

    Attributes:
        series: Left out by polynomials for functions such as ``exp``.
        truncation: Dropped with small singular values and high degrees.
        rounding: Errors of the floating-point arithmetic.

    References:
        [EQ-TEN-ENC-002], [EQ-TEN-ENC-003].

    """

    series: float = 0.0
    truncation: float = 0.0
    rounding: float = 0.0

    @property
    @_equation("EQ-TEN-ENC-002")
    def total(self) -> float:
        """Return the sum of the parts, rounded up.

        References:
            [EQ-TEN-ENC-002].

        """
        return (self.series + self.truncation + self.rounding) * (1.0 + 8.0 * UNIT)

    @_equation("EQ-TEN-ENC-002")
    def times(self, factor: float) -> ModelError:
        """Return all parts times a number that is not negative, rounded up.

        References:
            [EQ-TEN-ENC-002].

        """
        up = factor * (1.0 + 4.0 * UNIT)
        return ModelError(self.series * up, self.truncation * up, self.rounding * up)

    @_equation("EQ-TEN-ENC-002")
    def __add__(self, other: ModelError) -> ModelError:
        """Return the sums of the parts, rounded up.

        References:
            [EQ-TEN-ENC-002].

        """
        up = 1.0 + 4.0 * UNIT
        return ModelError(
            (self.series + other.series) * up,
            (self.truncation + other.truncation) * up,
            (self.rounding + other.rounding) * up,
        )


@dataclass(frozen=True, slots=True)
class Plan:
    """The box and the settings that all models of a calculation share.

    References:
        [EQ-TEN-ENC-001].

    """

    kernels: Kernels
    box: tuple[Pair, ...]
    tolerance: float
    max_rank: int
    max_degree: int


@dataclass(slots=True)
class Raw:
    """A train before its compression.

    Attributes:
        cores: Blocks ``(before, n * after)`` with Chebyshev coefficients.
        shape: Number of coefficients per variable.
        ranks: The sizes between the cores with the ones at the ends.
        shares: For every variable a guess of how much of the function belongs to a
            degree. Any positive numbers are allowed.
        slips: For every variable and degree a bound of the error of that slice of the
            core in the Frobenius norm.

    References:
        [EQ-TEN-ENC-002].

    """

    cores: list[Block]
    shape: list[int]
    ranks: list[int]
    shares: list[Vector]
    slips: list[Vector]


class Checked:
    """Norms and products of blocks with bounds of their rounding errors.

    References:
        [EQ-TEN-ENC-002], [REF-HIGHAM-2002].

    """

    __slots__ = ("kernels",)

    @_equation("EQ-TEN-ENC-002")
    def __init__(self, kernels: Kernels) -> None:
        """Store the kernels.

        References:
            [EQ-TEN-ENC-002]. No equation is evaluated.

        """
        self.kernels = kernels

    @_equation("EQ-TEN-ENC-002")
    def size(self, a: Block) -> float:
        """Return an upper bound of the Frobenius norm.

        Raises:
            ArithmeticError: If a number is not finite or the block is too large.

        References:
            [EQ-TEN-ENC-002].

        """
        rows, columns = self.kernels.size(a)
        if rows * columns > LARGEST:
            raise ArithmeticError("the ranks of a model have become too large")
        found = float(self.kernels.norm(a)) * SAFE + TINY
        if not found < math.inf:
            raise OverflowError("the numbers of a model left the range of the floats")
        return found

    @_equation("EQ-TEN-ENC-002")
    def product(self, a: Block, b: Block) -> tuple[Block, float]:
        """Return a product and a bound of its error.

        References:
            [EQ-TEN-ENC-002]. ``n`` rounding units times the norms, for the inner size
            ``n``.

        """
        found = self.kernels.product(a, b)
        inner = self.kernels.size(b)[0]
        return found, gamma(inner + 2) * self.size(a) * self.size(b) + TINY

    @_equation("EQ-TEN-ENC-002")
    def rest(self, whole: Block, a: Block, b: Block) -> float:
        """Return an upper bound of the norm of ``whole - a b``.

        References:
            [EQ-TEN-ENC-002].

        """
        found, slip = self.product(a, b)
        # A difference has a rounding error relative to itself only.
        return self.size(self.kernels.combined(whole, -1.0, found)) + slip

    @_equation("EQ-TEN-ENC-002")
    def stretch(self, a: Block) -> float:
        """Return an upper bound of the spectral norm of a nearly orthogonal matrix.

        The columns of ``a`` are compared if it is long, otherwise its rows.

        References:
            [EQ-TEN-ENC-002]. ``|a|^2 <= 1 + |a' a - 1|``.

        """
        rows, columns = self.kernels.size(a)
        turned = self.kernels.turned(a)
        square, slip = (
            self.product(turned, a) if rows >= columns else self.product(a, turned)
        )
        n = min(rows, columns)
        off = self.kernels.combined(square, -1.0, identity(self.kernels, n))
        return math.sqrt(1.0 + self.size(off) + slip) * SAFE

    @_equation("EQ-TEN-ENC-002")
    def widest(self, a: Block) -> float:
        """Return an upper bound of the spectral norm of a matrix.

        References:
            [EQ-TEN-ENC-002]. The largest sum of a row or column, or the Frobenius norm.

        """
        n = self.kernels.size(a)[0]
        sums = float(self.kernels.widest(a)) * (1.0 + gamma(n + 1)) + TINY
        return min(sums, self.size(a))


@lru_cache(maxsize=256)
@_source("REF-HIGHAM-2002", where=None, relation="background")
def _identity_numbers(n: int) -> tuple[float, ...]:
    """Return the numbers of an identity matrix.

    References:
        [REF-HIGHAM-2002]. No numbered equation is evaluated.

    """
    return tuple(float(i % (n + 1) == 0) for i in range(n * n))


@_source("REF-HIGHAM-2002", where=None, relation="background")
def identity(kernels: Kernels, n: int) -> Block:
    """Return an identity matrix.

    References:
        [REF-HIGHAM-2002]. No numbered equation is evaluated.

    """
    return kernels.matrix(_identity_numbers(n), n)


@_equation("EQ-TEN-ENC-001")
def constant_train(plan: Plan, value: float) -> Raw:
    """Return a constant as a train.

    References:
        [EQ-TEN-ENC-001]. The first Chebyshev polynomial is one.

    """
    d = len(plan.box)
    one = plan.kernels.matrix([1.0], 1)
    cores = [one] * (d - 1) + [plan.kernels.matrix([value], 1)]
    return Raw(cores, [1] * d, [1] * (d + 1), [[1.0]] * d, [[0.0]] * d)


@_equation("EQ-TEN-ENC-002")
def joined(plan: Plan, parts: Sequence[Raw]) -> Raw:
    """Return the sum of some trains, with no rounding error.

    References:
        [EQ-TEN-ENC-002]. The cores become block diagonal.

    """
    if len(parts) == 1:
        return parts[0]
    kernels, d = plan.kernels, len(plan.box)
    cores: list[Block] = []
    shape, ranks = [], [1]
    shares, slips = [], []
    for k in range(d):
        n = max(part.shape[k] for part in parts)
        behind = [part.ranks[k + 1] for part in parts]
        width = 1 if k == d - 1 else sum(behind)
        block = None
        start = 0
        for part, after in zip(parts, behind, strict=True):
            before, own = part.ranks[k], part.shape[k]
            piece = part.cores[k]
            if own < n:
                piece = kernels.beside(piece, kernels.zeros(before, (n - own) * after))
            if k < d - 1:
                piece = kernels.folded(piece, before * n)
                if start:
                    piece = kernels.beside(kernels.zeros(before * n, start), piece)
                rest = width - start - after
                if rest:
                    piece = kernels.beside(piece, kernels.zeros(before * n, rest))
                piece = kernels.folded(piece, before)
                start += after
            if block is None:
                block = piece
            elif k == 0:
                # Adding zeros is exact unless there is a single variable.
                block = kernels.combined(block, 1.0, piece)
            else:
                block = kernels.above(block, piece)
        cores.append(block)
        shape.append(n)
        ranks.append(width)
        shares.append(
            [max(p.shares[k][j] for p in parts if j < p.shape[k]) for j in range(n)]
        )
        slips.append(
            [
                math.fsum(p.slips[k][j] for p in parts if j < p.shape[k]) * SAFE
                for j in range(n)
            ]
        )
    if d == 1:
        for part in parts:
            for j, v in enumerate(kernels.numbers(part.cores[0])):
                slips[0][j] += gamma(len(parts)) * abs(v) * SAFE
    return Raw(cores, shape, ranks, shares, slips)


@_equation("EQ-TEN-ENC-002")
def multiplied(plan: Plan, first: Raw, second: Raw) -> Raw:
    """Return the train of the product of two functions.

    Raises:
        ArithmeticError: If the product has too many numbers.

    References:
        [EQ-TEN-ENC-002]. ``T_i T_j = (T_(i+j) + T_|i-j|) / 2`` in every variable.

    """
    kernels, checked = plan.kernels, Checked(plan.kernels)
    joints = [a * b for a, b in zip(first.ranks, second.ranks, strict=True)]
    numbers = [
        a * (n + m - 1) * b
        for a, b, n, m in zip(
            joints, joints[1:], first.shape, second.shape, strict=False
        )
    ]
    if max(numbers) > LARGEST or sum(numbers) > LARGEST_TRAIN[kernels.name]:
        raise ArithmeticError("the ranks of a model have become too large")
    cores, shape, ranks, shares, slips = [], [], [1], [], []
    for k in range(len(plan.box)):
        a, b = first.ranks[k], second.ranks[k]
        c, d = first.ranks[k + 1], second.ranks[k + 1]
        n, m = first.shape[k], second.shape[k]
        size = n + m - 1
        left, right = first.cores[k], second.cores[k]
        lengths = [
            [checked.size(kernels.taken(faces, [j])) for j in range(count)]
            for faces, count in (
                (by_degree(kernels, left, a, n, c), n),
                (by_degree(kernels, right, b, m, d), m),
            )
        ]
        # For the degrees i and t the slices j with T_t in T_i T_j, times one half.
        # Row m is zero.
        faces = kernels.above(
            by_degree(kernels, right, b, m, d), kernels.zeros(1, b * d)
        )
        pairs = [(i, t) for i in range(n) for t in range(size)]
        moved = kernels.zeros(len(pairs), b * d)
        for chosen in (
            [t - i for i, t in pairs],
            [i - t if t else -1 for i, t in pairs],
            [i + t for i, t in pairs],
        ):
            part = kernels.taken(faces, [j if 0 <= j < m else m for j in chosen])
            moved = kernels.combined(moved, 1.0, part)
        moved = kernels.scaled(moved, 0.5)
        # (a, c) x i times i x (t, b, d).
        turned = kernels.turned(by_degree(kernels, left, a, n, c))
        block = kernels.product(turned, kernels.folded(moved, n))
        # (a, c, t, b, d) -> (a, t, b, c, d) -> (a, b, t, c, d).
        block = kernels.exchanged(kernels.folded(block, a), a, c, size * b, d)
        block = kernels.exchanged(block, a, size, b, c * d)
        cores.append(kernels.folded(block, a * b))
        shape.append(size)
        ranks.append(c * d)
        shares.append(combined_shares(first.shares[k], second.shares[k], size))
        # Slices of the exact factors are longer by their own errors.
        long = [u + v for u, v in zip(lengths[0], first.slips[k], strict=True)]
        wide = [u + v for u, v in zip(lengths[1], second.slips[k], strict=True)]
        slips.append(
            [
                math.fsum(
                    (gamma(n + 6) * long[i] * wide[j])
                    + first.slips[k][i] * wide[j]
                    + long[i] * second.slips[k][j]
                    for i in range(n)
                    for j in {t - i, i - t, i + t}
                    if 0 <= j < m
                )
                * SAFE
                for t in range(size)
            ]
        )
    return Raw(cores, shape, ranks, shares, slips)


@_equation("EQ-TEN-ENC-002")
def degree_sizes(kernels: Kernels, core: Block, before: int) -> Vector:
    """Return bounds of the norms of the slices of the last core of a train.

    References:
        [EQ-TEN-ENC-002]. No equation is evaluated.

    """
    checked, n = Checked(kernels), kernels.size(core)[1]
    faces = by_degree(kernels, core, before, n, 1)
    return [checked.size(kernels.taken(faces, [j])) for j in range(n)]


@_equation("EQ-TEN-ENC-001")
def combined_shares(first: Vector, second: Vector, size: int) -> Vector:
    """Return a guess of how much of a product belongs to every degree.

    References:
        [EQ-TEN-ENC-001]. Any positive numbers are allowed.

    """
    found = [0.0] * size
    for i, u in enumerate(first):
        for j, v in enumerate(second):
            found[i + j] += 0.5 * u * v
            found[abs(i - j)] += 0.5 * u * v
    top = max(found)
    return [max(v / top, 2.0**-90) for v in found]


@_equation("EQ-TEN-ENC-002")
def interface_bounds(
    checked: Checked,
    cores: Sequence[Block],
    shape: Sequence[int],
    ranks: Sequence[int],
    slips: Sequence[float],
) -> list[float]:
    """Return bounds of the spectral norms of the parts in front of all cores.

    They hold for the cores as they are and for all cores within ``slips`` of them.

    References:
        [EQ-TEN-ENC-002]. Upper bounds of ``L' L`` in the order of symmetric matrices.

    """
    kernels = checked.kernels
    state, exponent = kernels.matrix([1.0], 1), 0
    found = [1.0]
    loose = 2.0**-20
    for core, n, before, slip in zip(cores, shape, ranks, slips, strict=False):
        if len(found) == len(cores):
            break
        length, high = checked.size(core), checked.size(state)
        moved = kernels.folded(kernels.product(state, core), before * n)
        tall = kernels.folded(core, before * n)
        fresh = kernels.product(kernels.turned(tall), moved)
        lift = 1.01 * (gamma(before + 4) + gamma(before * n + 4)) * length**2 * high
        if slip:
            fresh = kernels.scaled(fresh, 1.0 + loose)
            lift = lift * (1.0 + loose) + (2.0 + 1.0 / loose) * slip**2 * high
        size = kernels.size(fresh)[0]
        fresh = kernels.combined(fresh, lift + TINY, identity(kernels, size))
        shift = 2 * (exponent_of(float(kernels.largest(fresh))) // 2)
        state = kernels.scaled(fresh, math.ldexp(1.0, -shift))
        exponent += shift // 2
        found.append(math.ldexp(math.sqrt(checked.widest(state)) * SAFE, exponent))
    return found


@dataclass(slots=True)
class Form:
    """A compressed train with its bounds.

    Attributes:
        cores: Blocks with Chebyshev coefficients.
        shape: Number of coefficients per variable.
        ranks: The sizes between the cores.
        shares: How much of the function belongs to every degree.
        heights: For every variable a bound of the largest norm of
            ``T_j(s) / weight_j``, in which the cores but the last one have the
            spectral norm ``stretch``.
        stretch: One number per core.
        largest: Bound of the largest value of the function.

    References:
        [EQ-TEN-ENC-001].

    """

    cores: list[Block]
    shape: list[int]
    ranks: list[int]
    shares: list[Vector]
    heights: Vector
    stretch: Vector
    largest: float


@_equation("EQ-TEN-ENC-002")
def compressed(
    plan: Plan, raw: Raw, absolute: float = 0.0, euclidean: bool = False
) -> tuple[Form, ModelError]:
    """Return a shorter train and a proved bound of the largest difference.

    Args:
        plan: The settings. The relative tolerance is used.
        raw: The train.
        absolute: An error of this size is allowed too.
        euclidean: Whether all bounds are those of the Euclidean norm of the
            coefficients instead of the largest value of the function.

    Raises:
        OverflowError: If the numbers leave the range of the floats.

    References:
        [EQ-TEN-ENC-002]. Orthogonal cores from the right, then singular values from
        the left, with weights for the degrees. The difference that every step really
        makes is computed.

    """
    kernels, checked = plan.kernels, Checked(plan.kernels)
    d = len(raw.shape)
    weights = [_weights(shares, euclidean) for shares in raw.shares]
    heights = [1.0 if euclidean else _height(row) for row in weights]
    cores, slips, exponent = _weighted(kernels, raw, weights)
    front, rounding = _inherited(checked, cores, raw, slips)
    rows, tails, centre, more = _from_the_right(checked, cores, raw, front)
    rounding += more

    # Small degrees and small ranks from the left.
    scale = math.prod(heights) * math.ldexp(1.0, exponent) * (1.0 + 1e-9)
    whole = float(kernels.norm(centre))
    # Singular values below the rounding errors are noise and would only cost ranks.
    allowed = max(
        plan.tolerance * whole, absolute / scale if scale else 0.0, 2.0 * rounding
    )
    events = 2 * d - 1
    out: list[Block] = []
    shape: list[int] = []
    ranks = [1]
    stretch: Vector = []
    truncation, head = 0.0, 1.0
    for k in range(d):
        n, before = raw.shape[k], kernels.size(centre)[0]
        after = kernels.size(centre)[1] // n
        reach = head * tails[k + 1]
        faces = by_degree(kernels, centre, before, n, after)
        lengths = [checked.size(kernels.taken(faces, [j])) for j in range(n)]
        share = max(0.0, allowed - truncation) / events
        # A slice that is left out counts without its weight: T_j is at most one.
        sizes = [v * 2.0**-e for v, e in zip(lengths, weights[k], strict=True)]
        if euclidean:
            keep, cut = _kept(sizes, share / reach, plan.max_degree + 1)
        else:
            room = share / reach * heights[k]
            keep, cut = _kept(sizes, room, plan.max_degree + 1, plainly=True)
            cut /= heights[k]
        truncation += cut * SAFE * reach
        events -= 1
        if keep < n:
            centre = leading(kernels, centre, keep * after)
        row = weights[k][:keep]
        if not euclidean:
            heights[k] = _height(row)
        shape.append(keep)
        back = [2.0**-e for e in row]
        if k == d - 1:
            break
        matrix = kernels.folded(centre, before * keep)
        u, values, turned = kernels.svd(matrix)
        share = max(0.0, allowed - truncation) / events
        kept, cut = _kept(values, share / reach, plan.max_rank)
        events -= 1
        u = leading(kernels, u, kept)
        carry = kernels.turned(
            kernels.times_columns(
                kernels.turned(kernels.first_rows(turned, kept)), values[:kept]
            )
        )
        lost = checked.rest(matrix, u, carry)
        truncation += min(cut, lost) * reach
        rounding += max(0.0, lost - cut) * reach
        stretch.append(checked.stretch(u))
        head *= stretch[-1]
        factors = [v for v in back for _ in range(kept)]
        out.append(kernels.times_columns(kernels.folded(u, before), factors))
        ranks.append(kept)
        centre, slip = checked.product(carry, rows[k + 1])
        rounding += head * slip * tails[k + 2]
    largest = checked.size(centre) * head * (1.0 + 1e-9)
    largest *= math.ldexp(math.prod(heights), exponent)
    out.append(kernels.times_columns(centre, [math.ldexp(v, exponent) for v in back]))
    ranks.append(1)
    if not math.isfinite(largest):
        raise OverflowError("the numbers of a model left the range of the floats")
    shares = [[1.0] * n for n in shape]
    if not euclidean:
        old = [
            [4.0**-e for e in row[:n]] for row, n in zip(weights, shape, strict=True)
        ]
        shares = better_shares(kernels, out, ranks, old)
    form = Form(out, shape, ranks, shares, heights, stretch, largest)
    # The last term is more than what is lost with numbers that are too small.
    return form, ModelError(0.0, truncation * scale, rounding * scale + 1e-290)


@_equation("EQ-TEN-ENC-001")
def _weights(shares: Vector, euclidean: bool) -> list[int]:
    """Return weights of the degrees as exponents of two, which change no digit.

    References:
        [EQ-TEN-ENC-001]. The best weight of a degree is one over the square root of
        its share.

    """
    if euclidean:
        return [0] * len(shares)
    top = max(shares)
    return [min(STEEPEST, round(0.5 * math.log2(top / v))) for v in shares]


@_equation("EQ-TEN-ENC-001")
def _height(weights: Sequence[int]) -> float:
    """Return a bound of the norm of ``T_j(s) / weight_j`` for all ``s``.

    References:
        [EQ-TEN-ENC-001].

    """
    return math.sqrt(math.fsum(4.0**-e for e in weights)) * (1.0 + 8.0 * UNIT)


@_equation("EQ-TEN-ENC-002")
def _weighted(
    kernels: Kernels, raw: Raw, weights: Sequence[Sequence[int]]
) -> tuple[list[Block], Vector, int]:
    """Return cores with weights, bounds of their errors and a common exponent.

    References:
        [EQ-TEN-ENC-002]. Products with powers of two are exact.

    """
    cores, slips, exponent = [], [], 0
    for core, row, slip, after in zip(
        raw.cores, weights, raw.slips, raw.ranks[1:], strict=True
    ):
        factors = [2.0**e for e in row for _ in range(after)]
        block = kernels.times_columns(core, factors)
        shift = exponent_of(float(kernels.largest(block)))
        cores.append(kernels.scaled(block, math.ldexp(1.0, -shift)))
        lost = math.hypot(*(v * 2.0**e for v, e in zip(slip, row, strict=True)))
        slips.append(math.ldexp(lost * SAFE, -shift))
        exponent += shift
    return cores, slips, exponent


@_equation("EQ-TEN-ENC-002")
def _inherited(
    checked: Checked, cores: Sequence[Block], raw: Raw, slips: Sequence[float]
) -> tuple[Vector, float]:
    """Return norms of the parts in front of the cores and the error of the cores.

    References:
        [EQ-TEN-ENC-002]. The errors of the cores one after the other.

    """
    front = interface_bounds(checked, cores, raw.shape, raw.ranks, slips)
    if not any(slips):
        return front, 0.0
    mirrored = [
        checked.kernels.mirrored(core, raw.ranks[k], raw.ranks[k + 1])
        for k, core in enumerate(cores)
    ]
    behind = interface_bounds(
        checked, mirrored[::-1], raw.shape[::-1], raw.ranks[::-1], slips[::-1]
    )[::-1]
    return front, math.fsum(
        a * b * c for a, b, c in zip(front, slips, behind, strict=True)
    )


@_equation("EQ-TEN-ENC-002")
def _from_the_right(
    checked: Checked, cores: Sequence[Block], raw: Raw, front: Sequence[float]
) -> tuple[list[Block], Vector, Block, float]:
    """Return cores with orthogonal rows, bounds of their norms and the first core.

    The last number is a bound of the difference to the given train.

    References:
        [EQ-TEN-ENC-002].

    """
    kernels, d = checked.kernels, len(cores)
    carry = kernels.matrix([1.0], 1)
    rows: list[Block] = [None] * d
    tails, rounding = [1.0] * (d + 1), 0.0
    for k in range(d - 1, 0, -1):
        before, n = raw.ranks[k], raw.shape[k]
        moved = cores[k]
        if k < d - 1:
            moved, slip = checked.product(kernels.folded(moved, before * n), carry)
            moved = kernels.folded(moved, before)
            rounding += front[k] * slip * tails[k + 1]
        q, r = kernels.qr(kernels.turned(moved))
        rows[k], carry = kernels.turned(q), kernels.turned(r)
        rounding += front[k] * checked.rest(moved, carry, rows[k]) * tails[k + 1]
        tails[k] = tails[k + 1] * checked.stretch(rows[k])
    centre = cores[0]
    if d > 1:
        centre, slip = checked.product(kernels.folded(centre, raw.shape[0]), carry)
        centre = kernels.folded(centre, 1)
        rounding += slip * tails[1]
    return rows, tails, centre, rounding


@_equation("EQ-TEN-ENC-002")
def _kept(
    sizes: Sequence[float], budget: float, limit: int, plainly: bool = False
) -> tuple[int, float]:
    """Return how many numbers to keep and the norm, or the sum, of the others.

    References:
        [EQ-TEN-ENC-002]. The last ones are dropped while their norm is within the
        budget or while there are more than the limit.

    """
    keep, cut = len(sizes), 0.0
    while keep > 1:
        last = sizes[keep - 1]
        more = cut + last if plainly else math.hypot(cut, last)
        if keep <= limit and more > budget:
            break
        cut, keep = more, keep - 1
    return keep, cut


@dataclass(frozen=True, slots=True)
class Frame:
    """Orthogonal polynomials for the law of one variable.

    Attributes:
        forward: From Chebyshev coefficients to coefficients of these polynomials.
        backward: Its inverse up to rounding.
        loss: The mean square of a function is at most the square of this number times
            the sum of the squares of its coefficients.
        gram: Mean values of the products of these polynomials for the law itself.
        doubt: Bound of the error of ``gram`` in the Frobenius norm.

    References:
        [EQ-TEN-ENC-007].

    """

    forward: Block
    backward: Block
    loss: float
    gram: Block
    doubt: float


# Share of the uniform law that is added to the law of a variable. Without it the
# orthogonal polynomials of a law with thin tails are not known well enough.
ADDED: Final = 0.01


@_equation("EQ-TEN-ENC-007")
@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def framed(kernels: Kernels, row: Sequence[Interval], size: int) -> Frame:
    """Return orthogonal polynomials for a law that is given by its moments.

    Raises:
        ArithmeticError: If the moments are not those of a law.

    References:
        [EQ-TEN-ENC-007], [REF-GOLUB-VANLOAN-2013]. The factor of Cholesky for the mean
        values of products, and a bound of what is left.

    """
    flat = [
        _make(1.0, 1.0) / (1 - j * j) if j % 2 == 0 else _make(0.0, 0.0)
        for j in range(2 * size - 1)
    ]
    mixed = [(1.0 - ADDED) * a + ADDED * b for a, b in zip(row, flat, strict=False)]
    table = [
        0.5 * (mixed[i + j] + mixed[abs(i - j)])
        for i in range(size)
        for j in range(size)
    ]
    whole = [v.midpoint for v in table]
    lower = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            rest = whole[i * size + j] - math.fsum(
                x * y for x, y in zip(lower[i][:j], lower[j][:j], strict=True)
            )
            if i > j:
                lower[i][j] = rest / lower[j][j]
            elif rest <= 0.0:
                raise ArithmeticError("the moments are not those of a law")
            else:
                lower[i][i] = math.sqrt(rest)
    # The inverse of the triangular factor, column after column.
    inverse = [[0.0] * size for _ in range(size)]
    for j in range(size):
        for i in range(j, size):
            total = float(i == j) - math.fsum(
                lower[i][k] * inverse[k][j] for k in range(j, i)
            )
            inverse[i][j] = total / lower[i][i]
    checked = Checked(kernels)
    factor = kernels.matrix([v for line in lower for v in line], size)
    back = kernels.matrix([v for line in inverse for v in line], size)
    gram = kernels.matrix(whole, size)
    doubt = math.hypot(*(v.radius for v in table)) * SAFE
    # G - L L' seen from the polynomials: its norm bounds the relative error.
    left = checked.rest(gram, factor, kernels.turned(factor)) + doubt
    scale = checked.size(back)
    # L^-1 is known up to L^-1 (1 - L back).
    gap = checked.rest(identity(kernels, size), factor, back)
    if not gap < 0.5:
        raise ArithmeticError("the polynomials of a law are not known well enough")
    eta = left * (scale / (1.0 - gap)) ** 2
    loss = math.sqrt((1.0 + eta) / (1.0 - ADDED)) * (1.0 + 1e-12)
    # Products for the law without the uniform part.
    plain = [
        0.5 * (row[i + j] + row[abs(i - j)]) for i in range(size) for j in range(size)
    ]
    half, one = checked.product(back, kernels.matrix([v.midpoint for v in plain], size))
    products, two = checked.product(half, kernels.turned(back))
    height = math.hypot(*(v.magnitude for v in plain)) * SAFE
    radius = math.hypot(*(v.radius for v in plain)) * SAFE
    # The exact inverse is ``back`` times a matrix that differs from one by nearly
    # ``gap`` at most.
    wrong = (radius + 3.0 * gap * height) / (1.0 - gap) ** 2
    error = (one * scale + two + wrong * scale * scale) * SAFE
    return Frame(kernels.turned(factor), kernels.turned(back), loss, products, error)


@lru_cache(maxsize=64)
@_equation("EQ-TEN-ENC-007")
def _stored_frame(row: tuple[Interval, ...], size: int, name: str) -> Frame:
    """Return a frame for the kernels with a name.

    References:
        [EQ-TEN-ENC-007].

    """
    return framed(kernels_named(name), row, size)


@_equation("EQ-TEN-ENC-007")
def known_frame(kernels: Kernels, row: Sequence[Interval], size: int) -> Frame:
    """Return a frame that may have been made before.

    References:
        [EQ-TEN-ENC-007].

    """
    return _stored_frame(tuple(row[: 2 * size - 1]), size, kernels.name)


@_equation("EQ-TEN-ENC-007")
def turned_to(
    plan: Plan, raw: Raw, frames: Sequence[Frame], backward: bool = False
) -> Raw:
    """Return a train with the coefficients of other polynomials.

    References:
        [EQ-TEN-ENC-007].

    """
    kernels, checked = plan.kernels, Checked(plan.kernels)
    cores, slips = [], []
    for k, core in enumerate(raw.cores):
        n, a, b = raw.shape[k], raw.ranks[k], raw.ranks[k + 1]
        whole = frames[k].backward if backward else frames[k].forward
        part = leading(kernels, kernels.first_rows(whole, n), n)
        found, slip = checked.product(part, by_degree(kernels, core, a, n, b))
        cores.append(kernels.folded(kernels.exchanged(found, 1, n, a, b), a))
        old = math.hypot(*raw.slips[k]) * checked.size(part)
        slips.append([(slip + old) * SAFE, *([0.0] * (n - 1))])
    return Raw(cores, raw.shape, raw.ranks, [[1.0] * n for n in raw.shape], slips)


@_equation("EQ-TEN-ENC-002")
@_equation("EQ-TEN-ENC-007")
def averaged(
    plan: Plan, raw: Raw, frames: Sequence[Frame], tolerance: float
) -> tuple[Form, float, Form, float]:
    """Return a shorter train and a bound of the difference in the mean square.

    Returns:
        The train and the bound; then nearly the same function with coefficients of the
        orthogonal polynomials, and a bound of the difference of these two.

    References:
        [EQ-TEN-ENC-002], [EQ-TEN-ENC-007].

    """
    checked = Checked(plan.kernels)
    loose = replace(plan, tolerance=1e-14)
    form, error = compressed(
        loose, turned_to(plan, raw, frames), tolerance, euclidean=True
    )
    back = turned_to(plan, as_raw(plan, form), frames, backward=True)
    # What the way back changes, measured in the coefficients of the frame.
    size = checked.size(form.cores[-1])
    spread = math.prod(form.stretch)
    slip = 0.0
    for k, (core, own) in enumerate(zip(back.cores, form.cores, strict=True)):
        n, a, b = form.shape[k], form.ranks[k], form.ranks[k + 1]
        whole = leading(plan.kernels, plan.kernels.first_rows(frames[k].forward, n), n)
        rest = checked.rest(
            by_degree(plan.kernels, own, a, n, b),
            whole,
            by_degree(plan.kernels, core, a, n, b),
        )
        slip += rest * spread * (1.0 if k == len(form.cores) - 1 else size)
    loss = math.prod(frame.loss for frame in frames) * (1.0 + 1e-12)
    found = Form(
        back.cores,
        form.shape,
        form.ranks,
        form.shares,
        [frame.loss for frame in frames],
        [v + 1e-9 for v in form.stretch],
        math.inf,
    )
    slip *= (1.0 + 1e-6) * loss
    return found, error.total * loss + slip, form, slip


@_equation("EQ-TEN-ENC-006")
@_source("REF-HIGHAM-2002", where=None, relation="background")
def paired(
    plan: Plan,
    first: Form,
    second: Form,
    grams: Sequence[tuple[Block, float, float]],
) -> tuple[float, float]:
    """Return the mean value of a product of two functions and a bound of its error.

    Args:
        plan: The settings.
        first: Coefficients of the first function.
        second: Coefficients of the second one.
        grams: For every variable the mean values of the products of its polynomials,
            a bound of their error in the Frobenius norm, and a bound of their spectral
            norm.

    References:
        [EQ-TEN-ENC-006], [REF-HIGHAM-2002].

    """
    kernels, checked = plan.kernels, Checked(plan.kernels)
    state, slip = kernels.matrix([1.0], 1), 0.0
    for k, (gram, doubt, top) in enumerate(grams):
        n, m = first.shape[k], second.shape[k]
        a, c, d = first.ranks[k], first.ranks[k + 1], second.ranks[k + 1]
        # state (a, b) times (b, j, d), then the sum over j, then (a, i, c).
        moved, one = checked.product(state, second.cores[k])
        faces = by_degree(kernels, moved, a, m, d)
        mixed, two = checked.product(gram, faces)
        tall = kernels.folded(kernels.exchanged(first.cores[k], a, n, 1, c), a * n)
        # (i, a, d) -> (a, i, d).
        ready = kernels.folded(
            kernels.exchanged(kernels.folded(mixed, 1), 1, n, a, d), a * n
        )
        fresh, three = checked.product(kernels.turned(tall), ready)
        size, length = checked.size(tall), checked.size(gram)
        left, right = (limit_of(form, k, checked) for form in (first, second))
        slip = (
            slip * left * right * top
            + size * ((length + doubt) * one + two + doubt * checked.size(faces))
            + three
        ) * SAFE
        state = fresh
    return kernels.numbers(state)[0], slip


@_equation("EQ-TEN-ENC-001")
def limit_of(form: Form, k: int, checked: Checked) -> float:
    """Return a bound of the spectral norm of a core at any point.

    References:
        [EQ-TEN-ENC-001].

    """
    if k < len(form.cores) - 1:
        return form.heights[k] * form.stretch[k] * (1.0 + 1e-9)
    return checked.size(form.cores[k]) * math.sqrt(form.shape[k])


@_equation("EQ-TEN-ENC-001")
def one_form(plan: Plan) -> Form:
    """Return the function that is one everywhere, with no error.

    References:
        [EQ-TEN-ENC-001]. No equation is evaluated.

    """
    d = len(plan.box)
    raw = constant_train(plan, 1.0)
    return Form(
        raw.cores, raw.shape, raw.ranks, raw.shares, [1.0] * d, [1.0] * (d - 1), 1.0
    )


@_equation("EQ-TEN-ENC-002")
def leading(kernels: Kernels, a: Block, count: int) -> Block:
    """Return the first columns of a matrix.

    References:
        [EQ-TEN-ENC-002]. No equation is evaluated.

    """
    if count == kernels.size(a)[1]:
        return a
    return kernels.turned(kernels.first_rows(kernels.turned(a), count))


@_equation("EQ-TEN-ENC-002")
def as_raw(plan: Plan, form: Form, factor: float = 1.0) -> Raw:
    """Return a compressed train times a number as it is before a compression.

    References:
        [EQ-TEN-ENC-002]. The last core is multiplied.

    """
    kernels = plan.kernels
    cores, slips = list(form.cores), [[0.0] * n for n in form.shape]
    if factor != 1.0:
        cores[-1] = kernels.scaled(cores[-1], factor)
        if abs(math.frexp(factor)[0]) != 0.5:
            slips[-1] = [
                v * UNIT * SAFE
                for v in degree_sizes(kernels, cores[-1], form.ranks[-2])
            ]
    return Raw(cores, form.shape, form.ranks, form.shares, slips)


@dataclass(frozen=True, slots=True)
class Outline:
    """What is known of the values of a polynomial in train form.

    Attributes:
        constant: The coefficient of degree zero.
        effects: For every variable the coefficients of the terms with this variable
            alone; the first one is zero.
        slip: Bound of the sum of the errors of all these numbers.
        joint: Bound of the largest value of the terms with two and more variables.

    References:
        [EQ-TEN-ENC-004].

    """

    constant: float
    effects: tuple[tuple[float, ...], ...]
    slip: float
    joint: float

    @_equation("EQ-TEN-ENC-004")
    def bound(self) -> Interval:
        """Return an enclosure of all values.

        References:
            [EQ-TEN-ENC-004].

        """
        low = high = 0.0
        for effect in self.effects:
            a, b = span(effect)
            low, high = low + a, high + b
        rest = (self.joint + self.slip) * (1.0 + 1e-12)
        room = gamma(4 * len(self.effects) + 8) * (
            abs(self.constant) + max(abs(low), abs(high)) + rest
        )
        return _make(
            self.constant + low - rest - room, self.constant + high + rest + room
        )


@_equation("EQ-TEN-ENC-004")
@_source("REF-EHLICH-ZELLER-1964", where=None, relation="background")
def span(effect: Sequence[float]) -> Pair:
    """Return bounds of a sum of Chebyshev polynomials of one variable.

    References:
        [EQ-TEN-ENC-004], [REF-EHLICH-ZELLER-1964]. Values at the extreme points of a
        polynomial of a higher degree.

    """
    n = len(effect) - 1
    size = math.fsum(map(abs, effect))
    if n < 1 or not size:
        return 0.0, 0.0
    if n == 1:
        return -size, size
    count = 8 * n
    values = [
        math.fsum(c * math.cos(math.pi * i * j / count) for j, c in enumerate(effect))
        for i in range(count + 1)
    ]
    low, high = min(values), max(values)
    # Between the points the distance from the middle grows by this factor at most.
    # Errors of the cosines and of the argument stay below 1e-14 of the size.
    half = (0.5 * (high - low) + 1e-13 * n * size) / math.cos(math.pi / 16.0)
    middle = 0.5 * (low + high)
    half = half * (1.0 + 1e-13) + 1e-15 * abs(middle)
    return max(middle - half, -size), min(middle + half, size)


@_equation("EQ-TEN-ENC-004")
def outline(plan: Plan, form: Form) -> Outline:
    """Return the constant, the parts with one variable and a bound of the others.

    References:
        [EQ-TEN-ENC-004]. Sums over all coefficients, sorted by the number of variables
        that they depend on.

    """
    kernels, checked = plan.kernels, Checked(plan.kernels)
    d = len(form.shape)
    # Rows from the left and columns from the right with degree zero everywhere.
    left, left_slip = [kernels.matrix([1.0], 1)], [0.0]
    limits = [*form.stretch, checked.size(form.cores[-1])]
    zero = [
        face(kernels, core, form.ranks[k], form.ranks[k + 1], 0)
        for k, core in enumerate(form.cores)
    ]
    for k in range(d):
        row, slip = checked.product(left[-1], zero[k])
        left.append(row)
        left_slip.append((left_slip[-1] * limits[k] + slip) * SAFE)
    right, right_slip = [kernels.matrix([1.0], 1)], [0.0]
    for k in range(d - 1, 0, -1):
        column, slip = checked.product(zero[k], right[-1])
        right.append(column)
        right_slip.append((right_slip[-1] * limits[k] + slip) * SAFE)
    right.reverse()
    right_slip.reverse()
    slips = [left_slip[-1]]
    effects: list[tuple[float, ...]] = []
    for k in range(d):
        before, n = form.ranks[k], form.shape[k]
        if n == 1:
            effects.append((0.0,))
            continue
        behind, first = checked.product(
            kernels.folded(form.cores[k], before * n), right[k]
        )
        found, second = checked.product(left[k], kernels.folded(behind, before))
        numbers = kernels.numbers(found)
        effects.append((0.0, *numbers[1:]))
        size = checked.size(form.cores[k])
        ahead = checked.size(left[k])
        slips.append(
            math.sqrt(n)
            * (
                second
                + ahead * first
                + left_slip[k] * checked.size(behind)
                + (ahead + left_slip[k]) * size * right_slip[k]
            )
            * SAFE
        )
    return Outline(
        constant=kernels.numbers(left[-1])[0],
        effects=tuple(effects),
        slip=math.fsum(slips) * SAFE,
        joint=min(joint_part(checked, form), form.largest) if d > 1 else 0.0,
    )


@_equation("EQ-TEN-ENC-004")
def joint_part(checked: Checked, form: Form) -> float:
    """Return a bound of the largest value of all terms with two and more variables.

    References:
        [EQ-TEN-ENC-004]. Upper bounds of the Gram matrices of the coefficients that
        depend on none, on one and on more variables.

    """
    kernels = checked.kernels
    shares = better_shares(
        kernels, form.cores, form.ranks, form.shares, joint=True, passes=2
    )
    masses = [1.0, 0.0, 0.0]
    one = kernels.matrix([1.0], 1)
    states: list[Block | None] = [one, None, None]
    loose = 2.0**-20
    for k, core in enumerate(form.cores):
        before, after, n = form.ranks[k], form.ranks[k + 1], form.shape[k]
        factors = [1.0 / math.sqrt(v) for v in shares[k]]
        parts = [1.0 / (v * v) for v in factors]
        first, others = parts[0], math.fsum(parts[1:])
        masses = [
            masses[0] * first,
            masses[1] * first + masses[0] * others,
            masses[2] * (first + others) + masses[1] * others,
        ]
        block = kernels.times_columns(core, [v for v in factors for _ in range(after)])
        zero = face(kernels, block, before, after, 0)
        rest = None
        if n > 1:
            turned = by_degree(kernels, block, before, n, after)
            rest = kernels.taken(turned, range(1, n))
            rest = kernels.folded(
                kernels.exchanged(rest, 1, n - 1, before, after), before
            )

        def lifted(
            state: Block, part: Block, after: int = after, before: int = before
        ) -> Block:
            """Return the next matrix, raised by a bound of its rounding errors.

            References:
                [EQ-TEN-ENC-004].

            """
            count = kernels.size(part)[1] // after
            tall = kernels.folded(part, before * count)
            found = kernels.product(
                kernels.turned(tall),
                kernels.folded(kernels.product(state, part), before * count),
            )
            lift = (
                1.01
                * (
                    gamma(before + 4)
                    + gamma(before * count + 4)
                    + (2.0 + 1.0 / loose) * UNIT**2
                )
                * checked.size(part) ** 2
                * checked.size(state)
            )
            return kernels.combined(
                kernels.scaled(found, 1.0 + loose),
                lift + TINY,
                identity(kernels, after),
            )

        fresh: list[Block | None] = []
        for level, terms in enumerate(
            (
                ((states[0], zero),),
                ((states[1], zero), (states[0], rest)),
                ((states[2], block), (states[1], rest)),
            )
        ):
            total = None
            for state, part in terms:
                if state is None or part is None:
                    continue
                found = lifted(state, part)
                total = found if total is None else kernels.combined(total, 1.0, found)
            if total is not None and level:
                total = kernels.scaled(total, 1.0 + 8.0 * UNIT)
            fresh.append(total)
        states = fresh
    if states[2] is None:
        return 0.0
    energy = kernels.numbers(states[2])[0]
    return math.sqrt(max(0.0, energy) * masses[2]) * (1.0 + 1e-9)
