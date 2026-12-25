"""Weights of the degrees that make the bound of a function small.

The bound of the largest value of a function in train form contains one positive number
for every variable and degree, its share ([EQ-TEN-ENC-001]). Every choice gives a valid
bound. The best choice is the minimum of a convex function of the logarithms of the
shares, and for one variable with all others fixed it has a closed form. Going through
the variables one after the other makes the bound smaller in every step.

Nothing here has to be proved, because the bound is computed afterwards with the shares
that were found.

Main entry points:
    ``better_shares``: one or more passes over the variables.

Assumptions:
    Cores with Chebyshev coefficients, one matrix ``(before, n * after)`` per variable.

Common pitfalls:
    - An update of all variables at once can make the bound worse. The order matters.

References:
    [EQ-TEN-ENC-001], [EQ-TEN-ENC-004].

"""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis.numerics.tensor._kernels import Block, Kernels, exponent_of

__all__ = ["better_shares", "by_degree", "face"]

Vector = list[float]
# Gram matrices of the coefficients that depend on none, one and more variables, or a
# single one for all coefficients.
States = list[Block | None]

# A smaller share makes the bound of a function hardly better, but a large weight
# multiplies rounding errors.
_SMALLEST = 2.0**-14


@_equation("EQ-TEN-ENC-002")
def by_degree(kernels: Kernels, core: Block, before: int, n: int, after: int) -> Block:
    """Return a core as a matrix with one row per degree.

    References:
        [EQ-TEN-ENC-002]. No equation is evaluated.

    """
    return kernels.folded(kernels.exchanged(core, 1, before, n, after), n)


@_equation("EQ-TEN-ENC-004")
def face(kernels: Kernels, core: Block, before: int, after: int, j: int) -> Block:
    """Return the matrix that belongs to one degree.

    References:
        [EQ-TEN-ENC-004]. No equation is evaluated.

    """
    n = kernels.size(core)[1] // after
    return kernels.folded(
        kernels.taken(by_degree(kernels, core, before, n, after), [j]), before
    )


class _Core:
    """One core and its products with Gram matrices from both sides.

    References:
        [EQ-TEN-ENC-004].

    """

    __slots__ = ("after", "before", "block", "kernels", "n", "rest", "zero")

    @_equation("EQ-TEN-ENC-004")
    def __init__(self, kernels: Kernels, block: Block, before: int, after: int) -> None:
        """Store the core, its part of degree zero and the rest.

        References:
            [EQ-TEN-ENC-004]. No equation is evaluated.

        """
        self.kernels, self.block = kernels, block
        self.before, self.after = before, after
        self.n = kernels.size(block)[1] // after
        self.zero = face(kernels, block, before, after, 0)
        self.rest = None
        if self.n > 1:
            rows = by_degree(kernels, block, before, self.n, after)
            rows = kernels.taken(rows, range(1, self.n))
            rows = kernels.exchanged(rows, 1, self.n - 1, before, after)
            self.rest = kernels.folded(rows, before)

    @_equation("EQ-TEN-ENC-004")
    def onward(self, state: Block, part: Block) -> Block:
        """Return ``sum_j C[j]' S C[j]``.

        References:
            [EQ-TEN-ENC-004].

        """
        kernels = self.kernels
        rows = self.before * (kernels.size(part)[1] // self.after)
        moved = kernels.folded(kernels.product(state, part), rows)
        return kernels.product(kernels.turned(kernels.folded(part, rows)), moved)

    @_equation("EQ-TEN-ENC-004")
    def backward(self, state: Block, part: Block) -> Block:
        """Return ``sum_j C[j] S C[j]'``.

        References:
            [EQ-TEN-ENC-004].

        """
        kernels = self.kernels
        rows = self.before * (kernels.size(part)[1] // self.after)
        moved = kernels.product(kernels.folded(part, rows), state)
        moved = kernels.folded(moved, self.before)
        return kernels.product(moved, kernels.turned(part))

    @_equation("EQ-TEN-ENC-004")
    def energies(self, left: Block | None, right: Block | None, part: Block) -> Vector:
        """Return ``trace(C[j]' L C[j] R)`` for every degree of a part.

        References:
            [EQ-TEN-ENC-004].

        """
        kernels = self.kernels
        n = kernels.size(part)[1] // self.after
        if left is None or right is None:
            return [0.0] * n
        ahead = kernels.product(left, part)
        behind = kernels.product(kernels.folded(part, self.before * n), right)
        found = kernels.rowwise(
            by_degree(kernels, ahead, self.before, n, self.after),
            by_degree(
                kernels, kernels.folded(behind, self.before), self.before, n, self.after
            ),
        )
        return [max(0.0, v) for v in kernels.numbers(found)]


@_equation("EQ-TEN-ENC-004")
def _added(kernels: Kernels, parts: Sequence[Block | None]) -> Block | None:
    """Return the sum of the matrices that exist.

    References:
        [EQ-TEN-ENC-004]. No equation is evaluated.

    """
    total = None
    for part in parts:
        if part is not None:
            total = part if total is None else kernels.combined(total, 1.0, part)
    return total


@_equation("EQ-TEN-ENC-004")
def _moved(core: _Core, states: States, from_left: bool) -> States:
    """Return the Gram matrices one variable further.

    References:
        [EQ-TEN-ENC-004]. A degree above zero adds one to the number of variables.

    """
    step = core.onward if from_left else core.backward

    def one(state: Block | None, part: Block | None) -> Block | None:
        """Return one of the matrices one variable further.

        References:
            [EQ-TEN-ENC-004].

        """
        return None if state is None or part is None else step(state, part)

    if len(states) == 1:
        fresh = [one(states[0], core.block)]
    else:
        fresh = [
            one(states[0], core.zero),
            _added(
                core.kernels, [one(states[1], core.zero), one(states[0], core.rest)]
            ),
            _added(
                core.kernels, [one(states[2], core.block), one(states[1], core.rest)]
            ),
        ]
    # A common factor keeps the numbers in the range of the floats.
    top = max(float(core.kernels.largest(v)) for v in fresh if v is not None)
    factor = math.ldexp(1.0, -exponent_of(top))
    return [None if v is None else core.kernels.scaled(v, factor) for v in fresh]


@_equation("EQ-TEN-ENC-004")
def _shifted(masses: Vector, shares: Vector) -> Vector:
    """Return the sums of all products of shares one variable further.

    References:
        [EQ-TEN-ENC-004]. The same steps as for the Gram matrices.

    """
    first, others = shares[0], math.fsum(shares[1:])
    if len(masses) == 1:
        return [masses[0] * (first + others)]
    return [
        masses[0] * first,
        masses[1] * first + masses[0] * others,
        masses[2] * (first + others) + masses[1] * others,
    ]


@_equation("EQ-TEN-ENC-001")
@_equation("EQ-TEN-ENC-004")
def _best(
    core: _Core, left: States, right: States, before: Vector, behind: Vector
) -> Vector | None:
    """Return the best shares of one variable for fixed shares of the others.

    References:
        [EQ-TEN-ENC-001], [EQ-TEN-ENC-004]. The minimum of a product of two sums, one
        with the shares and one with their reciprocals.

    """
    kernels = core.kernels
    if len(left) == 1:
        sizes = core.energies(left[0], right[0], core.block)
        weights = [1.0] * core.n
    else:
        some = _added(kernels, right[1:])
        every = _added(kernels, right)
        sizes = [
            math.fsum(
                core.energies(a, b, core.zero)[0]
                for a, b in ((left[0], right[2]), (left[1], some), (left[2], every))
            )
        ]
        weights = [
            before[0] * behind[2]
            + before[1] * (behind[1] + behind[2])
            + before[2] * math.fsum(behind)
        ]
        if core.rest is not None:
            first = core.energies(left[0], some, core.rest)
            second = core.energies(_added(kernels, left[1:]), every, core.rest)
            sizes += [a + b for a, b in zip(first, second, strict=True)]
            weights += [
                before[0] * (behind[1] + behind[2])
                + (before[1] + before[2]) * math.fsum(behind)
            ] * (core.n - 1)
    found = [
        math.sqrt(v / w) if w > 0.0 else 0.0
        for v, w in zip(sizes, weights, strict=True)
    ]
    top = max(found)
    if not 0.0 < top < math.inf:
        return None
    return [max(v / top, _SMALLEST) for v in found]


@_equation("EQ-TEN-ENC-001")
@_equation("EQ-TEN-ENC-004")
def better_shares(
    kernels: Kernels,
    cores: Sequence[Block],
    ranks: Sequence[int],
    shares: Sequence[Vector],
    *,
    joint: bool = False,
    passes: int = 1,
) -> list[Vector]:
    """Return shares with a smaller bound of a function.

    Args:
        kernels: The kernels of the cores.
        cores: The cores.
        ranks: The sizes between the cores with the ones at the ends.
        shares: Positive numbers to start with.
        joint: Whether only terms with two and more variables count.
        passes: Number of passes over all variables.

    References:
        [EQ-TEN-ENC-001], [EQ-TEN-ENC-004].

    """
    d = len(cores)
    found = [list(row) for row in shares]
    count = 3 if joint else 1
    one = kernels.matrix([1.0], 1)

    def weighted(k: int) -> _Core:
        """Return a core divided by the roots of the shares.

        References:
            [EQ-TEN-ENC-001].

        """
        factors = [1.0 / math.sqrt(v) for v in found[k] for _ in range(ranks[k + 1])]
        block = kernels.times_columns(cores[k], factors)
        return _Core(kernels, block, ranks[k], ranks[k + 1])

    for _ in range(passes):
        right: list[States] = [[one, None, None][:count]]
        behind = [[1.0, 0.0, 0.0][:count]]
        for k in range(d - 1, 0, -1):
            right.append(_moved(weighted(k), right[-1], False))
            behind.append(_shifted(behind[-1], found[k]))
        left: States = [one, None, None][:count]
        before = [1.0, 0.0, 0.0][:count]
        for k in range(d):
            core = _Core(kernels, cores[k], ranks[k], ranks[k + 1])
            fresh = _best(core, left, right[d - 1 - k], before, behind[d - 1 - k])
            if fresh is not None:
                found[k] = fresh
            if k < d - 1:
                left = _moved(weighted(k), left, True)
                before = _shifted(before, found[k])
    return found
