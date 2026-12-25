"""The small linear systems of the alternating solvers.

With all cores but one (or two) fixed, a linear system for a train becomes a small
system for the entries of that core. Its matrix is a product of the two interfaces
and the core of the large matrix; it is applied, not formed, unless it is very small.

The iterations are preconditioned in a rotated basis. Every index of the core gets
the eigenvectors of the partial trace of the matrix over the other indices. In this
basis the diagonal of the matrix is used. The preconditioner is exact when the matrix
is a Kronecker sum of commuting parts or a single Kronecker product, which covers the
Laplace operator; in other cases it is an approximation, and the residual decides.

Main entry points:
    ``LocalSystem``: products, solution and diagnosis of one small system.

Assumptions:
    The bases of the interfaces are orthonormal.

Common pitfalls:
    - A small residual here says that the core is good for the present bases. It says
      nothing about the other bases that the solution may need.

References:
    [EQ-TEN-ALS-001], [EQ-TEN-ALS-002], [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.tensor._acting import Acting, local_product
from uncertis.numerics.tensor._kernels import Block, Kernels

__all__ = ["IndefiniteError", "LocalSystem"]


class IndefiniteError(ValueError):
    """A matrix that was declared positive definite is not.

    References:
        [EQ-TEN-ALS-001]. No equation is evaluated.

    """


class LocalSystem:
    """The system for one core, or for the product of two neighbouring cores.

    References:
        [EQ-TEN-ALS-001].

    """

    @_equation("EQ-TEN-ALS-001")
    def __init__(
        self,
        acting: Acting,
        positions: Sequence[int],
        left: Block,
        right: Block,
        side: Block,
        *,
        mirrored: bool,
        definite: bool,
        bases: dict[Any, Any],
    ) -> None:
        """Store the parts.

        Args:
            acting: The matrix.
            positions: The cores between the interfaces.
            left: Interface at the left bond with ``bra`` rows.
            right: Interface ``(ket, operator, bra)`` at the right bond.
            side: The projected right-hand side.
            mirrored: Whether the trains are given from the right to the left.
            definite: Whether the matrix is symmetric and positive definite.
            bases: Rotated bases of earlier systems, kept for the next ones.

        References:
            [EQ-TEN-ALS-001]. No equation is evaluated.

        """
        self.acting = acting
        self.kernels: Kernels = acting.kernels
        self.positions = tuple(positions)
        self.left = left
        self.right = right
        self.side = side
        self.mirrored = mirrored
        self.definite = definite
        self.bases = bases
        self.scale = self.kernels.norm(side)
        self.steps = 0

    @_equation("EQ-TEN-ALS-001")
    def times(self, x: Block) -> Block:
        """Return the product with a core.

        References:
            [EQ-TEN-ALS-001].

        """
        self.steps += 1
        return local_product(
            self.acting, self.positions, self.left, self.right, x, self.mirrored
        )

    @_equation("EQ-TEN-ALS-001")
    def residual(self, x: Block) -> float:
        """Return the residual relative to the right-hand side.

        References:
            [EQ-TEN-ALS-001].

        """
        if not self.scale:
            return 0.0 if not self.kernels.largest(x) else math.inf
        rest = self.kernels.combined(self.side, -1.0, self.times(x))
        return self.kernels.norm(rest) / self.scale

    @_equation("EQ-TEN-ALS-001")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def solve(self, start: Block, target: float, steps: int) -> tuple[Block, float]:
        """Return a solution and its relative residual.

        Args:
            start: A first guess.
            target: Relative residual at which the iteration may stop.
            steps: Largest number of products with the matrix.

        Raises:
            IndefiniteError: If the matrix was declared definite and is not.

        References:
            [EQ-TEN-ALS-001], [REF-GOLUB-VANLOAN-2013]. A factorization for small
            systems, conjugate gradients or GMRES for others.

        """
        kernels = self.kernels
        rows, columns = kernels.size(self.side)
        if not self.scale:
            return kernels.zeros(rows, columns), 0.0
        if rows * columns <= kernels.direct_size:
            found = self._factorized()
            if found is not None:
                return found, self.residual(found)
        method = self._conjugate_gradients if self.definite else self._minimal_residuals
        x, rest = method(start, target, steps)
        if rest > 10.0 * target and rows * columns <= kernels.rescue_size:
            found = self._factorized()
            if found is not None and self.residual(found) < rest:
                return found, self.residual(found)
        return x, rest

    @_equation("EQ-TEN-ALS-001")
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def _factorized(self) -> Block | None:
        """Return the solution by elimination, or ``None`` for a singular matrix.

        Raises:
            IndefiniteError: If the matrix was declared definite and is not.

        References:
            [EQ-TEN-ALS-001], [REF-GOLUB-VANLOAN-2013].

        """
        kernels = self.kernels
        rows, columns = kernels.size(self.side)
        size = rows * columns
        images = []
        for k in range(size):
            unit = [0.0] * size
            unit[k] = 1.0
            images += kernels.numbers(self.times(kernels.matrix(unit, rows)))
        matrix = kernels.turned(kernels.matrix(images, size))
        try:
            solve = kernels.solver(kernels.folded(matrix, 1))
            x = solve(kernels.folded(self.side, 1))
        except ZeroDivisionError:
            return None
        x = kernels.folded(x, rows)
        if self.definite and kernels.inner(x, self.side) <= 0.0:
            raise IndefiniteError("the matrix is not positive definite")
        return x

    @_equation("EQ-TEN-ALS-002")
    def _middle(self, x: Block, turns: Sequence[Block], back: bool) -> Block:
        """Return a core ``(n_1 ... behind, before)`` with its inner indices rotated.

        The result has ``before`` in front again.

        References:
            [EQ-TEN-ALS-002]. One orthogonal matrix per index.

        """
        kernels = self.kernels
        for k, turn in enumerate(turns):
            n, _ = kernels.size(turn)
            matrix = turn if back else kernels.turned(turn)
            x = kernels.product(matrix, kernels.folded(x, n))
            if k < len(turns) - 1:
                x = kernels.turned(x)
        rows, _ = kernels.size(self.side)
        n = math.prod(kernels.size(turn)[0] for turn in turns[:-1])
        size = _entries(kernels, x)
        return kernels.folded(
            kernels.turned(kernels.folded(x, size // (rows * n))), rows
        )

    @_equation("EQ-TEN-ALS-002")
    def _rotated(self, x: Block, basis: _Basis, back: bool) -> Block:
        """Return a core in the rotated basis, or back in the given one.

        References:
            [EQ-TEN-ALS-002]. One orthogonal matrix per index.

        """
        kernels = self.kernels
        rows, _ = kernels.size(x)
        after, _ = kernels.size(basis.behind)
        first, last = basis.before, basis.behind
        if back:
            first, last = kernels.turned(first), kernels.turned(last)
        x = kernels.product(kernels.folded(x, _entries(kernels, x) // after), last)
        x = kernels.product(kernels.turned(kernels.folded(x, rows)), first)
        return self._middle(x, basis.inner, back)

    @_equation("EQ-TEN-ALS-002")
    def _basis(self) -> _Basis:
        """Return the rotated basis with the diagonal parts of the matrix in it.

        References:
            [EQ-TEN-ALS-002]. Eigenvectors of the partial traces.

        """
        kernels, acting = self.kernels, self.acting
        before, wide = kernels.size(self.left)
        after, _ = kernels.size(self.right)
        front, back = wide // before, kernels.size(self.right)[1] // after
        # Traces over the outer indices, then over the inner ones from both sides.
        numbers = kernels.numbers(self.left)
        start = kernels.matrix(
            [
                math.fsum(numbers[(a * before + a) * front + c] for a in range(before))
                for c in range(front)
            ],
            1,
        )
        numbers = kernels.numbers(self.right)
        end = kernels.matrix(
            [
                math.fsum(numbers[(b * back + c) * after + b] for b in range(after))
                for c in range(back)
            ],
            back,
        )
        traces = [acting.traced(k) for k in self.positions]
        if self.mirrored:
            traces = [kernels.turned(t) for t in traces]
        lefts, rights = [start], [end]
        for t in traces:
            lefts.append(kernels.product(lefts[-1], t))
        for t in reversed(traces):
            rights.append(kernels.product(t, rights[-1]))
        rights.reverse()
        inner, middles = [], []
        for m, k in enumerate(self.positions):
            a, b = lefts[m], rights[m + 1]
            if self.mirrored:
                a, b = kernels.turned(b), kernels.turned(a)
            turn, middle = self._inner_basis(k, acting.averaged(k, a, b))
            inner.append(turn)
            middles.append(middle)
        block = kernels.product(kernels.folded(self.left, before * before), rights[0])
        first = kernels.eigh(kernels.folded(block, before))[1]
        block = kernels.turned(kernels.folded(self.right, after))
        block = kernels.product(lefts[-1], kernels.folded(block, back))
        last = kernels.eigh(kernels.folded(block, after))[1]
        # Diagonals of the interfaces in the new bases.
        turned = kernels.turned(first)
        left = kernels.rowwise(kernels.product(turned, self.left), turned)
        turned = kernels.turned(last)
        block = kernels.product(turned, self.right)
        block = kernels.exchanged(block, after, back, after, 1)
        right = kernels.rowwise(kernels.folded(block, after), turned)
        return _Basis(first, inner, last, left, middles, kernels.turned(right))

    @_equation("EQ-TEN-ALS-002")
    def _inner_basis(self, k: int, average: Block) -> tuple[Block, Block]:
        """Return the basis of an inner index and the diagonals of its core.

        The eigenvectors of ``c A + d I`` are those of ``A``. They are computed again
        only when the matrix has really changed.

        References:
            [EQ-TEN-ALS-002].

        """
        kernels, acting = self.kernels, self.acting
        n, _ = kernels.size(average)
        numbers = kernels.numbers(average)
        mean = math.fsum(numbers[i * n + i] for i in range(n)) / n
        shape = [
            0.5 * (numbers[i * n + j] + numbers[j * n + i]) - (mean if i == j else 0.0)
            for i in range(n)
            for j in range(n)
        ]
        size = max(map(abs, shape))
        # What is left of a multiple of the identity is rounding.
        if size > 1e-12 * abs(mean):
            shape = [v / size for v in shape]
        else:
            shape = [0.0] * len(shape)
        key = (kernels.name, k)
        known = self.bases.get(key)
        if known is None or any(
            abs(v - w) > 1e-3 for v, w in zip(shape, known[0], strict=True)
        ):
            turn = kernels.eigh(kernels.matrix(shape, n))[1]
            entries = kernels.numbers(turn)
            pairs = [
                x * y
                for i in range(n)
                for j in range(n)
                for x, y in zip(
                    entries[i * n : (i + 1) * n],
                    entries[j * n : (j + 1) * n],
                    strict=True,
                )
            ]
            middle = kernels.through(acting.by_pair(k), kernels.matrix(pairs, n * n))
            known = (shape, turn, middle)
            self.bases[key] = known
        before, after = acting.ranks[k], acting.ranks[k + 1]
        if self.mirrored:
            middle = kernels.turned(kernels.folded(known[2], before))
            return known[1], kernels.folded(middle, after)
        middle = kernels.exchanged(known[2], before, after, n, 1)
        return known[1], kernels.folded(middle, before)

    @_equation("EQ-TEN-ALS-002")
    def _preconditioner(self) -> Callable[[Block], Block]:
        """Return an approximate inverse of the matrix.

        Raises:
            IndefiniteError: If the matrix was declared definite and is not.

        References:
            [EQ-TEN-ALS-002]. The diagonal in the rotated basis. If the matrix is not
            symmetric, the blocks of the single inner index are used instead.

        """
        kernels = self.kernels
        basis = self._basis()
        if not self.definite and len(self.positions) == 1:
            found = self._block_preconditioner(basis)
            if found is not None:
                return found
        block = basis.left
        rows, _ = kernels.size(block)
        for middle in basis.middles:
            joint, _ = kernels.size(middle)
            block = kernels.product(
                kernels.folded(block, _entries(kernels, block) // joint), middle
            )
        joint, _ = kernels.size(basis.right)
        block = kernels.product(
            kernels.folded(block, _entries(kernels, block) // joint), basis.right
        )
        numbers = kernels.numbers(block)
        top = max(map(abs, numbers))
        if self.definite and min(numbers) < -1e-10 * top:
            raise IndefiniteError("the matrix is not positive definite")
        floor = 1e-8 * top or 1.0
        diagonal = kernels.matrix(
            [v if abs(v) > floor else math.copysign(floor, v) for v in numbers], rows
        )
        # Without definiteness only the size of the entries is meaningful.

        @_equation("EQ-TEN-ALS-002")
        def apply(x: Block) -> Block:
            """Return the approximate solution.

            References:
                [EQ-TEN-ALS-002].

            """
            x = kernels.divided(self._rotated(x, basis, False), diagonal)
            return self._rotated(x, basis, True)

        return apply

    @_equation("EQ-TEN-ALS-002")
    def _block_preconditioner(self, basis: _Basis) -> Callable[[Block], Block] | None:
        """Return the inverse of the blocks of the inner index, or ``None``.

        The outer indices are rotated as before; for every pair of their values the
        inner index has a full matrix.

        References:
            [EQ-TEN-ALS-002].

        """
        kernels, acting = self.kernels, self.acting
        (k,) = self.positions
        n = acting.columns[k]
        before, _ = kernels.size(basis.left)
        _, after = kernels.size(basis.right)
        left, right = basis.left, basis.right
        if self.mirrored:
            left, right = kernels.turned(right), kernels.turned(left)
        block = kernels.product(left, acting.core(k))
        joint, columns = kernels.size(right)
        block = kernels.product(
            kernels.folded(block, _entries(kernels, block) // joint), right
        )
        if self.mirrored:
            # (behind, i, j, before): the first two sizes are exchanged.
            block = kernels.turned(kernels.folded(block, after * n * n))
            block = kernels.exchanged(block, 1, before, after, n * n)
        else:
            block = kernels.turned(kernels.folded(block, before * n * n))
        # Now (after, before, i, j).
        try:
            solve = kernels.solver(kernels.folded(block, after * before))
        except ZeroDivisionError:
            return None
        first, last = basis.before, basis.behind

        @_equation("EQ-TEN-ALS-002")
        def apply(x: Block) -> Block:
            """Return the approximate solution.

            References:
                [EQ-TEN-ALS-002].

            """
            x = kernels.product(kernels.folded(x, before * n), last)
            x = kernels.product(kernels.turned(kernels.folded(x, before)), first)
            x = solve(kernels.turned(kernels.folded(x, n)))
            x = kernels.folded(kernels.turned(x), n * after)
            x = kernels.turned(kernels.product(x, kernels.turned(first)))
            x = kernels.product(kernels.folded(x, before * n), kernels.turned(last))
            return kernels.folded(x, before)

        return apply

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def _conjugate_gradients(
        self, x: Block, target: float, steps: int
    ) -> tuple[Block, float]:
        """Return the result of preconditioned conjugate gradients.

        Raises:
            IndefiniteError: If a direction of negative curvature appears.

        References:
            [REF-GOLUB-VANLOAN-2013]. Conjugate gradients.

        """
        kernels = self.kernels
        rest = kernels.combined(self.side, -1.0, self.times(x))
        size = kernels.norm(rest) / self.scale
        if size <= target:
            return x, size
        approximate = self._preconditioner()
        z = approximate(rest)
        direction, energy = z, kernels.inner(rest, z)
        for _ in range(steps):
            image = self.times(direction)
            curvature = kernels.inner(direction, image)
            if curvature <= 0.0:
                small = 1e-12 * kernels.norm(direction) * kernels.norm(image)
                if curvature < -small:
                    raise IndefiniteError("the matrix is not positive definite")
                break
            step = energy / curvature
            x = kernels.combined(x, step, direction)
            rest = kernels.combined(rest, -step, image)
            size = kernels.norm(rest) / self.scale
            if size <= target:
                break
            z = approximate(rest)
            fresh = kernels.inner(rest, z)
            direction = kernels.combined(z, fresh / energy, direction)
            energy = fresh
        return x, self.residual(x)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def _minimal_residuals(
        self, x: Block, target: float, steps: int
    ) -> tuple[Block, float]:
        """Return the result of GMRES with a preconditioner from the right.

        References:
            [REF-GOLUB-VANLOAN-2013]. Generalized minimal residuals with restarts.

        """
        kernels = self.kernels
        rest = kernels.combined(self.side, -1.0, self.times(x))
        size = kernels.norm(rest) / self.scale
        if size <= target:
            return x, size
        approximate = self._preconditioner()
        used = 0
        while used < steps and size > target:
            length = min(30, steps - used)
            used += length
            x, better = self._cycle(x, rest, approximate, target, length)
            rest = kernels.combined(self.side, -1.0, self.times(x))
            before, size = size, kernels.norm(rest) / self.scale
            if better <= 0.0 or size > 0.9 * before:
                break
        return x, size

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def _cycle(
        self,
        x: Block,
        rest: Block,
        approximate: Callable[[Block], Block],
        target: float,
        length: int,
    ) -> tuple[Block, float]:
        """Return the result of one cycle of GMRES and its estimated residual.

        References:
            [REF-GOLUB-VANLOAN-2013]. The least-squares problem is kept triangular by
            plane rotations.

        """
        kernels = self.kernels
        size = kernels.norm(rest)
        basis = [kernels.scaled(rest, 1.0 / size)]
        images: list[Block] = []
        columns: list[list[float]] = []
        turns: list[tuple[float, float]] = []
        side = [size]
        for _ in range(length):
            z = approximate(basis[-1])
            w = self.times(z)
            images.append(z)
            column = [0.0] * len(basis)
            whole = kernels.norm(w)
            for _ in range(2):
                for i, v in enumerate(basis):
                    part = kernels.inner(v, w)
                    column[i] += part
                    w = kernels.combined(w, -part, v)
            height = kernels.norm(w)
            for i, (c, s) in enumerate(turns):
                column[i], column[i + 1] = (
                    c * column[i] + s * column[i + 1],
                    c * column[i + 1] - s * column[i],
                )
            radius = math.hypot(column[-1], height)
            if not radius:
                images.pop()
                break
            c, s = column[-1] / radius, height / radius
            column[-1] = radius
            turns.append((c, s))
            columns.append(column)
            side.append(-s * side[-1])
            side[-2] *= c
            if abs(side[-1]) <= target * self.scale or height <= 1e-14 * whole:
                break
            basis.append(kernels.scaled(w, 1.0 / height))
        weights: list[float] = []
        for i in range(len(columns) - 1, -1, -1):
            known = math.fsum(
                columns[j][i] * weights[len(columns) - 1 - j]
                for j in range(i + 1, len(columns))
            )
            weights.append((side[i] - known) / columns[i][i])
        for weight, z in zip(reversed(weights), images, strict=True):
            x = kernels.combined(x, weight, z)
        return x, abs(side[-1]) / self.scale if columns else 0.0


class _Basis:
    """Orthonormal bases of all indices of a core, and the matrix in them.

    References:
        [EQ-TEN-ALS-002]. No equation is evaluated.

    """

    __slots__ = ("before", "behind", "inner", "left", "middles", "right")

    @_equation("EQ-TEN-ALS-002")
    def __init__(
        self,
        before: Block,
        inner: list[Block],
        behind: Block,
        left: Block,
        middles: list[Block],
        right: Block,
    ) -> None:
        """Store the parts.

        References:
            [EQ-TEN-ALS-002]. No equation is evaluated.

        """
        self.before = before
        self.inner = inner
        self.behind = behind
        self.left = left
        self.middles = middles
        self.right = right


@_equation("EQ-TEN-ALS-002")
def _entries(kernels: Kernels, block: Block) -> int:
    """Return the number of entries of a block.

    References:
        [EQ-TEN-ALS-002]. No equation is evaluated.

    """
    rows, columns = kernels.size(block)
    return rows * columns
