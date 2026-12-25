"""The set of trains with fixed ranks as a curved space.

Trains with given ranks do not form a linear space: a sum has larger ranks. They form a
smooth surface in the space of all tables, as long as no rank can be lowered. At every
point the surface has a tangent space, and the projection onto it is a short computation
with the cores ([EQ-TEN-MAN-001]). Gradients become directions in which the ranks stay
fixed, and a differential equation gets a best approximation that never leaves the
surface.

Main entry points:
    ``TangentSpace``: projection, retraction and transport at a train.
    ``minimize_on_trains``: conjugate gradients on the surface.

Assumptions:
    The ranks of the point are minimal: every bond has as many singular values that
    are not zero.

Common pitfalls:
    - Where a singular value is small the surface is strongly curved. The curvature is
      the reciprocal of the smallest one; ``TangentSpace.smallest`` shows it. Second
      derivatives and long steps are not reliable there.
    - The projection of a difference of two trains onto the tangent space is not the
      difference of their projections onto the surface.

References:
    [EQ-TEN-MAN-001], [EQ-TEN-MAN-002], [REF-LUBICH-OSELEDETS-VANDEREYCKEN-2015],
    [REF-STEINLECHNER-2016].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_real
from uncertis.numerics.tensor._kernels import Block, active_kernels
from uncertis.numerics.tensor._sweeps import Working
from uncertis.numerics.tensor.train import TensorTrain

__all__ = [
    "TangentSpace",
    "TangentVector",
    "TrainMinimum",
    "minimize_on_trains",
]


class TangentVector:
    """A direction in which the ranks of a train do not change, to first order.

    The parts of the cores are orthogonal to each other in the space of all tables, so
    that scalar products are sums over the cores.

    References:
        [EQ-TEN-MAN-001].

    """

    __slots__ = ("parts", "space")

    @_equation("EQ-TEN-MAN-001")
    def __init__(self, space: TangentSpace, parts: Sequence[Block]) -> None:
        """Store the changes of the cores.

        References:
            [EQ-TEN-MAN-001]. No equation is evaluated.

        """
        self.space = space
        self.parts = tuple(parts)

    @_equation("EQ-TEN-MAN-001")
    def inner(self, other: TangentVector) -> float:
        """Return the scalar product of the tables of two directions.

        Raises:
            ValueError: If the directions belong to different points.

        References:
            [EQ-TEN-MAN-001]. The sum over the cores.

        """
        if other.space is not self.space:
            raise ValueError("the directions belong to different points")
        kernels = self.space.kernels
        return math.fsum(
            kernels.inner(a, b) for a, b in zip(self.parts, other.parts, strict=True)
        )

    @property
    @_equation("EQ-TEN-MAN-001")
    def norm(self) -> float:
        """Return the Frobenius norm of the table.

        References:
            [EQ-TEN-MAN-001]. The root of the sum over the cores.

        """
        return math.hypot(*(self.space.kernels.norm(p) for p in self.parts))

    @_equation("EQ-TEN-MAN-001")
    def combined(self, factor: float, other: TangentVector) -> TangentVector:
        """Return ``self + factor * other``.

        Raises:
            ValueError: If the directions belong to different points.

        References:
            [EQ-TEN-MAN-001]. The tangent space is linear.

        """
        if other.space is not self.space:
            raise ValueError("the directions belong to different points")
        kernels = self.space.kernels
        return TangentVector(
            self.space,
            [
                kernels.combined(a, factor, b)
                for a, b in zip(self.parts, other.parts, strict=True)
            ],
        )

    @_equation("EQ-TEN-MAN-001")
    def scaled(self, factor: float) -> TangentVector:
        """Return the direction multiplied by a number.

        References:
            [EQ-TEN-MAN-001]. The tangent space is linear.

        """
        kernels = self.space.kernels
        return TangentVector(
            self.space, [kernels.scaled(p, factor) for p in self.parts]
        )

    @_equation("EQ-TEN-MAN-001")
    def to_train(self) -> TensorTrain:
        """Return the table of the direction; its ranks are twice those of the point.

        References:
            [EQ-TEN-MAN-001].

        """
        return TensorTrain(self.space.joined(self, 1.0, 0.0).nested())


class TangentSpace:
    """The tangent space of the trains with fixed ranks at one of them.

    Attributes:
        point: The train, made orthogonal.
        ranks: Its ranks.
        smallest: The smallest singular value over all bonds, the distance to the
            trains with a smaller rank. ``1 / smallest`` is the curvature.

    References:
        [EQ-TEN-MAN-001], [REF-LUBICH-OSELEDETS-VANDEREYCKEN-2015].

    """

    @_equation("EQ-TEN-MAN-001")
    def __init__(self, point: TensorTrain) -> None:
        """Compute the orthonormal bases of all bonds.

        Raises:
            ValueError: If the ranks of the train are not minimal.

        References:
            [EQ-TEN-MAN-001].

        """
        kernels = active_kernels()
        self.kernels = kernels
        work = Working.of(kernels, point.cores)
        work.orthogonal_rows()
        size = math.ldexp(1.0, work.exponent)
        work.cores[0] = kernels.scaled(work.cores[0], size)
        self.shape = tuple(work.shape)
        self.ranks = tuple(work.ranks[1:-1])
        d = len(work.cores)
        # Behind every core rows that are orthonormal, in front of it columns.
        self._behind = list(work.cores)
        self._front: list[Block] = []
        centre = work.cores[0]
        smallest = math.inf
        largest = kernels.norm(centre)
        for k in range(d - 1):
            rows = kernels.folded(centre, work.ranks[k] * work.shape[k])
            u, values, v = kernels.svd(rows)
            if len(values) < work.ranks[k + 1] or values[-1] <= 1e-14 * largest:
                raise ValueError(
                    "the ranks of the train are not minimal; round it before"
                )
            smallest = min(smallest, values[-1])
            q = kernels.product(u, v)
            # The symmetric factor keeps the bases of both sides together.
            carry = kernels.product(
                kernels.turned(v),
                kernels.turned(kernels.times_columns(kernels.turned(v), values)),
            )
            self._front.append(kernels.folded(q, work.ranks[k]))
            centre = kernels.product(carry, work.cores[k + 1])
        self._last = centre
        self.smallest = smallest if d > 1 else largest
        self.point = TensorTrain(
            Working(kernels, [*self._front, centre], self.shape, work.ranks).nested()
        )

    @property
    @_equation("EQ-TEN-MAN-001")
    def dimension(self) -> int:
        """Return the number of independent directions.

        References:
            [EQ-TEN-MAN-001]. The entries of the cores without the changes of basis.

        """
        ranks = (1, *self.ranks, 1)
        return sum(
            a * n * b for a, n, b in zip(ranks, self.shape, ranks[1:], strict=False)
        ) - sum(r * r for r in self.ranks)

    @_equation("EQ-TEN-MAN-001")
    @_source(
        "REF-LUBICH-OSELEDETS-VANDEREYCKEN-2015", where=None, relation="background"
    )
    def project(self, table: TensorTrain) -> TangentVector:
        """Return the direction that is closest to a table.

        Args:
            table: Any train of the same shape, for example a gradient.

        Raises:
            ValueError: If the shape differs.

        Equation:
            [EQ-TEN-MAN-001].

        References:
            [EQ-TEN-MAN-001], [REF-LUBICH-OSELEDETS-VANDEREYCKEN-2015].

        """
        if table.shape != self.shape:
            raise ValueError("the table has another shape than the point")
        kernels, d = self.kernels, len(self.shape)
        z = Working.of(kernels, table.cores)
        ranks = (1, *self.ranks, 1)
        scale = math.ldexp(1.0, z.exponent)
        behind = [kernels.matrix((1.0,), 1)] * (d + 1)
        for k in range(d - 1, 0, -1):
            # (s, n * s') x (s', r') -> (s, n * r') x (n * r', r)
            rows = kernels.product(
                kernels.folded(z.cores[k], z.ranks[k] * z.shape[k]), behind[k + 1]
            )
            behind[k] = kernels.product(
                kernels.folded(rows, z.ranks[k]), kernels.turned(self._behind[k])
            )
        front = kernels.matrix((scale,), 1)
        parts = []
        for k in range(d):
            own = kernels.product(front, z.cores[k])
            rows = kernels.folded(own, ranks[k] * self.shape[k])
            part = kernels.product(rows, behind[k + 1])
            if k < d - 1:
                q = kernels.folded(self._front[k], ranks[k] * self.shape[k])
                turned = kernels.turned(q)
                for _ in range(2):
                    # Twice, so that the part is orthogonal to the last digit.
                    part = kernels.combined(
                        part, -1.0, kernels.product(q, kernels.product(turned, part))
                    )
                front = kernels.product(turned, rows)
            parts.append(kernels.folded(part, ranks[k]))
        return TangentVector(self, parts)

    @_equation("EQ-TEN-MAN-001")
    def joined(self, direction: TangentVector, step: float, weight: float) -> Working:
        """Return ``weight * point + step * direction`` in blocks.

        References:
            [EQ-TEN-MAN-001]. The ranks are twice those of the point.

        """
        kernels, d = self.kernels, len(self.shape)
        ranks = (1, *self.ranks, 1)
        if d == 1:
            only = kernels.combined(
                kernels.scaled(self._last, weight), step, direction.parts[0]
            )
            return Working(kernels, [only], self.shape, [1, 1])
        cores = []
        for k, n in enumerate(self.shape):
            before, after = ranks[k], ranks[k + 1]
            part = kernels.scaled(direction.parts[k], step)
            if k == d - 1:
                part = kernels.combined(part, weight, self._last)
                cores.append(kernels.above(self._behind[k], part))
                continue
            lower = kernels.beside(
                kernels.folded(part, before * n),
                kernels.folded(self._front[k], before * n),
            )
            lower = kernels.folded(lower, before)
            if k == 0:
                cores.append(lower)
                continue
            upper = kernels.beside(
                kernels.folded(self._behind[k], before * n),
                kernels.zeros(before * n, after),
            )
            cores.append(kernels.above(kernels.folded(upper, before), lower))
        inner = [2 * r for r in self.ranks]
        return Working(kernels, cores, self.shape, [1, *inner, 1])

    @_equation("EQ-TEN-MAN-002")
    @_source("REF-STEINLECHNER-2016", where=None, relation="background")
    def retract(self, direction: TangentVector, step: float = 1.0) -> TensorTrain:
        """Return a train with the same ranks near ``point + step * direction``.

        The sum has twice the ranks and is truncated. The result agrees with the sum up
        to an error of second order in the step.

        Args:
            direction: A direction at this point.
            step: Its factor.

        Returns:
            The train.

        Raises:
            ValueError: If the direction belongs to another point.

        Equation:
            [EQ-TEN-MAN-002].

        References:
            [EQ-TEN-MAN-002], [REF-STEINLECHNER-2016].

        """
        if direction.space is not self:
            raise ValueError("the direction belongs to another point")
        work = self.joined(direction, step, 1.0)
        work.orthogonal_rows()
        work.truncate(None, self.ranks)
        return TensorTrain(work.nested())

    @_equation("EQ-TEN-MAN-002")
    def transported(self, direction: TangentVector) -> TangentVector:
        """Return a direction of another point as one of this point.

        References:
            [EQ-TEN-MAN-002]. The projection onto this tangent space.

        """
        return self.project(direction.to_train())


@dataclass(frozen=True, slots=True)
class TrainMinimum:
    """The result of a minimization over trains with fixed ranks.

    Attributes:
        point: The best train.
        value: The value of the function.
        slope: Norm of the projected gradient.
        converged: Whether the slope is within the tolerance. The point is then
            stationary for the given ranks. It need not be the lowest one, and a
            larger rank can give less.
        iterations: Number of steps.
        history: The value after every step.

    References:
        [EQ-TEN-MAN-002].

    """

    point: TensorTrain
    value: float
    slope: float
    converged: bool
    iterations: int
    history: tuple[float, ...] = field(repr=False)


@_equation("EQ-TEN-MAN-002")
@_equation("EQ-TEN-MAN-001")
@_source("REF-STEINLECHNER-2016", where=None, relation="background")
def minimize_on_trains(
    value: Callable[[TensorTrain], float],
    gradient: Callable[[TensorTrain], TensorTrain],
    start: TensorTrain,
    *,
    tolerance: float = 1e-8,
    max_iterations: int = 200,
) -> TrainMinimum:
    """Minimize a function of a table over the trains with the ranks of the start.

    Conjugate gradients: the gradient is projected onto the tangent space, the last
    direction is carried over by projection, and every step ends with a truncation.

    Args:
        value: The function.
        gradient: Its gradient with respect to the entries of the table, as a train.
        start: The first train. Its ranks are kept.
        tolerance: Norm of the projected gradient at which the iteration ends,
            relative to that at the start.
        max_iterations: Largest number of steps.

    Returns:
        The best train that was found.

    Raises:
        ValueError: If the ranks of the start are not minimal or an option has no
            meaning.

    Equation:
        [EQ-TEN-MAN-002].

    References:
        [EQ-TEN-MAN-001], [EQ-TEN-MAN-002], [REF-STEINLECHNER-2016].

    """
    positive_real(tolerance, "tolerance")
    if not tolerance > 0.0 or max_iterations < 1:
        raise ValueError("tolerance and max_iterations must be positive")
    space = TangentSpace(start)
    present = value(space.point)
    slope = space.project(gradient(space.point))
    first = slope.norm
    direction = slope.scaled(-1.0)
    step = 1.0
    history: list[float] = []
    size = first
    for _ in range(max_iterations):
        if size <= tolerance * first:
            break
        descent = slope.inner(direction)
        if descent > -1e-8 * size * direction.norm:
            direction, descent = slope.scaled(-1.0), -size * size
        found = _searched(value, space, direction, present, descent, step)
        if found is None:
            if direction.norm == size and descent == -size * size:
                break
            direction, descent = slope.scaled(-1.0), -size * size
            found = _searched(value, space, direction, present, descent, step)
            if found is None:
                break
        train, fresh, step = found
        history.append(fresh)
        present = fresh
        try:
            moved = TangentSpace(train)
        except ValueError:
            # The path has reached a train with a smaller rank.
            return TrainMinimum(
                train, present, size, False, len(history), tuple(history)
            )
        carried = moved.transported(slope)
        fresh_slope = moved.project(gradient(moved.point))
        # Polak and Ribiere, restarted when the factor is negative.
        turn = max(
            0.0,
            (fresh_slope.inner(fresh_slope) - fresh_slope.inner(carried))
            / (size * size),
        )
        direction = fresh_slope.scaled(-1.0).combined(
            turn, moved.transported(direction)
        )
        space, slope = moved, fresh_slope
        size = slope.norm
    return TrainMinimum(
        point=space.point,
        value=present,
        slope=size,
        converged=size <= tolerance * first,
        iterations=len(history),
        history=tuple(history),
    )


@_equation("EQ-TEN-MAN-002")
def _searched(
    value: Callable[[TensorTrain], float],
    space: TangentSpace,
    direction: TangentVector,
    present: float,
    descent: float,
    step: float,
) -> tuple[TensorTrain, float, float] | None:
    """Return a train with a sufficiently smaller value and the next first step.

    References:
        [EQ-TEN-MAN-002]. A parabola through the value, the slope and one trial gives
        the step; it is halved until the value falls.

    """
    trial = space.retract(direction, step)
    found = value(trial)
    curvature = found - present - step * descent
    if curvature > 0.0:
        best = -0.5 * descent * step * step / curvature
        best = min(10.0 * step, max(1e-3 * step, best))
        other = space.retract(direction, best)
        other_value = value(other)
        if other_value < found or not math.isfinite(found):
            trial, found, step = other, other_value, best
    for _ in range(40):
        if found <= present + 1e-4 * step * descent:
            return trial, found, step
        step *= 0.3
        trial = space.retract(direction, step)
        found = value(trial)
    return None
