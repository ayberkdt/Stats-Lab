"""Networks of poses with full covariances, wrong links and prior knowledge.

Every link is a normal law of one pose as seen from another one. The most likely poses
minimize the sum of the squared errors, each measured with its covariance
([EQ-POSE-ADJ-001]). The matrix of the problem is sparse, so chains with hundreds of
poses are fast. The covariance of every pose, and of every pose relative to another one,
comes from the same factorization.

Main entry points:
    ``GroupLink``: one relative measurement with its covariance.
    ``adjust_poses``: the most likely poses, with less weight for links that contradict
        the others if wanted.
    ``AdjustedPoses``: poses, test of the errors, laws of single and relative poses.

Assumptions:
    Independent links. The covariances of the results are those of the linearized
    problem.

Common pitfalls:
    - The iteration finds a minimum near its start. For rotations and poses the start
      comes from the smallest eigenvectors of all measured attitudes, which is a good
      start but no proof. ``synchronize`` has a proof for simple covariances. For other
      groups give a start of your own if the errors are large.
    - Without prior laws the first node is fixed, and all covariances are relative to
      it.
    - With ``outliers`` the sum has several minima, and the test of the errors no longer
      has a chi-square law.

References:
    [EQ-POSE-ADJ-001], [EQ-POSE-ADJ-002], [REF-BARFOOT-2024], [REF-SOLA-ETAL-2018].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_real
from uncertis.inverse.pose_graphs.certified import RelativePose, spectral_guess
from uncertis.numerics.lie import SE3, SO3, GroupElement, LieGroup
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    from_triplets,
    inverse_spd,
    matmul,
    matvec,
    quadratic_form,
    scale_matrix,
    sparse_cholesky,
    transpose,
)
from uncertis.stats.directional import GroupNormal
from uncertis.stats.distributions import ChiSquare

__all__ = ["AdjustedPoses", "GroupLink", "adjust_poses"]


@dataclass(frozen=True)
class GroupLink:
    """A measured pose of one node relative to another one.

    Args:
        first: Number of the node that measures.
        second: Number of the node that is seen.
        law: Normal law of ``X_first^(-1) X_second``.

    References:
        [EQ-POSE-ADJ-001], [REF-BARFOOT-2024].

    """

    first: int
    second: int
    law: GroupNormal

    @_equation("EQ-POSE-ADJ-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        if self.first == self.second or min(self.first, self.second) < 0:
            raise ValueError("a link needs two different nodes")


@dataclass(frozen=True)
class AdjustedPoses:
    """The most likely elements of a network.

    Args:
        elements: The elements by the numbers of the nodes.
        statistic: Sum of the squared errors in units of their covariances.
        degrees_of_freedom: Number of measured coordinates minus the unknown ones.
        weights: Weight of every link between zero and one; one without ``outliers``.
        iterations: Number of steps.
        converged: Whether the last step was small.

    References:
        [EQ-POSE-ADJ-001], [EQ-POSE-ADJ-002], [REF-BARFOOT-2024].

    """

    elements: tuple[GroupElement, ...]
    statistic: float
    degrees_of_freedom: int
    weights: tuple[float, ...]
    iterations: int
    converged: bool
    _factor: Any = field(repr=False, compare=False)
    _offset: int = field(repr=False, compare=False)

    @property
    @_equation("EQ-POSE-ADJ-002")
    def p_value(self) -> float:
        """Return the probability of a larger sum if all covariances are right.

        References:
            [EQ-POSE-ADJ-002]. No other equation is evaluated.

        """
        if self.degrees_of_freedom <= 0:
            return 1.0
        return 1.0 - ChiSquare(self.degrees_of_freedom).cdf(self.statistic)

    @_equation("EQ-POSE-ADJ-002")
    def _joint(self, nodes: Sequence[int]) -> Matrix:
        """Return the joint covariance of the errors of some nodes.

        References:
            [EQ-POSE-ADJ-002]. No other equation is evaluated.

        """
        n = self.elements[0].group.dimension
        places = [
            self._offset + n * node + i if self._offset + n * node >= 0 else -1
            for node in nodes
            for i in range(n)
        ]
        size = self._factor.size
        columns = []
        for p in places:
            unit = [0.0] * size
            if p >= 0:
                unit[p] = 1.0
                unit = self._factor.solve(unit)
            columns.append(unit)
        rows = [[c[p] if p >= 0 else 0.0 for p in places] for c in columns]
        return tuple(
            tuple(0.5 * (rows[i][j] + rows[j][i]) for j in range(len(rows)))
            for i in range(len(rows))
        )

    @_equation("EQ-POSE-ADJ-002")
    def law(self, node: int) -> GroupNormal:
        """Return the law of one element.

        References:
            [EQ-POSE-ADJ-002]. No other equation is evaluated.

        """
        if not 0 <= node < len(self.elements):
            raise ValueError("there is no such node")
        return GroupNormal(self.elements[node], self._joint([node]))

    @_equation("EQ-POSE-ADJ-002")
    def relative(self, first: int, second: int) -> GroupNormal:
        """Return the law of ``X_first^(-1) X_second``.

        References:
            [EQ-POSE-ADJ-002]. No other equation is evaluated.

        """
        if first == second or not all(
            0 <= node < len(self.elements) for node in (first, second)
        ):
            raise ValueError("two different nodes of the network are needed")
        joint = self._joint([first, second])
        mean = self.elements[first].between(self.elements[second])
        back = mean.inverse().adjoint()
        n = len(back)
        slope = tuple(
            (*(-v for v in back[i]), *(1.0 if i == j else 0.0 for j in range(n)))
            for i in range(n)
        )
        covariance = matmul(matmul(slope, joint), transpose(slope))
        return GroupNormal(
            mean,
            tuple(
                tuple(0.5 * (covariance[i][j] + covariance[j][i]) for j in range(n))
                for i in range(n)
            ),
        )


@_equation("EQ-POSE-ADJ-001")
@_equation("EQ-POSE-ADJ-002")
@_source("REF-BARFOOT-2024", where=None, relation="background")
@_source("REF-SOLA-ETAL-2018", where=None, relation="background")
def adjust_poses(
    links: Sequence[GroupLink],
    *,
    priors: Mapping[int, GroupNormal] | None = None,
    start: Sequence[GroupElement] | None = None,
    outliers: float | None = None,
    max_iterations: int = 100,
    tolerance: float = 1e-10,
) -> AdjustedPoses:
    """Return the most likely elements of a network.

    Args:
        links: Relative measurements that connect all nodes ``0, 1, ...``.
        priors: Laws of single nodes, for example of positions that are known. Without
            them the first node is fixed.
        start: Elements to start from.
        outliers: If given, squared errors ``d^2`` larger than its square count only
            like ``c^2 log(1 + d^2/c^2)``. A value near three is usual.
        max_iterations: Largest number of steps.
        tolerance: The iteration ends when a step is smaller than this in units of the
            standard deviations.

    Raises:
        ValueError: If the links do not connect all nodes or an argument does not fit.

    References:
        [EQ-POSE-ADJ-001], [EQ-POSE-ADJ-002], [REF-BARFOOT-2024], [REF-SOLA-ETAL-2018].

    """
    positive_real(tolerance, "tolerance")
    network = _Network(links, dict(priors or {}), outliers)
    place = network.started(start)
    value, _ = network.value(place)
    damping = 0.0
    converged = False
    count = 0
    factor = None
    symbolic = None
    for step in range(1, max_iterations + 1):
        count = step
        blocks, force = network.equations(place)
        while True:
            matrix = network.assembled(blocks, damping)
            factor = sparse_cholesky(matrix, "min_degree", symbolic=symbolic)
            if factor.converged:
                symbolic = factor.symbolic
                move = factor.solve(force)
                trial = network.moved(place, move)
                found, _ = network.value(trial)
                if found <= value * (1.0 + 1e-13) + 1e-13:
                    break
            damping = max(4.0 * damping, 1e-4)
            if damping > 1e12:
                raise ValueError("the links do not determine the elements")
        small = math.fsum(a * b for a, b in zip(move, force, strict=True))
        place, value = trial, found
        if small <= tolerance**2 and damping == 0.0:
            converged = True
            break
        damping = 0.0 if damping <= 1e-3 else 0.1 * damping
    blocks, _ = network.equations(place)
    factor = sparse_cholesky(network.assembled(blocks, 0.0), "min_degree")
    if not factor.converged:
        raise ValueError("the links do not determine the elements")
    _, weights = network.value(place)
    return AdjustedPoses(
        tuple(place),
        network.squares(place),
        network.freedom,
        weights,
        count,
        converged,
        factor,
        network.offset,
    )


class _Network:
    """The links and prior laws of a problem.

    References:
        [EQ-POSE-ADJ-001]. No other equation is evaluated.

    """

    @_equation("EQ-POSE-ADJ-001")
    def __init__(
        self,
        links: Sequence[GroupLink],
        priors: dict[int, GroupNormal],
        outliers: float | None,
    ) -> None:
        """Check the arguments and invert the covariances.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        if not links:
            raise ValueError("at least one link is needed")
        self.group: LieGroup = links[0].law.group
        laws = [link.law for link in links] + list(priors.values())
        if any(law.group != self.group for law in laws):
            raise ValueError("the laws belong to different groups")
        if outliers is not None and not outliers > 0.0:
            raise ValueError("outliers must be positive")
        self.links = tuple(links)
        self.priors = priors
        self.outliers = outliers
        self.count = 1 + max(max(k.first, k.second) for k in links)
        if any(not 0 <= node < self.count for node in priors):
            raise ValueError("a prior law belongs to no node")
        self.weights = [inverse_spd(link.law.covariance) for link in links]
        self.known = {i: inverse_spd(law.covariance) for i, law in priors.items()}
        n = self.group.dimension
        # Without prior laws the first node is not among the unknown ones.
        self.offset = 0 if priors else -n
        self.freedom = n * (len(links) + len(priors) - self.count + (not priors))

    @_equation("EQ-POSE-ADJ-001")
    def started(self, start: Sequence[GroupElement] | None) -> list[GroupElement]:
        """Return the elements to start from.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        if start is not None:
            if len(start) != self.count:
                raise ValueError("one element is needed for each node")
            if any(x.group != self.group for x in start):
                raise ValueError("the start belongs to another group")
            return list(start)
        if self.group in (SO3, SE3):
            measured = []
            for link in self.links:
                c = link.law.covariance
                turn = math.sqrt(math.fsum(c[i][i] for i in range(3)) / 3.0)
                place = math.inf
                if self.group == SE3:
                    place = math.sqrt(math.fsum(c[i][i] for i in range(3, 6)) / 3.0)
                measured.append(
                    RelativePose(link.first, link.second, link.law.mean, turn, place)
                )
            found = self._from_rotations(measured)
        else:
            found = self._along_a_tree()
        if self.priors:
            node = min(
                self.priors,
                key=lambda i: math.fsum(
                    row[j] for j, row in enumerate(self.priors[i].covariance)
                ),
            )
            move = self.priors[node].mean @ found[node].inverse()
        else:
            move = found[0].inverse()
        return [move @ x for x in found]

    @_equation("EQ-POSE-ADJ-001")
    def _from_rotations(self, measured: list[RelativePose]) -> list[GroupElement]:
        """Return poses from all measured attitudes, then from all positions.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        turns = spectral_guess(measured)
        if self.group == SO3:
            return turns
        size = self.count - 1
        entries = []
        force = [[0.0] * size for _ in range(3)]
        for m in measured:
            weight = m.position_deviation**-2
            step = turns[m.first].act(m.measured.data[4:])
            i, j = m.first - 1, m.second - 1
            for node, sign in ((i, -1.0), (j, 1.0)):
                if node >= 0:
                    entries.append((node, node, weight))
                    for row, v in zip(force, step, strict=True):
                        row[node] += sign * weight * v
            if min(i, j) >= 0:
                entries += [(i, j, -weight), (j, i, -weight)]
        factor = sparse_cholesky(from_triplets((size, size), entries), "min_degree")
        places = [[0.0, *factor.solve(row)] for row in force]
        return [
            GroupElement(SE3, (*turn.data, *(row[i] for row in places)))
            for i, turn in enumerate(turns)
        ]

    @_equation("EQ-POSE-ADJ-001")
    def _along_a_tree(self) -> list[GroupElement]:
        """Return elements from the most precise links that connect all nodes.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        size = [
            math.fsum(row[i] for i, row in enumerate(link.law.covariance))
            for link in self.links
        ]
        found: dict[int, GroupElement] = {0: self.group.identity()}
        while len(found) < self.count:
            open_links = [
                (size[k], k)
                for k, link in enumerate(self.links)
                if (link.first in found) != (link.second in found)
            ]
            if not open_links:
                raise ValueError("the links do not connect all nodes")
            link = self.links[min(open_links)[1]]
            if link.first in found:
                found[link.second] = found[link.first] @ link.law.mean
            else:
                found[link.first] = found[link.second] @ link.law.mean.inverse()
        return [found[i] for i in range(self.count)]

    @_equation("EQ-POSE-ADJ-001")
    def _errors(self, place: Sequence[GroupElement]) -> list[tuple[Vector, float]]:
        """Return the error of every link and its square in units of its covariance.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        found = []
        for link, weight in zip(self.links, self.weights, strict=True):
            seen = place[link.first].between(place[link.second])
            rest = tuple(seen.minus(link.law.mean))
            found.append((rest, quadratic_form(weight, rest)))
        return found

    @_equation("EQ-POSE-ADJ-001")
    def _prior_squares(self, place: Sequence[GroupElement]) -> float:
        """Return the sum of the squares of the prior laws.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        return math.fsum(
            quadratic_form(self.known[i], tuple(place[i].minus(law.mean)))
            for i, law in self.priors.items()
        )

    @_equation("EQ-POSE-ADJ-001")
    def squares(self, place: Sequence[GroupElement]) -> float:
        """Return the sum of all squares, without a loss for outliers.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        return self._prior_squares(place) + math.fsum(
            square for _, square in self._errors(place)
        )

    @_equation("EQ-POSE-ADJ-001")
    def value(self, place: Sequence[GroupElement]) -> tuple[float, tuple[float, ...]]:
        """Return the sum that is minimized and the weights of the links.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        squares = [square for _, square in self._errors(place)]
        total = self._prior_squares(place)
        if self.outliers is None:
            return total + math.fsum(squares), (1.0,) * len(squares)
        c = self.outliers**2
        total += c * math.fsum(math.log1p(v / c) for v in squares)
        return total, tuple(1.0 / (1.0 + v / c) for v in squares)

    @_equation("EQ-POSE-ADJ-001")
    def equations(
        self, place: Sequence[GroupElement]
    ) -> tuple[dict[tuple[int, int], list[list[float]]], list[float]]:
        """Return the blocks of the normal equations and their right-hand side.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        n = self.group.dimension
        force = [0.0] * (n * self.count + self.offset)
        blocks: dict[tuple[int, int], list[list[float]]] = {}

        @_equation("EQ-POSE-ADJ-001")
        def put(i: int, j: int, matrix: Matrix) -> None:
            """Add a matrix to a block.

            References:
                [EQ-POSE-ADJ-001]. No other equation is evaluated.

            """
            if self.offset < 0 and min(i, j) == 0:
                return
            block = blocks.setdefault((i, j), [[0.0] * n for _ in range(n)])
            for row, new in zip(block, matrix, strict=True):
                for k, v in enumerate(new):
                    row[k] += v

        @_equation("EQ-POSE-ADJ-001")
        def push(i: int, vector: Vector) -> None:
            """Add a vector to the right-hand side.

            References:
                [EQ-POSE-ADJ-001]. No other equation is evaluated.

            """
            at = self.offset + n * i
            if at >= 0:
                for k, v in enumerate(vector):
                    force[at + k] -= v

        for link, weight, (rest, square) in zip(
            self.links, self.weights, self._errors(place), strict=True
        ):
            if self.outliers is not None:
                weight = scale_matrix(weight, 1.0 / (1.0 + square / self.outliers**2))
            i, j = link.first, link.second
            right = self.group.inverse_right_jacobian(rest)
            back = place[j].between(place[i]).adjoint()
            left = scale_matrix(matmul(right, back), -1.0)
            a, b = matmul(transpose(left), weight), matmul(transpose(right), weight)
            put(i, i, matmul(a, left))
            put(i, j, matmul(a, right))
            put(j, i, matmul(b, left))
            put(j, j, matmul(b, right))
            push(i, matvec(a, rest))
            push(j, matvec(b, rest))
        for i, law in self.priors.items():
            rest = tuple(place[i].minus(law.mean))
            right = self.group.inverse_right_jacobian(rest)
            b = matmul(transpose(right), self.known[i])
            put(i, i, matmul(b, right))
            push(i, matvec(b, rest))
        return blocks, force

    @_equation("EQ-POSE-ADJ-001")
    def assembled(
        self, blocks: Mapping[tuple[int, int], list[list[float]]], damping: float
    ) -> Any:
        """Return the sparse matrix with a multiple of its diagonal added.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        n = self.group.dimension
        size = n * self.count + self.offset
        entries = []
        for (i, j), block in blocks.items():
            if j > i:
                continue
            at, to = self.offset + n * i, self.offset + n * j
            for p in range(n):
                for q in range(n):
                    if i == j:
                        if q > p:
                            continue
                        v = 0.5 * (block[p][q] + block[q][p])
                        if p == q:
                            entries.append((at + p, at + p, v * (1.0 + damping)))
                            continue
                    else:
                        v = block[p][q]
                    entries += [(at + p, to + q, v), (to + q, at + p, v)]
        return from_triplets((size, size), entries)

    @_equation("EQ-POSE-ADJ-001")
    def moved(
        self, place: Sequence[GroupElement], move: Sequence[float]
    ) -> list[GroupElement]:
        """Return the elements after a step.

        References:
            [EQ-POSE-ADJ-001]. No other equation is evaluated.

        """
        n = self.group.dimension
        found = []
        for i, x in enumerate(place):
            at = self.offset + n * i
            found.append(x.plus(tuple(move[at : at + n])) if at >= 0 else x)
        return found
