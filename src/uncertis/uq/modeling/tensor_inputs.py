"""Uncertain inputs with a density in train format.

A joint density is the product of its margins and a copula. ``TensorDensity`` gives
both exactly, so that a density from data, from a posterior or from an equation becomes
a ``JointInput``. Propagation, sensitivity and reliability methods then work with it as
with every other law.

Main entry points:
    ``joint_input_from_density``: margins and copula of a density.
    ``TensorCopula``: the copula alone.

Assumptions:
    The density lives on a box and has a constant part (``floor``), so that it is
    positive everywhere in the box.

Common pitfalls:
    - The standard normal space depends on the order of the variables, as for every
      copula that is not Gaussian.

References:
    [EQ-TEN-PDF-004], [EQ-MOD-COP-SKLAR-001], [EQ-MOD-COP-TAU-001].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import ClassVar

from uncertis._scimeta import equation as _equation
from uncertis.core._checks import integer_at_least
from uncertis.numerics.linalg import Vector
from uncertis.numerics.quadrature.gauss import uniform_gauss_rule
from uncertis.numerics.tensor import TensorDensity
from uncertis.uq.modeling.copulas import Copula
from uncertis.uq.modeling.inputs import JointInput, RandomInput

__all__ = ["TensorCopula", "joint_input_from_density"]


class TensorCopula(Copula):
    """The dependence of the variables of a density in train format.

    Args:
        density: The joint density.

    References:
        [EQ-MOD-COP-SKLAR-001], [EQ-TEN-PDF-004].

    """

    family: ClassVar[str] = "tensor"

    @_equation("EQ-TEN-PDF-004")
    def __init__(self, density: TensorDensity) -> None:
        """Compute the margins.

        Raises:
            ValueError: If the density has fewer than two variables.

        References:
            [EQ-TEN-PDF-004].

        """
        if density.dimension < 2:
            raise ValueError("a copula needs at least two variables")
        self.joint = density
        self.dimension = density.dimension
        self.margins = tuple(density.margin(k) for k in range(density.dimension))

    @_equation("EQ-MOD-COP-SKLAR-001")
    def _point(self, u: Sequence[float]) -> Vector:
        """Return the values of the variables for their probabilities.

        References:
            [EQ-MOD-COP-SKLAR-001].

        """
        if len(u) != self.dimension:
            raise ValueError(f"a point needs {self.dimension} values")
        return tuple(law.quantile(v) for law, v in zip(self.margins, u, strict=True))

    @_equation("EQ-MOD-COP-SKLAR-001")
    def log_density(self, u: Sequence[float]) -> float:
        """Return the logarithm of the copula density.

        References:
            [EQ-MOD-COP-SKLAR-001]. The joint density divided by the margins.

        """
        x = self._point(u)
        own = math.fsum(law.log_pdf(v) for law, v in zip(self.margins, x, strict=True))
        return self.joint.log_density(x) - own

    @_equation("EQ-TEN-PDF-004")
    def rosenblatt(self, u: Sequence[float]) -> Vector:
        """Return independent uniform numbers.

        References:
            [EQ-TEN-PDF-004].

        """
        return self.joint.to_unit(self._point(u))

    @_equation("EQ-TEN-PDF-004")
    def inverse_rosenblatt(self, w: Sequence[float]) -> Vector:
        """Return dependent uniform numbers from independent ones.

        References:
            [EQ-TEN-PDF-004].

        """
        x = self.joint.from_unit(w)
        # The ends of the unit interval are not points of a copula.
        return tuple(
            min(1.0 - 2.0**-53, max(2.0**-60, law.cdf(v)))
            for law, v in zip(self.margins, x, strict=True)
        )

    @_equation("EQ-TEN-PDF-004")
    def marginal(self, indices: Sequence[int]) -> TensorCopula:
        """Return the copula of some variables in ascending order.

        References:
            [EQ-TEN-PDF-004].

        """
        return TensorCopula(self.joint.marginal(indices))

    @_equation("EQ-MOD-COP-TAU-001")
    @_equation("EQ-TEN-PDF-006")
    def kendall_tau(self, i: int = 0, j: int = 1) -> float:
        """Return Kendall's tau of two variables.

        References:
            [EQ-MOD-COP-TAU-001], [EQ-TEN-PDF-006]. ``4 E F(X, Y) - 1`` with a Gauss
            rule that is exact for the polynomials on every pair of parts.

        """
        if i == j:
            raise ValueError("two different variables are needed")
        pair = self.joint.marginal(sorted((i, j)))
        nodes, weights, sums = zip(
            *(_cumulative(grid.breaks, grid.order) for grid in pair.grids), strict=True
        )
        volume = math.prod(b - a for a, b in pair.ranges)
        table = [[volume * pair.density((x, y)) for y in nodes[1]] for x in nodes[0]]
        # F(x_a, y_b) = sum_(c, d) A[a][c] p[c][d] B[b][d]
        half = [
            [
                math.fsum(p * q for p, q in zip(row, line, strict=True))
                for line in sums[1]
            ]
            for row in table
        ]
        total = []
        for a, (w, line) in enumerate(zip(weights[0], sums[0], strict=True)):
            for b, v in enumerate(weights[1]):
                inside = math.fsum(
                    q * row[b] for q, row in zip(line, half, strict=True) if q
                )
                total.append(w * v * table[a][b] * inside)
        return 4.0 * math.fsum(total) - 1.0

    @_equation("EQ-MOD-COP-TAIL-001")
    def tail_dependence(self, i: int = 0, j: int = 1) -> tuple[float, float]:
        """Return the coefficients of tail dependence, which are zero.

        Raises:
            ValueError: If the density has no constant part, so that a margin can
                vanish at an end of its range.

        References:
            [EQ-MOD-COP-TAIL-001]. The copula density is bounded, because the joint
            density is bounded and the margins are not zero.

        """
        if self.joint.floor <= 0.0:
            raise ValueError("the tail dependence needs a density with a floor")
        for k in (i, j):
            if integer_at_least(k, "a variable", 0) >= self.dimension:
                raise ValueError(f"there are only {self.dimension} variables")
        if i == j:
            raise ValueError("two different variables are needed")
        return 0.0, 0.0


@_equation("EQ-TEN-PDF-002")
def _cumulative(
    breaks: Sequence[float], order: int
) -> tuple[list[float], list[float], list[list[float]]]:
    """Return points, weights and the matrix of integrals up to the points.

    References:
        [EQ-TEN-PDF-002]. On the part of a point the integral of the polynomial through
        its values is used, on all parts in front of it the Gauss rule.

    """
    count = 2 * order - 1
    local, shares = uniform_gauss_rule(count)
    inner = []
    for x in local:
        # Integrals of the Lagrange polynomials from minus one to x.
        points, parts = uniform_gauss_rule(count, -1.0, x) if x > -1.0 else ((), ())
        line = []
        for j, node in enumerate(local):
            line.append(
                0.5
                * (x + 1.0)
                * math.fsum(
                    w
                    * math.prod(
                        (t - other) / (node - other)
                        for i, other in enumerate(local)
                        if i != j
                    )
                    for t, w in zip(points, parts, strict=True)
                )
            )
        inner.append(line)
    whole = breaks[-1] - breaks[0]
    nodes, weights, sums = [], [], []
    parts_of = list(zip(breaks, breaks[1:], strict=False))
    for e, (low, high) in enumerate(parts_of):
        share = (high - low) / whole
        for x, w, line in zip(local, shares, inner, strict=True):
            nodes.append(low + 0.5 * (high - low) * (1.0 + x))
            weights.append(share * w)
            row = [0.0] * (count * len(parts_of))
            for f, (a, b) in enumerate(parts_of[:e]):
                for j, v in enumerate(shares):
                    row[f * count + j] = (b - a) / whole * v
            for j, v in enumerate(line):
                row[e * count + j] = share * v
            sums.append(row)
    return nodes, weights, sums


@_equation("EQ-MOD-COP-SKLAR-001")
@_equation("EQ-TEN-PDF-004")
def joint_input_from_density(
    density: TensorDensity, names: Sequence[str]
) -> JointInput:
    """Return a joint law of named inputs with a given density.

    Args:
        density: The density in train format.
        names: One name per variable.

    Returns:
        The law for ``ProbabilisticModel`` and all methods that take a ``JointInput``.

    Raises:
        ValueError: If the number of names is wrong.

    Equation:
        [EQ-MOD-COP-SKLAR-001].

    References:
        [EQ-MOD-COP-SKLAR-001], [EQ-TEN-PDF-004]. Nothing is approximated here.

    """
    if len(names) != density.dimension:
        raise ValueError(f"{density.dimension} names are needed")
    inputs = tuple(RandomInput(name, density.margin(k)) for k, name in enumerate(names))
    if density.dimension == 1:
        return JointInput(inputs)
    return JointInput(inputs, copula=TensorCopula(density))
