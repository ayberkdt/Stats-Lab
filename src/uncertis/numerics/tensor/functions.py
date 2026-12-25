"""Functions of many variables in tensor form: integrals, variances, Sobol indices.

A smooth function on a box is described by its values on a grid of Gauss points.
The table of these values is a tensor train found by cross interpolation, so that
the number of runs grows with the number of variables only linearly
([EQ-TEN-FUN-001]). Mean, variance and the sensitivity index of every group of
variables then follow from the small matrices alone, without sampling
([EQ-TEN-FUN-002]).

Main entry points:
    ``fit_function_train``: a function of several variables from evaluations.
    ``FunctionTrain``: values, mean, variance, Sobol indices.

Assumptions:
    Independent variables. The weights of each rule belong to the density of its
    variable and add to one.

Common pitfalls:
    - The accuracy has two parts: the rank tolerance, which is controlled, and the
      number of nodes per variable, which is not. Double the nodes as a check.

References:
    [EQ-TEN-FUN-001], [EQ-TEN-FUN-002], [REF-OSELEDETS-TYRTYSHNIKOV-2010],
    [REF-BALLESTER-RIPOLL-ETAL-2019].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.tensor.cross import interpolate_tensor
from uncertis.numerics.tensor.derivatives import contract_numbers
from uncertis.numerics.tensor.train import TensorTrain, _mixed

__all__ = ["FunctionTrain", "fit_function_train"]

Vector = tuple[float, ...]
Rule = tuple[Sequence[float], Sequence[float]]


@dataclass(frozen=True, slots=True)
class FunctionTrain:
    """A function of several variables as a tensor train over a grid.

    Attributes:
        train: The table of the values at the nodes.
        nodes: Nodes of every variable.
        weights: Weights of every variable, adding to one.
        evaluations: Number of runs of the function.
        error: Largest error found at random nodes.
        converged: Whether the interpolation met its tolerance.

    References:
        [EQ-TEN-FUN-001], [REF-OSELEDETS-TYRTYSHNIKOV-2010].

    """

    train: TensorTrain
    nodes: tuple[Vector, ...] = field(repr=False)
    weights: tuple[Vector, ...] = field(repr=False)
    evaluations: int
    error: float
    converged: bool
    _factors: tuple[Vector, ...] = field(repr=False)

    @_equation("EQ-TEN-FUN-001")
    def __call__(self, point: Sequence[float]) -> float:
        """Return the value at a point by polynomial interpolation.

        Args:
            point: One value per variable. Values outside the nodes are
                extrapolated.

        Raises:
            ValueError: If the length does not fit.

        References:
            [EQ-TEN-FUN-001]. The barycentric formula is used in each variable.

        """
        if len(point) != len(self.nodes):
            raise ValueError(f"a point needs {len(self.nodes)} values")
        rows = []
        for x, nodes, factors in zip(point, self.nodes, self._factors, strict=True):
            exact = next((k for k, v in enumerate(nodes) if v == x), None)
            if exact is not None:
                rows.append([float(k == exact) for k in range(len(nodes))])
                continue
            parts = [w / (x - v) for v, w in zip(nodes, factors, strict=True)]
            total = math.fsum(parts)
            rows.append([p / total for p in parts])
        return self.train.contracted(rows)

    @_equation("EQ-TEN-FUN-001")
    @_equation("EQ-TEN-DIFF-001")
    def generic(self, point: Sequence[Any]) -> Any:
        """Return the value at a point for any kind of number.

        With dual numbers or recorded variables the derivatives of the polynomial
        follow, with intervals a range of its values.

        Args:
            point: One number per variable that can be added and multiplied by floats
                and by its own kind.

        Raises:
            ValueError: If the length does not fit.

        References:
            [EQ-TEN-FUN-001], [EQ-TEN-DIFF-001]. The Lagrange polynomials are formed
            as products, without divisions and comparisons.

        """
        if len(point) != len(self.nodes):
            raise ValueError(f"a point needs {len(self.nodes)} values")
        return contract_numbers(
            self.train,
            [_lagrange(x, nodes) for x, nodes in zip(point, self.nodes, strict=True)],
        )

    @property
    @_equation("EQ-TEN-FUN-002")
    def mean(self) -> float:
        """Return the mean value.

        References:
            [EQ-TEN-FUN-002]. The train is contracted with the weights.

        """
        return self.train.contracted(self.weights)

    @property
    @_equation("EQ-TEN-FUN-002")
    def variance(self) -> float:
        """Return the variance.

        References:
            [EQ-TEN-FUN-002]. The mean is subtracted before squaring.

        """
        return self._partial_variance(range(len(self.nodes)))

    @_equation("EQ-TEN-FUN-002")
    @_source("REF-BALLESTER-RIPOLL-ETAL-2019", where=None, relation="background")
    def _partial_variance(self, chosen: Collection[int]) -> float:
        """Return the variance of the mean value given some variables.

        References:
            [EQ-TEN-FUN-002], [REF-BALLESTER-RIPOLL-ETAL-2019]. The variables that
            are not given are averaged first.

        """
        cores = []
        for k, (core, own) in enumerate(
            zip(self.train.cores, self.weights, strict=True)
        ):
            cores.append(core if k in chosen else [_mixed(core, own)])
        weights = [w if k in chosen else (1.0,) for k, w in enumerate(self.weights)]
        shape = [len(w) for w in weights]
        level = TensorTrain.from_vectors([[1.0] * n for n in shape])
        centred = TensorTrain(cores) - level.scaled(self.mean)
        return max(0.0, centred.inner(centred, weights))

    @_equation("EQ-TEN-FUN-002")
    def closed_index(self, variables: Collection[int]) -> float:
        """Return the share of the variance that some variables explain together.

        Args:
            variables: Positions of the variables.

        Returns:
            ``Var(E[f | x_u]) / Var(f)``. For one variable it is the first-order
            Sobol index.

        Raises:
            ValueError: If a position is out of range or the function is constant.

        References:
            [EQ-TEN-FUN-002]. Two contractions of the train.

        """
        group = set(variables)
        if not group <= set(range(len(self.nodes))):
            raise ValueError("a position is out of range")
        whole = self.variance
        if whole <= 1e-28 * self.mean**2 or whole == 0.0:
            raise ValueError("the function is constant")
        return self._partial_variance(group) / whole

    @_equation("EQ-TEN-FUN-002")
    def total_index(self, variables: Collection[int]) -> float:
        """Return the share of the variance in which some variables take part.

        Args:
            variables: Positions of the variables.

        Returns:
            One minus the closed index of all other variables.

        References:
            [EQ-TEN-FUN-002]. The variance is split into two parts.

        """
        if not set(variables) <= set(range(len(self.nodes))):
            raise ValueError("variables must be indexes of the inputs")
        group = set(variables)
        others = [k for k in range(len(self.nodes)) if k not in group]
        return 1.0 - (self.closed_index(others) if others else 0.0)

    @_equation("EQ-TEN-FUN-002")
    def interaction_index(self, variables: Collection[int]) -> float:
        """Return the share of the variance from the interaction of a group alone.

        Args:
            variables: Positions of the variables.

        Returns:
            The Sobol index ``S_u`` without the parts of all smaller groups.

        References:
            [EQ-TEN-FUN-002]. Inclusion and exclusion over the subgroups.

        """
        group = sorted(set(variables))
        total = 0.0
        for mask in range(1, 1 << len(group)):
            part = [v for k, v in enumerate(group) if mask >> k & 1]
            sign = -1.0 if (len(group) - len(part)) % 2 else 1.0
            total += sign * self.closed_index(part)
        return total


@_equation("EQ-TEN-FUN-001")
@_source("REF-OSELEDETS-TYRTYSHNIKOV-2010", where=None, relation="background")
def fit_function_train(
    function: Callable[[Vector], float],
    rules: Sequence[Rule],
    *,
    tolerance: float = 1e-8,
    max_rank: int = 60,
    seed: int = 0,
) -> FunctionTrain:
    """Approximate a function of several independent variables.

    Args:
        function: Returns a number for a tuple with one value per variable.
        rules: Nodes and weights for every variable, for example from
            :func:`~uncertis.numerics.uniform_gauss_rule`.
        tolerance: Largest error at the nodes relative to the largest value.
        max_rank: Largest rank.
        seed: Seed of the random nodes for the test.

    Returns:
        The function as a tensor train.

    Raises:
        ValueError: If a rule is not valid.

    Equation:
        [EQ-TEN-FUN-001].

    References:
        [EQ-TEN-FUN-001], [REF-OSELEDETS-TYRTYSHNIKOV-2010].

    """
    nodes, weights, factors = [], [], []
    for points, parts in rules:
        x, w = tuple(map(float, points)), tuple(map(float, parts))
        if len(x) != len(w) or not x or len(set(x)) != len(x):
            raise ValueError("a rule needs different nodes with one weight each")
        if abs(math.fsum(w) - 1.0) > 1e-9:
            raise ValueError("the weights of a rule must add to one")
        nodes.append(x)
        weights.append(w)
        factors.append(_barycentric(x))
    found = interpolate_tensor(
        lambda index: function(tuple(x[i] for x, i in zip(nodes, index, strict=True))),
        [len(x) for x in nodes],
        tolerance=tolerance,
        max_rank=max_rank,
        seed=seed,
    )
    return FunctionTrain(
        train=found.train,
        nodes=tuple(nodes),
        weights=tuple(weights),
        evaluations=found.evaluations,
        error=found.sampled_error,
        converged=found.converged,
        _factors=tuple(factors),
    )


@_equation("EQ-TEN-FUN-001")
def _barycentric(nodes: Sequence[float]) -> Vector:
    """Return the factors of the barycentric interpolation formula.

    References:
        [EQ-TEN-FUN-001]. ``1 / prod_(j != k) (x_k - x_j)``, up to a common factor.

    """
    span = 0.25 * (max(nodes) - min(nodes)) or 1.0
    found = []
    for k, x in enumerate(nodes):
        value = 1.0
        for j, y in enumerate(nodes):
            if j != k:
                value *= (x - y) / span
        found.append(1.0 / value)
    top = max(map(abs, found))
    return tuple(v / top for v in found)


@_equation("EQ-TEN-DIFF-001")
def _lagrange(x: Any, nodes: Sequence[float]) -> list[Any]:
    """Return the Lagrange polynomials of some nodes at any kind of number.

    References:
        [EQ-TEN-DIFF-001]. ``prod_(i != j) (x - x_i) / (x_j - x_i)``, from the products
        over the nodes in front and behind.

    """
    distances = [x - node for node in nodes]
    behind: list[Any] = [1.0]
    for distance in reversed(distances[1:]):
        behind.append(behind[-1] * distance)
    behind.reverse()
    found = []
    front: Any = 1.0
    for j, node in enumerate(nodes):
        scale = math.prod(node - other for i, other in enumerate(nodes) if i != j)
        found.append(front * behind[j] * (1.0 / scale))
        front = front * distances[j]
    return found
