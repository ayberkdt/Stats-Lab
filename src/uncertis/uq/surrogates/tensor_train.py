"""Tensor-train surrogate of a probabilistic model with many inputs.

A polynomial chaos expansion of degree ``p`` in ``d`` inputs has a number of terms
that grows like ``d^p``. A tensor train needs a number of runs that grows linearly
with ``d`` as long as the inputs interact weakly between the two halves of their
list ([EQ-TEN-FUN-001]). Mean, variance and all Sobol indices follow exactly from
the train ([EQ-TEN-FUN-002]).

The nodes are those of a Gauss rule in standard variables: the normal scores of
the inputs for the basis ``"hermite"``, the position in the interval for uniform
inputs and the basis ``"legendre"``.

Main entry points:
    ``fit_tensor_train``: from a :class:`~uncertis.uq.modeling.ProbabilisticModel`.
    ``TensorTrainSurrogate``: predictions, moments and Sobol indices.

Assumptions:
    A smooth quantity of interest, and independent inputs for the Sobol indices.

Common pitfalls:
    - ``converged`` speaks about the nodes. Whether they are dense enough is shown
      by a second fit with more nodes.
    - The order of the inputs matters for the ranks. Put inputs that interact next
      to each other.

References:
    [EQ-TEN-FUN-001], [EQ-TEN-FUN-002], [REF-OSELEDETS-TYRTYSHNIKOV-2010],
    [REF-BALLESTER-RIPOLL-ETAL-2019].

"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics import normal_gauss_rule, uniform_gauss_rule
from uncertis.numerics.tensor import FunctionTrain, fit_function_train
from uncertis.uq.modeling import JointInput, ProbabilisticModel
from uncertis.uq.surrogates.polynomial_chaos import _check_basis, _standardize

__all__ = ["TensorTrainSobol", "TensorTrainSurrogate", "fit_tensor_train"]

Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class TensorTrainSobol:
    """First-order and total Sobol indices by input name.

    Attributes:
        first_order: Share of the variance that an input explains alone.
        total_order: Share of the variance in which an input takes part.
        variance: Variance of the quantity.

    References:
        [EQ-TEN-FUN-002], [REF-BALLESTER-RIPOLL-ETAL-2019].

    """

    first_order: Mapping[str, float]
    total_order: Mapping[str, float]
    variance: float


@dataclass(frozen=True, slots=True)
class TensorTrainSurrogate:
    """A fitted tensor train of one quantity of a model.

    Attributes:
        quantity: Name of the quantity.
        inputs: The joint law of the inputs.
        basis: ``"hermite"`` or ``"legendre"``.
        function: The train in the standard variables.

    References:
        [EQ-TEN-FUN-001], [REF-OSELEDETS-TYRTYSHNIKOV-2010].

    """

    quantity: str
    inputs: JointInput = field(repr=False)
    basis: str
    function: FunctionTrain

    @_equation("EQ-TEN-FUN-001")
    def predict(self, x: Sequence[float]) -> float:
        """Return the approximated quantity for physical inputs.

        Args:
            x: Inputs in the order of the model.

        References:
            [EQ-TEN-FUN-001]. The inputs are transformed to standard variables.

        """
        return self.function(_standardize(self.inputs, self.basis, x))

    @property
    @_equation("EQ-TEN-FUN-002")
    def mean(self) -> float:
        """Return the mean of the quantity.

        References:
            [EQ-TEN-FUN-002]. The train is contracted with the weights.

        """
        return self.function.mean

    @property
    @_equation("EQ-TEN-FUN-002")
    def variance(self) -> float:
        """Return the variance of the quantity.

        References:
            [EQ-TEN-FUN-002]. The train is contracted twice.

        """
        return self.function.variance

    @_equation("EQ-TEN-FUN-002")
    def _places(self, names: Collection[str]) -> list[int]:
        """Return the positions of inputs.

        Raises:
            ValueError: If the inputs are dependent or a name is unknown.

        References:
            [EQ-TEN-FUN-002]. No equation is evaluated.

        """
        if not self.inputs.is_independent:
            raise ValueError("Sobol indices need independent inputs")
        known = [item.name for item in self.inputs.inputs]
        missing = [name for name in names if name not in known]
        if missing:
            raise ValueError(f"unknown inputs: {missing}")
        return [known.index(name) for name in names]

    @_equation("EQ-TEN-FUN-002")
    def closed_index(self, names: Collection[str]) -> float:
        """Return the share of the variance that a group of inputs explains.

        Raises:
            ValueError: If the inputs are dependent or a name is unknown.

        References:
            [EQ-TEN-FUN-002]. The group may have any size.

        """
        return self.function.closed_index(self._places(names))

    @_equation("EQ-TEN-FUN-002")
    def total_index(self, names: Collection[str]) -> float:
        """Return the share of the variance in which a group takes part.

        Raises:
            ValueError: If the inputs are dependent or a name is unknown.

        References:
            [EQ-TEN-FUN-002]. The group may have any size.

        """
        return self.function.total_index(self._places(names))

    @_equation("EQ-TEN-FUN-002")
    @_source("REF-BALLESTER-RIPOLL-ETAL-2019", where=None, relation="background")
    def sobol_indices(self) -> TensorTrainSobol:
        """Return the first-order and total indices of all inputs.

        Raises:
            ValueError: If the inputs are dependent.

        Equation:
            [EQ-TEN-FUN-002].

        References:
            [EQ-TEN-FUN-002], [REF-BALLESTER-RIPOLL-ETAL-2019].

        """
        names = [item.name for item in self.inputs.inputs]
        return TensorTrainSobol(
            first_order={name: self.closed_index([name]) for name in names},
            total_order={name: self.total_index([name]) for name in names},
            variance=self.variance,
        )


@_equation("EQ-TEN-FUN-001")
@_source("REF-OSELEDETS-TYRTYSHNIKOV-2010", where=None, relation="background")
def fit_tensor_train(
    model: ProbabilisticModel,
    quantity: str | None = None,
    *,
    nodes: int = 7,
    basis: str = "hermite",
    tolerance: float = 1e-6,
    max_rank: int = 40,
    seed: int = 0,
) -> TensorTrainSurrogate:
    """Build a tensor-train surrogate of one quantity of a model.

    Args:
        model: The model; its runs are counted as usual.
        quantity: Name of the quantity, the first one by default.
        nodes: Number of Gauss points per input.
        basis: ``"hermite"`` for any continuous input law, ``"legendre"`` for
            independent uniform inputs.
        tolerance: Largest error at the nodes relative to the largest value.
        max_rank: Largest rank.
        seed: Seed of the random nodes of the final test.

    Returns:
        The surrogate.

    Raises:
        ValueError: If the basis does not fit the inputs or a name is unknown.

    Equation:
        [EQ-TEN-FUN-001].

    References:
        [EQ-TEN-FUN-001], [REF-OSELEDETS-TYRTYSHNIKOV-2010].

    """
    name = model.quantity_names[0] if quantity is None else quantity
    model.quantity(name)
    _check_basis(model.inputs, basis)
    rule = normal_gauss_rule(nodes) if basis == "hermite" else uniform_gauss_rule(nodes)

    @_equation("EQ-TEN-FUN-001")
    def run(standard: Vector) -> float:
        """Return the quantity for one node.

        References:
            [EQ-TEN-FUN-001]. The standard variables are mapped to the inputs.

        """
        if basis == "hermite":
            point = model.inputs.from_standard_normal(standard)
        else:
            point = tuple(
                item.distribution.quantile(0.5 * (1.0 + z))
                for item, z in zip(model.inputs.inputs, standard, strict=True)
            )
        return float(model.evaluate(point)[name])

    return TensorTrainSurrogate(
        quantity=name,
        inputs=model.inputs,
        basis=basis,
        function=fit_function_train(
            run,
            [rule] * model.dimension,
            tolerance=tolerance,
            max_rank=max_rank,
            seed=seed,
        ),
    )
