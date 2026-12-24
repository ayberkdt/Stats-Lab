"""Tensor methods: tables and functions with many variables.

A table over ten variables with ten values each has ten billion entries. If the
variables interact weakly between groups, a few thousand numbers describe it, and
they can be found from a few thousand entries. Integrals, variances and
sensitivity indices of functions of many variables become exact sums of small
matrix products.

Main entry points:
    ``interpolate_tensor``, ``train_decomposition``, ``complete_train``: a tensor train
        from single entries, from a whole table, from scattered entries.
    ``fit_function_train``: a function of many variables, with its mean, variance
        and all Sobol indices.
    ``TensorTrain``, ``TensorMatrix``: algebra, norms, contraction and truncation of
        tables and of matrices between them.
    ``solve_tensor_system``, ``invert_kronecker_sum``: linear systems, the second one
        with a bound of its error.
    ``solve_parametric_system``: linear systems with many uncertain parameters, with a
        bound of the error of the mean value.
    ``certify_solution``: a proof of an error in exact arithmetic.
    ``train_model``: a function of many variables with a proved error everywhere.
    ``evolve_linear_train``, ``evolve_train``, ``evolve_projected``: tables that change
        with time.
    ``TangentSpace``, ``minimize_on_trains``: directions and minima with fixed ranks.
    ``adjoint_solution``, ``core_gradients``: derivatives.
    ``approximate_density``, ``TensorDensity``: probability densities.
    ``QuanticsGrid``: very fine grids in binary digits.
    ``tucker_decomposition``, ``canonical_decomposition``,
        ``hierarchical_decomposition``: other forms for tables that are known
        completely.

Assumptions:
    The ranks are moderate, which is a property of the function and of the order
    of its variables.

Common pitfalls:
    - A failure to find small ranks is reported by ``converged``, not hidden.
    - A limit for the ranks can break a tolerance. ``Truncation.met`` and
      ``TensorSolution.converged`` say whether it did.

Guide: docs/foundations/tensor-trains.md and docs/foundations/tensor-computing.md

References:
    [EQ-TEN-TT-001], [EQ-TEN-CROSS-001], [EQ-TEN-FUN-001], [REF-OSELEDETS-2011],
    [REF-KOLDA-BADER-2009].

"""

from uncertis.numerics.tensor.certified import (
    CertifiedError,
    certify_distance,
    certify_kronecker_solution,
    certify_residual,
    certify_solution,
)
from uncertis.numerics.tensor.completion import CompletedTrain, complete_train
from uncertis.numerics.tensor.cross import CrossResult, interpolate_tensor
from uncertis.numerics.tensor.decompositions import (
    CanonicalForm,
    TuckerForm,
    canonical_decomposition,
    train_decomposition,
    tucker_decomposition,
)
from uncertis.numerics.tensor.densities import TensorDensity
from uncertis.numerics.tensor.density_fitting import (
    DensityApproximation,
    LayeredDensity,
    LayeredMargin,
    MarginalLaw,
    ProductLaw,
    SampledDensity,
    approximate_density,
)
from uncertis.numerics.tensor.derivatives import (
    AdjointSolution,
    Perturbation,
    TruncationDerivative,
    adjoint_solution,
    contract_numbers,
    core_direction,
    core_gradients,
    solution_jacobian,
    truncation_derivative,
)
from uncertis.numerics.tensor.dynamics import (
    TrainEvolution,
    conserving_truncation,
    evolve_linear_train,
    evolve_projected,
    evolve_split,
    evolve_train,
)
from uncertis.numerics.tensor.enclosures import (
    ModelError,
    TrainModel,
    ValueMoments,
    train_model,
    train_model_from_coefficients,
    train_model_variables,
)
from uncertis.numerics.tensor.functions import FunctionTrain, fit_function_train
from uncertis.numerics.tensor.hierarchical import (
    HierarchicalForm,
    hierarchical_decomposition,
)
from uncertis.numerics.tensor.krylov import tensor_conjugate_gradient, tensor_gmres
from uncertis.numerics.tensor.matrix import TensorMatrix, TensorMatrixOperator
from uncertis.numerics.tensor.parametric import (
    ParametricSolution,
    ParametricSystem,
    SystemQuantity,
    solve_parametric_system,
)
from uncertis.numerics.tensor.piecewise import PiecewiseGrid, PiecewiseLaw
from uncertis.numerics.tensor.quantics import (
    QuanticsGrid,
    interpolate_on_grid,
    join_indices,
    quantics_laplacian,
    quantics_shift,
    split_indices,
)
from uncertis.numerics.tensor.separable import (
    ExponentialSum,
    SeparableInverse,
    SeparableSolution,
    exponential_sum,
    invert_kronecker_sum,
)
from uncertis.numerics.tensor.systems import (
    IndefiniteError,
    TensorSolution,
    solve_tensor_system,
    tensor_residual,
)
from uncertis.numerics.tensor.tangent import (
    TangentSpace,
    TangentVector,
    TrainMinimum,
    minimize_on_trains,
)
from uncertis.numerics.tensor.train import TensorRankWarning, TensorTrain, Truncation

__all__ = [
    "AdjointSolution",
    "CanonicalForm",
    "CertifiedError",
    "CompletedTrain",
    "CrossResult",
    "DensityApproximation",
    "ExponentialSum",
    "FunctionTrain",
    "HierarchicalForm",
    "IndefiniteError",
    "LayeredDensity",
    "LayeredMargin",
    "MarginalLaw",
    "ModelError",
    "Perturbation",
    "PiecewiseGrid",
    "PiecewiseLaw",
    "ProductLaw",
    "QuanticsGrid",
    "SampledDensity",
    "SeparableInverse",
    "SeparableSolution",
    "TangentSpace",
    "TangentVector",
    "TensorDensity",
    "TensorMatrix",
    "TensorMatrixOperator",
    "TensorRankWarning",
    "TensorSolution",
    "TensorTrain",
    "TrainEvolution",
    "TrainMinimum",
    "TrainModel",
    "Truncation",
    "TruncationDerivative",
    "TuckerForm",
    "ValueMoments",
    "adjoint_solution",
    "approximate_density",
    "canonical_decomposition",
    "certify_distance",
    "certify_kronecker_solution",
    "certify_residual",
    "certify_solution",
    "complete_train",
    "conserving_truncation",
    "contract_numbers",
    "core_direction",
    "core_gradients",
    "evolve_linear_train",
    "evolve_projected",
    "evolve_split",
    "evolve_train",
    "exponential_sum",
    "fit_function_train",
    "hierarchical_decomposition",
    "interpolate_on_grid",
    "interpolate_tensor",
    "invert_kronecker_sum",
    "join_indices",
    "minimize_on_trains",
    "quantics_laplacian",
    "quantics_shift",
    "solution_jacobian",
    "solve_tensor_system",
    "split_indices",
    "tensor_conjugate_gradient",
    "tensor_gmres",
    "tensor_residual",
    "train_decomposition",
    "train_model",
    "train_model_from_coefficients",
    "train_model_variables",
    "truncation_derivative",
    "tucker_decomposition",
    "ParametricSolution",
    "ParametricSystem",
    "SystemQuantity",
    "solve_parametric_system",
]
