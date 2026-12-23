"""Tensor methods: tables and functions with many variables.

A table over ten variables with ten values each has ten billion entries. If the
variables interact weakly between groups, a few thousand numbers describe it, and
they can be found from a few thousand entries. Integrals, variances and
sensitivity indices of functions of many variables become exact sums of small
matrix products.

Main entry points:
    ``interpolate_tensor``: a tensor train from single entries.
    ``fit_function_train``: a function of many variables, with its mean, variance
        and all Sobol indices.
    ``TensorTrain``: algebra, norms, contraction and truncation.
    ``tucker_decomposition``, ``canonical_decomposition``: other forms for tables
        that are known completely.

Assumptions:
    The ranks are moderate, which is a property of the function and of the order
    of its variables.

Common pitfalls:
    - A failure to find small ranks is reported by ``converged``, not hidden.

Guide: docs/foundations/tensor-trains.md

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
from uncertis.numerics.tensor.cross import CrossResult, interpolate_tensor
from uncertis.numerics.tensor.decompositions import (
    CanonicalForm,
    TuckerForm,
    canonical_decomposition,
    train_decomposition,
    tucker_decomposition,
)
from uncertis.numerics.tensor.functions import FunctionTrain, fit_function_train
from uncertis.numerics.tensor.krylov import tensor_conjugate_gradient, tensor_gmres
from uncertis.numerics.tensor.matrix import TensorMatrix, TensorMatrixOperator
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
from uncertis.numerics.tensor.train import TensorRankWarning, TensorTrain, Truncation

__all__ = [
    "CanonicalForm",
    "CertifiedError",
    "CrossResult",
    "ExponentialSum",
    "FunctionTrain",
    "IndefiniteError",
    "SeparableInverse",
    "SeparableSolution",
    "TensorMatrix",
    "TensorMatrixOperator",
    "TensorRankWarning",
    "TensorSolution",
    "TensorTrain",
    "Truncation",
    "TuckerForm",
    "canonical_decomposition",
    "certify_distance",
    "certify_kronecker_solution",
    "certify_residual",
    "certify_solution",
    "exponential_sum",
    "fit_function_train",
    "interpolate_tensor",
    "invert_kronecker_sum",
    "solve_tensor_system",
    "tensor_conjugate_gradient",
    "tensor_gmres",
    "tensor_residual",
    "train_decomposition",
    "tucker_decomposition",
]
