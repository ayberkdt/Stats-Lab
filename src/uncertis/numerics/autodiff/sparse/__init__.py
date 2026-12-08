"""Sparse automatic differentiation: patterns, colorings and recovery.

A Jacobian or Hessian with a known sparsity pattern is obtained from a
number of derivative sweeps that depends on the pattern, not on the size:
the pattern is detected or supplied, a graph built from it is colored, the
function is differentiated along one direction per color, and the entries
are read off the compressed result.

Experimental (unreleased; ADR-0560).

References:
    [EQ-AD-SPARSITY-001], [EQ-AD-COLOR-001], [EQ-AD-COMPRESS-001],
    [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

"""

from uncertis.numerics.autodiff.sparse.coloring import (
    ORDERINGS,
    Coloring,
    acyclic_coloring,
    column_coloring,
    greedy_coloring,
    is_acyclic_coloring,
    is_column_partition,
    is_proper_coloring,
    is_star_coloring,
    row_coloring,
    star_coloring,
    static_order,
)
from uncertis.numerics.autodiff.sparse.compression import (
    CHECKS,
    HESSIAN_METHODS,
    JACOBIAN_METHODS,
    CompressionPlan,
    SparseHessian,
    SparseJacobian,
    plan_jacobian,
    recover_hessian_direct,
    recover_hessian_substitution,
    recover_jacobian,
    seed_matrix,
    sparse_hessian,
    sparse_jacobian,
)
from uncertis.numerics.autodiff.sparse.detection import (
    DependencyTracer,
    DetectedSparsity,
    hessian_sparsity,
    jacobian_sparsity,
)
from uncertis.numerics.autodiff.sparse.pattern import Graph, SparsityPattern

__all__ = [
    "CHECKS",
    "HESSIAN_METHODS",
    "JACOBIAN_METHODS",
    "ORDERINGS",
    "Coloring",
    "CompressionPlan",
    "DependencyTracer",
    "DetectedSparsity",
    "Graph",
    "SparseHessian",
    "SparseJacobian",
    "SparsityPattern",
    "acyclic_coloring",
    "column_coloring",
    "greedy_coloring",
    "hessian_sparsity",
    "is_acyclic_coloring",
    "is_column_partition",
    "is_proper_coloring",
    "is_star_coloring",
    "jacobian_sparsity",
    "plan_jacobian",
    "recover_hessian_direct",
    "recover_hessian_substitution",
    "recover_jacobian",
    "row_coloring",
    "seed_matrix",
    "sparse_hessian",
    "sparse_jacobian",
    "star_coloring",
    "static_order",
]
