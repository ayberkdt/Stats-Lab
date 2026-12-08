# ADR-0563: Sparse derivatives as providers of the solvers

- Status: Accepted
- Date: 2026-12-08

## Context

ADR-0560 added detection of sparsity patterns, colorings and compressed
Jacobians and Hessians. The solvers did not use them. The matrix-free
Levenberg-Marquardt solver takes the two Jacobian products as callbacks and,
fed by differentiation, pays one derivative sweep of the residual per
product. The sparse interior-point method takes sparse Jacobians and
Hessians that the caller has to write by hand.

## Decision

`uncertis.numerics.optimize.sparse_derivatives` adds providers that turn one
function, written with arithmetic operators and the elementary functions of
the library, into the derivative objects the solvers take.

- `SparseJacobianProvider` and `SparseHessianProvider` detect the pattern at
  the first point and reuse it, with its coloring, at every later point, so
  that each point costs as many derivative sweeps as there are colors
  ([EQ-OPT-SPD-001]). If the detection met a comparison or a read of a
  value, the pattern is that of the branch taken; it is then detected again
  at every new point. A supplied pattern is checked by detection at the
  first point. The result of the last point is kept.
- `sparse_least_squares` runs the existing matrix-free solver with products
  taken from the assembled sparse Jacobian ([EQ-OPT-SPD-002]). The solver,
  its damping and its stopping rules are unchanged.
- `SparseWeightedHessianProvider` returns `sum_i w_i grad^2 c_i(x)` with a
  pattern detected once for unit weights, and `sparse_derivative_problem`
  declares a `SparseNonlinearProblem` whose gradient (one reverse sweep),
  Jacobians and Hessians all come from the functions ([EQ-OPT-SPD-003]).

Every provider counts assembled matrices, derivative sweeps, detections and
products. No dense matrix is formed unless `dense` is called.

No solver was changed. The providers are a layer between the functions and
the existing interfaces, so the dense and the matrix-free routes remain and
can be compared with the sparse one on the same problem.

### Not decided here

- **A sparse direct least-squares step.** The inner solver of the
  matrix-free route stays a Krylov iteration; a factorization of the sparse
  normal or augmented system is not built.
- **Use in calibration, design and Fisher information routines**, which
  still take dense Jacobians.
- **Partial separability and bidirectional compression** beyond what
  ADR-0560 offers.

## Consequences

- Derivative sweeps per iterate fall from the number of Jacobian products of
  the inner iteration to the number of colors. On a banded residual of 30
  unknowns a run takes 21 sweeps in 7 assemblies against 634 for products
  taken by differentiation (counts from the test of that case).
- The iterates agree with the matrix-free route to rounding, not bit for
  bit: the products differ in the last place, and the inner iteration can
  then take a few more or fewer steps (640 products against 634 in the same
  case).
- Assembling does not pay for a dense Jacobian, where the number of colors
  is the number of variables.
- A function with data-dependent branches pays a detection at every point.
  This is the safe choice and is reported by `value_dependent`.

## Verification

`tests/test_sparse_derivative_solvers.py` checks the providers against
Jacobians and Hessians derived by hand and against dense reverse-mode
differentiation, the reuse of the pattern and its renewed detection across a
branch whose two sides have different patterns, the agreement of the
iterates of `sparse_least_squares` with the matrix-free route and of its
solution with the dense solver, the agreement of the interior-point iterates
with those from hand-written derivatives on five problems (including the
matrix-free convex route), that no dense matrix is formed in either solver,
and the counts.

`tools/mutation_check.py` registers eight mutants (`structure_spd_*`): a
pattern that is not detected again across a branch, a cache that ignores
the point, an adjoint product that is the forward product, a supplied
pattern that is not checked, sweeps counted from the last Jacobian only,
constraint blocks that are exchanged, affine rows that receive a Hessian,
and a misnamed argument. All eight are killed.

## References

[EQ-OPT-SPD-001], [EQ-OPT-SPD-002], [EQ-OPT-SPD-003], [EQ-AD-SPARSITY-001]
to [EQ-AD-COMPRESS-004], [EQ-OPT-OLM-001], [EQ-OPT-IPSPARSE-001],
[REF-GEBREMEDHIN-MANNE-POTHEN-2005], [REF-NOCEDAL-WRIGHT-2006]. ADR-0560.
