# Dependency graph of the structure-exploiting infrastructures

Two relations are recorded: what an infrastructure needs before it can be
built (prerequisites), and which existing code would use it (consumers). The
consumers are files of the checkout at the date of the audit
([repository-audit.md](repository-audit.md)); a consumer is listed when its
present implementation contains the cost or the limit the infrastructure
removes, not because the two share a topic.

## Layer constraint

`tests/test_architecture.py` assigns each package a layer and allows imports
downward only. `uncertis.core`, `uncertis.numerics` and
`uncertis.numerics.linalg` are in the lowest layer; `uncertis.uq` and
`uncertis.inverse` are above it. Three consequences shape the graph:

1. Infrastructure placed in `uncertis.numerics` may use only `core`,
   `numerics` and `numerics.linalg`.
2. The adaptive Runge-Kutta integrator (`inverse/adjoint/adaptive.py`) and the
   interval type (`uq/pbox/intervals.py`) are above that layer. Jet transport
   with step-size control and Taylor models with interval remainders cannot
   import them from `numerics`; either the consumers live in a higher layer,
   or the two lower-level pieces are provided in `numerics` first. That
   choice is recorded as open items O-3 and O-4 in the ledger.
3. The index enumeration `multi_indices` of `uq/surrogates/polynomial_chaos.py`
   cannot be imported by the power series package; the package has its own
   enumeration, and a test compares the two orders.

## Prerequisites between infrastructures

An arrow reads "is needed by".

```text
truncated power series (A) ------> jet transport, state transition tensors (B)
        |                                   |
        |                                   v
        |                          moment propagation (B), domain splitting (D)
        v                                   |
Taylor models (D) <--- interval arithmetic in the lowest layer (D, open)
                                            v
sparsity patterns (A) --> coloring (A) --> compressed Jacobians, Hessians (A)
        |                                   |
        |                                   v
        |                        sparse derivatives in the solvers (B)
        v                                   |
factor graphs: linearization (D) <----------+
        ^
        |
state-space Gaussian processes (B) --> Gaussian process factors (D)
        ^
        |
continuous-to-discrete conversion, Lyapunov equation (B)

semiseparable operators (B) --> linear-time kernel solves (B)

low-rank blocks: cross approximation (C) --> hierarchical formats (C, D)
        |                                         |
        v                                         v
tensor trains: TT-SVD, rounding, cross (C)   hierarchical covariance in
        |                                    Gaussian processes and inverse
        v                                    problems (C)
polynomial maps stored in tensor-train form (E)

Fourier and spectral infrastructure (separate programme)
        --> stationary covariance on regular grids, circulant embedding,
            fast Gauss transform comparisons (7.5; consumed, not built here)
```

## Consumers of each infrastructure

| Infrastructure | Existing consumer (file under `src/uncertis`) | What the consumer does today | What changes |
|---|---|---|---|
| Truncated power series | `uq/gum/propagation.py` (`propagate_gum`, second-order terms through `hessian`) | First and second order from nested dual numbers | Terms of any order from one evaluation |
| Truncated power series | `engineering/reliability/model_based.py` (`sorm`) | Curvatures from a central-difference Hessian (`2n^2 + 1` model calls) | Exact second derivatives, and higher mixed partials when asked |
| Truncated power series | `measurement/estimation/directional_cubature.py`, `engineering/aerospace/orbit_uncertainty.py` | One model evaluation per cubature node | A polynomial map evaluated at the nodes, with a truncation indicator (stage B) |
| Truncated power series | `inverse/filtering/gaussian_mixture.py` | Unscented push of each mixture component | A local polynomial map per component (stages B and D) |
| Truncated power series | `numerics/ode/fixed_step.py` (`integrate_fixed_step`) | Plain arithmetic on the state | Already transports a series; needs counts, guards and tests (stage B) |
| Sparsity, coloring, compressed derivatives | `numerics/optimize/least_squares/nonlinear_least_squares.py` | Dense Jacobian by central differences | A sparse Jacobian in a number of sweeps set by the coloring (stage B) |
| Sparsity, coloring, compressed derivatives | `numerics/optimize/constrained/interior_point_sparse.py` | The caller builds the sparse Jacobian and Lagrangian Hessian by hand | Both assembled from the model (stage B) |
| Sparsity, coloring, compressed derivatives | `numerics/optimize/constrained/sqp.py`, `interior_point.py` | Quasi-Newton or caller-supplied Hessian | Exact sparse Hessian available (stage B) |
| Sparsity, coloring, compressed derivatives | `numerics/implicit/kkt.py`, `tangent_adjoint.py` | Dense residual Jacobians | Sparse residual Jacobians (stage B) |
| Sparsity, coloring, compressed derivatives | `measurement/design/optimal/` (Fisher information from a dense Jacobian) | Dense `J'J` | Sparse `J` and `J'J` (stage B) |
| Sparsity, coloring, compressed derivatives | `uq/surrogates/physics_informed.py` (collocation and multiple-shooting losses) | Reverse-mode gradients | Banded Jacobians of the defect constraints (stage B) |
| State-space Gaussian processes | `uq/surrogates/gaussian_process.py`, `gp_advanced.py` | Dense Cholesky, cubic in the number of points | Linear cost in the number of time points for one-dimensional inputs (stage B) |
| State-space Gaussian processes | `uq/surrogates/latent_force.py` (`matern_state_space`, private `_discretize`, `_expm`) | A private conversion for three kernels | A shared conversion with a stated error (stage B) |
| State-space Gaussian processes | `inverse/filtering/kalman.py`, `state_space*.py` | Filter, smoother and exact score | Reused as the solver; no second filter is written (stage B) |
| Semiseparable operators | `inverse/forward/elliptic.py` (`TridiagonalFactorization`), `inverse/benchmarks/aristoff_bangerth.py` (a private banded Cholesky) | Private banded solvers | One banded and semiseparable operator family in `numerics.linalg` (stage B) |
| Tensor trains | `uq/surrogates/polynomial_chaos.py`, `sparse_chaos.py` | Dense or sparse coefficient vectors over a chosen index set | Coefficient tensors of full tensor-product bases (stage C) |
| Tensor trains | `inverse/sampling/transport_maps.py`, `numerics/quadrature/` (sparse grids) | Triangular polynomial maps; sparse grids | Conditional-distribution sampling and tensorized quadrature (stage C) |
| Hierarchical matrices | `uq/surrogates/gaussian_process.py`, `stats/processes/random_fields.py` | Dense kernel matrices; a dense Nystrom eigenproblem | Products in near-linear cost with a stated tolerance (stage C); solves (stage D) |
| Hierarchical matrices | `numerics/linalg/krylov.py`, `stochastic_quadrature.py`, `deflated_trace.py` | Take any operator | Unchanged; the hierarchical matrix is one more `LinearOperator` (stage C) |
| Hierarchical matrices | `inverse/function_space/` (prior covariance operators, likelihood-informed subspaces) | Spectral or one-dimensional priors | Covariance operators on scattered points (stage D) |
| Factor graphs | `numerics/linalg/sparse_factorization.py` (`elimination_tree`, `sparse_cholesky`), `sparse_lu.py` | Factor a given matrix | Factor the linearized graph; elimination order from the graph (stage D) |
| Factor graphs | `inverse/filtering/` (Kalman smoother), `inverse/assimilation/` (variational assimilation), `engineering/aerospace/entry_reconstruction.py` (batch reconstruction) | Problem-specific chains | The same estimates as special cases of one graph, which is the cross-check (stage D) |
| Factor graphs | `inverse/benchmarks/orbit.py` (`TwoBodyRangeModel`) | A range-only benchmark for a caller's estimator | A batch and incremental estimate with marginal covariances (stage D) |

## What this programme consumes and does not build

| Needed here | Provided by | Used for |
|---|---|---|
| Fast transforms, circulant and Toeplitz operators | Fourier and spectral infrastructure (`uncertis.numerics.transforms`) | Reference solutions for stationary covariance on regular grids (benchmark of 5.8), circulant-embedding sampling as a baseline for hierarchical sampling, tensor-train operators built from one-dimensional transforms (7.5) |
| Dense kernels, factorizations, Krylov solvers | `uncertis.numerics.linalg` | Leaf blocks of hierarchical formats, cores of tensor trains, banded factors |
| Forward and reverse differentiation | `uncertis.numerics.autodiff` | Seeds of the compressed sweeps; the operand interface the power series implements |
| `NumericalEvidence` | `uncertis.numerics.evidence` | The error statement of every truncation or compression that has one |
