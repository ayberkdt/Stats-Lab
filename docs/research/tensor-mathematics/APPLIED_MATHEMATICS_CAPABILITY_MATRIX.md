# Capability matrix of the applied mathematics

What exists after the branch on tensor mathematics (ADR-0629 to ADR-0636), what it promises,
and what stands behind the promise. The state before the branch is in the
[audit](README.md). Limits are collected in
[KNOWN_MATHEMATICAL_LIMITATIONS.md](KNOWN_MATHEMATICAL_LIMITATIONS.md). The next step, on groups, operators and
sets (ADR-0637 to ADR-0671), has its [own matrix](../groups-and-operators/CAPABILITIES.md).

## 1. Kinds of statements

| Kind | Meaning |
|---|---|
| exact | an identity that holds for the numbers of the program: rational arithmetic, or an algebraic step without an approximation up to rounding |
| proved | a bound that holds with all rounding errors |
| bounded | a bound from a theorem, evaluated in floating-point numbers; rounding errors enter with an allowance |
| statistical | holds with a stated confidence |
| estimated | measured afterwards; no guarantee |
| heuristic | no statement about the error |

`converged` is none of these. It says that a number that was computed afterwards is below a
tolerance; the kind of this number is given here.

## 2. Tensors with many indices

"Before" uses the classes of the audit: 1 there, 2 partly, 3 mathematics there, 4 missing.

| Capability | Interface in `numerics.tensor` | Before | Statement | Checked against |
|---|---|---|---|---|
| Decomposition and truncation of tables | `TensorTrain`, `train_decomposition` | 2 | bounded: the error is computed from what is dropped | complete tables, scales from `1e-300` to `1e300` |
| Matrices in train form | `TensorMatrix` | 4 | exact algebra; bounds of the spectral norm | dense matrices |
| Linear systems | `solve_tensor_system`, `tensor_gmres`, `tensor_conjugate_gradient` | 4 | estimated: residual computed anew; bounded with a known smallest singular value | elimination of the complete system |
| Inverse of a Kronecker sum | `invert_kronecker_sum`, `exponential_sum` | 4 | bounded, without the condition number | complete matrices |
| Certificates of solutions | `certify_solution`, `certify_residual`, `certify_distance`, `certify_kronecker_solution` | 4 | proved | rational arithmetic |
| Linear systems with uncertain parameters | `solve_parametric_system` | 4 | bounded; the lower bound of the matrix is proved | dense solutions at Gauss points |
| Tucker, canonical and hierarchical form | `tucker_decomposition`, `canonical_decomposition`, `hierarchical_decomposition` | 1 to 4 | the error is formed | complete tables |
| Fine grids in binary digits | `QuanticsGrid`, `quantics_laplacian` | 4 | exact operators; estimated interpolation | closed forms |
| Completion from scattered entries, also with wrong ones | `complete_train` | 4 | estimated; statistical for the share of wrong entries | tables that are known completely |
| Trains with fixed ranks | `TangentSpace`, `minimize_on_trains`, `FixedRankMatrices` | 3 | exact projections; estimated minima | dense projections, closed forms |
| Evolution of tables | `evolve_linear_train`, `evolve_train`, `evolve_projected`, `evolve_split` | 4 | bounded for linear equations with a known growth, else estimated | complete solutions, orders |
| Derivatives of tables and solutions | `core_gradients`, `adjoint_solution`, `solution_jacobian`, `truncation_derivative` | 3 | bounded by the two residuals | differences with high precision |
| Densities | `approximate_density`, `TensorDensity`, `LayeredDensity` | 4 | exact margins and quantiles of the approximation; estimated distance to the target | normal laws, quadrature |
| Functions of many variables, from values | `fit_function_train`, `interpolate_tensor` | 1 | estimated | closed forms |
| Functions of many variables, from a formula | `train_model`, `TrainModel` | 4 | proved | arithmetic with 40 digits |

## 3. Equations and applications that use them

| Capability | Interface | Before | Statement | Checked against |
|---|---|---|---|---|
| Elliptic equations on boxes, also with parameters | `numerics.pde.solve_box_problem` | 4 | bounded for polynomial data, else estimated | closed forms, finite elements |
| Fokker-Planck, exit times, committors | `dynamics.stochastic.TensorDiffusionGrid` | 3 | bounded on the grid if the growth is known, else estimated | `DiffusionGrid`, moments of linear processes |
| Optimal feedback | `dynamics.control.solve_tensor_feedback` | 3 | estimated: residual, and the cost of a closed loop | Riccati equations, optimized trajectories |
| Bayesian inversion | `inverse.tensor_posterior` | 4 | statistical with weighted samples or a chain | normal posteriors, grids |
| Any density as an uncertain input | `uq.modeling.joint_input_from_density` | 4 | exact for the density | quadrature |
| Mean, deviation, moments, Sobol indices of a formula | `uq.propagation.certify_response` | 3 | proved | function trains, quadrature, closed forms |
| Probabilities of the same formula | `CertifiedResponse.probability_above` | 3 | proved, wide for rare events | closed forms, semidefinite programs |
| The same from random points | `CertifiedResponse.sampled_probability` | 3 | statistical | closed forms |
| Probabilities from an equation with parameters | `uq.propagation.response_from_coefficients` | 4 | kind of the weakest part | closed forms |
| Best bound of a probability from uncertain moments | `numerics.optimize.polynomial.bound_exceedance` | 3 | proved | linear and semidefinite programs |
| Chebyshev series that are checked afterwards | `numerics.verified.verified_series` | 3 | proved | arithmetic with 40 digits |

## 4. Tensors with coordinates

| Capability | Interface in `numerics.geometry` | Before | Statement | Checked against |
|---|---|---|---|---|
| Algebra and changes of coordinates | `Tensor`, `CoordinateMap` | 4 | exact with fractions | identities without a tolerance |
| Connection, covariant derivative, curvature | `Metric` | 4 | exact with fractions, else rounding errors | black-hole metrics, Bianchi identities |
| Differential forms, Hodge dual, Stokes | `DifferentialForm` | 4 | exact with fractions; estimated integrals | `d d = 0`, Cartan's formula |
| Geodesics, exponential map, parallel transport | `GeodesicFlow` | 4 | estimated | great circles, GeographicLib |

## 5. What the branch stands on

| Area | Decision record | Strongest statement |
|---|---|---|
| Intervals, affine forms, Taylor models, verified linear algebra, zeros, minima, differential equations | ADR-0619 | proved |
| Taylor integration, variational equations, continuation, invariant manifolds, three-body problem | ADR-0620 | proved with `numerics.verified`, else estimated |
| Symplectic, variational and Lie group integrators | ADR-0621 | exact invariants up to rounding |
| Riccati equations, collocation, differential dynamic programming, covariance steering | ADR-0622 | estimated residuals |
| Cones, sums of squares, probability bounds from moments, Lyapunov functions | ADR-0623 | proved in fractions |
| Stochastic differential equations, exit times, committors | ADR-0625 | estimated, statistical |
| Chebyshev series, goal-oriented finite elements | ADR-0626 | estimated; proved in one dimension |
| Certified propagation by boxes, also with differential equations | ADR-0627 | proved |

## 6. The rest of the programme

| Topic of the programme | State |
|---|---|
| Lie groups: integration | there (ADR-0621) |
| Lie groups: filtering | error-state filter for attitudes (`engineering.aerospace`), uncertainty of rotations (`measurement.frames`); no general filter on groups |
| Probability laws on manifolds | not started |
| Verified integration, enclosures of flows | there (ADR-0619, ADR-0620) |
| Reachable sets, barrier certificates | Lyapunov functions and regions of attraction only (ADR-0623) |
| Matrix functions, transfer operators, Koopman operators | not started, apart from the exponential for linear systems |
| Stochastic partial differential equations, homogenization | not started |
| Computational topology, fractional calculus | not started |
| Lean proofs | ten statements about errors of trains, see the [verification report](SCIENTIFIC_VERIFICATION_REPORT.md) |

"Not started" means that nothing in the library claims to do it.
