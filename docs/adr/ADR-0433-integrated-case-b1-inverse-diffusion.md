# ADR-0433: Integrated case B1, inverse estimation of a diffusion coefficient

- Status: Accepted (a study under `benchmarks/` with a fast test; no library API changes)
- Date: 2026-12-05

## Context

Document 13 asks for end-to-end studies that show composition of the verified pieces, not a count
of APIs. Case B1 is the inverse heat or diffusion problem with a spatially distributed unknown. The
pieces already in the library are `inverse.EllipticDiffusion1D` (tangent and adjoint products),
`inverse.ReducedFunctional` with `taylor_test` (ADR-0423), `inverse.GaussNewtonOperator` and
`goal_posterior_covariance` (ADR-0424), `inverse.gauss_newton_krylov`, `numerics.optimize.minimize_lbfgs`,
the dense Cholesky and symmetric eigen routines of `numerics.linalg`, and `core.RandomStream`.
Nothing new is added to the package: the study imports only the public API.

## Decision

Files: `benchmarks/case_b1_inverse_diffusion.py` (study and report writer),
`benchmarks/results/case_b1_inverse_diffusion.json` (full-profile report, schema version 1),
`tests/test_case_b1_inverse_diffusion.py` (fast test, reduced profile),
`docs/research/integrated-cases/b1-inverse-diffusion.md` (note with the research questions).

1. **Model.** Steady `-(k u')' = q` on `(0, 1)`, Dirichlet values zero, `n` cells of width `h`, face
   conductances `c_f = 2 k_a k_b / ((k_a + k_b) h)` (interior), `2 k / h` (boundary), jumps
   `w_f = u_f - u_(f-1)`, cell residual `R_i = c_i w_i - c_(i+1) w_(i+1) - h q_i`. The study holds its
   own copy of this scheme, written for any number type (`+ - * /` only when the parameter is `k`
   itself), next to the library model, so that it gives exact rational states for `Fraction` input
   and an independent implementation to compare the library with.
2. **Adjoint, derived here.** With `p_(-1) = p_n = 0`, summation by parts gives
   `p'R = sum_(f=0..n) c_f w_f (p_f - p_(f-1)) - h p'q`, hence
   `(R_m' p)_j = sum_f (dc_f/dm_j) w_f (p_f - p_(f-1))`, with `dc_f/dk_a = 2 k_b^2 / ((k_a + k_b)^2 h)`,
   `dc_f/dk_b = 2 k_a^2 / ((k_a + k_b)^2 h)` for an interior face and `2/h` at a boundary face;
   `dk/dm = k` for `m = log k`. `R_u = K` is symmetric, so the transposed solve is the same solve.
   The residual scale for `ReducedFunctional` is `| |K||u| + |f| |_inf`. The adjoint is that of the
   discrete residual solved (ADR-0423), not of a continuous equation.
3. **Experiment design.** The truth is sampled on a mesh 16 times finer than the inversion mesh
   (`512` against `32` cells in the full profile), so there is no inverse crime; the discrepancy
   between the two forward maps at the sensors is reported. The exact-discrete case generates the data
   with the inversion model itself and is used for the error decomposition, and a three-cell `Fraction`
   instance for exact verification.
4. **Noise and seeds.** Known Gaussian noise; the noise of each role (train, validation, test),
   of the error-decomposition fit and of each replicate comes from its own child of
   `RandomStream(20261205)` (path `noise/<role>/<index>`), so the streams are separate seeded
   streams. Sensor `j` validates when `j % 6 == 2`, tests when `j % 6 == 5`, trains otherwise.
5. **Prior.** `P = alpha (beta h I + D'D / h)` with `beta = 0.1`: the midpoint rule of the `H^1`
   energy `alpha int (beta x^2 + x'^2)`, so prior and misfit keep their meaning under refinement. The
   strength `alpha` is chosen from a grid by the smallest validation misfit; the selection function
   receives only the training and validation models and data (no experiment object, so no truth and no test sensors); a test also shows that corrupting the truth and the test values leaves it unchanged. The test misfit is computed once at the chosen value.
6. **Routes to the MAP point**, compared through one objective and one gradient (the reduced adjoint
   functional): dense Gauss-Newton (dense Jacobian from adjoint products, dense Hessian, Cholesky,
   Armijo search, stopping on the gradient or when an accepted step changes nothing at the rounding level), `gauss_newton_krylov` (matrix-free), and L-BFGS on the reduced functional. The
   memory of the dense and the matrix-free goal variance is measured with `tracemalloc` in a fresh process and with a fresh model per route (a shared library model charged its evaluation cache to one route only). The
   evidence for an unconstrained problem is the gradient norm and the state and adjoint residuals of
   the reduced functional.
7. **Uncertainty.** The Gauss-Newton Hessian at the MAP point, `J'J/sigma^2 + P`, is a
   `GaussNewtonOperator` with a precision prior; the variance of each goal `c'x` is
   `goal_posterior_covariance` (CG, tolerance 1e-12) and a dense Cholesky solve. The identifiability
   spectrum is that of `P^-1/2 J'J P^-1/2 / sigma^2`, whose nonzero part is the spectrum of the
   `m x m` matrix `J P^-1 J' / sigma^2` (one tridiagonal solve per sensor); the equality of the two
   is checked on a tiny case with a dense computation. The result is the Gauss-Newton Laplace
   approximation, labelled so.
8. **Report.** Shared format for the integrated cases: schema version, problem definition, units,
   assumptions, derivative provider, backend, optimizer and solver settings, model and mesh
   version, seed lineage, budgets, failure handling, objective history, residual evidence, studies,
   validation plan, unresolved findings, timing (machine dependent, outside the tested content) and the
   exact command. NaN is written as `null`.

## Consequences

- The case ties together the reduced functional, the Gauss-Newton operator, the goal posterior and
  the iterative solvers on one problem and shows that they agree.
- Two honest negative findings are recorded in the report: the L-BFGS route does not meet its
  gradient tolerance (it stops on the line search at about 6e-6), and the posterior standard deviation
  of one goal is not a coverage statement (mean z about 1.7 over 30 replicates) because the smoothness
  prior biases the estimate and the truth is not a draw from the prior.
- The study is one-dimensional with one truth field. A two-dimensional case was not run.
- Timings and tracemalloc peaks describe one machine; the test asserts ratios with margin only.

## Verification evidence

Commands run at the repository root (base 9c55d815) with `PYTHONPATH="src;tests"`.

- `python benchmarks/case_b1_inverse_diffusion.py --profile full --output benchmarks/results/case_b1_inverse_diffusion.json`:
  completes in about two minutes on a loaded machine (the memory study starts four fresh processes); the stored JSON is the output.
- `python -m pytest tests/test_case_b1_inverse_diffusion.py tests/test_oracle_registry.py -q`: all passed (22 tests of this case, Python 3.12.1); `python -m unittest tests.test_case_b1_inverse_diffusion` under Python 3.11.15: 22 tests, OK. The tests include a table that ties the numbers quoted in the research note to the stored JSON.
- Independent routes in the test: exact elimination and forward-mode dual numbers over `Fraction` for the
  three-cell case (state, value, gradient equal as rationals, and `K p = -Q_u` for the adjoint); the library model and its adjoint for the
  float model (forward 3e-14, gradient 4e-12 relative); a central difference; the Taylor test; a dense
  Cholesky solve for the goal variances (relative difference below 1e-15 in the stored run); a dense
  `n x n` eigenvalue computation for the spectrum (relative difference 9e-12).
- Deliberately wrong variants (kept out of the commit): the sign of the adjoint product reversed
  (fails `test_own_model_matches_library`, `test_state_value_gradient_are_exact` and
  `test_wrong_transpose_is_detected`); the prior gradient `Q_m` multiplied by zero (fails
  `test_report_structure_and_consistency` in the run, which stopped at the first failure).
