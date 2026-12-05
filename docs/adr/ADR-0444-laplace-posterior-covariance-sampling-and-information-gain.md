# ADR-0444: Laplace posterior covariance actions, low-rank form, sampling, information gain and an importance-sampling correction

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

Document 08 asks for the Laplace posterior of a Gaussian inverse problem
without forming the Hessian or its inverse: covariance actions `H^-1 v`,
a low-rank prior-whitened form, samples, the information gain
`1/2 sum log(1 + lambda_i)` and, for a nonlinear forward map, a labelled
correction of the Laplace approximation. The repository has the pieces
`inverse.GaussNewtonOperator` and `goal_posterior_covariance` (one goal
variance), `inverse.low_rank_posterior` (linear-Gaussian, from data),
`inverse.laplace_approximation` (a `NonlinearBayesProblem` with MAP search and a
randomize-then-optimize correction), `inference.laplace_fit` (cosmology
expansion problems) and `design.laplace_information_gain` (prior-averaged EIG).
None gives a covariance action with a recomputed residual, a square-root action
for a prior factor, an information gain with an exactness status, or an
importance correction around the Laplace Gaussian.

## Decision

`probstat.inverse.laplace_posterior` (experimental, exported from
`probstat.inverse`):

1. `posterior_covariance_action(hessian, v)` (EQ-INV-LAPPOST-002): conjugate
   gradients on a `GaussNewtonOperator`, optionally preconditioned by the prior
   covariance (then at most `m + 1` iterations in exact arithmetic). Success is
   `status == "converged"` only if the residual recomputed from the returned
   iterate meets the tolerance; otherwise `stagnation`, `breakdown`,
   `max_iterations` or `nonfinite`. A bound `||x - H^-1 v|| <= ||r|| /
   lambda_min` is reported when `GaussNewtonOperator` knows a guaranteed lower
   eigenvalue bound. Counts of `H` and of `J`, `J'` products are per call.
2. `low_rank_laplace_posterior(J, noise, prior_factor, rank, method)`
   (EQ-INV-LAPPOST-001, -003, -004): leading eigenpairs of `K'K`,
   `K = Gamma_e^-1/2 J P`, by `"dense"` (r x r Jacobi eigendecomposition, `r <= 600`),
   `"randomized"` (randomized SVD of `K`) or `"lanczos"`. Object methods:
   `covariance_action` (`P (I - V D V') P'`), `square_root_action`
   (`P S^1/2`), `sample`, `whitened_precision_action` (`I + V Lambda V'`),
   `information_gain`. `complete` states `rank == min(m, r)`;
   `truncation_coefficient = lambda_k/(1+lambda_k)` is the Loewner bound for exact
   leading pairs. Lanczos from one start vector finds one copy of a repeated
   eigenvalue; the result then has `complete == False` and a smaller rank (a
   test shows it); use `"randomized"` or `"dense"` in that case.
3. Information gain (EQ-INV-LAPPOST-005): `kind == "exact"` only for the dense
   route with a complete spectrum; every other value is `"lower_bound"` (dropped
   terms are nonnegative; Ritz and randomized values do not exceed the true ones
   in exact arithmetic; rounding is not bounded).
4. `laplace_importance_correction` (EQ-INV-LAPPOST-006): self-normalized
   importance sampling with the Laplace Gaussian `N(z*, I - V D V')` in
   whitened coordinates as the proposal; its precision `I + V Lambda V'` is
   exact for any retained rank. The caller gives the mode (no MAP search; use
   `compute_map`). Result `ImportanceCorrection`: estimates, delta-method
   standard errors, the Monte Carlo value of the Laplace Gaussian itself,
   effective sample size, maximum weight fraction, failed evaluations (weight
   zero, counted), an evidence estimate with the Laplace evidence beside it,
   `label = "importance_sampling_estimate"` and a warning below an ESS fraction
   (default 0.1). The ESS does not detect a missed mode.

Not provided: a MAP search, a posterior trace estimator (use
`linalg.hutchinson_trace` on the covariance action), stochastic log-determinant
estimators, a proposal heavier than Gaussian.

Sources. The low-rank update of the prior covariance by the leading eigenpairs
of the prior-preconditioned Hessian is the construction of Spantini et al. 2015
[REF-SPANTINI-ETAL-2015]; only the abstract (arXiv 1407.3463) was read: it
claims optimality of this update for a class of losses including the Foerstner
metric, Kullback-Leibler divergence and Hellinger distance. Which loss and
which theorem number were not read, so no optimality is claimed here.
Bui-Thanh et al. 2013 [REF-BUI-THANH-ETAL-2013] was not read. The Loewner bound,
the square root, the preconditioned termination count and the weights are
derived here (EQ-INV-LAPPOST-002 to -006); self-normalized importance sampling,
Cauchy interlacing and the finite termination of conjugate gradients are
classical, not read.

## Fixtures

- Document 08 case (MI-41): `G = I`, `Gamma0 = diag(4, 9)`, `Gamma_e = I`:
  `H = diag(5/4, 10/9)`, covariance `diag(4/5, 9/10)`, goal `c = (1, 2)`
  variance `22/5 = 4.4` verified in `Fraction`; `K'K` eigenvalues `9, 4`;
  information gain `(ln 50)/2`.
- A spectrum fixed by construction (`K'K = Q' diag(9, 6, 4, 2, 1, .5, .25, .1) Q`
  with a Householder `Q`) for all three methods, the Loewner bound and the
  gain ordering.
- `G(m) = m^2`, prior `N(0, 4)`, unit noise, `y = 0.3`: quadrature gives
  `E[m^2] = 0.5290` and the evidence; the Laplace value is `1.228` (about 0.7
  too large); the importance estimate is `0.526 +- 0.004` (20000 draws, ESS
  fraction 0.76). For `y = 4` (modes at `+-2`) the estimate of `E[m]` is `1.91`
  with standard error `0.008` and ESS fraction 0.76, the true value is `0`: the
  documented limit, asserted in a test.
- Comparisons with `goal_posterior_covariance`, `low_rank_posterior`,
  `laplace_fit` (covariance and `log det H` of the CPL expansion problem),
  `design.linear_gaussian_information_gain` and `design.laplace_information_gain`.
- `n = 10^4` under the no-dense guard against Sherman-Morrison.

## Consequences

- Reference scope: pure Python; timings are not a speed claim.
- Mutation checks run on a copy of the module (not committed): wrong sign of
  `D`, square root without `sqrt`, weights without the proposal density,
  information gain always `"exact"`, success on the solver's own flag instead of
  the recomputed residual, error bound without `lambda_min`, wrong inverse
  precision sign, zero truncation coefficient: each is killed by at least one
  test. A first run left the success-flag mutant alive; the test
  `test_success_needs_the_recomputed_residual` was added.

## Verification evidence

Commands run at the repository root (base 9d3ca1af):

- `PYTHONPATH="src;tests" python -m unittest tests.test_laplace_posterior`
- ruff check and ruff format on the two new files; mypy on the new module.
- `tests/test_documentation_contract.py`, `test_architecture.py`,
  `test_stability.py`, `test_api_reference.py`, `test_math_reference.py`,
  `test_oracle_registry.py`.
