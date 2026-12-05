# ADR-0444: Laplace posterior covariance actions, low-rank form, sampling, information gain and an importance-sampling correction

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

Document 08 asks for the Laplace posterior of a Gaussian inverse problem
without forming the Hessian or its inverse: covariance actions `H^-1 v`,
a low-rank prior-whitened form, samples, the information gain
`1/2 sum log(1 + lambda_i)` and, for a nonlinear forward map, a labelled
correction of the Laplace approximation. Much of this exists:
`inverse.low_rank_posterior` (randomized or Lanczos eigenpairs of `K'K`,
covariance action, samples through the square root, `information_gain`;
EQ-INV-LG-007/008), `inverse.prior_whitened_information` (the full spectrum and
the exact mutual information, EQ-INV-LG-009), `inverse.laplace_approximation`
(the same low-rank form at a MAP of a `NonlinearBayesProblem`, with
`whitened_precision_action`, samples and the Laplace evidence; EQ-INV-LAPX-003,
-004, and it accepts a precomputed MAP), `goal_posterior_covariance(method="cg")`
(a CG solve of `H x = c` with a recomputed residual, one vector, solver status),
`inverse.benchmarks.inference_comparison.laplace_fit` and `measurement.design.laplace_information_gain`
(prior-averaged EIG). What was missing: a CG covariance action with a
recomputed-residual status, a preconditioner and an error bound; an exactness
label on the information gain and the truncation coefficient only where its
hypothesis holds; a public square-root action; and an importance correction
around the Laplace Gaussian that works from a Jacobian operator and a forward
callable (no `NonlinearBayesProblem`).

## Decision

`uncertis.inverse.gaussian.laplace` (experimental, exported from
`uncertis.inverse`), a thin layer over the code above:

1. `posterior_covariance_action(hessian, v)` (EQ-INV-LAPPOST-001): after
   `check_operator_symmetry` (the error bound assumes that `J'` is the adjoint
   of `J`), conjugate gradients on a `GaussNewtonOperator`, optionally
   preconditioned by the prior covariance (then at most `m + 1` iterations in
   exact arithmetic). `status == "converged"` only if the residual recomputed from
   the returned iterate meets the tolerance; otherwise `stagnation`,
   `breakdown`, `max_iterations` or `nonfinite`. A bound
   `||x - H^-1 v|| <= ||r|| / lambda_min` is reported when
   `GaussNewtonOperator` knows a guaranteed lower eigenvalue bound. Counts of
   `H` and of `J`, `J'` products are per call.
2. `low_rank_laplace_posterior(J, noise, prior_factor, rank, method)`: for
   `"randomized"` and `"lanczos"` it calls `low_rank_posterior` (zero data
   residual, so the posterior is the linearized one centred at `mean`) and wraps
   the result; the covariance action and the samples are delegated to the
   `LowRankGaussianPosterior` it holds. `"dense"` forms `K'K` by `r` applications
   and diagonalizes it with the pure-Python Jacobi `symmetric_eigen`
   (`r <= 100`, about 10 s at `r = 100`), the only route with an exact spectrum;
   its pairs are stored in the same `LowRankGaussianPosterior`. New: `complete`
   (`rank == min(m, r)`), `spectrum_exact`, `fewer_pairs_than_requested`,
   the public `square_root_action`, `whitened_precision_action`, and
   `truncation_coefficient`, the coefficient `lambda_k/(1+lambda_k)` of the
   Loewner bound of EQ-INV-LG-011 (derived in ADR-0362), reported only for the
   dense route and `nan` otherwise, because that bound needs the exact leading
   pairs.
3. Lanczos from one start vector can miss copies of a repeated eigenvalue; this
   is already documented (ADR-0362, `qoi_covariance`, EQ-INV-LG-011) and is not
   a new finding. The rank may drop, but need not: for `K'K = diag(5, 5, 1)` and
   rank 2 it returns the exact pairs `(5, 1)` with the requested rank, and the
   covariance error in the missed direction (0.788) exceeds `d_2 = 0.5`; a test
   shows it, which is why the coefficient is `nan` off the dense route.
4. Information gain (EQ-INV-LAPPOST-002): `kind == "exact"` only for the dense
   route with a complete spectrum; every other value is `"lower_bound"` (dropped
   terms are nonnegative; Ritz and randomized values do not exceed the true ones
   in exact arithmetic, also when a multiplicity is missed; rounding is not
   bounded).
5. `laplace_importance_correction` (EQ-INV-LAPPOST-003): self-normalized
   importance sampling with the Laplace Gaussian `N(z*, I - V D V')` in
   whitened coordinates as the proposal; its precision `I + V Lambda V'` is
   exact for any retained rank. The caller gives the mode and the Jacobian
   operator; unlike `laplace_approximation` (which also takes a precomputed
   MAP) no `NonlinearBayesProblem` is needed. Result `ImportanceCorrection`:
   estimates, delta-method standard errors, the Monte Carlo value of the Laplace
   Gaussian itself, effective sample size, maximum weight fraction, failed
   evaluations (weight zero, counted), an evidence estimate with the Laplace
   evidence beside it, `label = "importance_sampling_estimate"` and a warning
   below an ESS fraction (default 0.1). Limits, stated: the ESS does not detect
   a missed mode (`G(m) = m^2`, `y = 4`); for a saturating forward map the
   target tail follows the prior, heavier than the Laplace proposal, so the
   weight variance can be infinite, the ESS fraction shrinks as the sample
   grows and the delta-method standard error can mislead even with a healthy
   ESS (review case `G(m) = exp(m)`: 95% intervals covered 0.90 of runs at
   `N = 400`). The weights are all equal only for a linear `G` with the exact
   mode and every nonzero eigenvalue retained. The fixture `y = 0.3` is itself
   bimodal (modes at `+-0.418`, a shallow barrier); it works because the
   proposal (sd about 1.03) covers both modes.

Not provided: a MAP search (use `compute_map`), a posterior trace estimator
(use `numerics.linalg.hutchinson_trace` on the covariance action), stochastic
log-determinant estimators, a proposal heavier than Gaussian.

Sources. The low-rank update of the prior covariance by the leading eigenpairs
of the prior-preconditioned Hessian is the construction of Spantini et al. 2015
[REF-SPANTINI-ETAL-2015] (as implemented in EQ-INV-LG-007 and EQ-INV-LAPX-003);
only the abstract (arXiv 1407.3463) was read: it claims optimality of this
update for a class of losses including the Foerstner metric, Kullback-Leibler
divergence and Hellinger distance. Which loss and which theorem were not read,
so no optimality is claimed here. Bui-Thanh et al. 2013 [REF-BUI-THANH-ETAL-2013]
was not read and is not cited by the code. The preconditioned termination count
and the error bound (EQ-INV-LAPPOST-001) and the weights (EQ-INV-LAPPOST-003)
are derived here; self-normalized importance sampling, Cauchy interlacing and
the finite termination of conjugate gradients are classical, not read.

## Fixtures

- Document 08 case (MI-41): `G = I`, `Gamma0 = diag(4, 9)`, `Gamma_e = I`:
  `H = diag(5/4, 10/9)`, covariance `diag(4/5, 9/10)`, goal `c = (1, 2)`
  variance `22/5 = 4.4` verified in `Fraction`; `K'K` eigenvalues `9, 4`;
  information gain `(ln 50)/2`.
- Non-diagonal (lower-triangular 4 x 4) and non-square (4 x 2) prior factors against exact Fractions; `K'K = diag(5, 5, 1)` with Lanczos.
- A spectrum fixed by construction (`K'K = Q' diag(9, 6, 4, 2, 1, .5, .25, .1) Q`
  with a Householder `Q`) for all three methods, the Loewner bound and the
  gain ordering.
- `G(m) = m^2`, prior `N(0, 4)`, unit noise, `y = 0.3`: quadrature gives
  `E[m^2] = 0.5290` and the evidence; the Laplace value is `1.228` (about 0.7
  too large); the importance estimate is `0.526 +- 0.004` (20000 draws, ESS
  fraction 0.76). For `y = 4` (modes at `+-2`) the estimate of `E[m]` is `1.91`
  with standard error `0.008` and ESS fraction 0.76, the true value is `0`: the
  documented limit, asserted in a test.
- Comparisons with `goal_posterior_covariance`, `low_rank_posterior`, `laplace_approximation` (a 2-D nonlinear problem with a non-diagonal prior factor: eigenpairs, covariance and whitened precision actions, evidence up to a stated constant),
  `inverse.benchmarks.inference_comparison.laplace_fit` (covariance and `log det H` of the CPL expansion problem),
  `measurement.design.linear_gaussian_information_gain` and `measurement.design.laplace_information_gain`.
- `n = 10^4` under the no-dense guard against Sherman-Morrison.

## Consequences

- Reference scope: pure Python; timings are not a speed claim.
- Mutation checks run on a copy of the module (not committed): wrong sign of
  the precision action, square root without `sqrt`, weights without the
  proposal density, information gain always `"exact"`, success on the solver's
  own flag instead of the recomputed residual, error bound without `lambda_min`,
  zero truncation coefficient, a finite coefficient off the dense route, no
  symmetry probe, and a reversed eigenvalue order (all with the prior-factor
  and the review tests): each is killed by at least one test. A first run left
  the success-flag mutant alive; `test_success_needs_the_recomputed_residual`
  was added.

## Verification evidence

Commands run at the repository root (base 9d3ca1af):

- `PYTHONPATH="src;tests" python -m unittest tests.test_laplace_posterior`
- ruff check and ruff format on the two new files; mypy on the new module.
- `tests/test_documentation_contract.py`, `test_architecture.py`,
  `test_stability.py`, `test_api_reference.py`, `test_math_reference.py`,
  `test_oracle_registry.py`.
