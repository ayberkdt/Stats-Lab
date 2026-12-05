# ADR-0336: A gamma shared frailty for groups of narrow intervals, by quadrature over the frailty

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0284 gave the marginal likelihood of a group of interval-censored records that
share a gamma frailty as a signed sum over interval ends (`2^m` terms for `m`
finite intervals). The sum loses its digits when the intervals are narrow or the
group is large: the module refuses more than sixteen finite-interval records and
any group whose terms cancel by more than seven digits, and in practice a group
of about seven records. On checks every 0.1 all 5 of 5 seeded groups of each of
the sizes 6, 7, 8, 10, 12, 16, 17 and 20 were refused by
`frailty_weibull_loglikelihood`.
ADR-0330 listed a frailty
likelihood for groups of narrow intervals by quadrature among the things not
provided.

No source was read for this change. The generalized Gauss-Laguerre rule, the
Jacobi matrix with the first components of its eigenvectors as weights (Golub and
Welsch), the implicit QL iteration, the Laplace transform and moments of the
gamma law, the five-point difference formula and Newton iteration with a ridge
are classical and are labelled as not read. The shift of the Jacobi matrix, the
reduction of the integral over the frailty to the mean of the interval factors
over a gamma law of the group, the non-cancelling record terms, the scores as
posterior means, the slope at zero variance, the error estimate from two orders
and the convergence report are derived here and checked by independent routes in
the tests.

## Decision

1. **A new module `measurement.traceability.oot_frailty_quadrature` (layer 5)**, standard
   library only, that imports `measurement.traceability.oot_frailty_imperfect`,
   `measurement.traceability.oot_covariates_modes`,
   `measurement.traceability.oot_frailty_inverse_gaussian` (its multistart of the Newton
   iteration with a ridge) and `measurement.traceability.oot_interval_brownian` without
   changing them:
   - `gamma_frailty_rule` and `GammaFrailtyRule`: the Gauss rule of a gamma
     frailty of mean one, from the eigenvalues of the Jacobi matrix shifted by
     the shape [EQ-MEAS-TRC-130];
   - `quadrature_frailty_loglikelihood` and `QuadratureLikelihood`: the marginal
     log-likelihood of groups, with the error estimate and the order
     [EQ-MEAS-TRC-131];
   - `quadrature_frailty_scores`: the scores in `(log eta, log beta, log theta)`
     [EQ-MEAS-TRC-132];
   - `frailty_variance_slope`: the slope of the log-likelihood in `theta` at
     zero [EQ-MEAS-TRC-133];
   - `fit_quadrature_frailty` and `QuadratureFrailtyFit`: the maximum-likelihood
     fit with the boundary `theta = 0` and a convergence report
     [EQ-MEAS-TRC-134].
2. **The integral is reduced before it is integrated.** The factors of exact
   times and right-censored records and the lower ends of the intervals combine
   with the gamma density into a gamma density of shape `1/theta + n` and rate
   `1/theta + s`; only `G(z) = prod_j (1 - exp(-z delta_j))` over the finite
   intervals is integrated, by the rule of that shape scaled to the group, and
   each factor is written with `expm1`. The first version integrated the whole
   product against the prior law by a rule of the prior; on 25 groups of 12
   narrow intervals (checks every 0.1, `theta = 0.6`) that rule left an error
   estimate of 0.0218 at 256 nodes (a development run, not kept), because the
   likelihood of a large group is carried by a frailty far more concentrated than
   the prior. With the reduction the same kind of group needs 16 to 32 nodes. The interval
   factors themselves are not absorbed (each behaves like `z delta_j`), so the
   order needed still grows with the number of finite intervals (see
   Consequences).
3. **The error estimate is the difference of two orders, and the function
   refuses when it is large.** The order `m` starts at 8, doubles until the
   summed difference of the group log-likelihoods of the rules of `m` and `2m`
   nodes is at most the tolerance (default 1e-10) and the value of the rule of
   `2m` nodes is returned; at the largest order (default 256) a larger estimate
   is a refusal with the number in the message. The estimate is a heuristic
   (the error of the rule of `m` nodes, not a bound on the rule returned) and is
   compared with the true error in the tests, not proved.
4. **The score in `log theta` is a five-point difference.** The scores in
   `(log eta, log beta)` are posterior means of derivatives of the log record
   terms (the frailty density does not depend on them), but the derivative in the
   variance moves the shape of the law, and no analytic route was found that a
   Gauss rule integrates without a logarithm of the frailty. The score is the
   five-point difference of the quadrature log-likelihood in `log theta` with step
   0.005 at a fixed order; it approximates the derivative of the approximation, with
   truncation error `h^4 l^(5) / 30` and rounding of about 1e-10 here, and the tests compare it with the analytic
   scores of the closed form and with central differences of the public
   likelihood.
5. **The fit decides `converged` from the scores, not from the stopping rule.**
   It requires every score below 1e-6, a positive definite information, a
   variance not within 1e-3 (in the log) of an edge of `[1e-5, 1e3]` and an error
   estimate at the solution below the tolerance; at the boundary the fit without
   frailty must have converged and the slope must not be positive. The iteration
   is held at one order, starting at 16 nodes (a first version chose the order at
   the starting point, which asked for 32 nodes where the solution needed 16, and
   took 7 to 10 s for 16 groups of 12 records against 4 to 6 s); if the estimate at the solution
   is above the tolerance and the solution is otherwise sound, the order doubles
   and the iteration continues from the solution (at most three times). A
   solution that is not sound is not escalated, because a variance at the edge of
   the range with wide intervals made the escalation run for minutes in a first
   version. The fit runs from three starts and reports how many agree, counted in
   the first run.
6. **The boundary is decided by a derived slope.** For a frailty of mean one and
   variance `theta`, `E f(Z) = f(1) + theta f''(1) / 2 + O(theta^2)`, so the slope
   of the log-likelihood at `theta = 0` is `sum_g (phi_g'' + phi_g'^2) / 2` at
   `z = 1`; it needs no quadrature and depends on the law only through its mean and
   variance. A positive slope at a boundary fit gives `converged = False`.

## Consequences

- The order needed grows with the number of finite intervals: on single groups
  of narrow intervals (checks every 0.05) 40 intervals need 64 nodes, 80 need
  128, 320 need 256 and 400 are refused at the default largest order of 256.
  The largest order is rounded down to `16 2^j`, so the order returned never
  exceeds it, and the order reported by a fit is that of its last run.
- A group of 8 to 20 narrow intervals is evaluated at 16 to 32 nodes in the tests,
  where the closed form refuses it, and agrees with an independent adaptive
  integral to 1e-13.
- Wide intervals converge slowly. A group of four wide intervals needs 128 nodes
  at `theta = 0.6`, and two groups of two and three wide intervals at
  `theta = 50` leave an estimate of 1.43e-6 at 256 nodes and are refused. For small
  groups of wide intervals the closed form of ADR-0284 is the better tool.
- The score in `log theta` costs four extra likelihood evaluations, so a fit is
  costlier than its likelihood suggests: the fit of 16 groups of 12 records takes
  about 3 s on Python 3.12 (this machine, loaded). A fit whose variance runs to the
  upper edge takes about the same (two groups of four identical records, 2.9 s)
  and is reported as not converged with notes.
- In the cases tested the estimate was larger than the true error of the rule
  returned (the rule of 16 nodes had a true error 22 to 4e4 times smaller than the
  estimate), but an integrand that both orders resolve equally badly would fool
  it; the tolerance is a statement about the estimate, not about the error.
- The shape and scale of the fit are conditional on the frailty, as in ADR-0284.
- Not provided: an inverse Gaussian frailty by quadrature (the signed expansion of
  ADR-0330 keeps its limit), a frailty that changes within a group, a covariate
  in the variance by quadrature, and an analytic score in the variance.

## Verification evidence

`tests/test_measurement_oot_frailty_quadrature.py` (no roadmap fixture; oracles
recomputed in the tests; 23 tests):

- Rule: the moments of degree 0 to 8 for `theta` = 1e-4, 0.05, 0.6, 3 and 50 and
  3, 8 and 20 nodes equal `prod (1 + l theta)` to 4.2e-15 relative; the Laplace
  transform with 80 nodes equals `(1 + theta s)^(-1/theta)` to 1.8e-15; the
  eigenvalues 1 and 3 of `[[2, 1], [1, 2]]` are returned to 14 places.
- Likelihood: 102 groups of 1 to 6 records and three parameter sets that the closed
  form accepts differ from it by at most 4.9e-11 (largest estimate 6.4e-11); six
  groups of 8, 12, 16 and 20 narrow intervals at `theta` = 0.05, 0.6 and 3, all
  refused by the closed form, equal an adaptive Simpson integral written in the
  test to 9.95e-14 at most (orders 16 to 32); a group of 25 exact times and three
  intervals equals it to 7.1e-15; single records equal their closed forms to 2.2e-16,
  1.1e-16 and 5.8e-15; a rule of 16 nodes on the wide group has true errors 9.2e-13,
  1.06e-4 and 1.76e-3 below the estimates 3.7e-8, 3.8e-3 and 3.9e-2; the wide group
  needs 128 nodes against 32 for a narrow one; the refusal at `theta = 50` quotes
  1.43e-6; for ten groups of six narrow records the difference from the
  interval-censored likelihood over `theta` differs from the slope (548.752) by
  -1.86e-3, -1.86e-4, -1.86e-5 and -1.96e-7 relative at `theta` = 1e-4, 1e-5, 1e-6 and
  1e-8.
- Scores: against the analytic scores of the closed form to 1.05e-11 relative;
  against central differences on three groups of 12 narrow intervals to 1.19e-8 and
  on a group of 25 exact times to 1.76e-8.
- Slope: on three groups with every kind of record 1.34800 against the closed-form
  difference quotient at `theta = 1e-6` (relative 2.05e-6); at a boundary fit of five
  antithetic pairs -4.74102 against the quotient (7.3e-8).
- Fit: 16 seeded groups of 12 narrow intervals (truth `eta = 2`, `beta = 1.8`,
  `theta = 0.6`) give `eta = 1.97350`, `beta = 1.87073`, `theta = 0.617546`,
  log-likelihood -683.342 against -725.737 without frailty, three of three starts
  agreeing, order 32, estimate 2.1e-14, largest score 2.3e-11, the truth within
  0.12, 0.61 and 0.08 standard errors in the log parameters, scores by central
  differences of the public likelihood below 7e-7 and the covariance times second
  differences within 6.7e-7 of the identity; eight groups of three records equal
  `fit_frailty_weibull` in the log-likelihood to 1.5e-13; a held `theta` of 1e-6
  agrees with the fit without frailty and the slope; five antithetic pairs give the
  boundary with `converged = True`; two groups of four identical records give
  a `theta` within 1e-3 (in the log) of the upper edge, `converged = False` and notes; a tolerance of 1e-17
  gives `converged = False` with a note.
- Python 3.12 (pytest) and 3.11 and 3.13 (unittest): all 23 tests pass on the three
  interpreters.
