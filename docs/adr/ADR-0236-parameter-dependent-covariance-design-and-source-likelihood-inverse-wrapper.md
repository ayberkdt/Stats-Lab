# ADR-0236: A design side for a parameter-dependent covariance and a workflow wrapper of the source likelihood

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`uq.SourceLikelihood` (ADR-0213) is the Gaussian observation model of a
source graph, with a covariance that is fixed. Two parts of work package 01
stayed open. First, the design functions had the Fisher information of a
Gaussian model with a parameter-dependent covariance only as a function of
derivative arrays at one point (`measurement.design.gaussian_fisher_information`,
EQ-MEAS-DES-002), with no object that holds the mean and covariance as
functions of the parameters, no score, and no way to compare candidate
designs by the D and A criteria. Second, `workflow.InverseStudy` could be fed
by a measurement chain (`workflow.chain_inverse_problem`) but not by a source
likelihood, so a graph with shared references could not be studied.

No source was read for this change. Every formula is either already in the
repository (EQ-MEAS-DES-002, EQ-MEAS-SRC-012, EQ-MEAS-SRC-014) or derived here
and checked by an independent route in the tests.

## Decision

1. **A new module `measurement.design.information.covariance` (layer 5)**, standard library
   only:
   - `ParameterGaussianModel` holds `mu(theta)` and `R(theta)` as functions,
     with exact derivatives when given and central differences otherwise; it
     gives the information `mu_i' R^-1 mu_j + 1/2 tr(R^-1 R_i R^-1 R_j)` (the
     existing `gaussian_fisher_information`), the log-likelihood and the
     score `mu_i' S r + 1/2 (r' S R_i S r - tr(S R_i))` with `S = R^-1`,
     derived here, and a seeded simulator [EQ-MEAS-SRC-020];
   - `fixed_covariance_model` builds the model of a `SourceLikelihood`
     (every covariance derivative zero) [EQ-MEAS-SRC-020];
   - `rank_designs` orders candidate designs by `ln det I` (D) or
     `tr(I^-1)` (A) at one parameter value; a numerically singular matrix
     scores `-inf` and `inf` [EQ-MEAS-SRC-021].
2. **A new module `workflow.source_inverse` (layer 7)**:
   `source_inverse_problem(likelihood, graph, data, prior_mean, prior_sd)`
   builds a `SourceForwardModel` (the mean model with its registered
   Jacobian, a `DifferentiableForward`), the dense covariance factor of
   `Sigma`, the data `T(y)` in the Gaussian scale and a
   `NonlinearBayesProblem`, as `chain_inverse_problem` does for a chain
   [EQ-MEAS-SRC-022]. `SourceInverseProblem.log_likelihood` adds the
   normalizing constant and the constant `ln |det dT/dy|` to the study's
   likelihood, so that it equals `SourceLikelihood.log_likelihood`.
   `SourceInverseProblem.run` runs the MAP stage and returns a
   `SourceInverseRun`, a versioned record with the graph digest of
   `SourceGraphRecord` (EQ-MEAS-SRC-014), the SHA-256 digest of the data, the
   prior, the seed, the MAP and its own digest, which `from_dict` verifies
   [EQ-MEAS-SRC-023].
3. **The graph is passed next to the likelihood**, because the likelihood does
   not expose it (and `uq.sources.likelihood` is not edited); the wrapper
   refuses a pair whose covariances differ. The identifiers of the mean model
   and of the data transformation are text the caller states, and the digests
   do not cover the callables.
4. **The constant `ln |det dT/dy|`** is read as the gap between the full
   log-density and the Gaussian part at the prior mean. It does not depend
   on `theta`, so one evaluation fixes it; without a transformation it is
   rounding noise (about 1e-16).

## Consequences

- A design can be chosen at a parameter value for a model whose noise grows
  with the signal, and the same object gives the check by simulation.
- The criteria are local: a design that is best at `theta0` need not be best
  elsewhere, and no Bayesian averaging over the prior is done.
- The study's MAP maximises likelihood times prior, not the likelihood; a
  weak prior (sd 1e4) brings it within 1e-9 of the maximum-likelihood point in
  the test case.
- Not done: a design wrapper that takes the covariance of a `SourceGraph`
  as a function of design variables, sequential design on this information,
  and the optional-dependency paths of the roadmap.

## Verification evidence

`tests/test_source_design_workflow.py` (no roadmap fixture; oracles are named
without the `FX-` prefix):

- Closed forms: `n` independent readings `N(mu, s2)` give `diag(n/s2,
  n/(2 s2^2))` for `(mu, s2)` and `diag(n/s^2, 2n/s^2)` for `(mu, s)` at
  relative 1e-12 (exact derivatives) and 1e-7 (central differences);
  `z ~ N(theta, 0.25 theta^2)` at `theta = 2` gives the mean term 1 and the
  covariance term 0.5 (EQ-MEAS-DES-002).
- Negative Hessian of the closed-form expected log-likelihood by
  Richardson-extrapolated differences, three parameters with a correlated
  covariance depending on two of them: the largest entry of the information
  is 22.2909 and the largest difference 8.64e-8 (step 5e-3; the difference
  falls by about 16 per halving of the step: 3.59e-4, 2.22e-5, 1.38e-6,
  8.6e-8, 5.3e-9 at steps 4e-2 to 2.5e-3). The covariance term is 0.828 and
  22.29 on two of the diagonal entries, so the test exercises it.
- The central-difference model equals the exact-derivative model within
  3.7e-10; the log-likelihood equals a dense Gauss-Jordan normal density at
  1e-12; the derived score equals central differences of that density within
  1e-6.
- Score by seeded simulation (6000 draws, seed 20261203): the three means are
  within 0.85 standard errors of zero and the six covariance entries within
  0.62 standard errors of the information.
- Fixed covariance: `fixed_covariance_model(SourceLikelihood).information`
  equals `SourceLikelihood.information` (difference 0.0, largest entry
  17.0445, tolerance 1e-12), the covariance term is exactly zero, and the
  log-likelihood and the score equal the likelihood's value and gradient;
  central differences of the mean alone agree within 1e-7.
- Ranking: the ten three-point subsets of the grid 0.2, 0.6, 1, 1.5, 2.2 for
  readings `N(beta x, s^2 + 0.8 beta^2 x^2)` at `(beta, s) = (1.2, 0.5)`; the
  matrix information equals scalar sums at 1e-12, the D and A orders and
  values equal sorting the closed-form determinants and traces (best subset
  0.2, 1.5, 2.2 with `ln det I = 3.16446` and `tr I^-1 = 0.422327`) at 1e-12,
  and the D-best subset differs from the one chosen with the covariance term
  of `beta` and the cross term dropped. A singular design scores `-inf` and
  `inf` and never wins.
- Wrapper: `SourceInverseProblem.log_likelihood` equals
  `SourceLikelihood.log_likelihood` and a dense normal density at 1e-12 at
  four parameter values (largest difference 4.4e-16); with the `log` change
  of variables the log-Jacobian equals `-sum ln y = 1.12047` at 1e-12 and the
  density equals the dense log-normal density; Newton on the wrapper's values
  and Fisher scoring on the likelihood find the same maximiser (1.847299,
  0.719212; differences 3.1e-9 and 8.9e-9); the study's MAP (1.82619,
  0.702024 for the prior sd 2 and 1 used in the test) zeroes the source
  gradient plus the prior gradient within 1e-6; with prior sd 1e4 the MAP is
  within 7.2e-10 of the maximum-likelihood point.
- Run record: equal inputs give equal text; the data digest equals a
  `hashlib` SHA-256 of the canonical text; a changed repeatability source, a
  changed datum and each of the eleven fields change the digests; the round
  trip is exact and tampered, foreign, unknown-version, unknown-field and
  missing-field documents are refused.

References: [REF-KAIPIO-SOMERSALO-2007], [REF-PUKELSHEIM-2006],
[REF-ATKINSON-DONEV-TOBIAS-2007], [REF-NIST-FIPS-180-4].
