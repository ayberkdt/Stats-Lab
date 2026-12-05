# ADR-0191: Assurance under posterior-probability, width and decision-loss criteria

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Section B4 of work package 08 of the measurement roadmap asks that the
success criterion of an assurance calculation be defined: posterior
probability, interval width or decision loss, with the design prior stated
apart from the analysis prior and no generic claim that Bayesian assurance
equals power. `measurement.design.power.sample_size.normal_assurance` and
`measurement.design.sequential.confidence_sequences.monte_carlo_assurance` cover the frequentist
rejection of a z test only (ADR-0153, ADR-0178).

## Decision

1. **New module `measurement.design.power.assurance` (layer 5)**, standard library
   only, for the mean of normal readings with known `sigma`, a normal design
   prior and a normal (or flat) analysis prior, held in `NormalMeanPriors`:
   - `posterior_probability_assurance`: success is
     `P(theta > theta_0 | data) > gamma`; the posterior mean is normal under
     the design prior, so the assurance is one normal probability
     [EQ-MEAS-PLAN-018];
   - `width_assurance` (deterministic for known variance, zero or one) and
     `unknown_variance_width_assurance` (the chi-square law of the sample
     variance, at a planning value of `sigma`) [EQ-MEAS-PLAN-019];
   - `decision_loss_assurance`: the posterior expected loss of the Bayes
     action of a two-action linear loss below a threshold, closed form up
     to two bisection roots [EQ-MEAS-PLAN-020];
   - seeded simulations of whole studies with binomial standard errors for
     the first and third criterion and for the unknown-variance width
     (`monte_carlo_*`, `CriterionMonteCarlo`);
   - `assurance_sample_size` and one wrapper per criterion: the smallest `n`
     reaching a target, scanning every size, with `monotone` and
     `stays_above` flags [EQ-MEAS-PLAN-021].
2. **No claim that assurance equals power.** The design prior and the
   analysis prior are separate arguments; with a flat analysis prior the
   posterior-probability criterion reduces to `normal_assurance`.
3. **The scan is exhaustive**, because the assurance curve is not monotone
   in general; the result says so instead of assuming it.

## Consequences

- The criteria are for the normal mean with known `sigma`; the unknown
  variance appears only in the width criterion, at a planning value, not
  averaged over a prior for `sigma`.
- Prior sensitivity reports, nested Monte Carlo with inner-approximation
  diagnostics for non-conjugate analyses, non-normal analysis priors, and
  futility or one-sided plans in the protocol link remain open.
- The linear-loss formulas are derived from the definitions; the Raiffa and
  Schlaifer book was not opened.
- The first-order loss uses `erfc`, because `statistics.NormalDist.cdf`
  returns 0.0 at `-10` and is wrong in relative terms from about `-5`.

## Verification evidence

`tests/test_design_assurance_criteria.py` (23 tests). The roadmap catalogue
holds no fixture for these criteria; every expected number is recomputed
from the definitions, and simulations are checks within four standard
errors:

- posterior probability: closed form equals the formula written out
  (relative 1e-12); flat analysis prior equals `normal_assurance` at
  relative 1e-12 for `n` = 3, 20, 100; midpoint quadrature of the success
  set agrees to 1e-3; simulation within 4 MCSE for `n` = 5, 20, 50 (for
  example 0.71419 closed form against 0.71833 +- 0.00260 simulated, 30000 studies, seed 11 at
  `n` = 20, `gamma` = 0.9).
- width: known-variance step at `n = floor((2 z sigma / w)^2) + 1`; the
  unknown-variance probability equals the chi-square cdf at the stated
  argument (relative 1e-9); simulated 0.7310 +- 0.0026 (30000 studies, seed 5) against 0.73333
  (`sigma` = 1, `n` = 30, `w` = 0.8); the probability falls with `n` for
  `n` = 2 to 6 and rises afterwards, which the scan reports.
- decision loss: quadrature agreement to 2e-3 for three cost settings,
  simulation within 4 MCSE, symmetric case against an independent
  bisection at relative 1e-9, certainty when the threshold exceeds the
  maximum loss, series and direct forms of the first-order loss joined.
- sample size: 37 (posterior probability, target 0.8), 38 (decision loss,
  target 0.85), 62 (known-variance width), 35 (unknown-variance width,
  probability 0.9), a non-monotone curve flagged and an unreachable target
  returning no size.
