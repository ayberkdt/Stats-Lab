# ADR-0163: Measurement research extensions (model discrimination, quantitative structure)

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 18 of the measurement roadmap lists six research directions
(R-A to R-F) and a protocol for claiming novelty. Two of them can be built
on what the library already has, with closed forms to test against:

- **R-D, measurement-aware model discrimination**: choose the design that
  best separates competing models when the readings carry sensor noise, a
  shared offset and a quantizer, and report how often the right model would
  be selected.
- **R-F, empirical tests of quantitative structure**: check on a two-factor
  table of ordinal responses the conditions an additive (interval-type)
  representation needs, and say how many violations noise alone produces.

The other four directions (joint measurement and calibration design,
dynamic observability, efficient Bayesian design and sequential policies,
correlated functional uncertainty at scale) need baselines that are not
verified yet.

## Decision

1. **Scope.** R-D and R-F are implemented, as experimental. R-A, R-B, R-C
   and R-E are not started. Every public name of the two new modules is
   labelled experimental in its docstring, and both packages are already
   labelled `experimental` in `core.stability.PACKAGE_STABILITY`.
2. **New module `measurement.design.metrology.model_discrimination` (layer 5)**, standard library
   plus `stats.information` (layer 2) and `numerics.linalg`:
   - `DiscriminationModel`, `predictive_law` and `discrimination_score`: a
     linear model with a Gaussian prior (zero covariance for known
     parameters), the predictive law `N(F m, F S F' + R + tau^2 1 1')` with
     an offset shared by both models, and the two directed expected KL
     divergences [EQ-MEAS-DISC-001];
   - `t_criterion`: the T-optimality criterion in closed form by weighted
     least squares, with `n T / 2` equal to the KL divergence to the best
     rival [EQ-MEAS-DISC-002];
   - `constant_shift_divergence`: the saturation `delta^2 / (2 tau^2)` under
     a shared offset [EQ-MEAS-DISC-003];
   - `quantized_discrimination`: the code divergence and the Bayes selection
     probability of one quantized reading, never above the analog ones
     [EQ-MEAS-DISC-004];
   - `best_discriminating_design`: the exact maximizer over every multiset
     of candidates (no heuristic; bounded by `max_designs`)
     [EQ-MEAS-DISC-001];
   - `gaussian_selection_probability` and `simulate_correct_selection`: the
     closed form `Phi(d / 2)` for equal covariances and a seeded simulation
     with its Monte Carlo standard error [EQ-MEAS-DISC-005].
3. **New module `measurement.comparison.quantitative_structure` (layer 5)**, standard
   library only: `independence_count`, `monotonicity_count`,
   `double_cancellation_count`, `thomsen_count` and `conjoint_report`
   [EQ-MEAS-QS-001 to EQ-MEAS-QS-003], and `additive_fit`,
   `simulate_additive_violations` and `assess_additivity` for the
   violations produced by a declared noise model [EQ-MEAS-QS-004]. Every
   count comes with the number of instances it was taken over, and
   `INTERVAL_STRUCTURE_STATEMENT` travels with each report: passing the
   axioms on a finite table is evidence, not proof, of interval structure.
4. **Novelty and publication protocol, as policy.** No public text,
   docstring, guide or changelog entry of this library may claim that a
   method is new, first or novel unless a literature review supports it. The
   review must state the research question, a falsifiable hypothesis, the
   search queries, dates, databases, papers read and closely related
   methods, and it must be repeated before the claim is made. A combination
   of existing functions is software, not a new algorithm. Studies follow an
   aims, data-generating mechanisms, estimands, methods and performance
   measures protocol with predeclared seeds and budgets, tuning separated
   from evaluation, adversarial cases and cases where the baseline wins, and
   all outcomes reported. A negative result is acceptable. No real
   experiments, endorsements or accreditation are invented. The two modules
   here make no novelty claim: the criteria are the textbook T-optimality
   and expected-KL criteria on predictive laws, and the axiom counts are
   direct enumerations of the conditions named in the roadmap.

## Consequences

- The discrimination criterion scores discrimination only. It does not
  bound the precision of either model's parameters, and no result here says
  that a good discriminator is, or is not, a good parameter design.
- Models are linear in their parameters with Gaussian priors and equal
  independent noise structure across the two models; nonlinear and
  discrepancy-laden models, evidence from TMCMC or SMC, misspecification
  with the truth outside the candidates, prior sensitivity and held-out
  measurements under different noise regimes (the roadmap tests for R-D) are
  not implemented.
- The selection probability assumes equal prior model probabilities and a
  Gaussian predictive law; the simulation is an independent check, not an
  expected value.
- The conjoint checks cover independence, monotonicity, double cancellation
  and the Thomsen condition on distinct level triples. Higher-order
  cancellation, the solvability and Archimedean conditions and the
  uniqueness of the representation cannot be checked on a finite table and
  are not attempted; the representation theory was cited and not read for
  this implementation (Krantz, Luce, Suppes and Tversky; Luce and Tukey),
  and only the abstract of Michell (1997) was consulted, as the reference
  ledger states. Mari, Wilson and Maul (2023) is not cited in code.
- The noise assessment is a parametric bootstrap from an additive fit made
  on noisy data, so it is slightly optimistic about additivity, and it
  depends on the declared noise standard deviation on the response scale. A
  noise level that is too large makes every table pass.
- Tables are limited to twelve levels per factor (the enumeration is
  `O(m^3 n^3)`).
- Atkinson and Fedorov (1975) is not in the reference ledger and was not
  read; T-optimality is cited through [REF-ATKINSON-DONEV-TOBIAS-2007].

## Verification evidence

`tests/test_design_model_discrimination.py` (25 tests) and
`tests/test_measurement_quantitative_structure.py` (19 tests), each about
5 to 8 seconds:

- T criterion in closed form: for `eta(x) = x^2` against a line, `T = 2/9`
  with fit `(2/3, 0)` on `{-1, 0, 1}` and `T = 16/81` with fit `(5/9, 0)` on
  `{-1, -1/3, 1/3, 1}`, both at relative 1e-12; weighted normal equations
  recomputed by hand; two distinct points give `T = 0`; and
  `KL(truth || best line) = n T / 2 = 1/3` through the predictive laws.
- KL: known means and equal noise equal `sum (eta_a - eta_b)^2 / (2 s^2)`;
  one reading with unequal prior variances equals the univariate formula in
  both directions; the predictive covariance entries equal
  `F S F' + R + tau^2 1 1'`.
- Shared offset: `constant_shift_divergence` equals the multivariate KL for
  `n = 1, 3, 8`, rises with `n` and stays below `delta^2 / (2 tau^2)`
  (within 1e-5 relative at `n = 10^6`); the exhaustive search picks
  `(-1, -1)` without an offset and `(-1, 0.5)` with `tau = 3`, and both
  equal a brute-force maximization of the Sherman-Morrison form.
- Selection: `Phi(5/2)` for a Mahalanobis distance 5 at relative 1e-12;
  simulation of 3000 replications within four Monte Carlo standard errors of
  `Phi(sqrt(2) / 2)` and of `Phi(sqrt(KL / 2))` with and without a shared
  offset, and the offset lowers the exact value by more than 0.1.
- Quantization: code divergence and selection probability equal an
  independent sum over codes from the normal CDF (relative 1e-9) for steps
  0.5, 1 and 2; the retained fraction is below one, rises monotonically as
  the step falls and exceeds 0.9999 at step 0.01; a code edge at the
  midpoint reproduces the analog `Phi(1/2)` at relative 1e-12; one code
  gives divergence 0 and probability 1/2.
- Conjoint counts by hand: `[[1,2],[2,1]]` has one row reversal and one
  column reversal; `[[0,2,3],[2,4,6],[4,6,8]]` has no independence or
  monotonicity violation, exactly one double-cancellation violation (rows
  and columns `(0,1,2)`, with `y_02 = 3 < y_20 = 4`) and two Thomsen
  violations; additive tables, integer and 20 random real ones, have none;
  counts are unchanged by a strictly increasing relabelling.
- FX-02-ORDINAL-FLIP: the table `A = [1, 1, 5]`, `B = [2, 2, 2]` has two
  strict row reversals and two column tie mismatches, unchanged under the
  relabelling 5 to 3, while the means 2.33333 against 2 flip to 1.66667
  against 2 (stored values within half a unit of the last digit).
- Noise only: the mean number of reversals of a 2 by 2 table over 4000
  seeded replications lies within four Monte Carlo standard errors of
  `sum 2 q (1 - q)`, `q = Phi(gap / (s sqrt 2))`; noise of 1e-6 produces no
  violation; strict ties count at least as much as weak ones in every
  replicate; a seeded noisy additive table is not flagged (p above 0.05)
  while a crossed table at noise 0.1 has `p <= 0.02`; results are
  reproducible for a fixed seed.

References: [REF-COVER-THOMAS-2006], [REF-ATKINSON-DONEV-TOBIAS-2007],
[REF-LINDLEY-1956], [REF-PUKELSHEIM-2006],
[REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971], [REF-LUCE-TUKEY-1964],
[REF-MICHELL-1997].
