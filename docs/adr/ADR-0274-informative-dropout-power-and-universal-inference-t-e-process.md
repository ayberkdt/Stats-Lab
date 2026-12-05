# ADR-0274: Informative dropout in the unbalanced power simulation and a universal-inference e-process for a normal mean

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Work package 08 of the measurement roadmap covers planning and sequential
tools. Two gaps were left open by earlier records. The simulated power of
unbalanced random-intercept designs (ADR-0261) loses visits only by a
missing-at-random rule that depends on what was already observed, while
measurement campaigns also lose runs because of the value they would have
shown. The anytime-valid tests for a normal mean with unknown variance had
the scale-invariant t-test martingale (ADR-0192) but not the likelihood-ratio
construction of universal inference, which needs no reduced filtration.

## Decision

1. **New module `measurement.design.power.mixed_informative_dropout` (`uncertis.measurement.design`, layer
   5, standard library only)** [EQ-MEAS-PLAN-080, EQ-MEAS-PLAN-081]:
   - `InformativeDropout`: a monotone selection model in which a unit is lost
     before visit `j` with probability `expit(a + b y_{j-1} + g y_j + c arm)`
     where `y_j` is the response it would show at visit `j` (derived here);
     `g = 0` is the missing-at-random rule of `MarDropout`
     (`InformativeDropout.as_mar`);
   - `observation_probabilities` and `expected_retained_size`: the exact
     probability that a visit is observed and the exact mean and variance of
     the retained size, by Gauss-Hermite quadrature over the cluster effect
     and a transfer recursion over the visit errors (derived here);
   - `simulate_informative_dropout_power`: power of the arm contrast, its
     bias against the true value and the retained size, each with its Monte
     Carlo standard error, under the REML analysis (or the GLS z test with the
     true variances) that assumes the loss is at random. When `g = 0` the
     next response is drawn only if the rule needs it, so the random stream
     is consumed as in `simulate_unbalanced_mixed_power` and the result equals
     that of the existing simulation for the same seed in every field.
2. **New module `measurement.design.universal_inference.normal_mean`** [EQ-MEAS-PLAN-082,
   EQ-MEAS-PLAN-083, EQ-MEAS-PLAN-084]:
   - `universal_t_log_e_process`, `universal_t_e_process`: the running
     likelihood-ratio e-value of universal inference (classical, not read)
     for `H0: mu = mu_0` with unknown `sigma`, whose numerator is the
     density at a predictable shrinkage estimate and whose denominator is the
     likelihood maximised over `sigma`; `E_n <= M_n` with `M_n` a martingale
     of mean one, so Ville's inequality gives the anytime-valid test and
     p-value (derived here for the normal model);
   - `universal_t_confidence_sequence`: the closed-form interval
     `xbar_n +- sqrt((B_n - SS_n) / n)` (the maximised null likelihood is
     quadratic in `mu_0`), returned as a `BettingSequence` so that it can be
     compared with `gaussian_t_confidence_sequence`;
   - `simulate_universal_t_study`: seeded type I error, coverage, power,
     crossing times and widths of the universal and the t sequences.
3. **No change to existing modules.** The module docstring of
   `measurement.design.sequential.betting` (lines 23 to 27) says that the one-sided and
   universal-inference t e-processes are not implemented; the running
   universal-inference e-process of a normal mean now exists in the new module
   (the generic single-split test of `stats.inference.testing.anytime_valid` is unchanged)
   and that sentence is left for a later edit.

## Consequences

- With a nonzero `g` the likelihood analysis is biased; the bias and the
  power are reported, but no remedy (pattern-mixture or joint models, weights)
  is offered, and the dropout model is one monotone logistic rule with a
  random intercept of normal form.
- The universal-inference sequence is valid for the filtration of the
  readings but is wider and slower than the scale-invariant t sequence in the
  seeded runs, because the plug-in estimate has to be learned (the t sequence
  is valid only for its reduced filtration). The shrinkage prior is a
  declared choice, and any predictable estimate keeps the guarantee. The
  split (single estimate from a first part) variant, one-sided versions and
  non-normal families are not started.
- `E[M_n] = 1` is checked by quadrature for `n = 2` and `3` only (the
  quadrature is not exact for the logistic or Gaussian-ratio integrands); the
  supermartingale statement for general `n` rests on the pathwise bound and
  the martingale argument.

## Verification evidence

`tests/test_design_mixed_power_informative.py` (no roadmap fixture, seeded
checks within four Monte Carlo standard errors):

- Loss probability against the logistic formula to 1e-15; `g = 0` equal to
  `MarDropout`.
- Observation probabilities: constant rule equal to `(1 - p)^v` at 1e-12;
  one step against a one-dimensional Gauss-Hermite integral of the logistic
  function of a normal variable at 1e-10; three visits (0.3058213 and
  0.1175293) against a four-fold tensor sum at 1e-9 and a 20000-draw
  simulation; orders 16 and 48 equal to 1e-9.
- Exact retained size mean 26.1026 and variance 13.0468 (variance against the
  probability mass function at 1e-10); seeded mean 26.1093 with standard error
  0.0659 (3000 data sets).
- Equality with `simulate_unbalanced_mixed_power` for the same seed, every
  field exactly equal, for the known analysis (400 data sets), REML with
  Satterthwaite t (40) and complete data (100).
- Informative rule `expit(-1.2 + 0.3 arm + 1.0 y_now)`: bias -0.0692 (MCSE
  0.0123) and power 0.5397 (MCSE 0.0091) against a separate generator and
  dense GLS on a second stream (mean 1.4431, power 0.5407); bias 0.0043 (MCSE
  0.0121) at `g = 0`; REML and GLS biases of the same 150 data sets -0.1028
  and -0.1010.

`tests/test_design_universal_inference_t.py` (no roadmap fixture):

- `log E_n` against a direct density product over a golden-section null
  maximum (3.6e-15); predictable estimates against the definition (1e-12);
  null-mean-free numerator (1e-12); affine invariance (1e-11).
- `log E_n <= log M_n` on 180 null sequences (smallest gap 2.0e-07);
  `E[M_2] - 1 = -5.6e-15`, `E[M_3] - 1 = 5.3e-06`, `E[E_2] = 0.59416`,
  `E[E_3] = 0.53123`; `E[E_1] = 0.5930736` equal to the folded-normal closed
  form and Simpson integration (7.9e-15).
- Confidence sequence ends equal to the bisection roots of the e-process
  (1e-9); excluded exactly when the path has crossed `1/alpha`.
- Seeded type I error at most 0.0133 and coverage at least 0.9747 for both
  sequences (horizon 50, 1500 sequences, MCSE up to 0.0038); power 0.441 and
  0.792 (shift 0.5) and 0.991 and 1.000 (shift 1.0) for the universal and the
  t martingale (1000 sequences, horizon 60).

References: [EQ-MEAS-PLAN-072], [EQ-MEAS-PLAN-073], [EQ-MEAS-PLAN-033],
[EQ-MEAS-PLAN-034].
