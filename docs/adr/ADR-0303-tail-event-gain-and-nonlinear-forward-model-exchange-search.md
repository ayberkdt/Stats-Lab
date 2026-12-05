# ADR-0303: Gain about a tail event and an exchange search for a nonlinear forward model

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.metrology.goal_gain` scores a design by the information gain about
a smooth function of the parameters, and `measurement.design.metrology.gain_estimators`
searches designs by exchange for readings that are linear in the parameters.
Two cases of work package 12 were left open: a mission question that is a
yes-or-no event, "does the quantity exceed a threshold?", whose information
gain is that of a binary variable, and readings whose mean is a nonlinear
function of the parameters, where the information matrix depends on the
parameters and the exchange search needs a criterion that does not.

## Decision

New module `measurement.design.metrology.tail_gain` (layer 5, standard library only):

1. **Tail event of a linear quantity.** `tail_event_information_gain` gives
   `I(y; 1{a' theta + b > c}) = H(p0) - E H(Phi((mu - c) / s))` as a
   one-dimensional quadrature over the posterior mean, for any number of
   parameters [EQ-MEAS-DES-120].
2. **Any target.** `nested_tail_event_gain` is a nested Monte Carlo estimate
   of the same gain for a target of any shape, with the outer draw included in
   its inner sample [EQ-MEAS-DES-121].
3. **Choice of a design.** `best_tail_event_design` enumerates the multisets
   of candidate points [EQ-MEAS-DES-122].
4. **Nonlinear forward model.** `NonlinearForwardProblem` carries the
   response, its noise variance and an optional analytic gradient;
   `local_design_criterion` is `ln det(M(theta_0) + V^-1)` at a guess and
   `pseudo_bayesian_design_criterion` its mean over fixed prior draws;
   `nonlinear_exchange_design` searches by the existing greedy start and
   best-improvement exchange and `enumerate_nonlinear_design` by enumeration
   [EQ-MEAS-DES-123]. For a response linear in the parameters both criteria
   equal the posterior log-determinant criterion and the search returns the
   design of `goal_oriented_exchange_design` with the D criterion.

The exchange helpers of `measurement.design.metrology.gain_estimators` and the model checks
of `measurement.design.metrology.goal_gain` are reused, not copied.

## Consequences

- Only a linear quantity has the exact tail gain; a nonlinear target needs the
  nested estimate, which has a bias of order `1 / inner` and a large standard
  error for the sizes that fit a test.
- The changeover-cost search is not extended to nonlinear forward models, a
  goal-oriented (c-type) criterion for a nonlinear model and a tail target
  combined with a nonlinear forward model are not built, and the nonlinear
  criteria use a Gaussian linearisation rather than the exact gain.
- The exchange search is local; tied optima (the exponential-decay example has
  a tie between two multisets) are returned in search order.

## Verification evidence

`tests/test_design_measurement_design_tail.py`:

- Tail gain against a joint dense quadrature: one parameter 0.336484 (difference
  6.5e-9), two parameters 0.281016 (difference 2.5e-4 from a midpoint grid).
- All 125 ordered three-run designs of the straight line against an
  independent posterior algebra and trapezoid: largest difference 1.9e-15;
  best multiset (0.5, 1, 1) with gain 0.385587 among 35.
- FX-12-COPT-CALIBRATION: best five-run multiset one run at -1 and four at
  +1, `n` times the posterior variance 0.999999998 (stored 1.0) and
  1.3599999966 for the equal-weight four-run design (stored 1.36).
- Nested tail gain 0.35268 (standard error 0.02668) against the exact
  0.334855 (z = 0.67).
- Linear response: the exchange search equals the library D design for four
  runs with an analytic gradient and with differences; criterion within 1e-12
  and 1e-8 of the dense determinant; the local and pseudo-Bayesian criteria are
  equal at any guess and draws.
- FX-12-EIG-SCALAR: `1/2 [Phi + ln 4]` = 0.8047189562 for both criteria.
- Exponential decay: local criterion 4.060252 equal to a scan of all 512
  ordered designs and to the exchange result; pseudo-Bayesian criterion
  6.853131 for the enumeration (330 multisets) and the exchange search; the
  local design changes with the guess.
