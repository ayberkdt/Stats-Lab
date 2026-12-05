# ADR-0305: A detection probability that depends on the age of the failure and a Brownian drift with piecewise-constant parameters

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0284 added the cost rate and the optimal age of age replacement with
periodic checks that find a failure with a constant probability and a downtime.
A check is more likely to find a failure that has been present for a while than
one that has just happened, so the probability depends on the time since the
failure; the constant probability was the stated limit of that policy. ADR-0232
added the Brownian drift and diffusion of the error with the stay probability
inside two limits for one constant drift and diffusion; an instrument whose
drift changes at known times (a change of use, of site or of a component) was
left out.

No source was read for this change. The renewal-reward theorem, the method of
images, the change of measure and the Chapman-Kolmogorov equation are
classical and are labelled as not read; the cycle with an age-dependent
detection probability, the likelihood and Fisher scoring of the pieces and the
recursion of the stay probability over the pieces are derived here and checked
by independent routes in the tests.

## Decision

1. **A new module `measurement.traceability.oot_age_detection_piecewise` (layer 5)**, standard
   library only, that imports `measurement.traceability.oot_frailty_imperfect`,
   `measurement.traceability.oot_cure_checked`, `measurement.traceability.oot_interval_brownian`,
   `measurement.traceability.oot_noisy_replacement` and `measurement.traceability.drift_nonlinear`
   without changing them:
   - `AgeDetection`: the increasing function
     `p(a) = p_inf - (p_inf - p_0) exp(-a / s)` of the age `a` of the failure
     [EQ-MEAS-TRC-090];
   - `aged_checked_cycle`: the expected operating length, cycle length,
     undetected time, probabilities of failure and of detection and expected
     cost of a cycle, as a sum over the checks after the failure inside the
     integral over the time of the failure, evaluated with prefix sums and
     Gauss-Legendre rules on the cells of the checks (first cell graded towards
     zero) [EQ-MEAS-TRC-090];
   - `aged_checked_cost_rate`, `optimal_aged_checked_age` and
     `simulate_aged_checked_replacement`: the renewal-reward cost rate, its
     minimizer over the age and a seeded renewal simulation
     [EQ-MEAS-TRC-091];
   - `piecewise_brownian_loglikelihood`: the likelihood of the increments of
     calibration histories with a drift and a diffusion per piece
     [EQ-MEAS-TRC-092];
   - `fit_piecewise_brownian` and `PiecewiseBrownianFit`: the maximum
     likelihood by Fisher scoring, with standard errors
     [EQ-MEAS-TRC-093];
   - `piecewise_brownian_stay_probability` and
     `PiecewiseBrownianFit.stay_probability`: the probability of staying inside
     two limits by a recursion of the killed density over the pieces
     [EQ-MEAS-TRC-094].
2. **The existing models are the special cases.** With `p_0 = p_inf` the cycle,
   cost rate and optimal age are those of `imperfect_checked_cycle`,
   `imperfect_checked_cost_rate` and `optimal_imperfect_checked_age`; with one
   piece the likelihood, fit and stay probability are those of
   `brownian_loglikelihood`, `fit_brownian_drift` and
   `brownian_stay_probability`. The result types of the policy are those of
   `oot_frailty_imperfect` and `oot_noisy_replacement`.
3. **The policy is for a finite age.** Run until a failure is found is not a
   candidate of the search and `inf` is refused; at most 300 checks before the
   age are accepted, because the cost of one evaluation grows with the square
   of the number of checks.
4. **The break times are known.** The pieces are between the breaks given; an
   increment that straddles a break carries information on both pieces, so the
   fit solves for all pieces at once. A piece that overlaps fewer than two
   increments is refused.
5. **The recursion uses a grid in the band.** The grid has panels no wider than
   1.5 times the smallest spread of the pieces before the last, at most 80;
   pieces that need more are refused with a message instead of being evaluated
   coarsely.

## Consequences

- A detection probability that grows with the age makes the cycle longer and the
  undetected time longer than a constant probability equal to `p_inf` and shorter
  than one equal to `p_0`; the policy is not that of a constant probability with
  the mean detection of the cycle.
- The cost rate has a kink at every multiple of the check interval, so the
  minimum can sit at a check; the optimal age is the best point of a grid refined
  by the multiples of the interval and a golden-section search, and a second
  local minimum between grid points is not excluded.
- The detection function is a stated two-parameter family. Other forms, a
  detection probability that depends on the number of earlier checks, and
  estimating the function from data are not provided.
- The standard errors of the pieces are asymptotic; in 300 seeded refits of 30
  histories the standard error of the drift of the last piece, which has the
  fewest increments, is about 8 percent too small.
- The break times are not estimated; a fit with a wrong break is biased in both
  neighbouring pieces. Noisy readings, a drift that changes continuously and
  stay probabilities that account for the uncertainty of the fitted pieces are
  not provided.
- The tests take about 17 s after the package import.

## Verification evidence

`tests/test_measurement_oot_age_detection_piecewise.py` (no roadmap fixture;
oracles recomputed in the tests; 26 tests, about 24 s including the package
import):

- Quadrature rule: the Gauss-Legendre rule of orders 8, 10 and 12 integrates
  polynomials up to degree `2 n - 1` to 1e-13.
- Constant function: for shapes 0.7, 1.7 and 3, probabilities 0.3 and 1 and ages
  0.9 and 2.3 (interval 0.25, scale 1.5) the operating length, cycle length,
  undetected time, expected cost and detection probability equal those of
  `imperfect_checked_cycle` and the cost rate that of
  `imperfect_checked_cost_rate` (relative differences at most 1.6e-14). The
  optimal age 0.689024 and cost rate 2.802843 for a constant probability 0.6
  equal those of `optimal_imperfect_checked_age` (differences 2.5e-9 and 4e-16).
- Double sum: for `p_0 = 0.15`, `p_inf = 0.85`, `s = 0.4`, interval 0.35 and
  scale 1.6, the operating length at the age 1.7 (shape 1.8) is 1.458769 and at
  the age 2.45 (shape 1.3) 1.676308, equal to a sum over 2500 pieces per cell
  and the checks after each (relative differences 9.3e-10), and the detection
  probabilities 0.393901 and 0.760002 differ by at most 1.0e-9. The undetected
  time equals the operating length minus `E[min(X, T)]` by Simpson's rule
  (1e-6) and the expected cost is the sum of its parts. The detection
  probability and undetected time lie between those of the constant policies at
  `p_0` and `p_inf`. An age below the first check never detects.
- Optimal age: with `p_0 = 0.2`, `p_inf = 0.9`, `s = 0.4`, interval 0.3, scale 1.5
  and shape 2.2 the optimal age is 0.692682 and the cost rate 2.797870, not
  above an exhaustive scan of 620 ages and the multiples of the interval
  (2.797870 at 0.6925, difference -7.9e-8). A cap on the age is reported.
- Simulation: renewal simulations of 60000 cycles (seeds 11 and 12) are 0.70 and
  0.40 standard errors from the cost rate (3.36315 against 3.35638 at the age
  1.4; 4.20643 against 4.20297 at the age 2.2).
- Likelihood of the pieces: the log-likelihood -42.8445 of seven histories with
  breaks 2 and 4 equals the sum of the dense Gaussian densities of the readings
  given the first, by a Cholesky factorization (relative difference 2.2e-16);
  with one piece or equal parameters it equals `brownian_loglikelihood` (below
  1e-12).
- Fit of the pieces: with one piece the fit equals `fit_brownian_drift`
  (drift 0.293594, sigma 0.682558, log-likelihood -47.0166, differences at most
  6e-17); without straddling increments the pieces equal the two separate fits
  (below 1e-11 after one iteration). For 25 histories with breaks 2 and 4 the
  drifts 0.50145, -0.29917 and 0.70104, sigmas 0.44989, 1.11469 and 0.75058 and
  log-likelihood -101.8138 (24 iterations, last step 4.1e-14) have scores of
  zero to 1e-6 and 1e-5 by central differences and are not improved by
  perturbations; the squared standard errors of the drifts equal the diagonal of
  the inverse of second differences (below 1e-5). In 120 seeded refits of 30
  histories the intervals of the drifts cover 97.5, 92.5 and 88.3 percent of the
  time and those of the diffusions 91.7, 86.7 and 93.3 percent.
- Stay probability: with one piece it equals `brownian_stay_probability` (below
  1e-12); with three equal pieces it equals the one-piece series at times 1, 3
  and 6 (0.986801, 0.718710 and 0.370919, differences at most 5.6e-16) and with
  five equal pieces 0.313887 (5.6e-17). Seeded bridge simulations of 10000 paths
  are 1.6 and 1.1 standard errors from the recursion (0.52086 against 0.51300 and
  0.64786 against 0.64261). Pieces too short for the grid are refused.
