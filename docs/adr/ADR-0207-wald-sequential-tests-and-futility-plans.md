# ADR-0207: Wald sequential tests, their exact operating curves and a futility plan

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.power.sample_size`, `measurement.design.sequential.futility` and `measurement.design.sequential.confidence_sequences`
hold fixed-sample power, group-sequential boundaries with futility, and
anytime-valid confidence sequences. Work package 08 of the measurement
roadmap still lacked the classical item-by-item sequential sampling plan of
the NIST/SEMATECH handbook, Wald's sequential probability ratio test for a
binomial proportion and a normal mean with its operating characteristic and
average sample number, a check of those approximations against exact values,
and a one-sided plan whose futility boundary comes from a stated rule. Work
package 14 listed "sequential stopping problems" as not started.

## Decision

1. **New module `measurement.design.sequential.wald` (layer 5)**, standard library only,
   built on `measurement.design.power.sample_size` (quadrature nodes), `measurement.design.sequential.futility`
   (the recursive integral of the score process) and `numerics.optimize`:
   - `binomial_sequential_plan`, `sequential_plan_table`,
     `binomial_sequential_decide`: the lines `x_a = -h1 + s n` and
     `x_r = h2 + s n` with the printed `k`, `h1`, `h2` and `s`, the integer
     acceptance and rejection numbers and the table of a plan
     [EQ-MEAS-PLAN-040];
   - `binomial_sequential_exact`: exact acceptance, rejection and average
     sample number of the truncated test by dynamic programming over the
     number of defectives [EQ-MEAS-PLAN-041], derived here;
   - `binomial_wald_approximation`, `normal_wald_approximation`: Wald's
     approximate operating characteristic and average sample number from the
     root of `E[exp(h Z)] = 1`, with the limit at `h = 0`
     [EQ-MEAS-PLAN-042], derived here and labelled approximations;
   - `normal_sequential_plan`, `normal_sequential_exact`,
     `normal_sequential_decide`: the normal-mean test with known variance
     and its exact truncated outcome law by recursive Gauss-Legendre
     integration of the log-likelihood-ratio walk [EQ-MEAS-PLAN-043], derived
     here;
   - `conditional_power`, `conditional_power_futility_boundaries`,
     `one_sided_futility_plan`: a futility boundary where the conditional
     power of the final look falls to a threshold, with exact stopping
     probabilities from the existing recursion [EQ-MEAS-PLAN-044], derived
     here.
2. **Truncation is decided by the midline.** A test still running at the
   truncation size is accepted when the cumulative defectives (or the
   log-likelihood ratio) are at or below the midpoint of the two limits and
   rejected otherwise. This is a choice of the library; the handbook gives
   only the rule of thumb of three times the single-plan size. The undecided
   share is reported, and the boundary and truncation exits are kept apart.
3. **The approximations are never presented as exact.** The results of
   `*_wald_approximation` carry the root `h`; the tests compare them with the
   exact curves, and the guide states that the approximate average sample
   number is below the exact one because the overshoot of the limits is
   ignored.
4. **The handbook's other printed plans are not reproduced.** The rows
   `n = 49` to `109` of "other sequential plans" and the single and double
   plans are printed without their parameters; they are listed as not
   implemented in the reference entry.

## Consequences

- Sequential tests for other families (Poisson, exponential), composite
  hypotheses, two-sided Wald tests with an inner wedge, and the curves for a
  group-sequential binomial plan are not implemented.
- The exact normal-mean curves cost a dense kernel of `(24 panels)^2` nodes
  per step; they are meant for planning (tens to hundreds of readings), not
  for streams.
- The conditional power of the futility rule counts the final look only. With
  efficacy boundaries at interim looks the chance of rejecting later is at
  least that large, so the boundary is conservative in the sense of stopping
  slightly more often than a rule that counted every later look.
- `FutilityPlan` takes the efficacy boundaries as given; it does not
  re-solve them for the futility rule, so the type I error with futility is
  at most that of the efficacy-only plan.

## Verification evidence

`tests/test_design_sequential_wald.py`. The handbook example has no entry in
the fixture catalogue of the measurement roadmap and is named `NIST-PMC26` in
the tests (no `FX-` prefix):

- NIST-PMC26, constants: `k` = 2.39790, `h1` = 0.93886, `h2` = 1.20538,
  `s` = 0.039747, compared with the printed `0.939`, `1.205` and `0.04`
  within half a unit of the printed digit.
- NIST-PMC26, table: the acceptance and rejection numbers for `n = 1` to `26`
  equal the printed table (`x` for `n = 1`; reject 2 for `n = 2` to `19` and
  3 for `n = 20` to `23` with acceptance impossible; accept 0 and reject 3 for
  `n = 24` to `26`); the integer numbers from the printed rounded lines
  `-0.939 + 0.04 n` and `1.205 + 0.04 n` give the same table; `n = 1` gives
  -1 and 2 and `n = 24` gives 0 and 3 as the text says.
- Exact binomial test, truncated at 156 (three times the single-plan size 52
  printed on the page): the dynamic programme equals the sum over all `2^14`
  item sequences at 1e-12 for `p` = 0.1, 0.3 and 0.55; the error rates are
  0.022056 at `p1` (nominal 0.05) and 0.099638 at `p2` (nominal 0.10), both
  below nominal; the undecided share before truncation is 1.3e-4 at `p1`,
  6.7e-3 at `p` = 0.04 and 1.5e-4 at `p2`; the likelihood-ratio bounds hold
  on boundary exits (`A P_{p1}(reject)` 0.3968 at most 0.9003, and
  `P_{p2}(accept)` 0.09957 at most `B P_{p1}(accept)` 0.10293).
- Seeded simulation (8000 sequences per value), accept share against exact:
  0.97625 against 0.97794 (MCSE 0.0016), 0.61475 against 0.61557 (MCSE
  0.0054) and 0.09713 against 0.09964 (MCSE 0.0033) at `p` = 0.01, 0.04
  and 0.10; average sample number 30.09 against 30.21 (MCSE 0.17), 38.16
  against 38.79 (MCSE 0.31) and 22.32 against 22.37 (MCSE 0.20).
- Wald's approximation, binomial: the identity `p a^h + (1 - p) b^h = 1`
  holds at 1e-10 for seven rates; `h` = 1 and -1 and the operating
  characteristic is 0.95 and 0.10 at `p1` and `p2`; the curves are
  continuous at `p = s`; against the exact values the operating
  characteristic is 0.95000 against 0.97794 at `p1`, 0.10000 against
  0.09964 at `p2` and 0.5587 against 0.6156 at `p` = 0.04, and the average
  sample number is 27.96, 16.45 and 29.61 against 30.21, 22.37 and 38.79:
  the approximation understates the sample number by 7 % to 27 %.
- Wald's approximation and the exact test, normal mean (known variance, shift
  `(mu1 - mu0)/sigma` = 1, truncation 100 or 120): the exact error rates are
  0.029341 at `mu0` and 0.057310 at `mu1`, below the nominal 0.05 and 0.10;
  the approximation gives 0.95000 against 0.97066 at `mu0`, 0.56215 against
  0.55071 at the midpoint and 0.10000 against 0.05731 at `mu1`, with average
  sample numbers 3.988, 6.507 and 4.752 against 5.565, 10.091 and 6.492.
  The identity `h m + h^2 v / 2 = 0` holds at 1e-12 for seven means.
- Exact normal-mean test: the first two steps equal a Simpson integral on
  4000 intervals at 1e-12; one reading equals the normal cdf values at 1e-14;
  doubling the panels changes the results by less than 1e-9; the boundary
  likelihood-ratio bounds hold; for `sigma` = 2 and `mu1 - mu0` = 1.5 a seeded
  simulation (8000 runs, truncation 60) gives an accept share of 0.96663
  against exact 0.96638 (MCSE 0.0020) and 0.06438 against 0.06586 (MCSE
  0.0028) at `mu0` and `mu1`, with average sample numbers 9.145 against 9.104
  (MCSE 0.076) and 10.794 against 10.685 (MCSE 0.079).
- Futility plan, four equally spaced looks, one-sided `alpha` = 0.025, power
  0.9 (drift 3.27101, efficacy 4.33263, 2.96313, 2.35904, 2.01409), threshold
  0.2: futility boundaries -2.33606, -0.30622, 0.89550 and 2.01409; the
  conditional power at each boundary is 0.2 at 1e-12 and by simulation
  within four MCSE; type I error 0.024574 against 0.025000 without futility
  and power 0.897123 against 0.900000; expected information under the null
  0.69558 against 0.99720 without futility and 0.75538 against 0.76334 under
  the alternative; the exact stopping probabilities per look agree with a
  simulation of 100000 score paths within four MCSE.
- Two-look power loss: with no early efficacy and threshold 0.1, the fixed
  power `1 - Phi(2 - 3)` = 0.841345 equals the engine at 1e-9; the loss is
  0.000219, below `gamma P(futility stop)` = 0.000351.
