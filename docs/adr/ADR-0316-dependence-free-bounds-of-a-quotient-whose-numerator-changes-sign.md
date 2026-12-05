# ADR-0316: Dependence-free bounds of a quotient whose numerator changes sign

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`uq.pbox.operations.quotient_dependency_bounds` and
`uq.pbox.infinite.quotient_dependency_free_bounds` bound the distribution
function of `X / Y` under any dependence, but they refuse a numerator whose
support contains both signs: their route needs `X / Y` to be monotone in `Y`,
which fails then. The independent quotient of such a numerator
(`uq.pbox.infinite.pbox_quotient_infinite`) exists. What was open is a bound
that holds for every joint law with the given marginals, for a divisor above
zero and a numerator of any sign, with infinite cell ends allowed.

No source was read for this change. The reduction to a sum, the outward
scaling and the extremal couplings are derived here; the Frechet inequalities
and the Birkhoff-von Neumann theorem (used only to justify an enumeration over
permutations) are classical and were not read. The sharpness of the Frechet
bounds of a sum for arbitrary marginals (Makarov, Ruschendorf) is classical
and not read, and is not asserted.

## Decision

1. **New module `uq.pbox.signed_quotient` (layer 2)**, standard library only,
   changing no existing module:
   - `signed_quotient_cdf_bounds` [EQ-MEAS-GUM-120]. For `Y > 0`,
     `{X / Y <= z} = {X - z Y <= 0}`. At `z = 0` this is `{X <= 0}` and the
     bounds are those of the p-box of `X` at 0. At `z > 0` the event is
     `{X + V <= 0}` with `V = -z Y`, and at `z < 0` with `V = |z| Y`. The
     Frechet bounds of a sum at the threshold 0 (the supremum and the
     infimum over the constant pieces of the step functions, as in
     `uq.pbox.intervals.frechet_cdf_bounds`, EQ-MEAS-GUM-045) are evaluated
     with every comparison decided exactly in rational arithmetic on the
     float values of the ends and of `z`. That routine is not called: it
     compares floats, and an outward-rounded product `z y` widened the bounds
     at thresholds within an ulp of a ratio of two ends (point masses 1 and 3
     at `z = 1.0 / 3.0` gave 0 to 1 against the exact 0; found in review).
   - `signed_quotient_extremal_coupling` and `SignedQuotientCoupling`
     [EQ-MEAS-GUM-121]: an explicit coupling of two discrete equal-weight
     laws whose probability of `{X / Y <= z}` is counted exactly from the
     constructed pairs and equals each bound (proof in EQ-MEAS-GUM-121).
2. **A divisor whose support reaches zero is refused** (first left end not
   positive) with the smallest left end in the message, as is a divisor cell
   at `+inf` and a non-finite threshold. The reduction to a sum holds for any
   `Y > 0`, but a box whose left end is at or below zero admits `Y = 0` or a
   negative divisor, where the quotient is undefined; the refusal also matches
   `uq.pbox.infinite`.
3. **The numerator may be unbounded**; the divisor's right ends may be
   `+inf`. At `z = 0` the new upper bound is the exact bound of `P(X <= 0)`
   and is therefore smaller than the infinite-end quotient bounds, which
   close the strict inequality through `a / inf = 0`.

## Consequences

- The bounds are valid for every joint law with those marginals, so they
  enclose the independent law; they do not enclose the p-box result of
  `pbox_quotient_infinite` at `z = 0` for a divisor that reaches `+inf`
  (0.775 against 0.75), because that routine closes `a / inf = 0`. They are wide: for
  a normal numerator of mean 0.4 and an `1 + Exp(1)` divisor (120 cells each)
  the interval at `z = 0.6` is 0.575 to 1 against 0.7466 to 0.7584 for
  independence.
- When the divisor's p-box reaches `+inf` the bounds jump at `z = 0` (12 and
  10 cells: lower bound 0.2333 at `z = -1e-300` and 0.3333 at 0, upper bound
  0.75 at 0 and 0.85 at `z = 1e-300`), since the last divisor cell may lie
  arbitrarily far out; they stay nondecreasing in `z`.
- Sharpness is established for the equal-weight discrete laws the tests
  enumerate or construct, not for arbitrary marginals. For a continuous law
  the p-box bounds enclose the attained values of its `n`-atom discretisation
  by at most `2 / n` (derived in EQ-MEAS-GUM-121 from a Lipschitz argument for
  a strictly increasing quantile function).
- The coupling needs `lcm(n, m)` sub-atoms (at most 2 000 000), takes equal
  weights only and refuses `z = 0` (every coupling then has the same
  probability). It is an existence construction at the atoms of the sample,
  not a copula of continuous marginals. All sorting, thresholds and counts
  use exact rational keys, so the construction attains the bound exactly
  (the proof is in EQ-MEAS-GUM-121).
- Quadrant dependence (`"pqd"`, `"nqd"`) with a sign-changing numerator,
  partial dependence information (a correlation bound), a divisor whose
  support contains zero and a product with a sign-changing factor are not
  provided. The docstrings of `uq.pbox.infinite` that say a dependence-free
  quotient needs a numerator of one sign remain true of those functions.

## Verification evidence

`tests/test_uq_pbox_signed_quotient.py`, no roadmap fixture (the oracles
carry no `FX-` name); Python 3.12 with pytest 19 tests in 5.8 to 7.4 s,
Python 3.11 and 3.13 with unittest 19 tests in 2.1 and 1.9 s (the package
import adds about 7 s):

- Nonnegative numerator: the bounds equal `quotient_dependency_bounds`
  (finite ends, 9 and 7 cells, 12 thresholds, largest difference 1.1e-16 at
  24 values) and `quotient_dependency_free_bounds` (infinite ends,
  exponential envelope of 8 cells over `1 + Exp(1)` of 6 cells, 8 thresholds,
  largest difference 5.6e-17 at 16 values). At `z = 0` the new bounds are
  0 and 1/8 (only the first left end of the envelope is 0), against 0 and
  0.2917 for the infinite-end route; a second check at `z = 0` compares with
  `floor(12 F_lo) / 12` and `(floor(12 F_up) + 1) / 12` computed from
  `statistics.NormalDist`, and a hand count of four atoms gives 1/2.
- Float route: for three p-box pairs, 120 random thresholds give bounds equal
  to `frechet_cdf_bounds` (sum, at 0) with the divisor ends moved one float
  outward, and 316 thresholds at `a / b` for an end `a` of `X` and an end `b`
  of `Y` and its float neighbour are inside it.
- Speed: all keys are exact integers (floats are dyadic, a common power of
  two scales the ends of `X`, the products `|z| y` and one more bit); with
  Fraction keys 39 thresholds took 10.7 s at 1000 cells and 55.9 s at 4000,
  with integer keys 0.64 s and 2.99 s.
- Independent quotient: `pbox_quotient_infinite` of two normal laws (12
  cells) over `1 + Exp(1)` (10 cells) lies inside the bounds at nine nonzero
  thresholds (smallest margin 0, largest gap of the lower bounds 0.1417); at
  `z = 0` its upper bound is 0.775 against 0.75. Both bounds are nondecreasing
  over 80 thresholds, and the jump at 0 quoted above is asserted.
- Seeded copulas (independence, comonotone, countermonotone, Gaussian with
  `rho` -0.9, 0 and 0.9, a shuffle of min with 9 pieces; 30000 pairs each,
  `X` normal(0.4, 1), `Y = 1 + Exp(1)`, 120 cells, ten thresholds): all 70
  empirical values lie inside the bounds with 4.5 binomial standard errors of
  slack; the largest excess over a bound is 0.04 standard errors. It is a
  validity check, not an expected value, and none of these copulas is
  asserted to come close to a bound (at `z = 0.6` the bounds are 0.575 to 1
  and the sampled values of a scratch run with seed 7 were 0.67 to 1).
- Sharpness, exact comparisons: eight seeded sets of six atoms and eight
  thresholds (64 pairs of bounds) equal the minimum and the maximum over all
  720 permutations (difference 0); for 12 and 9, 7 and 7, 10 and 4, 5 and 8
  atoms and nine thresholds the bounds equal an independent optimum, a
  maximum bipartite matching on `lcm(n, m)` sub-atoms with Fraction
  comparisons written in the test (difference 0), and the 72 constructed
  couplings recounted exactly from their pairs have exactly that value and
  the stated marginals. For 60 atoms of the normal and `1 + Exp(1)` laws at
  six thresholds the p-box bounds enclose the attained values with largest
  difference 0.0167 against `2 / n = 0.0333`.
- Near ties (the defects of the review, now fixed): atoms rounded to 0.01 (6
  and 4 atoms, five seeded sets) with 60 thresholds that are float ratios or
  their float neighbours give bounds and 120 couplings equal to the exact
  optimum; 35 pairs of point masses with inexact quotients (7 numerators and 5
  divisors, 105 thresholds including `z = x0 / y0` and both neighbours) give
  the exact indicator, and the point masses 1 and 3 with `z = 1.0 / 3.0` give 0 to 0.
- Degenerate marginals with representable quotients: point masses at (3, 2),
  (-3, 2), (0, 5), (-1, 0.5), (2.5, 0.5) give the indicator exactly at eight
  thresholds each; a point-mass numerator over a six-atom divisor gives equal
  lower and upper bound, equal to the exact law.
- Refusals: a first left end of 0 or -0.5, the exponential box (first left
  end 0), a divisor cell at `+inf`, a NaN or infinite threshold, `z = 0` in
  the coupling, an unknown bound name, a nonpositive atom and an empty atom
  list.
