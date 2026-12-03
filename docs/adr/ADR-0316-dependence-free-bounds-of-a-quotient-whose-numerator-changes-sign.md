# ADR-0316: Dependence-free bounds of a quotient whose numerator changes sign

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`uq.pbox_operations.quotient_dependency_bounds` and
`uq.pbox_infinite.quotient_dependency_free_bounds` bound the distribution
function of `X / Y` under any dependence, but they refuse a numerator whose
support contains both signs: their route needs `X / Y` to be monotone in `Y`,
which fails then. The independent quotient of such a numerator
(`uq.pbox_infinite.pbox_quotient_infinite`) exists. What was open is a bound
that holds for every joint law with the given marginals, for a divisor above
zero and a numerator of any sign, with infinite cell ends allowed.

No source was read for this change. The reduction to a sum, the outward
scaling and the extremal couplings are derived here; the Frechet inequalities
and the Birkhoff-von Neumann theorem (used only to justify an enumeration over
permutations) are classical and were not read. The sharpness of the Frechet
bounds of a sum for arbitrary marginals (Makarov, Ruschendorf) is classical
and not read, and is not asserted.

## Decision

1. **New module `uq.pbox_signed_quotient` (layer 2)**, standard library only,
   changing no existing module:
   - `signed_quotient_cdf_bounds` [EQ-MEAS-GUM-120]. For `Y > 0`,
     `{X / Y <= z} = {X - z Y <= 0}`. At `z = 0` this is `{X <= 0}` and the
     bounds are those of the p-box of `X` at 0. At `z > 0` the event is
     `{X + V <= 0}` with `V = -z Y`, and at `z < 0` with `V = |z| Y`; the
     p-box of `V` is the scaling of that of `Y` with every inexact end rounded
     outward. The Frechet bounds of a sum, `uq.interval_pbox.frechet_cdf_bounds`
     with `operation="sum"` (EQ-MEAS-GUM-045), are reused unchanged at the
     threshold 0.
   - `signed_quotient_extremal_coupling` and `SignedQuotientCoupling`
     [EQ-MEAS-GUM-121]: an explicit coupling of two discrete equal-weight
     laws whose probability of `{X / Y <= z}` is counted from the constructed
     pairs and which is meant to equal each bound.
2. **A divisor whose support reaches zero is refused** (first left end not
   positive) with the smallest left end in the message, as is a divisor cell
   at `+inf` and a non-finite threshold. The reduction to a sum holds for any
   `Y > 0`, but a box whose left end is at or below zero admits `Y = 0` or a
   negative divisor, where the quotient is undefined; the refusal also matches
   `uq.pbox_infinite`.
3. **The numerator may be unbounded**; the divisor's right ends may be
   `+inf`. At `z = 0` the new upper bound is the exact bound of `P(X <= 0)`
   and is therefore smaller than the infinite-end quotient bounds, which
   close the strict inequality through `a / inf = 0`.

## Consequences

- The bounds are valid for every joint law with those marginals and say
  nothing about the independent case beyond enclosing it. They are wide: for
  a normal numerator of mean 0.4 and an `1 + Exp(1)` divisor (120 cells each)
  the interval at `z = 0.6` is 0.575 to 1 against 0.7466 to 0.7584 for
  independence.
- Sharpness is established for the equal-weight discrete laws the tests
  enumerate or construct, not for arbitrary marginals. For a continuous law
  the p-box bounds enclose the attained values of its `n`-atom discretisation
  by at most `2 / n` (derived in EQ-MEAS-GUM-121 from a Lipschitz argument for
  a strictly increasing quantile function).
- The coupling needs `lcm(n, m)` sub-atoms (at most 2 000 000), takes equal
  weights only and refuses `z = 0` (every coupling then has the same
  probability). The explicit coupling is an existence construction at the
  atoms of the sample; it is not a copula of the continuous marginals.
- Quadrant dependence (`"pqd"`, `"nqd"`) with a sign-changing numerator,
  partial dependence information (a correlation bound), a divisor whose
  support contains zero and a product with a sign-changing factor are not
  provided. The docstrings of `uq.pbox_infinite` that say a dependence-free
  quotient needs a numerator of one sign remain true of those functions.

## Verification evidence

`tests/test_uq_pbox_signed_quotient.py`, no roadmap fixture (the oracles
carry no `FX-` name); Python 3.12 with pytest 15 tests in 10.6 s, Python 3.11
with unittest 15 tests in 1.7 s:

- Nonnegative numerator: the bounds equal `quotient_dependency_bounds`
  (finite ends, 9 and 7 cells, 12 thresholds, difference 0 at 24 values) and
  `quotient_dependency_free_bounds` (infinite ends, exponential envelope of 8
  cells over `1 + Exp(1)` of 6 cells, 8 thresholds, difference 0 at 16
  values). At `z = 0` the new upper bound is 0.125 against 0.2917 for the
  infinite-end route; the test asserts that the new bounds equal the bounds of
  `X` at 0 and that the new upper bound is smaller than the old one.
- Independent quotient: `pbox_quotient_infinite` of two normal laws (12 cells)
  over `1 + Exp(1)` (10 cells) lies inside the bounds at nine thresholds (the
  smallest margin is 0, the lower bound is below it by up to 0.1417); at
  `z = 0` it is wider, 0.775 against 0.75. Both bounds are nondecreasing over
  80 thresholds and the lower never exceeds the upper.
- Seeded copulas (independence, comonotone, countermonotone, Gaussian with
  `rho` -0.9, 0 and 0.9, a shuffle of min with 9 pieces; 30000 pairs each,
  `X` normal(0.4, 1), `Y = 1 + Exp(1)`, 120 cells, ten thresholds): all 70
  empirical values lie inside the bounds with 4.5 binomial standard errors of
  slack; the largest excess over a bound is 0.04 standard errors. The
  simulation is a check, not an expected value, and none of these copulas is
  asserted to come close to a bound (at `z = 0.6` the bounds are 0.575 to 1
  and the sampled values of a scratch run with seed 7 were 0.67 to 1).
- Sharpness: eight seeded sets of six atoms and eight thresholds (64 pairs of
  bounds) equal the minimum and the maximum over all 720 permutations to
  1.7e-16; 72 constructed couplings for 12 and 9, 7 and 7, 10 and 4, 5 and 8
  atoms with nine thresholds have the bound as probability (largest difference
  1.1e-16) and the stated marginals; for 60 atoms of the normal and
  `1 + Exp(1)` laws at six thresholds the p-box bounds enclose the attained
  values with largest difference 0.0167 against `2 / n = 0.0333`.
- Degenerate marginals: point masses at five pairs (3, 2), (-3, 2), (0, 5),
  (-1, 0.5), (2.5, 0.5) give the indicator of `x0 / y0 <= z` exactly at eight
  thresholds each including `z = x0 / y0`; a point-mass numerator over a
  six-atom divisor gives lower and upper bound equal to the exact law.
- Refusals: a first left end of 0 or -0.5, the exponential box (first left end
  0), a divisor cell at `+inf`, a NaN or infinite threshold, `z = 0`, an unknown
  bound name, a nonpositive atom and an empty atom list.
