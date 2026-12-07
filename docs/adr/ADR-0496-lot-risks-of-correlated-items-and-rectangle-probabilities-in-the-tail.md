# ADR-0496: Lot risks of correlated items and rectangle probabilities far in the tail

- Status: Accepted
- Date: 2026-12-07

## Context

ADR-0489 computed a small risk of a lot of correlated items without a
subtraction and recorded that such a block had no independent reference:
its tests compared independent items. References were built for it here.
For two items whose true values are coupled only nominally (a correlation
of `1e-12`, which keeps them in one block) the risks follow from the
single-item probabilities, taken from one-dimensional integrals at 30
digits. For two items with correlated true values and independent errors
the readings are independent given the true values, so both risks are
integrals over the true values alone, of positive terms with the tails
from `erfc`; they were evaluated in double precision by composite
Gauss-Legendre rules of 10 and of 16 nodes per panel, which agree to
`3e-15` relative or better on every case, and at zero correlation the same
code reproduces the product form to `4e-15`. The cases have unit process
standard deviations, an error standard deviation `u` and the limits
`|q| <= L`, `|y| <= L`: 23 weakly coupled pairs and 31 pairs from the
second construction (two of them weakly coupled, the others with
correlations of `0.3`, `0.5`, `0.9`, `0.99` and `-0.7`), with risks from
`1e-2` down to `1e-23`.

The rectangle probability `normal_box_probability`, on which the lot risks
rest, was then examined on its own against one-dimensional integrals of
positive terms at 20 and 30 digits. Severity follows ADR-0481: P1 is a
wrong result reported as valid, P2 a loss of accuracy or a restriction that
is reported.

1. **The producer's risk of a block was lost in the far tail (P1).** The
   risk is a sum over the items of the probability that the reading of
   item `i` leaves the acceptance interval while the true values conform.
   Each term integrated the true value of the item before its reading. The
   window of the true value is 7.5 standard deviations of its own law; the
   mass that goes with a reading beyond the limit lies outside it when the
   limit is far out. For `u = 0.1`, `L = 8` (weakly coupled) the producer's
   risk `1.469e-15` was returned as `6.02e-21` with an error estimate of
   `2.4e-27`; for `u = 0.2`, `L = 10` the risk `1.923e-22` was returned as
   `6.5e-50`. A block of three items gave `3.35e-22` for `2.204e-15`.
2. **A correlated block with limits beyond 7.5 process standard deviations
   lost part of both risks (P1).** The term of item `i` integrated the
   items before it first, each over a window of 7.5 standard deviations.
   Given that item `i` is in its tail a correlated item has its mass
   beyond that window. With a correlation of `0.5`, `u = 0.2`, `L = 10`
   the producer's risk `1.923e-22` was returned as `4.49e-24` and the
   consumer's risk was `1.1e-3` low; with `0.9`, `u = 0.3`, `L = 9` the
   risks were `46 %` and `75 %` low; with `-0.7`, `u = 0.5`, `L = 9` they
   were `2.8 %` and `17 %` low. The error estimates were between `1e-22`
   and `1e-27`.
3. **A risk between `1e-8` and `1e-4` of its minuend was a difference of
   rectangle probabilities (P2).** The sum without a subtraction was used
   below `1e-8` of the minuend only. Above it the difference carries the
   absolute error of the rectangle rule, about `1.3e-13`: with `u = 0.3`,
   `L = 6` the producer's risk `1.550e-8` was `4.2e-6` off in relative
   terms, with a correlation of `0.5`, `u = 0.03`, `L = 5` both risks were
   `5e-5` off, and with `0.3`, `u = 0.2`, `L = 7` the producer's risk
   `9.75e-12` was `2.9e-4` off.
4. **The stated error was below the true error (P2).** The error of a
   rectangle probability is the difference of two rules with the same
   windows, so it does not see the mass outside them, `6.4e-14` per outer
   level. An ordinary pair (`u = 0.3`, `L = 3`) had an error of `9.7e-14`
   with a stated error of `2.1e-15`. The stated error covered the true
   error in 8 of the 23 weakly coupled pairs and in 6 of the 31 pairs of
   the second construction.
5. **A block of three or more items returned a difference smaller than
   its own stated error (P2).** The joint vector of three items has six
   coordinates and the nested rule 13 nodes per level at the default size.
   For `u = 0.3`, `L = 3` (weakly coupled) the producer's risk `5.99e-3`
   was returned as the difference `3.56e-4` with an error estimate of
   `5.3e-2`. For three items with guard bands and a shared calibration
   error (process correlation `0.5`, error standard deviation `0.25`, error
   correlation `0.36`) the consumer's risk `3.688e-4` was returned as
   `2.780e-4` with an error estimate of `7.4e-3`. The estimate covered the
   error and the guide stated the limit, so the result was declared, not
   hidden; the value was still of no use.
6. **`normal_box_probability` returned zero for a region beyond 7.5
   standard deviations (P1).** Each outer level was cut at 7.5 standard
   deviations, so an interval beyond that had an empty window.
   `P(X_1 >= 8)` of a pair with a correlation of `0.5`, the second
   coordinate without a limit, was `0.0` with an error estimate of `0.0`
   for `6.221e-16`. A quadrant `X_1 >= 8, X_2 >= 5` with a correlation of
   `0.9` was `0.0`, and with the limits exchanged it was `4.14e-16` for
   `6.221e-16`.
7. **A wide interval before a correlated tail coordinate lost mass (P1).**
   The result depended on the order of the coordinates. `|X_1| <= 9,
   X_2 >= 8` with a correlation of `0.5` was `3.7e-5` low; with the limits
   `12` and `11` it was `1.2 %` low, and with a correlation of `0.8` and
   the limits `14` and `13` nothing was left. An equicorrelated triple
   with two coordinates in `[-10, 10]` and one beyond `9` was `3.4e-4`
   low, `77 %` low or zero according to the place of the tail coordinate.
   The error estimate of the first of these cases was `3.0e-31`.
8. **The error estimate of `normal_box_probability` did not contain the
   windows (P2).** A square of half width `9` has probability one to
   sixteen digits; it was returned `6.4e-14` below one with an error
   estimate of `6.7e-16`.

## Decision

1. **The item that leaves is integrated first, its reading before its
   true value for the producer's risk.** The term of item `i` puts the two
   coordinates of that item at the head of the vector, the coordinate with
   the tail limit first. Its window is 7.5 standard deviations beyond the
   limit, and every later coordinate is conditioned on it.
2. **A coordinate without a limit is left out.** Leaving it out is its
   exact integral. A term has one level less for each such coordinate and
   therefore more nodes per level.
3. **Below `1e-4` of the minuend both values are computed and the one with
   the smaller stated error is returned.** The sum of the terms is also
   returned whenever the difference is not above its own stated error. The
   fixed floor of `1e-8` is gone. The choice follows the stated errors
   because neither value is better everywhere: before coordinates without
   a limit were left out, the sum was the worse of the two for a
   correlation of `0.5`, `u = 0.1`, `L = 5` (`2.4e-5` against `3.6e-7`).
4. **The stated error of a lot risk contains the windows.** A difference
   of rectangle probabilities adds `6.4e-14` for each outer level of a
   nested rule that enters it, a term of the sum adds `6.2e-13` of its
   value per outer level (the ratio of the normal tails at
   `sqrt(c^2 + 7.5^2)` and at `c` is at most `exp(-28.1)`). Both are
   allowances derived from the windows, not bounds of the whole error.
5. **A difference that is not above its stated error is not returned.**
   The differences of the whole lot are returned as they are only when
   both are above the stated error of the result. Otherwise each block
   computes the sum of the terms for a risk that is below `1e-4` of its
   minuend or not above its own stated error, and decision 3 chooses. A
   difference above its stated error stays a difference of two rules with
   few nodes per level.
6. **`normal_box_probability` arranges the coordinates.** A coordinate
   without a limit is left out. The coordinates whose interval excludes
   the mean are integrated first, the one whose nearer limit is the most
   standard deviations away first, and the others follow in the given
   order. A level whose conditional interval excludes zero is integrated
   over 7.5 standard deviations beyond the limit nearer to zero. Every
   order gives the same probability; this one is a rule chosen here, not
   a result of the literature, and it is not a proof that no window cuts
   mass.
7. **The mass outside the windows is bounded and added to the error.**
   With `M_i` the normal mass of the conditional interval of level `i`
   outside its window, the omitted probability is at most `B_1` of
   `B_i = M_i + int phi(z_i) B_(i+1) dz_i` over the window, `B_d = 0`,
   because each inner integral is a probability. The bound is computed by
   the rule of the probability itself, with one level less, and added to
   the error of the tensor rule. It is absolute: for a probability far
   below it the error estimate is not a relative accuracy.
8. **The lot keeps its own calls.** The lot risks call the rule directly,
   with the order they set themselves, so their values do not depend on
   the arrangement of the public function.

## Consequences

- Changed values. A lot risk of a block of two items changes wherever it
  is below `1e-4` of its minuend: by the old error in the cases above, and
  in the last digits elsewhere. The risks of ordinary size keep their
  values (differences of at most `1e-13` over the cases run); their stated
  error grows to about `5e-13`.
- Changed values of `normal_box_probability`. A rectangle around the mean
  keeps its value. A rectangle with a coordinate that excludes the mean is
  integrated in another order and may change in the last digits; one
  beyond 7.5 standard deviations changes from zero or from a partial
  value to its probability. `error_estimate` grows by the bound of the
  omitted mass, at most `6.4e-14` per outer level; `evaluations` falls
  when a coordinate has no limit; `dimension` stays that of the vector.
- Cost. A pair whose risk lies between `1e-8` and `1e-4` of its minuend
  computes both values and takes about three times as long (`3.6 s` to
  `9.4 s` for a correlation of `0.5`, `u = 0.3`, `L = 5`). A pair in the
  far tail takes less (`15.6 s` to `9.4 s` for `0.5`, `u = 0.2`, `L = 10`)
  because the terms have fewer levels. The 23 weakly coupled pairs took
  `134 s` against `137 s`.
- Changed values and cost for three or more items in one block. A risk
  that was not above its stated error changes to the sum of the terms:
  `5.9966e-3` for `5.9910e-3` and `3.6887e-4` for `3.6881e-4` in the two
  cases above. Such a call computes up to two terms per item besides the
  three rectangle probabilities; the case with guard bands took `22 s`
  against `2.8 s`.
- Restriction, declared. A block of three or more items is still limited
  by the nodes per level. A difference above its stated error is returned
  with the error of the rule (`u = 0.5`, `L = 3`: the producer's risk
  `1.6130e-2` as `1.5922e-2`, error estimate `6.3e-3`). A sum of terms
  was within `0.1 %` for the risks of ordinary size that were run and
  within `0.43 %` for a block of three items in the far tail
  (`2.2133e-15` for `2.204e-15`, error estimate `1.35e-16`). The error
  estimate compares two rules of few nodes; it covered the error in every
  case run and overstated it by a factor of ten to forty.
- Restriction, declared. The error estimate of `normal_box_probability`
  is an absolute bound of the omitted mass plus the difference of two
  rules. For a quadrant beyond eight standard deviations with a negative
  correlation the value `1.82e-59` carries an error estimate of
  `2.8e-28`: the value agrees with the reference to `1e-10`, but the
  estimate does not say so.
- Not verified. The order of the coordinates is a rule for rectangles
  with one tail direction. A rectangle whose coordinates all contain the
  mean keeps the given order, and a wide interval in it that precedes a
  strongly correlated narrow one has no reference here; the bound of the
  omitted mass states what such a case can lose, `6.4e-14` per outer
  level. The lattice rule is unchanged and has no tail references. The
  allowances of the lot errors were checked on the 54 pairs only.

## Verification

"Before" is the code preceding this record; the scripts and the test files
were run against both trees. Failed counts include failed subtests.

| Check | Before | After |
|---|---|---|
| 23 weakly coupled pairs, largest relative error of the consumer's and the producer's risk | `5.9e-5` and `1.0` | `5.7e-7` and `5.1e-7` (`u = 0.03`, `L = 3`, the difference) |
| Same pairs: stated error covers the true error | 8 of 23 | 23 of 23 |
| Weakly coupled, `u = 0.1`, `L = 8`: producer `1.469e-15` | `6.02e-21`, error estimate `2.4e-27` | relative error below `1e-12` |
| Weakly coupled, `u = 0.2`, `L = 10`: producer `1.923e-22` | `6.5e-50` | relative error below `1e-12` |
| 31 pairs of the second construction, largest relative error of the consumer's and the producer's risk | `0.46` and `0.98` | `4.6e-9` and `2.3e-9` (two pairs with `L = 4`) |
| Same pairs: stated error covers the true error | 6 of 31 | 31 of 31 |
| Correlation `0.5`, `u = 0.2`, `L = 10`: consumer `1.0178e-23`, producer `1.9229e-22` | `1.0167e-23` and `4.49e-24`, error estimate `1.4e-27` | relative errors `1.0e-13` and `3.0e-14` |
| Correlation `0.9`, `u = 0.3`, `L = 9`: consumer `1.5609e-19`, producer `1.3006e-17` | `8.38e-20` and `3.20e-18` | relative errors `9.0e-14` and `4.6e-14` |
| Correlation `0.3`, `u = 0.2`, `L = 7`: producer `9.7457e-12` | relative error `2.9e-4`, not covered | relative error `5.9e-14` |
| Correlation `0.5`, `u = 0.03`, `L = 5`: consumer `6.4831e-8`, producer `7.8261e-8` | relative errors `5.8e-5` and `4.8e-5` | `1.9e-9` and `1.9e-11` |
| Three items, weakly coupled, `u = 0.1`, `L = 8`: producer `2.204e-15` | `3.35e-22`, error estimate `1.1e-16` | `2.2133e-15`, error estimate `1.35e-16` |
| Three items, weakly coupled, `u = 0.3`, `L = 3`: consumer `1.9385e-3`, producer `5.9910e-3` | `1.9546e-3` and `3.56e-4`, error estimate `5.35e-2` | `1.9404e-3` and `5.9966e-3`, error estimate `7.3e-5` |
| Three items, weakly coupled, `u = 0.5`, `L = 3`: consumer `2.4955e-3`, producer `1.6130e-2` | `2.2879e-3` and `1.5922e-2`, error estimate `1.26e-2` | `2.4956e-3` and `1.5922e-2` (a difference above its stated error), error estimate `6.3e-3` |
| Three items, guard bands, process correlation `0.5`, error correlation `0.36`: consumer `3.6881e-4`, producer `0.216694` (integral over the shared error) | `2.7802e-4` and `0.216603`, error estimate `7.4e-3` | `3.6887e-4` and `0.216603`, error estimate `3.7e-3` |
| The same case with `max_evaluations=4000000` | consumer within `1.7e-9`, producer within `1.7e-9` (absolute) | the same numbers |
| `P(X_1 >= 8)`, correlation `0.5`, second coordinate free: `6.2210e-16` | `0.0`, error estimate `0.0` | `6.220960574e-16`, closed form |
| The same half plane with the coordinates exchanged | `6.2207e-16` (`3.7e-5` low) | the same value as above |
| Quadrant `X_1 >= 8, X_2 >= 5`, correlation `0.9`, both orders | `0.0` and `4.14e-16` | both within `1e-10` of `6.2210e-16` |
| `\|X_1\| <= 9, X_2 >= 8`, correlation `0.5`; limits `12`, `11`; correlation `0.8`, limits `14`, `13` | relative errors `3.7e-5`, `1.2e-2`, `1.0` with the wide interval first; `0.0` for the first case with the tail coordinate first | below `1e-10` in both orders |
| Equicorrelated triple, two coordinates in `[-10, 10]`, one beyond `9`, the tail coordinate last, second, first | relative errors `3.4e-4`, `0.77`, `1.0` | below `1e-9` in the three places |
| Square of half width `9`, correlation `0.5`: value below one by `6.4e-14` | error estimate `6.7e-16` | error estimate `6.4e-14` |
| Ordinary rectangle `[-1, 2] x [-2, 0.5]`, correlation `0.5` | `0.5308056317141326`, error estimate `1.1e-16` | the same numbers |
| `tests/test_assurance_box_tails.py` (11 tests, 24 subtests) | 25 failed, 9 passed | all passed |
| `tests/test_assurance_global_risks.py`, the tests added by this record | 20 failed (five runs, each before its repair) | passed |

The five runs of the last row are those of the producer's risk in the far
tail (6 failed), of the window in the stated error (5), of the error of a
term in a tail (4), of the correlated pairs beyond 7.5 standard deviations
(2) and of the differences below their stated error (3).

## References

- [EQ-MEAS-CONF-040] for the rectangle probability by separation of
  variables, its windows, the arrangement of the coordinates and the bound
  of the omitted mass; [EQ-MEAS-CONF-041] for the lot risks, the sum
  without a subtraction and the choice between the two values.
- [EQ-MEAS-CONF-014] and [EQ-MEAS-CONF-002] for the pair and single-item
  risks behind the references of the weakly coupled pairs.
- [REF-JCGM-106-2012, Sections 9.5.2 to 9.5.4] for the global risks.
- ADR-0489 for the sum without a subtraction and for the open item that
  this record closes; ADR-0495 for the regions that are not rectangles;
  ADR-0481 for the severity scale.
