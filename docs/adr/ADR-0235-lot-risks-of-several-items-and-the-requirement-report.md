# ADR-0235: Lot-level conformity risks of several items and the requirement report

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.conformity.two_sided` (ADR-0203) gives the consumer's and producer's
risks of a lot of two items with correlated true values and correlated
measurement errors, by a tensor Gauss-Legendre rule over the readings and
bivariate normal rectangle probabilities. `engineering.risk.conformity.nonnormal`
(ADR-0214) gives the probability that `k` items conform for an exchangeable
posterior correlation, but not the risks of accepting a lot of `k` items by
their readings. Work package 14 of the measurement roadmap also lacked a
record of a conformity decision that carries the specification, the decision
rule, the measured value, the risks and the method names in one stable,
hashable form.

## Decision

1. **New module `engineering.risk.lot.correlated` (layer 6)**, standard library only,
   built on `engineering.risk.conformity.scalar` and `engineering.risk.conformity.nonnormal` (not edited):
   - `normal_box_probability`, `BoxProbability`: the probability that a normal
     vector lies in a rectangle, by separation of variables along the Cholesky
     factor [EQ-MEAS-CONF-040]. The last level is exact. The outer levels use
     a tensor Gauss-Legendre rule on the Gaussian-weighted integrand (up to 64
     nodes per level while the node count stays within 400,000 and at least ten
     nodes per level remain), or, for higher dimension, a Korobov lattice with
     a tent transform and eight fixed shifts on the unit cube after the
     inverse normal transformation. The tensor rule reports the difference to
     a rule of three quarters of the nodes, the lattice rule the standard error
     of its shifted copies; neither is a guaranteed bound.
   - `LotModel`, `lot_global_risks`, `LotGlobalRisks`: `k` items with means,
     standard deviations and correlation matrices of the true values and of
     the errors. The three probabilities `P(accept)`, `P(conform)` and
     `P(accept, conform)` are rectangle probabilities of normal vectors of
     dimension `k_b`, `k_b` and `2 k_b`; items with no process or error
     correlation to the others form independent blocks and the probabilities
     are products over the blocks [EQ-MEAS-CONF-041].
2. **New module `engineering.risk.lot.report` (layer 6)**: `RequirementReport` and
   `requirement_report`, a frozen record of a decision with a fixed text
   rendering and its SHA-256 digest [EQ-MEAS-CONF-042].
3. **Overlap with ADR-0203 is stated, not hidden.** At `k = 2` the lot risks
   equal `pair_global_risks`; the new code removes the restriction to two items
   and to finite acceptance limits and does not replace the pair code.
4. **The lattice generators are a tuning table.** For 4093 and 16381 points the
   generator `a` of `z_j = a^j mod N / N` for each number of levels was chosen
   at development time by minimising a classical worst-case-type criterion
   (not read in this work, written from memory) over all `a` (4093) or 1,500
   seeded candidates (16381). A different generator changes the error of the
   lattice rule, not its expected value, and the reported error estimate
   comes from the copies, not from the criterion.
5. **The report records, it does not compute lot risks by itself.**
   `requirement_report` computes the specific risks of a normal state of
   knowledge (flat prior) and the global risks for a normal process through
   existing functions, and copies the lot risks from a `LotGlobalRisks`.

## Consequences

- Lot risks of any number of items with any correlation structure are
  available. The cost grows with the dimension: at `k = 3` the joint
  probability is a six-dimensional box (tensor rule with 13 nodes per level,
  about 1 s); at `k = 5` it is ten-dimensional and uses the lattice rule, with
  an error of about `1e-4` at the default (`4e-5` with 16381 points, five
  times slower).
- The error of the lattice rule is estimated from eight shifted copies; it is a
  heuristic. For exchangeable positively correlated items the exact
  low-dimensional factor integral of the tests is a better reference.
- The model requires positive definite correlation matrices with entries in
  `(-1, 1)`; the perfectly correlated limit that `PairModel` allows is
  refused.
- A report is a record: it does not check that its numbers were computed from
  its other fields, and two reports with equal fields have equal digests only
  up to the printed form of floats (`repr`).
- Non-normal errors, non-normal processes, acceptance regions that are not
  boxes and stopping rules for lots are not covered.

## Verification evidence

`tests/test_risk_conformity_lot.py` (26 tests, about 20 s). FX-14-GLOBAL-RISK
and FX-14-SPECIFIC-RISK are reproduced; the lot results of `k > 2` have no
stored value and are checked by independent routes.

- `k = 1`, FX-14-GLOBAL-RISK (process `N(10, 1)`, `u = 0.25`, tolerance
  `[8, 12]`): consumer 0.008006084834450 (stored 0.008006084834) and producer
  0.014850884211255 (0.01485088421); acceptance `[8.5, 11.5]`: 0.000194614774699
  (0.0001946147747) and 0.100304446275208 (0.1003044463). With 24 nodes the
  consumer risk of the guard-banded case was off by 5.7e-8 (a narrow error
  distribution against a wide prior); the default of 64 nodes gives the values
  above and the pair agreement below.
- `k = 2` against `pair_global_risks` for three parameter sets (positive,
  negative and zero correlations, unequal standard deviations): consumer and
  producer risks differ by 5.6e-15, 5.1e-15 (set 1), 2.2e-16, 2.2e-16 (set 2)
  and 2.3e-14, 2.3e-14 (set 3); error estimates between 6.7e-16 and 1.8e-15. Swapping
  the two items changes the risks by less than 1e-12.
- Zero correlations, five different items (means 9 to 11, `u` 0.15 to 0.35):
  the lot consumer risk 0.003280630568444 equals the product-based value from
  five `global_conformity_risks` results to 1.1e-16, the producer risk to
  2.2e-16 and the acceptance probability to 3.3e-16; one independent item
  joined to a correlated pair equals the product of the single-item and pair
  results at 1e-10.
- Box probabilities: a diagonal covariance equals the product of normal masses
  at 1e-12; limits at infinity equal bivariate closed forms at 1e-12;
  equicorrelated boxes of dimension 3 (`rho = 0.45`), 4 (`rho = 0.2`) and 5
  (`rho = 0.5`) equal `equicorrelated_all_conform_probability` (the
  one-dimensional integral of ADR-0214) to 2.8e-16, 2.2e-16 and 6.7e-16; the
  lattice rule on a four-dimensional box gives 0.3328125106 against 0.3328125232
  from the tensor rule (difference 1.3e-8, lattice error estimate 3.1e-8).
- `k = 3` and `k = 5`, exchangeable lot (process `N(0, 1)` with correlation
  0.5, error sd 0.4 with correlation 0.3, tolerance and acceptance `[-1.5, 1.5]`
  and `[-1.2, 1.2]`), against a two-factor integral of products of bivariate
  normal rectangles (derived here, 40 by 40 nodes): `k = 3` (tensor rule)
  consumer 0.015296905 against 0.015296902 (difference 2.6e-9), producer
  0.260158025 against 0.260158028 (3.2e-9), error estimate 1.2e-6; `k = 5`
  (lattice rule) consumer 0.015017495 against 0.015019714 (2.2e-6), producer
  0.299562683 against 0.299565014 (2.3e-6), error estimate 1.2e-4.
- Seeded simulation of 80,000 lots (seeds 20261206 and 20261208 for `k = 3` and
  `k = 5`): `k = 3` consumer 0.015338 with standard error 0.00043 against
  0.015297 and producer 0.25801 (0.00155) against 0.26016; `k = 5` consumer
  0.014575 (0.00042) against 0.015017 and producer 0.30096 (0.00162) against
  0.29956; all within four standard errors (the largest deviation is 1.4
  standard errors).
- Requirement report: the global risks of the guard-banded rule are the stored
  FX-14-GLOBAL-RISK values; the conformance probability equals the closed form
  at 1e-15; FX-14-SPECIFIC-RISK (505, `u = 5`, lower limit 500) gives the
  specific consumer's risk 0.1586552539 (stored). The text equals a literal
  template and its digest equals `hashlib.sha256` of the UTF-8 text
  (`76ec717d...3b26a` for the reference report); two builds agree; negative
  zero is written as zero; changing any of the 21 fields changes the text and
  the digest (22 distinct digests); a line break in a text field, a reversed
  limit pair, a guard band that leaves no interval and a probability outside
  `[0, 1]` are refused.
