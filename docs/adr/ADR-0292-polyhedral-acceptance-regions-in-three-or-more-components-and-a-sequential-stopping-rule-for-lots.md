# ADR-0292: Polyhedral acceptance regions in three or more components and a sequential stopping rule for lots

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.lot.correlated` gives rectangle probabilities and lot risks for boxes,
`engineering.risk.regions.bivariate` handles convex polygons and ellipses in the plane,
and `engineering.risk.regions.ellipsoid_global` handles ellipsoids in any dimension. A
tolerance or acceptance region bounded by oblique planes in three or more
components (a specification on a sum or a difference of components, a
tetrahedral or prismatic region) had no routine, and polyhedral regions in
three or more components were listed as not started.

For a lot of items measured one at a time, `measurement.design.sequential.wald` stops a
simple-against-simple test and `engineering.risk.conformity.stopping` stops a cost-based
decision on a single item. A rule that stops when the posterior probability
that the lot conforms crosses a bound, with a measurement that flags items
with error, and that gives the operating characteristic, the expected sample
size and the global risks, was listed as not started.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The beta-binomial law, the
Beta-Bernoulli predictive probability, the trivariate orthant formula and the
Korobov lattice rule are classical and were not read for this work.

## Decision

1. **New module `engineering.risk.regions.polyhedron` (layer 6)**, standard library
   only, using `engineering.risk.regions.ellipsoid` for the posterior and
   `engineering.risk.lot.correlated` for the lattice generators. It changes no existing
   module; the public names are exported from `uncertis.engineering.risk`:
   - `Polyhedron`: a set of inequalities `a_i' x <= b_i`, with `box` and
     `scaled` (a guard band about a point) [EQ-MEAS-CONF-080];
   - `polyhedron_probability` and `PolyhedronProbability`: `P(X in P)` for a
     normal vector, by writing `X = m + C z`, grouping each inequality by the
     last component it involves (so that it bounds `z_l` given the earlier
     components), drawing each level from the standard normal law truncated to
     its interval and integrating the product of the interval masses over the
     first `k - 1` levels on a shifted Korobov lattice, the last level exact
     [EQ-MEAS-CONF-080];
   - `polyhedron_specific_risk` and `PolyhedronSpecificRisk` for a reading
     [EQ-MEAS-CONF-081];
   - `polyhedron_global_risks` and `PolyhedronGlobalRisks`: the risks from
     `P(accept)`, `P(conform)` and the probability of a polyhedron of the
     `2k` vector of reading and true value [EQ-MEAS-CONF-082].
2. **New module `engineering.risk.lot.sequential` (layer 6)**, standard library
   only, independent of the first:
   - `LotInspectionModel`: a lot of `N` items with a beta prior on the
     nonconforming fraction, conformity meaning at most `c` nonconforming
     items, and a flag with detection probability `s` and false alarm
     probability `f < s` [EQ-MEAS-CONF-083];
   - `lot_conformance_probability`: the posterior probability that the lot
     conforms after `n` items with `j` flags [EQ-MEAS-CONF-083];
   - `LotStoppingPlan`, `lot_stopping_table`, `lot_stopping_analysis`,
     `LotStoppingTable` and `LotStoppingOutcome`: accept at an upper bound of
     that probability, reject at a lower bound, a forced decision at the
     largest sample, the probabilities of acceptance and rejection, the
     expected sample size and the exact consumer's and producer's risks by a
     forward recursion; `lot_stopping_operating_characteristic` at a fixed
     nonconforming fraction [EQ-MEAS-CONF-084].
3. **The polyhedron is integrated by a lattice rule, not by a tensor rule.**
   For oblique faces the integrand has kinks along the boundary of the
   projection of the polyhedron, where a tensor Gauss rule converges slowly,
   and for six levels (a reading and a true value in three components) the
   tensor rule of `engineering.risk.normal_box_probability` reports its own error as
   about 1e-2. A shifted lattice has no such limit. Its accuracy is limited
   (about 1e-5 to 1e-6 for the probability in three components and 1e-4 for
   the joint probability in six levels with 4093 points, about ten times less
   with 16381) and the standard error of the shifted copies is reported with
   the result; it is not a bound and for a small number of copies it can
   understate the error.
4. **A box and a polygon are special cases.** For a box every inequality ends
   at its own level and the integrand is that of `engineering.risk.normal_box_probability`;
   for two components the result is checked against `engineering.risk.region_global_risks`.
5. **The stopping rule is a Markov chain on `(n, j)`.** The posterior
   probability depends on `(n, j)` only, so the action does too, and the
   probabilities of the stopping states, the expected sample size and the
   risks follow from one recursion on the joint weights of the number of
   nonconforming items among those read and the number of flags, with the
   columns of stopped states removed. With no early bound the rule is the
   fixed-sample rule of `n_max` items.
6. **The conformity of the lot includes the unread items.** The probability
   that the lot conforms uses the beta-binomial law of the unread items given
   the number of nonconforming items among those read, so a finite lot is
   treated exactly and not as an infinite stream.

## Consequences

- The global risks of a polyhedron in three components cost about 1.4 s with
  4093 points and 8 copies (5 s with 16381); the stopping analysis costs
  `O(n_max^3)` and a few milliseconds for 25 items.
- The lattice result is a statistical estimate in the sense that its error
  estimate is not a bound; consumer's and producer's risks of the order of
  1e-4 or less are not resolved by the default rule, and a reading error that
  is narrow against the region needs more points than the default.
- Only linear inequalities are covered; non-convex regions, regions that are
  unions of polyhedra and more than 9 components in the global risks (19
  levels have a stored generator) are not.
- The stopping rule takes the detection and false alarm probabilities as given
  and treats them as the same for every item and independent of the
  nonconforming fraction; they are not computed from a continuous reading.
  The bounds are fixed numbers, not optimised for a cost, and the rule has no
  correlated items, no unequal item costs and no sampling without replacement
  from a lot of known composition other than through the exchangeable prior.
- Not covered: a retest value or a cost-based stopping rule for a shaped or
  polyhedral region, a stopping rule for a continuous reading of the lot items
  with a non-normal error, and the guard band of a polyhedron that meets a
  target risk (the scaling is provided, the root search is not).

## Verification evidence

`tests/test_risk_conformity_polyhedron.py` (FX-14-GLOBAL-RISK):

- FX-14-GLOBAL-RISK at one component (process N(10, 1), tolerance [8, 12],
  `u = 0.25`), lattice 16381 points with 4 copies: acceptance [8, 12] consumer
  0.008006084834 (difference -1.4e-10), producer 0.01485088421 (-1.3e-10),
  conditional 0.008448312275 (-1.4e-10); acceptance [8.5, 11.5] consumer
  0.0001946147747 (-2.9e-12) and producer 0.1003044463 (-2.8e-11, within half a
  unit of the last stored digit).
- Two components, two quadrilaterals, against `engineering.risk.region_global_risks`:
  `P(accept)` -5.0e-10, `P(conform)` 4.1e-9, consumer's risk 1.9e-6, producer's
  risk 1.9e-6, joint probability -1.9e-6 (standard error 7.6e-5).
- Boxes: three components against the tensor rule of
  `engineering.risk.normal_box_probability`, four components with open ends, and the
  six-vector joint probability against the lattice rule of the same function
  (0.69666 in both with standard error 2.9e-6; it is the same lattice, so this
  checks the assembly of the six-vector and not the rule; the tensor rule of
  that function gives 0.69761 and reports its own error as 1.1e-2).
- Orthant of a trivariate normal law: 4.5e-7 against the formula
  `1/8 + sum asin(rho_ij) / (4 pi)` (standard error 7.9e-7). Oblique cube under
  an isotropic law: 2.5e-6 against the exact product of three intervals
  (standard error 1.3e-5). Half space 0.5 to 8.3e-6 and a slab with repeated
  faces, an empty polyhedron 0.
- Oblique cubes in the acceptance and tolerance regions with isotropic laws
  against the product of the scalar risks of `engineering.risk.global_conformity_risks`
  of the rotated coordinates; a polyhedron of six oblique faces at `k = 3`
  against 20,000 seeded items: acceptance 0.51527 (simulation 0.51585),
  conformance 0.65320 (0.65360), consumer's risk 0.03180 (0.03275, standard
  error 0.00126), producer's risk 0.16972 (0.17050), all within 0.8 standard
  errors; the consumer's risk falls and the producer's risk rises when the
  acceptance region is shrunk.
- Specific risk: equal to `engineering.risk.region_specific_risk` for a quadrilateral
  (below 1e-7), exact for an oblique cube with a flat prior, within four
  standard errors of 20,000 seeded posterior draws with a prior in three
  components.

`tests/test_risk_conformity_lot_sequential.py` (no roadmap fixture):

- The posterior probability that the lot conforms equals the exact enumeration
  of all 256 status vectors of a lot of 8 (`a = 2`, `b = 5`, `c = 2`,
  `s = 3/4`, `f = 1/8`, rational arithmetic) for all 28 states of 0 to 6 items
  (largest difference 3.9e-15); the prior probability equals the beta-binomial
  distribution function; the perfect-flag case equals its enumeration.
- Bounds 0.9 and 0.15 with `n_max = 6` against the sum over every path of
  flags: acceptance 0.72117365387095, rejection 0.27882634612905, expected
  items 5.665656812263, consumer's risk 0.18701239962837, producer's risk
  0.06024434016301 (largest difference 5.3e-16), early decision with
  probability 0.2591.
- No early bound equals the fixed-sample rule for the cutoffs 0.3, 0.5 and 0.8
  against its closed form (expected items 6); bounds outside every posterior
  value give the same results as the fixed rule, bit for bit, also for the
  operating characteristic.
- The operating characteristic at four fractions equals the sum over paths;
  its prior average (a lot of 30, beta 1.5 and 9, bounds 0.95 and 0.05)
  equals the acceptance probability to 1e-8 and the expected sample size to
  1e-7; 20,000 seeded lots of 30 with `c = 3`, beta 1 and 9, `s = 0.9`,
  `f = 0.05` agree within four standard errors for the acceptance
  probability, both risks and the expected sample size, and at the fixed
  fraction 0.12.
- A lot of 40 with `c = 4`, beta 1 and 9, bounds 0.95 and 0.05 and
  `n_max = 25`: expected sample size 21.04 against 25 for the fixed rule,
  consumer's risk 0.11598 against 0.11532, producer's risk 0.03851 against
  0.03870.
