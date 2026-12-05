# ADR-0276: Global risks and guard bands of ellipsoidal regions and lot risks with non-normal errors

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.regions.ellipsoid` (ADR-0263) gives the probability that a normal
true value in three or more components lies in an ellipsoid and the specific
risks of one reading, and states that the global risks of an ellipsoidal
acceptance region are not provided: the joint probability of acceptance and
conformance is a `k`-dimensional integral. A guard band for such a region,
the scaling that meets a target global consumer's risk, was therefore also
missing. Separately, `engineering.risk.lot.correlated` (ADR-0235) gives the risks of a
lot of items with normal errors, and `engineering.risk.conformity.nonnormal` (ADR-0214)
gives the risks of one item with a Student-t, rectangular or mixture error,
but no routine gave the risks of a lot when the error is not normal.

## Decision

1. **New module `engineering.risk.regions.ellipsoid_global` (layer 6)**, standard
   library only:
   - `ellipsoid_global_risks` and `EllipsoidGlobalRisks`: `P(accept)` and
     `P(conform)` by the ellipsoid probability of [EQ-MEAS-CONF-060] and
     `P(accept and conform) = int_A f_y(y) P(q in T | y) dy` by a polar
     cubature over the acceptance ellipsoid (Gauss-Legendre in the radius,
     Gauss rules in the cosines of the colatitudes for their weights, the
     equally spaced rule in the last angle), with the conformance
     probability at every node from the mixture of [EQ-MEAS-CONF-060] whose
     eigen-decomposition and chi-square values are shared by all nodes
     [EQ-MEAS-CONF-070];
   - `ellipsoid_guard_band`, `EllipsoidGuardBand` and `scale_ellipsoid`: the
     factor `g` on the semi-axes of the acceptance ellipsoid at which the
     global consumer's risk equals a target, a root of a strictly increasing
     function found by bracketing and Brent's method [EQ-MEAS-CONF-071].
2. **New module `engineering.risk.lot.nonnormal` (layer 6)**:
   `lot_risks_nonnormal` and `NonNormalLotRisks`, the probability that a lot
   of `k` items with an exchangeable normal process (common correlation
   `rho` in `[0, 1)`) and independent non-normal reading errors is accepted
   [EQ-MEAS-CONF-072], and the consumer's and producer's lot risks
   [EQ-MEAS-CONF-073]. Given the common factor the items are independent, so
   each probability is an integral over the common factor of the `k`-th
   power of a one-dimensional integral over the true value of an item; the
   inner integral is evaluated once on a fixed grid for all values of the
   factor.
3. **The cubature error is reported, not bounded.** The result of
   `ellipsoid_global_risks` carries `cubature_check` (the cubature of the
   density alone against the exact `P(accept)`, which sees only the smooth
   part of the integrand and can be far below the true error) and, on
   request, `error_estimate` (the difference to a rule with three quarters of
   the nodes per axis). A measurement error that is narrow against the region
   makes the conformance probability change sharply across the boundary of
   the tolerance region and needs higher orders; the docstring says so.
4. **The reduction of the lot to a common factor is a model choice.** It is
   exact for an exchangeable process correlation and independent errors; a
   lot with other correlation structures or correlated errors keeps using
   `engineering.risk.lot_global_risks` for a normal error.

## Consequences

- The default orders of the cubature (16 radial nodes and 10 colatitude
  nodes) resolve the polar integral to about 1e-10 when the measurement error
  is not small against the region and cost a few seconds at `k = 3`; the cost
  grows as the colatitude order to the power `k - 2` and with the number of
  mixture terms, which is proportional to the squared size of the tolerance
  ellipsoid in units of the smallest posterior spread. At `k` above 5 the rule
  is slow and not recommended.
- The guard band needs one evaluation of the global risks per iteration,
  about a dozen.
- For a correlated lot of three items the lattice rule of
  `engineering.risk.lot_global_risks` differs from the new reduction (and from an
  independent assembly with adaptive integration and a simulation) by 8.3e-5
  in a consumer's risk of 0.0003, within the 5.6e-3 error estimate that it
  reports; the new routine is the more accurate one for that model with a
  normal error as well. The existing module is not changed here.
- Not started: global risks for polyhedral regions in three or more
  components, a retest value or stopping rule for a shaped region, lot risks
  with correlated non-normal errors or with acceptance regions that are not
  boxes, and stopping rules for lots.

## Verification evidence

`tests/test_risk_conformity_ellipsoid_global.py` (14 tests, about 12 s):

- FX-14-GLOBAL-RISK at `k = 1` (process N(10, 1), tolerance [8, 12], `u =
  0.25`): consumer 0.008006084834 and producer 0.01485088421 without a guard
  band, conditional 0.008448312275, and 0.0001946147747 and 0.1003044463 with
  acceptance [8.5, 11.5], each within half a unit of the last stored digit;
  three scalar problems against `engineering.risk.global_conformity_risks` within 4.3e-16
  (limit 1e-10); the guard factor of the stored risk 0.0001946147747 is
  0.7500000000003 in 12 evaluations, equal to Brent's method on the scalar
  risks within 1e-9, and falls from 0.9344 to 0.8370 to 0.7513 to 0.6902 as
  the target falls from 0.004 to 0.00005.
- Two components against `engineering.risk.region_global_risks` for tilted ellipses:
  consumer 0.0063506150863 within 1.6e-14.
- Concentric spheres with isotropic laws against a one-dimensional integral of
  a noncentral chi-square law: `k = 3` (radii 2.0 and 1.7, 1.5 and 1.9) and
  `k = 4` (2.2 and 1.8) within 2.8e-14; the error of the consumer's risk at
  `k = 3` falls from 1.3e-7 to 2.4e-11 to 7.4e-15 for the orders (6, 4), (9,
  6) and (14, 10), with the estimates 2.8e-6, 9.4e-10 and 3.0e-14.
- The unit-sphere rule at `k = 2` to `6`: area and moments of degree 2 and 4
  within 1.3e-15 relative; the shared-series kernel equals
  `engineering.risk.ellipsoid_probability` at six readings within 5.6e-16.
- Tilted ellipsoids at `k = 3` (consumer 0.04385752494, producer
  0.24009075672, `P(accept)` 0.46399417478, `P(conform)` 0.66022740656): the
  coarse rule differs by 2.4e-7, 40,000 seeded items give z of 0.09, 1.47,
  0.17, -0.18 and 1.43 for the five probabilities; the consumer's risk rises
  from 0.00171 to 0.21203 and the producer's falls from 0.56764 to 0.02364
  for the factors 0.5, 0.7, 0.9, 1.0, 1.2 and 1.6; for a region five times
  larger they tend to `1 - P(conform)` and 0 within 6.0e-7.
- Guard band at `k = 3`, target 0.02: scale 0.84207 in 12 evaluations, the
  finer rule gives 0.01999998566, 40,000 seeded items give 0.01955 (z of
  -0.65), the producer's risk rises from 0.24009 to 0.34849; a target of
  0.0456 (above `1 - P(conform)`) and targets that are not positive are
  refused.

`tests/test_risk_conformity_lot_nonnormal.py` (13 tests, about 10 s):

- FX-14-GLOBAL-RISK for one item and a normal error: the five stored values
  above within half a unit of the last digit.
- One item for a Student-t law (5 and 3.2 degrees of freedom) and a
  rectangular law at `rho` 0, 0.35 and 0.8 against
  `engineering.risk.global_risks_nonnormal` within 1.1e-15 (limit 1e-10); independent
  items against the powers of the single-item results at `k = 2` and 4 within
  1.9e-15; a rectangular error against a closed form (derived in the test)
  for `k` 1 to 4 and `rho` 0 to 0.85 within 3.3e-15.
- A normal error against `engineering.risk.lot_global_risks` at `k = 3` and 5 within
  9.4e-16, against `engineering.risk.pair_global_risks` at `k = 2`, `rho = 0.5` within
  5.6e-16 and, for three correlated items, against an assembly with adaptive
  integration within 7.8e-16 (consumer's risk 0.00030339214; the lattice rule
  gives 0.00022071 with its own estimate 0.0056).
- The normal limit of the Student-t error for `k = 3`, `rho = 0.5`, `u =
  0.25`: the consumer's risk differs from the normal one by 1.1985e-5,
  1.1958e-6, 1.1955e-7 and 1.1954e-8 at 100, 1,000, 10,000 and 100,000
  degrees of freedom (ratios 10.02, 10.003 and 10.0003) and by 1.2e-11 at
  `10^8`.
- 40,000 seeded lots: Student-t (4 degrees of freedom, `k = 3`, `rho = 0.4`)
  within 2.3 standard errors for the five probabilities, rectangular (`k =
  4`) within 1.8; larger lots are accepted less often (0.8372, 0.7035,
  0.5013 and 0.2612 for 1, 2, 4 and 8 items).
