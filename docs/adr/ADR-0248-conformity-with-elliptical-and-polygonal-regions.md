# ADR-0248: Conformity of a bivariate measurand with elliptical and polygonal regions

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0214 and ADR-0235 gave the specific and global consumer's and producer's
risks of a vector measurand when the tolerance and acceptance regions are
boxes: every component has its own interval, and the joint conformance
probability is a rectangle probability of a normal vector. A tolerance that
is not a box (a positional tolerance that is a circle or an ellipse about a
nominal point, a polygon cut by a bound on a sum or a difference of two
quantities) was left open.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests; the definitions of the specific and
global risks follow JCGM 106 as already cited in the repository.

## Decision

1. **A new module `engineering.risk.regions.bivariate` (same layer as the other risk
   modules)**, standard library only, that imports `engineering.risk.conformity.scalar` for its
   Gauss-Legendre rule and changes no existing module:
   - `ConvexPolygon` (vertices in either orientation, with a `rectangle`
     constructor) and `Ellipse` (centre, semi-axes, angle), each with the
     scaling about a reference point used by the guard band;
   - `region_probability`: the probability that `N(m, S)` lies in a region, a
     one-dimensional integral of the marginal density of the first coordinate
     times a difference of two normal distribution functions, with slabs for a
     polygon and the substitution `x = c_1 + a sin(theta)` for an ellipse
     [EQ-MEAS-CONF-050];
   - `region_specific_risk`: the posterior of the true value given a reading
     (with or without a prior), the conformance probability and the specific
     consumer's and producer's risks [EQ-MEAS-CONF-051];
   - `region_global_risks`: `P(accept)`, `P(conform)` and
     `P(accept and conform)` as an integral over the acceptance region of the
     density of the reading times the specific conformance probability, and the
     two global risks [EQ-MEAS-CONF-052];
   - `guard_banded_region`: the tolerance region shrunk about a reference point
     by the largest factor at which the largest specific consumer's risk on the
     boundary equals a target [EQ-MEAS-CONF-053].
2. **One scale for the guard band.** The shrunk region is similar to the
   tolerance region. It is not the optimal region for a target (that is the
   level set of the conformance probability, which is not a polygon or an
   ellipse), and a rectangle is shrunk by one factor, not by one band per
   component as in the box code.
3. **The panel counts follow the standard deviations and the slopes** and are
   not adaptive on the integrand; `refine` multiplies them and
   `estimate_error=True` repeats the global risks with twice the panels.

## Consequences

- The cost of `region_global_risks` is nested (the reading over the
  acceptance region, the true value over the tolerance region): about 1 to
  3 s for the shapes in the tests, growing with the area of the acceptance
  region measured in standard deviations of the reading and with how small the
  posterior standard deviation is. A very small error covariance against a
  large region needs many panels (capped at 400 per piece and level).
- The guard band assumes that the boundary risk falls with the scale. The ends
  are checked (the risk at the tolerance region and at a region of scale
  `1e-6`), not the whole path; a non-monotone risk would give some solution of
  the equation, not the largest.
- The maximum of the risk over the boundary is the best of 72 samples refined
  by a golden-section search, a numerical maximum and not a bound.
- A polygon must be convex and an ellipse is a filled one; regions with holes,
  non-convex regions and shapes in three or more dimensions are not provided
  (three or more components with box limits are in `engineering.risk.lot.correlated`).
- The measurement errors and the process are normal; non-normal errors with a
  shaped region, lots of items with shaped regions and stopping rules for
  shaped regions are not provided.

## Verification evidence

`tests/test_risk_conformity_regions.py` (FX-14-GLOBAL-RISK and
FX-14-SPECIFIC-RISK for the stored scalar values; all other oracles are
recomputed in the tests):

- Region probability: a centred circle with an isotropic law equals
  `1 - exp(-r^2 / (2 s^2))` to 3.3e-16, 1.1e-16 and 1.5e-15 for
  `(r, s) = (1, 1), (2.5, 0.8), (0.3, 1.7)`; a rectangle equals the box rule
  `engineering.risk.normal_box_probability` to 2.2e-16, 2.2e-16 and 1.1e-16 for three
  covariances; a pentagon and a triangle equal a triangle-fan quadrature to
  3.3e-16 and 7.8e-16 and a tilted ellipse and a circle equal a polar
  quadrature to 3.3e-16 each (values 0.81881, 0.65320, 0.82320, 0.75817);
  doubling the panels or raising the order to 20 moves the value by at most
  1.2e-16 for correlations 0.99 and 0.875; a rotation of region, mean and
  covariance keeps the value to 1e-12 (asserted); a huge rectangle gives one
  and a distant one zero; 200,000 seeded draws agree within four standard
  errors.
- Specific risks: the posterior mean and covariance equal the conditional law
  `mu + Sigma_q (Sigma_q + Sigma_e)^-1 (y - mu)` to 1e-13 (asserted); the
  conformance probability equals a radial integral of the whitened region
  about the posterior mean to 1e-12 for a pentagon, a tilted ellipse and a
  rectangle; FX-14-SPECIFIC-RISK: the nonconformity of `N(505, 5^2)` below 500
  from a rectangle open in the second coordinate is 0.15865525393 against the
  stored 0.1586552539 (within the half unit 5e-11); a flat prior gives
  `N(y, Sigma_e)` exactly.
- Global risks: for two rectangles the consumer's risk 0.0056961656486,
  the producer's risk 0.1075822281666, `P(accept)`, `P(conform)` and
  `P(accept and conform)` equal `engineering.risk.lot_global_risks` at `k = 2` within
  1.7e-14, 1.7e-14, 1.1e-16, 2.2e-16 and 1.7e-14; FX-14-GLOBAL-RISK for two
  independent copies of the stored problem (tolerance and acceptance
  `[8, 12]^2`): consumer's risk 0.01510991424 against `a^2 - b^2` from the
  stored scalar values 0.0151099142392 (difference 8.3e-13) and producer's
  risk 0.02812978136 against `c^2 - b^2` (difference 2.4e-12), with a
  propagated tolerance of 2.1e-11; against a nested fan and polar quadrature
  the accepted-and-conforming probability of a pentagon with an ellipse
  (0.8414996) differs by 1.5e-11 and of a circle with a triangle (0.6986442)
  by 8.7e-11 (asserted 3e-10); with the acceptance region holding the plane the
  accepted-and-conforming probability equals `P(conform)` to 3.3e-16 and the
  producer's risk is 3.3e-16; the estimate of the error from twice the panels
  is 5.6e-17 and the order 16 value differs by 4.4e-16; 100,000 seeded items
  give consumer's risk 0.03709 (model 0.037088), producer's risk 0.06497
  (0.063509, 1.9 standard errors) and accepted-and-conforming 0.84764
  (0.848771, -1.0 standard errors).
- Guard band: for a tilted ellipse and a target of 0.02 the scale is
  0.755534 and the boundary risk 0.0199999999983; for a pentagon and 0.01 the
  scale is 0.696489 and the risk 0.0099999999967; the independent radial rule
  on 90 boundary points gives a largest value of 0.019985 and 0.0099999999967
  (no point above the target), and at the reported worst point the two rules
  agree to 1e-14; a region larger by 0.001 in scale has the boundary risk
  0.020294; the scale of the pentagon falls from 0.786153 to 0.662740 as the
  target falls from 0.05 to 0.005; a target of 0.95 returns the tolerance
  region (scale 1, not binding); a target that no shrunk region can meet raises.
