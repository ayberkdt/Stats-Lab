# ADR-0188: Vector simulation-based calibration and prior power scaling

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`measurement.inference.profile_likelihood_sbc` (ADR-0172) provides simulation-based calibration
for a scalar parameter: the rank of a prior draw among posterior draws, a
chi-square test of the binned ranks and two standardized moments. Work package
11 of the measurement roadmap still lacked the check for a vector parameter,
where per-component ranks see only the marginals of the posterior, and any
way to say how strongly a posterior depends on its prior.

## Decision

1. **`measurement.inference.profile_likelihood_sbc.sbc_from_ranks`** is the rank summary of the
   scalar function, extracted unchanged so that every rank sequence is tested
   the same way [EQ-MEAS-FUS-017].
2. **New module `measurement.inference.sbc_vector` (layer 5)**, standard library
   only:
   - `vector_sbc` ranks every component and, optionally, a scalar test
     quantity `q(theta, data)` (for example the joint log density) among the
     same quantity at the posterior draws; the family of `d` or `d + 1`
     uniformity tests is corrected by Bonferroni and the result carries the
     family size, the unadjusted and adjusted p-values and the flagged tests;
   - `conjugate_mvn_sbc` applies it to the conjugate multivariate normal
     model with an exact posterior and three deliberate faults (a scale on the
     standard deviations, a mean shift in posterior standard deviations,
     removal of the posterior correlation) [EQ-MEAS-FUS-018];
   - `power_scaled_normal_posterior` gives the posterior of
     `p(theta)^a p(y | theta)` for a normal prior and normal readings with its
     derivatives in `a`; `power_scaling_importance` estimates the same
     derivatives and the moments at another power from draws of the `a = 1`
     posterior, with Monte Carlo standard errors [EQ-MEAS-FUS-019].
3. **The power-scaling identity is derived here.** No power-scaling diagnostic
   source is named in the reference ledger of the roadmap or was read, so the
   registry says "derived here" and cites only the conjugate update.
4. **Marginal ranks are not enough.** The documentation states that a
   posterior with the right marginals and the wrong correlation passes every
   component test and is caught only by a joint test quantity.

## Consequences

- SBC for non-conjugate samplers is supported through the generic
  `vector_sbc` callables, but autocorrelated draws must be thinned by the
  caller; no thinning or effective-sample-size correction is applied.
- Bonferroni is conservative; a less conservative correction would need the
  dependence between the tests, which is not modelled.
- Power scaling is provided for a scalar normal prior only, not for the
  likelihood, a vector parameter or a non-normal prior (the importance
  estimator accepts any log prior, but no closed form exists to check it).

## Verification evidence

`tests/test_measurement_inference_vector.py`. The roadmap fixture file has no
entry for these checks, so the expectations are analytic identities or seeded
runs compared with them:

- exact multivariate posterior (`m0 = 0`, `T0 = [[4, 3.6, 0], [3.6, 4, 0],
  [0, 0, 1]]`, `S = 4 I`, `n = 1`, 1000 replications, 31 draws, 16 bins, seed
  20261202): chi-square 9.5, 17.3, 10.0 and 15.5 for the joint log density,
  not flagged; standard deviations times 0.7 and 1.4 flag all four tests; a
  0.5 posterior-standard-deviation shift flags component 0 (`X^2 = 304.1`)
  and the quantity (`X^2 = 46.0`) only; the correlation removed passes the
  components (`X^2 = 9.5, 13.4, 10.0`) and fails the quantity (`X^2 = 250.3`,
  `p = 1.1e-44`);
- Bonferroni arithmetic `min(1, 4 p)` at relative 1e-12, uniform ranks give
  chi-square 0 and `p = 1`, all ranks in one bin give `L (B - 1)`;
- power scaling hand case (prior `N(0, 1)`, unit noise, one reading 2): mean
  1, standard deviation 0.707107, derivatives -0.5 and -0.176777 at relative
  1e-12; derivatives against central differences of the closed form at 1e-8;
  power 3 gives mean 0.5 and standard deviation 0.5;
- importance estimates from 40000 draws (prior `N(0, 1.5^2)`, `n = 3`, 0.8,
  noise 1): `d mu / d a = -0.0886160 (0.0008315)` against the closed form
  `-0.0899063`, `d sd / d a = -0.0338968 (0.0011595)` against `-0.0347623`,
  the mean at power 0.5 and 2 within 4 standard errors.
