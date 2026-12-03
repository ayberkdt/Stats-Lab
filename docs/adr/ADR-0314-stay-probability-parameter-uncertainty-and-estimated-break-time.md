# ADR-0314: Parameter uncertainty in the filtered stay probability and an estimated break time of a piecewise Brownian drift

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0249 gave the probability that the error of an instrument stays inside its
tolerance for a horizon, given the filtered state at the last reading; its
pitfall was that the fitted drift, variance rate and noise variance are treated
as known, so the probability is too confident for short histories. ADR-0305 gave
a Brownian drift with piecewise-constant drift and diffusion, but with the break
times known.

No source was read for this change. The delta method, the observed information,
the asymptotic normal law of the maximum-likelihood estimator, Gauss-Hermite
quadrature, golden-section search and the parametric bootstrap are classical and
are labelled as not read. Their application to the stay probability, the
profile likelihood of a break time with its admissible range and search, and the
equivariance that makes the likelihood-ratio statistic pivotal under the null,
are derived here and checked by independent routes in the tests.

## Decision

1. **A new module `measurement.oot_stay_uncertainty_break` (layer 5)**, standard
   library only, that imports `measurement.oot_noisy_replacement`,
   `measurement.oot_age_detection_piecewise` and `measurement.drift_nonlinear`
   without changing them:
   - `stay_probability_uncertainty` and `StayProbabilityUncertainty`: the plug-in
     filtered stay probability, its first-order standard error from the
     observed information of the fit and from the gradient of the whole map
     from the parameters to the probability, and the probability averaged over
     the asymptotic normal law of the parameters [EQ-MEAS-TRC-100],
     [EQ-MEAS-TRC-101];
   - `fit_break_time`, `fit_at_break_time` and `BreakTimeFit`: the maximum of the
     profile likelihood over one break time of two pieces [EQ-MEAS-TRC-102];
   - `break_likelihood_ratio_test` and `BreakLikelihoodRatioTest`: the
     likelihood-ratio statistic of no break against one break with a seeded
     parametric bootstrap [EQ-MEAS-TRC-103].
2. **The parameters of the probability are on the scale `(mu, log s2, log r)`.**
   The normal law then keeps the variances positive. When the noise variance is
   fixed or its estimate is zero it is held and the parameters are
   `(mu, log s2)`, so the information does not include the uncertainty of the
   noise variance; a fit that stopped at the search limit of the noise variance
   is refused.
3. **The averaging is deterministic.** A tensor Gauss-Hermite rule of a stated
   order per parameter (default 5) is used, so the cost is `order^d` evaluations
   of the probability, 25 or 125; a seeded sample is only a check in the tests.
4. **The average is not a posterior.** It is the plug-in probability averaged
   over a normal approximation of the likelihood on a log scale, with no prior
   and no claim of coverage.
5. **The break is searched, not solved.** The profile likelihood is continuous
   in the break time and kinked at reading times. The estimate scans every
   reading time of the admissible range and two interior points of every cell and
   refines the best by golden section between its two scan neighbours. A break
   needs at least three whole increments (pooled over the histories) on each side
   by default, so that every piece is estimated from whole increments.
6. **The test of no break uses a bootstrap and no chi-square law.** The break
   time is not identified under the null. The statistic is pivotal under the
   null for given reading times, because removing a drift and a scale from every
   increment changes both log-likelihoods by the same constant, so the bootstrap
   reproduces its null law up to Monte Carlo error. The p-value is
   `(1 + #{T* >= T}) / (1 + B)`.

## Consequences

- The standard error of a probability is symmetric and can reach beyond zero and
  one; it is a rough scale. The normal law of the estimator is poor for few
  readings, and the noise variance is weakly identified, so the covariance of the
  log noise variance is large (variance 3.06 on the log scale in the example
  below).
- The averaged probability is smaller than the plug-in in the studied setting,
  and nearer the simulated frequency, but both overestimate it. In an offline run
  of another setting (drift 0.5, diffusion 0.5, limits (-1.5, 1.5), horizon 3,
  140 histories) the mean errors were 0.0348 and 0.0346 and the mean squared
  errors 0.0137 and 0.0111, so the gain is not general. The study of the
  three-parameter case with an estimated noise variance was not made.
- The search for the break time can miss a higher interior maximum between scan
  points and can stop at a local maximum; no interval for the break time and no
  second break are provided. Increments that straddle the estimated break carry
  information on both pieces.
- The test of no break costs one search per bootstrap sample (about 0.1 s for a
  history of 16 increments), so the default of 99 samples takes about 10 s for
  such a history.
- The chi-square(4) law is not a substitute: in an offline run of 300 null
  histories of the design of the tests 11.7 percent of the statistics exceeded
  its 95 percent point 9.488.
- The tests take about 9 s after the package import (15 s in all).

## Verification evidence

`tests/test_measurement_oot_stay_uncertainty_break.py` (no roadmap fixture;
oracles recomputed in the tests; 17 tests):

- Quadrature rule: the Gauss-Hermite weights sum to one and give the normal
  moments below degree `2 n` for `n` = 2 to 8 within 1.1e-15; order 3 gives the
  mixed moment polynomial `x1^2 x2 + x1 x3 + x2^2 x3^2` of a correlated
  trivariate normal as 0.0399000, equal to Isserlis' formula.
- Information, no noise: three histories (22.5 time units, 21 increments) with
  the noise variance held at zero have `Var(mu) T / s2 = 1 - 3.3e-11` and
  `Var(log s2) n / 2 = 1 - 2.1e-6` and a correlation of -4.4e-11. The
  probability 0.103075 for 3 time units inside (-2, 2) has the gradient
  (-0.306134, -0.045849), within 2.3e-7 of central differences of the two-barrier
  probability from the last reading, and the standard error 0.046724 equals
  `sqrt(g' Sigma g)`.
- Information, noise estimated: for three histories of eight readings (drift
  0.25807, variance rate 0.36195, noise variance 0.095114, log-likelihood
  -23.6658, equal to the dense Gaussian log-likelihood to 1e-9) the information
  equals second differences of the dense Gaussian log-likelihood at another step
  within 1.1e-6 (scaled), and its drift entry times the squared standard error
  of the drift is 1.00000000003. The gradient (-0.701377, -0.074787, 0.027499) of
  the probability 0.197840 (standard error 0.131213; 3 time units inside
  (-1.5, 1.5)) equals a chain rule through the state density by Simpson's rule
  and central differences of the filter within 2.2e-6 of its largest entry; the
  plug-in equals the Simpson integral to 2e-13.
- Average: with the noise variance held at 0.095, horizon 5 and limits
  (-1.5, 1.5) the plug-in is 0.101887 (standard error 0.071916), the average
  0.109380 at order 4 and 0.109371 at order 6 (difference 9.2e-6), and 100 seeded
  draws of the parameters give 0.102554 with a Monte Carlo standard error of
  0.007439 (0.92 of it from the order-6 value).
- Simulated futures: 50 seeded histories of six readings (drift 0.25, diffusion
  0.6, known noise variance 0.01) and, for each, 40 futures from the true error at
  the last reading with a Brownian-bridge correction. The share of futures that
  stay inside (-1.5, 1.5) for 6 time units is 0.0950 (standard error 0.0172); the
  exact conditional probability averages 0.0852 (simulated minus exact 0.0098,
  standard error 0.0065). The plug-in averages 0.1537 and the average 0.1360; the
  mean errors against the simulated share are 0.0587 (standard error 0.0253) and
  0.0410 (0.0206), the mean squared errors 0.0347 and 0.0224, and the paired mean
  difference of the squared errors 0.0123 with standard error 0.0054 (2.3 standard
  errors). In an offline run of 94 histories with 100 steps per future the
  difference was 0.0156 with standard error 0.0049. The test asserts this outcome
  for the seed; it is not a claim for other settings.
- Break time: three histories of 12 increments with a break at 5.4 (drifts 0.3
  and -0.4, diffusions 0.4 and 0.9): estimate 4.593886, log-likelihood
  -23.508137, 63 fits; a 121-point grid has -23.508600 at 4.5833 (4.6e-4 below);
  moves of 0.001 lower the log-likelihood by 4.2e-6; the limits at the reading
  times 4, 6 and 8 differ from the value there by at most 2.9e-7. With the break
  held at 4.2, 6 and 7.7 the fit equals `fit_piecewise_brownian` exactly. Eight
  histories give 5.0. A break leaving fewer than three whole increments on a side
  is refused.
- Likelihood-ratio test: for one history of 16 increments with a break at 8.5
  (drifts 0.8 and -0.8, diffusions 0.3 and 0.8) `T = 23.1667` at the estimate 8.0
  and none of 19 bootstrap statistics (largest 11.3532) reaches it, so `p = 0.05`;
  without a break `T = 2.6191` and `p = 0.8`. The statistic equals twice the
  difference of the two log-likelihoods, the p-value its definition from the
  returned statistics, and the 19 bootstrap statistics of the two data sets with
  one seed agree to 2.1e-14.
