# ADR-0309: Universal-inference e-processes for Poisson and exponential rates

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.universal_inference.normal_mean` and `measurement.design.universal_inference.one_sided`
give the running likelihood-ratio e-process of universal inference for a
normal mean with unknown variance and for a Bernoulli rate, with simple and
one-sided nulls. Counts of events over given exposures and waiting times
between events, the usual readings of a failure or defect rate, were not
covered.

No source was read for this change. The construction (a predictable
numerator over a denominator maximised over the null, with Ville's
inequality) is classical and was not read; the Poisson and exponential
forms, the restricted maximisers, the recursion and the inversion are derived
here and checked by independent routes in the tests.

## Decision

1. **New module `measurement.design.universal_inference.rates` (layer 5)**, standard
   library only, reusing `UniversalProcess` and its stopping rule from
   `measurement.design.universal_inference.one_sided`; it changes no existing module and
   its public names are exported from `uncertis.measurement.design`:
   - `poisson_log_numerator`, `poisson_log_e_process`, `poisson_e_process`,
     `exponential_log_numerator`, `exponential_log_e_process` and
     `exponential_e_process` [EQ-MEAS-PLAN-110]: one kernel `lambda^k
     exp(-lambda t)` for both models, a simple null or a one-sided null with
     the denominator at the restricted maximiser, and two predictable
     numerators, the plug-in rate of the Gamma posterior mean (the default,
     as in the normal and Bernoulli processes) and the Gamma mixture.
   - `poisson_exact_crossing` and `PoissonExactCrossing`
     [EQ-MEAS-PLAN-111]: the exact crossing probability over a horizon for
     unit exposures and the mixture numerator, by a recursion over the running
     sum with a truncated count law, pruned states, a work limit and the omitted mass reported.
   - `rate_confidence_sequence`, `RateConfidenceSequence` and
     `rate_log_grid` [EQ-MEAS-PLAN-112]: the confidence sequence by inverting
     the simple-null process over a grid, ends refined by bisection, clipped
     and empty sets flagged, with the running intersection.
   - `simulate_rate_study`, `RateStudy`, `simulate_rate_coverage` and
     `RateCoverageStudy` [EQ-MEAS-PLAN-113]: seeded studies.
2. **Two numerators.** For a Bernoulli rate the posterior-mean plug-in
   product equals the Beta-binomial marginal and depends on the path only
   through `(n, S_n)`. For a Poisson or exponential rate it does not (the
   Poisson density at the posterior-mean rate is not the predictive law), so
   the plug-in e-process depends on the whole path and the exact recursion
   needs the Gamma mixture. Both are offered; the plug-in numerator is the
   default.
3. **Ville's inequality is checked only by simulation and exact recursion.**
   The tests do not prove the bound.

## Consequences

- A projection of the plug-in rate onto the alternative side (the
  `restrict_estimate` option of the Bernoulli process), an exact recursion for
  the plug-in numerator or for non-unit exposures, and an exact calculation for
  the exponential model remain open.
- The grid of the confidence sequence must contain the sets; a narrower grid
  is reported as clipped or empty, never silently shrunk.
- The exact recursion drops states of negligible mass and refuses calls over `max_work` pairs; the dropped mass is added to `omitted_mass`. The exact probability in `simulate_rate_study` is computed only with `exact=True`. An empty running intersection of the confidence sequence is returned as `nan` with `running_empty` set.
- The exact probability counts only the retained paths. The true probability
  lies between it and it plus `omitted_mass`; the default `tail_mass` of 1e-12
  keeps that mass below the Monte Carlo errors of any study.

## Verification evidence

`tests/test_design_universal_inference_rates.py` (no roadmap fixture; every
expected number is recomputed in the test file; Python 3.12 under pytest and
3.11 under unittest):

- Log e-values against a direct product of Poisson probabilities (with
  `lgamma`) or exponential densities, with negative binomial or Lomax
  predictive products for the mixture, for unequal exposures, three
  directions and two null rates each: largest absolute difference 4.4e-15
  (Poisson) and 3.6e-15 (exponential). Hand value for counts 3, 0, 2 at
  `lambda_0 = 1`, `a = b = 1`: `log(120 / 4^6) + 3 = -0.530274423937` against
  -0.530274423937. Restricted maximum never exceeded by a 20000-point grid
  over the null; one-sided never above two-sided and equal on the alternative
  side over 320 random records.
- Exact enumeration of all count paths of length 3: `E[E_3]` of the simple
  null at rate 1.3 is 0.99999999999893 (plug-in) and 0.99999965 (mixture, the
  deficit being the omitted tail weighted by large e-values), at most 0.886
  for one-sided nulls; paths `0, 0, 6` and `6, 0, 0` agree for the mixture and
  differ for the plug-in.
- Exact recursion against enumeration of all count paths of length 4 capped at
  15: 0.856796552473, 0.856796538747, 0.439083559032, 0.0364961961060 and
  0.00448070719313 against 0.856796552473, 0.856796538747, 0.439083559032,
  0.0364961961060 and 0.00448070719329 (largest difference 1.6e-13, within the
  omitted masses below 7.5e-14 and 1.6e-13). Time-uniform crossing over 60
  readings at `lambda_0 = 2`: 0.00205 and 0.00937 at the boundary of the null
  `lambda <= lambda_0` (`alpha` 0.05 and 0.2), 0.0166 and 0.0712 for the null
  `lambda >= lambda_0`, 0.0805 for the simple null at `alpha` 0.2, all below
  `alpha`; power 0.99997 at rate 4 over 40 readings.
- Seeded studies (500 sequences, 40 readings, `alpha` 0.1, rate on the
  boundary): crossing rates 0.008 to 0.076 for Poisson and 0.006 to 0.054 for
  exponential, all below 0.1 and none above the two-sided rate on the same
  draws; against the exact recursion 0.0040 (MCSE 0.0016) against 0.00272,
  0.5813 (0.0127) against 0.5635 and 0.5833 (0.0127) against 0.5662.
- Confidence sequence over 30 readings at `alpha` 0.2 (250 sequences, true
  rate 2): coverage 0.904, 0.924, 0.952 and 0.956 (Poisson plug-in, Poisson
  mixture, exponential plug-in, exponential mixture), each equal in count to
  the direct event `E_n(2) < 1/alpha` for all `n` on a separately coded
  stream; ends satisfy `log E_n = log(1/alpha)` to 8 decimals.

References: [EQ-MEAS-PLAN-110], [EQ-MEAS-PLAN-111], [EQ-MEAS-PLAN-112],
[EQ-MEAS-PLAN-113], [EQ-MEAS-PLAN-091], [EQ-MEAS-PLAN-092].
