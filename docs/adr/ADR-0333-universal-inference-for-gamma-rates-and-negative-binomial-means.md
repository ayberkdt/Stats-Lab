# ADR-0333: Universal-inference e-processes for a gamma rate and a negative binomial mean

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.universal_inference.one_sided` and `measurement.design.universal_inference.rates`
give the running likelihood-ratio e-process of universal inference for a
normal mean, a Bernoulli rate, a Poisson rate and an exponential rate, with
simple and one-sided nulls. Two further one-parameter families with a known
nuisance parameter were missing: the rate of a gamma reading with a known
shape (waiting times for several events, summed exposures) and the mean of an
overdispersed count with a known negative binomial size.

No source was read for this change. The construction (a predictable
numerator over a denominator maximised over the null, with Ville's
inequality) is classical and was not read; the gamma and negative binomial
forms, the restricted maximisers and the study are derived here and checked
by independent routes in the tests.

## Decision

1. **New module `measurement.design.universal_inference.gamma_negative_binomial` (layer 5)**, standard
   library only. It changes no existing module and its public names are
   exported from `uncertis.measurement.design`:
   - `gamma_rate_log_numerator`, `gamma_rate_log_e_process` and
     `gamma_rate_e_process` [EQ-MEAS-PLAN-120]. The gamma density has the
     kernel `lambda^k exp(-lambda x)`, which is the kernel of the Poisson and
     exponential module with `(k_i, t_i) = (k, x_i)`; the numerator routine of
     `measurement.design.universal_inference.rates` is called unchanged with the real
     event count `k` per reading (it never needs an integer), so shape 1 is
     the exponential process; the denominator is coded in the new module,
     in log form where `k n / T_n` would overflow. Numerators: the plug-in
     product at the Gamma posterior-mean rate `(a + k j) / (b + T_j)`, and the
     Gamma mixture (compound-gamma predictive densities).
   - `negative_binomial_log_numerator`, `negative_binomial_log_e_process` and
     `negative_binomial_e_process` [EQ-MEAS-PLAN-121]. Counts are failures
     before the `r`-th success with a known real `r`; the kernel is `p^r
     (1 - p)^x`, the mean `mu = r (1 - p) / p` decreases in `p`, so the null
     `mu <= mu_0` is `p >= p_0 = r / (r + mu_0)` and the maximiser over the
     null is `max(r n / (r n + S_n), p_0)` (the one-sided maximisers swap for
     the other null). Numerators: the plug-in product at the Beta posterior
     mean of `p`, and the Beta mixture `log B(a + r n, b + S_n) - log B(a,
     b)`.
   - `simulate_gamma_nb_study` and `GammaNbStudy` [EQ-MEAS-PLAN-122]: seeded
     crossing rate with its standard error, mean first crossing time, the
     cumulative crossing share at checkpoints and the stopping-time quantiles.
2. **Both numerators, plug-in by default**, as in the Poisson and exponential
   module. Only the mixtures depend on the readings through the sufficient
   statistics.
3. **Ville's inequality is checked only by simulation, quadrature and
   enumeration.** The tests do not prove the bound.

## Consequences

- An exact crossing recursion for the negative binomial mixture process (it
  depends only on `(n, S_n)`), a confidence sequence by inversion, an unknown
  shape or size and a projection of the plug-in onto the alternative side
  remain open.
- The gamma numerator relies on the numerator routine of
  `measurement.design.universal_inference.rates` accepting a real event count; the type
  annotation of that routine says `int`, so the call goes through a cast; the
  tests with non-integer shapes 0.7 and 2.5 would fail if that routine began
  to require integers.
- The negative binomial sampler of the study inverts the cdf one probability
  at a time. It stops when the geometric bound on the remaining mass cannot
  move the cdf, and raises `RuntimeError` when the probabilities lose mass or
  a draw exceeds one million steps; the true mean is limited to 500.
- The negative binomial denominator uses `log1p` and the mean form and the
  plug-in numerator uses `-log1p(f / s)` and `-log1p(s / f)`, so a size of
  1e17 is finite and the numerator is accurate for any Beta prior (a first
  version used `log1p(-f / w)` and lost up to 1.2 in a log e-value at prior
  (1e-12, 1e4)); the mixture numerator uses `lgamma`
  differences that cancel at huge sizes, so it is refused when size times
  readings exceeds 1e8. A gamma shape whose product with the number of
  readings overflows is refused, and non-finite log e-values raise.
- A gamma draw that underflows to zero (shapes near 0.01) is replaced by the
  smallest positive float in the study. For the null `lambda >= lambda_0` the
  restricted maximum then involves `log T_n`, so the gamma denominator is
  written as `K (log K - log T) - K` when `K / T` exceeds `lambda_0` (the
  rates routine would overflow `K / T` and give a NaN).
- The study forms the failure probability as `mu / (r + mu)` and `log p^r` as
  `-r log1p(mu / r)`, so the sampled law is right at sizes up to 1e17 (the
  first version formed `1 - r / (r + mu)` and drew from the wrong law above
  about 1e13); a size below 0.01 is refused because a draw would exceed the
  step cap with non-negligible probability at a mean of 500.

## Verification evidence

`tests/test_design_universal_inference_gamma_nb.py` (no roadmap fixture; every
expected number is recomputed in the test file; Python 3.12 under pytest and
3.11 and 3.13 under unittest):

- Log e-values against direct products of full gamma densities and negative
  binomial probabilities (with `lgamma`), with compound-gamma and beta
  negative binomial predictive products for the mixtures, for three shapes or
  sizes, two null values, three directions and both numerators: largest
  absolute difference 1.6e-13 (gamma) and 3.6e-14 (negative binomial). Hand
  values: `0.5 - 2 log 2 = -0.886294` and `-5 log 2 - 3 log 0.6 - 2 log 0.4 =
  -0.100678`. The predictive laws equal their quadratures over the conjugate
  posterior (0.384995 for the gamma case). The restricted maximum is not
  exceeded by 20001-point (gamma) and 4001-point (negative binomial) grids
  over the null; the one-sided process never exceeds the two-sided one and
  equals it on the alternative side.
- Shape 1 reproduces `exponential_log_e_process` (largest difference 3.6e-15); shape 3 with
  the mixture numerator on block sums equals the exponential process on the 36
  pieces at the block ends (1.4e-14); size 1 with the mixture numerator equals
  `bernoulli_log_e_process` on the unrolled trials at the block ends with the
  alternative reversed (7.1e-15).
- Expectation of the e-value: for one reading, `k` 2, `lambda_0` 1, prior (4,
  4), quadrature gives 0.99999999999965 (plug-in) and 0.99999999999957
  (mixture) for the simple null and 0.894 and 0.812 for the null `lambda <=
  lambda_0`; for two readings the simple-null values equal 1 to three places.
  Exact enumeration of count paths (`r` 2, `mu_0` 1, counts up to 24, prior
  (14, 10) with mean 0.583 against `p_0` 0.667): simple null 0.99999999513,
  0.99999995292 (plug-in, `n` 1, 2), 0.99998620, 0.99997248, 0.99995883
  (mixture, `n` 1, 2, 3), the deficit being the omitted tail, and 0.8110,
  0.8576 and 0.8055, 0.8531, 0.8752 for the null `mu <= mu_0`.
- Type I error (800 sequences of 40 readings, `alpha` 0.1, seed 17, crossing
  rate at most `alpha` plus 4 MCSE asserted): gamma `k` 2.5, rate 1 on the
  boundary 0.030 (plug-in) and 0.016 (mixture) for the null `lambda <= 1`,
  0.010 for `lambda >= 1`, 0.040 for the simple null, and 0.0025 for the rate
  0.8 inside the null with `k` 0.6; negative binomial `r` 2, mean 3 on the
  boundary 0.0038 and 0.0050 for the null `mu <= 3`, 0.039 for `mu >= 3`,
  0.0425 for the simple null, and 0 for mean 2 inside the null with `r` 0.7.
- Power and stopping times (1000 sequences, 100 readings, `alpha` 0.05, seed
  23, plug-in), cumulative share crossed by reading `n`:

  | model | 12 | 25 | 37 | 50 | 62 | 75 | 87 | 100 | mean stop |
  |---|---|---|---|---|---|---|---|---|---|
  | gamma `k` 2, rate 1.5 against 1 | 0.184 | 0.443 | 0.657 | 0.821 | 0.907 | 0.958 | 0.983 | 0.997 | 31.9 |
  | negative binomial `r` 3, mean 3 against 2 | 0.165 | 0.353 | 0.514 | 0.666 | 0.758 | 0.832 | 0.889 | 0.946 | 38.9 |

  The reading counts by which 10, 25, 50, 75 and 90 percent of all sequences
  had crossed are 9, 16, 29, 44, 61 (gamma) and 9, 18, 36, 61, 89 (negative
  binomial). With the mixture numerator the power is 0.997 and 0.960 and the
  mean stops 35.1 and 40.7.
- The study equals a recomputation from a separately coded stream of the same
  draws and direct density products (60 sequences: crossing rate, mean stop,
  cumulative table and quantiles), and the refusals (empty, non-positive, NaN
  or infinite readings, fractional or negative counts, non-positive shape,
  size, null, prior, bad level, options) raise `ValueError`.
- Injected faults, each caught by at least one test: swapped maximiser
  direction, an offset in the failure term, the size dropped from the plug-in
  or from the Beta mixture, the shape replaced by 1, a wrong `p_0`, a wrong
  gamma scale in the sampler and the one-sided denominator replaced by the
  two-sided one. A sampler recursion that loses mass first ran for a very long
  time, bounded only at 10^6 steps per draw; it now raises `RuntimeError`
  (checked on a copy of the recursion with `(x + r - 0.5)`) and the sampler
  has its own test: mean within 4 MCSE and a binned chi-square within 4
  standard deviations of its degrees of freedom at (`r`, `mu`) of (2, 3) and
  (0.7, 2) with 20000 draws each, and a test that a start probability that is
  too small raises.
- Edge cases: a gamma shape of 0.01 runs for all three directions (a first
  reading of 5e-311 with `"less"` gives a finite value) and a size of 1e17 is
  finite (plug-in values equal those at 1e14 within 1e-9 when the prior is
  scaled with the size). The sampler's mean at size 1e17 is 3 within 4 MCSE
  and the studies at sizes 1e6 and 1e17 reject at rates within 0.05 of each
  other. The plug-in numerator equals a 60-digit sum to 1e-12 at priors (1e-8,
  1), (1e-8, 1e4), (1e-12, 1e4) and (1e-4, 1e4). The mixture at size 1e17,
  a shape of 1e308 and a size below 0.01 in the study are refused with
  `ValueError`.
  The type I tests bound the crossing rate by `alpha` plus 4 times
  `sqrt(alpha (1 - alpha) / R)`. The simple-null expectation by enumeration is
  required to exceed `1 - n * tail - 1e-9` for the mixture (`tail` the omitted
  mass of the beta negative binomial law) and `1 - 1e-7` for the plug-in.

References: [EQ-MEAS-PLAN-120], [EQ-MEAS-PLAN-121], [EQ-MEAS-PLAN-122],
[EQ-MEAS-PLAN-110], [EQ-MEAS-PLAN-091].
