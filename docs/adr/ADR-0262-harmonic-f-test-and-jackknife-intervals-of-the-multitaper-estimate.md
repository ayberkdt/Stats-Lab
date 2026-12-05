# ADR-0262: Harmonic F-test and jackknife intervals of the multitaper estimate

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.signal.multitaper` gives Slepian tapers and the multitaper density,
and `measurement.signal.spectral_adaptive` the adaptive weighting. Two classical
tools on the same eigencoefficients were missing: a test for a sinusoid in
coloured noise, with the estimated amplitude and phase, and a confidence
interval of the spectrum that needs no spectral model.

Neither the harmonic F-test nor the jackknife of the log estimate was read
from a source (the bibliography entry for Thomson 1982 records that only its
abstract was consulted, and Thomson and Chave 1991 is not in the
bibliography). Both are therefore labelled classical and not read, the
statistic and its reference law are derived here from the regression on the
taper transforms, and every claim is checked by an independent route in the
tests.

## Decision

1. **A new module `measurement.signal.multitaper_line_jackknife` (layer 5)**, standard
   library only, that imports `measurement.signal.multitaper` and
   `measurement.signal.signal` without changing them:
   - `harmonic_f_test`, `HarmonicFTest`, `harmonic_f_pvalue`,
     `harmonic_f_critical`: the complex regression of the eigencoefficients
     `y_k(f)` on the taper sums `U_k` through the origin, `F = (K - 1)
     |mu_hat|^2 sum U_k^2 / SSR` with the `F(2, 2K - 2)` null law and its
     closed-form tail, the amplitude `2 |mu_hat|`, the phase `arg mu_hat`
     and the residual noise level [EQ-MEAS-SIG-100];
   - `harmonic_f_power`, `harmonic_noncentrality`: the noncentral law of the
     statistic as a Poisson mixture of binomial tails [EQ-MEAS-SIG-101];
   - `jackknife_log_estimate`, `JackknifeEstimate`,
     `jackknife_multitaper_psd`, `JackknifeSpectrum`: the delete-one-taper
     jackknife of the log of the weighted estimate with Student-t intervals
     [EQ-MEAS-SIG-102].
2. **The statistic does not need the noise level.** The residual estimates it
   at the line frequency, so the test is valid in coloured noise as long as
   the spectrum is nearly flat across the resolution band.
3. **The null law is approximate for a real record.** The eigencoefficients
   are uncorrelated across tapers but have a nonzero pseudo-covariance, and
   the zero and Nyquist frequencies are refused (the eigencoefficients are
   real there). The size is measured, not asserted.
4. **The jackknife interval is for the spectrum value.** It does not cover
   the leakage bias of the multitaper estimate; the coverage is measured on
   known AR spectra and is slightly below the nominal level.
5. **No change to existing modules.** The weights are the equal or eigenvalue
   weights of `slepian_multitaper_psd`, whose density the jackknife density
   reproduces.

## Consequences

- One line per resolution band is assumed; two lines closer than `2 W`, or a
  steep noise spectrum, inflate the residual or bias the amplitude.
- A scan of all bins is a multiple test; the caller chooses the level.
- The amplitude of a real sinusoid carries the mirror component at `-f0`
  (0.12 % at `N = 128`, `NW = 4`, frequencies from 0.12 to 0.31).
- With `K = 7` the interval is wide: the example of the guide has an
  estimate 1.32 with limits 0.44 and 4.95.
- Adaptive weights, a line in the presence of a second line, the sequential
  removal of lines and a harmonic test for unevenly sampled records are not
  provided.

## Verification evidence

`tests/test_multitaper_line_jackknife.py` (no roadmap fixture; oracles
recomputed in the tests; 20 tests, about 20 s):

- Regression identities: for `N = 128`, `NW = 4`, `K = 7` the taper sums of
  the odd tapers are below `1e-12` and `sum U_k^2 = 124.604`. The
  coefficient satisfies the normal equation to `1e-12`, the residual equals
  the Pythagoras form to `1e-10`, any perturbed coefficient has a larger
  residual and the amplitude and phase are `2 |mu|` and `arg mu`. For real
  sinusoids at 0.2, 0.3137 and 0.12 cycles per sample the coefficient equals
  the analytic value with the mirror term to 2.3e-15, 3.5e-15 and 3.9e-16,
  the amplitude is 1.0012, 1.0012 and 1.0012 times the true one and `F` is
  2.3e5, 1.3e5 and 7.1e4. The bin-grid and the direct-sum routes agree to
  `1e-12`, scaling by -3 and an offset leave `F` unchanged to `1e-10`.
- Null law: the closed-form tail equals `f_sf(f, 2, 2K - 2)` to 1.6e-15
  relative for `K = 2 .. 9` and the critical value inverts it to `1e-12`
  (6.9266, 3.8853 and 2.8068 at 0.01, 0.05 and 0.10 for `K = 7`). In 1000
  seeded records of white noise and AR(1) noise with 0.5 at 0.0951, 0.2137
  and 0.3412 cycles per sample the rejection counts at 0.01, 0.05 and 0.10
  are 8, 48, 100 / 9, 49, 103 / 15, 52, 105 (white) and 8, 45, 95 /
  12, 45, 95 / 9, 50, 106 (AR(1)); the largest deviation is 1.59 Monte
  Carlo standard errors (asserted 3.5).
- Power: the series equals the closed forms for `K = 2` and `K = 3` to
  1.1e-16 and 1.6e-15 at `delta` from 0 to 30 and equals the level at
  `delta = 0` to `1e-14`; for `K = 7`, `delta = 9` it is within 3.5 standard
  errors of 20000 simulated noncentral draws. A sinusoid of amplitude 0.3
  and 0.45 in AR(1) noise (`S = 0.97666`, `delta = 5.7412` and 12.9176) has
  the predicted power 0.4570 and 0.8134 against 0.425 and 0.784 in 1000
  seeded records (-2.03 and -2.38 standard errors, asserted 3.5): the
  simulated power is lower than the flat-spectrum prediction. The mean of
  the estimated coefficient over 400 records is within 0.4 standard errors
  of `(a / 2) e^(i phi)` and its variance is 1.07 times `S / sum U_k^2`.
- Jackknife: for `y = (1, 3)` `l_J = 2 ln 2 - ln 3 / 2` and `Var_J = (ln
  3)^2 / 4` (differences 0); delete-one estimates equal brute-force deletion
  and the shortcut `(K S - y_j) / (K - 1)` to `1e-14`; `l_J` and `Var_J`
  equal the mean and the variance of the mean of the pseudo-values to
  `1e-13` and `1e-12`; scaling shifts `l_J` by `ln c`; the density equals
  `slepian_multitaper_psd` to 3.3e-16. In 300 seeded records the 95 %
  interval covers the true spectrum at bins 16 to 56 in 1691 of 1800 cases
  (0.9394) for AR(1) with 0.5, 1678 of 1800 (0.9322) for AR(2) with
  `(0.75, -0.5)` and 1691 of 1800 (0.9394) for AR(1) with 0.9 (Monte Carlo
  standard error 0.0051); the test asserts 3 standard errors plus 0.02
  around 0.95 because the interval is liberal by 0.011 to 0.018.
