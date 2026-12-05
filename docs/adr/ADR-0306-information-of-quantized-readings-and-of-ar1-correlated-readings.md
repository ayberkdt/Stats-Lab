# ADR-0306: Fisher information of quantized readings and of AR(1)-correlated readings

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.heteroscedastic_information` gives the exact Fisher information of a
Gaussian measurement model whose standard deviation depends on the
parameters, for independent readings. Two cases of research direction R-A
remained open: a digital instrument that reports only the bin of a uniform
quantizer, with or without a dither, and a linear model whose readings in
time are correlated through an AR(1) error.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The Gaussian density, the multinomial
and Gaussian information identities, the Markov property of the AR(1)
process and the uniform error of a subtractive dither are classical and were
not read for this change.

## Decision

1. **New module `measurement.design.quantized_information` (layer 5)**, standard library
   only, using `measurement.design.heteroscedastic_information` for the model class. It
   changes no existing module; the public names are exported from
   `uncertis.measurement.design`:
   - `Quantizer`, `bin_probabilities`, `BinLaw` and
     `quantized_point_information`: the bin law of a midtread quantizer
     without dither [EQ-MEAS-DES-130], with a non-subtractive uniform dither
     in closed form [EQ-MEAS-DES-131], and the information of a
     subtractively dithered reading by quadrature of the box-smoothed
     density (`subtractive_density`) [EQ-MEAS-DES-132];
   - `quantized_information` and `QuantizedInformation`: the information of
     a design for the parameter vector, beside the unquantized one, and
     `relative_information_loss`, the limit as the step goes to zero with the
     measured rate [EQ-MEAS-DES-133];
   - `quantized_score`, `simulate_quantized_readings`,
     `best_quantized_design` and `best_dither_width`: the score, seeded
     records by the mechanism, the exhaustive D or A multiset of design
     points and the brute-force dither width [EQ-MEAS-DES-134].
2. **New module `measurement.design.ar1_information` (layer 5)**, standard library only:
   - `ar1_covariance`, `ar1_precision` and `ar1_information`: the
     information through the exact tridiagonal inverse, without a matrix
     inversion [EQ-MEAS-DES-135];
   - `best_ar1_ordering`, `best_ar1_spacing` and `Ar1Design`: the exhaustive
     D or A ordering of design rows and choice of reading times, and the
     independent limit [EQ-MEAS-DES-136].
3. **The quantizer is midtread with independent readings.** A subtractive
   dither has the width of the step; a non-subtractive dither has a free
   width, so that the dither scale can be chosen.

## Consequences

- The information of the noise parameters of the AR(1) model (`rho`,
  `sigma`), time-varying coefficients, a quantizer with unequal bins or
  saturation, correlated quantized readings and the closed-loop and
  frequency-domain cases of R-A remain open.
- The loss `x / (1 + x)` with `x = q^2 / (12 sigma^2)` (twice `x` for the
  non-subtractive dither) is a measurement, not a theorem; the agreement of
  the undithered and the subtractive information to `1e-15` at `q <= 0.4
  sigma` is the observed size of terms of order `exp(-2 pi^2 sigma^2 / q^2)`.
- A non-subtractive dither lowers the information of a fine quantizer but
  helps when the step is coarser than the noise and the mean sits near a bin
  centre; the best width is found on a grid, not by a formula.
- The exhaustive searches are limited to 200000 multisets or 400000 orderings
  or subsets.

## Verification evidence

`tests/test_design_quantized_ar1_information.py` (no roadmap fixture; the
oracles are named without the `FX-` prefix):

- Bin law: probabilities equal a Simpson quadrature of the box density to
  1.2e-12 for no dither and the widths 0.7 and 1.3, sum to one within 1e-12,
  and their derivatives equal central differences within 1e-8.
- Information against the negative Hessian of the expected multinomial
  log-likelihood by central differences (model `mu = a + b d`, `sigma = c (1
  + 0.3 d)`, `theta = (0.2, 0.7, 0.5)`, points -1 and 0.6, `q = 1`): relative
  to the largest entry 3.1e-6 without dither (`I_aa` 7.710788 against
  7.710788) and 2.7e-6 with a non-subtractive dither (5.349075 against
  5.349076); the unquantized entry is 11.036003.
- Subtractive dither: quadrature of 4000 and 9000 panels agree to 1e-9, the
  density integrates to one within 1e-10, the information does not depend on
  the mean (1e-13), and the variance of 20000 outputs is within six standard
  errors of `sigma^2 + q^2 / 12`.
- Limit and rate: at `q = 0.2` and `0.4`, `sigma = 1`, the loss of the
  information of `mu` is 0.0033223 and 0.0131579 (no dither and subtractive)
  and 0.0066225 and 0.0259740 (non-subtractive), the log-log slope is 2
  within 0.05, and at `q = 0.01` the information is 0.99999167 and 1.9999667
  against 1 and 2.
- Offset: at `q = 3`, `sigma = 0.4` the undithered information of `mu` is
  0.017576 and 3.978874 at the offsets 0 and 1.5, the non-subtractive dither
  gives 1.044428 to 0.444831, the subtractive dither 1.505328 at every offset.
- Score: against central differences of the log probability to 2e-6, and over
  3000 seeded records (seed 20261203) mean zero and covariance equal to the
  information within four standard errors (largest standardised deviation
  2.38, 0.64 and 1.77 for the three schemes).
- Designs: for the candidate points -1, -0.3, 0.4, 1 and three runs the D
  design (-1, 1, 1) has `ln det I` 6.994182, 6.154348 and 7.035917, equal in
  value (1e-10) and multiset to a scan of the 64 ordered designs, as does the
  A design (0.297404, 0.392323, 0.296646); the best dither width on the grid
  for one reading at `q = 3`, `sigma = 0.4` is 3.0 and 2.0 for the mean 0 and
  0.5.
- AR(1): the prewhitened information equals `F' inv(Sigma) F` from a dense
  inverse to 2.1e-16, 5.9e-16 and 1.5e-16 (relative to the largest entry; `rho`
  0.6, -0.4, 0.7 with irregular times), the precision equals the dense inverse
  to 2.7e-16 at most, and a constant column gives `(1 + rho + 4 (1 - rho)) /
  (1 + rho)`.
- Independent limit: `rho = 0` gives `F'F / sigma^2` at 1e-12 (7.421875 at
  `sigma = 0.8`), with and without explicit times.
- Ordering and spacing: the best of 720 orderings has `ln det I` 3.267666,
  3.773543 and 5.628857 for `rho` 0, 0.7 and -0.6, equal to a dense scan to
  1e-10; the best four of ten times are 0, 1, 8, 9 (`rho = 0`, 5.560681) and
  0, 3, 6, 9 (`rho = 0.8`, 4.526730) against a dense scan of 210 subsets.
