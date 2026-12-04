# ADR-0375: The non-subtractive dithered quantizer in the far tails by tilted box integrals

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

The audit of the numerical kernels under ADR-0357 left one open row in the
engineering-infrastructure findings: "The non-subtractive dithered quantizer
loses five digits from 15 standard deviations on and raises beyond 38 | open
(audited under ADR-0357)".

The bin probability of a reading `Y + U`, `Y ~ N(mu, sigma^2)` and `U`
uniform on `(-w/2, w/2)`, is (EQ-MEAS-DES-131)
`p = (sigma / w) (Psi(x1) - Psi(x2) - Psi(x3) + Psi(x4))` with
`Psi(x) = x Phi(x) + phi(x)` at the four corners of the box. In a tail every
term is about `alpha^2 phi(alpha) / 2` and the sum is `phi(alpha) / alpha^2`
times a number of order one, so the relative rounding error is about
`eps alpha^2`; the mass is dropped when it is not above `1e-300`. The
reproduction on the base (below) shows relative errors of the mass of `3.9e-14`
at a nearer corner 14 standard deviations out, `1.6e-11` at 19 and `1.6e-10`
at 35 (step and width one), and `quantized_score` raising `ValueError` ("the
observed bin has zero probability") for a bin 37 standard deviations out or
more although the exact log mass is finite (`-4.99e5` at 1000 standard deviations).

## Decision

1. **A positive form of the mass.** The second difference of `Psi` is the
   double integral of the Gaussian density over the dither box, so with the
   bin mirrored to lie below the mean and `alpha = -x1` the distance of the
   nearest corner,
   `p = phi(x1) I0 / W`, `d log p / d mu = -I1 / (sigma I0)` and
   `d log p / d sigma = I2 / (sigma I0)`, where
   `I_j = int_0^Q int_0^W g_j(c) exp(-alpha c - c^2/2) da db`, `c = a + b`,
   `g_0 = 1`, `g_1 = alpha + c`, `g_2 = (alpha + c)^2 - 1`, `Q` and `W` the
   standardized box sides. The integrands are positive, nothing cancels. The
   formulas are derived here (EQ-MEAS-DES-142); the density of the sum of two
   uniform variables is classical, not read.
2. **Evaluation.** `log_dithered_interval_mass` (module
   `distributions/_interval_mass.py`, next to the ADR-0357 kernel) integrates
   over `u = alpha c` with the trapezoid density of `c`, in composite Kronrod
   15-point panels of at most three units (the existing nodes and weights of
   `numerics.gauss_kronrod`), the seven Gauss nodes where the exponential
   changes by less than `e^0.7` across a panel, and an exponential cut at
   `e^-50` relative to the corner. `log phi(x1)` is the ADR-0357 `_log_phi` of
   a double-double `x1`. For `alpha < 35` the mass is formed directly
   (`phi(x1) I0 / W` without the exponential of a logarithm); beyond it the
   mass is `exp(log_mass)`, with the relative error of that exponential.
   Status is `"unrepresentable"` for a nearer corner beyond `1.8e154` or a
   standardized size that is not a positive double; `d_sigma` is infinite when
   `alpha^2` overflows.
3. **Regime.** `dithered_far_regime` is true for `alpha >= 10` and, for the
   score and the log mass, for `4 <= alpha < 10` when
   `(1 - e^(-alpha Q)) (1 - e^(-alpha W)) <= 1e-2 alpha^2` (the estimated loss
   of the closed form is two digits or more). Every other bin keeps the closed
   form bit for bit. The bin law of `bin_probabilities` uses `alpha >= 10`
   only: for fine quantizers it holds thousands of bins between four and ten
   standard deviations, and the box-integral route there made the law 25 to
   100 times slower with no change in the information.
4. **Routes.** `quantized_score` for a non-subtractive dither calls the kernel
   in the regime and raises `ValueError` ("the log probability of the observed
   bin is below the smallest double") only when the status is
   unrepresentable. `bin_probabilities` takes the mass and the two derivatives
   from the kernel in its regime. New public function
   `quantizer_log_bin_mass(code, mu, sigma, quantizer)` in
   `design/quantized_tails.py` returns a `LogBinMass` for every dither scheme
   (no dither: `code_log_bin_mass`; subtractive dither is refused; the
   non-subtractive law through the kernel, or the closed form with status
   `unrepresentable` if the law dropped the bin). It is experimental.
   `quantized_tails` now imports `quantized_information`; the layer map is
   unchanged and there is no cycle.
5. **Reference data.** `tools/oracles/generate_dithered_tail_oracles.py`
   computes the mass and the two log slopes at 40 digits with mpmath by a
   route independent of the kernel (a reflected survival form of the double
   integral, adaptive working precision doubled until two precisions agree to
   50 digits, and a Gauss-Legendre check of the mass on cases with at most 400
   pieces) and the information of six converters by exact sums. The output is
   `tests/data/dithered_tail_oracles.json` (410 records, 6 information rows),
   registered as `TAIL-DITHER-01` in the oracle registry.

The thresholds 4, 10, 35 and `1e-2` are not theorems; the loss of the closed
form is about `eps / I0`.

## Consequences

- The mass, log mass, `d / d mu` and `d / d sigma` of a far dithered bin and
  the score of an observed far bin are accurate to a few `1e-16` out to
  `1e100` standard deviations (stored references), and `quantized_score` no
  longer raises for a bin whose mass is positive and representable.
- Behaviour changes, each a repair of a measured defect: the mass and slopes of
  bins in the regime change in their digits (for example `1.6e-11` relative at
  19 standard deviations); `quantized_score` of a bin 37 standard deviations
  or more out now returns a score instead of raising; the information of the
  dithered quantizer is unchanged to `1.5e-15` (the errors of `p` and `dp` in
  `dp^2/p` cancelled).
- The kernel costs about 245 microseconds per call at 40 and at 1000
  standard deviations (measured on this machine, one run).
- Not covered: a narrow box close to the mean (`alpha < 4`) keeps the
  closed-form loss of about `eps / (Q W)`; the bin law keeps its cut at nine
  standard deviations plus the box and drops bins whose mass is not above
  `1e-300`; between 4 and 10 standard deviations the law still uses the closed
  form, so a wide bin close to the mean keeps up to `4.5e-13` relative error in
  `p` there; beyond 35 standard deviations the mass carries the error of the
  exponential of the log mass (`8.0e-14` worst against references);
  `d_sigma` is infinite above about `1e154` standard deviations; no end codes
  exist for this quantizer, so there is no saturation bin to treat.

## Verification evidence

Commands run in the worktree with `PYTHONPATH="src;tests"`.

- Reproduction on the base (the base source of this change loaded in place of
  the working source): `python -m pytest tests/test_dithered_tails.py -k
  DefectOnTheBase`: `test_score_of_a_far_observed_bin_exists` fails with
  `ValueError: the observed bin has zero probability`;
  `test_bin_law_far_from_the_mean_has_the_stored_masses` fails with a relative
  error `2.94e-11` against the limit `3e-14`;
  `test_the_stated_losses_of_the_old_route` passes (it states the measured
  losses of the closed form and holds before and after).
- Relative errors of the base closed form for step and width one: mass
  `3.9e-14` (nearer corner 14), `1.6e-11` (19), `4.7e-11` (29), `1.6e-10`
  (35); score dropped at 37, 39, 99 and 999. After the change the score
  errors are `4.1e-16`, `1.6e-16`, `5.8e-16` and `3.9e-16` for those four
  bins and the relative error of the mass at 14, 19 and 29 is at most `6.7e-16`.
- Kernel against the 410 stored records: worst relative error `2.2e-16` in the
  log mass, `5.8e-16` in `d / d mu`, `7.7e-16` in `d / d sigma`, `8.0e-14` in
  the mass. The bin law against the 18 stored far bins: at most `4.7e-16`.
  Information of six converters against the stored sums: at most `1.5e-15`.
- `python -m pytest tests/test_dithered_tails.py -q -p no:cacheprovider`:
  22 passed, 18 subtests passed, about 12 s.
- Python 3.11.15 (`python -m unittest test_dithered_tails`): 22 tests, OK.
- Outside the regime the results are bit-identical to the closed form of the
  base (a frozen copy of the base closed form inside the test, and stored
  float literals of correctly rounded results of the base; no hash of a
  libm-dependent float is used).
