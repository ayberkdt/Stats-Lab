# ADR-0357: Log-space bin masses, censored and truncated readings, and far-tail and narrow-bin repairs of the quantizer routes

- Status: Accepted (experimental API; two demonstrated defects repaired)
- Date: 2026-12-04

## Context

A Gaussian reading seen through a converter, a censoring rule or a selection
enters a likelihood through the mass of an interval,
`m = Phi(B) - Phi(A)` with `A = (a - mu)/sigma` and `B = (b - mu)/sigma`, and
the optimisation of `mu` and `sigma` needs the derivatives of `log m`. Four
existing routes form such masses (`design.quantized_information`,
`design.quantized_gaussian_fisher_information`,
`measurement.instruments.Quantizer`, and through it
`measurement.instrument_chain`), each with its own difference of two
distribution values. ADR-0352 made `Normal.log_cdf` and `Normal.log_sf`
finite far beyond the underflow of `erfc`; the quantizer routes did not use
them. This work audits the four routes against 40-digit references and adds a
single kernel for the log mass and the derivatives of its logarithm.

No published method is implemented and no source was read for the formulas.
The Taylor series in the bin width and the continued fraction of the Mills
ratio are the classical ones already used in `distributions` (EQ-DIST-TN-004
and EQ-DIST-TN-005); the combination (mirroring, `expm1` of an argument built
from the width, the ratios `phi(A)/m` from a Mills ratio or the series
instead of `exp(log phi - log m)`) is derived here as EQ-MEAS-DES-137.
Censored and truncated likelihoods are classical (EQ-MEAS-DES-138). The
specification this work package came from is a proposal and is not cited as a
source.

## Audit

References: 40-digit mpmath values of 218 bins stored in
`tests/data/quantized_tail_oracles.json` by
`tools/oracles/generate_quantized_tail_oracles.py` (80 and 110 digits agreeing
to 60, analytic derivatives checked against `mpmath.diff`); the audit scripts
are the ones under the commands below. "Error" is relative unless marked
absolute. "Before" is the code of main `dea6915b`.

| Function | How it forms the bin mass | Far tail (a bin 40 sigma away, saturation bins, underflow) | Digits lost, value and derivative |
| --- | --- | --- | --- |
| `design.quantized_information.bin_probabilities` / `_bin_arrays`, undithered | `erfc` of arguments mirrored to be non-positive, so no `1 - cdf`; `p = cdf(hi) - cdf(lo)`, derivatives from `phi` differences | bins beyond `9 sigma + q` of the mean are cut by design; a bin with `p <= 1e-300` is dropped (38 sigma at sigma 1, 40 sigma at sigma 0.5); no saturation bins | `p` and `d p/p` 5.2e-14 at 20 sigma, 6.9e-14 at 30 sigma (sigma 1), 1.7e-13 at 30 sigma (sigma 0.5); narrow bin (step 1e-4 sigma, mean 0.3 step from the centre): `p` 7.7e-13, `d_mean/p` 1.7e-8 (a difference of two densities). Not changed: the bin law is a documented 9-sigma truncation. |
| `design.quantized_information.quantized_score`, undithered | the same bin law for the one observed bin | **raised `ValueError` ("zero probability") for the observed bin at 38, 40 and 1000 sigma** although `log p` is -696, -773 and -499208 | 4.5e-14 at 20 sigma, 6.4e-14 at 36 sigma; a bin of step 1e-6 sigma: `d_mu` 1.3e-6, `d_sigma` 8.9e-12. **Repaired.** |
| same, non-subtractive dither | closed form `sigma/w * sum s_i Psi(x_i)`, `Psi(x) = x Phi(x) + phi(x)` | dropped below `1e-300` (the score raises as above) | `Psi` cancels like `x^2`: `p` 8.8e-14 at 10 sigma, 2.1e-12 at 15 sigma, 1.1e-11 at 20 sigma, 7.5e-12 at 30 sigma, 8.9e-12 at 36 sigma. **Not repaired** (see Consequences). |
| `design.quantized_gaussian_fisher_information` | `_bin_probability`: differences of `erfc` in a tail, of `erf` across the centre, infinite edges for the end codes | codes within 40 sigma of the mean; the end code's probability is 1.5e-14 off at 20 sigma, 1.4e-13 at 38 sigma (4.6e-308), **`0.0` at 40 sigma** (reported as a zero probability, not as outside the support), absent beyond 40 sigma | information against the 40-digit sums of six converters 2.2e-16 at worst, also for steps 0.005 and 0.01 (the errors of `p` and `dp` cancel in `dp^2/p`); narrow bin `p` 3.5e-13 at 5 sigma for step 1e-3. Unchanged. |
| `measurement.instruments.Quantizer.log_likelihood`, `code_probabilities` | `_log_bin_probability`: logs of upper tails, `log1p(-exp(b - a))`; `log1p(-(tails))` across the centre | no underflow (logs), but beyond 25 sigma the log upper tail is the five-term asymptotic series | **absolute 9.0e-12 at 26 sigma, 2.1e-12 at 30 sigma**; narrow bins: relative 5.4e-12 (step 1e-6 sigma), 5.0e-9 (1e-9), 3.4e-6 (1e-12). **Repaired.** |
| `measurement.instruments.Quantizer.fisher_information` | `p` from the line above and `dp` from `phi` differences | codes within 39 sigma | against the 40-digit sums 2.2e-16 at worst (steps 0.005 to 1). Unchanged. |
| `measurement.instrument_chain` likelihood | calls `Quantizer.log_likelihood` per sample | as above | inherits the repair; not tested separately. |
| `distributions.Normal.log_cdf`, `log_sf` | repaired in ADR-0352 | finite to 1000 sigma | used here as a parity check of the kernel for half-line bins. |

`inverse.observation_laws_extended` has a similar interval log mass for
interval-censored laws; it was read, not measured, and is not changed.

## Decision

1. **A kernel, `distributions._interval_mass.log_gaussian_interval_mass`**
   (EQ-MEAS-DES-137), returns `log m` and the derivatives of `log m` in `mu`
   and `sigma` (derivatives of the mass of the bin, never of an integer code)
   for every placement: one tail, straddling the centre, infinite edges, narrow
   and zero-width. The standardized edges are double-double numbers
   (`standardized_double_double`), the interval is mirrored so that
   `A + B >= 0`, and `m = phi(A) T`. `T` is the Taylor series in the width for
   `w (|A| + w) <= 1/2`, `R(A) - R(B) E` with the Mills ratio for a wider bin
   in one tail, and the ratio is `exp(log phi - log m)` only for a wide bin
   that contains the centre (where it is not needed to the last digit). The
   derivatives are `(1 - E)/(sigma T)` and `(A (1 - E) - w E)/(sigma T)` with
   `1 - E = -expm1(-w (A + B)/2)`. A zero-width bin has status `"empty"` and a
   standardized edge beyond `1e154` status `"unrepresentable"` (log mass
   `-inf`, derivatives NaN); a log mass that is only an underflowing
   probability stays a finite log. Refusals: `sigma <= 0`, `lower > upper`, NaN,
   non-finite `mu` or `sigma`.
2. **Public API in `design.quantized_tails`** (experimental, exported from
   `design`): `log_bin_mass`, `code_log_bin_mass` (midtread code with offset
   and clipped end codes), `censored_log_likelihood` and
   `truncated_log_likelihood`, with the frozen records `LogBinMass` and
   `IntervalLikelihood`. Censored: `sum log P(l <= Y <= u)`, an exact reading
   (`l = u`) contributes the log density. Truncated: every reading minus
   `log P(selection)`; a reading outside the window is refused. The two are
   different functions: they differ by `n log P(selection)` and by `n` times
   its gradient, which the tests assert on closed forms.
3. **Repairs, with a regime and no change outside it.**
   - `measurement.instruments.Quantizer.log_likelihood` and
     `code_probabilities` use the kernel for a bin lying in one tail with its
     nearer edge at least 25 standard deviations out, or with standardized
     width `w` such that `w (|nearer edge| + w) <= 1e-2` (the loss of the
     difference route is then 100 times or more). Every other bin goes through
     the old expression; a test replays a frozen copy of the old functions
     over 1308 bins and asserts equality of the bits.
   - `design.quantized_information.quantized_score` uses the kernel for an
     undithered observed bin whose nearer edge is at least 10 in magnitude or
     whose width satisfies the same narrow criterion; a test replays the old
     expression from the public bin law and asserts bit equality over the
     other bins. The dithered scores are untouched.
   - `fisher_information` of both routes is **not** changed: it is exact to
     2.2e-16 against the stored sums.
4. **Thresholds are measured, not derived.** 25 is where the five-term series
   starts to have an error above `1e-12`; 10 for the score is where the direct
   route has lost two digits (about `1e-14`); `1e-2` is the narrow criterion at
   which the cancellation factor reaches 100.
5. Equation records EQ-MEAS-DES-137 to EQ-MEAS-DES-139 are inserted after
   EQ-MEAS-DES-134. The 40-digit fixture and its generator are new files; the
   test file does not need mpmath.

## Consequences

- A bin 1000 standard deviations away has a log mass (-500007.826695), a score
  and a gradient; a saturation bin, a 1e-9 sigma bin and a bin that straddles
  the mean are covered by the same function.
- Two defects of existing code are repaired (listed in the audit): the
  `ValueError` of `quantized_score` for an observed far bin, and the loss of
  digits of the instrument likelihood beyond 25 sigma and in narrow bins. No
  value changes outside the regimes above.
- Not repaired, and reported: the non-subtractive dither loses 5 digits from
  15 sigma on (cancellation inside `Psi`) and raises for the observed bin
  beyond 38 sigma; the 9-sigma cut of `bin_probabilities` and the narrow-bin
  loss of its derivatives; the `0.0` probability of the end code at 40 sigma
  in `quantized_gaussian_fisher_information`. A log-space dithered bin mass
  would need an integral of the box-smoothed density and is a separate piece
  of work.
- The derivative `d_mu` of a bin whose edges are symmetric about `mu` is a
  zero crossing: the relative error is not meaningful there (an absolute
  3e-16 in the one stored case), the tests treat it as such.
- The kernel costs about 11 microseconds for a far bin and 7 for a bin around
  the centre (Python 3.12, Windows, 20000 calls each); the repaired routes use
  it only in the regimes above.
- Python 3.11 compatible; no numpy or scipy in the code or the tests.

## Verification evidence

Commands run in the worktree with `PYTHONPATH="src;tests"`:

- `python tools/oracles/generate_quantized_tail_oracles.py` wrote 218 records
  and 6 information sums (about 15 s).
- Kernel against the stored references over the 218 bins: largest relative
  error 2.2e-16 (log mass), 8.5e-15 (`d_mu`) and 8.6e-15 (`d_sigma`), the
  two derivative figures in bins whose derivatives are below 1e-86, with one
  zero-crossing exception (2.2e-16 against 5.2e-16, absolute 3e-16).
- `python -m pytest tests/test_quantized_tails.py -q -p no:cacheprovider`:
  23 passed. Run against a copy of the source tree with the old
  `instruments.py` and `quantized_information.py`: 3 failed
  (`test_score_narrow_bins`, `test_score_far_bins_where_the_probability_underflows`,
  `test_instrument_log_likelihood_far_and_narrow`), 20 passed (the 20 include the
  new function tests, which do not depend on the repairs, and the bit-identity
  and information tests).
- The same file under Python 3.11.15 (`unittest`): 23 tests OK.
- Repaired-route numbers (after, from the same scripts): instrument log
  likelihood at 26 sigma absolute 1.0e-14 (before 9.0e-12), step 1e-6 sigma
  4.7e-18, 1e-9 sigma 2.8e-17, 1e-12 sigma 1.0e-17 (before 5.4e-12, 5.0e-9,
  3.4e-6); `quantized_score` at 20 to 1000 sigma 3.0e-16 or better (before
  4.5e-14, 6.4e-14 and `ValueError`), step 1e-6 sigma `d_mu` 1.2e-16 (before
  1.3e-6).
- `python tools/generate_api_reference.py`, then `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py tests/test_quantized_tails.py -q -p no:cacheprovider`: 39 passed.
- Neighbouring suites: `tests/test_measurement_instrument_chain*.py`,
  `test_measurement_instruments.py`, `test_measurement_design_ext.py`,
  `test_design_quantized_ar1_information.py` 188 passed;
  13 measurement and design test files that import the quantizer or
  instruments (including `test_measurement_noise_models.py` and
  `test_measurement_protocols.py`) 221 passed.
- `python -m ruff check` and `python -m ruff format` on the files of this
  change: clean; `python -m mypy --strict` on the four source modules: no
  issues.
