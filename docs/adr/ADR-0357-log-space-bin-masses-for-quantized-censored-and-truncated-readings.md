# ADR-0357: Log-space bin masses, censored and truncated readings, and far-tail and narrow-bin repairs of the quantizer routes

- Status: Accepted (experimental API; two demonstrated defects repaired)
- Date: 2026-12-04

## Context

A Gaussian reading seen through a converter, a censoring rule or a selection
enters a likelihood through the mass of an interval,
`m = Phi(B) - Phi(A)` with `A = (a - mu)/sigma` and `B = (b - mu)/sigma`, and
the optimisation of `mu` and `sigma` needs the derivatives of `log m`. Four
existing routes form such masses (`measurement.design.quantized_information`,
`measurement.design.quantized_gaussian_fisher_information`,
`measurement.signal.instruments.Quantizer`, and through it
`measurement.signal.instrument_chain`), each with its own difference of two
distribution values. ADR-0352 made `Normal.log_cdf` and `Normal.log_sf`
finite far beyond the underflow of `erfc`; the quantizer routes did not use
them. This work audits the four routes against 40-digit references and adds a
single kernel for the log mass and the derivatives of its logarithm.

No published method is implemented and no source was read for the formulas.
The Taylor series in the bin width and the continued fraction of the Mills
ratio are the classical ones already used in `stats.distributions` (EQ-DIST-TN-004
and EQ-DIST-TN-005); the combination (mirroring, `expm1` of an argument built
from the width, the ratios `phi(A)/m` from a Mills ratio or the series
instead of `exp(log phi - log m)`) is derived here as EQ-MEAS-DES-137.
Censored and truncated likelihoods are classical (EQ-MEAS-DES-138). The
specification this work package came from is a proposal and is not cited as a
source.

## Audit

References: 40-digit mpmath values of 236 bins stored in
`tests/data/quantized_tail_oracles.json` by
`tools/oracles/generate_quantized_tail_oracles.py` (80 and 110 digits agreeing
to 60, analytic derivatives checked against `mpmath.diff`); the audit scripts
are the ones under the commands below. "Error" is relative unless marked
absolute. "Before" is the code of main `dea6915b`.

| Function | How it forms the bin mass | Far tail (a bin 40 sigma away, saturation bins, underflow) | Digits lost, value and derivative |
| --- | --- | --- | --- |
| `measurement.design.information.quantized.bin_probabilities` / `_bin_arrays`, undithered | `erfc` of arguments mirrored to be non-positive, so no `1 - cdf`; `p = cdf(hi) - cdf(lo)`, derivatives from `phi` differences | bins beyond `9 sigma + q` of the mean are cut by design; a bin with `p <= 1e-300` is dropped (38 sigma at sigma 1, 40 sigma at sigma 0.5); no saturation bins | `p` and `d p/p` 5.2e-14 at 20 sigma, 6.9e-14 at 30 sigma (sigma 1), 1.7e-13 at 30 sigma (sigma 0.5); narrow bin (step 1e-4 sigma, mean 0.3 step from the centre): `p` 7.7e-13, `d_mean/p` 1.7e-8 (a difference of two densities). Not changed: the bin law is a documented 9-sigma truncation. |
| `measurement.design.information.quantized.quantized_score`, undithered | the same bin law for the one observed bin | **raised `ValueError` ("zero probability") for the observed bin at 38, 40 and 1000 sigma** although `log p` is -696, -773 and -499208 | 4.5e-14 at 20 sigma, 6.4e-14 at 36 sigma; a bin of step 1e-6 sigma: `d_mu` 1.3e-6, `d_sigma` 8.9e-12. **Repaired.** |
| same, non-subtractive dither | closed form `sigma/w * sum s_i Psi(x_i)`, `Psi(x) = x Phi(x) + phi(x)` | dropped below `1e-300` (the score raises as above) | `Psi` cancels like `x^2`: `p` 8.8e-14 at 10 sigma, 2.1e-12 at 15 sigma, 1.1e-11 at 20 sigma, 7.5e-12 at 30 sigma, 8.9e-12 at 36 sigma. **Not repaired** (see Consequences). |
| `measurement.design.quantized_gaussian_fisher_information` | `_bin_probability`: differences of `erfc` in a tail, of `erf` across the centre, infinite edges for the end codes | codes within 40 sigma of the mean; the end code's probability is 1.5e-14 off at 20 sigma, 1.4e-13 at 38 sigma (4.6e-308), **`0.0` at 40 sigma** (reported as a zero probability, not as outside the support), absent beyond 40 sigma | information against the 40-digit sums of six converters 2.2e-16 at worst, also for steps 0.005 and 0.01 (the errors of `p` and `dp` cancel in `dp^2/p`); narrow bin `p` 3.5e-13 at 5 sigma for step 1e-3. Unchanged. |
| `measurement.signal.instruments.Quantizer.log_likelihood`, `code_probabilities` | `_log_bin_probability`: logs of upper tails, `log1p(-exp(b - a))`; `log1p(-(tails))` across the centre | no underflow (logs), but beyond 25 sigma the log upper tail is the five-term asymptotic series | **absolute 9.0e-12 at 26 sigma, 2.1e-12 at 30 sigma**; narrow bins: relative 5.4e-12 (step 1e-6 sigma), 5.0e-9 (1e-9), 3.4e-6 (1e-12). **Repaired.** |
| same, a bin whose nearer edge is below 25 and farther edge above | the old route evaluates the series at the farther edge, the narrow bin amplifies it | the first form of the repair looked at the nearer edge only | code 25000 at step 0.001: **3.8e-10 absolute**; code 50000 at step 0.0005: 7.8e-10 (after: 1.8e-15 and 2.2e-14). **Repaired** (the regime tests both edges). |
| `measurement.signal.instruments.Quantizer.fisher_information` | `p` from the line above and `dp` from `phi` differences | codes within 39 sigma | against the 40-digit sums 2.2e-16 at worst (steps 0.005 to 1). Code unchanged; the last bits move through `code_probabilities` (see Decision 3). |
| `measurement.signal.instrument_chain` likelihood | calls `Quantizer.log_likelihood` per sample | as above | inherits the repair; not tested separately. |
| `stats.distributions.Normal.log_cdf`, `log_sf` | repaired in ADR-0352 | finite to 1000 sigma | used here as a parity check of the kernel for half-line bins. |

`inverse.forward.non_gaussian_laws` has a similar interval log mass for
interval-censored laws; it was read, not measured, and is not changed.

## Decision

1. **A kernel, `stats.distributions._interval_mass.log_gaussian_interval_mass`**
   (EQ-MEAS-DES-137), returns `log m` and the derivatives of `log m` in `mu`
   and `sigma` (derivatives of the mass of the bin, never of an integer code)
   for every placement: one tail, straddling the centre, infinite edges, narrow
   and zero-width. The standardized edges are double-double numbers
   (`standardized_double_double`), the interval is mirrored so that
   `A + B >= 0`, and `m = phi(A) T`. `T` is the Taylor series in the width for
   `w (|A| + w) <= 1/2`, `R(A) - R(B) E` with the Mills ratio for a wider bin
   in one tail, and the ratio is `exp(log phi - log m)` only for a wide bin
   that contains the centre (where its relative error is about `A^2/2` ulp beyond 35 standard deviations, below `1e-260` in size). The
   derivatives are `(1 - E)/(sigma T)` and `(A (1 - E) - w E)/(sigma T)` with
   `1 - E = -expm1(-w (A + B)/2)`. A zero-width bin has status `"empty"` and a
   standardized edge beyond `1.8e154` (where `A^2/2` leaves the double range) status `"unrepresentable"` (log mass
   `-inf`, derivatives NaN); a log mass that is only an underflowing
   probability stays a finite log. Refusals: `sigma <= 0`, `lower > upper`, NaN,
   non-finite `mu` or `sigma`.
2. **Public API in `measurement.design.information.quantized_tails`** (experimental, exported from
   `measurement.design`): `log_bin_mass`, `code_log_bin_mass` (midtread code with offset
   and clipped end codes), `censored_log_likelihood` and
   `truncated_log_likelihood`, with the frozen records `LogBinMass` and
   `IntervalLikelihood`. Censored: `sum log P(l <= Y <= u)`, an exact reading
   (`l = u`) contributes the log density. Truncated: every reading minus
   `log P(selection)`; a reading outside the window is refused. The two are
   different functions: they differ by `n log P(selection)` and by `n` times
   its gradient, which the tests assert on closed forms.
3. **Repairs, with a regime and no change outside it.**
   - `measurement.signal.instruments.Quantizer.log_likelihood` and
     `code_probabilities` use the kernel for a bin lying in one tail with an
     edge at least 25 standard deviations out, the nearer one or a finite
     farther one (the old route evaluates its series at either edge; a bin
     from 24.9995 to 25.0005 was off by 3.8e-10), or with standardized
     width `w` such that `w (|nearer edge| + w) <= 1e-2` (the loss of the
     difference route is then 100 times or more). Every other bin goes through
     the old expression; a test replays a frozen copy of the old functions
     over 1300 bins and asserts equality of the bits.
   - `measurement.design.information.quantized.quantized_score` uses the kernel for an
     undithered observed bin whose nearer edge is at least 10 in magnitude or
     whose width satisfies the same narrow criterion; a test replays the old
     expression from the public bin law and asserts bit equality over the
     other bins. The dithered scores are untouched.
   - The code of `fisher_information` is not changed, but it and every function
     built on `code_probabilities` (`reading_moments`, the quantized chain
     methods, `quantized_code_law`, `chain_quantized_*`) move in their last bits
     inside the regime: `Quantizer(step=0.01).fisher_information(0.3, 1.0)` is
     0.9999916667361105 before (correctly rounded; mpmath 0.99999166673611053)
     and 0.9999916667361104 after, 1 ulp worse. Against the stored sums it is
     2.2e-16 or better before and after, because the errors of `p` and `dp` in
     a narrow bin cancel in `dp^2/p`.
4. **Thresholds are not theorems.** 25 is the old route's own switch to its
   five-term series, whose error is 9.8e-12 there, 6.6e-12 at 26 and 1.2e-12 at
   31 (it is worst at the switch, not above 1e-12 only beyond it); 10 for the
   score is where the direct route has lost about two digits (1e-14); `1e-2`
   is the narrow criterion at which the loss of the old route reaches a factor
   of 100. Just outside the regimes the old route is therefore not a few ulp
   off: absolute log mass 2.2e-13 (nearer edge 10), 2.6e-12 (20) and 7.7e-12
   (24) at standardized width `1.1e-2/near`, and the score 4.0e-13 relative at
   a nearer edge of 9. Those errors are kept by design (bit identity outside
   the regime); widening the narrow criterion would shrink them.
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
- Not covered: a truncation window beyond 1.8e154 standard deviations gives
  `-inf` with status `unrepresentable` although the conditional likelihood is
  finite; `d_sigma` is `inf` with status `ok` when the true value exceeds the
  largest double (sigma near 1e-302); `standardized_double_double` returns NaN
  on overflow (`Normal(0, 1e-10).log_sf(1e308)` is NaN on base and now), which
  the kernel avoids by its own overflow handling; `code_log_bin_mass` refuses
  numpy integers (unlike `Quantizer.log_likelihood`).
- The derivative `d_mu` of a bin whose edges are symmetric about `mu` is a
  zero crossing: the relative error is not meaningful there (an absolute
  3e-16 in the one stored case), the tests treat it as such.
- Speed: `Quantizer(step=1e-3).code_probabilities(0.0, 1.0)` (78003 codes, 48003
  of them in the regime: about 20000 near the centre and 28000 beyond 25 sigma)
  takes 0.24 s on base and 0.55 s now, `fisher_information` 0.39 s and 0.70 s
  (best of four, Python 3.12, Windows). Before the review fixes it was 0.57 s
  and 0.83 s; the call without derivatives, the single standardization of the
  anchor edge and the early series exit brought it down. What remains is the
  Taylor series (about 7 microseconds a bin against 2.5 for the old
  expression). A step of 1e-3 sigma is the extreme case; steps from 0.01 up
  have fewer codes in the regime.
- The kernel costs about 11 microseconds for a far bin and 7 for a bin around
  the centre (Python 3.12, Windows, 20000 calls each); the repaired routes use
  it only in the regimes above.
- Python 3.11 compatible; no numpy or scipy in the code or the tests.

## Verification evidence

Commands run in the worktree with `PYTHONPATH="src;tests"`:

- `python tools/oracles/generate_quantized_tail_oracles.py` wrote 236 records
  and 6 information sums (about 15 s).
- Kernel against the stored references over the 236 bins: largest relative
  error 2.2e-16 (log mass), 5.5e-16 (`d_mu`) and 6.8e-16 (`d_sigma`), not
  counting the two zero-crossing and the A = -40 centre-branch records (5.0e-14,
  see Decision 1); the oracle generator now also covers the wide, extreme-scale
  and far-edge bins of the review (`(0, 1)` at sigma 1e-300, `(5, 1e308)`,
  `(-1e308, 1e308)`, a scale of 1e-160, codes 25000 and 50000 at steps 0.001 and
  0.0005).
- `python -m pytest tests/test_quantized_tails.py -q -p no:cacheprovider`:
  26 passed. Run against the first commit of this work (`ae81a1fb`): 4 failed
  (`test_every_stored_record`, `test_wide_bins_and_extreme_scales`,
  `test_instrument_overflowing_standardized_edge`,
  `test_instrument_far_edge_beyond_25`). Run against the code before this work
  (`dea6915b` sources for `instruments.py` and `quantized_information.py`): 3
  failed (`test_score_narrow_bins`,
  `test_score_far_bins_where_the_probability_underflows`,
  `test_instrument_log_likelihood_far_and_narrow`) among the original 23.
- The test files `test_quantized_tails`, `test_measurement_instruments`,
  `test_measurement_instrument_chain_{estimation,ext,inference,influence}` and
  `test_measurement_design_ext`: Python 3.12 Windows 214 passed (with
  `rounded_aging` and `design_quantized_ar1_information`), 3.11.15 Windows 191
  tests OK, `python:3.12-slim` Docker 173 tests OK.
- Repaired-route numbers (after, from the same scripts): instrument log
  likelihood at 26 sigma absolute 1.0e-14 (before 9.0e-12), step 1e-6 sigma
  4.7e-18, 1e-9 sigma 2.8e-17, 1e-12 sigma 1.0e-17 (before 5.4e-12, 5.0e-9,
  3.4e-6); `quantized_score` at 20 to 1000 sigma 3.0e-16 or better (before
  4.5e-14, 6.4e-14 and `ValueError`), step 1e-6 sigma `d_mu` 1.2e-16 (before
  1.3e-6).
- `python tools/generate_api_reference.py`, then `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py tests/test_quantized_tails.py -q -p no:cacheprovider`: 16 passed (documentation contract, architecture, stability, api reference).
- Neighbouring suites: `tests/test_measurement_instrument_chain*.py`,
  `test_measurement_instruments.py`, `test_measurement_design_ext.py`,
  `test_design_quantized_ar1_information.py` 188 passed;
  13 measurement and design test files that import the quantizer or
  instruments (including `test_measurement_noise_models.py` and
  `test_measurement_protocols.py`) 221 passed.
- `python -m ruff check` and `python -m ruff format` on the files of this
  change: clean; `python -m mypy --strict` on the four source modules: no
  issues.
