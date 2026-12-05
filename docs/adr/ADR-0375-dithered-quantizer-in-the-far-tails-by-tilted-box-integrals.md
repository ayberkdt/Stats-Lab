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
times a number of order one, so the relative rounding error grows like
`eps alpha^2`; the mass is dropped when it is not above `1e-300`. Measured on
the base commit 6edb7b12 for step, width and sigma one, the relative error of
the mass is `3.9e-14` for a bin 15 standard deviations away (about two and a
half digits), `1.6e-11` at 20 (five digits), `4.7e-11` at 30 and `1.6e-10` at
36, and `quantized_score` raises `ValueError` ("the observed bin has zero
probability") from 38 standard deviations on, although the exact log mass is
finite (`-4.99e5` at 1000). The row is right about the raise; five digits are
lost from about 20 standard deviations, not from 15.

## Decision

1. **A positive form of the mass.** The second difference of `Psi` is the
   double integral of the Gaussian density over the dither box, so with the
   bin mirrored to lie below the mean and `alpha = -x1` the distance of the
   nearest corner,
   `p = phi(x1) I0 / W`, `d log p / d mu = -I1 / (sigma I0)` and
   `d log p / d sigma = I2 / (sigma I0)`, where
   `I_j = int_0^Q int_0^W g_j(c) exp(-alpha c - c^2/2) da db`, `c = a + b`,
   `g_0 = 1`, `g_1 = alpha + c`, `g_2 = (alpha + c)^2 - 1`, `Q` and `W` the
   standardized box sides. For `alpha >= 0` the weights are positive and
   nothing cancels; `g_2` has both signs below `alpha = 1`. The formulas are
   derived here (EQ-MEAS-DES-142); the density of the sum of two uniform
   variables is classical, not read.
2. **Evaluation.** `log_dithered_interval_mass` (module
   `stats/distributions/_interval_mass.py`, next to the ADR-0357 kernel) accepts
   every corner. From `alpha = 4` it integrates over `u = alpha c` with the
   trapezoid density of `c`, in composite Kronrod 15-point panels of at most
   three units (the nodes and weights of `numerics.gauss_kronrod`; the seven
   Gauss nodes where the exponential changes by less than `e^0.7` across a
   panel) and an exponential cut at `e^-50` relative to the corner. The
   density is divided by its height (`alpha` times the smaller standardized
   side, or the end of the range when that is smaller), so nothing underflows
   for boxes of standardized size down to `1e-300`; the logarithm of the
   height is added back. Below `alpha = 4`, in front of the mean or beyond it,
   it integrates in `c` itself, divided by the largest value of the integrand
   on the box; the two routes agree to the rounding of the integrals at
   `alpha = 4` (tested). `log phi(x1)` is the ADR-0357 `_log_phi` of a
   double-double `x1`. For `|x1| < 35` the mass is formed directly; beyond it
   the mass is `exp(log_mass)` with the relative error of that exponential.
   Status is `"unrepresentable"` for a nearer corner beyond `1.8e154`, for a
   slope that is not a double (`d_sigma` is about `alpha^2 / sigma`, so beyond
   about `1.3e154` for `sigma = 1`) or a standardized size that is not a
   positive double; the log mass and the slopes are then `-inf` and NaN.
3. **Regime.** `dithered_far_regime` is true for `alpha >= 10` and, for the
   score and the log mass of one code, at every other distance when
   `(1 - e^(-a Q)) (1 - e^(-a W)) <= 1e-2 a^2` with `a = max(alpha, 1)`
   (estimated loss of the closed form of two digits or more). Below `alpha =
   1` this test depends on `Q` and `W` only, so a mean moving past a narrow
   bin crosses no switch; an earlier version switched at `alpha = 4` and made
   the log likelihood non-monotone in the mean there (the jump was `1.8e-11`
   for a box of a hundredth of a standard deviation and `1.1e-4` for `1e-6`).
   Every other bin keeps the closed form bit for bit. The bin law of
   `bin_probabilities` uses `alpha >= 10` only: for fine quantizers it holds
   thousands of bins nearer than ten standard deviations, and the box
   integrals there made the law 25 to 100 times slower with no change in the
   information.
4. **Routes.** `quantized_score` for a non-subtractive dither calls the kernel
   in the regime and raises `ValueError` ("the log probability of the observed
   bin or its slopes are not representable as doubles") when the status is
   unrepresentable. `bin_probabilities` takes the mass and the two derivatives
   from the kernel in its regime and drops, without calling it, a bin whose
   mass is bounded by `1e-300` (`p <= phi(alpha) / alpha`, derived here: every
   `phi(x1 - a - b)` is at most `phi(x1) exp(-alpha a)`). New public function
   `quantizer_log_bin_mass(code, mu, sigma, quantizer)` in
   `measurement/design/information/quantized_tails.py` returns a `LogBinMass` for the undithered and the
   non-subtractive quantizer (the subtractive one is refused; an undithered
   code is `code_log_bin_mass`). It is experimental. `quantized_tails` now
   imports `quantized_information`; the layer map is unchanged.
5. **The information skips bins that cannot matter.**
   `quantized_point_information` reads a far dithered bin with the closed form
   when the error it could put into the matrix is at most `1e-24 / sigma^2`:
   `1e3 eps a^2 phi(a) (a^2 + 5)^2 / a`. The factor `phi(a) (a^2 + 5)^2 / a`
   bounds the contribution of the bin to every entry (the mass is at most
   `phi(a)/a`; `|d log p / d mu| sigma` is at most `a + 2/a` and `|d log p / d
   sigma| sigma` at most `a^2 + 5`, because the tilted weight of the box is
   stochastically below a Gamma(2) variable of rate `a`; derived here and
   tested against every stored bin). The factor `1e3 eps a^2` bounds the
   relative error of the closed form; it is an envelope of the measured errors
   (`9.3e-13` at 9.7 and `1.6e-10` at 36 standard deviations), not a theorem.
   For every converter tried this skips all far bins, so the information costs
   what it cost before. It gives an information within `1e-24 / sigma^2` of
   the all-kernel value, which is below `1e-16` of any entry above
   `1e-8 / sigma^2`; a converter with a step far above the standard deviation
   can have smaller entries, and the bound is not relative there.
6. **Reference data.** `tools/oracles/generate_dithered_tail_oracles.py`
   computes the mass and the two log slopes at 40 digits with mpmath from the
   `Psi` closed form of EQ-MEAS-DES-131 at a working precision doubled until
   two precisions agree to 50 digits (bins above the mean are reflected so
   that every argument is negative), checks the mass against a Gauss-Legendre
   quadrature on every fourth record whose box is small enough, and checks the
   slopes against `mpmath.diff` of the same closed form (a numerical
   derivative, not a second route); it also computes the information of six
   converters by exact sums. The output is `tests/data/dithered_tail_oracles.json`
   (538 records, 6 information rows), registered as `TAIL-DITHER-01` in the
   oracle registry.

The thresholds 4, 10, 35 and `1e-2` are not theorems.

## Consequences

- Mass, log mass, `d / d mu` and `d / d sigma` of a dithered bin in the regime
  and the score of an observed bin in it are accurate to a few `1e-16` (see
  the table of verification evidence) out to `1e100` standard deviations, and
  `quantized_score` no longer raises for a bin whose log mass and slopes are
  doubles. Outside the regime the values are those of the closed form and are
  off by up to `9.3e-13` (a wide bin between four and ten standard deviations,
  measured at `mu = 0.3`, `sigma = 1`, step and width one, bin 11), which is
  about 45 times `eps / I0`, the model first assumed for the thresholds.
- At the edges of the regime (ten standard deviations for a wide box, the edge
  of the narrow-box rule) the log mass jumps by up to `9e-13` and the slope by
  up to `9e-13` relative (seven edges measured by bisection); the narrow-box
  rule has no edge in the distance. A finite-difference check of the score
  across such an edge sees that jump.
- Behaviour changes, each a repair of a measured defect: the mass and slopes of
  far bins change in their digits; `quantized_score` of a bin 38 standard
  deviations or more out returns a score instead of raising; the score of a
  narrow bin nearer than ten standard deviations is now accurate (it lost
  `eps / (Q W)`); the information of the dithered quantizer is unchanged to
  `1.5e-15`.
- Cost. One kernel call took 170 to 200 microseconds for a box of one step at
  40 and at 1000 standard deviations, 20 microseconds for a narrow box near
  the mean and 170 microseconds for the stored 1e100 record with `w = 1e90`
  (best of five runs of 200 calls, Windows 11 and Python 3.12, no other
  test or generator running; the first version needed 1.6 milliseconds for that record because its cut
  grew with the box size, and nothing in the accuracy needed it).
  `quantized_point_information` before the skip of item 5 took 0.8 to 1.2
  milliseconds where the base took 0.06 to 0.2 for coarse converters
  (`(mu, sigma, q, w)` = `(0, 0.05, 1, 1)`: 0.815 against 0.06 ms;
  `(0, 1, 12, 12)`: 0.789 against 0.06; `(0, 0.3, 0.5, 2)`: 1.2 against 0.2);
  with it, it takes what the base took (`(0, 0.05, 1, 1)`: 0.055 ms against
  0.055; `(0, 1, 12, 12)`: 0.07 against 0.06; the fine converter
  `q = w = 0.01`: 15.6 against 15.2 ms). `bin_probabilities` still pays one kernel call per far bin with
  mass above `1e-300`.
- Not covered: a wide box nearer than ten standard deviations keeps the
  closed-form loss; the bin law keeps its cut at nine standard deviations plus
  the box and drops bins whose mass is not above `1e-300`; beyond 35 standard
  deviations the mass carries the error of the exponential of the log mass
  (`1.4e-13` worst against references); for `alpha` below one the slope
  `d_sigma` has a weight of both signs and loses about `eps` over the net
  value (`2.4e-13` for a box of 1e-3 and a dither of width 10 with the corner
  at the mean); no end codes exist for this quantizer, so there is no
  saturation bin.

## Verification evidence

Commands run in the repository root with `PYTHONPATH="src;tests"`.

- Reproduction on the base (the source of commit 6edb7b12 loaded in place of
  the working source): `python -m pytest tests/test_dithered_tails.py -k
  DefectOnTheBase`: `test_score_of_a_far_observed_bin_exists` fails with
  `ValueError: the observed bin has zero probability`;
  `test_bin_law_far_from_the_mean_has_the_stored_masses` fails with a relative
  error `2.94e-11` against the limit; `test_the_stated_losses_of_the_old_route`
  passes (it states the measured losses of the closed form and holds before
  and after).
- Kernel against the 538 stored records (corner at least 4 / nearer): log mass
  `2.3e-16` / `4.8e-16`, `d / d mu` `8.2e-16` / `1.8e-15`, `d / d sigma`
  `8.5e-16` / `2.4e-13`, mass `1.4e-13` / `4.4e-16`. Routes in the regime:
  `quantizer_log_bin_mass` `2.2e-16`, `8.2e-16`, `8.5e-16`; `quantized_score`
  `8.2e-16`, `8.5e-16`. Information of six converters against the stored sums:
  at most `1.5e-15`. The law against the 18 stored far bins: at most `4.7e-16`
  below 35 standard deviations.
- Tests: `python -m pytest tests/test_dithered_tails.py -q -p no:cacheprovider`:
  32 passed, 15 subtests passed. Python 3.11.15 (`python -m unittest
  test_dithered_tails`): 32 tests, OK. The tests cover the references on both
  sides, narrow and wide boxes, a dither of one step, log-space sums over all
  codes and over the far bins alone, the zero mean of both score components,
  the largest representable distances, boxes of standardized size `1e-170`,
  continuity at `alpha = 4`, monotonicity of the log likelihood across it, the
  jump at the edges of the regime, the bounds behind item 5, and that the
  information calls the kernel for no bin of a coarse converter.
- Outside the regime the results equal the closed form of the base: the bin
  law bit for bit against a frozen copy of it (same process, same C library),
  and stored `float.hex` values of the base `bin_probabilities` and
  `quantized_score` within `8 eps (1 + a^2 + 1 / (Q W))` (`a` the distance of
  the nearer corner, `Q` and `W` the standardized box side and dither width),
  because `erfc` and `exp` of the C library may differ by an ulp between
  platforms and the closed form multiplies that by about `a^2` and `1 / (Q W)`
  (a Linux run of the first version, with `a^2` alone, differed by `5.5e-14`
  for a box of a tenth of a standard deviation); no hash of a floating-point value is used.
