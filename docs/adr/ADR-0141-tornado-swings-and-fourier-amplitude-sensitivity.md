# ADR-0141 — Tornado swings and Fourier amplitude sensitivity testing

- Status: Accepted
- Date: 2026-11-24
- Extends: ADR-0065 (sensitivity intervals), ADR-0098 (figure-set contract)

## Context

The sensitivity package has Sobol, Morris, DGSM, Shapley, HSIC, regression and
Borgonovo indices but two common tools were missing. Design reviews show
one-at-a-time swings as a tornado chart, and the Fourier amplitude sensitivity
test (FAST) is the classical cheap estimator of first-order and total
variance-based indices: its cost is `d R N` runs for the extended method and
`R N` for the random balance variant, with no pick-freeze matrices.

## Decision

1. **Tornado data, `uq.sensitivity.tornado`.** `tornado_analysis(model, quantity,
   low=0.1, high=0.9, baseline="median", values=None)` moves each input alone
   to its low and high marginal quantile around a baseline (median, mean, or
   a point) and records, per input, both outputs, the swing, its sign and the
   share `(Delta/2)^2 / sum` ([EQ-SENS-TORNADO-001]). Bars are sorted by
   absolute swing with ties in input order. `values={"name": (low, high)}`
   and the plain-function entry `tornado_function(function, low, base, high)`
   cover inputs known as ranges. The docstrings say first what a tornado
   chart cannot show: interactions, dependence, non-monotone responses.
2. **Dependent inputs are refused.** A joint law with a non-identity copula
   raises `ValueError`. The alternative was to document the scenario meaning
   ("input `i` at its marginal quantile, the others at their marginal
   medians"). It was rejected because that point is not a plausible draw of
   the law and the swing would be read as an effect under the law; the
   conditional alternative (move `i`, set the others at their conditional
   median) changes what the baseline is for every input and has no
   established chart convention. A user who wants a scenario tornado of a
   dependent model passes the scenario values to `tornado_function`, where
   the intent is explicit.
3. **Non-monotonicity flag, [EQ-SENS-TORNADO-002].** The baseline output is
   the third point of every one-at-a-time segment; if it lies outside the
   interval of the two end outputs the response has an extremum between the
   ends (intermediate-value argument). It costs nothing, flags `x^2`, and
   misses S-shaped responses, which the docstring says. The flag is withheld
   (`bracketed=False`) when the baseline is outside the end values, as a mean
   beyond the high quantile of a skewed law can be. Shares are `nan`, not
   zero, when every swing is zero.
4. **Extended FAST, `uq.sensitivity.fast`.** Search curve
   `u_k = 1/2 + arcsin(sin(omega_k s + phi_k)) / pi` mapped to each marginal
   through its quantile function ([EQ-SENS-FAST-001]); per input one curve
   with `omega_max = (N - 1) // (2 M)` for that input and a low-frequency set
   for the others; `S_i` from the harmonics `p omega_max`, `p <= M`, and
   `S_Ti = 1 - V_(-i) / V` from the spectrum up to `omega_max / 2`
   ([EQ-SENS-FAST-002]); `V` is the population variance of the curve outputs
   (Parseval on an odd grid, so no high-frequency sum is needed). Random
   phases `phi_k` are redrawn for each of `R >= 2` resamples; the reported
   spread is the standard error of the mean over resamples. The interference
   factor `M` is a parameter (default 4).
5. **Sample-size rule, [EQ-SENS-FAST-003].** `N` odd, `N >= 2 M omega_max + 1`
   (Nyquist), complementary frequencies distinct integers up to
   `omega_max / (2 M)`. The library adds a rule that is its own and was found
   by experiment: for `d >= 3` neighbouring low frequencies are at least two
   apart. With the pair (1, 2) the largest Ishigami first-order error over
   twenty seeds (three resamples, `M = 4`) was 0.18 at `N = 129`, 193 and 385
   alike; with (1, 3) it was 0.03 (0.04 at `N = 129`). The phase-resampling
   spread does not reveal this bias. (A first, shorter run gave errors up to
   0.10 for (1, 2) and 0.02 for (1, 3); the figures above supersede it.)
   Together this gives
   `N >= 4 M^2 max(2 d - 3, 1) + 1`, exposed as `fast_sample_size(d, M)`;
   shorter curves are refused with the required size in the message. A
   second experiment showed that at fixed `M` the estimate does not change
   with a longer curve (equal to within 0.001 for `N = 513, 1025, 2049`
   at `M = 4`: the first-order index of `x1` is 0.311, 0.310, 0.310): the truncation error at `M` harmonics dominates, so the
   documentation tells users to raise `M`, not `N`. Ishigami at `M = 8`
   gives indices within about 0.01 of the analytic values.
6. **Random balance design, [EQ-SENS-RBD-001], [EQ-SENS-RBD-002].** One
   sample of `N` odd points: every input follows `tau(s_j)`, `tau(s) = 1/2 +
   arcsin(sin s) / pi`, in its own random order; for input `i` the output is
   re-sorted to the grid order and the power of harmonics `1 .. M` over `V`
   is `S_i^raw`. The bias correction of Tissot and Prieur
   `S = (S^raw - lambda) / (1 - lambda)`, `lambda = 2 M / N`, is on by
   default; the result keeps the raw means (`raw`) so the bias is visible. It
   is derived from the white-noise argument `E|c_m|^2 = |c_m^true|^2 +
   V_(-i) / N` and the tests check the prediction `E S^raw = lambda` for an
   inactive input and the exact algebra between the two means. Only first
   order is offered; RBD-FAST of Tarantola et al. for higher orders (several
   frequencies per permutation group) was left out.
7. **Independence is required.** Model entries raise `ValueError` for a
   non-identity copula with a message naming `shapley_effects`; the plain
   entries take independent marginals by construction.
8. **Plot, `visualization.plot_tornado(result, top=None, ...)`.** Horizontal
   bars sorted by swing on an axis of change from the baseline output, so
   every bar starts at zero and its length is the change it encodes (a bar
   that starts at a non-zero baseline value fails the figure audit's
   zero-origin rule); the baseline value is written on the dashed zero
   reference; each row has a
   solid bar (input at its low value) and a hatched bar (input at its high
   value), so colour is not the only carrier of direction; the input value is
   written at each bar end; `*` marks a non-monotone input; title states the
   largest swing. Colours are the theme's observed and model hues and text is
   at least 9 pt; the result record is the only input, as for the other plots.

## Consequences

- Both estimators are deterministic given the seed. Their accuracy is
  checked against closed forms (additive linear model, product of two
  uniforms with `S = 3/7`, `S_T = 4/7`, the Ishigami function), against the
  library's Sobol estimator within combined standard errors, with the
  allowance for the truncation of the harmonic series stated in the tests.
- FAST does not reach the Sobol estimator's generality: it is exact in the
  limit of many harmonics only for smooth responses, and the sample-size rule
  makes it costly for many inputs (`N` grows linearly with `d`, so the cost
  grows with `d^2 R`). It is cheaper than pick-freeze for `d` up to a few
  tens and a smooth model, and the guide says to compare with
  `sobol_analysis` when the answer matters.
- The tornado chart's swing is not a variance share; the share column is the
  quadratic-sum share of a linear response and the documentation says so.

## Sources and what was left out

- Read in full this session: Tissot and Prieur (2012) (estimator,
  expectation with the noise term, corrected estimator, sample construction);
  the Plischke-Tarantola-Mara slides for the RBD construction.
- Source verification pass. The papers of Saltelli, Tarantola and Chan (1999),
  Cukier et al. (1973) and Tarantola, Gatelli and Mara (2006) could not be
  opened (publisher paywalls; the open repository copy of the last was not
  retrievable), so what the 1999 paper prescribes was checked through two open
  implementations that cite it: the OpenTURNS theory page for extended FAST
  (read in full: curve with random phase `phi_i`, resampling, `omega_i = (N -
  1) / (2 M)`, largest complementary frequency `(N - 1) / (4 M^2)`, the others
  "distributed uniformly between 1 and" it, `M` usually 4 or higher with 4 to
  6 attributed to the paper, a suggested `16 <= omega_i / N_r <= 64` for high
  sample sizes, estimators from harmonics `p omega_i` for `S_i` and from
  frequencies up to `omega_i / 2` for `1 - S_Ti`) and the R package
  `sensitivity`, file `fast99.R` (read in full: the same frequency rule,
  `floor(seq(1, m, length.out = d - 1))` for `m >= d - 1` and a cyclic
  assignment otherwise, the same spectral sums). Comparison with
  `fast_frequencies`: the same set wherever this library accepts the curve
  length (checked for `d` in 3, 4, 6, 8 and `M` in 4, 6 in
  `test_plan_equals_the_published_frequency_rule`), the same harmonic ranges,
  random phases and resampling. Differences: the rule that neighbouring low
  frequencies be two apart, and with it `N >= 4 M^2 max(2 d - 3, 1) + 1`,
  appear in neither description, which accept shorter curves (for example eight
  inputs, `N = 513`, `M = 4`, set `{64; 1, 2, 3, 4, 5, 6, 8}`); the rule stays
  as a conservative addition of this library. The experiment of decision 5
  was repeated afterwards over twenty seeds and is pinned by
  `test_adjacent_low_frequencies_bias_the_ishigami_indices`: with the pair
  (1, 2) the largest Ishigami first-order error is 0.18 at `N = 129`, 193 and
  385 alike, with (1, 3) it is 0.03 (0.04 at `N = 129`, a length below the
  library's own minimum); at `N = 385` (1, 6) and (2, 3) give 0.03 and 0.02
  while (3, 6) gives 0.18; in four inputs (Ishigami and an inert input,
  `N = 641`) (2, 4, 7) errs as much as (1, 2), 0.18, while (1, 4, 8),
  (1, 4, 7) and (1, 5, 9) give 0.03 and (3, 5, 7) 0.006. The test runs twenty
  seeds at `N = 193` and 385. The
  bias therefore comes from one low frequency lying on a harmonic of another
  that the response excites, not from adjacency as such: the rule removes the
  case (1, 2), is neither necessary nor sufficient in general, and a longer
  curve does not cure the bias. The module documents this and points to the
  Sobol estimator as the cross-check. A
  by-product: `fast99` uses zero phases and no resampling, and its output for
  Ishigami with `N = 513`, `M = 4` (run in R 4.6.2 with the package installed
  there) gave a total index of 0.081 for `x2` against the analytic 0.442,
  where this library gave 0.49 (6 resamples); whether the zero phase explains
  the gap was not investigated. The `fast99` first-order sum indexes past the
  spectrum when `2 M omega = N - 1` (odd `N`), so its first-order output was
  not usable as an oracle.
- Confirmed bibliographically only (formulas re-derived, not copied): Cukier
  et al. (1973), Tarantola, Gatelli and Mara (2006), Howard (1988). Whether
  Howard (1988) names tornado diagrams was not verified. Saltelli et al.
  (2008) is cited as already registered.
- Left out: second- and higher-order RBD-FAST, the Plischke EASI estimator
  (which works on any sample), conditional or scenario tornadoes for
  dependent inputs, tornado charts with probability-weighted ends, and the
  interference-free frequency sets of Schaibly and Shuler (the library uses a
  plain integer plan with the spacing rule above).
