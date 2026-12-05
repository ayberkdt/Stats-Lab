# Engineering uncertainty theorems in Lean 4

Date: 2026-12-05. Lean `v4.33.1`, Mathlib `v4.33.1`. Sources:
`formal/StatsLabFormal/{KalmanUpdate, KalmanScalarRiccati, SamplingTrig, SparseRecovery,
MaterialsBounds, ReliabilityCantelli, OrbitMeanMotion, EntryBallistic}.lean`. Numerical
cross-check against the library: `formal/scripts/check_engineering_theorems.py`. Decision
record: ADR-0396.

## 1. Purpose and status

These are known results. They were formalised for three reasons:
- to practise formalising statements with an engineering meaning;
- to make the hypotheses behind formulas the library uses explicit;
- to tie each statement to library code or to a numerical check.

No statement here is claimed to be new mathematics. §4 records, per item, whether a
formalisation in any proof assistant was found.

Every theorem below is proved in Lean with no `sorry`. `formal/AxiomAudit.lean` prints
the axioms each main theorem uses: the standard `propext`, `Classical.choice` and
`Quot.sound`.

## 2. What is proved, and what it means in practice

| File | Main statements | Engineering reading | Library link |
|---|---|---|---|
| `KalmanUpdate` | `joseph_posSemidef`, `joseph_eq_completed_square`, `gain_optimal`, `trace_gain_le`, `joseph_gain`, `update_decreases` | The Joseph-form covariance is PSD for any gain, so it survives a rounded or suboptimal gain. The Kalman gain minimises the error covariance in the Loewner order among all linear gains. A measurement update never increases the variance of any linear functional of the state. | `filtering.kalman.linear_gaussian_update` uses the Joseph form ([EQ-FILT-KF-003]); the script checks it against the short form of `joseph_gain` |
| `KalmanScalarRiccati` | `posterior_inv`, `posterior_le_min`, `riccati_contract`, `riccati_steady`, `steady_unique`, `riccati_iterate_dist`, `tendsto_steady` | Random-walk filter: the variance converges to `(Q + √(Q² + 4QR))/2` from any start, with error ratio at most `(R/(Q+R))²` per step. This is how fast the filter forgets a wrong initial variance. | — |
| `SamplingTrig` | `trigPoly_eq_zero`, `trigPoly_eq_of_uniform`, `trigPoly_uniform_sharp`, `cos_alias`, `cos_fold` | Periodic Nyquist rate: harmonics up to `d` are fixed by `2d + 1` samples per period, at any distinct angles. `2d` uniform samples are not enough. Aliasing and folding at sampling rate `fs`. | — |
| `SparseRecovery` | `uncertainty`, `uncertainty_sum`, `dft_isometry`, `donoho_stark`, `sparse_unique`, `kernel_eq_zero_of_coherence`, `sparse_unique_of_coherence` | A signal and its spectrum cannot both be sparse: `|supp x| · |supp x̂| ≥ N`, attained by a Dirac comb. A `k`-sparse source is identifiable from `A x` when the spark exceeds `2k`, or when `(2k − 1) μ < 1` for unit columns of coherence `μ`. | — |
| `MaterialsBounds` | `reuss_le_voigt`, `two_phase_gap`, `bounds_of_interval`, `survival_series`, `survival_scale`, `survival_strengthQuantile`, `strengthQuantile_ratio` | Interval moduli give an interval for the composite estimate. Weakest link: the strength at any survival probability scales as `(V₂/V₁)^(1/m)` between volumes, the rule used to transfer coupon data to a component. | — |
| `ReliabilityCantelli` | `cantelli`, `failure_le_of_reliability_index` | For any distribution of the safety margin, `P_f ≤ 1/(1 + β²)` with the Cornell index `β`. At `β = 3` the bound is `0.1`, against `1.35e-3` for a Gaussian margin. The Gaussian figure is an assumption, not a guarantee. | — |
| `OrbitMeanMotion` | `hasDerivAt_meanMotion`, `meanMotion_convexOn`, `meanMotion_tangent_le`, `meanMotion_jensen`, `hasDerivAt_sma_radius`, `hasDerivAt_sma_speed`, `kepler_existsUnique`, `kepler_abs_sub_le`, `kepler_inverse_lipschitz` | Linear along-track drift rate `−(3/2)(n/a) δa`. Mean motion is convex, so the ensemble-mean mean motion exceeds the mean motion of the mean orbit; a linear propagation misses this along-track bias. Kepler's equation has one root, bracketed by `|E − M| ≤ e`, and the error amplification is at most `1/(1 − e)`. | `aerospace.orbit_uncertainty.semi_major_axis_gradient` (radius and speed components) |
| `EntryBallistic` | `hasDerivAt_velocity`, `decel_eq`, `decel_le`, `decel_peak`, `velocity_peak`, `decel_eq_peak_iff`, `peakAltitude_sub`, `heatFlux_le`, `heatFlux_peak` | Allen–Eggers: the peak deceleration `V_E² sin γ / (2 e H)` and the speed at the peak do not depend on the ballistic coefficient. Its uncertainty only moves the peak, by `H log(β₁/β₂)`. The heat-flux peak lies `H log 3` higher and scales as `√β`. | `aerospace.entry.AllenEggersEntry` ([EQ-AERO-ENTRY-004]); the script checks independence of `β`, the shift, the heat-flux offset and a grid search |

## 3. Hypotheses that matter

- **Kalman.**
  - Over `ℝ`, with `P` PSD and `R` positive definite.
  - The completed square needs only `Pᵀ = P`, `Rᵀ = R` and an invertible `S`.
  - Nothing assumes Gaussian noise: the statements concern second moments of any linear estimator.
- **Scalar Riccati.**
  - Measurement scale 1; a scale `h` reduces to `R/h²`.
  - The contraction holds on `[Q, ∞)`. At `P = 0` the derivative is 1, so there is no global contraction constant on `[0, ∞)`.
  - Convergence for `Q = 0` is not covered: it is sub-geometric.
- **Sampling.** Finite harmonic content is assumed. The Whittaker–Shannon theorem for band-limited functions on `ℝ` is not proved. The Lean evaluation benchmark lists it as an open problem: <https://lean-lang.org/eval/problems/nyquist_shannon_sampling/> (read 2026-12-05).
- **Uncertainty.**
  - `U` is any norm-preserving matrix and `μ` bounds its entries.
  - Tao's prime-order bound `|supp f| + |supp f̂| ≥ p + 1` is not formalised; it needs Chebotarev's theorem on DFT minors.
- **Composite bounds.**
  - The theorems concern the Voigt and Reuss estimates themselves.
  - Hill's theorem, that the effective modulus lies between them, is cited, not proved.
- **Weibull.**
  - The survival law of each volume is the hypothesis, in the form `exp(−(V/V₀)(σ/σ₀)^m)`.
  - The weakest-link limit itself is not derived.
- **Cantelli.** `X ∈ L²` on a probability space. The failure bound needs `E M > 0` and `Var M > 0`.
- **Orbit.**
  - Two-body mean motion.
  - The Jensen statement holds for any weights `w ≥ 0` summing to one, such as a positive cubature rule or an ensemble.
  - The sma derivatives are partial derivatives in `r = |r|` and `v = |v|`, not the full 6-D gradient.
- **Entry.**
  - The Allen–Eggers assumptions: straight-line flight, no gravity, no lift, exponential atmosphere, constant `β`.
  - The peak lies above ground only if `ρ₀ H ≥ β sin γ`. The formulas hold for every real altitude.

## 4. Literature and earlier formalisations

Read status:
- "read": the page was opened.
- "snippet": only search-result text was seen.
- "citation": known by reference only.

The searches used one or two queries per item (haiku agent, 2026-12-05), so "none found" is weak evidence.

| Item | Classical source (status) | Formalisation found |
|---|---|---|
| Joseph form, gain optimality | Kalman 1960 [REF-KALMAN-1960]; Joseph form in [REF-SIMON-2006] ch. 5 (citation) | An incomplete ACL2 Kalman formalisation (Gamboa, Cowles, Van Baalen, ACL2 Workshop 2003; snippet). Nothing found in Lean, Coq or Isabelle. |
| Scalar Riccati convergence | Textbook (snippet: TU Berlin course notes) | None found |
| Donoho–Stark | Donoho and Stark, SIAM J. Appl. Math. 49(3), 906–931, 1989 (snippet) | **Mathlib PR #41258** (open, opened July 2026, labels `awaiting-author` and `LLM-generated`): the support uncertainty principle in `Analysis/Fourier/FiniteAbelian` (PR list page read, 2026-12-05; the diff was not read). Found after this note was first written. |
| Coherence uncertainty principle | Elad and Bruckstein, IEEE Trans. Inf. Theory 48(9), 2558–2567, 2002 (snippet); Donoho and Huo 2001 (citation) | None found |
| Tao's prime-order bound (not formalised here) | Tao, arXiv math/0308286 (abstract read) | None found |
| Sparse uniqueness (spark) | Donoho and Elad, PNAS 100(5), 2197–2202, 2003 (snippet) | None found |
| Coherence bound for uniqueness | Usually attributed to Donoho–Elad 2003 and Gribonval–Nielsen 2003 (citation; the bound itself was not found in a read source) | None found |
| Periodic sampling, `2d + 1` samples | Classical (citation) | None found; Mathlib lacks the Shannon theorem (read, link in §3) |
| Cantelli | Cantelli 1928–1929 (citation; year not verified) | **Isabelle AFP**, `Concentration_Inequalities/Cantelli_Inequality` (read): the same statement. No Mathlib lemma was found. |
| Voigt–Reuss, Weibull | Hill 1952; Weibull 1951 (citation) | None found |
| Kepler's equation | Classical (snippet: arXiv 1609.00915) | A Lean blueprint on Kepler's laws without this lemma (read) |
| Allen–Eggers | [REF-ALLEN-EGGERS-1958] | None found |

Cantelli is therefore already formalised in Isabelle. Here it was formalised again in
Lean, and the reliability-index corollary is added. Donoho–Stark is pending in Mathlib
(PR #41258). For the other items no formalisation was found in the searches made.

## 5. Checking

```
MATHLIB_PACKAGES=/path/to/.lake/packages formal/check.sh StatsLabFormal/KalmanUpdate.lean ...
MATHLIB_PACKAGES=/path/to/.lake/packages formal/check.sh AxiomAudit.lean
PYTHONPATH=src python formal/scripts/check_engineering_theorems.py
```

The script output on 2026-12-05 (20 checks, all pass) includes:
- the library's Joseph-form update agrees with the short form `P − P Hᵀ S⁻¹ H P`;
- over 200 random gains, the smallest eigenvalue of `joseph(K) − joseph(K*)` is `−3.4e-14`, i.e. zero to rounding;
- the Dirac comb with `N = 36` and spacing 6 gives `6 · 6 = 36`;
- `AllenEggersEntry` gives the peak 491.493 m/s² for `β = 50, 200, 800`;
- moving `β` from 50 to 200 moves the peak by `−9981.3 m` (`= H log(1/4)`), and the heat-flux peak lies 7910.0 m (`H log 3`) above the deceleration peak.

## 6. Possible next steps

- The Whittaker–Shannon theorem on `ℝ` from Mathlib's Fourier inversion and Poisson
  summation: listed as open by the Lean evaluation benchmark.
- Tao's prime-order uncertainty principle (Chebotarev's lemma).
- The matrix discrete Riccati equation: monotonicity and convergence under
  detectability and stabilisability.
- The full 6-D semi-major-axis gradient and the second-order along-track bias
  `(15/8)(n/a²) Var a` per unit time (the second-order term behind `meanMotion_jensen`).

## 7. Literature scan of follow-up candidates (2026-12-05)

Three haiku agents searched the web and one more opened the key pages. Read status is
given per item. "Not found" means not found in these searches, with roughly ten
queries per topic; it is not evidence of absence. Mathlib was checked in the local
v4.33.1 copy (grep) and in the public mathlib4 pull-request list; the Zulip archive
search and the Isabelle AFP index could not be queried.

| Candidate | What was found | Read status | Consequence |
|:---|:---|:---|:---|
| Chebotarev's lemma and Tao's prime-order bound `\|supp f\| + \|supp f̂\| ≥ p + 1` | No formalisation found in any proof assistant searched. Mathlib PR #41258 adds Donoho–Stark on finite abelian groups, the product bound that Tao's result sharpens for prime order. | Tao abstract read; mathlib4 PR list read; other formal libraries snippet only | Most likely first formalisation among the candidates. It would build on PR #41258 if that PR is merged. |
| Kadec 1/4 theorem, Paley–Wiener stability | No formalisation found | Snippets only | Needs Riesz-basis theory first; larger project. |
| Whittaker–Shannon on `ℝ` | Listed as open by the Lean evaluation benchmark; no proof in another system found | Benchmark page read | Unchanged from §6. |
| A-priori error bound for Gauss–Hermite or sigma-point estimates of propagated orbit moments or Pc | Not found. Karvonen and Särkkä (arXiv:2503.21643) bound the Wasserstein distance of the exact Gaussian filter and state that numerical integration error is not taken into account; no orbit example. Arzelier and Bréhard (ARITH 2024) bound rounding error of a Pc series, not quadrature truncation. | Karvonen–Särkkä HTML partly read (first 40 k characters verbatim, rest summarised); Arzelier–Bréhard snippet | Open as far as these searches show. |
| Semi-major-axis direction for orbit uncertainty | Kulik and LeGrand (arXiv:2412.00343): in their two-body example the second-order stretching criterion picks the semi-major-axis direction for Gaussian-mixture splitting. Quadrature along it was not confirmed. | HTML partly read; the semi-major-axis statement comes from the summarised part | The direction itself is known; ADR-0395's narrower claim (Gauss–Hermite on that direction times a positive complement rule) stays "not found". |
| Second-order mean-motion bias `(15/8)(n/a²) Var a`, with a remainder bound | Not found. Jorgensen and Rothrock (SPIE 2008) discuss bias from nonlinear maps in general. | Snippets only | The term is a two-line Taylor computation and probably appears in unindexed sources; a value as a result is doubtful, a Lean proof with remainder is feasible. |
| Sharp `P_f` bound with a known resistance distribution and a load known by mean and variance | Not found as a reliability result. Kanno (arXiv:2106.08490) treats mean and covariance uncertainty for all inputs. The general moment-problem method (Richter, Isii, Karlin–Studden, Bertsimas–Popescu) yields the bound directly: `P_f = E[F_R(S)]`, maximised over laws of `S` with two fixed moments, with an extremal law of at most three atoms. | Kanno abstract read; classical sources snippet or citation only | A routine application of a known method; low value as a new result. |
