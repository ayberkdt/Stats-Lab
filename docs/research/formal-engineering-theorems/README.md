# Engineering uncertainty theorems in Lean 4

Date: 2026-12-05. Lean `v4.33.1`, Mathlib `v4.33.1`. Sources:
`formal/StatsLabFormal/{KalmanUpdate, KalmanScalarRiccati, SamplingTrig, SparseRecovery,
MaterialsBounds, ReliabilityCantelli, OrbitMeanMotion, EntryBallistic}.lean`, and
`ChebotarevUncertainty.lean` (§8). Numerical cross-check against the library:
`formal/scripts/check_engineering_theorems.py`. Decision records: ADR-0396, ADR-0397 (§8).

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
| `KalmanUpdate` | `joseph_posSemidef`, `joseph_eq_completed_square`, `gain_optimal`, `trace_gain_le`, `joseph_gain`, `update_decreases` | The Joseph-form covariance is PSD for any gain, so it survives a rounded or suboptimal gain. The Kalman gain minimises the error covariance in the Loewner order among all linear gains. A measurement update never increases the variance of any linear functional of the state. | `inverse.filtering.kalman.linear_gaussian_update` uses the Joseph form ([EQ-FILT-KF-003]); the script checks it against the short form of `joseph_gain` |
| `KalmanScalarRiccati` | `posterior_inv`, `posterior_le_min`, `riccati_contract`, `riccati_steady`, `steady_unique`, `riccati_iterate_dist`, `tendsto_steady` | Random-walk filter: the variance converges to `(Q + √(Q² + 4QR))/2` from any start, with error ratio at most `(R/(Q+R))²` per step. This is how fast the filter forgets a wrong initial variance. | — |
| `SamplingTrig` | `trigPoly_eq_zero`, `trigPoly_eq_of_uniform`, `trigPoly_uniform_sharp`, `cos_alias`, `cos_fold` | Periodic Nyquist rate: harmonics up to `d` are fixed by `2d + 1` samples per period, at any distinct angles. `2d` uniform samples are not enough. Aliasing and folding at sampling rate `fs`. | — |
| `SparseRecovery` | `uncertainty`, `uncertainty_sum`, `dft_isometry`, `donoho_stark`, `sparse_unique`, `kernel_eq_zero_of_coherence`, `sparse_unique_of_coherence` | A signal and its spectrum cannot both be sparse: `|supp x| · |supp x̂| ≥ N`, attained by a Dirac comb. A `k`-sparse source is identifiable from `A x` when the spark exceeds `2k`, or when `(2k − 1) μ < 1` for unit columns of coherence `μ`. | — |
| `MaterialsBounds` | `reuss_le_voigt`, `two_phase_gap`, `bounds_of_interval`, `survival_series`, `survival_scale`, `survival_strengthQuantile`, `strengthQuantile_ratio` | Interval moduli give an interval for the composite estimate. Weakest link: the strength at any survival probability scales as `(V₂/V₁)^(1/m)` between volumes, the rule used to transfer coupon data to a component. | — |
| `ReliabilityCantelli` | `cantelli`, `failure_le_of_reliability_index` | For any distribution of the safety margin, `P_f ≤ 1/(1 + β²)` with the Cornell index `β`. At `β = 3` the bound is `0.1`, against `1.35e-3` for a Gaussian margin. The Gaussian figure is an assumption, not a guarantee. | — |
| `OrbitMeanMotion` | `hasDerivAt_meanMotion`, `meanMotion_convexOn`, `meanMotion_tangent_le`, `meanMotion_jensen`, `hasDerivAt_sma_radius`, `hasDerivAt_sma_speed`, `kepler_existsUnique`, `kepler_abs_sub_le`, `kepler_inverse_lipschitz` | Linear along-track drift rate `−(3/2)(n/a) δa`. Mean motion is convex, so the ensemble-mean mean motion exceeds the mean motion of the mean orbit; a linear propagation misses this along-track bias. Kepler's equation has one root, bracketed by `|E − M| ≤ e`, and the error amplification is at most `1/(1 − e)`. | `engineering.aerospace.orbit_uncertainty.semi_major_axis_gradient` (radius and speed components) |
| `EntryBallistic` | `hasDerivAt_velocity`, `decel_eq`, `decel_le`, `decel_peak`, `velocity_peak`, `decel_eq_peak_iff`, `peakAltitude_sub`, `heatFlux_le`, `heatFlux_peak` | Allen–Eggers: the peak deceleration `V_E² sin γ / (2 e H)` and the speed at the peak do not depend on the ballistic coefficient. Its uncertainty only moves the peak, by `H log(β₁/β₂)`. The heat-flux peak lies `H log 3` higher and scales as `√β`. | `engineering.aerospace.entry.AllenEggersEntry` ([EQ-AERO-ENTRY-004]); the script checks independence of `β`, the shift, the heat-flux offset and a grid search |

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
  - Tao's prime-order bound `|supp f| + |supp f̂| ≥ p + 1` is proved in `ChebotarevUncertainty.lean` (§8), for prime `p` only.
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
| Chebotarev's theorem; Tao's prime-order bound (§8) | Tao, arXiv math/0308286 (read: arXiv HTML of v6, via a haiku agent, 2026-12-05); Frenkel, arXiv math/0312398 (read: arXiv HTML of v3, via a haiku agent) | None found (§7) |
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
- Tao's prime-order uncertainty principle (Chebotarev's lemma): done, §8.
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
| Chebotarev's lemma and Tao's prime-order bound `\|supp f\| + \|supp f̂\| ≥ p + 1` | No formalisation found in any proof assistant searched. Mathlib PR #41258 adds Donoho–Stark on finite abelian groups, the product bound that Tao's result sharpens for prime order. | Tao abstract read; mathlib4 PR list read; other formal libraries snippet only | Formalised in §8 (ADR-0397) without PR #41258. The claim stays "no formalisation found in a limited search". |
| Kadec 1/4 theorem, Paley–Wiener stability | No formalisation found | Snippets only | Needs Riesz-basis theory first; larger project. |
| Whittaker–Shannon on `ℝ` | Listed as open by the Lean evaluation benchmark; no proof in another system found | Benchmark page read | Unchanged from §6. |
| A-priori error bound for Gauss–Hermite or sigma-point estimates of propagated orbit moments or Pc | Not found. Karvonen and Särkkä (arXiv:2503.21643) bound the Wasserstein distance of the exact Gaussian filter and state that numerical integration error is not taken into account; no orbit example. Arzelier and Bréhard (ARITH 2024) bound rounding error of a Pc series, not quadrature truncation. | Karvonen–Särkkä HTML partly read (first 40 k characters verbatim, rest summarised); Arzelier–Bréhard snippet | Open as far as these searches show. |
| Semi-major-axis direction for orbit uncertainty | Kulik and LeGrand (arXiv:2412.00343): in their two-body example the second-order stretching criterion picks the semi-major-axis direction for Gaussian-mixture splitting. Quadrature along it was not confirmed. | HTML partly read; the semi-major-axis statement comes from the summarised part | The direction itself is known; ADR-0395's narrower claim (Gauss–Hermite on that direction times a positive complement rule) stays "not found". |
| Second-order mean-motion bias `(15/8)(n/a²) Var a`, with a remainder bound | Not found. Jorgensen and Rothrock (SPIE 2008) discuss bias from nonlinear maps in general. | Snippets only | The term is a two-line Taylor computation and probably appears in unindexed sources; a value as a result is doubtful, a Lean proof with remainder is feasible. |
| Sharp `P_f` bound with a known resistance distribution and a load known by mean and variance | Not found as a reliability result. Kanno (arXiv:2106.08490) treats mean and covariance uncertainty for all inputs. The general moment-problem method (Richter, Isii, Karlin–Studden, Bertsimas–Popescu) yields the bound directly: `P_f = E[F_R(S)]`, maximised over laws of `S` with two fixed moments, with an extremal law of at most three atoms. | Kanno abstract read; classical sources snippet or citation only | A routine application of a known method; low value as a new result. |

## 8. Chebotarev's theorem and Tao's prime-order bound (ADR-0397)

Source: `formal/StatsLabFormal/ChebotarevUncertainty.lean` (namespace
`StatsLab.Chebotarev`). Status: route chosen and statements fixed before the proofs
were filled (§8.1–§8.3 record the plan; §8.5 records the outcome).

### 8.1 Statements

`p` is prime (`[Fact p.Prime]`), `ω : ℂ` satisfies `IsPrimitiveRoot ω p`, and
`fourierMatrix p ω = (ω^(j.val · k.val))_{j,k : ZMod p}`. `supp` is
`StatsLab.Sparse.supp` from `SparseRecovery.lean`.

| Lean name | Statement |
|---|---|
| `chebotarev` | for injective `a b : ι → ZMod p`, `det ((fourierMatrix p ω).submatrix a b) ≠ 0` |
| `chebotarev_finset` | for `A B : Finset (ZMod p)` with `A.card = B.card`, the minor with rows `A` and columns `B` (each enumerated by `Finset.equivFin`) is non-zero |
| `det_pow_mul_ne_zero` | `det (ω^(aᵢ bⱼ)) ≠ 0` for natural exponents distinct modulo `p` |
| `tao_uncertainty` | `f ≠ 0 → p + 1 ≤ #supp f + #supp (fourierMatrix p ω *ᵥ f)` |
| `tao_uncertainty_sharp` | `#A + #B = p + 1 → ∃ f, supp f = A ∧ supp (fourierMatrix p ω *ᵥ f) = B` |
| `tao_uncertainty_dft` | the same bound for the unitary DFT `StatsLab.Sparse.dft p` on `Fin p`, the matrix of `donoho_stark` |
| `card_add_card_supp_le`, `exists_supp_eq` | the bound and its sharpness for any square matrix over a field whose square minors are all non-zero (`MinorsNonzero`) |

Any primitive root is allowed, so the sign convention of the transform (`ω` or `ω⁻¹`)
does not matter.

### 8.2 Proof route

Tao's paper proves Chebotarev's lemma (his Lemma 1.3) by dividing
`D(z) = det(z_j^{ξ_k})` by the Vandermonde product, applying the operators
`(z_j d/dz_j)^{j-1}` and evaluating at `(1, …, 1)`. In Lean this needs multivariate
polynomial division and a Leibniz-rule argument about which terms survive. Frenkel's
proof needs only one-variable polynomials and was chosen instead, with one change: his
Lemma 2 (a root multiplicity at `a ≠ 0` is below the number of non-zero coefficients,
by induction on the degree) is replaced by Tao's operator `x d/dx`, which turns the
divisibility into a Vandermonde system.

1. **Abstract descent** (`det_ne_zero_of_residue`). `R` is a domain with
   `WfDvdMonoid R`, `φ : R →+* k` a map to a field with `φ ζ = 1`, and `π ≠ 0` a
   non-unit with `ker φ ⊆ (π)`. A vanishing minor gives a kernel vector `c`
   (`Matrix.exists_mulVec_eq_zero_iff`), so `f = Σ cⱼ X^{bⱼ}` has the `n` distinct
   roots `ζ^{aᵢ}`, the product `Π (X − ζ^{aᵢ})` divides `f`
   (`Multiset.prod_X_sub_C_dvd_iff_le_roots`) and `(X − 1)^n ∣ φ(f)`. For `t < n`,
   `(X d/dX)^t φ(f)` still vanishes at `1` (`pow_sub_one_dvd_derivative_of_pow_dvd`);
   its value there is `Σ φ(cⱼ) bⱼ^t`. The nodes `bⱼ` are distinct in `k`, so the
   Vandermonde matrix is invertible (`det_vandermonde_ne_zero_iff`) and `φ(c) = 0`.
   Then `π` divides every `cⱼ`; dividing gives a smaller kernel vector, and
   well-foundedness of strict divisibility ends the descent.
2. **The cyclotomic ring.** `R = AdjoinRoot (cyclotomic p ℤ)`, `ζ = root`,
   `φ = lift (ℤ → ℤ/p) 1`, well defined because `Φ_p(1) = p`
   (`eval_one_cyclotomic_prime`), and `π = ζ − 1`. For `g ∈ ℤ[X]`,
   `X − 1 ∣ g − g(1)` (`X_sub_C_dvd_sub_C_eval`); with `g = Φ_p` this gives
   `ζ − 1 ∣ p`, hence `ker φ ⊆ (ζ − 1)`. The map `ζ ↦ ω` into `ℂ` is injective
   because `Φ_p` is the minimal polynomial of `ω` over `ℤ`
   (`cyclotomic_eq_minpoly`, `minpoly.isIntegrallyClosed_dvd`); so `R` is a domain,
   `ζ − 1 ≠ 0`, and a non-zero minor in `R` maps to a non-zero minor in `ℂ`. `R` is a
   quotient of `ℤ[X]`, hence Noetherian, hence `WfDvdMonoid`.
3. **Tao's bound.** If `#supp f + #supp f̂ ≤ p`, pick `A' ⊆ (supp f̂)ᶜ` with
   `#A' = #supp f`; the minor with rows `A'` and columns `supp f` maps `f|supp f`
   to zero, so `f = 0`. **Sharpness**: with `#A + #B = p + 1`, the map
   `v ↦ (U v)|Bᶜ` from functions on `A` has a kernel (`#Bᶜ = #A − 1`,
   `LinearMap.ker_ne_bot_of_finrank_lt`); a non-zero kernel element has supports
   inside `A` and `B`, and the bound forces equality. Tao's paper argues the same way
   (bound: contradiction through his Corollary 1.4; sharpness: invertibility of a
   minor meeting `B` in one point).

### 8.3 Feasibility (recorded before filling the proofs)

A Mathlib v4.33.1 probe (`#check` on the local copy) found every ingredient above.
Missing theory was limited to short glue: the `x d/dx` iteration, the map `R → ℤ/p`
and its kernel, the descent. No `(1 − ω)`-adic valuation, ring of integers or norm is
needed: the descent replaces valuations by `WfDvdMonoid`. Mathlib PR #41258 (open, not
merged) is not used.

### 8.4 Literature (read status as in §4)

| Source | Status | Used for |
|---|---|---|
| T. Tao, "An uncertainty principle for cyclic groups of prime order", arXiv math/0308286 (v6, 2004); journal version Math. Res. Lett. 12 (2005) | Read: arXiv HTML of v6 in full, via a haiku agent (2026-12-05); the PDF body did not decode. The journal reference was not on the arXiv pages read (citation) | Theorem 1.1 (bound and sharpness), Lemma 1.3 (Chebotarev), Corollary 1.4; the operator `x d/dx` |
| P. E. Frenkel, "Simple proof of Chebotarev's theorem on roots of unity", arXiv math/0312398 (v3, 2004) | Read: arXiv HTML of v3 in full, via a haiku agent (2026-12-05) | Lemma 1 (`ℤ[ω]/(1 − ω) = 𝔽_p`), the descent, Lemma 2 (replaced, §8.2) |
| N. G. Chebotarev (1926); P. Stevenhagen and H. W. Lenstra, Math. Intelligencer 18(2), 26–37, 1996 | Citation (from the bibliographies of Tao and Frenkel) | History |
| Other proofs: Dieudonné (Rev. Un. Mat. Argentina 25, 1970/71); Evans and Isaacs (Proc. AMS 58, 1976); Goldstein, Guralnick and Isaacs (arXiv math.GR/0310169) | Citation (from Frenkel's bibliography) | Not used |
| Mathlib PR #41258 (Donoho–Stark on finite abelian groups) | PR list page read (§4) | Related work only; not a dependency |

Tao's paper also credits the bound to independent work of Biró and of Meshulam
(citation, from Tao's footnote as rendered in the HTML).

### 8.5 Outcome (2026-12-05)

- The route of §8.2 worked without changes. The statements of §8.1, fixed in a skeleton
  with `sorry` only inside proofs, were compared with the final file by a script: all
  14 declarations are textually unchanged.
- `ChebotarevUncertainty.lean`: 499 lines. `formal/check.sh` prints `OK` with no
  warning. `formal/check.sh AxiomAudit.lean` prints
  `[propext, Classical.choice, Quot.sound]` for `det_ne_zero_of_residue`,
  `lacunary_eq_zero`, `det_pow_mul_ne_zero`, `chebotarev`, `chebotarev_finset`,
  `card_add_card_supp_le`, `exists_supp_eq`, `tao_uncertainty`,
  `tao_uncertainty_sharp` and `tao_uncertainty_dft`. grep finds no `sorry`, `admit`,
  `axiom`, `native_decide` or `set_option` in the file.
- Not done: the optional numerical check of DFT minors; Tao's extension of sharpness
  to `|A| + |B| ≥ p + 1`; the corollaries in Tao's paper (sparse-polynomial zero count,
  Cauchy–Davenport).
