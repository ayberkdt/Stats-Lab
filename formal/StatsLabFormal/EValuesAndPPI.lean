/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

ADR-0119, Decisions 3 and 7: the e-BH false discovery rate bound and the tuned
prediction-powered weight.
-/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Notation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# e-BH and the prediction-powered mean

## e-BH (`uncertis.stats.inference.e_benjamini_hochberg`)

With `K` e-values sorted `e_(1) ≥ … ≥ e_(K)` the module takes
`k* = max {k : k e_(k) ≥ K / α}` and rejects the `k*` largest. Every rejected `i` then
has `e_i ≥ e_(k*) ≥ K / (α k*) = K / (α |R|)`: the rejection set is *self-consistent*.
`fdp_le_of_selfConsistent` shows that every self-consistent set has a false discovery
proportion at most `(α / K) ∑_{i ∈ H₀} e_i`, pointwise and for any dependence;
`fdr_le_of_selfConsistent` takes expectations: `FDR ≤ α |H₀| / K` when every null
e-value has expectation at most one. No independence and no measurability of the
rejection set is assumed (the integral of a non-integrable proportion is zero in
Lean, and the bound is proved by monotonicity against an integrable majorant).

## Prediction-powered mean (`prediction_powered_mean`)

With labelled sample variances `vy = s²(Y)`, `vf = s²(f)`, covariance `cv`, the
unlabelled variance `vb = s²(F)` and sizes `n, N`, the module estimates the variance of
the estimate with weight `w` by `V(w) = max(0, vy - 2 w cv + w² vf)/n + w² vb/N` and
tunes `w* = (cv/n)/(vf/n + vb/N)` (zero when the denominator is zero).
`tuned_weight_minimizes` shows `V(w*) ≤ V(w)` for every `w`, assuming only the facts
that sample moments satisfy (`vy, vf, vb ≥ 0` and `cv² ≤ vy vf`); then the clip at zero
never acts. `population_variance_ratio` is the formula `1 - ρ²/(1 + n/N)` of ADR-0119.
-/

open MeasureTheory Finset

namespace StatsLab.EValues

/-- **Self-consistent sets control the false discovery proportion.** If every rejected
hypothesis has `e_i ≥ K / (α |R|)`, then `|H₀ ∩ R| / max(|R|, 1) ≤ (α / K) ∑_{i ∈ H₀} e_i`. -/
theorem fdp_le_of_selfConsistent {K : ℕ} (e : Fin K → ℝ) (he : ∀ i, 0 ≤ e i) {α : ℝ}
    (hα : 0 < α) (R H0 : Finset (Fin K))
    (hself : ∀ i ∈ R, (K : ℝ) / (α * R.card) ≤ e i) :
    ((H0 ∩ R).card : ℝ) / max (R.card : ℝ) 1 ≤ α / K * ∑ i ∈ H0, e i := by
  have hsum_nonneg : 0 ≤ ∑ i ∈ H0, e i := Finset.sum_nonneg fun i _ => he i
  rcases R.eq_empty_or_nonempty with hR | hR
  · subst hR
    simp only [Finset.inter_empty, Finset.card_empty, Nat.cast_zero, zero_div]
    positivity
  have hRpos : (0 : ℝ) < R.card := by exact_mod_cast hR.card_pos
  have hKpos : (0 : ℝ) < K := by
    obtain ⟨i, _⟩ := hR
    exact_mod_cast Fin.pos i
  have hKne : (K : ℝ) ≠ 0 := hKpos.ne'
  have hmax : max (R.card : ℝ) 1 = R.card := max_eq_left (by exact_mod_cast hR.card_pos)
  rw [hmax]
  -- each rejected null contributes 1/|R| ≤ α e_i / K
  have hterm : ∀ i ∈ H0 ∩ R, (1 : ℝ) / R.card ≤ α / K * e i := by
    intro i hi
    have h := hself i (Finset.mem_inter.mp hi).2
    rw [div_le_iff₀ (by positivity)] at h
    rw [div_le_iff₀ hRpos]
    have : α / K * e i * R.card = (α * R.card * e i) / K := by ring
    rw [this, le_div_iff₀ hKpos]
    linarith
  calc ((H0 ∩ R).card : ℝ) / R.card = ∑ i ∈ H0 ∩ R, (1 : ℝ) / R.card := by
        rw [Finset.sum_const, nsmul_eq_mul]; ring
    _ ≤ ∑ i ∈ H0 ∩ R, α / K * e i := Finset.sum_le_sum hterm
    _ ≤ ∑ i ∈ H0, α / K * e i :=
        Finset.sum_le_sum_of_subset_of_nonneg Finset.inter_subset_left
          fun i _ _ => mul_nonneg (by positivity) (he i)
    _ = α / K * ∑ i ∈ H0, e i := by rw [Finset.mul_sum]

/-- **e-BH controls the FDR under arbitrary dependence.** For e-values `e i : Ω → ℝ`
(non-negative, integrable, expectation at most one for the nulls `H0`) and any
self-consistent rejection rule, `E[|H₀ ∩ R| / max(|R|, 1)] ≤ α |H₀| / K`. -/
theorem fdr_le_of_selfConsistent {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] {K : ℕ} (e : Fin K → Ω → ℝ) (he : ∀ i ω, 0 ≤ e i ω)
    (hint : ∀ i, Integrable (e i) μ) {α : ℝ} (hα : 0 < α) (H0 : Finset (Fin K))
    (hnull : ∀ i ∈ H0, ∫ ω, e i ω ∂μ ≤ 1) (R : Ω → Finset (Fin K))
    (hself : ∀ ω, ∀ i ∈ R ω, (K : ℝ) / (α * (R ω).card) ≤ e i ω) :
    ∫ ω, ((H0 ∩ R ω).card : ℝ) / max ((R ω).card : ℝ) 1 ∂μ ≤ α * H0.card / K := by
  have hbound : ∀ ω, ((H0 ∩ R ω).card : ℝ) / max ((R ω).card : ℝ) 1
      ≤ α / K * ∑ i ∈ H0, e i ω :=
    fun ω => fdp_le_of_selfConsistent (fun i => e i ω) (fun i => he i ω) hα (R ω) H0 (hself ω)
  have hmaj : Integrable (fun ω => α / K * ∑ i ∈ H0, e i ω) μ :=
    (integrable_finsetSum H0 fun i _ => hint i).const_mul (α / K)
  calc ∫ ω, ((H0 ∩ R ω).card : ℝ) / max ((R ω).card : ℝ) 1 ∂μ
      ≤ ∫ ω, α / K * ∑ i ∈ H0, e i ω ∂μ :=
        integral_mono_of_nonneg
          (Filter.Eventually.of_forall fun ω => by simp only [Pi.zero_apply]; positivity) hmaj
          (Filter.Eventually.of_forall hbound)
    _ = α / K * ∑ i ∈ H0, ∫ ω, e i ω ∂μ := by
        rw [integral_const_mul, integral_finsetSum H0 fun i _ => hint i]
    _ ≤ α / K * ∑ _i ∈ H0, (1 : ℝ) :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum hnull) (div_nonneg hα.le (Nat.cast_nonneg K))
    _ = α * H0.card / K := by rw [Finset.sum_const, nsmul_eq_mul, mul_one]; ring

end StatsLab.EValues

namespace StatsLab.PredictionPowered

/-- The estimated variance of the prediction-powered mean with weight `w`. -/
noncomputable def estVar (vy vf cv vb n N w : ℝ) : ℝ :=
  max 0 (vy - 2 * w * cv + w ^ 2 * vf) / n + w ^ 2 * vb / N

/-- The tuned weight of the module. -/
noncomputable def tunedWeight (vf cv vb n N : ℝ) : ℝ :=
  if 0 < vf / n + vb / N then (cv / n) / (vf / n + vb / N) else 0

lemma residual_nonneg {vy vf cv : ℝ} (hvy : 0 ≤ vy) (hvf : 0 ≤ vf) (hcs : cv ^ 2 ≤ vy * vf)
    (w : ℝ) : 0 ≤ vy - 2 * w * cv + w ^ 2 * vf := by
  rcases hvf.lt_or_eq with hvf | hvf
  · -- vf (vy - 2 w cv + w² vf) = (w vf - cv)² + (vy vf - cv²) ≥ 0
    have h : vf * (vy - 2 * w * cv + w ^ 2 * vf) = (w * vf - cv) ^ 2 + (vy * vf - cv ^ 2) := by
      ring
    have hprod : 0 ≤ vf * (vy - 2 * w * cv + w ^ 2 * vf) := by
      rw [h]; nlinarith [sq_nonneg (w * vf - cv)]
    by_contra hneg
    push Not at hneg
    have := mul_neg_of_pos_of_neg hvf hneg
    linarith
  · subst hvf
    have h0 : cv ^ 2 ≤ 0 := by rw [mul_zero] at hcs; exact hcs
    have hcv : cv = 0 := (pow_eq_zero_iff two_ne_zero).mp (le_antisymm h0 (sq_nonneg cv))
    subst hcv
    simp only [mul_zero, sub_zero, add_zero]
    exact hvy

/-- **The tuned weight minimises the reported variance estimate.** -/
theorem tuned_weight_minimizes {vy vf cv vb n N : ℝ} (hn : 0 < n) (hN : 0 < N) (hvy : 0 ≤ vy)
    (hvf : 0 ≤ vf) (hvb : 0 ≤ vb) (hcs : cv ^ 2 ≤ vy * vf) (w : ℝ) :
    estVar vy vf cv vb n N (tunedWeight vf cv vb n N) ≤ estVar vy vf cv vb n N w := by
  have hres : ∀ u, max 0 (vy - 2 * u * cv + u ^ 2 * vf) = vy - 2 * u * cv + u ^ 2 * vf :=
    fun u => max_eq_right (residual_nonneg hvy hvf hcs u)
  unfold estVar
  rw [hres, hres]
  unfold tunedWeight
  split_ifs with hD
  · set D := vf / n + vb / N with hDdef
    -- V(u) = vy/n - 2 u cv / n + u² D, so V(w) - V(w*) = D (w - w*)²
    have hV : ∀ u, (vy - 2 * u * cv + u ^ 2 * vf) / n + u ^ 2 * vb / N
        = vy / n - 2 * u * (cv / n) + u ^ 2 * D := by
      intro u; rw [hDdef]; ring
    rw [hV, hV]
    have hDne : D ≠ 0 := hD.ne'
    have key : vy / n - 2 * w * (cv / n) + w ^ 2 * D
        - (vy / n - 2 * (cv / n / D) * (cv / n) + (cv / n / D) ^ 2 * D)
        = D * (w - cv / n / D) ^ 2 := by
      field_simp
      try ring
    nlinarith [sq_nonneg (w - cv / n / D), key, hD.le]
  · -- the denominator is zero: vf = vb = 0, hence cv = 0 and V is constant
    push Not at hD
    have hvf0 : vf = 0 := by
      have h1 : 0 ≤ vf / n := div_nonneg hvf hn.le
      have h2 : 0 ≤ vb / N := div_nonneg hvb hN.le
      have h3 : vf / n = 0 := by linarith
      rcases div_eq_zero_iff.mp h3 with h | h
      · exact h
      · exact absurd h hn.ne'
    have hvb0 : vb = 0 := by
      have h1 : 0 ≤ vf / n := div_nonneg hvf hn.le
      have h2 : 0 ≤ vb / N := div_nonneg hvb hN.le
      have h3 : vb / N = 0 := by linarith
      rcases div_eq_zero_iff.mp h3 with h | h
      · exact h
      · exact absurd h hN.ne'
    subst hvf0; subst hvb0
    have h0 : cv ^ 2 ≤ 0 := by rw [mul_zero] at hcs; exact hcs
    have hcv : cv = 0 := (pow_eq_zero_iff two_ne_zero).mp (le_antisymm h0 (sq_nonneg cv))
    subst hcv
    simp

/-- **Population variance ratio.** With `σ_Y², σ_f² > 0`, covariance `σ_Yf` and the optimal
population weight `w* = σ_Yf / (σ_f² (1 + n/N))`, the variance of the prediction-powered
mean is `(σ_Y²/n) (1 - ρ²/(1 + n/N))`, `ρ² = σ_Yf² / (σ_Y² σ_f²)`. -/
theorem population_variance_ratio {sy sf syf n N : ℝ} (hsy : 0 < sy) (hsf : 0 < sf) (hn : 0 < n)
    (hN : 0 < N) :
    (sy - 2 * (syf / (sf * (1 + n / N))) * syf + (syf / (sf * (1 + n / N))) ^ 2 * sf) / n
        + (syf / (sf * (1 + n / N))) ^ 2 * sf / N
      = sy / n * (1 - syf ^ 2 / (sy * sf) / (1 + n / N)) := by
  have h1 : (1 + n / N) ≠ 0 := by positivity
  have hsy' := hsy.ne'
  have hsf' := hsf.ne'
  have hn' := hn.ne'
  have hN' := hN.ne'
  field_simp
  try ring

end StatsLab.PredictionPowered
