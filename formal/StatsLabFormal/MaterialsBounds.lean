/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Voigt–Reuss bounds of a composite and the Weibull weakest-link size effect.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.Chebyshev

/-!
# Composite bounds and the weakest-link size effect

**Voigt–Reuss.** Phases with volume fractions `f i ≥ 0` (summing to one) and moduli
`E i > 0`. The Voigt (iso-strain) estimate is `∑ f E`, the Reuss (iso-stress) estimate is
`(∑ f / E)⁻¹`. Hill (1952) showed that the effective modulus lies between them; that
variational argument is not formalised here.

* `reuss_le_voigt`: the Reuss estimate never exceeds the Voigt estimate (a weighted
  harmonic–arithmetic mean inequality).
* `two_phase_gap`: for two phases the gap is `f (1 - f) (E₁ - E₂)² / (f E₂ + (1 - f) E₁)`,
  so it vanishes only when the phases have equal moduli or one is absent.
* `bounds_of_interval`: if each modulus is only known to lie in `[lo i, hi i]`, the
  effective modulus lies in `[reuss lo, voigt hi]` (both estimates are monotone).

**Weakest link.** A volume `V` of a brittle material survives the stress `σ` with
probability `survival V₀ σ₀ m V σ = exp(-(V / V₀) (σ / σ₀)^m)` (Weibull, shape `m`).

* `survival_series`: `n` independent pieces in series survive like one piece of volume
  `n V`.
* `survival_scale`: a volume `V` is Weibull with scale `σ₀ (V₀ / V)^(1/m)`.
* `survival_strengthQuantile` and `strengthQuantile_ratio`: the strength at survival
  probability `p` is `σ₀ ((V₀ / V) (-log p))^(1/m)`, and the ratio of two volumes' strengths
  is `(V₂ / V₁)^(1/m)` at every `p` (the size effect used to transfer coupon data to a
  component).
-/

open Finset Real

namespace StatsLab.Materials

variable {ι : Type*}

/-- Voigt (iso-strain) estimate. -/
def voigt (s : Finset ι) (f E : ι → ℝ) : ℝ := ∑ i ∈ s, f i * E i

/-- Reuss (iso-stress) estimate. -/
noncomputable def reuss (s : Finset ι) (f E : ι → ℝ) : ℝ := (∑ i ∈ s, f i / E i)⁻¹

theorem reuss_le_voigt (s : Finset ι) (f E : ι → ℝ) (hf : ∀ i ∈ s, 0 ≤ f i)
    (hsum : ∑ i ∈ s, f i = 1) (hE : ∀ i ∈ s, 0 < E i) : reuss s f E ≤ voigt s f E := by
  have hA0 : 0 ≤ ∑ i ∈ s, f i / E i :=
    Finset.sum_nonneg fun i hi => div_nonneg (hf i hi) (hE i hi).le
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq s (fun i => Real.sqrt (f i / E i))
    (fun i => Real.sqrt (f i * E i))
  have h1 : ∀ i ∈ s, Real.sqrt (f i / E i) * Real.sqrt (f i * E i) = f i := by
    intro i hi
    rw [← Real.sqrt_mul (div_nonneg (hf i hi) (hE i hi).le)]
    have : f i / E i * (f i * E i) = f i ^ 2 := by
      have := (hE i hi).ne'
      field_simp
    rw [this, Real.sqrt_sq (hf i hi)]
  have h2 : ∀ i ∈ s, Real.sqrt (f i / E i) ^ 2 = f i / E i := fun i hi =>
    Real.sq_sqrt (div_nonneg (hf i hi) (hE i hi).le)
  have h3 : ∀ i ∈ s, Real.sqrt (f i * E i) ^ 2 = f i * E i := fun i hi =>
    Real.sq_sqrt (mul_nonneg (hf i hi) (hE i hi).le)
  rw [Finset.sum_congr rfl h1, Finset.sum_congr rfl h2, Finset.sum_congr rfl h3, hsum] at hcs
  have hApos : 0 < ∑ i ∈ s, f i / E i := by
    rcases hA0.lt_or_eq with h | h
    · exact h
    · rw [← h] at hcs; norm_num at hcs
  unfold reuss voigt
  rw [inv_eq_one_div, div_le_iff₀ hApos]
  linarith

theorem two_phase_gap {f E₁ E₂ : ℝ} (hf0 : 0 ≤ f) (hf1 : f ≤ 1) (h₁ : 0 < E₁) (h₂ : 0 < E₂) :
    (f * E₁ + (1 - f) * E₂) - (f / E₁ + (1 - f) / E₂)⁻¹ =
      f * (1 - f) * (E₁ - E₂) ^ 2 / (f * E₂ + (1 - f) * E₁) := by
  have hd : 0 < f * E₂ + (1 - f) * E₁ := by
    rcases hf0.lt_or_eq with h | h
    · have : 0 ≤ (1 - f) * E₁ := mul_nonneg (by linarith) h₁.le
      have : 0 < f * E₂ := mul_pos h h₂
      linarith
    · subst h; simpa using h₁
  have hd2 : f * E₂ + (1 - f) * E₁ ≠ 0 := hd.ne'
  have hs : f / E₁ + (1 - f) / E₂ = (f * E₂ + (1 - f) * E₁) / (E₁ * E₂) := by
    field_simp
  rw [hs, inv_div, eq_div_iff hd2, sub_mul, div_mul_cancel₀ _ hd2]
  ring

theorem bounds_of_interval (s : Finset ι) (f lo E hi : ι → ℝ) (hf : ∀ i ∈ s, 0 ≤ f i)
    (hsum : ∑ i ∈ s, f i = 1) (hlo : ∀ i ∈ s, 0 < lo i)
    (hle : ∀ i ∈ s, lo i ≤ E i ∧ E i ≤ hi i) :
    reuss s f lo ≤ reuss s f E ∧ voigt s f E ≤ voigt s f hi := by
  have hEpos : ∀ i ∈ s, 0 < E i := fun i hi => lt_of_lt_of_le (hlo i hi) (hle i hi).1
  have hApos : 0 < ∑ i ∈ s, f i / E i := by
    have hA0 : 0 ≤ ∑ i ∈ s, f i / E i :=
      Finset.sum_nonneg fun i hi => div_nonneg (hf i hi) (hEpos i hi).le
    rcases hA0.lt_or_eq with h | h
    · exact h
    · exfalso
      have hz : ∀ i ∈ s, f i / E i = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg fun i hi =>
          div_nonneg (hf i hi) (hEpos i hi).le).1 h.symm
      have hf0 : ∀ i ∈ s, f i = 0 := fun i hi => by
        have := hz i hi
        rcases div_eq_zero_iff.1 this with h' | h'
        · exact h'
        · exact absurd h' (hEpos i hi).ne'
      rw [Finset.sum_eq_zero hf0] at hsum
      exact zero_ne_one hsum
  constructor
  · unfold reuss
    refine inv_anti₀ hApos (Finset.sum_le_sum fun i hi => ?_)
    exact div_le_div_of_nonneg_left (hf i hi) (hlo i hi) (hle i hi).1
  · unfold voigt
    exact Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (hle i hi).2 (hf i hi)

/-- Weibull weakest-link survival probability of a volume `V` under stress `σ`. -/
noncomputable def survival (V₀ σ₀ m V σ : ℝ) : ℝ := exp (-(V / V₀) * (σ / σ₀) ^ m)

/-- Strength at survival probability `p`. -/
noncomputable def strengthQuantile (V₀ σ₀ m V p : ℝ) : ℝ :=
  σ₀ * (V₀ / V * (-log p)) ^ (1 / m)

theorem survival_series (V₀ σ₀ m V σ : ℝ) (n : ℕ) :
    survival V₀ σ₀ m V σ ^ n = survival V₀ σ₀ m (n * V) σ := by
  unfold survival
  rw [← Real.exp_nat_mul]
  congr 1
  ring

theorem survival_scale {V₀ σ₀ m V σ : ℝ} (hV₀ : 0 < V₀) (hσ₀ : 0 < σ₀) (hm : 0 < m)
    (hV : 0 < V) (hσ : 0 ≤ σ) :
    survival V₀ σ₀ m V σ = exp (-(σ / (σ₀ * (V₀ / V) ^ (1 / m))) ^ m) := by
  have hx : 0 ≤ V₀ / V := (div_pos hV₀ hV).le
  have hq : ((V₀ / V) ^ (1 / m)) ^ m = V₀ / V := by
    rw [← Real.rpow_mul hx, one_div_mul_cancel hm.ne', Real.rpow_one]
  have hpos : 0 < (V₀ / V) ^ (1 / m) := Real.rpow_pos_of_pos (div_pos hV₀ hV) _
  unfold survival
  congr 1
  rw [Real.div_rpow hσ (mul_pos hσ₀ hpos).le, Real.mul_rpow hσ₀.le hpos.le, hq,
    Real.div_rpow hσ hσ₀.le]
  have h1 : 0 < σ₀ ^ m := Real.rpow_pos_of_pos hσ₀ m
  have h2 : V ≠ 0 := hV.ne'
  have h3 : V₀ ≠ 0 := hV₀.ne'
  field_simp

theorem survival_strengthQuantile {V₀ σ₀ m V p : ℝ} (hV₀ : 0 < V₀) (hσ₀ : 0 < σ₀)
    (hm : 0 < m) (hV : 0 < V) (hp0 : 0 < p) (hp1 : p ≤ 1) :
    survival V₀ σ₀ m V (strengthQuantile V₀ σ₀ m V p) = p := by
  have hL : 0 ≤ -log p := by linarith [Real.log_nonpos hp0.le hp1]
  have hx : 0 ≤ V₀ / V * -log p := mul_nonneg (div_pos hV₀ hV).le hL
  unfold survival strengthQuantile
  have : σ₀ * (V₀ / V * -log p) ^ (1 / m) / σ₀ = (V₀ / V * -log p) ^ (1 / m) := by
    field_simp
  rw [this, ← Real.rpow_mul hx, one_div_mul_cancel hm.ne', Real.rpow_one]
  have h2 : V ≠ 0 := hV.ne'
  have h3 : V₀ ≠ 0 := hV₀.ne'
  have : -(V / V₀) * (V₀ / V * -log p) = log p := by field_simp
  rw [this, Real.exp_log hp0]

/-- **Size effect.** -/
theorem strengthQuantile_ratio {V₀ σ₀ m V₁ V₂ p : ℝ} (hV₀ : 0 < V₀) (hσ₀ : 0 < σ₀)
    (hm : 0 < m) (hV₁ : 0 < V₁) (hV₂ : 0 < V₂) (hp0 : 0 < p) (hp1 : p < 1) :
    strengthQuantile V₀ σ₀ m V₁ p / strengthQuantile V₀ σ₀ m V₂ p = (V₂ / V₁) ^ (1 / m) := by
  have hL : 0 < -log p := by linarith [Real.log_neg hp0 hp1]
  have hq1 : 0 ≤ V₀ / V₁ * -log p := (mul_pos (div_pos hV₀ hV₁) hL).le
  have hq2 : 0 < V₀ / V₂ * -log p := mul_pos (div_pos hV₀ hV₂) hL
  have hp2 : 0 < (V₀ / V₂ * -log p) ^ (1 / m) := Real.rpow_pos_of_pos hq2 _
  unfold strengthQuantile
  rw [mul_div_mul_left _ _ hσ₀.ne', ← Real.div_rpow hq1 hq2.le]
  congr 1
  have h2 : V₂ ≠ 0 := hV₂.ne'
  have h1 : V₁ ≠ 0 := hV₁.ne'
  have h3 : V₀ ≠ 0 := hV₀.ne'
  have h4 : -log p ≠ 0 := hL.ne'
  have h5 : log p ≠ 0 := (Real.log_neg hp0 hp1).ne
  field_simp

end StatsLab.Materials
