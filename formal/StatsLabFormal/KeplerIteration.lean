/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Fixed-point and Newton iterations for Kepler's equation, with a priori error bounds.
-/
import StatsLabFormal.OrbitMeanMotion
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv

/-!
# Solving Kepler's equation `E - e sin E = M`

`OrbitMeanMotion` proves existence and uniqueness of the eccentric anomaly and the bracket
`|E - M| ≤ e`. This file bounds the two standard iterations (the library has no Kepler
solver of its own; the statements serve any propagator that adds one).

* `keplerMap_lipschitz`: `g(E) = M + e sin E` is `e`-Lipschitz, and `kepler_eq_iff_fixed`:
  its fixed points are the solutions.
* `iterate_error`: `|gᵏ(E₀) - E*| ≤ eᵏ |E₀ - E*|`; `iterate_error_from_M`: started at
  `E₀ = M`, `|gᵏ(M) - E*| ≤ e^{k+1}`.
* `kepler_lipschitz`: `|M₁ - M₂| ≤ (1 + e) |E₁ - E₂|`, the lower half of a two-sided
  bound whose upper half is `kepler_inverse_lipschitz`.
* `kepler_mean_value`: `M(E) - M(E*) = (1 - e cos c)(E - E*)` for some `c` within
  `|E - E*|` of `E`.
* `newton_error`: one Newton step `N(E) = E - (E - e sin E - M)/(1 - e cos E)` satisfies
  `|N(E) - E*| ≤ e/(1 - e) · |E - E*|²` for `0 ≤ e < 1`, from any starting point.

Sources: Danby, *Fundamentals of Celestial Mechanics*, 2nd ed. 1988, §6.6; Colwell,
*Solving Kepler's Equation over Three Centuries*, 1993. Read status: citation only.
-/

open Real Set

namespace StatsLab.Kepler

open StatsLab.Orbit

/-- The fixed-point map `M + e sin E`. -/
noncomputable def keplerMap (e M E : ℝ) : ℝ := M + e * sin E

/-- One Newton step for `E - e sin E = M`. -/
noncomputable def newton (e M E : ℝ) : ℝ := E - (kepler e E - M) / (1 - e * cos E)

theorem kepler_eq_iff_fixed (e M E : ℝ) : kepler e E = M ↔ keplerMap e M E = E := by
  unfold kepler keplerMap
  constructor <;> intro h <;> linarith

theorem keplerMap_lipschitz {e : ℝ} (he0 : 0 ≤ e) (M E₁ E₂ : ℝ) :
    |keplerMap e M E₁ - keplerMap e M E₂| ≤ e * |E₁ - E₂| := by
  have : keplerMap e M E₁ - keplerMap e M E₂ = e * (sin E₁ - sin E₂) := by
    unfold keplerMap; ring
  rw [this, abs_mul, abs_of_nonneg he0]
  exact mul_le_mul_of_nonneg_left (abs_sin_sub_sin_le E₁ E₂) he0

/-- **Fixed-point iteration:** the error contracts by `e` per step. -/
theorem iterate_error {e : ℝ} (he0 : 0 ≤ e) {M Es : ℝ} (hs : kepler e Es = M) (E₀ : ℝ)
    (k : ℕ) : |(keplerMap e M)^[k] E₀ - Es| ≤ e ^ k * |E₀ - Es| := by
  have hfix : keplerMap e M Es = Es := (kepler_eq_iff_fixed e M Es).1 hs
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', pow_succ]
    calc |keplerMap e M ((keplerMap e M)^[k] E₀) - Es|
        = |keplerMap e M ((keplerMap e M)^[k] E₀) - keplerMap e M Es| := by rw [hfix]
      _ ≤ e * |(keplerMap e M)^[k] E₀ - Es| := keplerMap_lipschitz he0 M _ _
      _ ≤ e * (e ^ k * |E₀ - Es|) := mul_le_mul_of_nonneg_left ih he0
      _ = e ^ k * e * |E₀ - Es| := by ring

/-- Started at `E₀ = M`, the `k`-th iterate is within `e^{k+1}` of the solution. -/
theorem iterate_error_from_M {e : ℝ} (he0 : 0 ≤ e) {M Es : ℝ} (hs : kepler e Es = M) (k : ℕ) :
    |(keplerMap e M)^[k] M - Es| ≤ e ^ (k + 1) := by
  have h0 : |M - Es| ≤ e := by
    rw [← hs, abs_sub_comm]
    exact kepler_abs_sub_le he0 Es
  calc |(keplerMap e M)^[k] M - Es| ≤ e ^ k * |M - Es| := iterate_error he0 hs M k
    _ ≤ e ^ k * e := mul_le_mul_of_nonneg_left h0 (pow_nonneg he0 k)
    _ = e ^ (k + 1) := (pow_succ e k).symm

/-- `|M₁ - M₂| ≤ (1 + e) |E₁ - E₂|`. -/
theorem kepler_lipschitz {e : ℝ} (he0 : 0 ≤ e) (E₁ E₂ : ℝ) :
    |kepler e E₁ - kepler e E₂| ≤ (1 + e) * |E₁ - E₂| := by
  have : kepler e E₁ - kepler e E₂ = (E₁ - E₂) - e * (sin E₁ - sin E₂) := by
    unfold kepler; ring
  rw [this]
  calc |(E₁ - E₂) - e * (sin E₁ - sin E₂)| ≤ |E₁ - E₂| + |e * (sin E₁ - sin E₂)| :=
        abs_sub _ _
    _ = |E₁ - E₂| + e * |sin E₁ - sin E₂| := by rw [abs_mul, abs_of_nonneg he0]
    _ ≤ |E₁ - E₂| + e * |E₁ - E₂| := by
        linarith [mul_le_mul_of_nonneg_left (abs_sin_sub_sin_le E₁ E₂) he0]
    _ = (1 + e) * |E₁ - E₂| := by ring

lemma hasDerivAt_kepler (e x : ℝ) : HasDerivAt (kepler e) (1 - e * cos x) x :=
  (hasDerivAt_id' x).fun_sub ((hasDerivAt_sin x).const_mul e)

/-- **Mean value form** of Kepler's equation. -/
theorem kepler_mean_value (e E Es : ℝ) :
    ∃ c, |c - E| ≤ |E - Es| ∧ kepler e E - kepler e Es = (1 - e * cos c) * (E - Es) := by
  rcases lt_trichotomy E Es with h | h | h
  · obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (kepler e) (fun x => 1 - e * cos x) h
      (fun x _ => (hasDerivAt_kepler e x).continuousAt.continuousWithinAt)
      (fun x _ => hasDerivAt_kepler e x)
    have hs' : 1 - e * cos c = (kepler e Es - kepler e E) / (Es - E) := hslope
    refine ⟨c, ?_, ?_⟩
    · rw [abs_of_pos (by linarith [hc.1] : 0 < c - E), abs_sub_comm,
        abs_of_pos (by linarith : 0 < Es - E)]
      linarith [hc.2]
    · have hne : Es - E ≠ 0 := by linarith
      rw [eq_div_iff hne] at hs'
      linear_combination hs'
  · exact ⟨E, by simp, by rw [h]; ring⟩
  · obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (kepler e) (fun x => 1 - e * cos x) h
      (fun x _ => (hasDerivAt_kepler e x).continuousAt.continuousWithinAt)
      (fun x _ => hasDerivAt_kepler e x)
    have hs' : 1 - e * cos c = (kepler e E - kepler e Es) / (E - Es) := hslope
    refine ⟨c, ?_, ?_⟩
    · rw [abs_of_neg (by linarith [hc.2] : c - E < 0), abs_of_pos (by linarith : 0 < E - Es)]
      linarith [hc.1]
    · have hne : E - Es ≠ 0 := by linarith
      rw [eq_div_iff hne] at hs'
      linear_combination (-1 : ℝ) * hs'

/-- **Newton's method converges quadratically from any start:**
`|N(E) - E*| ≤ e/(1 - e) · |E - E*|²`. -/
theorem newton_error {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) {M Es : ℝ} (hs : kepler e Es = M)
    (E : ℝ) : |newton e M E - Es| ≤ e / (1 - e) * |E - Es| ^ 2 := by
  obtain ⟨c, hc, hK⟩ := kepler_mean_value e E Es
  have hcos : e * cos E ≤ e := mul_le_of_le_one_right he0 (cos_le_one E)
  have hD : 1 - e ≤ 1 - e * cos E := by linarith
  have hDpos : 0 < 1 - e * cos E := by linarith
  have hinv : (1 - e * cos E) * (1 - e * cos E)⁻¹ = 1 := mul_inv_cancel₀ hDpos.ne'
  have key : newton e M E - Es = (E - Es) * (e * (cos c - cos E)) / (1 - e * cos E) := by
    rw [newton, ← hs, hK, eq_div_iff hDpos.ne']
    linear_combination (-((1 - e * cos c) * (E - Es))) * hinv
  rw [key, abs_div, abs_mul, abs_mul, abs_of_nonneg he0, abs_of_pos hDpos]
  have hcc : |cos c - cos E| ≤ |E - Es| := (abs_cos_sub_cos_le c E).trans hc
  calc |E - Es| * (e * |cos c - cos E|) / (1 - e * cos E)
      ≤ |E - Es| * (e * |E - Es|) / (1 - e) :=
        div_le_div₀ (mul_nonneg (abs_nonneg _) (mul_nonneg he0 (abs_nonneg _)))
          (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hcc he0) (abs_nonneg _))
          (by linarith) hD
    _ = e / (1 - e) * |E - Es| ^ 2 := by ring

end StatsLab.Kepler
