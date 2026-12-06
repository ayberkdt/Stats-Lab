/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Fixed-point and Newton iterations for Kepler's equation, with a priori error bounds.
-/
import StatsLabFormal.OrbitMeanMotion
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecificLimits.Basic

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
* `abs_sin_taylor_le`: `|sin x - sin a - cos a (x - a)| ≤ (x - a)²/2`, and from it
  `newton_error_sharp`: the constant improves to `e/(2(1 - e))` (`max|f''| / (2 min|f'|)`).
* `quadratic_iterate`, `newton_iterate_error`: with `c = e/(2(1 - e))`,
  `c |Nᵏ(E₀) - E*| ≤ (c |E₀ - E*|)^{2^k}`.
* `newton_error_from_M`, `newton_ratio_lt_one`, `newton_tendsto_from_M`: started at
  `E₀ = M` (so `|E₀ - E*| ≤ e`), `c |Nᵏ(M) - E*| ≤ (e²/(2(1 - e)))^{2^k}`, and the ratio is
  below one exactly when `e < √3 - 1 ≈ 0.732`; then Newton's method converges from `M` for
  every mean anomaly. Avendaño, Martín-Molina, Ortigas-Galindo (2014, Theorem 2.4) prove
  the stronger Smale `α`-criterion for `E₀ = M` when `e ≤ 1/2` (and on further regions);
  the bound here is weaker per step but covers `e < √3 - 1` for all `M`.

Sources: Danby, *Fundamentals of Celestial Mechanics*, 2nd ed. 1988, §6.6; Colwell,
*Solving Kepler's Equation over Three Centuries*, 1993; Charles and Tatum, Celest. Mech.
Dyn. Astron. 69 (1997) 357–372; Avendaño et al., arXiv:1401.4681 (Theorem 2.4 read).
Read status: citation only, except where marked.
-/

open Real Set Filter Topology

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

/-! ### Sharp Newton constant and convergence from `E₀ = M` -/

/-- One-sided second-order Taylor bound for `sin`, for `|s| ≤ 1`. -/
lemma sin_taylor_aux {s : ℝ} (hs : |s| ≤ 1) (a x : ℝ) :
    s * (sin x - sin a - cos a * (x - a)) ≤ (x - a) ^ 2 / 2 := by
  have hg : ∀ y, HasDerivAt (fun y => (y - a) * (y - a) / 2 - s * (sin y - sin a - cos a * (y - a)))
      ((y - a) - s * (cos y - cos a)) y := by
    intro y
    have h1 := (((hasDerivAt_id' y).sub_const a).fun_mul ((hasDerivAt_id' y).sub_const a)).div_const 2
    have h2 := (((hasDerivAt_sin y).sub_const (sin a)).fun_sub
      (((hasDerivAt_id' y).sub_const a).const_mul (cos a))).const_mul s
    exact (h1.fun_sub h2).congr_deriv (by ring)
  have hcos : ∀ y, |s * (cos y - cos a)| ≤ |y - a| := fun y => by
    rw [abs_mul]
    calc |s| * |cos y - cos a| ≤ 1 * |y - a| :=
          mul_le_mul hs (abs_cos_sub_cos_le y a) (abs_nonneg _) zero_le_one
      _ = |y - a| := one_mul _
  have hcont : Continuous
      (fun y => (y - a) * (y - a) / 2 - s * (sin y - sin a - cos a * (y - a))) :=
    continuous_iff_continuousAt.2 fun y => (hg y).continuousAt
  suffices h : 0 ≤ (x - a) * (x - a) / 2 - s * (sin x - sin a - cos a * (x - a)) by
    rw [sq]; linarith
  rcases le_total a x with hax | hxa
  · have hmono := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici a) hcont.continuousOn
      (fun y _ => (hg y).hasDerivWithinAt) (fun y hy => by
        rw [interior_Ici] at hy
        have h1 := le_abs_self (s * (cos y - cos a))
        have h2 := hcos y
        rw [abs_of_pos (sub_pos.2 hy)] at h2
        linarith)
    have h3 := hmono (Set.mem_Ici.2 le_rfl) (Set.mem_Ici.2 hax) hax
    simp only [sub_self, mul_zero, zero_div] at h3
    exact h3
  · have hanti := antitoneOn_of_hasDerivWithinAt_nonpos (convex_Iic a) hcont.continuousOn
      (fun y _ => (hg y).hasDerivWithinAt) (fun y hy => by
        rw [interior_Iic] at hy
        have h1 := neg_abs_le (s * (cos y - cos a))
        have h2 := hcos y
        rw [abs_of_neg (sub_neg.2 hy)] at h2
        linarith)
    have h3 := hanti (Set.mem_Iic.2 hxa) (Set.mem_Iic.2 le_rfl) hxa
    simp only [sub_self, mul_zero, zero_div] at h3
    exact h3

/-- `|sin x - sin a - cos a (x - a)| ≤ (x - a)² / 2`. -/
theorem abs_sin_taylor_le (a x : ℝ) :
    |sin x - sin a - cos a * (x - a)| ≤ (x - a) ^ 2 / 2 := by
  rw [abs_le]
  constructor
  · have := sin_taylor_aux (s := -1) (by rw [abs_neg, abs_one]) a x
    linarith
  · have := sin_taylor_aux (s := 1) (by rw [abs_one]) a x
    linarith

/-- **Sharp Newton step:** `|N(E) - E*| ≤ e / (2(1 - e)) · |E - E*|²`, the constant
`max|f''| / (2 min|f'|)` of the Taylor argument. -/
theorem newton_error_sharp {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) {M Es : ℝ}
    (hs : kepler e Es = M) (E : ℝ) :
    |newton e M E - Es| ≤ e / (2 * (1 - e)) * |E - Es| ^ 2 := by
  have hcos : e * cos E ≤ e := mul_le_of_le_one_right he0 (cos_le_one E)
  have hD : 1 - e ≤ 1 - e * cos E := by linarith
  have hDpos : 0 < 1 - e * cos E := by linarith
  have hinv : (1 - e * cos E) * (1 - e * cos E)⁻¹ = 1 := mul_inv_cancel₀ hDpos.ne'
  have key : newton e M E - Es
      = -e * (sin Es - sin E - cos E * (Es - E)) / (1 - e * cos E) := by
    rw [newton, ← hs, eq_div_iff hDpos.ne']
    simp only [kepler]
    linear_combination (-(E - e * sin E - (Es - e * sin Es))) * hinv
  rw [key, abs_div, abs_mul, abs_neg, abs_of_nonneg he0, abs_of_pos hDpos]
  have ht := abs_sin_taylor_le E Es
  calc e * |sin Es - sin E - cos E * (Es - E)| / (1 - e * cos E)
      ≤ e * ((Es - E) ^ 2 / 2) / (1 - e) :=
        div_le_div₀ (mul_nonneg he0 (by positivity)) (mul_le_mul_of_nonneg_left ht he0)
          (by linarith) hD
    _ = e / (2 * (1 - e)) * |E - Es| ^ 2 := by rw [sq_abs, mul_comm 2 (1 - e), ← div_div]; ring

/-- A sequence with `d_{k+1} ≤ c d_k²` satisfies `c d_k ≤ (c d_0)^{2^k}`. -/
theorem quadratic_iterate {c : ℝ} (hc : 0 ≤ c) (d : ℕ → ℝ) (hd : ∀ k, 0 ≤ d k)
    (hstep : ∀ k, d (k + 1) ≤ c * d k ^ 2) (k : ℕ) : c * d k ≤ (c * d 0) ^ 2 ^ k := by
  induction k with
  | zero => simp
  | succ k ih =>
    calc c * d (k + 1) ≤ c * (c * d k ^ 2) := mul_le_mul_of_nonneg_left (hstep k) hc
      _ = (c * d k) ^ 2 := by ring
      _ ≤ ((c * d 0) ^ 2 ^ k) ^ 2 := pow_le_pow_left₀ (mul_nonneg hc (hd k)) ih 2
      _ = (c * d 0) ^ 2 ^ (k + 1) := by rw [← pow_mul, pow_succ]

/-- **Newton iterates from any start:** with `c = e / (2(1 - e))`,
`c |Nᵏ(E₀) - E*| ≤ (c |E₀ - E*|)^{2^k}`; quadratic convergence once `|E₀ - E*| < 1/c`. -/
theorem newton_iterate_error {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) {M Es : ℝ}
    (hs : kepler e Es = M) (E₀ : ℝ) (k : ℕ) :
    e / (2 * (1 - e)) * |(newton e M)^[k] E₀ - Es|
      ≤ (e / (2 * (1 - e)) * |E₀ - Es|) ^ 2 ^ k := by
  have hc : 0 ≤ e / (2 * (1 - e)) := div_nonneg he0 (by linarith)
  exact quadratic_iterate hc (fun k => |(newton e M)^[k] E₀ - Es|) (fun k => abs_nonneg _)
    (fun k => by
      rw [Function.iterate_succ_apply']
      exact newton_error_sharp he0 he1 hs _) k

/-- **Started at `E₀ = M`:** `c |Nᵏ(M) - E*| ≤ (e² / (2(1 - e)))^{2^k}`. -/
theorem newton_error_from_M {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) {M Es : ℝ}
    (hs : kepler e Es = M) (k : ℕ) :
    e / (2 * (1 - e)) * |(newton e M)^[k] M - Es| ≤ (e ^ 2 / (2 * (1 - e))) ^ 2 ^ k := by
  have h0 : |M - Es| ≤ e := by
    rw [← hs, abs_sub_comm]
    exact kepler_abs_sub_le he0 Es
  have hc : 0 ≤ e / (2 * (1 - e)) := div_nonneg he0 (by linarith)
  calc e / (2 * (1 - e)) * |(newton e M)^[k] M - Es|
      ≤ (e / (2 * (1 - e)) * |M - Es|) ^ 2 ^ k := newton_iterate_error he0 he1 hs M k
    _ ≤ (e ^ 2 / (2 * (1 - e))) ^ 2 ^ k := by
      apply pow_le_pow_left₀ (mul_nonneg hc (abs_nonneg _))
      calc e / (2 * (1 - e)) * |M - Es| ≤ e / (2 * (1 - e)) * e :=
            mul_le_mul_of_nonneg_left h0 hc
        _ = e ^ 2 / (2 * (1 - e)) := by ring

/-- The ratio `e² / (2(1 - e))` is below one exactly when `e < √3 - 1 ≈ 0.732`. -/
theorem newton_ratio_lt_one {e : ℝ} (he0 : 0 ≤ e) (he : e < √3 - 1) :
    e ^ 2 / (2 * (1 - e)) < 1 := by
  have h3 : (e + 1) ^ 2 < √3 ^ 2 := pow_lt_pow_left₀ (by linarith) (by linarith) two_ne_zero
  rw [sq_sqrt (by norm_num)] at h3
  have h1 : e < 1 := by nlinarith
  rw [div_lt_one (by linarith)]
  nlinarith

/-- **Newton's method from `E₀ = M` converges for every `M` when `0 < e < √3 - 1`.** -/
theorem newton_tendsto_from_M {e : ℝ} (he0 : 0 < e) (he : e < √3 - 1) {M Es : ℝ}
    (hs : kepler e Es = M) : Tendsto (fun k => (newton e M)^[k] M) atTop (𝓝 Es) := by
  have hq1 := newton_ratio_lt_one he0.le he
  have he1 : e < 1 := by
    have h3 : √3 < 2 := by
      rw [sqrt_lt' (by norm_num)]
      norm_num
    linarith
  have hq0 : 0 ≤ e ^ 2 / (2 * (1 - e)) := div_nonneg (sq_nonneg e) (by linarith)
  have hc : 0 < e / (2 * (1 - e)) := div_pos he0 (by linarith)
  have hk : ∀ k : ℕ, k ≤ 2 ^ k := fun k => by
    induction k with
    | zero => simp
    | succ n ih =>
      have : 0 < 2 ^ n := by positivity
      rw [pow_succ]
      omega
  have hlim := (tendsto_pow_atTop_nhds_zero_of_lt_one hq0 hq1).div_const (e / (2 * (1 - e)))
  rw [zero_div] at hlim
  rw [tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero (fun k => norm_nonneg _) (fun k => ?_) hlim
  rw [Real.norm_eq_abs, le_div_iff₀ hc]
  calc |(newton e M)^[k] M - Es| * (e / (2 * (1 - e)))
      = e / (2 * (1 - e)) * |(newton e M)^[k] M - Es| := mul_comm _ _
    _ ≤ (e ^ 2 / (2 * (1 - e))) ^ 2 ^ k := newton_error_from_M he0.le he1 hs k
    _ ≤ (e ^ 2 / (2 * (1 - e))) ^ k := pow_le_pow_of_le_one hq0 hq1.le (hk k)

end StatsLab.Kepler
