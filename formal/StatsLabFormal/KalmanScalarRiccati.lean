/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

The scalar Kalman filter for a random walk: information form, the Riccati map, its
unique positive fixed point and geometric convergence.
-/
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# The scalar Riccati recursion

State `x_{k+1} = x_k + w_k`, `Var w = Q`; measurement `y_k = x_k + v_k`, `Var v = R`.
A measurement scale `h ≠ 0` reduces to this case with `R / h²`. With prior variance `P`:

* `posterior R P = P R / (P + R)` is the updated variance; `posterior_inv` is the
  information form `1 / P⁺ = 1 / P + 1 / R`, and `posterior_le_min` says the update is
  at least as good as the prior and as the measurement alone.
* `riccati Q R P = posterior R P + Q` is the next prior variance.
* `riccati_sub`: `f x - f y = R² (x - y) / ((x + R) (y + R))`.
* `riccati_contract`: on `[Q, ∞)`, where every iterate lies after one step, `f` is a
  contraction with constant `(R / (Q + R))²`.
* `steady Q R = (Q + √(Q² + 4 Q R)) / 2` is the unique non-negative fixed point
  (`riccati_steady`, `steady_unique`).
* `riccati_iterate_dist` and `tendsto_steady`: from any `P₀ ≥ 0` the variance converges
  to `steady Q R` geometrically with ratio `(R / (Q + R))²`, so the filter forgets its
  initial variance at that rate.
-/

open Filter Topology

namespace StatsLab.KalmanScalar

/-- Posterior variance after one measurement of variance `R`. -/
noncomputable def posterior (R P : ℝ) : ℝ := P * R / (P + R)

/-- Prior variance at the next step: update, then add the process noise `Q`. -/
noncomputable def riccati (Q R P : ℝ) : ℝ := posterior R P + Q

/-- The steady-state prior variance. -/
noncomputable def steady (Q R : ℝ) : ℝ := (Q + Real.sqrt (Q ^ 2 + 4 * Q * R)) / 2

variable {Q R P : ℝ}

/-- Information form of the scalar update. -/
theorem posterior_inv (hP : 0 < P) (hR : 0 < R) : (posterior R P)⁻¹ = P⁻¹ + R⁻¹ := by
  have hP' : P ≠ 0 := hP.ne'
  have hR' : R ≠ 0 := hR.ne'
  have hPR : P + R ≠ 0 := by positivity
  unfold posterior
  field_simp
  ring

/-- The update is no worse than the prior or the measurement alone. -/
theorem posterior_le_min (hP : 0 ≤ P) (hR : 0 < R) : posterior R P ≤ min P R := by
  have hPR : 0 < P + R := by linarith
  unfold posterior
  rw [le_min_iff, div_le_iff₀ hPR, div_le_iff₀ hPR]
  constructor <;> nlinarith [mul_nonneg hP hR.le, mul_nonneg hP hP, mul_nonneg hR.le hR.le]

theorem riccati_sub (hR : 0 < R) {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    riccati Q R x - riccati Q R y = R ^ 2 * (x - y) / ((x + R) * (y + R)) := by
  have hx' : x + R ≠ 0 := by linarith
  have hy' : y + R ≠ 0 := by linarith
  unfold riccati posterior
  field_simp
  ring

theorem riccati_monotoneOn (hR : 0 < R) : MonotoneOn (riccati Q R) (Set.Ici 0) := by
  intro x hx y hy hxy
  have hx0 : 0 ≤ x := hx
  have hy0 : 0 ≤ y := hy
  have h := riccati_sub (Q := Q) hR hy0 hx0
  have : 0 ≤ R ^ 2 * (y - x) / ((y + R) * (x + R)) :=
    div_nonneg (mul_nonneg (sq_nonneg R) (by linarith)) (by positivity)
  show riccati Q R x ≤ riccati Q R y
  linarith

theorem le_riccati (hR : 0 < R) {x : ℝ} (hx : 0 ≤ x) : Q ≤ riccati Q R x := by
  have hxR : 0 < x + R := by linarith
  have : 0 ≤ posterior R x := div_nonneg (mul_nonneg hx hR.le) hxR.le
  unfold riccati
  linarith

/-- Contraction on `[Q, ∞)`. -/
theorem riccati_contract (hQ : 0 ≤ Q) (hR : 0 < R) {x y : ℝ} (hx : Q ≤ x) (hy : Q ≤ y) :
    |riccati Q R x - riccati Q R y| ≤ (R / (Q + R)) ^ 2 * |x - y| := by
  have hx0 : 0 ≤ x := le_trans hQ hx
  have hy0 : 0 ≤ y := le_trans hQ hy
  have hxy : 0 < (x + R) * (y + R) := by positivity
  have hQR : 0 < Q + R := by linarith
  rw [riccati_sub hR hx0 hy0, abs_div, abs_mul, abs_of_pos hxy, abs_of_pos (pow_pos hR 2)]
  have key : R ^ 2 / ((x + R) * (y + R)) ≤ (R / (Q + R)) ^ 2 := by
    rw [div_pow, div_le_div_iff₀ hxy (pow_pos hQR 2)]
    have h1 : (Q + R) ^ 2 ≤ (x + R) * (y + R) := by nlinarith
    exact mul_le_mul_of_nonneg_left h1 (sq_nonneg R)
  calc R ^ 2 * |x - y| / ((x + R) * (y + R))
      = R ^ 2 / ((x + R) * (y + R)) * |x - y| := by ring
    _ ≤ (R / (Q + R)) ^ 2 * |x - y| := mul_le_mul_of_nonneg_right key (abs_nonneg _)

theorem le_steady (hQ : 0 ≤ Q) (hR : 0 < R) : Q ≤ steady Q R := by
  have h : Real.sqrt (Q ^ 2) ≤ Real.sqrt (Q ^ 2 + 4 * Q * R) :=
    Real.sqrt_le_sqrt (by nlinarith [mul_nonneg hQ hR.le])
  rw [Real.sqrt_sq hQ] at h
  unfold steady
  linarith

theorem riccati_steady (hQ : 0 ≤ Q) (hR : 0 < R) : riccati Q R (steady Q R) = steady Q R := by
  have ht : Real.sqrt (Q ^ 2 + 4 * Q * R) ^ 2 = Q ^ 2 + 4 * Q * R :=
    Real.sq_sqrt (by nlinarith [mul_nonneg hQ hR.le])
  have hs : Q ≤ steady Q R := le_steady hQ hR
  have hne : steady Q R + R ≠ 0 := by linarith
  unfold riccati posterior
  rw [div_add' _ _ _ hne, div_eq_iff hne]
  unfold steady
  linear_combination (-1 / 4 : ℝ) * ht

/-- The non-negative fixed point is unique. -/
theorem steady_unique (hQ : 0 ≤ Q) (hR : 0 < R) (hP : 0 ≤ P) (h : riccati Q R P = P) :
    P = steady Q R := by
  have hPR : P + R ≠ 0 := by linarith
  have hQP : Q ≤ P := by
    have := le_riccati (Q := Q) hR hP
    rwa [h] at this
  have h2 : P * R / (P + R) = P - Q := by
    unfold riccati posterior at h
    linarith
  rw [div_eq_iff hPR] at h2
  have hsq : Q ^ 2 + 4 * Q * R = (2 * P - Q) ^ 2 := by
    linear_combination (4 : ℝ) * h2
  have hsr : Real.sqrt (Q ^ 2 + 4 * Q * R) = 2 * P - Q := by
    rw [hsq]
    exact Real.sqrt_sq (by linarith)
  unfold steady
  rw [hsr]
  linarith

private theorem iterate_nonneg (hQ : 0 ≤ Q) (hR : 0 < R) {P₀ : ℝ} (hP₀ : 0 ≤ P₀) (k : ℕ) :
    0 ≤ (riccati Q R)^[k] P₀ := by
  induction k with
  | zero => simpa using hP₀
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    exact le_trans hQ (le_riccati hR ih)

/-- Geometric convergence of the variance recursion. -/
theorem riccati_iterate_dist (hQ : 0 ≤ Q) (hR : 0 < R) {P₀ : ℝ} (hP₀ : 0 ≤ P₀) (k : ℕ) :
    |(riccati Q R)^[k + 1] P₀ - steady Q R| ≤
      ((R / (Q + R)) ^ 2) ^ k * |riccati Q R P₀ - steady Q R| := by
  have hs : riccati Q R (steady Q R) = steady Q R := riccati_steady hQ hR
  have hsQ : Q ≤ steady Q R := le_steady hQ hR
  induction k with
  | zero => simp
  | succ k ih =>
    have ha : Q ≤ (riccati Q R)^[k + 1] P₀ := by
      rw [Function.iterate_succ_apply']
      exact le_riccati hR (iterate_nonneg hQ hR hP₀ k)
    rw [Function.iterate_succ_apply']
    have hc := riccati_contract hQ hR ha hsQ
    rw [hs] at hc
    calc |riccati Q R ((riccati Q R)^[k + 1] P₀) - steady Q R|
        ≤ (R / (Q + R)) ^ 2 * |(riccati Q R)^[k + 1] P₀ - steady Q R| := hc
      _ ≤ (R / (Q + R)) ^ 2 * (((R / (Q + R)) ^ 2) ^ k * |riccati Q R P₀ - steady Q R|) :=
          mul_le_mul_of_nonneg_left ih (sq_nonneg _)
      _ = ((R / (Q + R)) ^ 2) ^ (k + 1) * |riccati Q R P₀ - steady Q R| := by ring

theorem tendsto_steady (hQ : 0 < Q) (hR : 0 < R) {P₀ : ℝ} (hP₀ : 0 ≤ P₀) :
    Tendsto (fun k => (riccati Q R)^[k] P₀) atTop (𝓝 (steady Q R)) := by
  have hQR : 0 < Q + R := by linarith
  have hx0 : 0 ≤ R / (Q + R) := by positivity
  have hx1 : R / (Q + R) < 1 := by rw [div_lt_one hQR]; linarith
  have hc0 : 0 ≤ (R / (Q + R)) ^ 2 := sq_nonneg _
  have hc1 : (R / (Q + R)) ^ 2 < 1 := by nlinarith
  rw [← tendsto_add_atTop_iff_nat 1]
  rw [tendsto_iff_norm_sub_tendsto_zero]
  have hlim : Tendsto (fun k : ℕ => ((R / (Q + R)) ^ 2) ^ k * |riccati Q R P₀ - steady Q R|)
      atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hc0 hc1).mul_const
      |riccati Q R P₀ - steady Q R|
  refine squeeze_zero (fun k => norm_nonneg _) (fun k => ?_) hlim
  rw [Real.norm_eq_abs]
  exact riccati_iterate_dist hQ.le hR hP₀ k

end StatsLab.KalmanScalar
