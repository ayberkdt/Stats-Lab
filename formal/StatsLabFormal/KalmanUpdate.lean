/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

The Kalman measurement update: Joseph form, optimality of the Kalman gain, and the
covariance decrease.
-/
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace

/-!
# The Kalman measurement update

Prior covariance `P` (`n × n`), measurement matrix `H` (`m × n`), measurement noise
covariance `R` (`m × m`). For any gain `K`, the estimate `x⁺ = x + K (y - H x)` has the
error covariance of the Joseph form

  `joseph P H R K = (1 - K H) P (1 - K H)ᵀ + K R Kᵀ`.

With the innovation covariance `S = H P Hᵀ + R` and the Kalman gain `K* = P Hᵀ S⁻¹`:

* `joseph_posSemidef`: the Joseph form is positive semidefinite for every gain. This is
  why filters propagate it instead of `(1 - K H) P` when the gain is suboptimal or
  rounded.
* `joseph_eq_completed_square`: `joseph K = P - K* S K*ᵀ + (K - K*) S (K - K*)ᵀ`.
* `gain_optimal`: `joseph K - joseph K*` is positive semidefinite, so the Kalman gain
  minimises the error covariance in the Loewner order among all linear gains, and
  `trace_gain_le` gives the mean-square-error version.
* `joseph_gain`: at `K*` the Joseph form equals the short form `P - P Hᵀ S⁻¹ H P`.
* `update_decreases`: `P - joseph K*` is positive semidefinite: a measurement update
  never increases the variance of any linear functional of the state.

All statements are over `ℝ`; `ᵀ` is the transpose.
-/

open Matrix

namespace StatsLab.Kalman

variable {n m : Type*} [Fintype n] [Fintype m] [DecidableEq n] [DecidableEq m]

/-- Error covariance after an update with an arbitrary gain `K` (Joseph form). -/
def joseph (P : Matrix n n ℝ) (H : Matrix m n ℝ) (R : Matrix m m ℝ)
    (K : Matrix n m ℝ) : Matrix n n ℝ :=
  (1 - K * H) * P * (1 - K * H)ᵀ + K * R * Kᵀ

/-- Innovation covariance `S = H P Hᵀ + R`. -/
def innovation (P : Matrix n n ℝ) (H : Matrix m n ℝ) (R : Matrix m m ℝ) :
    Matrix m m ℝ :=
  H * P * Hᵀ + R

/-- Kalman gain `K* = P Hᵀ S⁻¹`. -/
noncomputable def gain (P : Matrix n n ℝ) (H : Matrix m n ℝ) (R : Matrix m m ℝ) :
    Matrix n m ℝ :=
  P * Hᵀ * (innovation P H R)⁻¹

variable {P : Matrix n n ℝ} {H : Matrix m n ℝ} {R : Matrix m m ℝ}

private theorem psd_conj {A : Matrix m m ℝ} (hA : A.PosSemidef) (B : Matrix n m ℝ) :
    (B * A * Bᵀ).PosSemidef := by
  have h := hA.mul_mul_conjTranspose_same B
  rwa [conjTranspose_eq_transpose_of_trivial] at h

private theorem psd_transpose {A : Matrix n n ℝ} (h : A.PosSemidef) : Aᵀ = A := by
  have h' := h.isHermitian.eq
  rwa [conjTranspose_eq_transpose_of_trivial] at h'

private theorem joseph_expand (P : Matrix n n ℝ) (H : Matrix m n ℝ) (R : Matrix m m ℝ)
    (K : Matrix n m ℝ) :
    joseph P H R K = P - K * H * P - P * Hᵀ * Kᵀ + K * innovation P H R * Kᵀ := by
  unfold joseph innovation
  simp only [Matrix.transpose_sub, Matrix.transpose_one, Matrix.transpose_mul, Matrix.sub_mul, Matrix.mul_sub,
    Matrix.add_mul, Matrix.mul_add, Matrix.one_mul, Matrix.mul_one, Matrix.mul_assoc]
  abel

private theorem innovation_symm (hPt : Pᵀ = P) (hRt : Rᵀ = R) :
    (innovation P H R)ᵀ = innovation P H R := by
  unfold innovation
  simp [Matrix.transpose_add, Matrix.transpose_mul, hPt, hRt, Matrix.mul_assoc]

private theorem gain_mul_innovation (hS : IsUnit (innovation P H R).det) :
    gain P H R * innovation P H R = P * Hᵀ := by
  unfold gain
  rw [Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hS, Matrix.mul_one]

private theorem gain_transpose (hPt : Pᵀ = P) (hRt : Rᵀ = R) :
    (gain P H R)ᵀ = (innovation P H R)⁻¹ * H * P := by
  unfold gain
  rw [Matrix.transpose_mul, Matrix.transpose_nonsing_inv, innovation_symm hPt hRt,
    Matrix.transpose_mul, Matrix.transpose_transpose, hPt, ← Matrix.mul_assoc]

private theorem innovation_mul_gain_transpose (hPt : Pᵀ = P) (hRt : Rᵀ = R)
    (hS : IsUnit (innovation P H R).det) :
    innovation P H R * (gain P H R)ᵀ = H * P := by
  rw [gain_transpose hPt hRt, ← Matrix.mul_assoc, ← Matrix.mul_assoc,
    Matrix.mul_nonsing_inv _ hS, Matrix.one_mul]

private theorem gain_sandwich (hPt : Pᵀ = P) (hRt : Rᵀ = R)
    (hS : IsUnit (innovation P H R).det) :
    gain P H R * innovation P H R * (gain P H R)ᵀ =
      P * Hᵀ * (innovation P H R)⁻¹ * H * P := by
  rw [Matrix.mul_assoc, innovation_mul_gain_transpose hPt hRt hS, ← Matrix.mul_assoc]
  rfl

/-- The Joseph form is positive semidefinite for every gain. -/
theorem joseph_posSemidef (hP : P.PosSemidef) (hR : R.PosSemidef) (K : Matrix n m ℝ) :
    (joseph P H R K).PosSemidef := by
  unfold joseph
  have h1 := hP.mul_mul_conjTranspose_same (1 - K * H)
  rw [conjTranspose_eq_transpose_of_trivial] at h1
  exact h1.add (psd_conj hR K)

/-- The innovation covariance is positive definite when `R` is. -/
theorem innovation_posDef (hP : P.PosSemidef) (hR : R.PosDef) :
    (innovation P H R).PosDef := by
  have h1 := hP.mul_mul_conjTranspose_same H
  rw [conjTranspose_eq_transpose_of_trivial] at h1
  exact Matrix.PosDef.posSemidef_add h1 hR

/-- **Completed square.** Needs only the symmetry of `P`, `R` and an invertible `S`. -/
theorem joseph_eq_completed_square (hPt : Pᵀ = P) (hRt : Rᵀ = R)
    (hS : IsUnit (innovation P H R).det) (K : Matrix n m ℝ) :
    joseph P H R K =
      P - gain P H R * innovation P H R * (gain P H R)ᵀ +
        (K - gain P H R) * innovation P H R * (K - gain P H R)ᵀ := by
  have hGS := gain_mul_innovation hS (P := P) (H := H) (R := R)
  have hSG := innovation_mul_gain_transpose hPt hRt hS
  have a : K * innovation P H R * (gain P H R)ᵀ = K * H * P := by
    rw [Matrix.mul_assoc K, hSG, Matrix.mul_assoc]
  have b : gain P H R * innovation P H R * Kᵀ = P * Hᵀ * Kᵀ := by rw [hGS]
  have c : (K - gain P H R) * innovation P H R * (K - gain P H R)ᵀ =
      K * innovation P H R * Kᵀ - K * innovation P H R * (gain P H R)ᵀ -
        gain P H R * innovation P H R * Kᵀ +
        gain P H R * innovation P H R * (gain P H R)ᵀ := by
    rw [Matrix.transpose_sub]
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc]
    abel
  rw [joseph_expand, c, a, b]
  abel

/-- At the Kalman gain the Joseph form is the short form `P - P Hᵀ S⁻¹ H P`. -/
theorem joseph_gain (hPt : Pᵀ = P) (hRt : Rᵀ = R) (hS : IsUnit (innovation P H R).det) :
    joseph P H R (gain P H R) = P - P * Hᵀ * (innovation P H R)⁻¹ * H * P := by
  rw [joseph_eq_completed_square hPt hRt hS (gain P H R)]
  simp only [sub_self, Matrix.zero_mul, Matrix.transpose_zero, Matrix.mul_zero, add_zero]
  rw [gain_sandwich hPt hRt hS]

/-- **Optimality of the Kalman gain** in the Loewner order. -/
theorem gain_optimal (hP : P.PosSemidef) (hR : R.PosDef) (K : Matrix n m ℝ) :
    (joseph P H R K - joseph P H R (gain P H R)).PosSemidef := by
  have hSd := innovation_posDef (H := H) hP hR
  have hPt := psd_transpose hP
  have hRt := psd_transpose hR.posSemidef
  have hS : IsUnit (innovation P H R).det := (isUnit_iff_isUnit_det _).mp hSd.isUnit
  have e := joseph_eq_completed_square hPt hRt hS K
  have e' := joseph_eq_completed_square hPt hRt hS (gain P H R)
  have h2 := psd_conj hSd.posSemidef (K - gain P H R)
  have : joseph P H R K - joseph P H R (gain P H R) =
      (K - gain P H R) * innovation P H R * (K - gain P H R)ᵀ := by
    rw [e, e']
    simp only [sub_self, Matrix.zero_mul, Matrix.transpose_zero, Matrix.mul_zero, add_zero]
    abel
  rw [this]
  exact h2

/-- The Kalman gain minimises the total mean-square error `trace (joseph K)`. -/
theorem trace_gain_le (hP : P.PosSemidef) (hR : R.PosDef) (K : Matrix n m ℝ) :
    (joseph P H R (gain P H R)).trace ≤ (joseph P H R K).trace := by
  have h := (gain_optimal (H := H) hP hR K).trace_nonneg
  rw [Matrix.trace_sub] at h
  linarith

/-- **A measurement update never increases the covariance.** -/
theorem update_decreases (hP : P.PosSemidef) (hR : R.PosDef) :
    (P - joseph P H R (gain P H R)).PosSemidef := by
  have hSd := innovation_posDef (H := H) hP hR
  have hPt := psd_transpose hP
  have hRt := psd_transpose hR.posSemidef
  have hS : IsUnit (innovation P H R).det := (isUnit_iff_isUnit_det _).mp hSd.isUnit
  have e := joseph_eq_completed_square hPt hRt hS (gain P H R)
  have h2 := psd_conj hSd.posSemidef (gain P H R)
  have : P - joseph P H R (gain P H R) =
      gain P H R * innovation P H R * (gain P H R)ᵀ := by
    rw [e]
    simp only [sub_self, Matrix.zero_mul, Matrix.transpose_zero, Matrix.mul_zero, add_zero]
    abel
  rw [this]
  exact h2

end StatsLab.Kalman
