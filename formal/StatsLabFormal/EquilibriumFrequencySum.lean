/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

The squared linear frequencies at an equilibrium of a uniformly rotating gravity field
add up to twice the squared spin rate, plus the source density at the point.
-/
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Data.Matrix.Block
import Mathlib.Data.Complex.Basic
import Mathlib.Tactic

/-!
# Frequency sum rule for relative equilibria

In a frame spinning at the constant rate `w` a small displacement `x` from an equilibrium
obeys `x'' + 2 w × x' = H x`, with `H = G + |w|² I - w wᵀ`. `G` is the Jacobian of the force
per unit mass that depends on position. For gravity `tr G = - 4 π 𝒢 ρ`, zero in vacuum.
A mode `x = e^{λ t} v` satisfies `det (λ² I + 2 λ [w]ₓ - H) = 0`.

* `det_pencil`: this determinant is `s³ + (4|w|² - tr H) s² + (e₂(H) - 4 wᵀHw) s - det H`
  with `s = λ²`, for symmetric `H` and a spin axis in any direction.
* `freq_sq_sum`: the three values `ω² = -λ²`, real or complex, add up to `2 |w|² - tr G`.
* `freq_sq_lt`, `det_bound`: at a stable equilibrium in vacuum every `ω²` is below `2|w|²`
  and `- det H ≤ (2|w|²/3)³`.
* `trace_companion_sq`: the same sum for any number of bodies, as a trace.
-/

open Matrix

namespace StatsLab.EquilibriumFrequency

/-- Matrix of the cross product `x ↦ w × x`. -/
def cross (w : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![0, -w 2, w 1; w 2, 0, -w 0; -w 1, w 0, 0]

/-- Squared spin rate. -/
def spinSq (w : Fin 3 → ℝ) : ℝ := w 0 ^ 2 + w 1 ^ 2 + w 2 ^ 2

/-- A symmetric matrix from its six entries. -/
def sym (a b c d e f : ℝ) : Matrix (Fin 3) (Fin 3) ℝ := !![a, d, e; d, b, f; e, f, c]

/-- Force Jacobian plus the centrifugal term `|w|² I - w wᵀ`. -/
def effective (G : Matrix (Fin 3) (Fin 3) ℝ) (w : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  G + spinSq w • (1 : Matrix (Fin 3) (Fin 3) ℝ) - vecMulVec w w

/-- Second invariant `e₂(H)` minus the gyroscopic term `4 wᵀ H w`. -/
def middle (H : Matrix (Fin 3) (Fin 3) ℝ) (w : Fin 3 → ℝ) : ℝ :=
  H 0 0 * H 1 1 + H 0 0 * H 2 2 + H 1 1 * H 2 2 - H 0 1 * H 1 0 - H 0 2 * H 2 0
    - H 1 2 * H 2 1 - 4 * (w ⬝ᵥ H *ᵥ w)

/-- Characteristic determinant of the gyroscopic system, in the variable `λ`. -/
theorem det_pencil (a b c d e f l : ℝ) (w : Fin 3 → ℝ) :
    (l ^ 2 • (1 : Matrix (Fin 3) (Fin 3) ℝ) + (2 * l) • cross w - sym a b c d e f).det
      = (l ^ 2) ^ 3 + (4 * spinSq w - (sym a b c d e f).trace) * (l ^ 2) ^ 2
        + middle (sym a b c d e f) w * l ^ 2 - (sym a b c d e f).det := by
  simp [det_fin_three, trace_fin_three, cross, sym, spinSq, middle, dotProduct, mulVec,
    Fin.sum_univ_three]
  ring

/-- The centrifugal term adds `2 |w|²` to the trace. -/
theorem trace_effective (G : Matrix (Fin 3) (Fin 3) ℝ) (w : Fin 3 → ℝ) :
    (effective G w).trace = G.trace + 2 * spinSq w := by
  simp [effective, trace_fin_three, spinSq, dotProduct, Fin.sum_univ_three]
  ring

/-- **Frequency sum rule.** If the characteristic cubic in `s = λ²` has the roots `-p, -q, -r`
(real or complex squared frequencies), then `p + q + r = 2 |w|² - tr G`. -/
theorem freq_sq_sum {G : Matrix (Fin 3) (Fin 3) ℝ} {w : Fin 3 → ℝ} {m k : ℝ} {p q r : ℂ}
    (h : ∀ s : ℂ, s ^ 3 + ((4 * spinSq w - (effective G w).trace : ℝ) : ℂ) * s ^ 2 + m * s + k
      = (s + p) * (s + q) * (s + r)) :
    p + q + r = ((2 * spinSq w - G.trace : ℝ) : ℂ) := by
  have h0 := h 0
  have h1 := h 1
  have h2 := h (-1)
  rw [trace_effective] at h0 h1 h2
  push_cast at h0 h1 h2 ⊢
  linear_combination (-1 / 2 : ℂ) * h1 + (-1 / 2 : ℂ) * h2 + h0

/-- In vacuum the squared frequencies add up to `2 |w|²`, whatever the shape of the body. -/
theorem freq_sq_sum_vacuum {G : Matrix (Fin 3) (Fin 3) ℝ} {w : Fin 3 → ℝ} {m k : ℝ} {p q r : ℂ}
    (hG : G.trace = 0)
    (h : ∀ s : ℂ, s ^ 3 + ((4 * spinSq w - (effective G w).trace : ℝ) : ℂ) * s ^ 2 + m * s + k
      = (s + p) * (s + q) * (s + r)) :
    p + q + r = ((2 * spinSq w : ℝ) : ℂ) := by
  have := freq_sq_sum h
  rwa [hG, sub_zero] at this

/-- At a stable equilibrium every squared frequency is below the total. -/
theorem freq_sq_lt {S p q r : ℝ} (hp : 0 < p) (hq : 0 < q) (hr : 0 < r) (h : p + q + r = S) :
    p < S ∧ q < S ∧ r < S := by
  refine ⟨?_, ?_, ?_⟩ <;> linarith

/-- The product of the squared frequencies, which is `- det H`, is at most `(S/3)³`. -/
theorem det_bound {S p q r : ℝ} (hp : 0 < p) (hq : 0 < q) (hr : 0 < r) (h : p + q + r = S) :
    p * q * r ≤ (S / 3) ^ 3 := by
  subst h
  nlinarith [mul_nonneg hp.le (sq_nonneg (q - r)), mul_nonneg hq.le (sq_nonneg (p - r)),
    mul_nonneg hr.le (sq_nonneg (p - q)), mul_nonneg hp.le (sq_nonneg (p - q)),
    mul_nonneg hp.le (sq_nonneg (p - r)), mul_nonneg hq.le (sq_nonneg (p - q)),
    mul_nonneg hq.le (sq_nonneg (q - r)), mul_nonneg hr.le (sq_nonneg (p - r)),
    mul_nonneg hr.le (sq_nonneg (q - r))]

/-- The middle coefficient of a stable equilibrium is at most `S²/3`. -/
theorem middle_bound {S p q r : ℝ} (h : p + q + r = S) :
    p * q + p * r + q * r ≤ S ^ 2 / 3 := by
  subst h
  nlinarith [sq_nonneg (p - q), sq_nonneg (p - r), sq_nonneg (q - r)]

/-- For `x'' + 2 W x' = J x` in any dimension, the first-order matrix `A` has
`tr A² = 2 tr J + 4 tr W²`. With `N` bodies `tr J = 2 N |w|²` and `tr W² = -2 N |w|²`, so
`-tr A² / 2`, the sum of the `3 N` squared frequencies, is `2 N |w|²`. -/
theorem trace_companion_sq {n : Type*} [Fintype n] [DecidableEq n] (J W : Matrix n n ℝ) :
    (fromBlocks 0 1 J (-(2 : ℝ) • W) * fromBlocks 0 1 J (-(2 : ℝ) • W)).trace
      = 2 * J.trace + 4 * (W * W).trace := by
  have h (A B C D : Matrix n n ℝ) : (fromBlocks A B C D).trace = A.trace + D.trace := by
    simp [Matrix.trace, Fintype.sum_sum_type]
  rw [fromBlocks_multiply, h]
  simp only [Matrix.zero_mul, Matrix.one_mul, Matrix.mul_one, zero_add, Matrix.smul_mul,
    Matrix.mul_smul, trace_add, trace_smul, smul_eq_mul]
  ring

/-- `tr [w]ₓ² = - 2 |w|²`. -/
theorem trace_cross_sq (w : Fin 3 → ℝ) : (cross w * cross w).trace = -2 * spinSq w := by
  simp [cross, trace_fin_three, spinSq]
  ring

end StatsLab.EquilibriumFrequency
