import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Topology.Instances.Matrix
import Mathlib.Tactic

/-!
# Returning to a point with velocity measurements alone

The deviation from a point or a reference path obeys `x'' = H x + G x' + u`. A coast maps position
and velocity by the blocks `A, B` (position) and `C, D` (velocity).

* `constant_deviation`: if `H x₀ = 0`, resting at `x₀` solves the closed loop for every continuous
  feedback of the measured velocity, with memory or not.
* `two_coasts`: after a stop, one coast shows the position in the velocity, and one impulse makes
  the second coast end at zero deviation.
* `coast_invertible`: a block that starts at zero with an invertible derivative is invertible after
  every short coast. The derivative of `B` is the identity and that of `C` is `H`.
* `holdable_iff`: so the rule exists for short coasts exactly when `det H ≠ 0`.
* `axis_errors`: the effect of the two measurement errors along one unstable axis, for equal coasts.
* `error_ge`, `error_eq`: the sum of their squares is at least `(5 + 4 √2) / k²`, and this is attained.

The file proves algebra. That `A, B, C, D` come from the differential equation, the hypothesis `hker`
and the independence of the errors are not part of it.
-/

open Matrix Filter Topology

namespace StatsLab.VelocityTargeting

variable {n : Type*} [Fintype n] [DecidableEq n]

omit [DecidableEq n] in
/-- A constant deviation in the kernel of `H` solves the closed loop for every feedback `F` of the
velocity history that is zero when the velocity always is. -/
theorem constant_deviation {H G : Matrix n n ℝ} {x₀ : n → ℝ} (h : H *ᵥ x₀ = 0)
    (F : ℝ → (ℝ → n → ℝ) → n → ℝ) (hF : ∀ t, F t (fun _ => 0) = 0) :
    ∃ x v : ℝ → n → ℝ, x 0 = x₀ ∧ v 0 = 0 ∧ (∀ t, HasDerivAt x (v t) t) ∧
      (∀ t, HasDerivAt v (H *ᵥ x t + G *ᵥ v t + F t v) t) ∧ ∀ t, x t = x₀ := by
  refine ⟨fun _ => x₀, fun _ => 0, rfl, rfl, fun t => hasDerivAt_const t x₀, fun t => ?_,
    fun _ => rfl⟩
  simpa [h, hF t] using hasDerivAt_const t (0 : n → ℝ)

/-- The impulse that turns the velocity after the first coast into the one that returns. -/
noncomputable def throw (A₁ C₁ A₂ B₂ : Matrix n n ℝ) : Matrix n n ℝ :=
  -(B₂⁻¹ * A₂ * A₁ * C₁⁻¹)

/-- Start at rest at `r`, coast, throw by a function of the velocity, coast: the position is zero. -/
theorem two_coasts {A₁ C₁ A₂ B₂ : Matrix n n ℝ} (hB : B₂.det ≠ 0) (hC : C₁.det ≠ 0) (r : n → ℝ) :
    A₂ *ᵥ (A₁ *ᵥ r) + B₂ *ᵥ (throw A₁ C₁ A₂ B₂ *ᵥ (C₁ *ᵥ r)) = 0 := by
  have hb : B₂ * B₂⁻¹ = 1 := Matrix.mul_nonsing_inv _ (isUnit_iff_ne_zero.2 hB)
  have hc : C₁⁻¹ * C₁ = 1 := Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.2 hC)
  have key : B₂ * (throw A₁ C₁ A₂ B₂ * C₁) = -(A₂ * A₁) := by
    calc B₂ * (throw A₁ C₁ A₂ B₂ * C₁)
        = -((B₂ * B₂⁻¹) * (A₂ * A₁) * (C₁⁻¹ * C₁)) := by
          simp only [throw, Matrix.neg_mul, Matrix.mul_neg, Matrix.mul_assoc]
      _ = -(A₂ * A₁) := by rw [hb, hc, Matrix.one_mul, Matrix.mul_one]
  rw [mulVec_mulVec, mulVec_mulVec, mulVec_mulVec, Matrix.mul_assoc, key, neg_mulVec,
    add_neg_cancel]

/-- A block that starts at zero with an invertible derivative is invertible soon after. -/
theorem coast_invertible {M : ℝ → Matrix n n ℝ} {L : Matrix n n ℝ} (h0 : M 0 = 0)
    (hM : ∀ i j, HasDerivAt (fun t => M t i j) (L i j) 0) (hL : L.det ≠ 0) :
    ∀ᶠ t in 𝓝[≠] (0 : ℝ), (M t).det ≠ 0 := by
  have hs : Tendsto (fun t : ℝ => t⁻¹ • M t) (𝓝[≠] 0) (𝓝 L) := by
    refine tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun j => ?_
    have := (hM i j).tendsto_slope_zero
    simpa [h0] using this
  have hd : Tendsto (fun t : ℝ => (t⁻¹ • M t).det) (𝓝[≠] 0) (𝓝 L.det) :=
    ((continuous_id.matrix_det).tendsto L).comp hs
  filter_upwards [hd.eventually_ne hL] with t ht h
  exact ht (by rw [det_smul, h, mul_zero])

/-- The rule works after all short coasts if `det H ≠ 0`; otherwise some deviation at rest is never
seen in the velocity (`hker`, by `constant_deviation` and uniqueness). -/
theorem holdable_iff {A B C : ℝ → Matrix n n ℝ} {H : Matrix n n ℝ} (hB0 : B 0 = 0) (hC0 : C 0 = 0)
    (hB : ∀ i j, HasDerivAt (fun t => B t i j) ((1 : Matrix n n ℝ) i j) 0)
    (hC : ∀ i j, HasDerivAt (fun t => C t i j) (H i j) 0) (hker : ∀ x, H *ᵥ x = 0 → ∀ t, C t *ᵥ x = 0) :
    H.det ≠ 0 ↔ ∀ᶠ t in 𝓝[≠] (0 : ℝ), (B t).det ≠ 0 ∧ (C t).det ≠ 0 ∧
      ∀ r, A t *ᵥ (A t *ᵥ r) + B t *ᵥ (throw (A t) (C t) (A t) (B t) *ᵥ (C t *ᵥ r)) = 0 := by
  constructor
  · intro h
    filter_upwards [coast_invertible hB0 hB (by simp), coast_invertible hC0 hC h] with t hb hc
    exact ⟨hb, hc, two_coasts hb hc⟩
  · intro h hH
    obtain ⟨t, -, hc, -⟩ := h.exists
    obtain ⟨x, hx, hz⟩ := Matrix.exists_mulVec_eq_zero_iff.2 hH
    exact hc (Matrix.exists_mulVec_eq_zero_iff.1 ⟨x, hx, hker x hz t⟩)

/-- Mean square position error over that of the velocity, for `s = sinh (k t)`. The first term comes
from the measurement at the throw, the second from the one at the stop before. -/
noncomputable def error (k s : ℝ) : ℝ :=
  ((1 + 2 * s ^ 2) / (k * s)) ^ 2 + (√(1 + s ^ 2) / (k * s)) ^ 2

theorem error_ge {k s : ℝ} (hk : 0 < k) (hs : 0 < s) : (5 + 4 * √2) / k ^ 2 ≤ error k s := by
  have h2 : √2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hq : √(1 + s ^ 2) ^ 2 = 1 + s ^ 2 := Real.sq_sqrt (by positivity)
  have : error k s - (5 + 4 * √2) / k ^ 2 = ((2 * s ^ 2 - √2) / (k * s)) ^ 2 := by
    unfold error
    field_simp
    rw [hq]
    linear_combination (-1 : ℝ) * h2
  nlinarith [sq_nonneg ((2 * s ^ 2 - √2) / (k * s))]

/-- The bound is attained by the coast with `sinh (k t) ^ 2 = 1 / √2`. -/
theorem error_eq {k s : ℝ} (hk : 0 < k) (hs : 0 < s) (h : 2 * s ^ 2 = √2) :
    error k s = (5 + 4 * √2) / k ^ 2 := by
  have h2 : √2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hq : √(1 + s ^ 2) ^ 2 = 1 + s ^ 2 := Real.sq_sqrt (by positivity)
  unfold error
  field_simp
  rw [hq]
  linear_combination (2 * s ^ 2 - √2) * h - h2

/-- Position and errors of one unstable axis. The gain is `-a` with `a = cosh² / sinh²`; the impulse
is computed from the measured velocity, so its error is `(-a - 1)` times that of the velocity. -/
theorem axis_errors {k t : ℝ} (hk : k ≠ 0) (ht : Real.sinh (k * t) ≠ 0) :
    let c := Real.cosh (k * t); let s := Real.sinh (k * t); let a := c ^ 2 / s ^ 2
    c * c + s / k * (-a * (k * s)) = 0 ∧ s / k * (-a - 1) = -((1 + 2 * s ^ 2) / (k * s)) ∧
      c * (s / k) + s / k * (-a * c) = -(c / (k * s)) := by
  have h := Real.cosh_sq (k * t)
  intro c s a
  have hs : s ≠ 0 := ht
  have hc : c ^ 2 = s ^ 2 + 1 := h
  refine ⟨?_, ?_, ?_⟩ <;> simp only [a] <;> field_simp
  · ring
  · linear_combination (-1 : ℝ) * hc
  · linear_combination (-c) * hc

end StatsLab.VelocityTargeting
