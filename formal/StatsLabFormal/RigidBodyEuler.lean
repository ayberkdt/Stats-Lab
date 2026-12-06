/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Torque-free rigid body: conservation laws, stability of rotation about the extreme axes and
instability about the intermediate axis.
-/
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow

/-!
# Euler's equations of a torque-free rigid body

Library function backed: the inertia identification of
`src/uncertis/inverse/identification/inertia.py`, which integrates Euler's equations
`I₁ ω₁' = (I₂ - I₃) ω₂ ω₃` (and cyclic) by RK4 and fits the inertia entries. The
statements below are the invariants such a simulation must respect.

`EulerSolution I₁ I₂ I₃ ω₁ ω₂ ω₃`: at every time the body rates have derivatives that
satisfy the three torque-free Euler equations in principal axes.

* `energy_conserved`: `2T = I₁ ω₁² + I₂ ω₂² + I₃ ω₃²` is constant.
* `momentum_conserved`: `|L|² = I₁² ω₁² + I₂² ω₂² + I₃² ω₃²` is constant.
* `transverse_conserved`: `I₁ · 2T - |L|² = I₂ (I₁ - I₂) ω₂² + I₃ (I₁ - I₃) ω₃²` is
  constant, whatever the moments.
* `extreme_axis_bound`: if axis 1 has the largest or the smallest moment
  (`(I₁ - I₂)(I₁ - I₃) > 0`), the transverse rates obey
  `ω₂(t)² ≤ V(0) / (I₂ (I₁ - I₂))` and `ω₃(t)² ≤ V(0) / (I₃ (I₁ - I₃))` for all `t`, with
  `V(0) = I₂ (I₁ - I₂) ω₂(0)² + I₃ (I₁ - I₃) ω₃(0)²`. A small initial wobble stays small:
  rotation about the major or minor axis is (nonlinearly) Lyapunov stable.
* `linear_rate_pos_iff`: the linearised rate `(I₁ - I₂)(I₁ - I₃) / (I₂ I₃)` is positive
  exactly when axis 1 is the major or the minor axis.
* `separatrix_solution`, `separatrix_constants`: for `I₁ > I₂ > I₃ > 0` the functions
  `ω₂ = Ω (s² - 1)/(s² + 1)`, `ω₁ = 2 a s/(s² + 1)`, `ω₃ = 2 b s/(s² + 1)` with
  `s = e^{κ t}` solve Euler's equations exactly (`ω₂ = Ω tanh κt`, `ω₁, ω₃ ∝ sech κt`),
  with `κ = Ω √((I₁ - I₂)(I₂ - I₃)/(I₁ I₃))`.
* `intermediate_axis_unstable`: for every spin rate `Ω > 0` about the intermediate axis
  there is an exact solution that passes arbitrarily close to the steady spin
  `(0, -Ω, 0)` and has `ω₂ = 0` at `t = 0`, at distance `Ω` from it (the "tennis-racket"
  or Dzhanibekov flip). Time shifts of solutions are solutions, so the steady spin about
  the intermediate axis is not Lyapunov stable.

Sources: Landau and Lifshitz, *Mechanics*, 3rd ed. 1976, §§35–37 (Euler's equations, the
separatrix); Goldstein, Poole, Safko 2002, §5.6; Ashbaugh, Chicone, Cushman, "The twisting
tennis racket", J. Dyn. Differ. Equ. 3 (1991) 67–85. Read status: citation only.
-/

open Real

namespace StatsLab.RigidBody

/-- The rates `ω` solve the torque-free Euler equations in principal axes at every time. -/
def EulerSolution (I₁ I₂ I₃ : ℝ) (ω₁ ω₂ ω₃ : ℝ → ℝ) : Prop :=
  ∀ t, ∃ d₁ d₂ d₃ : ℝ, HasDerivAt ω₁ d₁ t ∧ HasDerivAt ω₂ d₂ t ∧ HasDerivAt ω₃ d₃ t ∧
    I₁ * d₁ = (I₂ - I₃) * ω₂ t * ω₃ t ∧ I₂ * d₂ = (I₃ - I₁) * ω₃ t * ω₁ t ∧
    I₃ * d₃ = (I₁ - I₂) * ω₁ t * ω₂ t

lemma hasDerivAt_sq {f : ℝ → ℝ} {f' t : ℝ} (h : HasDerivAt f f' t) :
    HasDerivAt (fun s => f s ^ 2) (2 * f t * f') t := by
  simpa using h.fun_pow 2

lemma const_of_deriv_zero {f : ℝ → ℝ} (h : ∀ t, HasDerivAt f 0 t) (a b : ℝ) : f a = f b :=
  is_const_of_deriv_eq_zero (fun t => (h t).differentiableAt) (fun t => (h t).deriv) a b

variable {I₁ I₂ I₃ : ℝ} {ω₁ ω₂ ω₃ : ℝ → ℝ}

/-- **Kinetic energy is conserved.** -/
theorem energy_conserved (h : EulerSolution I₁ I₂ I₃ ω₁ ω₂ ω₃) (s t : ℝ) :
    I₁ * ω₁ s ^ 2 + I₂ * ω₂ s ^ 2 + I₃ * ω₃ s ^ 2
      = I₁ * ω₁ t ^ 2 + I₂ * ω₂ t ^ 2 + I₃ * ω₃ t ^ 2 := by
  refine const_of_deriv_zero (f := fun t => I₁ * ω₁ t ^ 2 + I₂ * ω₂ t ^ 2 + I₃ * ω₃ t ^ 2)
    (fun t => ?_) s t
  obtain ⟨d₁, d₂, d₃, h₁, h₂, h₃, e₁, e₂, e₃⟩ := h t
  refine ((((hasDerivAt_sq h₁).const_mul I₁).add ((hasDerivAt_sq h₂).const_mul I₂)).add
    ((hasDerivAt_sq h₃).const_mul I₃)).congr_deriv ?_
  linear_combination (2 * ω₁ t) * e₁ + (2 * ω₂ t) * e₂ + (2 * ω₃ t) * e₃

/-- **The magnitude of the angular momentum is conserved.** -/
theorem momentum_conserved (h : EulerSolution I₁ I₂ I₃ ω₁ ω₂ ω₃) (s t : ℝ) :
    I₁ ^ 2 * ω₁ s ^ 2 + I₂ ^ 2 * ω₂ s ^ 2 + I₃ ^ 2 * ω₃ s ^ 2
      = I₁ ^ 2 * ω₁ t ^ 2 + I₂ ^ 2 * ω₂ t ^ 2 + I₃ ^ 2 * ω₃ t ^ 2 := by
  refine const_of_deriv_zero
    (f := fun t => I₁ ^ 2 * ω₁ t ^ 2 + I₂ ^ 2 * ω₂ t ^ 2 + I₃ ^ 2 * ω₃ t ^ 2) (fun t => ?_) s t
  obtain ⟨d₁, d₂, d₃, h₁, h₂, h₃, e₁, e₂, e₃⟩ := h t
  refine ((((hasDerivAt_sq h₁).const_mul (I₁ ^ 2)).add ((hasDerivAt_sq h₂).const_mul (I₂ ^ 2))).add
    ((hasDerivAt_sq h₃).const_mul (I₃ ^ 2))).congr_deriv ?_
  linear_combination (2 * I₁ * ω₁ t) * e₁ + (2 * I₂ * ω₂ t) * e₂ + (2 * I₃ * ω₃ t) * e₃

/-- **The transverse quadratic form `I₁ · 2T - |L|²` is conserved.** -/
theorem transverse_conserved (h : EulerSolution I₁ I₂ I₃ ω₁ ω₂ ω₃) (s t : ℝ) :
    I₂ * (I₁ - I₂) * ω₂ s ^ 2 + I₃ * (I₁ - I₃) * ω₃ s ^ 2
      = I₂ * (I₁ - I₂) * ω₂ t ^ 2 + I₃ * (I₁ - I₃) * ω₃ t ^ 2 := by
  refine const_of_deriv_zero
    (f := fun t => I₂ * (I₁ - I₂) * ω₂ t ^ 2 + I₃ * (I₁ - I₃) * ω₃ t ^ 2) (fun t => ?_) s t
  obtain ⟨d₁, d₂, d₃, h₁, h₂, h₃, e₁, e₂, e₃⟩ := h t
  refine (((hasDerivAt_sq h₂).const_mul (I₂ * (I₁ - I₂))).add
    ((hasDerivAt_sq h₃).const_mul (I₃ * (I₁ - I₃)))).congr_deriv ?_
  linear_combination (2 * (I₁ - I₂) * ω₂ t) * e₂ + (2 * (I₁ - I₃) * ω₃ t) * e₃

lemma sq_le_of_quadratic {c₂ c₃ x y V : ℝ} (hc : 0 < c₂ * c₃) (hV : c₂ * x ^ 2 + c₃ * y ^ 2 = V) :
    x ^ 2 ≤ V / c₂ := by
  rcases lt_or_gt_of_ne (left_ne_zero_of_mul hc.ne') with h | h
  · have h3 : c₃ < 0 := by
      by_contra h3
      push Not at h3
      nlinarith
    rw [le_div_iff_of_neg h]
    nlinarith [mul_nonneg (neg_nonneg.2 h3.le) (sq_nonneg y)]
  · have h3 : 0 < c₃ := by
      by_contra h3
      push Not at h3
      nlinarith
    rw [le_div_iff₀ h]
    nlinarith [mul_nonneg h3.le (sq_nonneg y)]

/-- **Rotation about the major or the minor axis is stable**: the transverse rates stay
bounded by their initial size for all time. -/
theorem extreme_axis_bound (h : EulerSolution I₁ I₂ I₃ ω₁ ω₂ ω₃) (hI₂ : 0 < I₂) (hI₃ : 0 < I₃)
    (hI : 0 < (I₁ - I₂) * (I₁ - I₃)) (t : ℝ) :
    ω₂ t ^ 2 ≤ (I₂ * (I₁ - I₂) * ω₂ 0 ^ 2 + I₃ * (I₁ - I₃) * ω₃ 0 ^ 2) / (I₂ * (I₁ - I₂)) ∧
    ω₃ t ^ 2 ≤ (I₂ * (I₁ - I₂) * ω₂ 0 ^ 2 + I₃ * (I₁ - I₃) * ω₃ 0 ^ 2) / (I₃ * (I₁ - I₃)) := by
  have hV := transverse_conserved h t 0
  have hc : 0 < I₂ * (I₁ - I₂) * (I₃ * (I₁ - I₃)) := by
    nlinarith [mul_pos (mul_pos hI₂ hI₃) hI]
  refine ⟨sq_le_of_quadratic hc hV, sq_le_of_quadratic (c₃ := I₂ * (I₁ - I₂)) (y := ω₂ t)
    (lt_of_lt_of_eq hc (mul_comm _ _)) (by linarith)⟩

/-- The linearised rate about axis 1 is positive exactly at the major and the minor axis. -/
theorem linear_rate_pos_iff (hI₂ : 0 < I₂) (hI₃ : 0 < I₃) :
    0 < (I₁ - I₂) * (I₁ - I₃) / (I₂ * I₃) ↔ (I₂ < I₁ ∧ I₃ < I₁) ∨ (I₁ < I₂ ∧ I₁ < I₃) := by
  rw [div_pos_iff_of_pos_right (mul_pos hI₂ hI₃), mul_pos_iff]
  simp only [sub_pos, sub_neg]

/-! ### The separatrix and the intermediate axis -/

/-- **Exact heteroclinic solution.** If `I₂ Ω κ = (I₃ - I₁) a b`,
`I₁ a κ = -(I₂ - I₃) Ω b` and `I₃ b κ = -(I₁ - I₂) Ω a`, the rates
`ω₁ = 2 a s/(s² + 1)`, `ω₂ = Ω (s² - 1)/(s² + 1)`, `ω₃ = 2 b s/(s² + 1)`, `s = e^{κ t}`,
solve Euler's equations. -/
theorem separatrix_solution {Ω κ a b : ℝ} (C₁ : I₂ * Ω * κ = (I₃ - I₁) * a * b)
    (C₂ : I₁ * a * κ = -((I₂ - I₃) * Ω * b)) (C₃ : I₃ * b * κ = -((I₁ - I₂) * Ω * a)) :
    EulerSolution I₁ I₂ I₃ (fun t => 2 * a * exp (κ * t) / (exp (κ * t) ^ 2 + 1))
      (fun t => Ω * (exp (κ * t) ^ 2 - 1) / (exp (κ * t) ^ 2 + 1))
      (fun t => 2 * b * exp (κ * t) / (exp (κ * t) ^ 2 + 1)) := by
  simp only [EulerSolution]
  intro t
  have hs : HasDerivAt (fun t => exp (κ * t)) (exp (κ * t) * κ) t :=
    (((hasDerivAt_id' t).const_mul κ).exp).congr_deriv (by ring)
  have hs2 := hasDerivAt_sq hs
  have hD : exp (κ * t) ^ 2 + 1 ≠ 0 := by positivity
  have h₁ := (hs.const_mul (2 * a)).div (hs2.add_const 1) hD
  have h₂ := ((hs2.sub_const 1).const_mul Ω).div (hs2.add_const 1) hD
  have h₃ := (hs.const_mul (2 * b)).div (hs2.add_const 1) hD
  refine ⟨_, _, _, h₁, h₂, h₃, ?_, ?_, ?_⟩ <;> simp only [div_eq_mul_inv, ← inv_pow]
  · linear_combination
      (2 * exp (κ * t) * (1 - exp (κ * t) ^ 2) * (exp (κ * t) ^ 2 + 1)⁻¹ ^ 2) * C₂
  · linear_combination (4 * exp (κ * t) ^ 2 * (exp (κ * t) ^ 2 + 1)⁻¹ ^ 2) * C₁
  · linear_combination
      (2 * exp (κ * t) * (1 - exp (κ * t) ^ 2) * (exp (κ * t) ^ 2 + 1)⁻¹ ^ 2) * C₃

/-- Constants of the separatrix: for `r² = (I₁ - I₂)(I₂ - I₃) I₁ I₃`,
`q² = (I₁ - I₃)(I₁ - I₂) I₂ I₃` and any `f`, take `Ω = I₁ I₃ q f`, `κ = r q f`,
`a = r I₂ I₃ f`, `b = -(I₁ - I₂) I₁ I₂ I₃ f`. -/
theorem separatrix_constants {r q : ℝ} (hr : r ^ 2 = (I₁ - I₂) * (I₂ - I₃) * I₁ * I₃)
    (hq : q ^ 2 = (I₁ - I₃) * (I₁ - I₂) * I₂ * I₃) (f : ℝ) :
    I₂ * (I₁ * I₃ * q * f) * (r * q * f) = (I₃ - I₁) * (r * I₂ * I₃ * f)
        * (-((I₁ - I₂) * I₁ * I₂ * I₃ * f)) ∧
      I₁ * (r * I₂ * I₃ * f) * (r * q * f)
        = -((I₂ - I₃) * (I₁ * I₃ * q * f) * (-((I₁ - I₂) * I₁ * I₂ * I₃ * f))) ∧
      I₃ * (-((I₁ - I₂) * I₁ * I₂ * I₃ * f)) * (r * q * f)
        = -((I₁ - I₂) * (I₁ * I₃ * q * f) * (r * I₂ * I₃ * f)) := by
  refine ⟨?_, ?_, ?_⟩
  · linear_combination (I₁ * I₂ * I₃ * r * f ^ 2) * hq
  · linear_combination (I₁ * I₂ * I₃ * q * f ^ 2) * hr
  · ring

/-- Near `t = log η / κ` the separatrix is within `O(η)` of the steady spin `(0, -Ω, 0)`. -/
theorem separatrix_near_spin {Ω κ a b η : ℝ} (hκ : κ ≠ 0) (hΩ : 0 ≤ Ω) (hη : 0 < η) :
    |2 * a * exp (κ * (log η / κ)) / (exp (κ * (log η / κ)) ^ 2 + 1)| ≤ 2 * |a| * η ∧
    |Ω * (exp (κ * (log η / κ)) ^ 2 - 1) / (exp (κ * (log η / κ)) ^ 2 + 1) + Ω|
      ≤ 2 * Ω * η ^ 2 ∧
    |2 * b * exp (κ * (log η / κ)) / (exp (κ * (log η / κ)) ^ 2 + 1)| ≤ 2 * |b| * η := by
  have he : exp (κ * (log η / κ)) = η := by rw [mul_div_cancel₀ _ hκ, exp_log hη]
  rw [he]
  have hD : 0 < η ^ 2 + 1 := by positivity
  have hD1 : 1 ≤ η ^ 2 + 1 := by nlinarith [sq_nonneg η]
  have key : ∀ c : ℝ, |2 * c * η / (η ^ 2 + 1)| ≤ 2 * |c| * η := by
    intro c
    calc |2 * c * η / (η ^ 2 + 1)| = |2 * c * η| / (η ^ 2 + 1) := by
          rw [abs_div, abs_of_pos hD]
      _ ≤ |2 * c * η| := div_le_self (abs_nonneg _) hD1
      _ = 2 * |c| * η := by rw [abs_mul, abs_mul, abs_of_pos hη, abs_two]
  refine ⟨key a, ?_, key b⟩
  have hN : 0 ≤ 2 * Ω * η ^ 2 := mul_nonneg (mul_nonneg zero_le_two hΩ) (sq_nonneg η)
  rw [div_add' _ _ _ hD.ne', show Ω * (η ^ 2 - 1) + Ω * (η ^ 2 + 1) = 2 * Ω * η ^ 2 by ring,
    abs_of_nonneg (div_nonneg hN hD.le)]
  exact div_le_self hN hD1

/-- **Tennis-racket theorem.** For `I₁ > I₂ > I₃ > 0` and every spin rate `Ω > 0` about the
intermediate axis, an exact solution passes within any `δ > 0` of the steady spin
`(0, -Ω, 0)` and reaches `ω₂ = 0` (distance `Ω`) at `t = 0`. -/
theorem intermediate_axis_unstable (hI : I₃ < I₂ ∧ I₂ < I₁) (hI₃ : 0 < I₃) {Ω : ℝ}
    (hΩ : 0 < Ω) :
    ∃ ω₁ ω₂ ω₃ : ℝ → ℝ, EulerSolution I₁ I₂ I₃ ω₁ ω₂ ω₃ ∧ ω₂ 0 = 0 ∧
      ∀ δ > 0, ∃ t₀, |ω₁ t₀| < δ ∧ |ω₂ t₀ + Ω| < δ ∧ |ω₃ t₀| < δ := by
  have h12 : 0 < I₁ - I₂ := sub_pos.2 hI.2
  have h23 : 0 < I₂ - I₃ := sub_pos.2 hI.1
  have h13 : 0 < I₁ - I₃ := by linarith
  have hI₂ : 0 < I₂ := by linarith
  have hI₁ : 0 < I₁ := by linarith
  obtain ⟨r, hr0, hr⟩ : ∃ r : ℝ, 0 < r ∧ r ^ 2 = (I₁ - I₂) * (I₂ - I₃) * I₁ * I₃ :=
    ⟨_, Real.sqrt_pos.2 (mul_pos (mul_pos (mul_pos h12 h23) hI₁) hI₃),
      Real.sq_sqrt (mul_pos (mul_pos (mul_pos h12 h23) hI₁) hI₃).le⟩
  obtain ⟨q, hq0, hq⟩ : ∃ q : ℝ, 0 < q ∧ q ^ 2 = (I₁ - I₃) * (I₁ - I₂) * I₂ * I₃ :=
    ⟨_, Real.sqrt_pos.2 (mul_pos (mul_pos (mul_pos h13 h12) hI₂) hI₃),
      Real.sq_sqrt (mul_pos (mul_pos (mul_pos h13 h12) hI₂) hI₃).le⟩
  have hIq : 0 < I₁ * I₃ * q := mul_pos (mul_pos hI₁ hI₃) hq0
  obtain ⟨f, hf, hΩf⟩ : ∃ f : ℝ, 0 < f ∧ I₁ * I₃ * q * f = Ω :=
    ⟨Ω / (I₁ * I₃ * q), div_pos hΩ hIq, mul_div_cancel₀ Ω hIq.ne'⟩
  obtain ⟨C₁, C₂, C₃⟩ := separatrix_constants hr hq f
  rw [hΩf] at C₁ C₂ C₃
  obtain ⟨κ, a, b, hκ, D₁, D₂, D₃⟩ : ∃ κ a b : ℝ, 0 < κ ∧ I₂ * Ω * κ = (I₃ - I₁) * a * b ∧
      I₁ * a * κ = -((I₂ - I₃) * Ω * b) ∧ I₃ * b * κ = -((I₁ - I₂) * Ω * a) :=
    ⟨_, _, _, mul_pos (mul_pos hr0 hq0) hf, C₁, C₂, C₃⟩
  refine ⟨_, _, _, separatrix_solution D₁ D₂ D₃, by simp, ?_⟩
  intro δ hδ
  obtain ⟨K, hKa, hKb, hKΩ⟩ : ∃ K : ℝ, 2 * |a| ≤ K ∧ 2 * |b| ≤ K ∧ 2 * Ω ≤ K :=
    ⟨2 * (|a| + |b| + Ω) + 1, by linarith [abs_nonneg b], by linarith [abs_nonneg a],
      by linarith [abs_nonneg a, abs_nonneg b]⟩
  have hK : 0 < K := by linarith
  obtain ⟨η, hη, hη1, hKη⟩ : ∃ η : ℝ, 0 < η ∧ η ≤ 1 ∧ K * η < δ := by
    refine ⟨δ / (K + δ), div_pos hδ (by linarith), (div_le_one (by linarith)).2 (by linarith),
      ?_⟩
    rw [mul_div_assoc', div_lt_iff₀ (by linarith)]
    nlinarith
  obtain ⟨h₁, h₂, h₃⟩ := separatrix_near_spin (a := a) (b := b) hκ.ne' hΩ.le hη
  refine ⟨log η / κ, ?_, ?_, ?_⟩
  · exact lt_of_le_of_lt h₁ (lt_of_le_of_lt (mul_le_mul_of_nonneg_right hKa hη.le) hKη)
  · have : 2 * Ω * η ^ 2 ≤ K * η := by
      nlinarith [mul_le_mul_of_nonneg_right hKΩ hη.le,
        mul_le_mul_of_nonneg_left hη1 (mul_nonneg (mul_nonneg zero_le_two hΩ.le) hη.le)]
    exact lt_of_le_of_lt h₂ (lt_of_le_of_lt this hKη)
  · exact lt_of_le_of_lt h₃ (lt_of_le_of_lt (mul_le_mul_of_nonneg_right hKb hη.le) hKη)

end StatsLab.RigidBody
