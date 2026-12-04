/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

ADR-0319: the numbers `gm i` of `StatsLabFormal.CubaturePlane` are the moments of the
standard normal law, so the exactness theorems there are statements about integrals.
-/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Integral.Gamma
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Group.Integral
import Mathlib.MeasureTheory.Measure.Lebesgue.Integral
import StatsLabFormal.CubaturePlane

/-!
# Standard normal moments

* `integral_gaussian_pow`: `∫ x^n d N(0, 1) = gm n`, that is `(n - 1)!!` for even `n` and
  `0` for odd `n`. Odd moments vanish by the reflection `x ↦ -x`; even moments reduce,
  through `∫ f(|x|) = 2 ∫_{x > 0} f(x)`, to `∫_0^∞ x^(2k) e^(-x²/2) dx` and the value
  `Γ(k + 1/2) = (2k - 1)!! √π / 2^k`.
* `integral_gaussian2`: `∫ x^i y^j d N(0, I₂) = gm i * gm j` for the product measure.
* `T6.integrates_exactly`, `S20.integrates_exactly`, `GH5.integrates_exactly`: the rules
  of `CubaturePlane` reproduce `∫ x^i y^j d N(0, I₂)` (resp. `∫ x^i d N(0, 1)`) for every
  monomial of total degree at most nine.
-/

open MeasureTheory ProbabilityTheory Real Set
open scoped Nat

namespace StatsLab.Cubature

/-- The standard normal density in the form used below. -/
lemma pdf_std (x : ℝ) : gaussianPDFReal 0 1 x = (√(2 * π))⁻¹ * exp (-(1 / 2) * x ^ 2) := by
  simp only [gaussianPDFReal_def, NNReal.coe_one, mul_one, sub_zero]
  congr 2
  ring

/-- An integral against `N(0, 1)` as a Lebesgue integral. -/
lemma integral_std (f : ℝ → ℝ) :
    ∫ x, f x ∂(gaussianReal 0 1) = ∫ x, (√(2 * π))⁻¹ * (exp (-(1 / 2) * x ^ 2) * f x) := by
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  simp only [smul_eq_mul, pdf_std, mul_assoc]

/-- An odd integrand has integral zero (on `ℝ`, without integrability assumptions: a
non-integrable function has integral `0` by convention). -/
lemma integral_odd_fun (g : ℝ → ℝ) (hg : ∀ x, g (-x) = -g x) : ∫ x, g x = 0 := by
  have h := integral_neg_eq_self g volume
  simp only [hg, integral_neg] at h
  linarith

/-- **Odd moments vanish.** -/
theorem integral_gaussian_odd {n : ℕ} (hn : Odd n) : ∫ x, x ^ n ∂(gaussianReal 0 1) = 0 := by
  rw [integral_std]
  apply integral_odd_fun
  intro x
  rw [neg_sq, hn.neg_pow]
  ring

/-- The integrand of an even moment as a function of `|x|`. -/
noncomputable def evenIntegrand (k : ℕ) (y : ℝ) : ℝ :=
  (√(2 * π))⁻¹ * (y ^ (((2 * k : ℕ)) : ℝ) * exp (-(1 / 2) * y ^ (2 : ℝ)))

/-- The constant that the Gamma integral leaves. -/
lemma even_constant (k : ℕ) :
    2 * ((√(2 * π))⁻¹ * ((1 / 2 : ℝ) ^ (-(((2 * k : ℕ) : ℝ) + 1) / 2) * (1 / 2)
      * Gamma ((((2 * k : ℕ) : ℝ) + 1) / 2))) = ((2 * k - 1)‼ : ℝ) := by
  have h1 : (((2 * k : ℕ) : ℝ) + 1) / 2 = (k : ℝ) + 1 / 2 := by push_cast; ring
  have h2 : -(((2 * k : ℕ) : ℝ) + 1) / 2 = -((k : ℝ) + 1 / 2) := by push_cast; ring
  have h3 : (1 / 2 : ℝ) ^ (-((k : ℝ) + 1 / 2)) = 2 ^ k * √2 := by
    rw [Real.rpow_neg (by norm_num), Real.div_rpow (by norm_num) (by norm_num), Real.one_rpow,
      Real.rpow_add two_pos, Real.rpow_natCast, ← Real.sqrt_eq_rpow, one_div, inv_inv]
  have h4 : √(2 * π) = √2 * √π := Real.sqrt_mul (by norm_num) π
  have hs2 : √2 ≠ 0 := by positivity
  have hsp : √π ≠ 0 := Real.sqrt_ne_zero'.mpr pi_pos
  rw [h1, h2, h3, Real.Gamma_nat_add_half, h4]
  field_simp
  try ring

/-- **Even moments**: `∫ x^(2k) d N(0, 1) = (2k - 1)!!`. -/
theorem integral_gaussian_even (k : ℕ) :
    ∫ x, x ^ (2 * k) ∂(gaussianReal 0 1) = ((2 * k - 1)‼ : ℝ) := by
  rw [integral_std]
  have habs : ∀ x : ℝ, (√(2 * π))⁻¹ * (exp (-(1 / 2) * x ^ 2) * x ^ (2 * k))
      = evenIntegrand k |x| := by
    intro x
    rw [evenIntegrand, Real.rpow_natCast, Real.rpow_two, sq_abs, (even_two_mul k).pow_abs]
    ring
  rw [integral_congr_ae (ae_of_all _ habs), integral_comp_abs (f := evenIntegrand k)]
  simp only [evenIntegrand]
  have hq : (-1 : ℝ) < ((2 * k : ℕ) : ℝ) := by
    have : (0 : ℝ) ≤ ((2 * k : ℕ) : ℝ) := Nat.cast_nonneg _
    linarith
  rw [integral_const_mul,
    integral_rpow_mul_exp_neg_mul_rpow two_pos hq (by norm_num : (0 : ℝ) < 1 / 2)]
  exact even_constant k

/-- **The standard normal moments are `gm`.** -/
theorem integral_gaussian_pow (n : ℕ) : ∫ x, x ^ n ∂(gaussianReal 0 1) = gm n := by
  rcases Nat.even_or_odd n with ⟨k, rfl⟩ | hn
  · rw [← two_mul, integral_gaussian_even, gm_two_mul]
  · rw [integral_gaussian_odd hn, gm_of_odd hn]

/-- **Moments of the standard bivariate normal law** `N(0, I₂)`, written as the product of
two standard normal laws. -/
theorem integral_gaussian2 (i j : ℕ) :
    ∫ z, z.1 ^ i * z.2 ^ j ∂((gaussianReal 0 1).prod (gaussianReal 0 1)) = gm i * gm j := by
  calc
    ∫ z, z.1 ^ i * z.2 ^ j ∂((gaussianReal 0 1).prod (gaussianReal 0 1))
        = (∫ x, x ^ i ∂(gaussianReal 0 1)) * ∫ y, y ^ j ∂(gaussianReal 0 1) :=
      integral_prod_mul (fun x : ℝ => x ^ i) (fun y : ℝ => y ^ j)
    _ = gm i * gm j := by rw [integral_gaussian_pow, integral_gaussian_pow]

/-- **The 21-point rule integrates every monomial of degree at most nine exactly** against
`N(0, I₂)`. -/
theorem T6.integrates_exactly (i j : ℕ) (h : i + j ≤ 9) :
    psum T6.rule i j
      = ∫ z, z.1 ^ i * z.2 ^ j ∂((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
  rw [T6.exact i j h, integral_gaussian2]

/-- **The stored 20-point rule integrates every monomial of degree at most nine exactly**
against `N(0, I₂)`. -/
theorem S20.integrates_exactly (i j : ℕ) (h : i + j ≤ 9) :
    psum S20.rule i j
      = ∫ z, z.1 ^ i * z.2 ^ j ∂((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
  rw [S20.exact i j h, integral_gaussian2]

/-- **The five-point Gauss-Hermite rule integrates `x^i`, `i ≤ 9`, exactly** against
`N(0, 1)`. -/
theorem GH5.integrates_exactly (i : ℕ) (h : i ≤ 9) :
    lsum GH5.rule i = ∫ x, x ^ i ∂(gaussianReal 0 1) := by
  rw [GH5.exact i h, integral_gaussian_pow]

end StatsLab.Cubature
