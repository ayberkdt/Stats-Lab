/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Importance sampling: the Gaussian-proposal weight, unbiasedness, the second moment and
variance of the estimator, the Kahn–Marshall lower bound and the zero-variance proposal.
-/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Moments.Variance

/-!
# Importance sampling

Library functions backed by this file:
* `uncertis.measurement.design.importance_sampling_normal_mean`
  (`src/uncertis/measurement/design/metrology/variance_reduction.py`, [EQ-MEAS-DES-038]):
  the log-weight `ln w = ∑ (-x² / 2 + ln s + e² / 2)` of a diagonal normal proposal, marked
  "derived here" in its docstring;
* the importance-sampling estimators in `src/uncertis/uq/monte_carlo/` and
  `src/uncertis/engineering/reliability/` (unbiasedness and variance).

Setting: a base measure `ν`, a target density `p`, a proposal density `q ≥ 0` with respect
to `ν`, the proposal law `Q = q · ν`, and the weight `w = p / q`. Source: Owen,
*Monte Carlo theory, methods and examples*, 2013, ch. 9, §9.1 (eqs. 9.3–9.5 and Theorem
9.1); Kahn and Marshall, J. Oper. Res. Soc. Am. 1(5), 1953; Rubinstein and Kroese,
*Simulation and the Monte Carlo Method*, 3rd ed., 2017, §5.7.

* `gaussian_weight`, `gaussian_weight_prod`: for `x = m + s e`, `s > 0`,
  `φ(x) / q(x) = exp(-x² / 2 + ln s + e² / 2)` with `q` the `N(m, s²)` density; the product
  over coordinates is the exponential of the sum, as the code computes it.
* `integral_weight`: if `q = 0` only where `f p = 0`, then `E_Q[f w] = ∫ f p dν`
  (unbiasedness).
* `integral_sq_weight`, `variance_estimator`: `E_Q[(f w)²] = ∫ (f p)² / q dν`, and the variance
  is that minus `(∫ f p dν)²`.
* `second_moment_ge`: for every proposal with `∫ q dν = 1`,
  `E_Q[(f w)²] ≥ (∫ |f| p dν)²` (Kahn–Marshall).
* `optProposal_integral`, `optProposal_support`, `optProposal_second_moment`: the proposal
  `q* = |f p| / ∫ |f p| dν` is a density, covers the support of `f p`, and attains the
  bound.
* `optProposal_zero_variance`: if `f p ≥ 0`, the estimator equals `∫ f p dν` `Q*`-almost
  surely: the zero-variance proposal.
-/

open MeasureTheory ProbabilityTheory Real Finset
open scoped NNReal ENNReal

namespace StatsLab.ImportanceSampling

/-! ## The Gaussian-proposal weight -/

/-- **Weight of a normal proposal** (EQ-MEAS-DES-038), one coordinate. -/
theorem gaussian_weight (m : ℝ) {s : ℝ} (hs : 0 < s) (e : ℝ) :
    gaussianPDFReal 0 1 (m + s * e) / gaussianPDFReal m (s ^ 2).toNNReal (m + s * e) =
      Real.exp (-(m + s * e) ^ 2 / 2 + Real.log s + e ^ 2 / 2) := by
  simp only [gaussianPDFReal, NNReal.coe_one, Real.coe_toNNReal _ (sq_nonneg s), sub_zero,
    mul_one]
  have h1 : Real.sqrt (2 * π * s ^ 2) = Real.sqrt (2 * π) * s := by
    rw [Real.sqrt_mul (by positivity), Real.sqrt_sq hs.le]
  have h2 : -(m + s * e - m) ^ 2 / (2 * s ^ 2) = -(e ^ 2 / 2) := by
    rw [show m + s * e - m = s * e by ring, mul_pow, neg_div, mul_comm (2 : ℝ) (s ^ 2),
      ← div_div, mul_div_cancel_left₀ _ (pow_ne_zero 2 hs.ne')]
  have h3 : Real.exp (e ^ 2 / 2) = (Real.exp (-(e ^ 2 / 2)))⁻¹ := by
    rw [Real.exp_neg, inv_inv]
  rw [h1, h2, Real.exp_add, Real.exp_add, Real.exp_log hs, h3]
  set A := Real.sqrt (2 * π)
  set X := Real.exp (-(m + s * e) ^ 2 / 2)
  set B := Real.exp (-(e ^ 2 / 2))
  have hA : A ≠ 0 := (Real.sqrt_pos.2 (by positivity)).ne'
  have hB : B ≠ 0 := (Real.exp_pos _).ne'
  have hs1 : s * s⁻¹ = 1 := mul_inv_cancel₀ hs.ne'
  have hB1 : B * B⁻¹ = 1 := mul_inv_cancel₀ hB
  have hden : (A * s)⁻¹ * B ≠ 0 := mul_ne_zero (inv_ne_zero (mul_ne_zero hA hs.ne')) hB
  rw [div_eq_iff hden]
  linear_combination (-(A⁻¹ * X * B * B⁻¹)) * hs1 - A⁻¹ * X * hB1

/-- The weight of a diagonal normal proposal in `d` coordinates is the exponential of the
summed log-weights. -/
theorem gaussian_weight_prod {d : ℕ} (m s e : Fin d → ℝ) (hs : ∀ k, 0 < s k) :
    ∏ k, gaussianPDFReal 0 1 (m k + s k * e k) /
        gaussianPDFReal (m k) (s k ^ 2).toNNReal (m k + s k * e k) =
      Real.exp (∑ k, (-(m k + s k * e k) ^ 2 / 2 + Real.log (s k) + e k ^ 2 / 2)) := by
  rw [Real.exp_sum]
  exact prod_congr rfl fun k _ => gaussian_weight (m k) (hs k) (e k)

/-! ## Unbiasedness and variance for a general proposal -/

variable {α : Type*} [MeasurableSpace α] {ν : Measure α}

/-- The importance weight `p / q`. -/
noncomputable def weight (p : α → ℝ) (q : α → ℝ≥0) (x : α) : ℝ := p x / q x

omit [MeasurableSpace α] in
lemma smul_weight {p f : α → ℝ} {q : α → ℝ≥0} (hsupp : ∀ x, q x = 0 → f x * p x = 0)
    (x : α) : (q x : ℝ) • (f x * weight p q x) = f x * p x := by
  by_cases h : q x = 0
  · simp [h, hsupp x h]
  · have hq : (q x : ℝ) ≠ 0 := by exact_mod_cast h
    rw [smul_eq_mul, weight, mul_div_assoc', mul_div_assoc', mul_div_cancel_left₀ _ hq]

/-- **Unbiasedness.** -/
theorem integral_weight {p f : α → ℝ} {q : α → ℝ≥0} (hq : Measurable q)
    (hsupp : ∀ x, q x = 0 → f x * p x = 0) :
    ∫ x, f x * weight p q x ∂(ν.withDensity fun x => (q x : ℝ≥0∞)) = ∫ x, f x * p x ∂ν := by
  rw [integral_withDensity_eq_integral_smul hq]
  congr 1
  funext x
  exact smul_weight hsupp x

/-- **Second moment** `E_Q[(f w)²] = ∫ (f p)² / q dν`. -/
theorem integral_sq_weight {p f : α → ℝ} {q : α → ℝ≥0} (hq : Measurable q) :
    ∫ x, (f x * weight p q x) ^ 2 ∂(ν.withDensity fun x => (q x : ℝ≥0∞)) =
      ∫ x, (f x * p x) ^ 2 / q x ∂ν := by
  rw [integral_withDensity_eq_integral_smul hq]
  congr 1
  funext x
  by_cases h : q x = 0
  · simp [h, weight]
  · have hq : (q x : ℝ) ≠ 0 := by exact_mod_cast h
    have hinv : (q x : ℝ) * (q x : ℝ)⁻¹ = 1 := mul_inv_cancel₀ hq
    rw [NNReal.smul_def, smul_eq_mul, weight, div_eq_mul_inv, div_eq_mul_inv]
    linear_combination (f x * p x) ^ 2 * (q x : ℝ)⁻¹ * hinv

/-- **Variance of the estimator** `∫ (f p)² / q dν - (∫ f p dν)²`. -/
theorem variance_estimator {p f : α → ℝ} {q : α → ℝ≥0} (hq : Measurable q)
    (hsupp : ∀ x, q x = 0 → f x * p x = 0)
    [IsProbabilityMeasure (ν.withDensity fun x => (q x : ℝ≥0∞))]
    (hL2 : MemLp (fun x => f x * weight p q x) 2 (ν.withDensity fun x => (q x : ℝ≥0∞))) :
    Var[fun x => f x * weight p q x; ν.withDensity fun x => (q x : ℝ≥0∞)] =
      ∫ x, (f x * p x) ^ 2 / q x ∂ν - (∫ x, f x * p x ∂ν) ^ 2 := by
  rw [variance_eq_sub hL2]
  have e1 : (ν.withDensity fun x => (q x : ℝ≥0∞))[(fun x => f x * weight p q x) ^ 2] =
      ∫ x, (f x * p x) ^ 2 / q x ∂ν := by
    rw [← integral_sq_weight hq]
    rfl
  rw [e1, integral_weight hq hsupp]

/-- **Kahn–Marshall lower bound.** For any proposal density (`∫ q dν = 1`) that covers the
support of `f p`, `E_Q[(f w)²] ≥ (∫ |f p| dν)²`. -/
theorem second_moment_ge {p f : α → ℝ} {q : α → ℝ≥0}
    (hq1 : ∫ x, (q x : ℝ) ∂ν = 1) (hsupp : ∀ x, q x = 0 → f x * p x = 0)
    (hint1 : Integrable (fun x => |f x * p x|) ν)
    (hint2 : Integrable (fun x => (f x * p x) ^ 2 / q x) ν) :
    (∫ x, |f x * p x| ∂ν) ^ 2 ≤ ∫ x, (f x * p x) ^ 2 / q x ∂ν := by
  set I := ∫ x, |f x * p x| ∂ν with hI
  have hintq : Integrable (fun x => (q x : ℝ)) ν :=
    Integrable.of_integral_ne_zero (by rw [hq1]; exact one_ne_zero)
  have hpt : ∀ x, 0 ≤ (f x * p x) ^ 2 / q x - 2 * I * |f x * p x| + I ^ 2 * q x := by
    intro x
    by_cases h : q x = 0
    · simp [h, hsupp x h]
    · have hq0 : 0 < (q x : ℝ) := by
        have : (q x : ℝ) ≠ 0 := by exact_mod_cast h
        exact lt_of_le_of_ne (NNReal.coe_nonneg _) this.symm
      have hinv : (q x : ℝ) * (q x : ℝ)⁻¹ = 1 := mul_inv_cancel₀ hq0.ne'
      have key : (q x : ℝ) * ((f x * p x) ^ 2 / q x - 2 * I * |f x * p x| + I ^ 2 * q x) =
          (|f x * p x| - I * q x) ^ 2 := by
        rw [div_eq_mul_inv, ← sq_abs (f x * p x)]
        linear_combination |f x * p x| ^ 2 * hinv
      exact (mul_nonneg_iff_of_pos_left hq0).1 (by rw [key]; exact sq_nonneg _)
  have hint : 0 ≤ ∫ x, ((f x * p x) ^ 2 / q x - 2 * I * |f x * p x| + I ^ 2 * q x) ∂ν :=
    integral_nonneg hpt
  have i1 : Integrable (fun x => (f x * p x) ^ 2 / q x - 2 * I * |f x * p x|) ν :=
    hint2.sub (hint1.const_mul _)
  have i2 : Integrable (fun x => I ^ 2 * (q x : ℝ)) ν := hintq.const_mul _
  have i3 : Integrable (fun x => 2 * I * |f x * p x|) ν := hint1.const_mul _
  rw [integral_add i1 i2, integral_sub hint2 i3, integral_const_mul, integral_const_mul, hq1,
    ← hI] at hint
  nlinarith [hint]

/-! ## The zero-variance proposal -/

/-- The optimal proposal `q* = |f p| / ∫ |f p| dν`. -/
noncomputable def optProposal (f p : α → ℝ) (ν : Measure α) (x : α) : ℝ≥0 :=
  (|f x * p x| / ∫ y, |f y * p y| ∂ν).toNNReal

lemma optProposal_coe {f p : α → ℝ} (hI : 0 < ∫ y, |f y * p y| ∂ν) (x : α) :
    (optProposal f p ν x : ℝ) = |f x * p x| / ∫ y, |f y * p y| ∂ν :=
  Real.coe_toNNReal _ (div_nonneg (abs_nonneg _) hI.le)

/-- `q*` is a probability density. -/
theorem optProposal_integral {f p : α → ℝ} (hI : 0 < ∫ y, |f y * p y| ∂ν) :
    ∫ x, (optProposal f p ν x : ℝ) ∂ν = 1 := by
  simp_rw [optProposal_coe hI]
  rw [integral_div, div_self hI.ne']

/-- `q*` vanishes only where `f p` does. -/
theorem optProposal_support {f p : α → ℝ} (hI : 0 < ∫ y, |f y * p y| ∂ν) (x : α)
    (hx : optProposal f p ν x = 0) : f x * p x = 0 := by
  have h : (optProposal f p ν x : ℝ) = 0 := by simp [hx]
  rw [optProposal_coe hI, div_eq_zero_iff] at h
  rcases h with h | h
  · exact abs_eq_zero.1 h
  · exact absurd h hI.ne'

/-- `q*` attains the Kahn–Marshall bound: `E_{Q*}[(f w)²] = (∫ |f p| dν)²`. -/
theorem optProposal_second_moment {f p : α → ℝ} (hI : 0 < ∫ y, |f y * p y| ∂ν) :
    ∫ x, (f x * p x) ^ 2 / optProposal f p ν x ∂ν = (∫ y, |f y * p y| ∂ν) ^ 2 := by
  have hpt : ∀ x, (f x * p x) ^ 2 / (optProposal f p ν x : ℝ) =
      (∫ y, |f y * p y| ∂ν) * |f x * p x| := by
    intro x
    rw [optProposal_coe hI]
    by_cases h : f x * p x = 0
    · simp [h]
    · have ha : |f x * p x| ≠ 0 := abs_ne_zero.2 h
      rw [← sq_abs, div_div_eq_mul_div, pow_two, mul_assoc, mul_div_cancel_left₀ _ ha,
        mul_comm _ (∫ y, |f y * p y| ∂ν)]
  simp_rw [hpt]
  rw [integral_const_mul, pow_two]

/-- **Zero variance.** For `f p ≥ 0`, the estimator `f w` under `q*` equals `∫ f p dν`
almost surely. -/
theorem optProposal_zero_variance {f p : α → ℝ} (hf : Measurable f) (hp : Measurable p)
    (hfp : ∀ x, 0 ≤ f x * p x) (hI : 0 < ∫ y, |f y * p y| ∂ν) :
    ∀ᵐ x ∂(ν.withDensity fun x => (optProposal f p ν x : ℝ≥0∞)),
      f x * weight p (optProposal f p ν) x = ∫ y, f y * p y ∂ν := by
  have hmeas : Measurable fun x => (optProposal f p ν x : ℝ≥0∞) := by
    unfold optProposal
    fun_prop
  have hIeq : ∫ y, |f y * p y| ∂ν = ∫ y, f y * p y ∂ν := by
    congr 1
    funext y
    exact abs_of_nonneg (hfp y)
  refine (ae_withDensity_iff hmeas).2 (ae_of_all _ fun x hx => ?_)
  have hq : optProposal f p ν x ≠ 0 := fun h => hx (by simp [h])
  have hfx : f x * p x ≠ 0 := by
    intro h0
    apply hq
    rw [optProposal, h0, abs_zero, zero_div, Real.toNNReal_zero]
  rw [weight, optProposal_coe hI, abs_of_nonneg (hfp x), ← hIeq, mul_div_assoc',
    div_div_eq_mul_div, mul_div_cancel_left₀ _ hfx]

end StatsLab.ImportanceSampling
