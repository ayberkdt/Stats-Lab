/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Exact failure probability of a linear limit state with Gaussian inputs, the Hasofer–Lind
index as a distance, its invariance, the Gaussian chance constraint, and the probability of
the ellipsoidal uncertainty set.
-/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Probability.CDF

/-!
# Linear limit states with Gaussian inputs

Library functions backed by this file:
* `uncertis.engineering.reliability.form_hlrf` and the other FORM routines
  (`src/uncertis/engineering/reliability/model_based.py`), which report `Φ(-β)`;
* the chance-constraint relation in the module docstring of
  `src/uncertis/engineering/reliability/robust.py` ([EQ-REL-CHANCE-NORMAL-001]), marked
  "derived here" there.

`Phi` is the standard normal distribution function, `cdf (gaussianReal 0 1)`.

* `failure_prob_linear`: for `ξ ~ N(m, S)` on `ℝⁿ` (`multivariateGaussian`, `S` positive
  semidefinite) and `bᵀ S b > 0`, `P(a + bᵀξ ≤ 0) = Φ(-β)` with
  `β = (a + bᵀm) / √(bᵀ S b)` (Cornell 1969; Ditlevsen and Madsen, *Structural Reliability
  Methods*, 1996, ch. 5; Melchers and Beck, *Structural Reliability Analysis and
  Prediction*, 3rd ed., 2018, §3.3).
* `chance_constraint_iff`: `P(a + bᵀξ ≤ 0) ≥ Φ(t)` iff `a + bᵀm + t √(bᵀ S b) ≤ 0`; with
  `t = Φ⁻¹(1 - ε)` this is the second-order-cone form of a Gaussian chance constraint
  (Ben-Tal, El Ghaoui and Nemirovski, *Robust Optimization*, 2009, §2.4; Boyd and
  Vandenberghe, *Convex Optimization*, 2004, §4.4.2).
* `failure_prob_standard`, `hasoferLind_isLeast`: in standard normal space `u ~ N(0, I)`,
  `P(a + ⟪b, u⟫ ≤ 0) = Φ(-a / ‖b‖)`, and `|a| / ‖b‖` is the least norm of a point on the
  limit-state surface `a + ⟪b, u⟫ = 0`, attained at `-(a / ‖b‖²) b` (Hasofer and Lind,
  J. Eng. Mech. Div. ASCE 100, 1974). So FORM is exact for a linear limit state.
* `failure_prob_affine`, `adjoint_norm_eq_of_cov_eq`: for `x = c + L u`, the index is
  `(a + ⟪b, c⟫) / ‖Lᵀ b‖`, and `‖Lᵀ b‖² = ⟪b, L Lᵀ b⟫`: two factorisations of the same
  covariance `L Lᵀ` give the same index (invariance of the Hasofer–Lind index under the
  choice of the standardising transformation). `beta_smul`: scaling the limit state by
  `k > 0` leaves the index unchanged.
* `stdGaussian_ball_le`, `stdGaussian_ball_lt`: for `u ~ N(0, I_k)`, `k ≥ 1`,
  `P(‖u‖ ≤ ρ) ≤ 2 Φ(ρ) - 1`; with `ρ = Φ⁻¹(1 - ε)` and `ε > 0` this is `≤ 1 - 2ε < 1 - ε`,
  so the ellipsoid of the robust counterpart is not a `1 - ε` confidence set in any
  dimension, as the `robust.py` docstring states.
-/

open MeasureTheory ProbabilityTheory Set Matrix
open scoped RealInnerProductSpace NNReal

namespace StatsLab.FORM

/-- The standard normal distribution function. -/
noncomputable def Phi (x : ℝ) : ℝ := cdf (gaussianReal 0 1) x

lemma Phi_eq (x : ℝ) : Phi x = (gaussianReal 0 1).real (Iic x) := cdf_eq_real _ x

lemma gaussian_real_singleton (x : ℝ) : (gaussianReal 0 1).real {x} = 0 := by
  have : gaussianReal 0 1 {x} = 0 :=
    gaussianReal_absolutelyContinuous 0 one_ne_zero Real.volume_singleton
  simp [measureReal_def, this]

lemma gaussian_real_pos {s : Set ℝ} (hs : volume s ≠ 0) : 0 < (gaussianReal 0 1).real s := by
  have h : gaussianReal 0 1 s ≠ 0 := fun h0 =>
    hs (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)
  rw [measureReal_def]
  exact ENNReal.toReal_pos h (measure_ne_top _ _)

lemma real_Ioc {x y : ℝ} (hxy : x ≤ y) :
    (gaussianReal 0 1).real (Ioc x y) = Phi y - Phi x := by
  rw [Phi_eq, Phi_eq, ← Iic_union_Ioc_eq_Iic hxy,
    measureReal_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc]
  ring

/-- `Φ` is strictly increasing. -/
theorem Phi_strictMono : StrictMono Phi := by
  intro x y hxy
  have h := real_Ioc hxy.le
  have hpos : 0 < (gaussianReal 0 1).real (Ioc x y) :=
    gaussian_real_pos (by simp [Real.volume_Ioc, hxy])
  linarith

/-- Symmetry: `Φ(-x) = 1 - Φ(x)`. -/
theorem Phi_neg (x : ℝ) : Phi (-x) = 1 - Phi x := by
  have hmap : (gaussianReal 0 1).map (fun z => -z) = gaussianReal 0 1 := by
    rw [gaussianReal_map_neg, neg_zero]
  have h1 : Phi (-x) = (gaussianReal 0 1).real (Ici x) := by
    have h := map_measureReal_apply (μ := gaussianReal 0 1) (f := fun z : ℝ => -z)
      (by fun_prop) (measurableSet_Iic (a := -x))
    rw [hmap] at h
    rw [Phi_eq, h]
    congr 1
    ext z
    simp
  have h2 : (gaussianReal 0 1).real (Ici x) = 1 - (gaussianReal 0 1).real (Iio x) := by
    rw [← compl_Iio, measureReal_compl measurableSet_Iio]
    simp
  have h3 : (gaussianReal 0 1).real (Iic x) = (gaussianReal 0 1).real (Iio x) := by
    rw [← Iio_union_right, measureReal_union (disjoint_singleton_right.2 (by simp))
      (measurableSet_singleton x), gaussian_real_singleton, add_zero]
  rw [h1, h2, Phi_eq x, h3]

/-- The law `N(m, σ²)` in terms of `Φ`. -/
lemma gaussianReal_real_Iic (m : ℝ) {σ : ℝ} (hσ : 0 < σ) (t : ℝ) :
    (gaussianReal m (σ ^ 2).toNNReal).real (Iic t) = Phi ((t - m) / σ) := by
  have hmap :
      ((gaussianReal m (σ ^ 2).toNNReal).map (· - m)).map (· / σ) = gaussianReal 0 1 := by
    rw [gaussianReal_map_sub_const, gaussianReal_map_div_const, sub_self, zero_div]
    congr 1
    ext
    rw [NNReal.coe_div, NNReal.coe_one, Real.coe_toNNReal _ (sq_nonneg σ), NNReal.coe_mk,
      div_self (by positivity)]
  rw [Phi_eq, ← hmap, map_measureReal_apply (by fun_prop) measurableSet_Iic,
    map_measureReal_apply (by fun_prop) (measurableSet_Iic.preimage (by fun_prop))]
  congr 1
  ext x
  simp [div_le_div_iff_of_pos_right hσ]

/-! ## Inputs `ξ ~ N(m, S)` on `ℝⁿ` -/

section Multivariate

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : EuclideanSpace ℝ ι} {S : Matrix ι ι ℝ}

/-- A linear functional of a multivariate Gaussian vector is Gaussian with mean `bᵀm` and
variance `bᵀ S b`. -/
lemma map_inner_multivariateGaussian (hS : S.PosSemidef) (b : EuclideanSpace ℝ ι) :
    (multivariateGaussian m S).map (fun x => ⟪b, x⟫) =
      gaussianReal ⟪b, m⟫ (b ⬝ᵥ S *ᵥ b).toNNReal := by
  have hfun : (fun x : EuclideanSpace ℝ ι => ⟪b, x⟫) = ⇑(innerSL ℝ b) := by
    funext x
    exact (innerSL_apply_apply ℝ b x).symm
  have hmean : (multivariateGaussian m S)[innerSL ℝ b] = ⟪b, m⟫ := by
    rw [ContinuousLinearMap.integral_comp_id_comm IsGaussian.integrable_id,
      integral_id_multivariateGaussian, innerSL_apply_apply]
  have hvar : Var[innerSL ℝ b; multivariateGaussian m S] = b ⬝ᵥ S *ᵥ b := by
    rw [← hfun, ← covariance_self (by fun_prop),
      ← covarianceBilin_apply_eq_cov IsGaussian.memLp_two_id b b,
      covarianceBilin_multivariateGaussian hS]
  rw [hfun, IsGaussian.map_eq_gaussianReal, hmean, hvar]

/-- **Exact failure probability of a linear limit state.** -/
theorem failure_prob_linear (hS : S.PosSemidef) (a : ℝ) (b : EuclideanSpace ℝ ι)
    (hv : 0 < b ⬝ᵥ S *ᵥ b) :
    (multivariateGaussian m S).real {x | a + ⟪b, x⟫ ≤ 0} =
      Phi (-((a + ⟪b, m⟫) / Real.sqrt (b ⬝ᵥ S *ᵥ b))) := by
  have hσ : 0 < Real.sqrt (b ⬝ᵥ S *ᵥ b) := Real.sqrt_pos.2 hv
  have hset : {x : EuclideanSpace ℝ ι | a + ⟪b, x⟫ ≤ 0} = (fun x => ⟪b, x⟫) ⁻¹' Iic (-a) := by
    ext x
    simp only [mem_ofPred_eq, mem_preimage, mem_Iic]
    constructor <;> intro h <;> linarith
  have hv' : (b ⬝ᵥ S *ᵥ b).toNNReal = (Real.sqrt (b ⬝ᵥ S *ᵥ b) ^ 2).toNNReal := by
    rw [Real.sq_sqrt hv.le]
  rw [hset, ← map_measureReal_apply (by fun_prop) measurableSet_Iic,
    map_inner_multivariateGaussian hS, hv', gaussianReal_real_Iic _ hσ]
  congr 1
  ring

/-- **Gaussian chance constraint.** `P(a + bᵀξ ≤ 0) ≥ Φ(t)` iff
`a + bᵀm + t √(bᵀ S b) ≤ 0`. -/
theorem chance_constraint_iff (hS : S.PosSemidef) (a : ℝ) (b : EuclideanSpace ℝ ι)
    (hv : 0 < b ⬝ᵥ S *ᵥ b) (t : ℝ) :
    Phi t ≤ (multivariateGaussian m S).real {x | a + ⟪b, x⟫ ≤ 0} ↔
      a + ⟪b, m⟫ + t * Real.sqrt (b ⬝ᵥ S *ᵥ b) ≤ 0 := by
  have hσ : 0 < Real.sqrt (b ⬝ᵥ S *ᵥ b) := Real.sqrt_pos.2 hv
  rw [failure_prob_linear hS a b hv, Phi_strictMono.le_iff_le, le_neg, div_le_iff₀ hσ]
  constructor <;> intro h <;> linarith

end Multivariate

/-! ## Standard normal space and the Hasofer–Lind index -/

section Standard

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Hasofer–Lind index as a distance.** The least norm of a point of the hyperplane
`a + ⟪b, u⟫ = 0` is `|a| / ‖b‖`. -/
theorem hasoferLind_isLeast (a : ℝ) {b : E} (hb : b ≠ 0) :
    IsLeast {r : ℝ | ∃ u : E, a + ⟪b, u⟫ = 0 ∧ r = ‖u‖} (|a| / ‖b‖) := by
  have hb' : 0 < ‖b‖ := norm_pos_iff.2 hb
  refine ⟨⟨-(a / ‖b‖ ^ 2) • b, ?_, ?_⟩, ?_⟩
  · rw [inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp
    ring
  · rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_div, abs_of_pos (by positivity : 0 < ‖b‖ ^ 2)]
    field_simp
  · rintro r ⟨u, hu, rfl⟩
    have h1 : |a| = |⟪b, u⟫| := by
      rw [show a = -⟪b, u⟫ by linarith, abs_neg]
    rw [div_le_iff₀ hb', h1, mul_comm]
    exact abs_real_inner_le_norm b u

/-- Scaling the limit state by `k > 0` does not change the index. -/
theorem beta_smul (a : ℝ) (b : E) {k : ℝ} (hk : 0 < k) :
    (k * a) / ‖k • b‖ = a / ‖b‖ := by
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hk, mul_div_mul_left _ _ hk.ne']

variable [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

/-- A linear functional of the standard Gaussian is `N(0, ‖b‖²)`. -/
lemma map_inner_stdGaussian (b : E) :
    (stdGaussian E).map (fun u => ⟪b, u⟫) = gaussianReal 0 (‖b‖ ^ 2).toNNReal := by
  have h := IsGaussian.map_eq_gaussianReal (μ := stdGaussian E) (innerSL ℝ b)
  have hfun : (⇑(innerSL ℝ b) : E → ℝ) = fun u => ⟪b, u⟫ := by
    funext u
    exact innerSL_apply_apply ℝ b u
  rw [integral_strongDual_stdGaussian, variance_dual_stdGaussian, innerSL_apply_norm,
    hfun] at h
  exact h

/-- **FORM is exact for a linear limit state in standard normal space.** -/
theorem failure_prob_standard (a : ℝ) {b : E} (hb : b ≠ 0) :
    (stdGaussian E).real {u | a + ⟪b, u⟫ ≤ 0} = Phi (-(a / ‖b‖)) := by
  have hσ : 0 < ‖b‖ := norm_pos_iff.2 hb
  have hset : {u : E | a + ⟪b, u⟫ ≤ 0} = (fun u => ⟪b, u⟫) ⁻¹' Iic (-a) := by
    ext u
    simp only [mem_ofPred_eq, mem_preimage, mem_Iic]
    constructor <;> intro h <;> linarith
  rw [hset, ← map_measureReal_apply (by fun_prop) measurableSet_Iic, map_inner_stdGaussian,
    gaussianReal_real_Iic _ hσ]
  congr 1
  ring

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

/-- **Affine standardisation.** For `x = c + L u` with `u ~ N(0, I)`, the failure probability
of `a + ⟪b, x⟫ ≤ 0` is `Φ(-β)` with `β = (a + ⟪b, c⟫) / ‖Lᵀ b‖`. -/
theorem failure_prob_affine (a : ℝ) (b c : F) (L : E →L[ℝ] F)
    (hb : ContinuousLinearMap.adjoint L b ≠ 0) :
    (stdGaussian E).real {u | a + ⟪b, c + L u⟫ ≤ 0} =
      Phi (-((a + ⟪b, c⟫) / ‖ContinuousLinearMap.adjoint L b‖)) := by
  have hset : {u : E | a + ⟪b, c + L u⟫ ≤ 0} =
      {u : E | (a + ⟪b, c⟫) + ⟪ContinuousLinearMap.adjoint L b, u⟫ ≤ 0} := by
    ext u
    simp only [mem_ofPred_eq, inner_add_right, ContinuousLinearMap.adjoint_inner_left]
    constructor <;> intro h <;> linarith
  rw [hset, failure_prob_standard _ hb]

omit [MeasurableSpace E] [BorelSpace E] in
/-- **Invariance of the index.** `‖Lᵀ b‖` depends on `L` only through the covariance
`L Lᵀ`. -/
theorem adjoint_norm_eq_of_cov_eq (L₁ L₂ : E →L[ℝ] F)
    (h : L₁ ∘L ContinuousLinearMap.adjoint L₁ = L₂ ∘L ContinuousLinearMap.adjoint L₂) (b : F) :
    ‖ContinuousLinearMap.adjoint L₁ b‖ = ‖ContinuousLinearMap.adjoint L₂ b‖ := by
  have key : ∀ L : E →L[ℝ] F, ‖ContinuousLinearMap.adjoint L b‖ ^ 2 =
      ⟪b, (L ∘L ContinuousLinearMap.adjoint L) b⟫ := by
    intro L
    rw [← real_inner_self_eq_norm_sq, ContinuousLinearMap.adjoint_inner_left,
      ContinuousLinearMap.comp_apply]
  have h2 : ‖ContinuousLinearMap.adjoint L₁ b‖ ^ 2 = ‖ContinuousLinearMap.adjoint L₂ b‖ ^ 2 := by
    rw [key, key, h]
  exact (pow_left_inj₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).1 h2

end Standard

/-! ## The ellipsoidal uncertainty set is not a `1 - ε` confidence set -/

section Ball

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- For `u ~ N(0, I_k)` with `k ≥ 1` (an index `i` exists), `P(‖u‖ ≤ ρ) ≤ 2 Φ(ρ) - 1`. -/
theorem stdGaussian_ball_le (i : ι) {ρ : ℝ} (hρ : 0 ≤ ρ) :
    (stdGaussian (EuclideanSpace ℝ ι)).real {u | ‖u‖ ≤ ρ} ≤ 2 * Phi ρ - 1 := by
  have hmp := measurePreserving_eval_multivariateGaussian (μ := 0)
    (S := (1 : Matrix ι ι ℝ)) Matrix.PosSemidef.one (i := i)
  rw [multivariateGaussian_zero_one] at hmp
  simp only [PiLp.zero_apply, Matrix.one_apply_eq, Real.toNNReal_one] at hmp
  have hsub : {u : EuclideanSpace ℝ ι | ‖u‖ ≤ ρ} ⊆ (fun u => u i) ⁻¹' Icc (-ρ) ρ := by
    intro u hu
    have h1 : ‖u i‖ ≤ ‖u‖ := PiLp.norm_apply_le u i
    have hu' : ‖u‖ ≤ ρ := hu
    rw [Real.norm_eq_abs] at h1
    simp only [mem_preimage, mem_Icc]
    constructor
    · linarith [neg_abs_le (u i)]
    · linarith [le_abs_self (u i)]
  have hIcc : Icc (-ρ) ρ ⊆ {-ρ} ∪ Ioc (-ρ) ρ := by
    intro x hx
    rcases eq_or_lt_of_le hx.1 with h | h
    · exact Or.inl h.symm
    · exact Or.inr ⟨h, hx.2⟩
  calc (stdGaussian (EuclideanSpace ℝ ι)).real {u | ‖u‖ ≤ ρ}
      ≤ (stdGaussian (EuclideanSpace ℝ ι)).real ((fun u => u i) ⁻¹' Icc (-ρ) ρ) :=
        measureReal_mono hsub
    _ = (gaussianReal 0 1).real (Icc (-ρ) ρ) := by
        rw [← map_measureReal_apply (by fun_prop) measurableSet_Icc, hmp.map_eq]
    _ ≤ (gaussianReal 0 1).real ({-ρ} ∪ Ioc (-ρ) ρ) := measureReal_mono hIcc
    _ ≤ (gaussianReal 0 1).real {-ρ} + (gaussianReal 0 1).real (Ioc (-ρ) ρ) :=
        measureReal_union_le _ _
    _ = 2 * Phi ρ - 1 := by
        rw [gaussian_real_singleton, real_Ioc (by linarith), Phi_neg]
        ring

/-- With `Φ(ρ) = 1 - ε` and `ε > 0`, the ellipsoid of radius `ρ` has probability below
`1 - ε` in every dimension. -/
theorem stdGaussian_ball_lt (i : ι) {ρ ε : ℝ} (hρ : 0 ≤ ρ) (hε : 0 < ε)
    (hΦ : Phi ρ = 1 - ε) :
    (stdGaussian (EuclideanSpace ℝ ι)).real {u | ‖u‖ ≤ ρ} < 1 - ε := by
  have h := stdGaussian_ball_le i hρ
  rw [hΦ] at h
  linarith

end Ball

end StatsLab.FORM
