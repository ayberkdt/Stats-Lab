/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

The GUM law of propagation of uncertainty for a linear measurement model with correlated
inputs, its contribution form, the uncorrelated and fully correlated cases, the
Cauchy–Schwarz bound, and the standard error of a Monte Carlo mean.
-/
import Mathlib.Probability.Moments.Variance
import Mathlib.Algebra.QuadraticDiscriminant

/-!
# The GUM law of propagation for linear models

Library functions backed by this file:
* `uncertis.uq.gum.propagate_gum` (`src/uncertis/uq/gum/propagation.py`,
  [EQ-MEAS-GUM-003], [EQ-MEAS-GUM-004]): output covariance `J Σ Jᵀ`, contributions
  `cᵢ uᵢ` and cross terms `2 cᵢ cⱼ Σᵢⱼ` for `i < j`;
* `uncertis.uq.gum.UncertaintyBudget` (`src/uncertis/uq/gum/budget.py`,
  [EQ-UQ-BUDGET-001]): `combined_variance`, `combined_standard_uncertainty`,
  `law_of_propagation`, and `root_sum_square`, whose docstring states that it equals the law
  of propagation for independent inputs (`variance_linear_indep`).

For a linear model `Y = ∑ cᵢ Xᵢ` (or its offset `a + ∑ cᵢ Xᵢ`) with square-integrable inputs
the first-order GUM formula is exact. Source: JCGM 100:2008 (GUM), §5.1.2 eq. (10) and
§5.2.2 eqs. (13), (16); JCGM 102:2011, §3.21 and eq. (3) for the matrix form.

* `covariance_linear`, `covariance_matrix_form`: `cov(∑ aᵢ Xᵢ, ∑ bⱼ Xⱼ) = ∑ᵢⱼ aᵢ bⱼ Σᵢⱼ`; for an
  output vector `Y = A X` this is `(A Σ Aᵀ)ₖₗ`.
* `variance_linear`, `variance_affine`: `u_c² = ∑ᵢⱼ cᵢ cⱼ Σᵢⱼ` (GUM eq. (13)).
* `variance_linear_contributions`: `u_c² = ∑ᵢ (cᵢ uᵢ)² + ∑_{i<j} 2 cᵢ cⱼ Σᵢⱼ`, the split
  that `propagate_gum` reports (GUM eq. (16) with `Σᵢⱼ = uᵢ uⱼ rᵢⱼ`).
* `variance_linear_uncorrelated`, `variance_linear_indep`: `u_c² = ∑ cᵢ² uᵢ²` (GUM eq. (10)).
* `covariance_sq_le`: `cov(X, Y)² ≤ Var X · Var Y`, so `|rᵢⱼ| ≤ 1`.
* `sqrt_variance_linear_le`: `u_c ≤ ∑ |cᵢ| uᵢ` whatever the correlations (worst case).
* `sqrt_variance_linear_full`: with `rᵢⱼ = 1` for all `i, j`, `u_c = |∑ cᵢ uᵢ|`
  (GUM §5.2.2, note 1).
* `variance_mean_uncorrelated`: the mean of `n` pairwise uncorrelated draws of variance `σ²`
  has variance `σ² / n` (the Monte Carlo standard error `σ / √n`).
-/

open MeasureTheory ProbabilityTheory Finset

namespace StatsLab.Gum

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
variable {ι : Type*} [Fintype ι]

/-- Covariance of two linear combinations. -/
theorem covariance_linear [IsFiniteMeasure μ] {X : ι → Ω → ℝ} (hX : ∀ i, MemLp (X i) 2 μ)
    (a b : ι → ℝ) :
    cov[fun ω => ∑ i, a i * X i ω, fun ω => ∑ j, b j * X j ω; μ] =
      ∑ i, ∑ j, a i * b j * cov[X i, X j; μ] := by
  rw [covariance_fun_sum_fun_sum (X := fun i ω => a i * X i ω) (Y := fun j ω => b j * X j ω)
    (fun i => (hX i).const_mul (a i)) (fun j => (hX j).const_mul (b j))]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [covariance_const_mul_left, covariance_const_mul_right]
  ring

/-- **Matrix form** `J Σ Jᵀ`: the covariance of the outputs `Yₖ = ∑ᵢ Aₖᵢ Xᵢ`. -/
theorem covariance_matrix_form [IsFiniteMeasure μ] {κ : Type*} {X : ι → Ω → ℝ}
    (hX : ∀ i, MemLp (X i) 2 μ) (A : Matrix κ ι ℝ) (k l : κ) :
    cov[fun ω => ∑ i, A k i * X i ω, fun ω => ∑ j, A l j * X j ω; μ] =
      (A * Matrix.of (fun i j => cov[X i, X j; μ]) * A.transpose) k l := by
  rw [covariance_linear hX]
  simp only [Matrix.mul_apply, Matrix.of_apply, Matrix.transpose_apply, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  ring

lemma memLp_linear {X : ι → Ω → ℝ} (hX : ∀ i, MemLp (X i) 2 μ) (c : ι → ℝ) :
    MemLp (fun ω => ∑ i, c i * X i ω) 2 μ :=
  memLp_finsetSum univ (f := fun i ω => c i * X i ω) (fun i _ => (hX i).const_mul (c i))

/-- **GUM law of propagation** (eq. (13)) for a linear model. -/
theorem variance_linear [IsFiniteMeasure μ] {X : ι → Ω → ℝ} (hX : ∀ i, MemLp (X i) 2 μ)
    (c : ι → ℝ) :
    Var[fun ω => ∑ i, c i * X i ω; μ] = ∑ i, ∑ j, c i * c j * cov[X i, X j; μ] := by
  rw [← covariance_self (memLp_linear hX c).aemeasurable, covariance_linear hX]

/-- The offset of the model does not change the uncertainty. -/
theorem variance_affine [IsProbabilityMeasure μ] {X : ι → Ω → ℝ} (hX : ∀ i, MemLp (X i) 2 μ)
    (a : ℝ) (c : ι → ℝ) :
    Var[fun ω => a + ∑ i, c i * X i ω; μ] = ∑ i, ∑ j, c i * c j * cov[X i, X j; μ] := by
  rw [variance_const_add (memLp_linear hX c).aestronglyMeasurable, variance_linear hX]

/-- Diagonal plus twice the upper triangle of a symmetric double sum. -/
lemma sum_sum_symm [LinearOrder ι] (A : ι → ι → ℝ) (hA : ∀ i j, A i j = A j i) :
    ∑ i, ∑ j, A i j = ∑ i, A i i + ∑ i, ∑ j, if i < j then 2 * A i j else 0 := by
  have h1 : ∀ i j, A i j = (if i = j then A i j else 0) + (if i < j then A i j else 0) +
      (if j < i then A i j else 0) := by
    intro i j
    rcases lt_trichotomy i j with h | h | h
    · simp [h, h.ne, not_lt.2 h.le]
    · simp [h]
    · simp [h, h.ne', not_lt.2 h.le]
  have h2 : ∑ i, ∑ j, (if j < i then A i j else 0) = ∑ i, ∑ j, (if i < j then A i j else 0) := by
    rw [sum_comm]
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    rw [hA]
  have h3 : ∀ i j, (if i < j then 2 * A i j else 0) = 2 * (if i < j then A i j else 0) := by
    intro i j
    split_ifs <;> ring
  calc ∑ i, ∑ j, A i j
      = ∑ i, ∑ j, ((if i = j then A i j else 0) + (if i < j then A i j else 0) +
          (if j < i then A i j else 0)) :=
        sum_congr rfl fun i _ => sum_congr rfl fun j _ => h1 i j
    _ = ∑ i, A i i + ∑ i, ∑ j, (if i < j then A i j else 0) +
          ∑ i, ∑ j, (if j < i then A i j else 0) := by
        simp only [sum_add_distrib, sum_ite_eq, mem_univ, if_true]
    _ = ∑ i, A i i + ∑ i, ∑ j, if i < j then 2 * A i j else 0 := by
        rw [h2]
        simp only [h3, ← mul_sum]
        ring

/-- **Contribution form** (GUM eq. (16)): squared contributions `(cᵢ uᵢ)²` plus the cross
terms `2 cᵢ cⱼ Σᵢⱼ` for `i < j`, as reported by `propagate_gum`. -/
theorem variance_linear_contributions [IsFiniteMeasure μ] [LinearOrder ι]
    {X : ι → Ω → ℝ} (hX : ∀ i, MemLp (X i) 2 μ) (c : ι → ℝ) :
    Var[fun ω => ∑ i, c i * X i ω; μ] =
      ∑ i, (c i * Real.sqrt (Var[X i; μ])) ^ 2 +
        ∑ i, ∑ j, if i < j then 2 * c i * c j * cov[X i, X j; μ] else 0 := by
  rw [variance_linear hX, sum_sum_symm (fun i j => c i * c j * cov[X i, X j; μ])
    (fun i j => by rw [covariance_comm]; ring)]
  congr 1
  · refine sum_congr rfl fun i _ => ?_
    rw [covariance_self (hX i).aemeasurable, mul_pow, Real.sq_sqrt (variance_nonneg _ _)]
    ring
  · refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    split_ifs <;> ring

/-- **Uncorrelated inputs** (GUM eq. (10)). -/
theorem variance_linear_uncorrelated [IsFiniteMeasure μ] {X : ι → Ω → ℝ}
    (hX : ∀ i, MemLp (X i) 2 μ) (hunc : ∀ i j, i ≠ j → cov[X i, X j; μ] = 0) (c : ι → ℝ) :
    Var[fun ω => ∑ i, c i * X i ω; μ] = ∑ i, c i ^ 2 * Var[X i; μ] := by
  rw [variance_linear hX]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_eq_single i (fun j _ hji => by rw [hunc i j (Ne.symm hji), mul_zero])
    (fun h => absurd (mem_univ i) h), covariance_self (hX i).aemeasurable]
  ring

/-- Pairwise independent inputs are uncorrelated. -/
theorem variance_linear_indep [IsFiniteMeasure μ] {X : ι → Ω → ℝ}
    (hX : ∀ i, MemLp (X i) 2 μ) (hind : ∀ i j, i ≠ j → IndepFun (X i) (X j) μ) (c : ι → ℝ) :
    Var[fun ω => ∑ i, c i * X i ω; μ] = ∑ i, c i ^ 2 * Var[X i; μ] :=
  variance_linear_uncorrelated hX
    (fun i j hij => (hind i j hij).covariance_eq_zero (hX i) (hX j)) c

/-- **Cauchy–Schwarz for covariances**: `|r| ≤ 1`. -/
theorem covariance_sq_le [IsFiniteMeasure μ] {X Y : Ω → ℝ} (hX : MemLp X 2 μ)
    (hY : MemLp Y 2 μ) : cov[X, Y; μ] ^ 2 ≤ Var[X; μ] * Var[Y; μ] := by
  have hq : ∀ t : ℝ, 0 ≤ Var[X; μ] * (t * t) + 2 * cov[X, Y; μ] * t + Var[Y; μ] := by
    intro t
    have h := variance_nonneg (fun ω => t * X ω + Y ω) μ
    rw [variance_fun_add (hX.const_mul t) hY, variance_const_mul,
      covariance_const_mul_left] at h
    nlinarith [h]
  have hd := discrim_le_zero hq
  rw [discrim] at hd
  nlinarith [hd]

lemma abs_covariance_le [IsFiniteMeasure μ] {X Y : Ω → ℝ} (hX : MemLp X 2 μ)
    (hY : MemLp Y 2 μ) :
    |cov[X, Y; μ]| ≤ Real.sqrt (Var[X; μ]) * Real.sqrt (Var[Y; μ]) := by
  rw [← Real.sqrt_mul (variance_nonneg _ _)]
  exact Real.abs_le_sqrt (covariance_sq_le hX hY)

/-- **Worst-case bound**: `u_c ≤ ∑ |cᵢ| uᵢ` for any correlation structure. -/
theorem sqrt_variance_linear_le [IsFiniteMeasure μ] {X : ι → Ω → ℝ}
    (hX : ∀ i, MemLp (X i) 2 μ) (c : ι → ℝ) :
    Real.sqrt (Var[fun ω => ∑ i, c i * X i ω; μ]) ≤
      ∑ i, |c i| * Real.sqrt (Var[X i; μ]) := by
  have hle : Var[fun ω => ∑ i, c i * X i ω; μ] ≤ (∑ i, |c i| * Real.sqrt (Var[X i; μ])) ^ 2 := by
    rw [variance_linear hX, sq, sum_mul_sum]
    refine sum_le_sum fun i _ => sum_le_sum fun j _ => ?_
    have h := abs_covariance_le (hX i) (hX j)
    calc c i * c j * cov[X i, X j; μ] ≤ |c i * c j * cov[X i, X j; μ]| := le_abs_self _
      _ = |c i| * |c j| * |cov[X i, X j; μ]| := by rw [abs_mul, abs_mul]
      _ ≤ |c i| * |c j| * (Real.sqrt (Var[X i; μ]) * Real.sqrt (Var[X j; μ])) :=
          mul_le_mul_of_nonneg_left h (by positivity)
      _ = |c i| * Real.sqrt (Var[X i; μ]) * (|c j| * Real.sqrt (Var[X j; μ])) := by ring
  have hnn : 0 ≤ ∑ i, |c i| * Real.sqrt (Var[X i; μ]) :=
    sum_nonneg fun i _ => by positivity
  calc Real.sqrt (Var[fun ω => ∑ i, c i * X i ω; μ])
      ≤ Real.sqrt ((∑ i, |c i| * Real.sqrt (Var[X i; μ])) ^ 2) := Real.sqrt_le_sqrt hle
    _ = ∑ i, |c i| * Real.sqrt (Var[X i; μ]) := Real.sqrt_sq hnn

/-- **Fully correlated inputs** (`rᵢⱼ = 1`): `u_c = |∑ cᵢ uᵢ|`. -/
theorem sqrt_variance_linear_full [IsFiniteMeasure μ] {X : ι → Ω → ℝ}
    (hX : ∀ i, MemLp (X i) 2 μ)
    (hfull : ∀ i j, cov[X i, X j; μ] = Real.sqrt (Var[X i; μ]) * Real.sqrt (Var[X j; μ]))
    (c : ι → ℝ) :
    Real.sqrt (Var[fun ω => ∑ i, c i * X i ω; μ]) = |∑ i, c i * Real.sqrt (Var[X i; μ])| := by
  rw [variance_linear hX, ← Real.sqrt_sq_eq_abs, sq, sum_mul_sum]
  congr 1
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [hfull]
  ring

/-- **Monte Carlo standard error.** The mean of `n ≥ 1` pairwise uncorrelated draws of
common variance `σ²` has variance `σ² / n`. -/
theorem variance_mean_uncorrelated [IsFiniteMeasure μ] {n : ℕ} (hn : 0 < n)
    {Y : Fin n → Ω → ℝ} (hY : ∀ i, MemLp (Y i) 2 μ)
    (hunc : ∀ i j, i ≠ j → cov[Y i, Y j; μ] = 0) {σ2 : ℝ} (hσ : ∀ i, Var[Y i; μ] = σ2) :
    Var[fun ω => ∑ i, (1 / (n : ℝ)) * Y i ω; μ] = σ2 / n := by
  rw [variance_linear_uncorrelated hY hunc]
  simp only [hσ, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  field_simp

end StatsLab.Gum
