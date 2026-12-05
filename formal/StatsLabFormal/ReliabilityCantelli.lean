/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Cantelli's inequality and a distribution-free failure-probability bound from the
reliability index.
-/
import Mathlib.Probability.Moments.Variance

/-!
# Distribution-free failure probability

* `cantelli`: for a square-integrable `X` and `t > 0`,
  `P(X ≤ E X - t) ≤ Var X / (Var X + t²)` (Cantelli's one-sided Chebyshev inequality;
  the same statement is in the Isabelle AFP entry `Concentration_Inequalities`).
* `failure_le_of_reliability_index`: for a safety margin `M` (resistance minus load) with
  positive mean and positive variance, the failure probability `P(M ≤ 0)` is at most
  `1 / (1 + β²)`, where `β = E M / SD M` is the Cornell reliability index. The bound
  holds for every distribution; under a Gaussian margin the failure probability is
  `Φ(-β)`, much smaller. With `β = 3` the bound is `0.1` against `1.3e-3` for the Gaussian.
-/

open MeasureTheory ProbabilityTheory

namespace StatsLab.Reliability

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

private lemma A1 {X : Ω → ℝ} (hX : MemLp X 2 μ) :
    Integrable (fun ω => (X ω - μ[X]) ^ 2) μ := by
  have := (hX.sub (memLp_const (μ[X]))).integrable_sq
  exact this

private lemma A2 {X : Ω → ℝ} (hX : MemLp X 2 μ) (a : ℝ) :
    Integrable (fun ω => (a - (X ω - μ[X])) ^ 2) μ := by
  have := ((memLp_const a).sub (hX.sub (memLp_const (μ[X])))).integrable_sq
  exact this

private lemma A3 {X : Ω → ℝ} (hX : MemLp X 2 μ) :
    ∫ ω, (X ω - μ[X]) ∂μ = 0 := by
  have hX1 : Integrable X μ := hX.integrable one_le_two
  rw [integral_sub hX1 (integrable_const _)]; simp

private lemma A4 {X : Ω → ℝ} (hX : MemLp X 2 μ) (a : ℝ) :
    ∫ ω, (a - (X ω - μ[X])) ^ 2 ∂μ = a ^ 2 + variance X μ := by
  have hX1 : Integrable X μ := hX.integrable one_le_two
  have hI1 : Integrable (fun ω => X ω - μ[X]) μ := hX1.sub (integrable_const _)
  have hI2 : Integrable (fun ω => (X ω - μ[X]) ^ 2) μ := A1 hX
  have h3 : Integrable (fun ω => a ^ 2 + (X ω - μ[X]) ^ 2) μ := (integrable_const _).add hI2
  have e : (fun ω => (a - (X ω - μ[X])) ^ 2) =
      fun ω => (a ^ 2 + (X ω - μ[X]) ^ 2) - 2 * a * (X ω - μ[X]) := by
    funext ω; ring
  rw [e, integral_sub h3 (hI1.const_mul _), integral_add (integrable_const _) hI2,
    integral_const_mul, A3 hX, ← variance_eq_integral hX.aemeasurable]
  simp

private lemma key_alg (V t a : ℝ) (ht : 0 < t) (ha : a = V / t) :
    (a ^ 2 + V) * (V + t ^ 2) = V * (t + a) ^ 2 := by
  subst ha; field_simp; ring

/-- **Cantelli's inequality.** -/
theorem cantelli {X : Ω → ℝ} (hX : MemLp X 2 μ) {t : ℝ} (ht : 0 < t) :
    μ.real {ω | X ω ≤ μ[X] - t} ≤ variance X μ / (variance X μ + t ^ 2) := by
  have hV0 : 0 ≤ variance X μ := variance_nonneg X μ
  obtain ⟨a, ha⟩ : ∃ a : ℝ, a = variance X μ / t := ⟨_, rfl⟩
  have ha0 : 0 ≤ a := by rw [ha]; exact div_nonneg hV0 ht.le
  have hc : 0 < (t + a) ^ 2 := by positivity
  have hsub : {ω | X ω ≤ μ[X] - t} ⊆ {ω | (t + a) ^ 2 ≤ (a - (X ω - μ[X])) ^ 2} := by
    intro ω hω
    have hω' : X ω ≤ μ[X] - t := hω
    have h : t + a ≤ a - (X ω - μ[X]) := by linarith
    have h2 : (t + a) ^ 2 ≤ (a - (X ω - μ[X])) ^ 2 :=
      pow_le_pow_left₀ (by linarith) h 2
    exact h2
  have hmark : (t + a) ^ 2 * μ.real {ω | (t + a) ^ 2 ≤ (a - (X ω - μ[X])) ^ 2} ≤
      ∫ ω, (a - (X ω - μ[X])) ^ 2 ∂μ :=
    mul_meas_ge_le_integral_of_nonneg (ae_of_all _ fun ω => sq_nonneg _) (A2 hX a) ((t + a) ^ 2)
  rw [A4 hX a] at hmark
  have hmono : μ.real {ω | X ω ≤ μ[X] - t} ≤
      μ.real {ω | (t + a) ^ 2 ≤ (a - (X ω - μ[X])) ^ 2} :=
    measureReal_mono hsub (measure_ne_top μ _)
  have hcr : (t + a) ^ 2 * μ.real {ω | X ω ≤ μ[X] - t} ≤ a ^ 2 + variance X μ :=
    le_trans (mul_le_mul_of_nonneg_left hmono hc.le) hmark
  have key := key_alg (variance X μ) t a ht ha
  have hpos : 0 < variance X μ + t ^ 2 := by positivity
  rw [le_div_iff₀ hpos]
  refine le_of_mul_le_mul_left ?_ hc
  nlinarith [mul_le_mul_of_nonneg_right hcr hpos.le]

/-- **Failure probability from the reliability index**, for any distribution. -/
theorem failure_le_of_reliability_index {M : Ω → ℝ} (hM : MemLp M 2 μ) (hmean : 0 < μ[M])
    (hvar : 0 < variance M μ) :
    μ.real {ω | M ω ≤ 0} ≤ 1 / (1 + μ[M] ^ 2 / variance M μ) := by
  have e : {ω | M ω ≤ 0} = {ω | M ω ≤ μ[M] - μ[M]} := by simp
  rw [e]
  refine le_trans (cantelli hM hmean) (le_of_eq ?_)
  field_simp

end StatsLab.Reliability
