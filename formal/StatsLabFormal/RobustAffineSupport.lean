/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Exact worst case of an affine constraint over an ellipsoidal and over a box uncertainty set.
-/
import Mathlib.Analysis.InnerProductSpace.Adjoint

/-!
# Robust counterparts of an affine constraint

Library functions backed by this file: `uncertis.engineering.reliability.robust_affine_support`
and `robust_affine_constraint` (`src/uncertis/engineering/reliability/robust.py`,
[EQ-REL-ROBUST-001], [EQ-REL-ROBUST-002]); their docstrings say "classical, not read,
derived here in ADR-0392".

* `ellipsoid_support`: over the ellipsoid `ξ = μ + L z`, `‖z‖ ≤ ρ`, the maximum of
  `a + ⟪b, ξ⟫` is `a + ⟪b, μ⟫ + ρ ‖Lᵀ b‖`, attained at `z = (ρ / ‖Lᵀ b‖) Lᵀ b` (or `z = 0`
  when `Lᵀ b = 0`). For matrices on `ℝⁿ`, `Lᵀ` is the transpose. Source: Ben-Tal and
  Nemirovski, Math. Oper. Res. 23(4), 1998, and *Robust Optimization* (Ben-Tal, El Ghaoui,
  Nemirovski, 2009), §1.3; the proof is the Cauchy–Schwarz inequality.
* `box_support`: over the box `ξᵢ = μᵢ + rᵢ zᵢ`, `|zᵢ| ≤ 1`, `rᵢ ≥ 0`, the maximum is
  `a + ∑ bᵢ μᵢ + ∑ rᵢ |bᵢ|`, attained at `zᵢ = ±1` with the sign of `bᵢ` (Soyster, Oper.
  Res. 21(5), 1973; Ben-Tal, El Ghaoui and Nemirovski 2009, §1.3).

`IsGreatest` states both that the value is an upper bound and that it is attained, so the
constraint `a + ⟪b, ξ⟫ ≤ 0` holds on the whole set iff the stated value is `≤ 0`.
-/

open scoped RealInnerProductSpace
open Set Finset

namespace StatsLab.Robust

section Ellipsoid

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

omit [CompleteSpace E] in
lemma inner_le_of_norm_le (w z : E) {ρ : ℝ} (hz : ‖z‖ ≤ ρ) : ⟪w, z⟫ ≤ ρ * ‖w‖ :=
  calc ⟪w, z⟫ ≤ ‖w‖ * ‖z‖ := real_inner_le_norm w z
    _ ≤ ‖w‖ * ρ := mul_le_mul_of_nonneg_left hz (norm_nonneg _)
    _ = ρ * ‖w‖ := mul_comm _ _

/-- **Ellipsoidal worst case** `a + ⟪b, μ⟫ + ρ ‖Lᵀ b‖`. -/
theorem ellipsoid_support (a : ℝ) (b μ : F) (L : E →L[ℝ] F) {ρ : ℝ} (hρ : 0 ≤ ρ) :
    IsGreatest ((fun z => a + ⟪b, μ + L z⟫) '' Metric.closedBall 0 ρ)
      (a + ⟪b, μ⟫ + ρ * ‖ContinuousLinearMap.adjoint L b‖) := by
  set w := ContinuousLinearMap.adjoint L b with hw_def
  have hform : ∀ z, a + ⟪b, μ + L z⟫ = a + ⟪b, μ⟫ + ⟪w, z⟫ := by
    intro z
    rw [inner_add_right, hw_def, ContinuousLinearMap.adjoint_inner_left]
    ring
  refine ⟨?_, ?_⟩
  · by_cases hw : w = 0
    · refine ⟨0, Metric.mem_closedBall_self hρ, ?_⟩
      show a + ⟪b, μ + L 0⟫ = _
      rw [hform, hw]
      simp
    · have hw' : ‖w‖ ≠ 0 := norm_ne_zero_iff.2 hw
      refine ⟨(ρ / ‖w‖) • w, ?_, ?_⟩
      · rw [Metric.mem_closedBall, dist_zero_right, norm_smul, Real.norm_eq_abs, abs_div,
          abs_of_nonneg hρ, abs_norm, div_mul_cancel₀ _ hw']
      · show a + ⟪b, μ + L ((ρ / ‖w‖) • w)⟫ = _
        rw [hform, real_inner_smul_right, real_inner_self_eq_norm_sq, pow_two, ← mul_assoc,
          div_mul_cancel₀ _ hw']
  · rintro y ⟨z, hz, rfl⟩
    rw [Metric.mem_closedBall, dist_zero_right] at hz
    show a + ⟪b, μ + L z⟫ ≤ _
    rw [hform]
    linarith [inner_le_of_norm_le w z hz]

end Ellipsoid

/-- **Box worst case** `a + ∑ bᵢ μᵢ + ∑ rᵢ |bᵢ|`. -/
theorem box_support {ι : Type*} [Fintype ι] (a : ℝ) (b μ r : ι → ℝ) (hr : ∀ i, 0 ≤ r i) :
    IsGreatest ((fun z : ι → ℝ => a + ∑ i, b i * (μ i + r i * z i)) '' {z | ∀ i, |z i| ≤ 1})
      (a + ∑ i, b i * μ i + ∑ i, r i * |b i|) := by
  have hform : ∀ z : ι → ℝ, a + ∑ i, b i * (μ i + r i * z i) =
      a + ∑ i, b i * μ i + ∑ i, r i * (b i * z i) := by
    intro z
    rw [add_assoc, ← sum_add_distrib]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    ring
  refine ⟨⟨fun i => if 0 ≤ b i then 1 else -1, fun i => ?_, ?_⟩, ?_⟩
  · show |(if 0 ≤ b i then (1 : ℝ) else -1)| ≤ 1
    split_ifs <;> simp
  · show a + ∑ i, b i * (μ i + r i * (if 0 ≤ b i then (1 : ℝ) else -1)) = _
    rw [hform]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    split_ifs with h
    · rw [abs_of_nonneg h, mul_one]
    · rw [abs_of_neg (not_le.1 h)]
      ring
  · rintro y ⟨z, hz, rfl⟩
    show a + ∑ i, b i * (μ i + r i * z i) ≤ _
    rw [hform]
    have hsum : ∑ i, r i * (b i * z i) ≤ ∑ i, r i * |b i| := by
      refine sum_le_sum fun i _ => ?_
      have h1 : b i * z i ≤ |b i| :=
        calc b i * z i ≤ |b i * z i| := le_abs_self _
          _ = |b i| * |z i| := abs_mul _ _
          _ ≤ |b i| * 1 := mul_le_mul_of_nonneg_left (hz i) (abs_nonneg _)
          _ = |b i| := mul_one _
      exact mul_le_mul_of_nonneg_left h1 (hr i)
    linarith

end StatsLab.Robust
