/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

ADR-0140, Decision 4 (`maximum_disc_probability`): uniqueness of the maximum of the
probability content of a convex region over a scaled covariance.
-/
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.Convex.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Order.Filter.Extr
import Mathlib.Tactic.Linarith

/-!
# The maximum probability over `c ↦ N(m, c Σ)` is unique

Let `D` be a convex region (the hard-body disc), `m ∉ D` and `Σ` positive definite.
With `K = Σ^(-1/2)(D - m)` and `λ = c^(-1/2)`, the probability that `N(m, c Σ)` gives
`D` is `P(c) = γ(λ K)` for the standard Gaussian measure `γ`. The note
(`docs/research/formal-verification/README.md`, Theorem D1) proves:

1. `λ K` is convex in `λ` in the sense of `dilate_combination` (proved here);
2. `γ` is log-concave (Prékopa–Leindler, classical, not formalised here), so with (1)
   `F(λ) = γ(λ K)` is log-concave on `(0, ∞)`;
3. `F` is real analytic, positive and tends to `0` at `0⁺` and `∞`, so it is not constant
   on any interval (not formalised here).

This file proves the order-theoretic step: a positive log-concave function that is not
constant on any interval has at most one maximiser (`unique_maximizer_of_logConcave`),
and the change of variables `λ = c^(-1/2)` carries this to `P`
(`unique_maximizer_scaled`). Inputs (2) and (3) enter as hypotheses, so this file does
not by itself establish them.
-/

open Set Filter Pointwise

namespace StatsLab.Disc

/-- **Dilations of a convex set combine linearly.** -/
theorem dilate_combination {E : Type*} [AddCommGroup E] [Module ℝ E] {K : Set E}
    (hK : Convex ℝ K) {l₁ l₂ θ : ℝ} (h₁ : 0 ≤ l₁) (h₂ : 0 ≤ l₂) (hθ₀ : 0 ≤ θ) (hθ₁ : θ ≤ 1) :
    (1 - θ) • (l₁ • K) + θ • (l₂ • K) = ((1 - θ) * l₁ + θ * l₂) • K := by
  rw [smul_smul, smul_smul, hK.add_smul (mul_nonneg (by linarith) h₁) (mul_nonneg hθ₀ h₂)]

/-- **A positive log-concave function that is constant on no interval has at most one
maximiser on `(0, ∞)`.** -/
theorem unique_maximizer_of_logConcave {f : ℝ → ℝ} (hpos : ∀ x, 0 < x → 0 < f x)
    (hcc : ConcaveOn ℝ (Ioi 0) fun x => Real.log (f x))
    (hnc : ∀ a b, 0 < a → a < b → ∃ x ∈ Icc a b, f x ≠ f a) {x₁ x₂ : ℝ} (hx₁ : 0 < x₁)
    (hx₂ : 0 < x₂) (h₁ : IsMaxOn f (Ioi 0) x₁) (h₂ : IsMaxOn f (Ioi 0) x₂) : x₁ = x₂ := by
  -- the case `a < b` with both maximisers
  have key : ∀ a b, 0 < a → a < b → IsMaxOn f (Ioi 0) a → IsMaxOn f (Ioi 0) b → False := by
    intro a b ha hab hma hmb
    have hbpos : 0 < b := ha.trans hab
    have hfab : f b = f a :=
      le_antisymm (isMaxOn_iff.mp hma b hbpos) (isMaxOn_iff.mp hmb a ha)
    obtain ⟨z, hz, hne⟩ := hnc a b ha hab
    have hzpos : 0 < z := ha.trans_le hz.1
    have hle : f z ≤ f a := isMaxOn_iff.mp hma z hzpos
    have hlog : min (Real.log (f a)) (Real.log (f b)) ≤ Real.log (f z) :=
      hcc.min_le_of_mem_Icc (mem_Ioi.mpr ha) (mem_Ioi.mpr hbpos) hz
    rw [hfab, min_self, Real.log_le_log_iff (hpos a ha) (hpos z hzpos)] at hlog
    exact hne (le_antisymm hle hlog)
  rcases lt_trichotomy x₁ x₂ with hlt | heq | hgt
  · exact (key x₁ x₂ hx₁ hlt h₁ h₂).elim
  · exact heq
  · exact (key x₂ x₁ hx₂ hgt h₂ h₁).elim

/-- **Uniqueness in the covariance scale.** If `P c = F (1 / √c)` for `c > 0`, with `F` as in
`unique_maximizer_of_logConcave`, then `P` has at most one maximiser on `(0, ∞)`. -/
theorem unique_maximizer_scaled {F P : ℝ → ℝ} (hPF : ∀ c, 0 < c → P c = F (1 / Real.sqrt c))
    (hpos : ∀ x, 0 < x → 0 < F x) (hcc : ConcaveOn ℝ (Ioi 0) fun x => Real.log (F x))
    (hnc : ∀ a b, 0 < a → a < b → ∃ x ∈ Icc a b, F x ≠ F a) {c₁ c₂ : ℝ} (hc₁ : 0 < c₁)
    (hc₂ : 0 < c₂) (h₁ : IsMaxOn P (Ioi 0) c₁) (h₂ : IsMaxOn P (Ioi 0) c₂) : c₁ = c₂ := by
  -- a maximiser `c` of `P` gives the maximiser `1/√c` of `F`
  have transfer : ∀ c, 0 < c → IsMaxOn P (Ioi 0) c → IsMaxOn F (Ioi 0) (1 / Real.sqrt c) := by
    intro c hc hmax
    refine isMaxOn_iff.mpr fun l hl => ?_
    have hl' : (0 : ℝ) < l := hl
    have hcl : 0 < (1 / l) ^ 2 := by positivity
    have hFl : F l = P ((1 / l) ^ 2) := by
      rw [hPF _ hcl, Real.sqrt_sq (by positivity), one_div_one_div]
    rw [hFl, ← hPF c hc]
    exact isMaxOn_iff.mp hmax _ hcl
  have hs₁ : 0 < 1 / Real.sqrt c₁ := by positivity
  have hs₂ : 0 < 1 / Real.sqrt c₂ := by positivity
  have heq := unique_maximizer_of_logConcave hpos hcc hnc hs₁ hs₂ (transfer c₁ hc₁ h₁)
    (transfer c₂ hc₂ h₂)
  have hsq : Real.sqrt c₁ = Real.sqrt c₂ := by
    have := congrArg (fun t => 1 / t) heq
    simpa only [one_div_one_div] using this
  exact (Real.sqrt_inj hc₁.le hc₂.le).mp hsq

end StatsLab.Disc
