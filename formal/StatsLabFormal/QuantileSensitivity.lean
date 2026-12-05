/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

ADR-0334, Decision 1: the derivative of a posterior quantile along a perturbation.
-/
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The implicit derivative of a quantile

`measurement.inference.posterior_quantile_sensitivity.quantile_sensitivity` returns
`d q_p / d ε = -Cov(1{θ ≤ q_p}, u) / f(q_p)`, derived from `F_ε(q_ε) = p` and
`∂_ε F_ε(x) = Cov(1{θ ≤ x}, u)`.

`quantile_deriv` proves the step from those two facts to the formula, with the
hypotheses it needs stated: the map `(ε, x) ↦ F_ε(x)` is (Fréchet) differentiable at
`(0, q_0)` with partial derivatives `a = ∂_ε F` and `b = ∂_x F = f(q_0) ≠ 0`, the
quantile path `ε ↦ q_ε` is differentiable at `0`, and `F_ε(q_ε) = p` near `ε = 0`.
Then `q'(0) = -a / b`. Joint differentiability is the condition that the module's
derivation uses implicitly; it holds for the exponential tilts `p_ε ∝ p e^{ε u}`
when `u` has an exponential moment and the posterior density is continuous and
positive at `q_0`. The differentiability of `q` itself follows from the implicit
function theorem under the same conditions; it is assumed here.

`normal_tilt_quantile_deriv` checks the closed form used in the tests: tilting
`N(m, v)` by `e^{ε θ}` gives `N(m + ε v, v)`, whose `p` quantile `m + ε v + √v z_p` has
derivative `v` for every `p`.
-/

open ContinuousLinearMap

namespace StatsLab.Quantile

/-- **Implicit derivative of a quantile.** -/
theorem quantile_deriv {F : ℝ × ℝ → ℝ} {q : ℝ → ℝ} {p a b q' : ℝ}
    (hF : HasFDerivAt F (a • fst ℝ ℝ ℝ + b • snd ℝ ℝ ℝ) (0, q 0))
    (hq : HasDerivAt q q' 0) (hlevel : ∀ᶠ e in nhds (0 : ℝ), F (e, q e) = p) (hb : b ≠ 0) :
    q' = -a / b := by
  have hpath : HasDerivAt (fun e => (e, q e)) ((1 : ℝ), q') 0 :=
    (hasDerivAt_id (0 : ℝ)).prodMk hq
  have hcomp : HasDerivAt (fun e => F (e, q e)) (a + b * q') 0 := by
    have h := hF.comp_hasDerivAt (x := (0 : ℝ)) hpath
    have hval : (a • fst ℝ ℝ ℝ + b • snd ℝ ℝ ℝ) ((1 : ℝ), q') = a + b * q' := by
      rw [add_apply, smul_apply, smul_apply, smul_eq_mul, smul_eq_mul]
      change a * 1 + b * q' = a + b * q'
      ring
    rw [hval] at h
    exact h
  have hconst : HasDerivAt (fun e => F (e, q e)) 0 0 :=
    (hasDerivAt_const (0 : ℝ) p).congr_of_eventuallyEq hlevel
  have hzero : a + b * q' = 0 := hcomp.unique hconst
  field_simp
  linarith

/-- The quantile of the tilted normal law and its derivative. -/
theorem normal_tilt_quantile_deriv (m v z : ℝ) :
    HasDerivAt (fun e : ℝ => m + e * v + Real.sqrt v * z) v 0 := by
  have h : HasDerivAt (fun e : ℝ => e * v) (1 * v) 0 := (hasDerivAt_id (0 : ℝ)).mul_const v
  rw [one_mul] at h
  exact (h.const_add m).add_const (Real.sqrt v * z)

end StatsLab.Quantile
