import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic

/-!
# The least fuel that holds a growing oscillation

The unstable part is a complex number `z` with `dz = (1 + i ω) z dτ + dW + dU` in scaled units, two
independent noises of intensity one, and corrections that work equally in all directions. For a cost
function of the distance `r = |z|` alone the turn drops out: the generator of a slope `w` is
`(w' + w / r) / 2 + r w`.

* `exists_root`: some `y` in `[1, 2]` has `exp y = 1 + 2 y`.
* `radial_generator`: `w = ρ (1 - exp(-r²)) / r` has the constant gain `ρ`.
* `slope_le`: for `ρ = R + 1 / (2 R)`, `R² = y`, the slope is at most one, and it is one at `R`.
* `outside_ge`: with slope one outside, the gain is at least `ρ`.
-/

open Set

namespace StatsLab.StationKeepingSpiral

theorem exists_root : ∃ y : ℝ, 1 ≤ y ∧ y ≤ 2 ∧ Real.exp y = 1 + 2 * y := by
  have hc : ContinuousOn (fun y : ℝ => Real.exp y - (1 + 2 * y)) (Icc 1 2) := by fun_prop
  have h1 : Real.exp 1 - (1 + 2 * 1) ≤ 0 := by linarith [Real.exp_one_lt_d9]
  have h2 : 0 ≤ Real.exp 2 - (1 + 2 * 2) := by
    have h : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
    nlinarith [Real.exp_one_gt_d9]
  obtain ⟨y, hy, h⟩ := intermediate_value_Icc (by norm_num) hc ⟨h1, h2⟩
  exact ⟨y, hy.1, hy.2, by simpa [sub_eq_zero] using h⟩

/-- Slope of the cost function inside the disc. -/
noncomputable def slope (ρ r : ℝ) : ℝ := ρ * (1 - Real.exp (-r ^ 2)) / r

theorem radial_generator {ρ r : ℝ} (hr : r ≠ 0) :
    ∃ w', HasDerivAt (slope ρ) w' r ∧ (w' + slope ρ r / r) / 2 + r * slope ρ r = ρ := by
  have he : HasDerivAt (fun r : ℝ => Real.exp (-r ^ 2)) (Real.exp (-r ^ 2) * -(2 * r)) r := by
    simpa using ((hasDerivAt_pow 2 r).neg).exp
  refine ⟨_, ((he.const_sub 1).const_mul ρ).div (hasDerivAt_id r) hr, ?_⟩
  simp only [slope]
  field_simp
  ring

/-- `1 - exp(-t)` lies below the multiple of `√t` that touches it at `y`: for `t = r²`. -/
theorem slope_le {y R r : ℝ} (hy : 1 ≤ y) (hroot : Real.exp y = 1 + 2 * y) (hR : 0 < R)
    (hRy : R ^ 2 = y) (hr : 0 < r) : slope (R + 1 / (2 * R)) r ≤ 1 := by
  -- `f r = exp(r²) r - ρ (exp(r²) - 1)` has the derivative `exp(r²) (1 + 2 r² - 2 ρ r)`
  set ρ := R + 1 / (2 * R) with hρ
  have hR1 : 1 ≤ R := by nlinarith
  have hroots : ∀ x : ℝ, 1 + 2 * x ^ 2 - 2 * ρ * x = 2 * (x - R) * (x - 1 / (2 * R)) := fun x => by
    rw [hρ]; field_simp; ring
  let f : ℝ → ℝ := fun x => Real.exp (x ^ 2) * x - ρ * (Real.exp (x ^ 2) - 1)
  have hd : ∀ x, HasDerivAt f (Real.exp (x ^ 2) * (1 + 2 * x ^ 2 - 2 * ρ * x)) x := fun x => by
    have he : HasDerivAt (fun x : ℝ => Real.exp (x ^ 2)) (Real.exp (x ^ 2) * (2 * x)) x := by
      simpa using (hasDerivAt_pow 2 x).exp
    refine ((he.mul (hasDerivAt_id x)).sub ((he.sub_const 1).const_mul ρ)).congr_deriv ?_
    simp only [id]
    ring
  have hcont : Continuous f := continuous_iff_continuousAt.2 fun x => (hd x).continuousAt
  have hf0 : f 0 = 0 := by simp [f]
  have hfR : f R = 0 := by
    simp only [f, hρ, hRy, hroot]
    have : R * R = y := by rw [← hRy]; ring
    field_simp
    rw [← hRy]
    ring
  have ha0 : 0 < 1 / (2 * R) := by positivity
  have haR : 1 / (2 * R) < R := by
    rw [div_lt_iff₀ (by positivity)]
    nlinarith
  have key : 0 ≤ f r := by
    rcases le_total r (1 / (2 * R)) with h | h
    · have hm : MonotoneOn f (Icc 0 (1 / (2 * R))) := by
        refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) hcont.continuousOn
          (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => ?_
        rw [interior_Icc] at hx
        rw [(hd x).deriv, hroots]
        exact mul_nonneg (Real.exp_pos _).le
          (mul_nonneg_of_nonpos_of_nonpos (by linarith [hx.2]) (by linarith [hx.2]))
      rw [← hf0]
      exact hm ⟨le_rfl, ha0.le⟩ ⟨hr.le, h⟩ hr.le
    · rcases le_total r R with h' | h'
      · have hm : AntitoneOn f (Icc (1 / (2 * R)) R) := by
          refine antitoneOn_of_deriv_nonpos (convex_Icc _ _) hcont.continuousOn
            (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => ?_
          rw [interior_Icc] at hx
          rw [(hd x).deriv, hroots]
          exact mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le
            (mul_nonpos_of_nonpos_of_nonneg (by linarith [hx.2]) (by linarith [hx.1]))
        rw [← hfR]
        exact hm ⟨h, h'⟩ ⟨haR.le, le_rfl⟩ h'
      · have hm : MonotoneOn f (Ici R) := by
          refine monotoneOn_of_deriv_nonneg (convex_Ici _) hcont.continuousOn
            (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => ?_
          rw [interior_Ici] at hx
          rw [(hd x).deriv, hroots]
          have hx' : R < x := hx
          exact mul_nonneg (Real.exp_pos _).le
            (mul_nonneg (by linarith) (by linarith))
        rw [← hfR]
        exact hm self_mem_Ici h' h'
  have h1 : Real.exp (r ^ 2) * Real.exp (-r ^ 2) = 1 := by rw [← Real.exp_add]; simp
  have hp := Real.exp_pos (-r ^ 2)
  rw [slope, div_le_one hr]
  have := mul_nonneg hp.le key
  have e : Real.exp (-r ^ 2) * f r = r - ρ * (1 - Real.exp (-r ^ 2)) := by
    simp only [f]
    linear_combination (r - ρ) * h1
  linarith

/-- The slope reaches one at the edge of the disc. -/
theorem slope_edge {y R : ℝ} (hroot : Real.exp y = 1 + 2 * y) (hR : 0 < R) (hRy : R ^ 2 = y) :
    slope (R + 1 / (2 * R)) R = 1 := by
  have hy : 0 < 1 + 2 * R ^ 2 := by positivity
  have h : Real.exp (-R ^ 2) = 1 / (1 + 2 * R ^ 2) := by
    rw [Real.exp_neg, hRy, hroot, one_div]
  rw [slope, h]
  field_simp
  ring

/-- With slope one outside the disc the gain is at least that inside. -/
theorem outside_ge {R r : ℝ} (hR : 1 ≤ R) (hr : R ≤ r) :
    R + 1 / (2 * R) ≤ (0 + 1 / r) / 2 + r * 1 := by
  have hR0 : 0 < R := by linarith
  have hr0 : 0 < r := by linarith
  rw [← sub_nonneg]
  have : (0 + 1 / r) / 2 + r * 1 - (R + 1 / (2 * R)) = (r - R) * (2 * r * R - 1) / (2 * r * R) := by
    field_simp
    ring
  rw [this]
  refine div_nonneg (mul_nonneg (by linarith) ?_) (by positivity)
  nlinarith

end StatsLab.StationKeepingSpiral
