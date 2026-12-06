/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

The virial identity for central power-law forces and its time average for the Kepler
problem.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Virial theorem

For a potential `V = c ρⁿ` the acceleration is `-c n ρ^{n-2} r⃗`. With the virial
`G = r⃗ · v⃗`:

* `virial_deriv`: `G' = 2K - n V` (`K = |v|²/2`), Euler's relation `r⃗ · ∇V = n V`.
* `virial_integral` (Kepler, `V = -μ/ρ`, `n = -1`):
  `∫₀^τ (2K + V) dt = G(τ) - G(0)`.
* `virial_average_le`: if `|G| ≤ B` (true on a bound orbit), the time average of `2K + V`
  over `[0, τ]` is at most `2B/τ` in absolute value, so `⟨K⟩ = -⟨V⟩/2` and `⟨E⟩ = ⟨V⟩/2`
  in the long-time limit.
* `virial_periodic`: over a period (`G(τ) = G(0)`), `∫₀^τ |v|² = ∫₀^τ μ/ρ` exactly.

Sources: Clausius 1870; Goldstein, Poole, Safko 2002, §3.4; Landau and Lifshitz,
*Mechanics*, §10. Read status: citation only.
-/

open Real MeasureTheory intervalIntegral

namespace StatsLab.Virial

variable {x y z u v w ρ : ℝ → ℝ}

/-- **Virial derivative** for `V = c ρⁿ`: `(r⃗ · v⃗)' = |v|² - n c ρⁿ`. -/
theorem virial_deriv {c n t : ℝ} (hx : HasDerivAt x (u t) t) (hy : HasDerivAt y (v t) t)
    (hz : HasDerivAt z (w t) t) (hu : HasDerivAt u (-(c * n * ρ t ^ (n - 2) * x t)) t)
    (hv : HasDerivAt v (-(c * n * ρ t ^ (n - 2) * y t)) t)
    (hw : HasDerivAt w (-(c * n * ρ t ^ (n - 2) * z t)) t) (hρ0 : 0 < ρ t)
    (hρ2 : ρ t ^ 2 = x t ^ 2 + y t ^ 2 + z t ^ 2) :
    HasDerivAt (fun s => x s * u s + y s * v s + z s * w s)
      (u t ^ 2 + v t ^ 2 + w t ^ 2 - n * (c * ρ t ^ n)) t := by
  have key : ρ t ^ (n - 2) * ρ t ^ 2 = ρ t ^ n := by
    rw [Real.rpow_sub hρ0, Real.rpow_two, div_mul_cancel₀ _ (pow_ne_zero 2 hρ0.ne')]
  refine (((hx.fun_mul hu).fun_add (hy.fun_mul hv)).fun_add (hz.fun_mul hw)).congr_deriv ?_
  linear_combination (c * n * ρ t ^ (n - 2)) * hρ2 + (-(c * n)) * key

/-- Kepler case of `virial_deriv`: `(r⃗ · v⃗)' = 2K + V` with `V = -μ/ρ`. -/
theorem virial_deriv_kepler {μ t : ℝ} (hx : HasDerivAt x (u t) t) (hy : HasDerivAt y (v t) t)
    (hz : HasDerivAt z (w t) t) (hu : HasDerivAt u (-(μ / ρ t ^ 3 * x t)) t)
    (hv : HasDerivAt v (-(μ / ρ t ^ 3 * y t)) t) (hw : HasDerivAt w (-(μ / ρ t ^ 3 * z t)) t)
    (hρ0 : ρ t ≠ 0) (hρ2 : ρ t ^ 2 = x t ^ 2 + y t ^ 2 + z t ^ 2) :
    HasDerivAt (fun s => x s * u s + y s * v s + z s * w s)
      (u t ^ 2 + v t ^ 2 + w t ^ 2 - μ / ρ t) t := by
  have hinv : ρ t * (ρ t)⁻¹ = 1 := mul_inv_cancel₀ hρ0
  refine (((hx.fun_mul hu).fun_add (hy.fun_mul hv)).fun_add (hz.fun_mul hw)).congr_deriv ?_
  linear_combination (μ / ρ t ^ 3) * hρ2 + (-(μ * (ρ t)⁻¹ ^ 2 * ρ t)) * hinv
    + (-(μ * (ρ t)⁻¹)) * hinv

section Kepler

variable {μ : ℝ}

/-- Standing hypotheses: a solution of the Kepler problem on all of `ℝ`. -/
structure KeplerSolution (μ : ℝ) (x y z u v w ρ : ℝ → ℝ) : Prop where
  hx : ∀ t, HasDerivAt x (u t) t
  hy : ∀ t, HasDerivAt y (v t) t
  hz : ∀ t, HasDerivAt z (w t) t
  hu : ∀ t, HasDerivAt u (-(μ / ρ t ^ 3 * x t)) t
  hv : ∀ t, HasDerivAt v (-(μ / ρ t ^ 3 * y t)) t
  hw : ∀ t, HasDerivAt w (-(μ / ρ t ^ 3 * z t)) t
  hρc : Continuous ρ
  hρ0 : ∀ t, ρ t ≠ 0
  hρ2 : ∀ t, ρ t ^ 2 = x t ^ 2 + y t ^ 2 + z t ^ 2

/-- **Virial identity** `∫₀^τ (|v|² - μ/ρ) dt = G(τ) - G(0)`. -/
theorem virial_integral (h : KeplerSolution μ x y z u v w ρ) (τ : ℝ) :
    ∫ t in (0 : ℝ)..τ, (u t ^ 2 + v t ^ 2 + w t ^ 2 - μ / ρ t)
      = (x τ * u τ + y τ * v τ + z τ * w τ) - (x 0 * u 0 + y 0 * v 0 + z 0 * w 0) := by
  have huc : Continuous u := continuous_iff_continuousAt.2 fun t => (h.hu t).continuousAt
  have hvc : Continuous v := continuous_iff_continuousAt.2 fun t => (h.hv t).continuousAt
  have hwc : Continuous w := continuous_iff_continuousAt.2 fun t => (h.hw t).continuousAt
  have hcont : Continuous (fun t => u t ^ 2 + v t ^ 2 + w t ^ 2 - μ / ρ t) :=
    (((huc.pow 2).add (hvc.pow 2)).add (hwc.pow 2)).sub (continuous_const.div h.hρc h.hρ0)
  exact integral_eq_sub_of_hasDerivAt
    (f := fun s => x s * u s + y s * v s + z s * w s)
    (fun t _ => virial_deriv_kepler (h.hx t) (h.hy t) (h.hz t) (h.hu t) (h.hv t) (h.hw t)
      (h.hρ0 t) (h.hρ2 t))
    (hcont.intervalIntegrable 0 τ)

/-- **Time average of `2K + V`** is at most `2B/τ` when `|r⃗ · v⃗| ≤ B`. -/
theorem virial_average_le (h : KeplerSolution μ x y z u v w ρ) {B τ : ℝ} (hτ : 0 < τ)
    (hB : ∀ t, |x t * u t + y t * v t + z t * w t| ≤ B) :
    |(1 / τ) * ∫ t in (0 : ℝ)..τ, (u t ^ 2 + v t ^ 2 + w t ^ 2 - μ / ρ t)| ≤ 2 * B / τ := by
  rw [virial_integral h τ, abs_mul, abs_of_pos (one_div_pos.2 hτ)]
  have h1 := abs_sub (x τ * u τ + y τ * v τ + z τ * w τ) (x 0 * u 0 + y 0 * v 0 + z 0 * w 0)
  calc 1 / τ * |(x τ * u τ + y τ * v τ + z τ * w τ) - (x 0 * u 0 + y 0 * v 0 + z 0 * w 0)|
      ≤ 1 / τ * (2 * B) :=
        mul_le_mul_of_nonneg_left (by linarith [hB τ, hB 0]) (one_div_pos.2 hτ).le
    _ = 2 * B / τ := by ring

/-- **Over a period** `∫₀^τ |v|² = ∫₀^τ μ/ρ`, i.e. `⟨2K⟩ = -⟨V⟩`. -/
theorem virial_periodic (h : KeplerSolution μ x y z u v w ρ) {τ : ℝ}
    (hper : x τ * u τ + y τ * v τ + z τ * w τ = x 0 * u 0 + y 0 * v 0 + z 0 * w 0) :
    ∫ t in (0 : ℝ)..τ, (u t ^ 2 + v t ^ 2 + w t ^ 2 - μ / ρ t) = 0 := by
  rw [virial_integral h τ, hper, sub_self]

end Kepler

end StatsLab.Virial
