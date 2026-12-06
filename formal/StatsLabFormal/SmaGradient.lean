/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

The Cartesian gradient of the semi-major axis.
-/
import StatsLabFormal.OrbitMeanMotion
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# Gradient of the semi-major axis with respect to the Cartesian state

Library function backed: `semi_major_axis_gradient(position, velocity, mu)`
(`src/uncertis/engineering/aerospace/orbit_uncertainty.py`, [EQ-AERO-ORBUQ-001]), which
returns `∂a/∂r⃗ = 2 a² r⃗ / r³` and `∂a/∂v⃗ = 2 a² v⃗ / μ` for `a = 1/(2/r - v·v/μ)`.
ADR-0396 proved the derivatives along the radius and the speed only
(`Orbit.hasDerivAt_sma_radius`, `Orbit.hasDerivAt_sma_speed`) and listed the Cartesian
gradient as not covered.

* `hasDerivAt_sma_position`: varying one position coordinate `s` with the others fixed
  (`r = √(s² + B)`, `B` the sum of the other two squares), `∂a/∂s = 2 a² s / r³`.
* `hasDerivAt_sma_velocity`: varying one velocity coordinate `s` (`v = √(s² + D)`, `v ≠ 0`),
  `∂a/∂s = 2 a² s / μ`.

Each coordinate plays the role of `s` in turn, so these are the six components returned by
the library. The proofs compose the radial and speed derivatives with
`∂r/∂s = s / r` and `∂v/∂s = s / v`.
-/

open Real

namespace StatsLab.Orbit

variable {μ : ℝ}

/-- **Position part of the gradient**: `∂a/∂s = 2 a² s / r³`. -/
theorem hasDerivAt_sma_position (hμ : μ ≠ 0) {s B v : ℝ} (hρ : 0 < s ^ 2 + B)
    (hE : 2 / √(s ^ 2 + B) - v ^ 2 / μ ≠ 0) :
    HasDerivAt (fun s => sma μ (√(s ^ 2 + B)) v)
      (2 * sma μ (√(s ^ 2 + B)) v ^ 2 * s / √(s ^ 2 + B) ^ 3) s := by
  have hq : HasDerivAt (fun s => s ^ 2 + B) (2 * s) s := by
    simpa using (hasDerivAt_pow 2 s).add_const B
  have hr : √(s ^ 2 + B) ≠ 0 := (Real.sqrt_pos.2 hρ).ne'
  have h := (hasDerivAt_sma_radius hμ hr hE).comp s (hq.sqrt hρ.ne')
  refine h.congr_deriv ?_
  ring

/-- **Velocity part of the gradient**: `∂a/∂s = 2 a² s / μ`. -/
theorem hasDerivAt_sma_velocity (hμ : μ ≠ 0) {r s D : ℝ} (hv : 0 < s ^ 2 + D)
    (hE : 2 / r - (s ^ 2 + D) / μ ≠ 0) :
    HasDerivAt (fun s => sma μ r (√(s ^ 2 + D)))
      (2 * sma μ r (√(s ^ 2 + D)) ^ 2 * s / μ) s := by
  have hq : HasDerivAt (fun s => s ^ 2 + D) (2 * s) s := by
    simpa using (hasDerivAt_pow 2 s).add_const D
  have hE' : 2 / r - √(s ^ 2 + D) ^ 2 / μ ≠ 0 := by rwa [Real.sq_sqrt hv.le]
  have hsq : √(s ^ 2 + D) ≠ 0 := (Real.sqrt_pos.2 hv).ne'
  have hinv : √(s ^ 2 + D) * (√(s ^ 2 + D))⁻¹ = 1 := mul_inv_cancel₀ hsq
  have h := (hasDerivAt_sma_speed hμ hE').comp s (hq.sqrt hv.ne')
  refine h.congr_deriv ?_
  linear_combination (2 * sma μ r (√(s ^ 2 + D)) ^ 2 * s / μ) * hinv

end StatsLab.Orbit
