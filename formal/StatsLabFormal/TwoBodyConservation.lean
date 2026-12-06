/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Conservation laws of the two-body problem and the planar osculating elements.
-/
import StatsLabFormal.OrbitMeanMotion
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow

/-!
# Two-body problem: conservation laws and osculating elements

Positions `x, y, z`, velocities `u, v, w` and a radius `ρ` with `ρ² = x² + y² + z²` and
`ρ' = (x u + y v + z w) / ρ` (`hasDerivAt_radius` shows that `ρ = √(x² + y² + z²)`
qualifies). The acceleration is `-(μ / ρ³) r`.

* `angMom_conserved`: under any central acceleration `-k r` the angular momentum
  `h = r × v` has zero derivative.
* `energy_conserved`: the specific energy `|v|²/2 - μ/ρ` has zero derivative (the
  positions enter only through `ρ'`).
* `lrl_conserved`: the Laplace–Runge–Lenz vector `A = v × h - μ r / ρ` has zero derivative.
* `dot_lrl`: `r · A = |h|² - μ ρ` (the orbit equation `ρ (μ + |A| cos θ) = |h|²`), and
  `lrl_sq`: `|A|² = μ² + 2 E |h|²`, so the eccentricity `e = |A| / μ` satisfies
  `e² = 1 + 2 E |h|² / μ²`.
* `periapsis_le_radius`, `radius_le_apoapsis`: every point of the orbit has
  `|h|² / (μ + |A|) ≤ ρ`, and `ρ ≤ |h|² / (μ - |A|)` when `|A| < μ`;
  `lrl_lt_iff`: `|A| < μ ⟺ E < 0` when `h ≠ 0`; `radius_le_of_energy_neg`:
  `ρ ≤ μ / (-E)` on a bound orbit.

**Planar elements.** Library function backed: `orbital_elements(altitude, speed,
flight_path_angle)` (`src/uncertis/engineering/aerospace/ascent.py`, [EQ-AERO-ASC-005],
[REF-CURTIS-2014]). It sets `E = v²/2 - μ/r`, `H = r v cos γ`, `p = H²/μ`,
`e = √(max(1 + 2 E H²/μ², 0))`, `r_p = p/(1 + e)`, `r_a = p/(1 - e)`, `a = -μ/(2E)` and
raises "inconsistent state: negative eccentricity radicand" when the radicand is below
`-1e-12`.

* `radicand_eq`: `1 + 2 E H²/μ² = (1 - r v² cos²γ / μ)² + (r v² cos γ sin γ / μ)²`, so
  (`radicand_nonneg`) the radicand is never negative in exact arithmetic: the error can
  only be triggered by rounding, and the `max(·, 0)` changes nothing.
* `periapsis_root`, `apoapsis_root`: `r_p` and `r_a` are roots of `E ρ² + μ ρ - H²/2`,
  the radii where the radial speed vanishes (`energy_radial`:
  `E r² + μ r - H²/2 = r² v² sin²γ / 2`).
* `periapsis_le`, `le_apoapsis`: the current radius lies in `[r_p, r_a]`.
* `periapsis_add_apoapsis`: `r_p + r_a = -μ/E = 2a`; `sma_eq`: `-μ/(2E)` is the vis-viva
  semi-major axis `Orbit.sma` of `OrbitMeanMotion`.
* `ecc_lt_one_iff`: `e < 1 ⟺ E < 0` when `H ≠ 0`; `escape_iff`: `E ≥ 0 ⟺ v² ≥ 2 μ / r`.

Sources: Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed. 2014, ch. 2;
Battin, *An Introduction to the Mathematics and Methods of Astrodynamics*, 1999, ch. 3;
Goldstein, Poole, Safko, *Classical Mechanics*, 3rd ed. 2002, §3.9 (Laplace–Runge–Lenz
vector). Read status: citation only.
-/

open Real

namespace StatsLab.TwoBody

lemma hasDerivAt_sq {f : ℝ → ℝ} {f' t : ℝ} (h : HasDerivAt f f' t) :
    HasDerivAt (fun s => f s ^ 2) (2 * f t * f') t := by
  simpa using h.fun_pow 2

section Conservation

variable {x y z u v w ρ : ℝ → ℝ} {μ t : ℝ}

/-- `ρ = √(x² + y² + z²)` has derivative `(x u + y v + z w) / ρ`. -/
theorem hasDerivAt_radius (hx : HasDerivAt x (u t) t) (hy : HasDerivAt y (v t) t)
    (hz : HasDerivAt z (w t) t) (h0 : x t ^ 2 + y t ^ 2 + z t ^ 2 ≠ 0) :
    HasDerivAt (fun s => √(x s ^ 2 + y s ^ 2 + z s ^ 2))
      ((x t * u t + y t * v t + z t * w t) / √(x t ^ 2 + y t ^ 2 + z t ^ 2)) t := by
  have hS := ((hasDerivAt_sq hx).fun_add (hasDerivAt_sq hy)).fun_add (hasDerivAt_sq hz)
  refine (hS.sqrt h0).congr_deriv ?_
  ring

/-- One component of `h = r × v` under a central acceleration `-k r`. -/
theorem angMom_component (k : ℝ) (hx : HasDerivAt x (u t) t) (hy : HasDerivAt y (v t) t)
    (hu : HasDerivAt u (-(k * x t)) t) (hv : HasDerivAt v (-(k * y t)) t) :
    HasDerivAt (fun s => x s * v s - y s * u s) 0 t :=
  ((hx.mul hv).sub (hy.mul hu)).congr_deriv (by ring)

/-- **Angular momentum is conserved** under any central acceleration `-k r`. -/
theorem angMom_conserved (k : ℝ) (hx : HasDerivAt x (u t) t) (hy : HasDerivAt y (v t) t)
    (hz : HasDerivAt z (w t) t) (hu : HasDerivAt u (-(k * x t)) t)
    (hv : HasDerivAt v (-(k * y t)) t) (hw : HasDerivAt w (-(k * z t)) t) :
    HasDerivAt (fun s => y s * w s - z s * v s) 0 t ∧
      HasDerivAt (fun s => z s * u s - x s * w s) 0 t ∧
      HasDerivAt (fun s => x s * v s - y s * u s) 0 t :=
  ⟨angMom_component k hy hz hv hw, angMom_component k hz hx hw hu,
    angMom_component k hx hy hu hv⟩

/-- **Energy is conserved.** -/
theorem energy_conserved (hu : HasDerivAt u (-(μ / ρ t ^ 3 * x t)) t)
    (hv : HasDerivAt v (-(μ / ρ t ^ 3 * y t)) t) (hw : HasDerivAt w (-(μ / ρ t ^ 3 * z t)) t)
    (hρ : HasDerivAt ρ ((x t * u t + y t * v t + z t * w t) / ρ t) t) (hρ0 : ρ t ≠ 0) :
    HasDerivAt (fun s => (u s ^ 2 + v s ^ 2 + w s ^ 2) / 2 - μ / ρ s) 0 t := by
  have hK := (((hasDerivAt_sq hu).add (hasDerivAt_sq hv)).add (hasDerivAt_sq hw)).div_const 2
  have hP := (hasDerivAt_const t μ).div hρ hρ0
  refine (hK.sub hP).congr_deriv ?_
  ring

/-- One component of the Laplace–Runge–Lenz vector `A = v × h - μ r / ρ`. -/
theorem lrl_component (hx : HasDerivAt x (u t) t) (hy : HasDerivAt y (v t) t)
    (hz : HasDerivAt z (w t) t) (hu : HasDerivAt u (-(μ / ρ t ^ 3 * x t)) t)
    (hv : HasDerivAt v (-(μ / ρ t ^ 3 * y t)) t) (hw : HasDerivAt w (-(μ / ρ t ^ 3 * z t)) t)
    (hρ : HasDerivAt ρ ((x t * u t + y t * v t + z t * w t) / ρ t) t) (hρ0 : ρ t ≠ 0)
    (hρ2 : ρ t ^ 2 = x t ^ 2 + y t ^ 2 + z t ^ 2) :
    HasDerivAt (fun s => v s * (x s * v s - y s * u s) - w s * (z s * u s - x s * w s)
      - μ * x s / ρ s) 0 t := by
  have h3 := (hx.fun_mul hv).fun_sub (hy.fun_mul hu)
  have h2 := (hz.fun_mul hu).fun_sub (hx.fun_mul hw)
  have hm := (hx.const_mul μ).div hρ hρ0
  refine (((hv.fun_mul h3).fun_sub (hw.fun_mul h2)).fun_sub hm).congr_deriv ?_
  have hinv : ρ t * (ρ t)⁻¹ = 1 := mul_inv_cancel₀ hρ0
  linear_combination (-(μ / ρ t ^ 3) * u t) * hρ2 + (μ * u t * ρ t * (ρ t)⁻¹ ^ 2) * hinv

/-- **The Laplace–Runge–Lenz vector is conserved.** -/
theorem lrl_conserved (hx : HasDerivAt x (u t) t) (hy : HasDerivAt y (v t) t)
    (hz : HasDerivAt z (w t) t) (hu : HasDerivAt u (-(μ / ρ t ^ 3 * x t)) t)
    (hv : HasDerivAt v (-(μ / ρ t ^ 3 * y t)) t) (hw : HasDerivAt w (-(μ / ρ t ^ 3 * z t)) t)
    (hρ : HasDerivAt ρ ((x t * u t + y t * v t + z t * w t) / ρ t) t) (hρ0 : ρ t ≠ 0)
    (hρ2 : ρ t ^ 2 = x t ^ 2 + y t ^ 2 + z t ^ 2) :
    HasDerivAt (fun s => v s * (x s * v s - y s * u s) - w s * (z s * u s - x s * w s)
      - μ * x s / ρ s) 0 t ∧
    HasDerivAt (fun s => w s * (y s * w s - z s * v s) - u s * (x s * v s - y s * u s)
      - μ * y s / ρ s) 0 t ∧
    HasDerivAt (fun s => u s * (z s * u s - x s * w s) - v s * (y s * w s - z s * v s)
      - μ * z s / ρ s) 0 t :=
  ⟨lrl_component hx hy hz hu hv hw hρ hρ0 hρ2,
    lrl_component hy hz hx hv hw hu (hρ.congr_deriv (by ring)) hρ0 (by rw [hρ2]; ring),
    lrl_component hz hx hy hw hu hv (hρ.congr_deriv (by ring)) hρ0 (by rw [hρ2]; ring)⟩

end Conservation

section Identities

variable {x y z u v w μ ρ : ℝ}

/-- **Orbit equation** `r · A = |h|² - μ ρ`. -/
theorem dot_lrl (hρ0 : ρ ≠ 0) (hρ2 : ρ ^ 2 = x ^ 2 + y ^ 2 + z ^ 2) :
    x * (v * (x * v - y * u) - w * (z * u - x * w) - μ * x / ρ)
      + y * (w * (y * w - z * v) - u * (x * v - y * u) - μ * y / ρ)
      + z * (u * (z * u - x * w) - v * (y * w - z * v) - μ * z / ρ)
      = (y * w - z * v) ^ 2 + (z * u - x * w) ^ 2 + (x * v - y * u) ^ 2 - μ * ρ := by
  have hinv : ρ * ρ⁻¹ = 1 := mul_inv_cancel₀ hρ0
  linear_combination (μ * ρ⁻¹) * hρ2 + (-μ * ρ) * hinv

/-- **Eccentricity vector** `|A|² = μ² + 2 E |h|²`. -/
theorem lrl_sq (hρ0 : ρ ≠ 0) (hρ2 : ρ ^ 2 = x ^ 2 + y ^ 2 + z ^ 2) :
    (v * (x * v - y * u) - w * (z * u - x * w) - μ * x / ρ) ^ 2
      + (w * (y * w - z * v) - u * (x * v - y * u) - μ * y / ρ) ^ 2
      + (u * (z * u - x * w) - v * (y * w - z * v) - μ * z / ρ) ^ 2
      = μ ^ 2 + 2 * ((u ^ 2 + v ^ 2 + w ^ 2) / 2 - μ / ρ)
        * ((y * w - z * v) ^ 2 + (z * u - x * w) ^ 2 + (x * v - y * u) ^ 2) := by
  have hinv : ρ * ρ⁻¹ = 1 := mul_inv_cancel₀ hρ0
  linear_combination (-μ ^ 2 * ρ⁻¹ ^ 2) * hρ2 + (μ ^ 2 * (ρ * ρ⁻¹ + 1)) * hinv

/-- Cauchy–Schwarz in `ℝ³`. -/
lemma abs_dot_le (a b c d e f : ℝ) :
    |a * d + b * e + c * f| ≤ √(a ^ 2 + b ^ 2 + c ^ 2) * √(d ^ 2 + e ^ 2 + f ^ 2) := by
  rw [← Real.sqrt_mul (show (0 : ℝ) ≤ a ^ 2 + b ^ 2 + c ^ 2 by positivity) (d ^ 2 + e ^ 2 + f ^ 2)]
  apply Real.abs_le_sqrt
  nlinarith [sq_nonneg (a * e - b * d), sq_nonneg (a * f - c * d), sq_nonneg (b * f - c * e)]

/-- **Periapsis bound** `|h|² / (μ + |A|) ≤ ρ`. -/
theorem periapsis_le_radius (hμ : 0 < μ) (hρ : ρ = √(x ^ 2 + y ^ 2 + z ^ 2)) (hρ0 : 0 < ρ) :
    ((y * w - z * v) ^ 2 + (z * u - x * w) ^ 2 + (x * v - y * u) ^ 2)
      / (μ + √((v * (x * v - y * u) - w * (z * u - x * w) - μ * x / ρ) ^ 2
          + (w * (y * w - z * v) - u * (x * v - y * u) - μ * y / ρ) ^ 2
          + (u * (z * u - x * w) - v * (y * w - z * v) - μ * z / ρ) ^ 2)) ≤ ρ := by
  have hρ2 : ρ ^ 2 = x ^ 2 + y ^ 2 + z ^ 2 := by rw [hρ, Real.sq_sqrt (by positivity)]
  have hdot := dot_lrl (u := u) (v := v) (w := w) (μ := μ) hρ0.ne' hρ2
  have hcs := abs_dot_le x y z (v * (x * v - y * u) - w * (z * u - x * w) - μ * x / ρ)
    (w * (y * w - z * v) - u * (x * v - y * u) - μ * y / ρ)
    (u * (z * u - x * w) - v * (y * w - z * v) - μ * z / ρ)
  rw [← hρ, hdot] at hcs
  have hA := Real.sqrt_nonneg ((v * (x * v - y * u) - w * (z * u - x * w) - μ * x / ρ) ^ 2
          + (w * (y * w - z * v) - u * (x * v - y * u) - μ * y / ρ) ^ 2
          + (u * (z * u - x * w) - v * (y * w - z * v) - μ * z / ρ) ^ 2)
  rw [div_le_iff₀ (by linarith)]
  nlinarith [(abs_le.1 hcs).2]

/-- **Apoapsis bound** `ρ ≤ |h|² / (μ - |A|)` when `|A| < μ`. -/
theorem radius_le_apoapsis (hρ : ρ = √(x ^ 2 + y ^ 2 + z ^ 2)) (hρ0 : 0 < ρ)
    (hA : √((v * (x * v - y * u) - w * (z * u - x * w) - μ * x / ρ) ^ 2
          + (w * (y * w - z * v) - u * (x * v - y * u) - μ * y / ρ) ^ 2
          + (u * (z * u - x * w) - v * (y * w - z * v) - μ * z / ρ) ^ 2) < μ) :
    ρ ≤ ((y * w - z * v) ^ 2 + (z * u - x * w) ^ 2 + (x * v - y * u) ^ 2)
      / (μ - √((v * (x * v - y * u) - w * (z * u - x * w) - μ * x / ρ) ^ 2
          + (w * (y * w - z * v) - u * (x * v - y * u) - μ * y / ρ) ^ 2
          + (u * (z * u - x * w) - v * (y * w - z * v) - μ * z / ρ) ^ 2)) := by
  have hρ2 : ρ ^ 2 = x ^ 2 + y ^ 2 + z ^ 2 := by rw [hρ, Real.sq_sqrt (by positivity)]
  have hdot := dot_lrl (u := u) (v := v) (w := w) (μ := μ) hρ0.ne' hρ2
  have hcs := abs_dot_le x y z (v * (x * v - y * u) - w * (z * u - x * w) - μ * x / ρ)
    (w * (y * w - z * v) - u * (x * v - y * u) - μ * y / ρ)
    (u * (z * u - x * w) - v * (y * w - z * v) - μ * z / ρ)
  rw [← hρ, hdot] at hcs
  rw [le_div_iff₀ (by linarith)]
  nlinarith [(abs_le.1 hcs).1]

/-- **Bound orbits:** `|A| < μ ⟺ E < 0` when `h ≠ 0`. -/
theorem lrl_lt_iff (hμ : 0 < μ) (hρ0 : ρ ≠ 0) (hρ2 : ρ ^ 2 = x ^ 2 + y ^ 2 + z ^ 2)
    (hh : 0 < (y * w - z * v) ^ 2 + (z * u - x * w) ^ 2 + (x * v - y * u) ^ 2) :
    √((v * (x * v - y * u) - w * (z * u - x * w) - μ * x / ρ) ^ 2
          + (w * (y * w - z * v) - u * (x * v - y * u) - μ * y / ρ) ^ 2
          + (u * (z * u - x * w) - v * (y * w - z * v) - μ * z / ρ) ^ 2) < μ
      ↔ (u ^ 2 + v ^ 2 + w ^ 2) / 2 - μ / ρ < 0 := by
  rw [Real.sqrt_lt' hμ, lrl_sq hρ0 hρ2]
  constructor
  · intro h
    by_contra hE
    push Not at hE
    nlinarith [mul_nonneg hE hh.le]
  · intro h
    nlinarith [mul_neg_of_neg_of_pos h hh]

/-- On a bound orbit `ρ ≤ μ / (-E)`. -/
theorem radius_le_of_energy_neg (hρ0 : 0 < ρ)
    (hE : (u ^ 2 + v ^ 2 + w ^ 2) / 2 - μ / ρ < 0) :
    ρ ≤ μ / -((u ^ 2 + v ^ 2 + w ^ 2) / 2 - μ / ρ) := by
  rw [le_div_iff₀ (neg_pos.2 hE)]
  have h1 : μ / ρ * ρ = μ := div_mul_cancel₀ μ hρ0.ne'
  have hK : 0 ≤ (u ^ 2 + v ^ 2 + w ^ 2) / 2 := by positivity
  nlinarith [mul_nonneg hρ0.le hK]

end Identities

/-! ### Planar osculating elements: `orbital_elements` -/

section Planar

variable (μ r v γ : ℝ)

/-- Specific energy `v²/2 - μ/r`. -/
noncomputable def energy : ℝ := v ^ 2 / 2 - μ / r

/-- Specific angular momentum `r v cos γ`. -/
noncomputable def angMom : ℝ := r * v * cos γ

/-- `1 + 2 E H² / μ²`, the square of the eccentricity. -/
noncomputable def radicand : ℝ := 1 + 2 * energy μ r v * angMom r v γ ^ 2 / μ ^ 2

/-- Eccentricity `√(1 + 2 E H² / μ²)`. -/
noncomputable def ecc : ℝ := √(radicand μ r v γ)

/-- Semi-latus rectum `H² / μ`. -/
noncomputable def semiLatus : ℝ := angMom r v γ ^ 2 / μ

variable {μ r v γ}

/-- The radicand is a sum of two squares (the components of the eccentricity vector). -/
theorem radicand_eq (hμ : μ ≠ 0) (hr : r ≠ 0) :
    radicand μ r v γ
      = (1 - r * v ^ 2 * cos γ ^ 2 / μ) ^ 2 + (r * v ^ 2 * cos γ * sin γ / μ) ^ 2 := by
  rw [radicand, energy, angMom]
  have hr' : r * r⁻¹ = 1 := mul_inv_cancel₀ hr
  have hm' : μ * μ⁻¹ = 1 := mul_inv_cancel₀ hμ
  linear_combination (-(r ^ 2 * v ^ 4 * cos γ ^ 2 * μ⁻¹ ^ 2)) * Real.sin_sq_add_cos_sq (x := γ)
    + (-2 * r * v ^ 2 * cos γ ^ 2 * μ⁻¹ * μ * μ⁻¹) * hr' + (-2 * r * v ^ 2 * cos γ ^ 2 * μ⁻¹) * hm'

/-- **The radicand is never negative.** -/
theorem radicand_nonneg (hμ : μ ≠ 0) (hr : r ≠ 0) : 0 ≤ radicand μ r v γ := by
  rw [radicand_eq hμ hr]
  positivity

theorem ecc_sq (hμ : μ ≠ 0) (hr : r ≠ 0) : ecc μ r v γ ^ 2 = radicand μ r v γ :=
  Real.sq_sqrt (radicand_nonneg hμ hr)

/-- **Energy equation** at the current point: `E r² + μ r - H²/2 = r² v² sin²γ / 2`. -/
theorem energy_radial (hr : r ≠ 0) :
    energy μ r v * r ^ 2 + μ * r - angMom r v γ ^ 2 / 2 = r ^ 2 * v ^ 2 * sin γ ^ 2 / 2 := by
  rw [energy, angMom]
  have hr' : r * r⁻¹ = 1 := mul_inv_cancel₀ hr
  linear_combination (-(r ^ 2 * v ^ 2 / 2)) * Real.sin_sq_add_cos_sq (x := γ) + (-μ * r) * hr'

/-- If `σ² = 1 + 2 E H² / μ²`, then `H²/μ / (1 + σ)` is a root of `E ρ² + μ ρ - H²/2`. -/
lemma quadratic_root {E H μ σ : ℝ} (hμ : μ ≠ 0) (hσ : 1 + σ ≠ 0)
    (he : σ ^ 2 = 1 + 2 * E * H ^ 2 / μ ^ 2) :
    E * (H ^ 2 / μ / (1 + σ)) ^ 2 + μ * (H ^ 2 / μ / (1 + σ)) - H ^ 2 / 2 = 0 := by
  have hm : μ * μ⁻¹ = 1 := mul_inv_cancel₀ hμ
  have hd : (1 + σ) * (1 + σ)⁻¹ = 1 := mul_inv_cancel₀ hσ
  have key : 2 * E * H ^ 2 = (σ ^ 2 - 1) * μ ^ 2 := by
    linear_combination (-μ ^ 2) * he + (-2 * E * H ^ 2 * (μ * μ⁻¹ + 1)) * hm
  linear_combination (H ^ 2 * μ⁻¹ ^ 2 * (1 + σ)⁻¹ ^ 2 / 2) * key
    + (H ^ 2 * (1 + σ)⁻¹ ^ 2 / 2 * (σ ^ 2 - 1) * (μ * μ⁻¹ + 1) + H ^ 2 * (1 + σ)⁻¹) * hm
    + (H ^ 2 / 2 * ((σ - 1) * (1 + σ)⁻¹ + 1)) * hd

/-- **Periapsis** `r_p = p / (1 + e)` is a root of `E ρ² + μ ρ - H²/2`. -/
theorem periapsis_root (hμ : 0 < μ) (hr : r ≠ 0) :
    energy μ r v * (semiLatus μ r v γ / (1 + ecc μ r v γ)) ^ 2
      + μ * (semiLatus μ r v γ / (1 + ecc μ r v γ)) - angMom r v γ ^ 2 / 2 = 0 := by
  have he0 : 0 ≤ ecc μ r v γ := Real.sqrt_nonneg _
  exact quadratic_root hμ.ne' (by linarith)
    (by rw [ecc_sq hμ.ne' hr, radicand])

/-- **Apoapsis** `r_a = p / (1 - e)` is a root of `E ρ² + μ ρ - H²/2` (for `e ≠ 1`). -/
theorem apoapsis_root (hμ : 0 < μ) (hr : r ≠ 0) (he : ecc μ r v γ ≠ 1) :
    energy μ r v * (semiLatus μ r v γ / (1 - ecc μ r v γ)) ^ 2
      + μ * (semiLatus μ r v γ / (1 - ecc μ r v γ)) - angMom r v γ ^ 2 / 2 = 0 := by
  have h := quadratic_root (E := energy μ r v) (H := angMom r v γ) (σ := -ecc μ r v γ)
    hμ.ne' (by intro h; apply he; linarith) (by rw [neg_sq, ecc_sq hμ.ne' hr, radicand])
  rw [← sub_eq_add_neg] at h
  exact h

lemma abs_one_sub_le_ecc (hμ : μ ≠ 0) (hr : r ≠ 0) :
    |1 - r * v ^ 2 * cos γ ^ 2 / μ| ≤ ecc μ r v γ := by
  rw [ecc, radicand_eq hμ hr, ← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (le_add_of_nonneg_right (sq_nonneg _))

lemma semiLatus_eq : semiLatus μ r v γ = r * (r * v ^ 2 * cos γ ^ 2 / μ) := by
  rw [semiLatus, angMom]
  ring

/-- **The current radius is at least the periapsis radius.** -/
theorem periapsis_le (hμ : 0 < μ) (hr : 0 < r) :
    semiLatus μ r v γ / (1 + ecc μ r v γ) ≤ r := by
  have he0 : 0 ≤ ecc μ r v γ := Real.sqrt_nonneg _
  have h := (abs_le.1 (abs_one_sub_le_ecc (v := v) (γ := γ) hμ.ne' hr.ne')).1
  rw [semiLatus_eq, div_le_iff₀ (by linarith)]
  exact mul_le_mul_of_nonneg_left (by linarith) hr.le

/-- **The current radius is at most the apoapsis radius** of a bound orbit. -/
theorem le_apoapsis (hμ : 0 < μ) (hr : 0 < r) (he : ecc μ r v γ < 1) :
    r ≤ semiLatus μ r v γ / (1 - ecc μ r v γ) := by
  have h := (abs_le.1 (abs_one_sub_le_ecc (v := v) (γ := γ) hμ.ne' hr.ne')).2
  rw [semiLatus_eq, le_div_iff₀ (by linarith)]
  exact mul_le_mul_of_nonneg_left (by linarith) hr.le

/-- **`r_p + r_a = 2a`** with `2a = -μ / E`. -/
theorem periapsis_add_apoapsis (hμ : 0 < μ) (hr : r ≠ 0) (hE : energy μ r v ≠ 0)
    (hH : angMom r v γ ≠ 0) :
    semiLatus μ r v γ / (1 + ecc μ r v γ) + semiLatus μ r v γ / (1 - ecc μ r v γ)
      = -μ / energy μ r v := by
  have hsq : ecc μ r v γ ^ 2 = 1 + 2 * energy μ r v * angMom r v γ ^ 2 / μ ^ 2 := by
    rw [ecc_sq hμ.ne' hr, radicand]
  have he0 : 0 ≤ ecc μ r v γ := Real.sqrt_nonneg _
  have h1 : 1 + ecc μ r v γ ≠ 0 := by linarith
  have hne : 2 * energy μ r v * angMom r v γ ^ 2 / μ ^ 2 ≠ 0 :=
    div_ne_zero (mul_ne_zero (mul_ne_zero two_ne_zero hE) (pow_ne_zero 2 hH))
      (pow_ne_zero 2 hμ.ne')
  have h2 : 1 - ecc μ r v γ ≠ 0 := by
    intro h
    have h' : ecc μ r v γ = 1 := by linarith
    rw [h', one_pow] at hsq
    exact hne (by linarith)
  have hm : μ * μ⁻¹ = 1 := mul_inv_cancel₀ hμ.ne'
  rw [div_add_div _ _ h1 h2, div_eq_div_iff (mul_ne_zero h1 h2) hE, semiLatus]
  linear_combination (-μ) * hsq + (-2 * energy μ r v * angMom r v γ ^ 2 * μ⁻¹) * hm

/-- `-μ / (2E)` is the vis-viva semi-major axis of `OrbitMeanMotion`. -/
theorem sma_eq (hμ : μ ≠ 0) (hE : energy μ r v ≠ 0) :
    -μ / (2 * energy μ r v) = StatsLab.Orbit.sma μ r v := by
  have hm : μ * μ⁻¹ = 1 := mul_inv_cancel₀ hμ
  have hlin : energy μ r v = -(μ / 2) * (2 / r - v ^ 2 / μ) := by
    rw [energy]
    linear_combination (-(v ^ 2 / 2)) * hm
  have h2 : 2 / r - v ^ 2 / μ ≠ 0 := by
    intro h
    apply hE
    rw [hlin, h, mul_zero]
  rw [StatsLab.Orbit.sma, inv_eq_one_div, div_eq_div_iff (mul_ne_zero two_ne_zero hE) h2,
    energy]
  linear_combination v ^ 2 * hm

/-- **Bound ⟺ elliptic:** `e < 1 ⟺ E < 0` when `H ≠ 0`. -/
theorem ecc_lt_one_iff (hμ : μ ≠ 0) (hH : angMom r v γ ≠ 0) :
    ecc μ r v γ < 1 ↔ energy μ r v < 0 := by
  have hH2 : 0 < angMom r v γ ^ 2 :=
    lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hH))
  have hμ2 : 0 < μ ^ 2 := lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hμ))
  have hq : 0 < 2 * angMom r v γ ^ 2 / μ ^ 2 := div_pos (mul_pos two_pos hH2) hμ2
  have hrad : radicand μ r v γ = 1 + energy μ r v * (2 * angMom r v γ ^ 2 / μ ^ 2) := by
    rw [radicand]
    ring
  rw [ecc, Real.sqrt_lt' one_pos, one_pow, hrad]
  constructor
  · intro h
    by_contra hE
    push Not at hE
    nlinarith [mul_nonneg hE hq.le]
  · intro h
    nlinarith [mul_neg_of_neg_of_pos h hq]

/-- **Escape condition** `E ≥ 0 ⟺ v² ≥ 2 μ / r`. -/
theorem escape_iff : 0 ≤ energy μ r v ↔ 2 * (μ / r) ≤ v ^ 2 := by
  rw [energy]
  constructor <;> intro h <;> linarith

end Planar

end StatsLab.TwoBody
