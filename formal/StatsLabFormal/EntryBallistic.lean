/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Allen–Eggers ballistic entry: the velocity law, the peak deceleration and its
independence of the ballistic coefficient.
-/
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# Ballistic entry (Allen–Eggers)

Straight-line entry at flight-path angle `γ` (`s = sin γ > 0`), gravity and lift
neglected, exponential atmosphere `density ρ₀ H h = ρ₀ exp(-h / H)`, ballistic coefficient
`β = m / (C_D A)`, entry speed `V_E`. The equations `m dv/dt = -½ ρ v² C_D A` and
`dh/dt = -v s` give `dv/dh = ρ v / (2 β s)`.

* `hasDerivAt_velocity`: `velocity = V_E exp(-ρ(h) H / (2 β s))` solves that equation.
* `decel_eq`: the deceleration `ρ v² / (2 β)` equals `V_E² s / (2 H) · x e^{-x}` with
  `x = ρ(h) H / (β s)`.
* `decel_le`: at every altitude the deceleration is at most `V_E² s / (2 e H)`.
* `decel_peak`, `velocity_peak`: the bound is attained at `peakAltitude`, where the speed
  is `V_E e^{-1/2}`; `decel_eq_peak_iff`: only there.
* `peakAltitude_sub`: changing `β₁` to `β₂` moves the peak by `H log(β₁ / β₂)`.
* `heatFlux_le`, `heatFlux_peak`: the Sutton–Graves heat flux `k √(ρ / R_n) v³` is at most
  `k V_E³ e^{-1/2} √(β s / (3 H R_n))`, attained `H log 3` above the deceleration peak.

For uncertainty quantification: the peak deceleration and the speed at the peak do not
depend on `β`, so an uncertain drag coefficient or mass leaves the peak load unchanged and
only shifts its altitude, by `H log(β₁ / β₂)` (about `H · δβ / β` for small changes). The
peak heat flux, by contrast, scales as `√β`: a relative error `δβ / β` gives about half that
relative error in the peak heat flux. The
peak lies above ground only if `ρ₀ H ≥ β s`; the formulas hold for every real altitude.
-/

open Real

namespace StatsLab.Entry

/-- Exponential atmosphere. -/
noncomputable def density (ρ₀ H h : ℝ) : ℝ := ρ₀ * exp (-h / H)

/-- Allen–Eggers velocity as a function of altitude. -/
noncomputable def velocity (VE ρ₀ H β s h : ℝ) : ℝ :=
  VE * exp (-(density ρ₀ H h * H) / (2 * β * s))

/-- Drag deceleration `ρ v² / (2 β)`. -/
noncomputable def decel (VE ρ₀ H β s h : ℝ) : ℝ :=
  density ρ₀ H h * velocity VE ρ₀ H β s h ^ 2 / (2 * β)

/-- Altitude of the peak deceleration. -/
noncomputable def peakAltitude (ρ₀ H β s : ℝ) : ℝ := H * log (ρ₀ * H / (β * s))

theorem mul_exp_neg_le (x : ℝ) : x * exp (-x) ≤ exp (-1) := by
  have h := Real.add_one_le_exp (x - 1)
  rw [sub_add_cancel] at h
  calc x * exp (-x) ≤ exp (x - 1) * exp (-x) := mul_le_mul_of_nonneg_right h (exp_pos _).le
    _ = exp (-1) := by rw [← Real.exp_add]; congr 1; ring

theorem mul_exp_neg_eq_iff (x : ℝ) : x * exp (-x) = exp (-1) ↔ x = 1 := by
  constructor
  · intro h
    by_contra hx
    have h1 := Real.add_one_lt_exp (sub_ne_zero.mpr hx)
    rw [sub_add_cancel] at h1
    have h2 := mul_lt_mul_of_pos_right h1 (exp_pos (-x))
    rw [← Real.exp_add] at h2
    have : x - 1 + -x = -1 := by ring
    rw [this] at h2
    linarith
  · rintro rfl
    rw [one_mul]

variable {VE ρ₀ H β s : ℝ}

/-- The velocity law solves `dv/dh = ρ v / (2 β s)`. -/
theorem hasDerivAt_velocity (hH : H ≠ 0) (h : ℝ) :
    HasDerivAt (velocity VE ρ₀ H β s)
      (density ρ₀ H h * velocity VE ρ₀ H β s h / (2 * β * s)) h := by
  have hd1 : HasDerivAt (fun h => -h / H) (-1 / H) h :=
    ((hasDerivAt_id h).neg).div_const H
  have hd2 := (hd1.exp).const_mul ρ₀
  have hd3 := ((hd2.mul_const H).neg.div_const (2 * β * s)).exp.const_mul VE
  unfold velocity density
  refine hd3.congr_deriv ?_
  have e : -(ρ₀ * (exp (-h / H) * (-1 / H)) * H) = ρ₀ * exp (-h / H) := by
    field_simp
  simp only [Pi.neg_apply]
  rw [e]
  ring

theorem decel_eq (hH : 0 < H) (hβ : 0 < β) (hs : 0 < s) (h : ℝ) :
    decel VE ρ₀ H β s h =
      VE ^ 2 * s / (2 * H) *
        (density ρ₀ H h * H / (β * s) * exp (-(density ρ₀ H h * H / (β * s)))) := by
  have hβs : β * s ≠ 0 := by positivity
  unfold decel velocity
  have hexp : exp (-(density ρ₀ H h * H) / (2 * β * s)) ^ 2
      = exp (-(density ρ₀ H h * H / (β * s))) := by
    rw [← Real.exp_nat_mul]; congr 1; push_cast; field_simp
  rw [mul_pow, hexp]
  generalize density ρ₀ H h = d
  generalize exp (-(d * H / (β * s))) = E
  field_simp

private theorem decel_coeff {VE s H : ℝ} (hH : 0 < H) :
    VE ^ 2 * s / (2 * exp 1 * H) = VE ^ 2 * s / (2 * H) * exp (-1) := by
  rw [Real.exp_neg]
  field_simp

/-- **Peak deceleration bound**, independent of `β`. -/
theorem decel_le (hH : 0 < H) (hβ : 0 < β) (hs : 0 < s) (h : ℝ) :
    decel VE ρ₀ H β s h ≤ VE ^ 2 * s / (2 * exp 1 * H) := by
  rw [decel_eq hH hβ hs, decel_coeff hH]
  exact mul_le_mul_of_nonneg_left (mul_exp_neg_le _) (by positivity)

private theorem peak_density {ρ₀ H β s : ℝ} (hH : 0 < H) (hβ : 0 < β) (hs : 0 < s)
    (hρ₀ : 0 < ρ₀) : density ρ₀ H (peakAltitude ρ₀ H β s) = β * s / H := by
  have hQ : 0 < ρ₀ * H / (β * s) := by positivity
  unfold density peakAltitude
  have : -(H * log (ρ₀ * H / (β * s))) / H = -log (ρ₀ * H / (β * s)) := by
    field_simp
  rw [this, Real.exp_neg, Real.exp_log hQ]
  field_simp

private theorem peak_x {ρ₀ H β s : ℝ} (hH : 0 < H) (hβ : 0 < β) (hs : 0 < s)
    (hρ₀ : 0 < ρ₀) : density ρ₀ H (peakAltitude ρ₀ H β s) * H / (β * s) = 1 := by
  rw [peak_density hH hβ hs hρ₀]
  field_simp

theorem decel_peak (hH : 0 < H) (hβ : 0 < β) (hs : 0 < s) (hρ₀ : 0 < ρ₀) :
    decel VE ρ₀ H β s (peakAltitude ρ₀ H β s) = VE ^ 2 * s / (2 * exp 1 * H) := by
  rw [decel_eq hH hβ hs, peak_x hH hβ hs hρ₀, decel_coeff hH, one_mul]

theorem velocity_peak (hH : 0 < H) (hβ : 0 < β) (hs : 0 < s) (hρ₀ : 0 < ρ₀) :
    velocity VE ρ₀ H β s (peakAltitude ρ₀ H β s) = VE * exp (-1 / 2) := by
  unfold velocity
  rw [peak_density hH hβ hs hρ₀]
  have : -(β * s / H * H) / (2 * β * s) = -1 / 2 := by field_simp
  rw [this]

/-- The peak is attained only at `peakAltitude`. -/
theorem decel_eq_peak_iff (hH : 0 < H) (hβ : 0 < β) (hs : 0 < s) (hρ₀ : 0 < ρ₀)
    (hVE : VE ≠ 0) (h : ℝ) :
    decel VE ρ₀ H β s h = VE ^ 2 * s / (2 * exp 1 * H) ↔ h = peakAltitude ρ₀ H β s := by
  constructor
  · intro heq
    rw [decel_eq hH hβ hs, decel_coeff hH] at heq
    have hc : VE ^ 2 * s / (2 * H) ≠ 0 := by positivity
    have hx := mul_left_cancel₀ hc heq
    have hx1 := (mul_exp_neg_eq_iff _).mp hx
    have hexp : exp (-h / H) * (ρ₀ * H / (β * s)) = 1 := by
      rw [← hx1]; unfold density; ring
    have hQ : 0 < ρ₀ * H / (β * s) := by positivity
    have hexp' : exp (-h / H) = (ρ₀ * H / (β * s))⁻¹ := eq_inv_of_mul_eq_one_left hexp
    have hl := congrArg Real.log hexp'
    rw [Real.log_exp, Real.log_inv, neg_div] at hl
    have hh : h / H = log (ρ₀ * H / (β * s)) := neg_inj.mp hl
    unfold peakAltitude
    rw [← hh]
    field_simp
  · rintro rfl
    exact decel_peak hH hβ hs hρ₀

/-- **Peak altitude shift** under a change of ballistic coefficient. -/
theorem peakAltitude_sub (hH : 0 < H) (hs : 0 < s) (hρ₀ : 0 < ρ₀) {β₁ β₂ : ℝ}
    (hβ₁ : 0 < β₁) (hβ₂ : 0 < β₂) :
    peakAltitude ρ₀ H β₂ s - peakAltitude ρ₀ H β₁ s = H * log (β₁ / β₂) := by
  have l : ∀ b : ℝ, 0 < b → log (ρ₀ * H / (b * s)) = log (ρ₀ * H) - (log b + log s) := by
    intro b hb
    rw [Real.log_div (by positivity) (by positivity), Real.log_mul hb.ne' hs.ne']
  unfold peakAltitude
  rw [l _ hβ₂, l _ hβ₁, Real.log_div hβ₁.ne' hβ₂.ne']
  ring

/-- Sutton–Graves stagnation-point heat flux `k √(ρ / R_n) v³`. -/
noncomputable def heatFlux (k Rn VE ρ₀ H β s h : ℝ) : ℝ :=
  k * sqrt (density ρ₀ H h / Rn) * velocity VE ρ₀ H β s h ^ 3

theorem sqrt_mul_exp_le {x : ℝ} (hx : 0 ≤ x) :
    sqrt x * exp (-(3 / 2) * x) ≤ sqrt (1 / 3) * exp (-1 / 2) := by
  have h1 : 0 ≤ sqrt x * exp (-(3 / 2) * x) := by positivity
  have h2 : 0 ≤ sqrt (1 / 3) * exp (-1 / 2) := by positivity
  rw [mul_self_le_mul_self_iff h1 h2]
  have e1 : exp (-(3 / 2) * x) * exp (-(3 / 2) * x) = exp (-(3 * x)) := by
    rw [← Real.exp_add]; congr 1; ring
  have e2 : exp (-1 / 2) * exp (-1 / 2) = exp (-1) := by
    rw [← Real.exp_add]; congr 1; ring
  have e3 : sqrt x * exp (-(3 / 2) * x) * (sqrt x * exp (-(3 / 2) * x))
      = x * exp (-(3 * x)) := by
    calc _ = (sqrt x * sqrt x) * (exp (-(3 / 2) * x) * exp (-(3 / 2) * x)) := by ring
      _ = _ := by rw [Real.mul_self_sqrt hx, e1]
  have e4 : sqrt (1 / 3) * exp (-1 / 2) * (sqrt (1 / 3) * exp (-1 / 2))
      = 1 / 3 * exp (-1) := by
    calc _ = (sqrt (1 / 3) * sqrt (1 / 3)) * (exp (-1 / 2) * exp (-1 / 2)) := by ring
      _ = _ := by rw [Real.mul_self_sqrt (by norm_num), e2]
  rw [e3, e4]
  have := mul_exp_neg_le (3 * x)
  linarith

private theorem heatFlux_eq {k Rn VE ρ₀ H β s : ℝ} (hRn : 0 < Rn) (hH : 0 < H)
    (hβ : 0 < β) (hs : 0 < s) (hρ₀ : 0 ≤ ρ₀) (h : ℝ) :
    heatFlux k Rn VE ρ₀ H β s h = k * VE ^ 3 * sqrt (β * s / (H * Rn)) *
      (sqrt (density ρ₀ H h * H / (β * s)) *
        exp (-(3 / 2) * (density ρ₀ H h * H / (β * s)))) := by
  have hd : 0 ≤ density ρ₀ H h := by unfold density; positivity
  unfold heatFlux velocity
  generalize density ρ₀ H h = d at hd ⊢
  have hx : 0 ≤ d * H / (β * s) := by positivity
  have hq : d / Rn = (d * H / (β * s)) * (β * s / (H * Rn)) := by field_simp
  rw [hq, Real.sqrt_mul hx]
  have hv : (VE * exp (-(d * H) / (2 * β * s))) ^ 3
      = VE ^ 3 * exp (-(3 / 2) * (d * H / (β * s))) := by
    rw [mul_pow, ← Real.exp_nat_mul]
    congr 2
    push_cast
    field_simp
  rw [hv]
  ring

private theorem sqrt_third {H β s Rn : ℝ} (hH : 0 < H) (hβ : 0 < β) (hs : 0 < s)
    (hRn : 0 < Rn) :
    sqrt (β * s / (3 * H * Rn)) = sqrt (1 / 3) * sqrt (β * s / (H * Rn)) := by
  rw [← Real.sqrt_mul (by norm_num)]
  congr 1
  field_simp

/-- **Peak heat flux bound.** Unlike the deceleration it grows as `√β`. -/
theorem heatFlux_le {k Rn : ℝ} (hk : 0 ≤ k) (hRn : 0 < Rn) (hVE : 0 ≤ VE) (hH : 0 < H)
    (hβ : 0 < β) (hs : 0 < s) (hρ₀ : 0 ≤ ρ₀) (h : ℝ) :
    heatFlux k Rn VE ρ₀ H β s h ≤ k * VE ^ 3 * exp (-1 / 2) * sqrt (β * s / (3 * H * Rn)) := by
  have hd : 0 ≤ density ρ₀ H h := by unfold density; positivity
  have hx : 0 ≤ density ρ₀ H h * H / (β * s) := by positivity
  rw [heatFlux_eq hRn hH hβ hs hρ₀ h, sqrt_third hH hβ hs hRn]
  have hle := sqrt_mul_exp_le hx
  have hS : 0 ≤ sqrt (β * s / (H * Rn)) := Real.sqrt_nonneg _
  calc k * VE ^ 3 * sqrt (β * s / (H * Rn))
        * (sqrt (density ρ₀ H h * H / (β * s)) * exp (-(3 / 2) * (density ρ₀ H h * H / (β * s))))
      ≤ k * VE ^ 3 * sqrt (β * s / (H * Rn)) * (sqrt (1 / 3) * exp (-1 / 2)) :=
        mul_le_mul_of_nonneg_left hle (by positivity)
    _ = _ := by ring

/-- The heat-flux peak lies `H log 3` above the deceleration peak. -/
theorem heatFlux_peak {k Rn : ℝ} (hRn : 0 < Rn) (hH : 0 < H) (hβ : 0 < β) (hs : 0 < s)
    (hρ₀ : 0 < ρ₀) :
    heatFlux k Rn VE ρ₀ H β s (peakAltitude ρ₀ H β s + H * log 3) =
      k * VE ^ 3 * exp (-1 / 2) * sqrt (β * s / (3 * H * Rn)) := by
  have hQ : 0 < ρ₀ * H / (β * s) := by positivity
  have hd : density ρ₀ H (peakAltitude ρ₀ H β s + H * log 3) = β * s / (3 * H) := by
    unfold density peakAltitude
    have : -(H * log (ρ₀ * H / (β * s)) + H * log 3) / H
        = -log (ρ₀ * H / (β * s)) - log 3 := by field_simp; ring
    rw [this, Real.exp_sub, Real.exp_neg, Real.exp_log hQ, Real.exp_log (by norm_num)]
    field_simp
  have hx : density ρ₀ H (peakAltitude ρ₀ H β s + H * log 3) * H / (β * s) = 1 / 3 := by
    rw [hd]; field_simp
  rw [heatFlux_eq (k := k) (VE := VE) hRn hH hβ hs hρ₀.le, hx, sqrt_third hH hβ hs hRn]
  have : -(3 / 2) * (1 / 3 : ℝ) = -1 / 2 := by norm_num
  rw [this]
  ring

end StatsLab.Entry
