import StatsLabFormal.StationKeepingOrbit

/-!
# Fuel against accuracy at an unstable point

The cost is the mean correction plus `α` times the mean square of the deviation, for the scaled
process `dx = x dτ + dW + dU`. With the Dawson function `D` and an edge `b` below the one of the least
fuel, let `(1 + α b) D' b = α D b`.

* `cost_slope`: `w = K D - α x` with `K = (1 + α b) / D b` satisfies `w' / 2 + x w + α x² = ρ`,
  `ρ = (K - α) / 2`.
* `slope_mem`: `0 ≤ w ≤ 1` on `[0, b]`, with `w b = 1` and `w' b = 0`.
* `outside`: with slope one outside, the gain is at least `ρ`.
* `front`: hence no rule whose mean square is at most that of the band `b` uses less than the band,
  `1 / (2 D b)`.
-/

open Set

namespace StatsLab.StationKeepingPareto

open StatsLab.StationKeepingFloor StatsLab.StationKeepingOrbit

variable {α β b : ℝ}

/-- `D'`. -/
noncomputable def turnRate (x : ℝ) : ℝ := 1 - 2 * x * dawson x

/-- The factor `K`. -/
noncomputable def factor (α b : ℝ) : ℝ := (1 + α * b) / dawson b

/-- The slope of the cost function inside the band. -/
noncomputable def costSlope (α b x : ℝ) : ℝ := factor α b * dawson x - α * x

theorem dawson_pos {x : ℝ} (hx : 0 < x) : 0 < dawson x := mul_pos (Real.exp_pos _) (area_pos hx)

theorem hasDerivAt_costSlope (x : ℝ) :
    HasDerivAt (costSlope α b) (factor α b * turnRate x - α) x := by
  refine (((hasDerivAt_dawson x).const_mul (factor α b)).sub
    ((hasDerivAt_id x).const_mul α)).congr_deriv ?_
  rw [turnRate, mul_one]

theorem cost_slope (x : ℝ) : (factor α b * turnRate x - α) / 2 + x * costSlope α b x + α * x ^ 2 =
    (factor α b - α) / 2 := by
  rw [turnRate, costSlope]
  ring

theorem costSlope_edge (hb : 0 < b) : costSlope α b b = 1 := by
  rw [costSlope, factor, div_mul_cancel₀ _ (dawson_pos hb).ne']
  ring

theorem factor_turn (hb : 0 < b) (h : (1 + α * b) * turnRate b = α * dawson b) :
    factor α b * turnRate b = α := by
  have := (dawson_pos hb).ne'
  rw [factor, div_mul_eq_mul_div, h, mul_div_cancel_right₀ _ this]

/-- The slope rises from zero to one. -/
theorem slope_mem (hα : 0 ≤ α) (hb : 0 < b) (hbβ : b ≤ β) (hβ : 2 * β * dawson β = 1)
    (h : (1 + α * b) * turnRate b = α * dawson b) {x : ℝ} (hx : x ∈ Icc 0 b) :
    0 ≤ costSlope α b x ∧ costSlope α b x ≤ 1 := by
  have hβ0 : 0 < β := hb.trans_le hbβ
  have hK : 0 ≤ factor α b := div_nonneg (by positivity) (dawson_pos hb).le
  have hD : MonotoneOn dawson (Icc 0 β) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 β) continuous_dawson.continuousOn
      (fun y _ => (hasDerivAt_dawson y).differentiableAt.differentiableWithinAt) fun y hy => ?_
    rw [interior_Icc] at hy
    rw [(hasDerivAt_dawson y).deriv]
    have h1 := dawson_le hβ0 hβ hy.1.le
    have h2 := (dawson_pos hy.1).le
    have : 2 * y * dawson y ≤ 2 * β * dawson β :=
      mul_le_mul (by linarith [hy.2]) h1 h2 (by linarith)
    linarith
  have hm : MonotoneOn (costSlope α b) (Icc 0 b) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 b)
      (fun y _ => (hasDerivAt_costSlope y).continuousAt.continuousWithinAt)
      (fun y _ => (hasDerivAt_costSlope y).differentiableAt.differentiableWithinAt) fun y hy => ?_
    rw [interior_Icc] at hy
    rw [(hasDerivAt_costSlope y).deriv]
    have h1 : dawson y ≤ dawson b := hD ⟨hy.1.le, hy.2.le.trans hbβ⟩ ⟨hb.le, hbβ⟩ hy.2.le
    have h2 : 2 * y * dawson y ≤ 2 * b * dawson b :=
      mul_le_mul (by linarith [hy.2]) h1 (dawson_pos hy.1).le (by linarith)
    have h3 : turnRate b ≤ turnRate y := by rw [turnRate, turnRate]; linarith
    linarith [mul_le_mul_of_nonneg_left h3 hK, factor_turn hb h]
  constructor
  · have := hm ⟨le_rfl, hb.le⟩ hx hx.1
    simpa [costSlope, dawson, area] using this
  · rw [← costSlope_edge (α := α) hb]
    exact hm hx ⟨hb.le, le_rfl⟩ hx.2

/-- Outside, where the slope is one, the gain is larger. -/
theorem outside (hα : 0 ≤ α) (hb : 0 < b) (h : (1 + α * b) * turnRate b = α * dawson b) {x : ℝ}
    (hx : b ≤ x) : (factor α b - α) / 2 ≤ x + α * x ^ 2 := by
  have h1 := cost_slope (α := α) (b := b) b
  rw [factor_turn hb h, costSlope_edge hb] at h1
  have h2 : b ^ 2 ≤ x ^ 2 := pow_le_pow_left₀ hb.le hx 2
  nlinarith [mul_le_mul_of_nonneg_left h2 hα]

/-- Fuel of the band and its mean square, `b / (2 D b) - 1 / 2`. -/
theorem band_cost (hb : 0 < b) :
    band b + α * (b * band b - 1 / 2) = (factor α b - α) / 2 := by
  have := (dawson_pos hb).ne'
  rw [band, factor]
  field_simp
  ring

/-- If fuel plus `α` times the mean square is at least `ρ` for a rule with fuel `f` and mean square
`q` no larger than that of the band, the rule needs at least the fuel of the band. -/
theorem front (hα : 0 ≤ α) (hb : 0 < b) {f q : ℝ} (hr : (factor α b - α) / 2 ≤ f + α * q)
    (hq : q ≤ b * band b - 1 / 2) : band b ≤ f := by
  have := mul_le_mul_of_nonneg_left hq hα
  linarith [band_cost (α := α) hb]

end StatsLab.StationKeepingPareto
