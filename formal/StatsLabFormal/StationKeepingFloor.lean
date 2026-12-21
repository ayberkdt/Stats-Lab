import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic

/-!
# The least fuel that holds an unstable point

The unstable part `z` of a deviation obeys `dz = λ z dt + s dW + dU`, where `W` is a Wiener process
(the errors of navigation and the disturbances) and `U` the corrections. The file uses
`x = z √λ / s`, for which the generator is `w ↦ w' / 2 + x w` on derivatives `w` of a cost function.

* `dawson` and `hasDerivAt_dawson`: the Dawson function `D x = exp (-x²) ∫₀ˣ exp (u²) du`.
* `exists_edge`: some `β` in `(0, 1]` satisfies `2 β D β = 1`.
* `dawson_le`: `D` is largest at `β`, and only there (`dawson_lt`).
* `slope_abs_le`, `slope_generator`: the slope `w` that is `2 β D` in `[-β, β]` and `±1` outside lies
  in `[-1, 1]`, and `w' / 2 + x w` equals `β` inside and is at least `β` outside.
* `rate_ge`: so a stationary rate of correction that satisfies the balance of the cost function is at
  least `β`.
* `band_ge`, `band_eq`: reflection at `±b` costs `1 / (2 D b) ≥ β`, with equality only for `b = β`.
* `error_fixed`, `measured_fixed`: the error of the best filter.
* `velocity_of_mode`: in a mode with growth rate `λ` the velocity is `λ` times the position.

That the balance in `rate_ge` follows from Itô's formula, and that `1 / (2 D b)` is the cost of
reflection, are not proved here.
-/

open Set MeasureTheory intervalIntegral

namespace StatsLab.StationKeepingFloor

/-- `∫₀ˣ exp (u²) du`. -/
noncomputable def area (x : ℝ) : ℝ := ∫ u in (0 : ℝ)..x, Real.exp (u ^ 2)

/-- The Dawson function. -/
noncomputable def dawson (x : ℝ) : ℝ := Real.exp (-x ^ 2) * area x

theorem hasDerivAt_area (x : ℝ) : HasDerivAt area (Real.exp (x ^ 2)) x := by
  have hc : Continuous fun u : ℝ => Real.exp (u ^ 2) := by fun_prop
  exact integral_hasDerivAt_right (hc.intervalIntegrable _ _)
    (hc.stronglyMeasurableAtFilter _ _) hc.continuousAt

theorem area_neg (x : ℝ) : area (-x) = -area x := by
  have h := intervalIntegral.integral_comp_neg (a := 0) (b := x) fun u : ℝ => Real.exp (u ^ 2)
  simp only [neg_sq, neg_zero] at h
  rw [area, area, h, ← integral_symm]

theorem dawson_neg (x : ℝ) : dawson (-x) = -dawson x := by simp [dawson, area_neg]

theorem area_pos {x : ℝ} (hx : 0 < x) : 0 < area x :=
  intervalIntegral_pos_of_pos (Continuous.intervalIntegrable (by fun_prop) _ _)
    (fun _ => Real.exp_pos _) hx

theorem hasDerivAt_dawson (x : ℝ) : HasDerivAt dawson (1 - 2 * x * dawson x) x := by
  have he : HasDerivAt (fun x : ℝ => Real.exp (-x ^ 2)) (Real.exp (-x ^ 2) * -(2 * x)) x := by
    simpa using ((hasDerivAt_pow 2 x).neg).exp
  have h1 : Real.exp (-x ^ 2) * Real.exp (x ^ 2) = 1 := by rw [← Real.exp_add]; simp
  refine (he.mul (hasDerivAt_area x)).congr_deriv ?_
  rw [h1, dawson]
  ring

/-- `exp (x²) D' x`, whose derivative is `-2 ∫₀ˣ exp (u²) du`. -/
noncomputable def turn (x : ℝ) : ℝ := Real.exp (x ^ 2) - 2 * x * area x

theorem turn_eq (x : ℝ) : turn x = Real.exp (x ^ 2) * (1 - 2 * x * dawson x) := by
  have h1 : Real.exp (x ^ 2) * Real.exp (-x ^ 2) = 1 := by rw [← Real.exp_add]; simp
  rw [turn, dawson]
  linear_combination (2 * x * area x) * h1

theorem hasDerivAt_turn (x : ℝ) : HasDerivAt turn (-(2 * area x)) x := by
  have he : HasDerivAt (fun x : ℝ => Real.exp (x ^ 2)) (Real.exp (x ^ 2) * (2 * x)) x := by
    simpa using (hasDerivAt_pow 2 x).exp
  refine (he.sub (((hasDerivAt_id x).const_mul 2).mul (hasDerivAt_area x))).congr_deriv ?_
  simp only [id]
  ring

theorem turn_strictAnti : StrictAntiOn turn (Ici 0) := by
  refine strictAntiOn_of_deriv_neg (convex_Ici 0)
    (fun x _ => (hasDerivAt_turn x).continuousAt.continuousWithinAt) fun x hx => ?_
  rw [interior_Ici] at hx
  rw [(hasDerivAt_turn x).deriv]
  linarith [area_pos hx]

/-- The edge of the best band exists. -/
theorem exists_edge : ∃ β : ℝ, 0 < β ∧ β ≤ 1 ∧ 2 * β * dawson β = 1 := by
  have h1 : turn 1 ≤ 0 := by
    have hl : (43 / 30 : ℝ) ≤ area 1 := by
      have hp : ∫ u in (0 : ℝ)..1, (1 + u ^ 2 + u ^ 4 / 2) = 43 / 30 := by
        have e : ∀ x : ℝ, HasDerivAt (fun u : ℝ => u + u ^ 3 / 3 + u ^ 5 / 10)
            (1 + x ^ 2 + x ^ 4 / 2) x := fun x => by
          have := ((hasDerivAt_id x).add ((hasDerivAt_pow 3 x).div_const 3)).add
            ((hasDerivAt_pow 5 x).div_const 10)
          refine this.congr_deriv ?_
          push_cast
          ring
        rw [integral_eq_sub_of_hasDerivAt (fun x _ => e x)
          (Continuous.intervalIntegrable (by fun_prop) _ _)]
        norm_num
      rw [← hp]
      refine integral_mono_on zero_le_one (Continuous.intervalIntegrable (by fun_prop) _ _)
        (Continuous.intervalIntegrable (by fun_prop) _ _) fun u _ => ?_
      have := Real.quadratic_le_exp_of_nonneg (sq_nonneg u)
      nlinarith
    have := Real.exp_one_lt_d9
    simp only [turn, one_pow, mul_one]
    linarith
  have h0 : turn 0 = 1 := by simp [turn]
  have hc : ContinuousOn turn (Icc 0 1) := fun x _ =>
    (hasDerivAt_turn x).continuousAt.continuousWithinAt
  obtain ⟨β, hβ, hz⟩ := intermediate_value_Icc' zero_le_one hc ⟨h1, by rw [h0]; exact zero_le_one⟩
  have hpos : 0 < β := lt_of_le_of_ne hβ.1 fun h => by rw [← h, h0] at hz; exact one_ne_zero hz
  refine ⟨β, hpos, hβ.2, ?_⟩
  rw [turn_eq] at hz
  have := (mul_eq_zero.1 hz).resolve_left (Real.exp_pos _).ne'
  linarith

theorem turn_edge {β : ℝ} (h : 2 * β * dawson β = 1) : turn β = 0 := by rw [turn_eq, h]; ring

/-- `D` is smaller everywhere else. -/
theorem dawson_lt {β x : ℝ} (hβ : 0 < β) (h : 2 * β * dawson β = 1) (hx : 0 ≤ x) (hne : x ≠ β) :
    dawson x < dawson β := by
  have hd : ∀ y, deriv dawson y = Real.exp (-y ^ 2) * turn y := fun y => by
    have h1 : Real.exp (-y ^ 2) * Real.exp (y ^ 2) = 1 := by rw [← Real.exp_add]; simp
    rw [(hasDerivAt_dawson y).deriv, turn_eq, ← mul_assoc, h1, one_mul]
  have hc : Continuous dawson := continuous_iff_continuousAt.2 fun y =>
    (hasDerivAt_dawson y).continuousAt
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · refine strictMonoOn_of_deriv_pos (convex_Icc 0 β) hc.continuousOn (fun y hy => ?_)
      ⟨hx, hlt.le⟩ ⟨hβ.le, le_rfl⟩ hlt
    rw [interior_Icc] at hy
    rw [hd]
    refine mul_pos (Real.exp_pos _) ?_
    rw [← turn_edge h]
    exact turn_strictAnti hy.1.le hβ.le hy.2
  · refine strictAntiOn_of_deriv_neg (convex_Ici β) hc.continuousOn (fun y hy => ?_)
      self_mem_Ici hgt.le hgt
    rw [interior_Ici] at hy
    rw [hd]
    refine mul_neg_of_pos_of_neg (Real.exp_pos _) ?_
    rw [← turn_edge h]
    exact turn_strictAnti hβ.le (hβ.trans hy).le hy

theorem dawson_le {β x : ℝ} (hβ : 0 < β) (h : 2 * β * dawson β = 1) (hx : 0 ≤ x) :
    dawson x ≤ dawson β := by
  rcases eq_or_ne x β with rfl | hne
  exacts [le_rfl, (dawson_lt hβ h hx hne).le]

/-- Slope of the cost function. -/
noncomputable def slope (β x : ℝ) : ℝ :=
  if |x| ≤ β then 2 * β * dawson x else if 0 ≤ x then 1 else -1

theorem slope_abs_le {β : ℝ} (hβ : 0 < β) (h : 2 * β * dawson β = 1) (x : ℝ) : |slope β x| ≤ 1 := by
  unfold slope
  split_ifs
  · have key : ∀ y, 0 ≤ y → |2 * β * dawson y| ≤ 1 := fun y hy => by
      have h0 : 0 ≤ dawson y := mul_nonneg (Real.exp_pos _).le (by
        rcases hy.eq_or_lt with rfl | hy
        exacts [by simp [area], (area_pos hy).le])
      rw [abs_of_nonneg (by positivity), ← h]
      exact mul_le_mul_of_nonneg_left (dawson_le hβ h hy) (by positivity)
    rcases le_total 0 x with hx | hx
    · exact key x hx
    · have := key (-x) (neg_nonneg.2 hx)
      rwa [dawson_neg, mul_neg, abs_neg] at this
  · simp
  · simp

/-- Inside the band the generator gives `β`; outside, where the slope is constant, at least `β`. -/
theorem slope_generator {β : ℝ} (hβ : 0 < β) (x : ℝ) :
    (|x| < β → ∃ w', HasDerivAt (slope β) w' x ∧ w' / 2 + x * slope β x = β) ∧
    (β < |x| → HasDerivAt (slope β) 0 x ∧ β < 0 / 2 + x * slope β x) := by
  constructor
  · intro hx
    refine ⟨2 * β * (1 - 2 * x * dawson x), ?_, ?_⟩
    · refine ((hasDerivAt_dawson x).const_mul (2 * β)).congr_of_eventuallyEq ?_
      filter_upwards [(isOpen_lt continuous_abs continuous_const).mem_nhds hx] with y hy
      rw [slope, if_pos (le_of_lt hy)]
    · rw [slope, if_pos hx.le]
      ring
  · intro hx
    have ho : ∀ᶠ y in nhds x, β < |y| := (isOpen_lt continuous_const continuous_abs).mem_nhds hx
    rcases lt_or_ge x 0 with hn | hp
    · rw [abs_of_neg hn] at hx
      refine ⟨(hasDerivAt_const x (-1 : ℝ)).congr_of_eventuallyEq ?_, ?_⟩
      · filter_upwards [ho, eventually_lt_nhds hn] with y hy hy0
        rw [slope, if_neg (not_le.2 hy), if_neg (not_le.2 hy0)]
      · rw [slope, if_neg (not_le.2 (by rwa [abs_of_neg hn])), if_neg (not_le.2 hn)]
        linarith
    · rw [abs_of_nonneg hp] at hx
      refine ⟨(hasDerivAt_const x (1 : ℝ)).congr_of_eventuallyEq ?_, ?_⟩
      · filter_upwards [ho, eventually_gt_nhds (hβ.trans hx)] with y hy hy0
        rw [slope, if_neg (not_le.2 hy), if_pos hy0.le]
      · rw [slope, if_neg (not_le.2 (by rwa [abs_of_nonneg hp])), if_pos hp]
        linarith

/-- If the mean of a gain that is at least `β` everywhere is paid by corrections, whose rate is `r`,
then `β ≤ r`. The hypothesis `hr` is the stationary form of Itô's formula together with
`slope_abs_le`. -/
theorem rate_ge {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {β r : ℝ}
    {gain : Ω → ℝ} (hi : Integrable gain μ) (hg : ∀ᵐ ω ∂μ, β ≤ gain ω) (hr : ∫ ω, gain ω ∂μ ≤ r) :
    β ≤ r := by
  have := integral_mono_ae (integrable_const β) hi hg
  simp only [MeasureTheory.integral_const, probReal_univ, one_smul] at this
  exact this.trans hr

/-- Cost of reflection at `±b`. -/
noncomputable def band (b : ℝ) : ℝ := 1 / (2 * dawson b)

theorem band_eq {β : ℝ} (h : 2 * β * dawson β = 1) : band β = β := by
  have hd : dawson β ≠ 0 := fun h0 => by simp [h0] at h
  rw [band]
  field_simp
  linarith

theorem band_ge {β b : ℝ} (hβ : 0 < β) (h : 2 * β * dawson β = 1) (hb : 0 < b) (hne : b ≠ β) :
    β < band b := by
  have hd : 0 < dawson b := mul_pos (Real.exp_pos _) (area_pos hb)
  rw [← band_eq h, band, band]
  exact one_div_lt_one_div_of_lt (by positivity) (by linarith [dawson_lt hβ h hb.le hne])

/-- Steady error of the best filter for a growth rate `l`, a disturbance `q` and information `J` per
unit time: `P` is the only positive solution of `2 l P + q = J P²`. Without a disturbance it is
`2 l / J`. -/
theorem error_fixed {l q J P : ℝ} (hl : 0 < l) (hq : 0 ≤ q) (hJ : 0 < J) (hP : 0 < P) :
    2 * l * P + q = J * P ^ 2 ↔ P = (l + √(l ^ 2 + q * J)) / J := by
  have hs : √(l ^ 2 + q * J) ^ 2 = l ^ 2 + q * J := Real.sq_sqrt (by positivity)
  have hs0 := Real.sqrt_nonneg (l ^ 2 + q * J)
  constructor
  · intro h
    rw [eq_div_iff hJ.ne']
    have hf : (P * J - l - √(l ^ 2 + q * J)) * (P * J - l + √(l ^ 2 + q * J)) = 0 := by
      linear_combination -hs - J * h
    rcases mul_eq_zero.1 hf with h1 | h1
    · linarith
    · exfalso
      have h2 : J * P ≤ l := by linarith
      nlinarith [mul_pos hl hP, mul_le_mul_of_nonneg_right h2 hP.le]
  · rintro rfl
    field_simp
    linear_combination -hs

/-- Measurements of variance `R` after each growth by the factor `a > 1`: the error after a
measurement settles at `(1 - 1 / a²) R`. -/
theorem measured_fixed {a R P : ℝ} (ha : 1 < a) (hR : 0 < R) (hP : 0 < P) :
    1 / P = 1 / (a ^ 2 * P) + 1 / R ↔ P = (1 - 1 / a ^ 2) * R := by
  have ha0 : 0 < a := by linarith
  field_simp
  constructor <;> intro h <;> linarith

/-- A solution `exp (l t) (x, v)` of `x' = v` has `v = l x`, whatever the forces are. So a velocity
measurement with error `σ` tells as much about it as a position measurement with error `σ / l`. -/
theorem velocity_of_mode {n : Type*} [Fintype n] [DecidableEq n] {H G : Matrix n n ℝ} {l : ℝ}
    {x v : n → ℝ} (h : (Matrix.fromBlocks 0 1 H G).mulVec (Sum.elim x v) = l • Sum.elim x v) :
    v = l • x := by
  funext i
  have := congrFun h (Sum.inl i)
  simpa [Matrix.fromBlocks_mulVec] using this

end StatsLab.StationKeepingFloor
