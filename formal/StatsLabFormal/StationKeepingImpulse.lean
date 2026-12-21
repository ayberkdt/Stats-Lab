import StatsLabFormal.StationKeepingFloor

/-!
# Corrections with a smallest size or a fixed cost

A rule that waits until the scaled deviation reaches `B` and corrects to `a` uses the
trial slope `2 J D`, where `D` is the Dawson function and `D a = D B`. Two inequalities
make this rule the best one [EQ-AERO-SKIMP-001]:

* `window_least`: with a smallest impulse `m`, no correction of at least this size gains
  more than it costs, wherever it begins;
* `fixed_least`: the same with a fixed cost and any size.

`share` bounds the fuel of a correction with a part that leaves the growing mode alone.
-/

namespace StatsLab.StationKeepingImpulse

open Real Set MeasureTheory intervalIntegral StatsLab.StationKeepingFloor

variable {β : ℝ}

theorem continuous_dawson : Continuous dawson :=
  continuous_iff_continuousAt.2 fun x => (hasDerivAt_dawson x).continuousAt

/-- The Dawson function rises up to its largest value. -/
theorem dawson_mono (hβ : 0 < β) (h : 2 * β * dawson β = 1) :
    MonotoneOn dawson (Icc (-β) β) := by
  have key : ∀ x ∈ Icc 0 β, 0 ≤ 1 - 2 * x * dawson x := by
    intro x hx
    have h1 := dawson_le hβ h hx.1
    have h2 := mul_le_mul_of_nonneg_left h1 (by linarith [hx.1] : (0 : ℝ) ≤ 2 * x)
    have h3 : 0 < dawson β := mul_pos (exp_pos _) (area_pos hβ)
    have h4 := mul_le_mul_of_nonneg_right hx.2 h3.le
    linarith
  apply monotoneOn_of_deriv_nonneg (convex_Icc _ _) continuous_dawson.continuousOn
  · intro x _
    exact (hasDerivAt_dawson x).differentiableAt.differentiableWithinAt
  · intro x hx
    rw [interior_Icc] at hx
    rw [(hasDerivAt_dawson x).deriv]
    rcases le_total 0 x with h0 | h0
    · exact key x ⟨h0, hx.2.le⟩
    · have := key (-x) ⟨by linarith, by linarith [hx.1]⟩
      rw [dawson_neg] at this
      linarith

/-- Beyond its largest value the Dawson function falls. -/
theorem dawson_anti (hβ : 0 < β) (h : 2 * β * dawson β = 1) :
    AntitoneOn dawson (Ici β) := by
  apply antitoneOn_of_deriv_nonpos (convex_Ici _) continuous_dawson.continuousOn
  · intro x _
    exact (hasDerivAt_dawson x).differentiableAt.differentiableWithinAt
  · intro x hx
    rw [interior_Ici, mem_Ioi] at hx
    rw [(hasDerivAt_dawson x).deriv]
    have ht : turn x ≤ 0 := by
      have := turn_strictAnti hβ.le (hβ.le.trans hx.le) hx
      rw [turn_edge h] at this
      exact this.le
    rw [turn_eq] at ht
    exact nonpos_of_mul_nonpos_right ht (exp_pos _)

theorem integral_nonpos_of {f : ℝ → ℝ} {u v : ℝ} (huv : u ≤ v) (hf : ∀ t ∈ Icc u v, f t ≤ 0) :
    ∫ t in u..v, f t ≤ 0 := by
  have := intervalIntegral.integral_nonneg (μ := volume) (f := fun t => -f t) huv fun t ht =>
    neg_nonneg.2 (hf t ht)
  rw [intervalIntegral.integral_neg] at this
  linarith

/-- Between two places with the same value the function is larger, elsewhere on the
right half smaller. -/
theorem level (hβ : 0 < β) (h : 2 * β * dawson β = 1) {a B : ℝ} (ha : 0 ≤ a) (haβ : a ≤ β)
    (hβB : β ≤ B) (hab : dawson a = dawson B) :
    (∀ x ∈ Icc a B, dawson a ≤ dawson x) ∧ (∀ x ≤ a, dawson x ≤ dawson a) ∧
      ∀ x, B ≤ x → dawson x ≤ dawson a := by
  refine ⟨fun x hx => ?_, fun x hx => ?_, fun x hx => ?_⟩
  · rcases le_total x β with hc | hc
    · exact dawson_mono hβ h ⟨by linarith, haβ⟩ ⟨by linarith [hx.1], hc⟩ hx.1
    · rw [hab]
      exact dawson_anti hβ h hc hβB hx.2
  · rcases le_total (-β) x with hc | hc
    · exact dawson_mono hβ h ⟨hc, hx.trans haβ⟩ ⟨by linarith, haβ⟩ hx
    · have h1 : dawson x ≤ 0 := by
        have h2 : 0 < area (-x) := area_pos (by linarith)
        have h3 : dawson (-x) = -dawson x := dawson_neg x
        have h4 : 0 < dawson (-x) := mul_pos (exp_pos _) h2
        linarith
      have h5 : 0 ≤ dawson a := by
        have := dawson_mono hβ h ⟨by linarith, hβ.le⟩ ⟨by linarith, haβ⟩ ha
        simpa [dawson, area] using this
      linarith
  · rw [hab]
    exact dawson_anti hβ h hβB (hβB.trans hx) hx

/-- **No stretch of the line carries more above the common level** than the stretch between the
two places. -/
theorem most_above (hβ : 0 < β) (h : 2 * β * dawson β = 1) {a B x y : ℝ} (ha : 0 ≤ a)
    (haβ : a ≤ β) (hβB : β ≤ B) (hab : dawson a = dawson B) (hxy : x ≤ y) :
    ∫ u in x..y, (dawson u - dawson a) ≤ ∫ u in a..B, (dawson u - dawson a) := by
  obtain ⟨h1, h2, h3⟩ := level hβ h ha haβ hβB hab
  have hi : ∀ u v, IntervalIntegrable (fun t => dawson t - dawson a) volume u v := fun u v =>
    (continuous_dawson.sub continuous_const).intervalIntegrable u v
  have aB : a ≤ B := haβ.trans hβB
  have low : ∀ u v, u ≤ v → v ≤ a → ∫ t in u..v, (dawson t - dawson a) ≤ 0 := fun u v huv hv =>
    integral_nonpos_of huv fun t ht => sub_nonpos.2 (h2 t (ht.2.trans hv))
  have high : ∀ u v, u ≤ v → B ≤ u → ∫ t in u..v, (dawson t - dawson a) ≤ 0 := fun u v huv hu =>
    integral_nonpos_of huv fun t ht => sub_nonpos.2 (h3 t (hu.trans ht.1))
  have mid : ∀ u v, u ≤ v → a ≤ u → v ≤ B → 0 ≤ ∫ t in u..v, (dawson t - dawson a) :=
    fun u v huv hu hv => intervalIntegral.integral_nonneg huv fun t ht =>
      sub_nonneg.2 (h1 t ⟨hu.trans ht.1, ht.2.trans hv⟩)
  have all := mid a B aB le_rfl le_rfl
  rcases le_total y a with hy | hy
  · exact (low x y hxy hy).trans all
  rcases le_total B x with hx | hx
  · exact (high x y hxy hx).trans all
  -- The part up to `y`, begun at `a`.
  have up : ∫ t in a..y, (dawson t - dawson a) ≤ ∫ t in a..B, (dawson t - dawson a) := by
    rcases le_total y B with hc | hc
    · have := mid y B hc hy le_rfl
      rw [← integral_add_adjacent_intervals (hi a y) (hi y B)]
      linarith
    · have := high B y hc le_rfl
      rw [← integral_add_adjacent_intervals (hi a B) (hi B y)]
      linarith
  rcases le_total x a with hc | hc
  · have := low x a hc le_rfl
    rw [← integral_add_adjacent_intervals (hi x a) (hi a y)]
    linarith
  · have := mid a x hc le_rfl hx
    have e := integral_add_adjacent_intervals (hi a x) (hi x y)
    linarith

/-- **Smallest impulse.** If the rule between `a` and `a + m` costs `J` per unit time, so that
`2 J` times the integral of the Dawson function over this window is `m`, then no correction by
`n ≥ m`, from `x + n` to `x`, lowers the trial function by more than `n`. -/
theorem window_least (hβ : 0 < β) (h : 2 * β * dawson β = 1) {a m n x J : ℝ} (ha : 0 ≤ a)
    (haβ : a ≤ β) (hβB : β ≤ a + m) (hab : dawson a = dawson (a + m)) (hm : 0 < m) (hn : m ≤ n)
    (hJ : 0 ≤ J) (hc : 2 * J * ∫ u in a..(a + m), dawson u = m) :
    ∫ u in x..(x + n), 2 * J * dawson u ≤ n := by
  have hi : ∀ u v, IntervalIntegrable dawson volume u v := fun u v =>
    continuous_dawson.intervalIntegrable u v
  have k := most_above hβ h ha haβ hβB hab (by linarith : x ≤ x + n)
  have own : 0 ≤ ∫ u in a..(a + m), (dawson u - dawson a) :=
    intervalIntegral.integral_nonneg (by linarith) fun t ht =>
      sub_nonneg.2 ((level hβ h ha haβ hβB hab).1 t ht)
  rw [intervalIntegral.integral_sub (hi _ _) (by simp),
    intervalIntegral.integral_const] at own
  rw [intervalIntegral.integral_sub (hi _ _) (by simp), intervalIntegral.integral_sub (hi _ _)
    (by simp), intervalIntegral.integral_const, intervalIntegral.integral_const] at k
  simp only [smul_eq_mul, add_sub_cancel_left] at k own
  rw [intervalIntegral.integral_const_mul]
  have l1 : 2 * J * dawson a ≤ 1 := by
    have := mul_le_mul_of_nonneg_left own (by positivity : 0 ≤ 2 * J)
    have : m * (2 * J * dawson a) ≤ m * 1 := by nlinarith
    exact le_of_mul_le_mul_left this hm
  have k2 := mul_le_mul_of_nonneg_left k (by positivity : 0 ≤ 2 * J)
  nlinarith [mul_le_mul_of_nonneg_left l1 (sub_nonneg.2 hn)]

/-- **Fixed cost.** With `2 J D(a) = 1` and the fixed cost `κ` equal to the integral of
`2 J D - 1` between the two places, no correction lowers the trial function by more than its size
and `κ`. -/
theorem fixed_least (hβ : 0 < β) (h : 2 * β * dawson β = 1) {a B x y J κ : ℝ} (ha : 0 ≤ a)
    (haβ : a ≤ β) (hβB : β ≤ B) (hab : dawson a = dawson B) (hxy : x ≤ y) (hJ : 0 ≤ J)
    (hJa : 2 * J * dawson a = 1) (hκ : ∫ u in a..B, (2 * J * dawson u - 1) = κ) :
    ∫ u in x..y, 2 * J * dawson u ≤ y - x + κ := by
  have e : ∀ u v : ℝ, ∫ t in u..v, (2 * J * dawson t - 1)
      = 2 * J * ∫ t in u..v, (dawson t - dawson a) := by
    intro u v
    rw [← intervalIntegral.integral_const_mul]
    congr 1
    ext t
    rw [mul_sub, hJa]
  have k := mul_le_mul_of_nonneg_left (most_above hβ h ha haβ hβB hab hxy)
    (by positivity : 0 ≤ 2 * J)
  rw [← e, ← e, hκ, intervalIntegral.integral_sub
    ((continuous_dawson.const_mul _).intervalIntegrable _ _) (by simp),
    intervalIntegral.integral_const] at k
  simp only [smul_eq_mul, mul_one] at k
  linarith

/-- The trial slope `2 J D` gains `J` everywhere. -/
theorem trial_gain (J x : ℝ) :
    HasDerivAt (fun x => 2 * J * dawson x) (2 * J * (1 - 2 * x * dawson x)) x ∧
      2 * J * (1 - 2 * x * dawson x) / 2 + x * (2 * J * dawson x) = J :=
  ⟨(hasDerivAt_dawson x).const_mul _, by ring⟩

/-- Beyond the trigger of the rule with a fixed cost the slope is one, and the gain stays at
least `J`. -/
theorem outer_gain (hβ : 0 < β) (h : 2 * β * dawson β = 1) {B x J : ℝ} (hβB : β ≤ B) (hx : B ≤ x)
    (hJ : 2 * J * dawson B = 1) : J ≤ x := by
  have hp : 0 < dawson B := mul_pos (exp_pos _) (area_pos (hβ.trans_le hβB))
  have ht : turn B ≤ 0 := by
    rw [← turn_edge h]
    exact turn_strictAnti.antitoneOn hβ.le (hβ.le.trans hβB) hβB
  rw [turn_eq] at ht
  have := nonpos_of_mul_nonpos_right ht (exp_pos _)
  nlinarith

/-- **A free part across.** Let a correction `u` change the growing mode by `⟪p, u⟫`. A part `w`
with `⟪p, w⟫ = 0` leaves this change alone. If `u` is along `p` and `w` at most the share `θ` of
it, the velocity change rises by the factor `√(1 + θ²)` at most. -/
theorem share {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {p u w : E} {θ c : ℝ}
    (hu : u = c • p) (hw : inner ℝ p w = 0) (hs : ‖w‖ ≤ θ * ‖u‖) :
    inner ℝ p (u + w) = inner ℝ p u ∧ ‖u + w‖ ≤ sqrt (1 + θ ^ 2) * ‖u‖ := by
  refine ⟨by rw [inner_add_right, hw, add_zero], ?_⟩
  have o : inner ℝ u w = 0 := by rw [hu, real_inner_smul_left, hw, mul_zero]
  have e : ‖u + w‖ ^ 2 = ‖u‖ ^ 2 + ‖w‖ ^ 2 := by
    rw [norm_add_sq_real, o]
    ring
  apply le_of_sq_le_sq _ (by positivity)
  rw [e, mul_pow, sq_sqrt (by positivity)]
  nlinarith [pow_le_pow_left₀ (norm_nonneg w) hs 2]

end StatsLab.StationKeepingImpulse
