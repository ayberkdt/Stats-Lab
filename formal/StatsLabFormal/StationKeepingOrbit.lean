import StatsLabFormal.StationKeepingFloor

/-!
# The least fuel that holds an unstable orbit

Along an orbit the growth rate `l`, the intensity `s` and the response `c` of the unstable part
`dz = l z dt + s dW + c dU` change with the period `P`.

* `hasDerivAt_size`, `size_period`, `size_pos`: `h' = 2 l h - s²` has a positive solution with
  `h P = h 0`.
* `scaled_mode`: `x = z / √(2 h)` grows at the rate `k = s² / (2 h)`, and `clock_total`: the clock
  with the rate `k` advances by the mean growth, so in this clock all orbits have the form
  `dx = x dτ + dW + g dU`.
* `hasDerivAt_slope_edge`: the slope of the cost function is differentiable at the edge too, so the
  cost function is twice continuously differentiable. `edge_unique`: there is one edge.
* `dual_ge`: for a price `w ≥ 0` with `w' ≥ -w`, the function `w V` gains at least
  `β w - V(β) max(-w', 0)` everywhere.
* `envelope_ge`, `envelope_lag`, `envelope_least`, `envelope_bounds`: the best response within
  reach, `sup g(τ + u) exp(-u)`.
* `universal`: the distance between the bounds.

Itô's formula, by which `dual_ge` bounds the fuel, is not proved here.
-/

open Set MeasureTheory intervalIntegral

namespace StatsLab.StationKeepingOrbit

open StatsLab.StationKeepingFloor

section Normal

variable {l s : ℝ → ℝ}

/-- Growth up to `t`. -/
noncomputable def growth (l : ℝ → ℝ) (t : ℝ) : ℝ := ∫ u in (0 : ℝ)..t, l u

/-- Discounted noise up to `t`. -/
noncomputable def noise (l s : ℝ → ℝ) (t : ℝ) : ℝ :=
  ∫ u in (0 : ℝ)..t, Real.exp (-2 * growth l u) * s u ^ 2

theorem hasDerivAt_growth (hl : Continuous l) (t : ℝ) : HasDerivAt (growth l) (l t) t :=
  integral_hasDerivAt_right (hl.intervalIntegrable _ _) (hl.stronglyMeasurableAtFilter _ _)
    hl.continuousAt

theorem continuous_growth (hl : Continuous l) : Continuous (growth l) :=
  continuous_iff_continuousAt.2 fun t => (hasDerivAt_growth hl t).continuousAt

theorem continuous_weight (hl : Continuous l) (hs : Continuous s) :
    Continuous fun u => Real.exp (-2 * growth l u) * s u ^ 2 := by
  have := continuous_growth hl
  fun_prop

theorem hasDerivAt_noise (hl : Continuous l) (hs : Continuous s) (t : ℝ) :
    HasDerivAt (noise l s) (Real.exp (-2 * growth l t) * s t ^ 2) t :=
  integral_hasDerivAt_right ((continuous_weight hl hs).intervalIntegrable _ _)
    ((continuous_weight hl hs).stronglyMeasurableAtFilter _ _) (continuous_weight hl hs).continuousAt

/-- Value at the start that makes `size` periodic. -/
noncomputable def start (l s : ℝ → ℝ) (P : ℝ) : ℝ :=
  noise l s P / (1 - Real.exp (-2 * growth l P))

/-- The noise still to come, discounted by the growth: the solution of `h' = 2 l h - s²`. -/
noncomputable def size (l s : ℝ → ℝ) (P t : ℝ) : ℝ :=
  Real.exp (2 * growth l t) * (start l s P - noise l s t)

theorem hasDerivAt_size (hl : Continuous l) (hs : Continuous s) (P t : ℝ) :
    HasDerivAt (size l s P) (2 * l t * size l s P t - s t ^ 2) t := by
  have he : HasDerivAt (fun t => Real.exp (2 * growth l t))
      (Real.exp (2 * growth l t) * (2 * l t)) t := ((hasDerivAt_growth hl t).const_mul 2).exp
  have h1 : Real.exp (2 * growth l t) * Real.exp (-2 * growth l t) = 1 := by
    rw [← Real.exp_add]; ring_nf; simp
  refine (he.mul ((hasDerivAt_noise hl hs t).const_sub (start l s P))).congr_deriv ?_
  rw [size]
  linear_combination (-(s t ^ 2)) * h1

theorem size_period {P : ℝ} (hP : 0 < growth l P) : size l s P P = size l s P 0 := by
  have hd : 1 - Real.exp (-2 * growth l P) ≠ 0 := by
    have : Real.exp (-2 * growth l P) < 1 := Real.exp_lt_one_iff.2 (by linarith)
    linarith
  have h1 : Real.exp (2 * growth l P) * Real.exp (-2 * growth l P) = 1 := by
    rw [← Real.exp_add]; ring_nf; simp
  have h2 : start l s P * (1 - Real.exp (-2 * growth l P)) = noise l s P := div_mul_cancel₀ _ hd
  have h0 : size l s P 0 = start l s P := by simp [size, growth, noise]
  rw [h0, size, ← h2]
  linear_combination (start l s P) * h1

theorem size_pos (hl : Continuous l) (hs : Continuous s) (hpos : ∀ t, 0 < s t) {P t : ℝ}
    (hP0 : 0 < P) (hP : 0 < growth l P) (ht : t ≤ P) : 0 < size l s P t := by
  have hw : ∀ u, 0 < Real.exp (-2 * growth l u) * s u ^ 2 := fun u =>
    mul_pos (Real.exp_pos _) (pow_pos (hpos u) 2)
  have hi : ∀ a b, IntervalIntegrable (fun u => Real.exp (-2 * growth l u) * s u ^ 2) volume a b :=
    fun a b => (continuous_weight hl hs).intervalIntegrable a b
  have he : Real.exp (-2 * growth l P) < 1 := Real.exp_lt_one_iff.2 (by linarith)
  have hn : 0 < noise l s P := intervalIntegral_pos_of_pos (hi _ _) hw hP0
  have hle : noise l s t ≤ noise l s P := by
    have := integral_add_adjacent_intervals (hi 0 t) (hi t P)
    have h2 : 0 ≤ ∫ u in t..P, Real.exp (-2 * growth l u) * s u ^ 2 :=
      integral_nonneg ht fun u _ => (hw u).le
    simp only [noise]
    linarith
  have hs' : noise l s P < start l s P := by
    rw [start, lt_div_iff₀ (by linarith)]
    nlinarith [Real.exp_pos (-2 * growth l P)]
  exact mul_pos (Real.exp_pos _) (by linarith)

/-- Without noise and corrections the scaled deviation grows at the rate `s² / (2 h)`. -/
theorem scaled_mode {z h : ℝ → ℝ} {t lt st : ℝ} (hh : 0 < h t)
    (hz : HasDerivAt z (lt * z t) t) (hd : HasDerivAt h (2 * lt * h t - st ^ 2) t) :
    HasDerivAt (fun u => z u / √(2 * h u)) (st ^ 2 / (2 * h t) * (z t / √(2 * h t))) t := by
  have hr : 0 < √(2 * h t) := Real.sqrt_pos.2 (by linarith)
  have hsq : √(2 * h t) ^ 2 = 2 * h t := Real.sq_sqrt (by linarith)
  refine (hz.div ((hd.const_mul 2).sqrt (by linarith)) hr.ne').congr_deriv ?_
  field_simp
  rw [hsq]
  ring

/-- The clock advances over a period by the growth over a period. -/
theorem clock_total {h : ℝ → ℝ} {P : ℝ} (hP : 0 ≤ P) (hl : Continuous l) (hs : Continuous s)
    (hh : ∀ t ∈ Icc 0 P, 0 < h t) (hd : ∀ t, HasDerivAt h (2 * l t * h t - s t ^ 2) t)
    (he : h P = h 0) : ∫ t in (0 : ℝ)..P, s t ^ 2 / (2 * h t) = growth l P := by
  have hc : Continuous h := continuous_iff_continuousAt.2 fun t => (hd t).continuousAt
  have hder : ∀ t ∈ uIcc 0 P, HasDerivAt (fun t => growth l t - Real.log (h t) / 2)
      (s t ^ 2 / (2 * h t)) t := fun t ht => by
    rw [uIcc_of_le hP] at ht
    have hp := hh t ht
    refine ((hasDerivAt_growth hl t).sub (((hd t).log hp.ne').div_const 2)).congr_deriv ?_
    field_simp
    ring
  have hi : IntervalIntegrable (fun t => s t ^ 2 / (2 * h t)) volume 0 P := by
    refine ContinuousOn.intervalIntegrable ?_
    rw [uIcc_of_le hP]
    exact (hs.pow 2).continuousOn.div (hc.const_mul 2 |>.continuousOn) fun t ht =>
      (mul_pos two_pos (hh t ht)).ne'
  rw [integral_eq_sub_of_hasDerivAt hder hi, he]
  simp [growth]

end Normal

section Cost

variable {β : ℝ}

theorem edge_unique {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (h : 2 * a * dawson a = 1)
    (k : 2 * b * dawson b = 1) : a = b := by
  by_contra hne
  have h1 := dawson_lt ha h hb.le (Ne.symm hne)
  have h2 := dawson_lt hb k ha.le hne
  linarith

/-- The two halves of the slope meet at the edge with the derivative zero. -/
theorem hasDerivAt_slope_edge (hβ : 0 < β) (h : 2 * β * dawson β = 1) :
    HasDerivAt (StationKeepingFloor.slope β) 0 β := by
  have hv : StationKeepingFloor.slope β β = 1 := by
    rw [StationKeepingFloor.slope, if_pos (abs_of_pos hβ).le, h]
  have hin : HasDerivWithinAt (StationKeepingFloor.slope β) 0 (Iic β) β := by
    have := ((hasDerivAt_dawson β).const_mul (2 * β)).hasDerivWithinAt (s := Iic β)
    rw [h, sub_self, mul_zero] at this
    refine this.congr_of_eventuallyEq ?_ (by rw [hv, h])
    filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds hβ)] with y hy h0
    rw [StationKeepingFloor.slope, if_pos (by rw [abs_of_pos h0]; exact hy)]
  have hout : HasDerivWithinAt (StationKeepingFloor.slope β) 0 (Ici β) β := by
    refine (hasDerivWithinAt_const β (Ici β) (1 : ℝ)).congr (fun y hy => ?_) hv
    rcases eq_or_lt_of_le (show β ≤ y from hy) with rfl | hlt
    · exact hv
    · have h0 : 0 < y := hβ.trans hlt
      rw [StationKeepingFloor.slope, if_neg (by rw [abs_of_pos h0]; exact not_le.2 hlt), if_pos h0.le]
  simpa using hin.union hout

/-- The cost function up to the edge. -/
noncomputable def inner (β x : ℝ) : ℝ := ∫ u in (0 : ℝ)..x, 2 * β * dawson u

/-- The even cost function: slope `slope β`, value zero at zero. -/
noncomputable def value (β x : ℝ) : ℝ :=
  if |x| ≤ β then inner β |x| else inner β β + (|x| - β)

/-- What the generator makes of `value` (`slope_generator`, `hasDerivAt_slope_edge`). -/
noncomputable def gain (β x : ℝ) : ℝ := if |x| ≤ β then β else |x|

theorem continuous_dawson : Continuous dawson :=
  continuous_iff_continuousAt.2 fun y => (hasDerivAt_dawson y).continuousAt

theorem dawson_nonneg {x : ℝ} (hx : 0 ≤ x) : 0 ≤ dawson x := by
  rcases hx.eq_or_lt with rfl | hx
  exacts [by simp [dawson, area], (mul_pos (Real.exp_pos _) (area_pos hx)).le]

theorem inner_mem (hβ : 0 < β) {x : ℝ} (hx : 0 ≤ x) (hxb : x ≤ β) :
    0 ≤ inner β x ∧ inner β x ≤ inner β β := by
  have hi : ∀ a b, IntervalIntegrable (fun u => 2 * β * dawson u) volume a b := fun a b =>
    (continuous_dawson.const_mul (2 * β)).intervalIntegrable a b
  have hn : ∀ u, 0 ≤ u → 0 ≤ 2 * β * dawson u := fun u hu =>
    mul_nonneg (by positivity) (dawson_nonneg hu)
  refine ⟨integral_nonneg hx fun u hu => hn u hu.1, ?_⟩
  have := integral_add_adjacent_intervals (hi 0 x) (hi x β)
  have h2 : 0 ≤ ∫ u in x..β, 2 * β * dawson u :=
    integral_nonneg hxb fun u hu => hn u (hx.trans hu.1)
  simp only [inner]
  linarith

theorem inner_le (hβ : 0 < β) (h : 2 * β * dawson β = 1) : inner β β ≤ β := by
  have : inner β β ≤ ∫ _ in (0 : ℝ)..β, (1 : ℝ) := by
    refine integral_mono_on hβ.le ((continuous_dawson.const_mul (2 * β)).intervalIntegrable _ _)
      (continuous_const.intervalIntegrable _ _) fun u hu => ?_
    rw [← h]
    exact mul_le_mul_of_nonneg_left (dawson_le hβ h hu.1) (by positivity)
  simpa using this

/-- The function `w V` gains at least `β w - V(β) max(-w', 0)` at every place, if the price `w` falls
no faster than the deviation grows. -/
theorem dual_ge (hβ : 0 < β) {w w' : ℝ} (hf : 0 ≤ w' + w) (x : ℝ) :
    β * w - inner β β * max (-w') 0 ≤ w' * value β x + w * gain β x := by
  have hb := inner_mem hβ hβ.le le_rfl
  rw [value, gain]
  split_ifs with hx
  · have hi := inner_mem hβ (abs_nonneg x) hx
    rcases le_total 0 w' with h0 | h0
    · rw [max_eq_right (by linarith)]
      nlinarith [mul_nonneg h0 hi.1]
    · rw [max_eq_left (by linarith)]
      nlinarith [mul_le_mul_of_nonpos_left hi.2 h0]
  · have ht : 0 < |x| - β := by linarith [not_le.1 hx]
    have hm : -w' ≤ max (-w') 0 := le_max_left _ _
    nlinarith [mul_nonneg hf ht.le, mul_le_mul_of_nonneg_left hm hb.1]

/-- The two bounds differ by at most the mean fall of the price times `V(β)`, and the lower one is a
fixed share of the upper one, for every orbit. Here `m` is the mean price and `f` its mean fall. -/
theorem universal (hβ : 0 < β) {m f : ℝ} (hf : f ≤ m) :
    (β - inner β β) * m ≤ β * m - inner β β * f := by
  nlinarith [mul_le_mul_of_nonneg_left hf (inner_mem hβ hβ.le le_rfl).1]

end Cost

section Envelope

variable {g : ℝ → ℝ} {M : ℝ}

/-- The best response within reach from `τ`: a correction can wait until `τ + u`, when the deviation
is larger by `exp u`. -/
noncomputable def envelope (g : ℝ → ℝ) (τ : ℝ) : ℝ :=
  sSup ((fun u => g (τ + u) * Real.exp (-u)) '' Ici 0)

theorem envelope_bdd (hg : ∀ τ, g τ ≤ M) (hM : 0 ≤ M) (τ : ℝ) :
    BddAbove ((fun u => g (τ + u) * Real.exp (-u)) '' Ici 0) := by
  refine ⟨M, ?_⟩
  rintro _ ⟨u, hu, rfl⟩
  have h1 : Real.exp (-u) ≤ 1 := Real.exp_le_one_iff.2 (by simpa using hu)
  calc g (τ + u) * Real.exp (-u) ≤ M * Real.exp (-u) :=
        mul_le_mul_of_nonneg_right (hg _) (Real.exp_pos _).le
    _ ≤ M * 1 := mul_le_mul_of_nonneg_left h1 hM
    _ = M := mul_one M

theorem envelope_reach (hg : ∀ τ, g τ ≤ M) (hM : 0 ≤ M) (τ : ℝ) {u : ℝ} (hu : 0 ≤ u) :
    g (τ + u) * Real.exp (-u) ≤ envelope g τ :=
  le_csSup (envelope_bdd hg hM τ) ⟨u, hu, rfl⟩

theorem envelope_ge (hg : ∀ τ, g τ ≤ M) (hM : 0 ≤ M) (τ : ℝ) : g τ ≤ envelope g τ := by
  simpa using envelope_reach hg hM τ le_rfl

/-- A function above `g` that falls no slower than `exp` backwards in time is above the envelope. -/
theorem envelope_least {C : ℝ → ℝ} (hC : ∀ τ, g τ ≤ C τ)
    (hlag : ∀ τ u, 0 ≤ u → C (τ + u) * Real.exp (-u) ≤ C τ) (τ : ℝ) : envelope g τ ≤ C τ := by
  refine csSup_le ⟨_, 0, self_mem_Ici, rfl⟩ ?_
  rintro _ ⟨u, hu, rfl⟩
  exact (mul_le_mul_of_nonneg_right (hC _) (Real.exp_pos _).le).trans (hlag τ u hu)

/-- The price `1 / envelope` falls no faster than `exp`, as `dual_ge` asks. -/
theorem envelope_lag (hg : ∀ τ, g τ ≤ M) (hM : 0 ≤ M) (τ : ℝ) {u : ℝ} (hu : 0 ≤ u) :
    envelope g (τ + u) * Real.exp (-u) ≤ envelope g τ := by
  rw [← le_div_iff₀ (Real.exp_pos _)]
  refine csSup_le ⟨_, 0, self_mem_Ici, rfl⟩ ?_
  rintro _ ⟨v, hv, rfl⟩
  rw [le_div_iff₀ (Real.exp_pos _), mul_assoc, ← Real.exp_add, add_assoc,
    show -v + -u = -(u + v) by ring]
  exact envelope_reach hg hM τ (add_nonneg hu hv)

/-- If the largest response `M` returns within `P`, the envelope lies between `M exp(-P)` and `M`. So
the least fuel lies between `β / M` and `exp P` times that. -/
theorem envelope_bounds (hg : ∀ τ, g τ ≤ M) (hM : 0 ≤ M) {P : ℝ} (τ : ℝ)
    (hr : ∃ u ∈ Icc 0 P, g (τ + u) = M) :
    M * Real.exp (-P) ≤ envelope g τ ∧ envelope g τ ≤ M := by
  obtain ⟨u, hu, he⟩ := hr
  constructor
  · refine le_trans ?_ (envelope_reach hg hM τ hu.1)
    rw [he]
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith [hu.2])) hM
  · refine envelope_least hg (fun _ u hu => ?_) τ
    exact mul_le_of_le_one_right hM (Real.exp_le_one_iff.2 (by linarith))

/-- A correction `d` that counts with the response `g (τ + u) exp(-u)` at `τ` and one of the same size
made at `τ + u` leave the same deviation at every later time `τ + v`. -/
theorem defer (τ u v d : ℝ) : g (τ + u) * Real.exp (-u) * d * Real.exp v =
    g (τ + u) * d * Real.exp (v - u) := by
  rw [sub_eq_add_neg, Real.exp_add]
  ring

end Envelope

end StatsLab.StationKeepingOrbit
