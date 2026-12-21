import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic

/-!
# What a checked certificate of the least fuel proves

A certificate is a function `F` whose slope never exceeds the price of a correction and whose mean
gain without corrections is at least `ρ` [EQ-AERO-SKCERT-001].

* `push_le`: a slope of at most `P` lets a correction lower `F` by at most `P` times its size.
* `floor_of_balance`, `ceiling_of_balance`: the balance over a finite time, which Itô's formula
  gives, bounds the fuel. `final_price` puts the value left at the end in terms of the deviation.
* `bernstein_two`, `bernstein_three`: a polynomial lies between the least and the largest of its
  Bernstein coefficients on the whole interval.
* `interval_gain`: a gain that is positive at the ends of the intervals of the coefficients is
  positive within.
* `wait_same`: a correction made later with the same size leaves the same deviation.
* `two_modes`, `two_modes_across`: one certificate for two growing modes from two certificates for one.
* `noise_convex`: errors with mean zero cannot lower the mean of a convex function.
-/

open Set MeasureTheory

namespace StatsLab.StationKeepingCertificate

/-- A slope of at most `P` lets a correction lower the function by at most `P` times its size. -/
theorem push_le {F q : ℝ → ℝ} {P x y : ℝ} (hF : ∀ t, HasDerivAt F (q t) t)
    (hq : ∀ t, |q t| ≤ P) : F x - F y ≤ P * |x - y| := by
  have := convex_univ.norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun t _ => (hF t).hasDerivWithinAt) (fun t _ => by simpa using hq t) (mem_univ y) (mem_univ x)
  simp only [Real.norm_eq_abs] at this
  exact (le_abs_self _).trans this

/-- **Floor for a finite time.** `start` and `final` are mean values of `F`, `gain` its mean gain
without corrections and `drop` the mean amount by which corrections lower it. -/
theorem floor_of_balance {start final gain drop fuel ρ T : ℝ}
    (balance : final = start + gain - drop) (hg : ρ * T ≤ gain) (hd : drop ≤ fuel) :
    ρ * T + start - final ≤ fuel := by linarith

/-- **Ceiling for a finite time**, for a rule whose corrections pay for themselves. -/
theorem ceiling_of_balance {start final gain drop fuel ρ T : ℝ}
    (balance : final = start + gain - drop) (hg : gain ≤ ρ * T) (hd : fuel ≤ drop) :
    fuel ≤ ρ * T + start - final := by linarith

/-- In the long run the ends do not count if the value at the end grows slower than time. -/
theorem long_run {ρ : ℝ} {fuel final : ℕ → ℝ} {T : ℕ → ℝ} (hT : ∀ n, 0 < T n)
    (h : ∀ n, ρ * T n - final n ≤ fuel n)
    (hf : Filter.Tendsto (fun n => final n / T n) Filter.atTop (nhds 0)) {J : ℝ}
    (hJ : Filter.Tendsto (fun n => fuel n / T n) Filter.atTop (nhds J)) : ρ ≤ J := by
  have k : Filter.Tendsto (fun n => ρ - final n / T n) Filter.atTop (nhds (ρ - 0)) :=
    tendsto_const_nhds.sub hf
  rw [sub_zero] at k
  refine le_of_tendsto_of_tendsto' k hJ fun n => ?_
  have e : ρ - final n / T n = (ρ * T n - final n) / T n := by
    rw [sub_div, mul_div_assoc, div_self (hT n).ne', mul_one]
  rw [e]
  exact div_le_div_of_nonneg_right (h n) (hT n).le

/-- The value left at the end is at most the price of the final deviation. -/
theorem final_price {F q : ℝ → ℝ} {P x : ℝ} (hF : ∀ t, HasDerivAt F (q t) t)
    (hq : ∀ t, |q t| ≤ P) (h0 : F 0 = 0) : F x ≤ P * |x| := by
  simpa [h0] using push_le (x := x) (y := 0) hF hq

/-- Bernstein coefficients bound a quadratic on the whole interval. -/
theorem bernstein_two {a b c m t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (ha : m ≤ a) (hb : m ≤ b)
    (hc : m ≤ c) : m ≤ a * (1 - t) ^ 2 + 2 * b * t * (1 - t) + c * t ^ 2 := by
  have h1 : 0 ≤ 1 - t := by linarith [ht.2]
  have h2 := mul_nonneg (sub_nonneg.2 ha) (sq_nonneg (1 - t))
  have h3 := mul_nonneg (sub_nonneg.2 hb) (mul_nonneg ht.1 h1)
  have h4 := mul_nonneg (sub_nonneg.2 hc) (sq_nonneg t)
  have e : a * (1 - t) ^ 2 + 2 * b * t * (1 - t) + c * t ^ 2 - m
      = (a - m) * (1 - t) ^ 2 + 2 * ((b - m) * (t * (1 - t))) + (c - m) * t ^ 2 := by ring
  linarith

/-- Bernstein coefficients bound a cubic on the whole interval. -/
theorem bernstein_three {a b c d m t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (ha : m ≤ a) (hb : m ≤ b)
    (hc : m ≤ c) (hd : m ≤ d) :
    m ≤ a * (1 - t) ^ 3 + 3 * b * t * (1 - t) ^ 2 + 3 * c * t ^ 2 * (1 - t) + d * t ^ 3 := by
  have h1 : 0 ≤ 1 - t := by linarith [ht.2]
  have h2 := mul_nonneg (sub_nonneg.2 ha) (pow_nonneg h1 3)
  have h3 := mul_nonneg (sub_nonneg.2 hb) (mul_nonneg ht.1 (sq_nonneg (1 - t)))
  have h4 := mul_nonneg (sub_nonneg.2 hc) (mul_nonneg (sq_nonneg t) h1)
  have h5 := mul_nonneg (sub_nonneg.2 hd) (pow_nonneg ht.1 3)
  have e : a * (1 - t) ^ 3 + 3 * b * t * (1 - t) ^ 2 + 3 * c * t ^ 2 * (1 - t) + d * t ^ 3 - m
      = (a - m) * (1 - t) ^ 3 + 3 * ((b - m) * (t * (1 - t) ^ 2))
        + 3 * ((c - m) * (t ^ 2 * (1 - t))) + (d - m) * t ^ 3 := by ring
  linarith

/-- The least product of a number within an interval and a fixed number lies at an end. -/
theorem interval_gain {l u t v : ℝ} (ht : t ∈ Icc l u) :
    (if 0 ≤ v then l * v else u * v) ≤ t * v := by
  split_ifs with h
  · exact mul_le_mul_of_nonneg_right ht.1 h
  · exact mul_le_mul_of_nonpos_right ht.2 (not_le.1 h).le

/-- **Deferral.** A correction of size `v` at `τ` with the best response `C = g' exp(-w)`, reached
after the wait `w`, and the same size made after the wait with the response `g'` leave the same
deviation from then on. -/
theorem wait_same (x v g' w r : ℝ) :
    (x + g' * Real.exp (-w) * v) * Real.exp (w + r) = (x * Real.exp w + g' * v) * Real.exp r := by
  have e : Real.exp (-w) * Real.exp w = 1 := by rw [← Real.exp_add]; simp
  rw [Real.exp_add]
  calc (x + g' * Real.exp (-w) * v) * (Real.exp w * Real.exp r)
      = (x * Real.exp w + g' * v * (Real.exp (-w) * Real.exp w)) * Real.exp r := by ring
    _ = _ := by rw [e, mul_one]

/-- While a correction waits, the deviation differs by at most the response times its size. -/
theorem wait_error {g' v w r : ℝ} (hg : 0 ≤ g') (hr : r ≤ w) :
    |g' * Real.exp (-w) * v * Real.exp r| ≤ g' * |v| := by
  rw [show g' * Real.exp (-w) * v * Real.exp r = g' * v * Real.exp (r - w) by
    rw [sub_eq_add_neg, Real.exp_add]; ring, abs_mul, abs_mul, abs_of_nonneg hg,
    abs_of_pos (Real.exp_pos _)]
  exact mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 (by linarith))

/-- **Execution errors.** Errors with mean zero cannot lower the mean of a convex function, so the
floor for exact corrections also holds for corrections with such errors. -/
theorem noise_convex {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {F : ℝ → ℝ} {e : Ω → ℝ} {x : ℝ} (hF : ConvexOn ℝ univ F) (hc : Continuous F)
    (he : Integrable e μ) (h0 : ∫ ω, e ω ∂μ = 0) (hi : Integrable (fun ω => F (x + e ω)) μ) :
    F x ≤ ∫ ω, F (x + e ω) ∂μ := by
  have hs : Integrable (fun ω => x + e ω) μ := (integrable_const x).add he
  have k := hF.map_integral_le hc.continuousOn isClosed_univ (Filter.Eventually.of_forall
    fun _ => mem_univ _) hs hi
  rwa [integral_add (integrable_const x) he, h0, add_zero, integral_const, probReal_univ,
    one_smul] at k

/-- **Two growing modes.** `v` and `w` are the slopes of the certificates of the two modes, each
times its response and at most one. If their directions have a cosine of at most `γ`, the sum with
the weights `a` and `b` has a slope of at most `√(a² + b² + 2 γ a b)`. -/
theorem two_modes {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {v w : E}
    {a b γ : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hv : ‖v‖ ≤ 1) (hw : ‖w‖ ≤ 1)
    (hγ : |inner ℝ v w| ≤ γ) : ‖a • v + b • w‖ ^ 2 ≤ a ^ 2 + b ^ 2 + 2 * γ * (a * b) := by
  rw [norm_add_sq_real, norm_smul, norm_smul, real_inner_smul_left, real_inner_smul_right,
    Real.norm_of_nonneg ha, Real.norm_of_nonneg hb, mul_pow, mul_pow]
  have h1 : ‖v‖ ^ 2 ≤ 1 := pow_le_one₀ (norm_nonneg v) hv
  have h2 : ‖w‖ ^ 2 ≤ 1 := pow_le_one₀ (norm_nonneg w) hw
  have h3 := mul_le_mul_of_nonneg_left h1 (sq_nonneg a)
  have h4 := mul_le_mul_of_nonneg_left h2 (sq_nonneg b)
  have h5 := mul_le_mul_of_nonneg_left ((le_abs_self _).trans hγ) (mul_nonneg ha hb)
  linarith

/-- With directions at right angles the weights `L / √(L² + M²)` and `M / √(L² + M²)` give the
floor `√(L² + M²)` from the floors `L` and `M` of the two modes. -/
theorem two_modes_across {L M : ℝ} (h : 0 < L ^ 2 + M ^ 2) :
    (L / √(L ^ 2 + M ^ 2)) ^ 2 + (M / √(L ^ 2 + M ^ 2)) ^ 2 = 1 ∧
      L / √(L ^ 2 + M ^ 2) * L + M / √(L ^ 2 + M ^ 2) * M = √(L ^ 2 + M ^ 2) := by
  have hs : √(L ^ 2 + M ^ 2) ^ 2 = L ^ 2 + M ^ 2 := Real.sq_sqrt h.le
  have hp : 0 < √(L ^ 2 + M ^ 2) := Real.sqrt_pos.2 h
  constructor
  · rw [div_pow, div_pow, hs, ← add_div, div_self h.ne']
  · rw [div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, div_eq_iff hp.ne']
    linarith

end StatsLab.StationKeepingCertificate
