import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Tactic

/-!
# When to make a collision-avoidance manoeuvre

`τ` is the time left before closest approach. A manoeuvre at `τ` moves the crossing by a distance
proportional to `τ` times its size, and the miss distance required at that time is `D τ`, which
grows with the prediction error. For a miss distance spread evenly over an interval wider than
`2 D`, the expected size of the manoeuvre is proportional to `D τ ^ 2 / τ`.

* `shortfall`: the integral of the missing distance is `D²`.
* `best_time`: if `D` lies above its tangent at `t` and the slope there is `D / (2 t)`, no other
  time has a smaller expected cost.
* `best_time_no_margin`: the condition for the variance `a + b τ² + c τ^m`.
* `std_tangent`, `best_time_margin`: the same with a fixed margin, for the standard deviation
  used by the code.
* `best_time_tracking`: with steady tracking and no other error the best time is half way.
* `mistiming`: the exact cost of acting at `y` times the best time when `c = 0`.
-/

open intervalIntegral

namespace StatsLab.AvoidanceTiming

/-- The missing distance `D - |x|`, summed over all predicted miss distances, is `D²`. -/
theorem shortfall {D : ℝ} (hD : 0 ≤ D) : ∫ x in (-D)..D, (D - |x|) = D ^ 2 := by
  have hc : Continuous fun x : ℝ => D - |x| := by fun_prop
  rw [← integral_add_adjacent_intervals (hc.intervalIntegrable (-D) 0)
    (hc.intervalIntegrable 0 D)]
  have h1 : ∫ x in (-D)..0, (D - |x|) = ∫ x in (-D)..0, (D + x) := by
    refine integral_congr fun x hx => ?_
    rw [Set.uIcc_of_le (by linarith)] at hx
    simp only [abs_of_nonpos hx.2]
    ring
  have h2 : ∫ x in (0 : ℝ)..D, (D - |x|) = ∫ x in (0 : ℝ)..D, (D - x) := by
    refine integral_congr fun x hx => ?_
    rw [Set.uIcc_of_le hD] at hx
    simp only [abs_of_nonneg hx.1]
  have c1 : IntervalIntegrable (fun _ : ℝ => D) MeasureTheory.volume (-D) 0 :=
    intervalIntegrable_const
  have c2 : IntervalIntegrable (fun _ : ℝ => D) MeasureTheory.volume 0 D :=
    intervalIntegrable_const
  have i1 : IntervalIntegrable (fun x : ℝ => x) MeasureTheory.volume (-D) 0 :=
    continuous_id.intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun x : ℝ => x) MeasureTheory.volume 0 D :=
    continuous_id.intervalIntegrable _ _
  rw [h1, h2, integral_add c1 i1, integral_sub c2 i2]
  simp only [integral_const, integral_id, smul_eq_mul]
  ring

/-- **Best time for a single decision.** Let the required distance lie above its tangent at `t`,
as every convex function does, and let that tangent have the slope `D / (2 t)`: the required
distance grows there like the square root of the time left. Then no time has a smaller expected
cost. -/
theorem best_time {D : ℝ → ℝ} {t τ : ℝ} (ht : 0 < t) (hτ : 0 < τ) (hD : 0 ≤ D t)
    (tangent : D t + D t / (2 * t) * (τ - t) ≤ D τ) : D t ^ 2 / t ≤ D τ ^ 2 / τ := by
  have h1 : D t + D t / (2 * t) * (τ - t) = D t * (t + τ) / (2 * t) := by
    field_simp
    ring
  have h0 : 0 ≤ D t * (t + τ) / (2 * t) := by positivity
  rw [h1] at tangent
  have h2 := pow_le_pow_left₀ h0 tangent 2
  rw [div_le_div_iff₀ ht hτ]
  have h3 : D t ^ 2 * τ ≤ (D t * (t + τ) / (2 * t)) ^ 2 * t := by
    have : (D t * (t + τ) / (2 * t)) ^ 2 * t - D t ^ 2 * τ
        = D t ^ 2 * (t - τ) ^ 2 / (4 * t) := by
      field_simp
      ring
    have h4 : 0 ≤ D t ^ 2 * (t - τ) ^ 2 / (4 * t) := by positivity
    linarith
  exact h3.trans (mul_le_mul_of_nonneg_right h2 ht.le)

/-- **Best time without a fixed margin.** For the variance `a + b τ² + c τ^m` the best time `t`
solves `b t² + (m - 1) c t^m = a`: act when the growing part of the variance, weighted by its
exponent minus one, has fallen to the part that does not grow. -/
theorem best_time_no_margin {a b c t τ : ℝ} {m : ℕ} (hb : 0 ≤ b) (hc : 0 ≤ c)
    (ht : 0 < t) (hτ : 0 < τ) (h : b * t ^ 2 + (m - 1) * (c * t ^ m) = a) :
    (a + b * t ^ 2 + c * t ^ m) / t ≤ (a + b * τ ^ 2 + c * τ ^ m) / τ := by
  obtain ⟨y, hy, rfl⟩ : ∃ y, 0 < y ∧ τ = y * t :=
    ⟨τ / t, div_pos hτ ht, by field_simp⟩
  have bern : 1 + (m : ℝ) * (y - 1) ≤ y ^ m := by
    have := one_add_mul_le_pow (a := y - 1) (by linarith) m
    simpa using this
  rw [div_le_div_iff₀ ht hτ, mul_pow, mul_pow, ← h]
  have hB : 0 ≤ b * t ^ 2 * (y - 1) ^ 2 := by positivity
  have hC : 0 ≤ c * t ^ m * (y ^ m - (1 + m * (y - 1))) :=
    mul_nonneg (by positivity) (by linarith)
  have key : 0 ≤ t * (b * t ^ 2 * (y - 1) ^ 2 + c * t ^ m * (y ^ m - (1 + m * (y - 1)))) := by
    positivity
  nlinarith [key]

/-- The standard deviation lies above its tangent. Here `s` and `r` are its values at `t` and
at `y * t`. -/
theorem std_tangent {a b c t y s r : ℝ} {m : ℕ} (hm : 2 ≤ m) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hc : 0 ≤ c) (ht : 0 < t) (hy : 0 < y) (hs : 0 < s) (hr : 0 ≤ r)
    (hs2 : s ^ 2 = a + b * t ^ 2 + c * t ^ m)
    (hr2 : r ^ 2 = a + b * (y * t) ^ 2 + c * (y * t) ^ m) :
    s + (2 * (b * t ^ 2) + m * (c * t ^ m)) / (2 * s) * (y - 1) ≤ r := by
  obtain ⟨p, hp, hp2, bern⟩ :
      ∃ p : ℝ, 0 < p ∧ p ^ 2 = y ^ m ∧ 1 + (m : ℝ) / 2 * (y - 1) ≤ p := by
    refine ⟨y ^ ((m : ℝ) / 2), Real.rpow_pos_of_pos hy _, ?_, ?_⟩
    · rw [← Real.rpow_natCast, ← Real.rpow_mul hy.le, ← Real.rpow_natCast]
      congr 1
      push_cast
      ring
    · have hm' : (1 : ℝ) ≤ (m : ℝ) / 2 := by
        have : (2 : ℝ) ≤ m := by exact_mod_cast hm
        linarith
      have := one_add_mul_self_le_rpow_one_add (s := y - 1) (by linarith) hm'
      simpa using this
  have hB : 0 ≤ b * t ^ 2 := by positivity
  have hC : 0 ≤ c * t ^ m := by positivity
  rw [mul_pow, mul_pow, ← hp2] at hr2
  set B := b * t ^ 2 with hBdef
  set C := c * t ^ m with hCdef
  have hr3 : r ^ 2 = a + B * y ^ 2 + C * p ^ 2 := by rw [hr2, hBdef, hCdef]; ring
  have cauchy : a + B * y + C * p ≤ s * r := by
    by_contra h
    have h1 := pow_lt_pow_left₀ (not_le.1 h) (mul_nonneg hs.le hr) two_ne_zero
    rw [mul_pow, hs2, hr3] at h1
    have h2 : 0 ≤ a * B * (y - 1) ^ 2 + a * C * (p - 1) ^ 2 + B * C * (y - p) ^ 2 := by
      positivity
    nlinarith [h1, h2]
  have hK : s + (2 * B + m * C) / (2 * s) * (y - 1)
      = (2 * s ^ 2 + (2 * B + m * C) * (y - 1)) / (2 * s) := by
    field_simp
  rw [hK, div_le_iff₀ (by positivity), hs2]
  have := mul_le_mul_of_nonneg_left bern hC
  nlinarith [this, cauchy]

/-- **Best time with a fixed margin.** For the required distance `n s + R` with the variance
`s² = a + b t² + c t^m` the best time solves `n (b t² + (m - 1) c t^m - a) = R s`. -/
theorem best_time_margin {a b c t y s r n R : ℝ} {m : ℕ} (hm : 2 ≤ m) (ha : 0 ≤ a)
    (hb : 0 ≤ b) (hc : 0 ≤ c) (ht : 0 < t) (hy : 0 < y) (hs : 0 < s) (hr : 0 ≤ r)
    (hn : 0 ≤ n) (hR : 0 ≤ R) (hs2 : s ^ 2 = a + b * t ^ 2 + c * t ^ m)
    (hr2 : r ^ 2 = a + b * (y * t) ^ 2 + c * (y * t) ^ m)
    (h : n * (b * t ^ 2 + (m - 1) * (c * t ^ m) - a) = R * s) :
    (n * s + R) ^ 2 / t ≤ (n * r + R) ^ 2 / (y * t) := by
  have h1 := mul_le_mul_of_nonneg_left
    (std_tangent hm ha hb hc ht hy hs hr hs2 hr2) hn
  have h2 : n * ((2 * (b * t ^ 2) + m * (c * t ^ m)) / (2 * s)) = (n * s + R) / 2 := by
    rw [← mul_div_assoc, div_eq_div_iff (by positivity) two_ne_zero]
    linear_combination 2 * h - 2 * n * hs2
  have h3 : (n * s + R) * (1 + y) / 2 ≤ n * r + R := by
    calc (n * s + R) * (1 + y) / 2
        = n * s + (n * s + R) / 2 * (y - 1) + R := by ring
      _ = n * (s + (2 * (b * t ^ 2) + m * (c * t ^ m)) / (2 * s) * (y - 1)) + R := by
        rw [← h2]; ring
      _ ≤ n * r + R := by linarith
  have hd : 0 ≤ n * s + R := by positivity
  have h4 := pow_le_pow_left₀ (by positivity) h3 2
  have h5 : (n * s + R) ^ 2 * y ≤ (n * r + R) ^ 2 := by
    nlinarith [mul_nonneg (sq_nonneg (n * s + R)) (sq_nonneg (y - 1))]
  rw [div_le_div_iff₀ ht (by positivity)]
  nlinarith [mul_le_mul_of_nonneg_right h5 ht.le]

/-- **Steady tracking.** If the variance falls as `r / (T - τ)`, where `T` is the time from the
start of an equivalent steady tracking to the closest approach, the best time is `T / 2`. -/
theorem best_time_tracking {r T τ : ℝ} (hr : 0 ≤ r) (h0 : 0 < τ) (h1 : τ < T) :
    r / (T - T / 2) / (T / 2) ≤ r / (T - τ) / τ := by
  have hT : 0 < T := h0.trans h1
  rw [div_div, div_div]
  refine div_le_div_of_nonneg_left hr (mul_pos (by linarith) h0) ?_
  nlinarith [sq_nonneg (T / 2 - τ)]

/-- Acting at `y` times the best time costs `(y + 1 / y) / 2` times the minimum when the error
grows in proportion to the time left. -/
theorem mistiming {a b t y : ℝ} (hb : 0 < b) (ht : 0 < t) (hy : 0 < y) (h : b * t ^ 2 = a) :
    (a + b * (y * t) ^ 2) / (y * t) = (y + 1 / y) / 2 * ((a + b * t ^ 2) / t) := by
  subst h
  field_simp
  ring

end StatsLab.AvoidanceTiming
