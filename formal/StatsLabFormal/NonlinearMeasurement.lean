/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

A linear update from a measurement with a neglected nonlinear remainder, of which only a
bound on the mean square is known: when it is guaranteed to help, and the best gain.
-/
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

/-!
# Guaranteed updates from a nonlinear measurement

A scalar measurement `z = ζ + r + v` of a quantity with error `ζ`, `E ζ² = p²`. The noise `v`
is independent with variance `R`. The remainder `r` satisfies `E r² ≤ b²` and may depend on
`ζ` in any way. For the gain `g` the largest possible mean-square error of `ζ - g z` is
`worst p b R g = (|1 - g| p + |g| b)² + g² R`.

* `second_moment_le`, `second_moment_attained`: that is the exact supremum, for finite
  ensembles.
* `no_gain_helps`: if `b ≥ p`, no gain guarantees an error below the prior one.
* `gain_optimal`: if `b < p`, `g = p (p - b) / ((p - b)² + R)` is the minimax gain as long as
  it is at most one, and `worst_gain` gives its value `p² R / ((p - b)² + R)`: the
  Kalman update with the noise variance `R` replaced by `R / (1 - b/p)²`.
* `gain_clipped`: otherwise the minimax gain is one.
* `improves`: for `b < p` the guaranteed error is strictly below the prior one, however large
  the noise. Nonlinearity, not noise, decides whether the measurement may be used.
-/

open Finset

namespace StatsLab.NonlinearMeasurement

/-- Largest mean-square error of `ζ - g z` over all remainders with `E r² ≤ b²`. -/
noncomputable def worst (p b R g : ℝ) : ℝ := (|1 - g| * p + |g| * b) ^ 2 + g ^ 2 * R

/-- Minimax gain when it does not exceed one. -/
noncomputable def gain (p b R : ℝ) : ℝ := p * (p - b) / ((p - b) ^ 2 + R)

/-- Minkowski's bound for a finite ensemble with weights `w`: whatever the dependence of `r`
on `z`, the error `(1 - g) z - g r` has mean square at most `(|1 - g| p + |g| b)²`. -/
theorem second_moment_le {ι : Type*} (s : Finset ι) (w z r : ι → ℝ) {p b : ℝ} (g : ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hp : 0 ≤ p) (hb : 0 ≤ b)
    (hz : ∑ i ∈ s, w i * z i ^ 2 ≤ p ^ 2) (hr : ∑ i ∈ s, w i * r i ^ 2 ≤ b ^ 2) :
    ∑ i ∈ s, w i * ((1 - g) * z i - g * r i) ^ 2 ≤ (|1 - g| * p + |g| * b) ^ 2 := by
  have hz0 : 0 ≤ ∑ i ∈ s, w i * z i ^ 2 :=
    sum_nonneg fun i hi => mul_nonneg (hw i hi) (sq_nonneg _)
  have hr0 : 0 ≤ ∑ i ∈ s, w i * r i ^ 2 :=
    sum_nonneg fun i hi => mul_nonneg (hw i hi) (sq_nonneg _)
  have cs : (∑ i ∈ s, w i * (z i * r i)) ^ 2
      ≤ (∑ i ∈ s, w i * z i ^ 2) * ∑ i ∈ s, w i * r i ^ 2 := by
    have h := sum_mul_sq_le_sq_mul_sq s (fun i => Real.sqrt (w i) * z i)
      (fun i => Real.sqrt (w i) * r i)
    have e1 : ∑ i ∈ s, Real.sqrt (w i) * z i * (Real.sqrt (w i) * r i)
        = ∑ i ∈ s, w i * (z i * r i) := sum_congr rfl fun i hi => by
      have := Real.mul_self_sqrt (hw i hi)
      calc _ = Real.sqrt (w i) * Real.sqrt (w i) * (z i * r i) := by ring
        _ = _ := by rw [this]
    have e2 (f : ι → ℝ) : ∑ i ∈ s, (Real.sqrt (w i) * f i) ^ 2 = ∑ i ∈ s, w i * f i ^ 2 :=
      sum_congr rfl fun i hi => by rw [mul_pow, Real.sq_sqrt (hw i hi)]
    rwa [e1, e2, e2] at h
  have cs2 : (∑ i ∈ s, w i * (z i * r i)) ^ 2 ≤ (p * b) ^ 2 := by
    rw [mul_pow]
    exact cs.trans (mul_le_mul hz hr hr0 (sq_nonneg p))
  have habs : |∑ i ∈ s, w i * (z i * r i)| ≤ p * b := abs_le_of_sq_le_sq cs2 (by positivity)
  have ex : ∑ i ∈ s, w i * ((1 - g) * z i - g * r i) ^ 2
      = (1 - g) ^ 2 * ∑ i ∈ s, w i * z i ^ 2 + g ^ 2 * ∑ i ∈ s, w i * r i ^ 2
        - 2 * ((1 - g) * g) * ∑ i ∈ s, w i * (z i * r i) := by
    rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  have hc : -(((1 - g) * g) * ∑ i ∈ s, w i * (z i * r i)) ≤ |1 - g| * |g| * (p * b) := by
    have h1 := neg_abs_le (((1 - g) * g) * ∑ i ∈ s, w i * (z i * r i))
    rw [abs_mul, abs_mul] at h1
    have h2 := mul_le_mul_of_nonneg_left habs (by positivity : 0 ≤ |1 - g| * |g|)
    linarith
  rw [ex]
  have q1 := mul_le_mul_of_nonneg_left hz (sq_nonneg (1 - g))
  have q2 := mul_le_mul_of_nonneg_left hr (sq_nonneg g)
  have a1 := sq_abs (1 - g)
  have a2 := sq_abs g
  nlinarith

/-- The bound is attained by a remainder proportional to `z`. -/
theorem second_moment_attained {ι : Type*} (s : Finset ι) (w z : ι → ℝ) {p b g : ℝ}
    (hp : 0 < p) (hg0 : 0 ≤ g) (hg1 : g ≤ 1) (hz : ∑ i ∈ s, w i * z i ^ 2 = p ^ 2) :
    ∑ i ∈ s, w i * (-(b / p) * z i) ^ 2 = b ^ 2 ∧
    ∑ i ∈ s, w i * ((1 - g) * z i - g * (-(b / p) * z i)) ^ 2
      = (|1 - g| * p + |g| * b) ^ 2 := by
  have h (c : ℝ) : ∑ i ∈ s, w i * (c * z i) ^ 2 = c ^ 2 * p ^ 2 := by
    rw [← hz, mul_sum]; exact sum_congr rfl fun i _ => by ring
  constructor
  · rw [h]; field_simp
  · have : ∀ i, (1 - g) * z i - g * (-(b / p) * z i) = ((1 - g) + g * (b / p)) * z i :=
      fun i => by ring
    simp only [this]
    rw [h, abs_of_nonneg (by linarith : (0 : ℝ) ≤ 1 - g), abs_of_nonneg hg0]
    field_simp

/-- **Threshold.** If the remainder may be as large as the prior error, no gain guarantees any
improvement, whatever the noise. -/
theorem no_gain_helps {p b R : ℝ} (hp : 0 ≤ p) (hb : p ≤ b) (hR : 0 ≤ R) (g : ℝ) :
    p ^ 2 ≤ worst p b R g := by
  have h1 : 1 ≤ |1 - g| + |g| := by
    have := abs_add_le (1 - g) g
    rwa [sub_add_cancel, abs_one] at this
  have h2 : p ≤ |1 - g| * p + |g| * b := by
    nlinarith [mul_le_mul_of_nonneg_left hb (abs_nonneg g), mul_le_mul_of_nonneg_right h1 hp]
  have h3 := pow_le_pow_left₀ hp h2 2
  have h4 : 0 ≤ g ^ 2 * R := by positivity
  unfold worst
  linarith

theorem worst_eq {p b R g : ℝ} (h0 : 0 ≤ g) (h1 : g ≤ 1) :
    worst p b R g = (p - g * (p - b)) ^ 2 + g ^ 2 * R := by
  rw [worst, abs_of_nonneg h0, abs_of_nonneg (by linarith : (0 : ℝ) ≤ 1 - g)]
  ring

/-- For every gain the cost is at least the quadratic it equals on `[0, 1]`. -/
theorem worst_ge {p b R : ℝ} (hb : 0 ≤ b) (hbp : b < p) (hR : 0 < R) (g : ℝ) :
    p ^ 2 * R / ((p - b) ^ 2 + R) ≤ worst p b R g := by
  have hd : 0 < (p - b) ^ 2 + R := by positivity
  have hq : (p - g * (p - b)) ^ 2 + g ^ 2 * R ≤ worst p b R g := by
    have h1 : |p - g * (p - b)| ≤ |1 - g| * p + |g| * b := by
      have e : p - g * (p - b) = (1 - g) * p + g * b := by ring
      rw [e]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul, abs_of_nonneg hb, abs_of_nonneg (hb.trans hbp.le)]
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
    rw [sq_abs] at h2
    unfold worst
    linarith
  refine le_trans ?_ hq
  rw [div_le_iff₀ hd]
  nlinarith [sq_nonneg (g * ((p - b) ^ 2 + R) - p * (p - b))]

/-- Guaranteed mean-square error of the minimax gain. -/
theorem worst_gain {p b R : ℝ} (hb : 0 ≤ b) (hbp : b < p) (hR : 0 < R)
    (h1 : gain p b R ≤ 1) : worst p b R (gain p b R) = p ^ 2 * R / ((p - b) ^ 2 + R) := by
  have hd : (0 : ℝ) < (p - b) ^ 2 + R := by positivity
  have h0 : 0 ≤ gain p b R := by
    unfold gain
    exact div_nonneg (mul_nonneg (by linarith) (by linarith)) hd.le
  rw [worst_eq h0 h1, gain]
  field_simp
  ring

/-- **Minimax gain.** No gain has a smaller guaranteed error. -/
theorem gain_optimal {p b R : ℝ} (hb : 0 ≤ b) (hbp : b < p) (hR : 0 < R)
    (h1 : gain p b R ≤ 1) (g : ℝ) : worst p b R (gain p b R) ≤ worst p b R g := by
  rw [worst_gain hb hbp hR h1]
  exact worst_ge hb hbp hR g

/-- When the formula exceeds one, the minimax gain is one. -/
theorem gain_clipped {p b R : ℝ} (hb : 0 ≤ b) (hbp : b < p) (hR : 0 < R)
    (h1 : 1 ≤ gain p b R) (g : ℝ) : worst p b R 1 ≤ worst p b R g := by
  have hd : (0 : ℝ) < (p - b) ^ 2 + R := by positivity
  rw [gain, le_div_iff₀ hd] at h1
  rcases le_total g 1 with hg | hg
  · rcases le_total 0 g with h0 | h0
    · rw [worst_eq zero_le_one le_rfl, worst_eq h0 hg]
      have hs : 0 ≤ (1 - g) * (p * (p - b) - ((p - b) ^ 2 + R)) :=
        mul_nonneg (by linarith) (by linarith)
      nlinarith [mul_nonneg (sq_nonneg (1 - g)) hd.le]
    · have hp : 0 < p := by linarith
      have hw : p ^ 2 ≤ worst p b R g := by
        rw [worst, abs_of_nonneg (by linarith : (0 : ℝ) ≤ 1 - g), abs_of_nonpos h0]
        have : p ≤ (1 - g) * p + -g * b := by
          nlinarith [mul_nonneg (neg_nonneg.mpr h0) hp.le, mul_nonneg (neg_nonneg.mpr h0) hb]
        have := pow_le_pow_left₀ hp.le this 2
        have : 0 ≤ g ^ 2 * R := by positivity
        linarith
      refine le_trans ?_ hw
      rw [worst_eq zero_le_one le_rfl]
      nlinarith
  · rw [worst, worst, abs_of_nonpos (by linarith : 1 - g ≤ 0), abs_of_nonneg (by linarith : 0 ≤ g)]
    simp only [sub_self, abs_zero, zero_mul, abs_one, one_mul, zero_add, one_pow]
    have h2 : b ≤ -(1 - g) * p + g * b := by nlinarith
    have h3 := pow_le_pow_left₀ hb h2 2
    have h4 : 0 ≤ (g ^ 2 - 1) * R := mul_nonneg (by nlinarith) hR.le
    linarith

/-- **Below the threshold the measurement always helps**, however large its noise. -/
theorem improves {p b R : ℝ} (hb : 0 ≤ b) (hbp : b < p) (hR : 0 < R)
    (h1 : gain p b R ≤ 1) : worst p b R (gain p b R) < p ^ 2 := by
  rw [worst_gain hb hbp hR h1]
  have hd : (0 : ℝ) < (p - b) ^ 2 + R := by positivity
  rw [div_lt_iff₀ hd]
  have : 0 < (p - b) ^ 2 := by have : 0 < p - b := by linarith
                               positivity
  nlinarith [mul_pos (by nlinarith : 0 < p ^ 2) this]

/-- Splitting bound behind the covariance bound: for every `s > 0`, whatever the relation of
`a` and `c`. Applied to `a = d ⬝ (I - K h) e` and `c = (d ⬝ K) r` and averaged, it bounds the
error variance in the direction `d` by `(1 + s) d U d' + (1 + 1/s) b (d ⬝ K)²`. -/
theorem split_bound {s : ℝ} (hs : 0 < s) (a c : ℝ) :
    (a - c) ^ 2 ≤ (1 + s) * a ^ 2 + (1 + 1 / s) * c ^ 2 := by
  have h : (1 + s) * a ^ 2 + (1 + 1 / s) * c ^ 2 - (a - c) ^ 2 = (s * a + c) ^ 2 / s := by
    field_simp
    ring
  have : 0 ≤ (s * a + c) ^ 2 / s := by positivity
  linarith

/-- The guaranteed error is that of a Kalman update with noise variance `R / (1 - b/p)²`. -/
theorem inflated_noise {p b R : ℝ} (hb : 0 ≤ b) (hbp : b < p) (hR : 0 < R) :
    p ^ 2 * R / ((p - b) ^ 2 + R)
      = p ^ 2 * (R / (1 - b / p) ^ 2) / (p ^ 2 + R / (1 - b / p) ^ 2) := by
  have hp : 0 < p := by linarith
  have h1 : p - b ≠ 0 := by linarith
  have h2 : 1 - b / p = (p - b) / p := by field_simp
  have hd : (p - b) ^ 2 + R ≠ 0 := by positivity
  rw [h2]
  field_simp

end StatsLab.NonlinearMeasurement
