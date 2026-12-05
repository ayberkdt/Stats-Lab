/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

ADR-0119, Decision 5: the hedged betting confidence sequence of the plug-in and
fixed bet rules is an interval, and the grid interval reported by
`uncertis.stats.inference.betting_confidence_sequence` contains it.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Order.Interval.Set.OrdConnected
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Monotonicity of the hedged capital

Observations `x t` lie in `[0, 1]` (the unit scale of the module). The bet sizes
`s t ≥ 0` do not depend on the candidate mean `m` (true for `"plug-in"`, whose size
uses the predictable variance of the data only, and for `"fixed"`, whose size is a
non-negative constant: `_check_bet_rule` refuses a negative one). They are truncated at
`c / m` upwards and at `c / (1 - m)` downwards, `0 ≤ c < 1` (`_caps`; the cap is
infinite where its denominator is zero). The capitals are

* `K⁺_T(m) = ∏_{t < T} (1 + min(s t, c/m) (x t - m))`,
* `K⁻_T(m) = ∏_{t < T} (1 - min(s t, c/(1-m)) (x t - m))`.

Results:

* `upCapital_antitoneOn`: `K⁺_T` is non-increasing on `[0, 1]`, and
  `downCapital_monotoneOn`: `K⁻_T` is non-decreasing; every factor is at least
  `1 - c > 0` (`upFactor_pos`).
* `confidenceSet_ordConnected`: the set of means not rejected by the hedged
  capital `max(θ K⁺, (1 - θ) K⁻) ≥ 1/α` is an interval.
* `confidenceSet_subset_Icc`: if `gL` is `0` or a grid point rejected by `K⁺`, and
  `gR` is `1` or a grid point rejected by `K⁻`, the confidence set lies in
  `[gL, gR]`. This is the claim of ADR-0119 that the reported interval contains
  the exact set "without any appeal to grid resolution". Intersecting such
  intervals over time keeps the inclusion for the intersected sets.

The theorems are about exact real arithmetic. The module compares
`log1p`-accumulated logarithms in floating point, so a capital within rounding
of the boundary may be classified differently; that is not covered here.
-/

namespace StatsLab.Betting

/-- Bet on values above `m`: `min s (c / m)` for `m > 0`, and `s` at `m = 0`. -/
noncomputable def upBet (s c m : ℝ) : ℝ := if 0 < m then min s (c / m) else s

/-- Bet on values below `m`: `min s (c / (1 - m))` for `m < 1`, and `s` at `m = 1`. -/
noncomputable def downBet (s c m : ℝ) : ℝ := if m < 1 then min s (c / (1 - m)) else s

variable {s c x m : ℝ}

lemma upBet_nonneg (hs : 0 ≤ s) (hc : 0 ≤ c) : 0 ≤ upBet s c m := by
  unfold upBet
  split_ifs with h
  · exact le_min hs (div_nonneg hc h.le)
  · exact hs

lemma upBet_le (s c m : ℝ) : upBet s c m ≤ s := by
  unfold upBet
  split_ifs
  · exact min_le_left _ _
  · exact le_rfl

lemma upBet_mul_le (hm : 0 < m) : upBet s c m * m ≤ c := by
  unfold upBet
  rw [if_pos hm]
  have hne : m ≠ 0 := hm.ne'
  calc min s (c / m) * m ≤ c / m * m := mul_le_mul_of_nonneg_right (min_le_right _ _) hm.le
    _ = c := by field_simp

/-- Every factor of `K⁺` is at least `1 - c`, hence positive when `c < 1`. -/
lemma upFactor_pos (hs : 0 ≤ s) (hc0 : 0 ≤ c) (hc1 : c < 1) (hx : 0 ≤ x) (hm : 0 ≤ m) :
    0 < 1 + upBet s c m * (x - m) := by
  rcases hm.lt_or_eq with hm | hm
  · have h1 : upBet s c m * m ≤ c := upBet_mul_le hm
    have h2 : 0 ≤ upBet s c m := upBet_nonneg hs hc0
    nlinarith [mul_nonneg h2 hx]
  · rw [← hm]
    have : upBet s c 0 = s := by simp [upBet]
    rw [this]
    nlinarith [mul_nonneg hs hx]

/-- The factor `1 + upBet s c m (x - m)` is non-increasing in `m ≥ 0`. -/
lemma upFactor_antitoneOn (hs : 0 ≤ s) (hc : 0 ≤ c) (hx : 0 ≤ x) :
    AntitoneOn (fun m => 1 + upBet s c m * (x - m)) (Set.Ici 0) := by
  intro m1 hm1 m2 hm2 hle
  simp only [Set.mem_Ici] at hm1 hm2
  show 1 + upBet s c m2 * (x - m2) ≤ 1 + upBet s c m1 * (x - m1)
  suffices h : upBet s c m2 * (x - m2) ≤ upBet s c m1 * (x - m1) by linarith
  rcases hm2.lt_or_eq with hm2' | hm2'
  · rcases hm1.lt_or_eq with hm1' | hm1'
    · have hb1 : upBet s c m1 = min s (c / m1) := if_pos hm1'
      have hb2 : upBet s c m2 = min s (c / m2) := if_pos hm2'
      rw [hb1, hb2]
      have hdiv : c / m2 ≤ c / m1 := div_le_div_of_nonneg_left hc hm1' hle
      have hmin : min s (c / m2) ≤ min s (c / m1) := min_le_min_left s hdiv
      have hnn2 : 0 ≤ min s (c / m2) := le_min hs (div_nonneg hc hm2'.le)
      have hnn1 : 0 ≤ min s (c / m1) := le_min hs (div_nonneg hc hm1'.le)
      by_cases hxm2 : m2 ≤ x
      · nlinarith [mul_le_mul_of_nonneg_right hmin (sub_nonneg.mpr hxm2),
          mul_le_mul_of_nonneg_left hle hnn1]
      · push Not at hxm2
        by_cases hxm1 : m1 ≤ x
        · nlinarith [mul_nonneg hnn1 (sub_nonneg.mpr hxm1),
            mul_nonneg hnn2 (sub_nonneg.mpr hxm2.le)]
        · push Not at hxm1
          have hm1ne : m1 ≠ 0 := hm1'.ne'
          have hm2ne : m2 ≠ 0 := hm2'.ne'
          have hq1 : c / m1 * m1 = c := by field_simp
          have hq2 : c / m2 * m2 = c := by field_simp
          have key : min s (c / m1) * (m1 - x) ≤ min s (c / m2) * (m2 - x) := by
            rw [min_mul_of_nonneg _ _ (by linarith : (0 : ℝ) ≤ m1 - x),
              min_mul_of_nonneg _ _ (by linarith : (0 : ℝ) ≤ m2 - x)]
            apply min_le_min
            · nlinarith
            · nlinarith [mul_le_mul_of_nonneg_right hdiv hx]
          nlinarith
    · have hb1 : upBet s c m1 = s := by rw [← hm1']; simp [upBet]
      rw [hb1]
      have hb2le := upBet_le s c m2
      have hb2nn : 0 ≤ upBet s c m2 := upBet_nonneg hs hc
      nlinarith [mul_le_mul_of_nonneg_right hb2le hx, mul_nonneg hb2nn hm2]
  · have : m1 = m2 := by linarith
    rw [this]

/-- The upward capital after `T` observations. -/
noncomputable def upCapital (s x : ℕ → ℝ) (c : ℝ) (T : ℕ) (m : ℝ) : ℝ :=
  ∏ t ∈ Finset.range T, (1 + upBet (s t) c m * (x t - m))

/-- The downward capital after `T` observations. -/
noncomputable def downCapital (s x : ℕ → ℝ) (c : ℝ) (T : ℕ) (m : ℝ) : ℝ :=
  ∏ t ∈ Finset.range T, (1 - downBet (s t) c m * (x t - m))

variable {sz obs : ℕ → ℝ}

lemma upCapital_pos (hs : ∀ t, 0 ≤ sz t) (hc0 : 0 ≤ c) (hc1 : c < 1) (hx : ∀ t, 0 ≤ obs t)
    (hm : 0 ≤ m) (T : ℕ) : 0 < upCapital sz obs c T m :=
  Finset.prod_pos fun t _ => upFactor_pos (hs t) hc0 hc1 (hx t) hm

/-- **`K⁺_T` is non-increasing in the candidate mean.** -/
theorem upCapital_antitoneOn (hs : ∀ t, 0 ≤ sz t) (hc0 : 0 ≤ c) (hc1 : c < 1)
    (hx : ∀ t, 0 ≤ obs t) (T : ℕ) : AntitoneOn (upCapital sz obs c T) (Set.Ici 0) := by
  induction T with
  | zero => intro a _ b _ _; simp [upCapital]
  | succ T ih =>
    intro a ha b hb hab
    simp only [upCapital, Finset.prod_range_succ]
    have hKb : 0 ≤ upCapital sz obs c T b := (upCapital_pos hs hc0 hc1 hx hb T).le
    have hfb : 0 ≤ 1 + upBet (sz T) c b * (obs T - b) := (upFactor_pos (hs T) hc0 hc1 (hx T) hb).le
    have hKa : 0 ≤ upCapital sz obs c T a := (upCapital_pos hs hc0 hc1 hx ha T).le
    exact mul_le_mul (ih ha hb hab) (upFactor_antitoneOn (hs T) hc0 (hx T) ha hb hab) hfb hKa

/-- The downward bet at `m` is the upward bet at `1 - m` on the reflected observation. -/
lemma downFactor_eq (s c x m : ℝ) :
    1 - downBet s c m * (x - m) = 1 + upBet s c (1 - m) * ((1 - x) - (1 - m)) := by
  have h : downBet s c m = upBet s c (1 - m) := by
    unfold downBet upBet
    by_cases hm : m < 1
    · rw [if_pos hm, if_pos (by linarith)]
    · rw [if_neg hm, if_neg (by linarith)]
  rw [h]
  ring

/-- **`K⁻_T` is non-decreasing in the candidate mean** on `[0, 1]`. -/
theorem downCapital_monotoneOn (hs : ∀ t, 0 ≤ sz t) (hc0 : 0 ≤ c) (hc1 : c < 1)
    (hx : ∀ t, obs t ≤ 1) (T : ℕ) : MonotoneOn (downCapital sz obs c T) (Set.Iic 1) := by
  have hrefl : ∀ m, downCapital sz obs c T m = upCapital sz (fun t => 1 - obs t) c T (1 - m) := by
    intro m
    unfold downCapital upCapital
    exact Finset.prod_congr rfl fun t _ => downFactor_eq (sz t) c (obs t) m
  intro a ha b hb hab
  simp only [Set.mem_Iic] at ha hb
  rw [hrefl a, hrefl b]
  have h := upCapital_antitoneOn hs hc0 hc1 (obs := fun t => 1 - obs t)
    (fun t => by linarith [hx t]) T
  exact h (Set.mem_Ici.mpr (by linarith : (0 : ℝ) ≤ 1 - b))
    (Set.mem_Ici.mpr (by linarith : (0 : ℝ) ≤ 1 - a)) (by linarith)

/-! ## The confidence set and the grid interval -/

/-- Means in `[0, 1]` not rejected by the hedged capital `max(θ K⁺, (1 - θ) K⁻) ≥ 1/α`. -/
def confidenceSet (θ α : ℝ) (Kp Km : ℝ → ℝ) : Set ℝ :=
  {m | m ∈ Set.Icc (0 : ℝ) 1 ∧ θ * Kp m < 1 / α ∧ (1 - θ) * Km m < 1 / α}

variable {θ α : ℝ} {Kp Km : ℝ → ℝ}

/-- **The confidence set is an interval** when `Kp` is non-increasing and `Km`
non-decreasing on `[0, 1]` and `0 ≤ θ ≤ 1`. -/
theorem confidenceSet_ordConnected (hKp : AntitoneOn Kp (Set.Icc 0 1))
    (hKm : MonotoneOn Km (Set.Icc 0 1)) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) :
    (confidenceSet θ α Kp Km).OrdConnected := by
  refine ⟨fun a ha b hb m hm => ?_⟩
  obtain ⟨haI, ha1, -⟩ := ha
  obtain ⟨hbI, -, hb2⟩ := hb
  have hmI : m ∈ Set.Icc (0 : ℝ) 1 := ⟨haI.1.trans hm.1, hm.2.trans hbI.2⟩
  refine ⟨hmI, ?_, ?_⟩
  · calc θ * Kp m ≤ θ * Kp a := mul_le_mul_of_nonneg_left (hKp haI hmI hm.1) hθ0
      _ < 1 / α := ha1
  · calc (1 - θ) * Km m ≤ (1 - θ) * Km b :=
        mul_le_mul_of_nonneg_left (hKm hmI hbI hm.2) (by linarith)
      _ < 1 / α := hb2

/-- A grid point rejected by `Kp` is a strict lower bound of the confidence set. -/
theorem lt_of_rejected_up (hKp : AntitoneOn Kp (Set.Icc 0 1)) (hθ0 : 0 ≤ θ) {g : ℝ}
    (hg : g ∈ Set.Icc (0 : ℝ) 1) (hrej : 1 / α ≤ θ * Kp g) :
    ∀ m ∈ confidenceSet θ α Kp Km, g < m := by
  rintro m ⟨hmI, hm1, -⟩
  by_contra hle
  push Not at hle
  have := mul_le_mul_of_nonneg_left (hKp hmI hg hle) hθ0
  linarith

/-- A grid point rejected by `Km` is a strict upper bound of the confidence set. -/
theorem gt_of_rejected_down (hKm : MonotoneOn Km (Set.Icc 0 1)) (hθ1 : θ ≤ 1) {g : ℝ}
    (hg : g ∈ Set.Icc (0 : ℝ) 1) (hrej : 1 / α ≤ (1 - θ) * Km g) :
    ∀ m ∈ confidenceSet θ α Kp Km, m < g := by
  rintro m ⟨hmI, -, hm2⟩
  by_contra hle
  push Not at hle
  have := mul_le_mul_of_nonneg_left (hKm hg hmI hle) (by linarith : (0 : ℝ) ≤ 1 - θ)
  linarith

/-- **Grid enclosure.** The reported interval `[gL, gR]` contains the confidence set when
`gL` is `0` or rejected by `Kp` and `gR` is `1` or rejected by `Km` (the choice made by
`_hedged_sequence`: largest grid index rejected by `K⁺`, smallest rejected by `K⁻`). -/
theorem confidenceSet_subset_Icc (hKp : AntitoneOn Kp (Set.Icc 0 1))
    (hKm : MonotoneOn Km (Set.Icc 0 1)) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) {gL gR : ℝ}
    (hL : gL = 0 ∨ (gL ∈ Set.Icc (0 : ℝ) 1 ∧ 1 / α ≤ θ * Kp gL))
    (hR : gR = 1 ∨ (gR ∈ Set.Icc (0 : ℝ) 1 ∧ 1 / α ≤ (1 - θ) * Km gR)) :
    confidenceSet θ α Kp Km ⊆ Set.Icc gL gR := by
  intro m hm
  refine ⟨?_, ?_⟩
  · rcases hL with rfl | ⟨hg, hrej⟩
    · exact hm.1.1
    · exact (lt_of_rejected_up hKp hθ0 hg hrej m hm).le
  · rcases hR with rfl | ⟨hg, hrej⟩
    · exact hm.1.2
    · exact (gt_of_rejected_down hKm hθ1 hg hrej m hm).le

/-- **End to end for the plug-in and fixed rules.** With sizes `sz t ≥ 0` independent of
`m`, observations in `[0, 1]`, `0 ≤ c < 1` and `0 ≤ θ ≤ 1`, the confidence set at time `T`
built from the true capitals is an interval and lies in every grid interval chosen as in
`confidenceSet_subset_Icc`. -/
theorem hedged_sequence_valid (hs : ∀ t, 0 ≤ sz t) (hc0 : 0 ≤ c) (hc1 : c < 1)
    (hx0 : ∀ t, 0 ≤ obs t) (hx1 : ∀ t, obs t ≤ 1) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (T : ℕ)
    {gL gR : ℝ}
    (hL : gL = 0 ∨ (gL ∈ Set.Icc (0 : ℝ) 1 ∧ 1 / α ≤ θ * upCapital sz obs c T gL))
    (hR : gR = 1 ∨ (gR ∈ Set.Icc (0 : ℝ) 1 ∧ 1 / α ≤ (1 - θ) * downCapital sz obs c T gR)) :
    (confidenceSet θ α (upCapital sz obs c T) (downCapital sz obs c T)).OrdConnected ∧
      confidenceSet θ α (upCapital sz obs c T) (downCapital sz obs c T) ⊆ Set.Icc gL gR := by
  have hKp : AntitoneOn (upCapital sz obs c T) (Set.Icc 0 1) :=
    (upCapital_antitoneOn hs hc0 hc1 hx0 T).mono fun m hm => hm.1
  have hKm : MonotoneOn (downCapital sz obs c T) (Set.Icc 0 1) :=
    (downCapital_monotoneOn hs hc0 hc1 hx1 T).mono fun m hm => hm.2
  exact ⟨confidenceSet_ordConnected hKp hKm hθ0 hθ1,
    confidenceSet_subset_Icc hKp hKm hθ0 hθ1 hL hR⟩

end StatsLab.Betting
