/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

The rocket equation as the solution of the thrust equation, the closed form of a vertical
burn, optimal staging and the Oberth effect.
-/
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.Convex.Slope
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# Rocket equation, vertical burn and staging

Library functions backed by this file (`src/uncertis/engineering/aerospace/ascent.py`,
[EQ-AERO-ASC-006], [REF-SUTTON-BIBLARZ-2017]):

* `rocket_equation_delta_v(Isp, m0, mf) = Isp g₀ ln(m0 / mf)` is `deltaV`.
  `tsiolkovsky`: if the mass `m > 0` and the speed `v` satisfy the thrust equation
  `m v' = -vₑ m'` on `[0, T]`, then `v(T) - v(0) = vₑ ln(m(0) / m(T))`. `deltaV_add`: the
  increments of consecutive burns with the same exhaust speed add up, and `massRatio_eq`
  inverts the equation.
* `vertical_burn_closed_form(Isp, m0, mdot, t, g)` evaluates, with `x = ṁ t / m₀`,
  `v = -vₑ ln(1 - x) - g t` (`burnSpeed`) and
  `h = vₑ (m₀ / ṁ) ((1 - x) ln(1 - x) + x) - g t² / 2` (`burnAltitude`).
  `hasDerivAt_burnSpeed`, `burnSpeed_thrust`: `m(t) v'(t) = vₑ ṁ - m(t) g` with
  `m(t) = m₀ - ṁ t`; `hasDerivAt_burnAltitude`: `h' = v`; both vanish at `t = 0`, and
  `burnSpeed_unique`, `burnAltitude_unique` show that they are the only solutions of this
  initial value problem while `ṁ t < m₀`. `burnSpeed_burnout`: at burnout the speed is
  `deltaV vₑ m₀ m_f - g t_b`, the ideal increment minus the gravity loss.

**Staging** (not evaluated by the library; the ascent simulator takes the stages as given).
A stage of initial mass `m₀` carries the next stage (or the payload) of mass `p m₀`; of the
rest, the fraction `ε` is structure and `1 - ε` propellant, so its burnout mass is
`m₀ (ε + (1 - ε) p)` and its increment is `stageDeltaV vₑ ε p = -vₑ ln(ε + (1 - ε) p)`
(`deltaV_eq_stageDeltaV`). For `n` stages with the same `vₑ` and `ε` and overall payload
fraction `P = ∏ pᵢ`:

* `stageLog_convexOn`: `s ↦ ln(ε + (1 - ε) eˢ)` is convex, so (`equal_split_optimal`) the
  equal split `pᵢ = P^{1/n}` maximises the total increment (Jensen).
* `equalStaging_mono`: with the equal split, more stages never give less increment;
  `tendsto_equalStaging`: the increment tends to `(1 - ε) vₑ ln(1 / P)` as `n → ∞`, and
  `sum_stageDeltaV_le`: no split with any number of stages exceeds that limit.

Sources: Tsiolkovsky 1903; Sutton and Biblarz, *Rocket Propulsion Elements*, 9th ed. 2017,
ch. 4; Curtis, *Orbital Mechanics for Engineering Students*, 3rd ed. 2014, §11.3–11.6
(staging, the infinite-stage limit); Oberth 1929. Read status: citation only.

**Oberth effect.** `energy_gain`, `oberth`: an impulse `Δv` along the velocity raises the
specific energy `v²/2 - μ/r` by `v Δv + Δv²/2`, more at higher speed.
-/

open Real Set Filter Topology Finset

namespace StatsLab.Rocket

/-- Ideal velocity increment `vₑ ln(m₀ / m_f)`. -/
noncomputable def deltaV (ve m0 mf : ℝ) : ℝ := ve * log (m0 / mf)

/-- Two functions with the same derivative on `[0, T]` that agree at `0` agree on `[0, T]`. -/
lemma eqOn_of_hasDerivAt {f g f' : ℝ → ℝ} {T : ℝ}
    (hf : ∀ t ∈ Icc 0 T, HasDerivAt f (f' t) t) (hg : ∀ t ∈ Icc 0 T, HasDerivAt g (f' t) t)
    (h0 : f 0 = g 0) : ∀ t ∈ Icc 0 T, f t = g t := by
  have hd : ∀ t ∈ Icc 0 T, HasDerivAt (fun y => f y - g y) 0 t := fun t ht =>
    ((hf t ht).sub (hg t ht)).congr_deriv (sub_self _)
  have hc := constant_of_has_deriv_right_zero (f := fun y => f y - g y) (a := 0) (b := T)
    (fun t ht => (hd t ht).continuousAt.continuousWithinAt)
    (fun t ht => (hd t (Ico_subset_Icc_self ht)).hasDerivWithinAt)
  intro t ht
  have h1 : f t - g t = f 0 - g 0 := hc t ht
  linarith

/-- **Tsiolkovsky.** The thrust equation `m v' = -vₑ m'` integrates to
`v(T) - v(0) = vₑ ln(m(0) / m(T))`. -/
theorem tsiolkovsky {m v m' v' : ℝ → ℝ} {ve T : ℝ} (hT : 0 ≤ T)
    (hm : ∀ t ∈ Icc 0 T, 0 < m t)
    (hdm : ∀ t ∈ Icc 0 T, HasDerivAt m (m' t) t)
    (hdv : ∀ t ∈ Icc 0 T, HasDerivAt v (v' t) t)
    (hthrust : ∀ t ∈ Icc 0 T, m t * v' t = -(ve * m' t)) :
    v T - v 0 = deltaV ve (m 0) (m T) := by
  have hf : ∀ t ∈ Icc 0 T, HasDerivAt (fun y => v y + ve * log (m y)) 0 t := by
    intro t ht
    refine ((hdv t ht).add (((hdm t ht).log (hm t ht).ne').const_mul ve)).congr_deriv ?_
    have hv : v' t = -(ve * m' t) / m t := by
      rw [eq_div_iff (hm t ht).ne', mul_comm (v' t)]
      exact hthrust t ht
    rw [hv]
    ring
  have hg : ∀ t ∈ Icc 0 T, HasDerivAt (fun _ => v 0 + ve * log (m 0)) 0 t :=
    fun t _ => hasDerivAt_const t _
  have h : v T + ve * log (m T) = v 0 + ve * log (m 0) :=
    eqOn_of_hasDerivAt (f' := fun _ => 0) hf hg rfl T ⟨hT, le_rfl⟩
  rw [deltaV, log_div (hm 0 ⟨le_rfl, hT⟩).ne' (hm T ⟨hT, le_rfl⟩).ne']
  linarith

/-- Consecutive burns with the same exhaust speed: the increments add up. -/
theorem deltaV_add {ve m0 m1 m2 : ℝ} (h0 : 0 < m0) (h1 : 0 < m1) (h2 : 0 < m2) :
    deltaV ve m0 m1 + deltaV ve m1 m2 = deltaV ve m0 m2 := by
  rw [deltaV, deltaV, deltaV, log_div h0.ne' h1.ne', log_div h1.ne' h2.ne',
    log_div h0.ne' h2.ne']
  ring

/-- The mass ratio needed for an increment: `m₀ / m_f = exp(Δv / vₑ)`. -/
theorem massRatio_eq {ve m0 mf : ℝ} (hve : ve ≠ 0) (h0 : 0 < m0) (hf : 0 < mf) :
    m0 / mf = exp (deltaV ve m0 mf / ve) := by
  rw [deltaV, mul_div_cancel_left₀ _ hve, exp_log (div_pos h0 hf)]

/-! ### Vertical burn: `vertical_burn_closed_form` -/

/-- Speed of a vertical burn, `-vₑ ln(1 - ṁ t / m₀) - g t`. -/
noncomputable def burnSpeed (ve m0 mdot g t : ℝ) : ℝ :=
  -ve * log (1 - mdot * t / m0) - g * t

/-- Altitude of a vertical burn,
`vₑ (m₀ / ṁ) ((1 - x) ln(1 - x) + x) - g t² / 2` with `x = ṁ t / m₀`. -/
noncomputable def burnAltitude (ve m0 mdot g t : ℝ) : ℝ :=
  ve * (m0 / mdot) * ((1 - mdot * t / m0) * log (1 - mdot * t / m0) + mdot * t / m0)
    - g * t ^ 2 / 2

section VerticalBurn

variable {ve m0 mdot g : ℝ}

lemma one_sub_frac_pos {t : ℝ} (hm0 : 0 < m0) (ht : mdot * t < m0) :
    0 < 1 - mdot * t / m0 := by
  rw [sub_pos, div_lt_one hm0]
  exact ht

lemma hasDerivAt_one_sub_frac (t : ℝ) :
    HasDerivAt (fun y => 1 - mdot * y / m0) (-(mdot / m0)) t :=
  ((((hasDerivAt_id' t).const_mul mdot).div_const m0).const_sub 1).congr_deriv (by ring)

/-- The speed of `vertical_burn_closed_form` has derivative `vₑ ṁ / m(t) - g`. -/
theorem hasDerivAt_burnSpeed {t : ℝ} (hm0 : 0 < m0) (ht : mdot * t < m0) :
    HasDerivAt (burnSpeed ve m0 mdot g) (ve * mdot / (m0 - mdot * t) - g) t := by
  have hu := one_sub_frac_pos hm0 ht
  have h := (((hasDerivAt_one_sub_frac (mdot := mdot) (m0 := m0) t).log hu.ne').const_mul
    (-ve)).sub ((hasDerivAt_id' t).const_mul g)
  refine h.congr_deriv ?_
  have key : m0 - mdot * t = m0 * (1 - mdot * t / m0) := by
    rw [mul_sub, mul_one, mul_div_cancel₀ _ hm0.ne']
  rw [key, ← div_div]
  ring

/-- **Thrust equation.** `m(t) v'(t) = vₑ ṁ - m(t) g` for `m(t) = m₀ - ṁ t`. -/
theorem burnSpeed_thrust {t : ℝ} (hm0 : 0 < m0) (ht : mdot * t < m0) :
    (m0 - mdot * t) * deriv (burnSpeed ve m0 mdot g) t = ve * mdot - (m0 - mdot * t) * g := by
  have hden : m0 - mdot * t ≠ 0 := (sub_pos.2 ht).ne'
  rw [(hasDerivAt_burnSpeed hm0 ht).deriv, mul_sub, mul_div_cancel₀ _ hden]

/-- The altitude of `vertical_burn_closed_form` has derivative the speed. -/
theorem hasDerivAt_burnAltitude {t : ℝ} (hm0 : 0 < m0) (hmdot : mdot ≠ 0)
    (ht : mdot * t < m0) :
    HasDerivAt (burnAltitude ve m0 mdot g) (burnSpeed ve m0 mdot g t) t := by
  have hu := one_sub_frac_pos hm0 ht
  have hfr := hasDerivAt_one_sub_frac (mdot := mdot) (m0 := m0) t
  have hx : HasDerivAt (fun y => mdot * y / m0) (mdot / m0) t :=
    (((hasDerivAt_id' t).const_mul mdot).div_const m0).congr_deriv (by ring)
  have hp : HasDerivAt (fun y : ℝ => y ^ 2) (2 * t) t := by
    simpa using hasDerivAt_pow 2 t
  have h := (((hfr.mul (hfr.log hu.ne')).add hx).const_mul (ve * (m0 / mdot))).sub
    ((hp.const_mul g).div_const 2)
  refine h.congr_deriv ?_
  have hA : m0 / mdot * (mdot / m0) = 1 := by
    rw [div_mul_div_comm, mul_comm m0 mdot, div_self (mul_ne_zero hmdot hm0.ne')]
  have hB : (1 - mdot * t / m0) * (-(mdot / m0) / (1 - mdot * t / m0)) = -(mdot / m0) :=
    mul_div_cancel₀ _ hu.ne'
  rw [burnSpeed]
  linear_combination (ve * (m0 / mdot)) * hB + (-ve * log (1 - mdot * t / m0)) * hA

lemma mul_lt_of_mem_Icc {T t : ℝ} (hmdot : 0 ≤ mdot) (hT : mdot * T < m0) (ht : t ∈ Icc 0 T) :
    mdot * t < m0 :=
  lt_of_le_of_lt (mul_le_mul_of_nonneg_left ht.2 hmdot) hT

/-- The speed is the only solution of `v' = vₑ ṁ / (m₀ - ṁ t) - g`, `v(0) = 0`. -/
theorem burnSpeed_unique {T : ℝ} (hm0 : 0 < m0) (hmdot : 0 ≤ mdot) (hT : mdot * T < m0)
    {v : ℝ → ℝ} (hv : ∀ t ∈ Icc 0 T, HasDerivAt v (ve * mdot / (m0 - mdot * t) - g) t)
    (hv0 : v 0 = 0) : ∀ t ∈ Icc 0 T, v t = burnSpeed ve m0 mdot g t :=
  eqOn_of_hasDerivAt hv (fun t ht => hasDerivAt_burnSpeed hm0 (mul_lt_of_mem_Icc hmdot hT ht))
    (by simp [hv0, burnSpeed])

/-- The altitude is the only solution of `h' = v`, `h(0) = 0`. -/
theorem burnAltitude_unique {T : ℝ} (hm0 : 0 < m0) (hmdot : 0 < mdot) (hT : mdot * T < m0)
    {h : ℝ → ℝ} (hh : ∀ t ∈ Icc 0 T, HasDerivAt h (burnSpeed ve m0 mdot g t) t)
    (hh0 : h 0 = 0) : ∀ t ∈ Icc 0 T, h t = burnAltitude ve m0 mdot g t :=
  eqOn_of_hasDerivAt hh
    (fun t ht => hasDerivAt_burnAltitude hm0 hmdot.ne' (mul_lt_of_mem_Icc hmdot.le hT ht))
    (by simp [hh0, burnAltitude])

/-- **Gravity loss.** At burnout (`ṁ t_b = m₀ - m_f`) the speed is the ideal increment
minus `g t_b`. -/
theorem burnSpeed_burnout {mf tb : ℝ} (hm0 : 0 < m0) (hmf : 0 < mf)
    (htb : mdot * tb = m0 - mf) :
    burnSpeed ve m0 mdot g tb = deltaV ve m0 mf - g * tb := by
  have h1 : 1 - mdot * tb / m0 = mf / m0 := by
    rw [htb, sub_div, div_self hm0.ne']
    ring
  rw [burnSpeed, h1, deltaV, log_div hmf.ne' hm0.ne', log_div hm0.ne' hmf.ne']
  ring

end VerticalBurn

/-! ### Staging -/

/-- Increment of a stage with structural fraction `ε` carrying the payload fraction `p`. -/
noncomputable def stageDeltaV (ve ε p : ℝ) : ℝ := -ve * log (ε + (1 - ε) * p)

/-- The stage increment is the rocket equation with burnout mass `m₀ (p + ε (1 - p))`. -/
theorem deltaV_eq_stageDeltaV {ve ε p m0 : ℝ} (hm0 : 0 < m0) (hq : 0 < p + ε * (1 - p)) :
    deltaV ve m0 (m0 * (p + ε * (1 - p))) = stageDeltaV ve ε p := by
  have hq' : p + ε * (1 - p) = ε + (1 - ε) * p := by ring
  rw [deltaV, stageDeltaV, log_div hm0.ne' (mul_pos hm0 hq).ne', log_mul hm0.ne' hq.ne', hq']
  ring

/-- **Per-stage bound** `-vₑ ln(ε + (1 - ε) p) ≤ (1 - ε) vₑ ln(1 / p)` (concavity of `ln`). -/
theorem stageDeltaV_le {ve ε p : ℝ} (hve : 0 ≤ ve) (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) (hp : 0 < p) :
    stageDeltaV ve ε p ≤ -((1 - ε) * ve * log p) := by
  have h := strictConcaveOn_log_Ioi.concaveOn.2 (Set.mem_Ioi.2 one_pos)
    (Set.mem_Ioi.2 hp) hε0 (sub_nonneg.2 hε1) (by ring)
  simp only [smul_eq_mul, log_one, mul_zero, zero_add, mul_one] at h
  unfold stageDeltaV
  nlinarith [mul_le_mul_of_nonneg_left h hve]

/-- **No staging beats `(1 - ε) vₑ ln(1 / P)`**, whatever the number of stages and the split. -/
theorem sum_stageDeltaV_le {n : ℕ} {ve ε : ℝ} (p : Fin n → ℝ) (hve : 0 ≤ ve) (hε0 : 0 ≤ ε)
    (hε1 : ε ≤ 1) (hp : ∀ i, 0 < p i) :
    ∑ i, stageDeltaV ve ε (p i) ≤ -((1 - ε) * ve * log (∏ i, p i)) :=
  calc ∑ i, stageDeltaV ve ε (p i) ≤ ∑ i, -((1 - ε) * ve * log (p i)) :=
        sum_le_sum fun i _ => stageDeltaV_le hve hε0 hε1 (hp i)
    _ = -((1 - ε) * ve * log (∏ i, p i)) := by
        rw [log_prod (fun i _ => (hp i).ne'), sum_neg_distrib, mul_sum]

/-- `ln(ε + (1 - ε) eˢ)`; a stage with `p = eˢ` has increment `-vₑ` times this. -/
noncomputable def stageLog (ε s : ℝ) : ℝ := log (ε + (1 - ε) * exp s)

lemma stageLog_arg_pos {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1) (s : ℝ) :
    0 < ε + (1 - ε) * exp s :=
  add_pos_of_pos_of_nonneg hε0 (mul_nonneg (sub_nonneg.2 hε1) (exp_pos s).le)

lemma stageLog_zero (ε : ℝ) : stageLog ε 0 = 0 := by
  simp [stageLog]

lemma hasDerivAt_stageLog {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1) (s : ℝ) :
    HasDerivAt (stageLog ε) ((1 - ε) * exp s / (ε + (1 - ε) * exp s)) s :=
  (((hasDerivAt_exp s).const_mul (1 - ε)).const_add ε).log (stageLog_arg_pos hε0 hε1 s).ne'

/-- `s ↦ ln(ε + (1 - ε) eˢ)` is convex. -/
theorem stageLog_convexOn {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1) :
    ConvexOn ℝ univ (stageLog ε) := by
  have hd := hasDerivAt_stageLog hε0 hε1
  refine MonotoneOn.convexOn_of_deriv convex_univ
    (fun s _ => (hd s).continuousAt.continuousWithinAt)
    (fun s _ => (hd s).differentiableAt.differentiableWithinAt) ?_
  intro s _ t _ hst
  rw [(hd s).deriv, (hd t).deriv,
    div_le_div_iff₀ (stageLog_arg_pos hε0 hε1 s) (stageLog_arg_pos hε0 hε1 t)]
  have he := exp_le_exp.2 hst
  have hc : 0 ≤ (1 - ε) * ε := mul_nonneg (sub_nonneg.2 hε1) hε0.le
  nlinarith [mul_le_mul_of_nonneg_left he hc]

lemma stageLog_jensen {n : ℕ} (hn : 0 < n) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (s : Fin n → ℝ) : (n : ℝ) * stageLog ε ((∑ i, s i) / n) ≤ ∑ i, stageLog ε (s i) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hn0 : (n : ℝ) ≠ 0 := hn'.ne'
  have hw : ∑ _i : Fin n, (1 : ℝ) / n = 1 := by
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one_div_cancel hn0]
  have h := (stageLog_convexOn hε0 hε1).map_sum_le (t := univ) (w := fun _ => (1 : ℝ) / n)
    (p := s) (fun _ _ => div_nonneg zero_le_one hn'.le) hw (fun _ _ => mem_univ _)
  simp only [smul_eq_mul] at h
  rw [← mul_sum, ← mul_sum] at h
  have h2 : (1 : ℝ) / n * ∑ i, s i = (∑ i, s i) / n := by ring
  rw [h2] at h
  calc (n : ℝ) * stageLog ε ((∑ i, s i) / n)
      ≤ n * (1 / n * ∑ i, stageLog ε (s i)) := mul_le_mul_of_nonneg_left h hn'.le
    _ = ∑ i, stageLog ε (s i) := by rw [← mul_assoc, mul_one_div_cancel hn0, one_mul]

lemma stageDeltaV_eq_stageLog {ve ε p : ℝ} (hp : 0 < p) :
    stageDeltaV ve ε p = -ve * stageLog ε (log p) := by
  rw [stageDeltaV, stageLog, exp_log hp]

/-- **Equal split is optimal.** With the same `vₑ` and `ε` in every stage, the split
`pᵢ = P^{1/n}` gives the largest total increment for the overall payload fraction `P`. -/
theorem equal_split_optimal {n : ℕ} (hn : 0 < n) {ve ε : ℝ} (hve : 0 ≤ ve) (hε0 : 0 < ε)
    (hε1 : ε ≤ 1) (p : Fin n → ℝ) (hp : ∀ i, 0 < p i) :
    ∑ i, stageDeltaV ve ε (p i) ≤ n * stageDeltaV ve ε ((∏ i, p i) ^ (1 / (n : ℝ))) := by
  have hP : 0 < ∏ i, p i := prod_pos fun i _ => hp i
  have hroot : 0 < (∏ i, p i) ^ (1 / (n : ℝ)) := rpow_pos_of_pos hP _
  have hlog : log ((∏ i, p i) ^ (1 / (n : ℝ))) = (∑ i, log (p i)) / n := by
    rw [log_rpow hP, log_prod (fun i _ => (hp i).ne')]
    ring
  rw [stageDeltaV_eq_stageLog hroot, hlog,
    Finset.sum_congr rfl (fun i _ => stageDeltaV_eq_stageLog (ve := ve) (ε := ε) (hp i)),
    ← mul_sum]
  have h : (n : ℝ) * stageLog ε ((∑ i, log (p i)) / n) ≤ ∑ i, stageLog ε (log (p i)) :=
    stageLog_jensen hn hε0 hε1 (fun i => log (p i))
  nlinarith [mul_le_mul_of_nonneg_left h hve]

/-- Increment of `n` equal stages with overall payload fraction `P`. -/
noncomputable def equalStaging (ve ε P : ℝ) (n : ℕ) : ℝ :=
  n * stageDeltaV ve ε (P ^ (1 / (n : ℝ)))

lemma equalStaging_eq {ve ε P : ℝ} (hP : 0 < P) (n : ℕ) :
    equalStaging ve ε P n = -ve * (n * stageLog ε (log P / n)) := by
  rw [equalStaging, stageDeltaV_eq_stageLog (rpow_pos_of_pos hP _), log_rpow hP,
    show 1 / (n : ℝ) * log P = log P / n by ring]
  ring

/-- **More equal stages never hurt.** -/
theorem equalStaging_mono {ve ε P : ℝ} (hve : 0 ≤ ve) (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (hP0 : 0 < P) (hP1 : P < 1) {n m : ℕ} (hn : 0 < n) (hnm : n ≤ m) :
    equalStaging ve ε P n ≤ equalStaging ve ε P m := by
  have hS' : log P < 0 := log_neg hP0 hP1
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hnm' : (n : ℝ) ≤ m := Nat.cast_le.2 hnm
  have hm' : (0 : ℝ) < m := lt_of_lt_of_le hn' hnm'
  rw [equalStaging_eq hP0, equalStaging_eq hP0]
  generalize log P = S at hS' ⊢
  have hS0 : S ≠ 0 := hS'.ne
  have hn0 : (n : ℝ) ≠ 0 := hn'.ne'
  have hm0 : (m : ℝ) ≠ 0 := hm'.ne'
  have hx : S / n ≤ S / m := by
    rw [div_le_div_iff₀ hn' hm']
    nlinarith
  have hxn : S / n ≠ 0 := div_ne_zero hS0 hn0
  have hxm : S / m ≠ 0 := div_ne_zero hS0 hm0
  have hsec := (stageLog_convexOn hε0 hε1).secant_mono (mem_univ 0) (mem_univ (S / n))
    (mem_univ (S / m)) hxn hxm hx
  simp only [stageLog_zero, sub_zero] at hsec
  have en : (n : ℝ) * stageLog ε (S / n) = S * (stageLog ε (S / n) / (S / n)) := by
    rw [div_div_eq_mul_div, mul_div_assoc', mul_div_cancel_left₀ _ hS0, mul_comm]
  have em : (m : ℝ) * stageLog ε (S / m) = S * (stageLog ε (S / m) / (S / m)) := by
    rw [div_div_eq_mul_div, mul_div_assoc', mul_div_cancel_left₀ _ hS0, mul_comm]
  rw [en, em]
  have h := mul_le_mul_of_nonpos_left hsec hS'.le
  nlinarith [mul_le_mul_of_nonneg_left h hve]

/-- **Infinite-staging limit** `(1 - ε) vₑ ln(1 / P)`. -/
theorem tendsto_equalStaging {ve ε P : ℝ} (hε0 : 0 < ε) (hε1 : ε ≤ 1) (hP0 : 0 < P)
    (hP1 : P < 1) :
    Tendsto (equalStaging ve ε P) atTop (𝓝 (-((1 - ε) * ve * log P))) := by
  have hS : log P ≠ 0 := (log_neg hP0 hP1).ne
  have hd : HasDerivAt (stageLog ε) (1 - ε) 0 := by
    have h := hasDerivAt_stageLog hε0 hε1 0
    simp only [exp_zero, mul_one] at h
    rwa [show ε + (1 - ε) = 1 by ring, div_one] at h
  have hx : Tendsto (fun n : ℕ => log P / n) atTop (𝓝[≠] 0) := by
    refine tendsto_nhdsWithin_iff.2 ⟨tendsto_const_div_atTop_nhds_zero_nat _, ?_⟩
    filter_upwards [eventually_gt_atTop 0] with n hn
    exact Set.mem_compl_singleton_iff.2 (div_ne_zero hS (Nat.cast_pos.2 hn).ne')
  have hlim := (hd.tendsto_slope.comp hx).const_mul (-ve * log P)
  rw [show -ve * log P * (1 - ε) = -((1 - ε) * ve * log P) by ring] at hlim
  refine hlim.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hn0 : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
  rw [equalStaging_eq hP0]
  simp only [Function.comp_apply, slope_def_field, stageLog_zero, sub_zero]
  rw [div_div_eq_mul_div, mul_assoc, mul_div_cancel₀ _ hS]
  ring

/-! ### Oberth effect -/

/-- Energy gained from an impulse `Δv` along the velocity at speed `v`. -/
theorem energy_gain (v dv μ r : ℝ) :
    ((v + dv) ^ 2 / 2 - μ / r) - (v ^ 2 / 2 - μ / r) = v * dv + dv ^ 2 / 2 := by
  ring

/-- **Oberth effect.** The same impulse yields more specific energy at higher speed. -/
theorem oberth {v₁ v₂ dv μ r : ℝ} (h : v₁ < v₂) (hdv : 0 < dv) :
    ((v₁ + dv) ^ 2 / 2 - μ / r) - (v₁ ^ 2 / 2 - μ / r)
      < ((v₂ + dv) ^ 2 / 2 - μ / r) - (v₂ ^ 2 / 2 - μ / r) := by
  rw [energy_gain, energy_gain]
  nlinarith [mul_pos (sub_pos.2 h) hdv]

end StatsLab.Rocket
