/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

When to correct an unstable orbit: the interval of least correction cost per unit time,
for any mixture of navigation, execution and process noise.
-/
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# The best interval between station-keeping manoeuvres

Along the unstable direction `x' = Λ x + noise`. Let `u = Λ τ` be the interval in e-folding
times. The mean-square correction is `a e^{2u} + b` with `|b| ≤ a` (`mix_ratio`), so the squared
cost per unit time is proportional to `cost β u = (e^{2u} + β) / u²` with `β = b / a ∈ [-1, 1]`.

* `cost_min`: a root `v ≥ 1/2` of `v = 1 + β e^{-2v}` is the global minimiser on `u > 0`.
* `window`: that root lies in `[0.79, 1.11]` for every `β ∈ [-1, 1]`.
* `one_efold_regret`: correcting once per e-folding time costs at most 4 % more in the square,
  so at most 2 % more, than the best interval, without knowing the noise mixture.
* `schedule_floor`: with a growth rate that varies along the orbit no schedule costs less than
  one manoeuvre per `v` units of accumulated growth.
* `exec_shortens`: a proportional execution error only shortens the best interval;
  `exec_fixed_point`, `exec_diverges`: the error stays bounded only if `η² e^{2u} < 1`.
* `filtered_correction`, `filtered_rate_floor`: with a filter that fuses equal fixes the
  correction is `2 σ sinh u`, so the rate never falls below `2 σ Λ`.
-/

open Real Set

namespace StatsLab.StationKeeping

/-- Squared correction cost per unit time, up to a factor. -/
noncomputable def cost (β u : ℝ) : ℝ := (exp (2 * u) + β) / u ^ 2

/-- Navigation variance `s`, unstable process noise `D`, fixed execution variance `f`: the
mean-square correction is `(s + D + f) e^{2u} + (s - D)` and its ratio lies in `[-1, 1]`. -/
theorem mix_ratio {s D f : ℝ} (hs : 0 ≤ s) (hD : 0 ≤ D) (hf : 0 ≤ f) (h : 0 < s + D + f) :
    -1 ≤ (s - D) / (s + D + f) ∧ (s - D) / (s + D + f) ≤ 1 := by
  rw [le_div_iff₀ h, div_le_iff₀ h]
  constructor <;> linarith

/-- `(u - 1) e^{2u}` increases on `[1/2, ∞)`. -/
theorem slope_mono {u v : ℝ} (hu : 1 / 2 ≤ u) (huv : u ≤ v) :
    (u - 1) * exp (2 * u) ≤ (v - 1) * exp (2 * v) := by
  have hE : 0 < exp (2 * v) := exp_pos _
  have key : exp (2 * u) = exp (2 * v) * exp (-(2 * (v - u))) := by
    rw [← exp_add]; ring_nf
  have h1 : -(2 * (v - u)) + 1 ≤ exp (-(2 * (v - u))) := add_one_le_exp _
  have h2 : exp (-(2 * (v - u))) ≤ 1 := exp_le_one_iff.mpr (by linarith)
  have h3 : (u - 1) * exp (-(2 * (v - u))) ≤ v - 1 := by
    rcases le_total u 1 with hu1 | hu1
    · have : (1 - u) * (-(2 * (v - u)) + 1) ≤ (1 - u) * exp (-(2 * (v - u))) :=
        mul_le_mul_of_nonneg_left h1 (by linarith)
      nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ v - u) (by linarith : (0 : ℝ) ≤ 2 * u - 1)]
    · have : (u - 1) * exp (-(2 * (v - u))) ≤ (u - 1) * 1 :=
        mul_le_mul_of_nonneg_left h2 (by linarith)
      linarith
  calc (u - 1) * exp (2 * u) = exp (2 * v) * ((u - 1) * exp (-(2 * (v - u)))) := by
        rw [key]; ring
    _ ≤ exp (2 * v) * (v - 1) := mul_le_mul_of_nonneg_left h3 hE.le
    _ = (v - 1) * exp (2 * v) := by ring

/-- Before the root the cost falls: `(u - 1) e^{2u} ≤ β` for `0 ≤ u ≤ v`. -/
theorem slope_le {β u v : ℝ} (hβ : -1 ≤ β) (hv : (v - 1) * exp (2 * v) = β)
    (hu : 0 ≤ u) (huv : u ≤ v) : (u - 1) * exp (2 * u) ≤ β := by
  rcases le_total u (1 / 2) with h | h
  · have h1 : 2 * u + 1 ≤ exp (2 * u) := add_one_le_exp _
    have h2 : (1 - u) * (2 * u + 1) ≤ (1 - u) * exp (2 * u) :=
      mul_le_mul_of_nonneg_left h1 (by linarith)
    nlinarith [mul_nonneg hu (by linarith : (0 : ℝ) ≤ 1 - 2 * u)]
  · rw [← hv]; exact slope_mono h huv

theorem hasDerivAt_cost {β u : ℝ} (hu : u ≠ 0) :
    HasDerivAt (cost β) (2 * ((u - 1) * exp (2 * u) - β) / u ^ 3) u := by
  have h1 : HasDerivAt (fun x : ℝ => exp (2 * x) + β) (exp (2 * u) * 2) u := by
    have h : HasDerivAt (fun x : ℝ => 2 * x) 2 u := by
      simpa using (hasDerivAt_id u).const_mul (2 : ℝ)
    exact h.exp.add_const β
  have h2 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * u) u := by simpa using hasDerivAt_pow 2 u
  have h3 := h1.div h2 (pow_ne_zero 2 hu)
  have e : (exp (2 * u) * 2 * u ^ 2 - (exp (2 * u) + β) * (2 * u)) / (u ^ 2) ^ 2
      = 2 * ((u - 1) * exp (2 * u) - β) / u ^ 3 := by
    field_simp
    ring
  rw [← e]
  exact h3

/-- **Best interval.** The root `v ≥ 1/2` of `(v - 1) e^{2v} = β`, that is
`v = 1 + β e^{-2v}`, minimises the cost per unit time over all intervals. -/
theorem cost_min {β u v : ℝ} (hβ : -1 ≤ β) (hv2 : 1 / 2 ≤ v)
    (hv : (v - 1) * exp (2 * v) = β) (hu : 0 < u) : cost β v ≤ cost β u := by
  rcases le_total u v with huv | huv
  · have hne : ∀ x ∈ Icc u v, x ≠ 0 := fun x hx => (lt_of_lt_of_le hu hx.1).ne'
    have anti : AntitoneOn (cost β) (Icc u v) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc u v)
        (fun x hx => (hasDerivAt_cost (hne x hx)).continuousAt.continuousWithinAt)
        (fun x hx => (hasDerivAt_cost (hne x (interior_subset hx))).differentiableAt
          |>.differentiableWithinAt) ?_
      intro x hx
      have hx' := interior_subset hx
      have hx0 : 0 < x := lt_of_lt_of_le hu hx'.1
      rw [(hasDerivAt_cost hx0.ne').deriv]
      have := slope_le hβ hv hx0.le hx'.2
      exact div_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)
    exact anti (left_mem_Icc.mpr huv) (right_mem_Icc.mpr huv) huv
  · have hv0 : 0 < v := by linarith
    have hne : ∀ x ∈ Icc v u, x ≠ 0 := fun x hx => (lt_of_lt_of_le hv0 hx.1).ne'
    have mono : MonotoneOn (cost β) (Icc v u) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc v u)
        (fun x hx => (hasDerivAt_cost (hne x hx)).continuousAt.continuousWithinAt)
        (fun x hx => (hasDerivAt_cost (hne x (interior_subset hx))).differentiableAt
          |>.differentiableWithinAt) ?_
      intro x hx
      have hx' := interior_subset hx
      have hx0 : 0 < x := lt_of_lt_of_le hv0 hx'.1
      rw [(hasDerivAt_cost hx0.ne').deriv]
      have := slope_mono hv2 hx'.1
      exact div_nonneg (by linarith) (by positivity)
    exact mono (left_mem_Icc.mpr huv) (right_mem_Icc.mpr huv) huv

/-- The root exists for every noise mixture. -/
theorem root_exists {β : ℝ} (h1 : -1 ≤ β) (h2 : β ≤ 1) :
    ∃ v, 1 / 2 ≤ v ∧ (v - 1) * exp (2 * v) = β := by
  have hc : ContinuousOn (fun v : ℝ => (v - 1) * exp (2 * v)) (Icc (1 / 2) 2) := by fun_prop
  have lo : (1 / 2 - 1) * exp (2 * (1 / 2)) ≤ β := by
    have : (2 : ℝ) ≤ exp (2 * (1 / 2)) := by
      have := add_one_le_exp (2 * (1 / 2) : ℝ); linarith
    linarith
  have hi : β ≤ (2 - 1) * exp (2 * 2) := by
    have := add_one_le_exp (2 * 2 : ℝ); linarith
  obtain ⟨v, hv, e⟩ := intermediate_value_Icc (by norm_num : (1 / 2 : ℝ) ≤ 2) hc ⟨lo, hi⟩
  exact ⟨v, hv.1, e⟩

/-- **Universal window.** Whatever the noise mixture, the best interval lies between 0.79 and
1.11 e-folding times. -/
theorem window {β v : ℝ} (h1 : -1 ≤ β) (h2 : β ≤ 1) (hv2 : 1 / 2 ≤ v)
    (hv : (v - 1) * exp (2 * v) = β) : 0.79 ≤ v ∧ v ≤ 1.11 := by
  have e1 : (2.7182818283 : ℝ) < exp 1 := exp_one_gt_d9
  constructor
  · by_contra h
    rw [not_le] at h
    have m := slope_mono hv2 h.le
    have q : (1.332 : ℝ) ≤ exp 0.29 := by
      have := quadratic_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 0.29)
      norm_num at this ⊢; linarith
    have e : exp (2 * 0.79 : ℝ) = exp 1 * (exp 0.29 * exp 0.29) := by
      rw [← exp_add, ← exp_add]; norm_num
    have q2 : (1.774 : ℝ) ≤ exp 0.29 * exp 0.29 := by nlinarith
    have : (4.8 : ℝ) ≤ exp (2 * 0.79) := by rw [e]; nlinarith
    linarith
  · by_contra h
    rw [not_le] at h
    have m := slope_mono (by norm_num : (1 / 2 : ℝ) ≤ 1.11) h.le
    have q : (1.244 : ℝ) ≤ exp 0.22 := by
      have := quadratic_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 0.22)
      norm_num at this ⊢; linarith
    have e : exp (2 * 1.11 : ℝ) = exp 1 * exp 1 * exp 0.22 := by
      rw [← exp_add, ← exp_add]; norm_num
    have q2 : (7.38 : ℝ) ≤ exp 1 * exp 1 := by nlinarith
    have : (9.1 : ℝ) < exp (2 * 1.11) := by rw [e]; nlinarith
    linarith

/-- **One correction per e-folding time.** For every noise mixture the squared cost of the
interval `u = 1` is within 4 % of the least possible one (the cost itself within 2 %). -/
theorem one_efold_regret {β u : ℝ} (h1 : -1 ≤ β) (h2 : β ≤ 1) (hu : 0 < u) :
    cost β 1 ≤ 1.04 * cost β u := by
  obtain ⟨v, hv2, hv⟩ := root_exists h1 h2
  obtain ⟨w1, w2⟩ := window h1 h2 hv2 hv
  have hmin := cost_min h1 hv2 hv hu
  have hv0 : 0 < v := by linarith
  have hE : 0 < exp (2 * v) := exp_pos _
  have hcv : cost β v = exp (2 * v) / v := by
    rw [cost, ← hv]; field_simp; ring
  have hc1 : cost β 1 = exp (2 * v) * (exp (2 * (1 - v)) + (v - 1)) := by
    have : exp (2 * 1) = exp (2 * v) * exp (2 * (1 - v)) := by rw [← exp_add]; ring_nf
    rw [cost, this, ← hv]; ring
  have hx : |2 * (1 - v)| ≤ 1 := by rw [abs_le]; constructor <;> linarith
  have hb := (abs_le.mp (exp_bound hx (by norm_num : 0 < 4))).2
  have h4 : |2 * (1 - v)| ^ 4 = (2 * (1 - v)) ^ 4 := by
    rw [← abs_pow, abs_of_nonneg (by positivity)]
  rw [h4] at hb
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at hb
  norm_num at hb
  have key : v * (exp (2 * (1 - v)) + (v - 1)) ≤ 1.04 := by
    set d := 1 - v with hd
    have hvd : v = 1 - d := by rw [hd]; ring
    have d1 : -0.11 ≤ d := by linarith
    have d2 : d ≤ 0.21 := by linarith
    have hup : exp (2 * d) ≤ 1 + 2 * d + 2 * d ^ 2 + 4 / 3 * d ^ 3 + 5 / 6 * d ^ 4 := by
      nlinarith [hb]
    have : v * (exp (2 * d) + (v - 1))
        ≤ v * (1 + 2 * d + 2 * d ^ 2 + 4 / 3 * d ^ 3 + 5 / 6 * d ^ 4 + (v - 1)) :=
      mul_le_mul_of_nonneg_left (by linarith) hv0.le
    refine this.trans ?_
    rw [hvd]
    have p1 : 0 ≤ (d + 0.11) * (0.21 - d) := mul_nonneg (by linarith) (by linarith)
    nlinarith [mul_nonneg p1 (sq_nonneg d), mul_nonneg p1 (by linarith : (0 : ℝ) ≤ d + 0.11),
      sq_nonneg d, sq_nonneg (d ^ 2)]
  have : cost β 1 ≤ 1.04 * cost β v := by
    rw [hc1, hcv, mul_div_assoc', le_div_iff₀ hv0]
    nlinarith [mul_le_mul_of_nonneg_left key hE.le]
  linarith

/-- **No schedule beats the floor.** Let the growth rate vary along the orbit and let `u i` be
the accumulated growth, the integral of the rate, between consecutive manoeuvres. Whatever the
manoeuvre times, the corrections add up to at least the best cost per unit of accumulated
growth times the total growth. -/
theorem schedule_floor {ι : Type*} (S : Finset ι) (u : ι → ℝ) {β v : ℝ} (hβ : -1 ≤ β)
    (hv2 : 1 / 2 ≤ v) (hv : (v - 1) * exp (2 * v) = β) (hu : ∀ i ∈ S, 0 < u i) :
    Real.sqrt (cost β v) * ∑ i ∈ S, u i ≤ ∑ i ∈ S, Real.sqrt (exp (2 * u i) + β) := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i hi => ?_
  have hi0 := hu i hi
  have h := Real.sqrt_le_sqrt (cost_min hβ hv2 hv hi0)
  have e : Real.sqrt (cost β (u i)) * u i = Real.sqrt (exp (2 * u i) + β) := by
    rw [cost, Real.sqrt_div' _ (sq_nonneg _), Real.sqrt_sq hi0.le]
    field_simp
  calc Real.sqrt (cost β v) * u i ≤ Real.sqrt (cost β (u i)) * u i :=
        mul_le_mul_of_nonneg_right h hi0.le
    _ = _ := e

/-- The floor is attained when the growth between manoeuvres is always `v`. -/
theorem schedule_floor_attained {ι : Type*} (S : Finset ι) {β v : ℝ} (hv0 : 0 < v) :
    Real.sqrt (cost β v) * ∑ _i ∈ S, v = ∑ _i ∈ S, Real.sqrt (exp (2 * v) + β) := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [cost, Real.sqrt_div' _ (sq_nonneg _), Real.sqrt_sq hv0.le]
  field_simp

/-- Squared cost with a proportional execution error of standard deviation `η`. -/
noncomputable def execCost (β η u : ℝ) : ℝ := cost β u / (1 - η ^ 2 * exp (2 * u))

/-- An execution error never makes a longer interval better than the error-free best one. -/
theorem exec_shortens {β η u v : ℝ} (hβ : -1 ≤ β) (hv2 : 1 / 2 ≤ v)
    (hv : (v - 1) * exp (2 * v) = β) (huv : v ≤ u) (hη : η ^ 2 * exp (2 * u) < 1) :
    execCost β η v ≤ execCost β η u := by
  have hv0 : 0 < v := by linarith
  have hE : exp (2 * v) ≤ exp (2 * u) := exp_le_exp.mpr (by linarith)
  have h1 : η ^ 2 * exp (2 * v) ≤ η ^ 2 * exp (2 * u) :=
    mul_le_mul_of_nonneg_left hE (sq_nonneg η)
  have h0 : 0 ≤ cost β u := by
    have h := cost_min hβ hv2 hv (lt_of_lt_of_le hv0 huv)
    have hcv : cost β v = exp (2 * v) / v := by
      rw [cost, ← hv]; field_simp; ring
    have : 0 ≤ exp (2 * v) / v := by positivity
    linarith
  exact div_le_div₀ h0 (cost_min hβ hv2 hv (lt_of_lt_of_le hv0 huv)) (by linarith) (by linarith)

/-- Steady mean-square correction: `V = E (s + η² V) + s` has the one solution
`s (1 + E) / (1 - η² E)`. -/
theorem exec_fixed_point {s E η V : ℝ} (h : η ^ 2 * E < 1) :
    V = E * (s + η ^ 2 * V) + s ↔ V = s * (1 + E) / (1 - η ^ 2 * E) := by
  have hd : 1 - η ^ 2 * E ≠ 0 := by linarith
  rw [eq_div_iff hd]
  constructor <;> intro hV <;> linarith

/-- If `η² E ≥ 1` the mean-square correction grows without bound. -/
theorem exec_diverges {s E η : ℝ} (hs : 0 < s) (hE : 0 < E) (h : 1 ≤ η ^ 2 * E) {V : ℕ → ℝ}
    (h0 : 0 ≤ V 0) (hV : ∀ n, V (n + 1) = E * (s + η ^ 2 * V n) + s) (n : ℕ) :
    n * s ≤ V n := by
  induction n with
  | zero => simpa using h0
  | succ n ih =>
    have hn : 0 ≤ V n := le_trans (by positivity) ih
    have h2 := mul_le_mul_of_nonneg_right h hn
    have h3 : 0 < E * s := mul_pos hE hs
    rw [hV n]; push_cast; nlinarith

/-- With a filter that fuses one fix of variance `r` per manoeuvre the steady posterior
variance `p` gives the mean-square correction `(e^{2u} - 1) p = r (2 sinh u)²`. -/
theorem filtered_correction {p r u : ℝ} (hp : 0 < p) (hr : 0 < r)
    (h : p = exp (2 * u) * p * r / (exp (2 * u) * p + r)) :
    (exp (2 * u) - 1) * p = r * (2 * sinh u) ^ 2 := by
  have hE : 0 < exp (2 * u) := exp_pos _
  have hd : exp (2 * u) * p + r ≠ 0 := by positivity
  rw [eq_div_iff hd] at h
  have h2 : exp (2 * u) * p + r = exp (2 * u) * r := by
    apply mul_left_cancel₀ hp.ne'; linarith
  have e1 : exp (2 * u) = exp u * exp u := by rw [← exp_add]; ring_nf
  have e2 : exp u * exp (-u) = 1 := by rw [← exp_add]; simp
  have hp2 : p = r - r * (exp (-u) * exp (-u)) := by
    apply mul_left_cancel₀ hE.ne'
    calc exp (2 * u) * p = exp (2 * u) * r - r := by linarith
      _ = exp (2 * u) * r - r * (exp u * exp (-u)) * (exp u * exp (-u)) := by rw [e2]; ring
      _ = exp (2 * u) * (r - r * (exp (-u) * exp (-u))) := by rw [e1]; ring
  rw [hp2, sinh_eq, e1]
  linear_combination (-r * (exp u * exp (-u) + 1) + 2 * r) * e2

/-- The filtered correction per e-folding time never falls below `2 σ`. -/
theorem filtered_rate_floor {σ u : ℝ} (hσ : 0 ≤ σ) (hu : 0 < u) :
    2 * σ ≤ σ * (2 * sinh u) / u := by
  rw [le_div_iff₀ hu]
  have := self_le_sinh_iff.mpr hu.le
  nlinarith

end StatsLab.StationKeeping
