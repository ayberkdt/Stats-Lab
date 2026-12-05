/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Along-track drift from a semi-major-axis error, the vis-viva gradient, and Kepler's
equation.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# Mean motion, vis-viva and Kepler's equation

**Mean motion.** `meanMotion μ a = √μ · a^(-3/2)` (`= √(μ / a³)`, `meanMotion_eq`). The
mean anomaly is `M₀ + n(a) t`, so a semi-major-axis error `δa` becomes the along-track
drift `(n(a + δa) - n(a)) t`.

* `hasDerivAt_meanMotion`: `n'(a) = -(3/2) n / a`, the linear drift rate
  `-(3/2) (n / a) δa` per unit time.
* `meanMotion_convexOn`, `meanMotion_tangent_le`: `n` is convex, so the linearisation
  never overestimates the mean motion.
* `meanMotion_jensen`: for any positive weights summing to one, for example a positive
  cubature rule or an ensemble, `n(∑ w a) ≤ ∑ w n(a)`. The mean along-track position of an
  uncertain orbit therefore runs ahead of the orbit with the mean semi-major axis; a
  linear propagation misses this bias.

**Vis-viva.** `sma μ r v = (2 / r - v² / μ)⁻¹`.

* `hasDerivAt_sma_radius`, `hasDerivAt_sma_speed`: `∂a/∂r = 2 a² / r²` and
  `∂a/∂v = 2 a² v / μ`, the components of the semi-major-axis gradient
  `(2 a² r / |r|³, 2 a² v / μ)` of ADR-0395 along the radius and the speed.

**Kepler's equation.** `kepler e E = E - e sin E = M`.

* `kepler_existsUnique`: for `0 ≤ e < 1` every mean anomaly has exactly one eccentric
  anomaly.
* `kepler_abs_sub_le`: `|E - M| ≤ e`, a bracket for a root finder.
* `kepler_inverse_lipschitz`: `|E₁ - E₂| ≤ |M₁ - M₂| / (1 - e)`, so an error in the mean
  anomaly is amplified by at most `1 / (1 - e)` in the eccentric anomaly.
-/

open Real

namespace StatsLab.Orbit

/-- Mean motion `√μ · a^(-3/2)`. -/
noncomputable def meanMotion (μ a : ℝ) : ℝ := sqrt μ * a ^ (-(3 : ℝ) / 2)

/-- Semi-major axis from the vis-viva equation. -/
noncomputable def sma (μ r v : ℝ) : ℝ := (2 / r - v ^ 2 / μ)⁻¹

/-- Kepler's equation `M = E - e sin E`. -/
noncomputable def kepler (e E : ℝ) : ℝ := E - e * sin E

variable {μ : ℝ}

theorem meanMotion_eq (hμ : 0 ≤ μ) {a : ℝ} (ha : 0 < a) :
    meanMotion μ a = sqrt (μ / a ^ 3) := by
  have h3 : sqrt (a ^ 3) = a ^ ((3 : ℝ) / 2) := by
    rw [show a ^ 3 = (a ^ ((3 : ℝ) / 2)) ^ 2 by
      rw [← Real.rpow_natCast (a ^ ((3 : ℝ) / 2)) 2, ← Real.rpow_mul ha.le,
        show (3 : ℝ) / 2 * ((2 : ℕ) : ℝ) = ((3 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]]
    exact Real.sqrt_sq (by positivity)
  rw [Real.sqrt_div' _ (by positivity), h3, meanMotion,
    show -(3 : ℝ) / 2 = -((3 : ℝ) / 2) by ring, Real.rpow_neg ha.le]
  ring

/-- **Linear along-track drift rate.** -/
theorem hasDerivAt_meanMotion {a : ℝ} (ha : 0 < a) :
    HasDerivAt (meanMotion μ) (-(3 / 2) * meanMotion μ a / a) a := by
  have h := (Real.hasDerivAt_rpow_const (x := a) (p := -(3 : ℝ) / 2) (Or.inl ha.ne')).const_mul
    (sqrt μ)
  rw [Real.rpow_sub_one ha.ne'] at h
  refine (show HasDerivAt (meanMotion μ) _ a from h).congr_deriv ?_
  unfold meanMotion
  field_simp

private theorem rpow_tangent {c b : ℝ} (hc : 0 < c) (hb : 0 < b) :
    c ^ (-(3 : ℝ) / 2) - 3 / 2 * c ^ (-(3 : ℝ) / 2) / c * (b - c) ≤ b ^ (-(3 : ℝ) / 2) := by
  obtain ⟨t, ht, rfl⟩ : ∃ t, 0 < t ∧ b = c * t := ⟨b / c, by positivity, by field_simp⟩
  rw [Real.mul_rpow hc.le ht.le]
  have hcp : 0 < c ^ (-(3 : ℝ) / 2) := Real.rpow_pos_of_pos hc _
  have hti : 0 < t⁻¹ := inv_pos.mpr ht
  have bern := one_add_mul_self_le_rpow_one_add (s := t⁻¹ - 1) (by linarith) (p := 3 / 2)
    (by norm_num)
  rw [add_sub_cancel] at bern
  have ht1 : t ^ (-(3 : ℝ) / 2) = (t⁻¹) ^ ((3 : ℝ) / 2) := by
    rw [Real.inv_rpow ht.le, show -(3 : ℝ) / 2 = -((3 : ℝ) / 2) by ring, Real.rpow_neg ht.le]
  have hsum : t⁻¹ + t - 2 = (t - 1) ^ 2 / t := by field_simp; ring
  have hsum' : 0 ≤ t⁻¹ + t - 2 := by rw [hsum]; positivity
  have key : 1 - 3 / 2 * (t - 1) ≤ t ^ (-(3 : ℝ) / 2) := by
    rw [ht1]; linarith
  have e : c ^ (-(3 : ℝ) / 2) - 3 / 2 * c ^ (-(3 : ℝ) / 2) / c * (c * t - c)
      = c ^ (-(3 : ℝ) / 2) * (1 - 3 / 2 * (t - 1)) := by
    field_simp
  rw [e]
  exact mul_le_mul_of_nonneg_left key hcp.le

private theorem mm_tangent {μ : ℝ} (hμ : 0 ≤ μ) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    meanMotion μ a - (3 / 2) * meanMotion μ a / a * (b - a) ≤ meanMotion μ b := by
  unfold meanMotion
  have h := mul_le_mul_of_nonneg_left (rpow_tangent ha hb) (Real.sqrt_nonneg μ)
  have e : 3 / 2 * (sqrt μ * a ^ (-(3 : ℝ) / 2)) / a * (b - a)
      = sqrt μ * (3 / 2 * a ^ (-(3 : ℝ) / 2) / a * (b - a)) := by ring
  rw [e]
  linarith

theorem meanMotion_convexOn (hμ : 0 ≤ μ) : ConvexOn ℝ (Set.Ioi 0) (meanMotion μ) := by
  refine ⟨convex_Ioi 0, fun x hx y hy a b ha hb hab => ?_⟩
  simp only [smul_eq_mul]
  have hx' : 0 < x := hx
  have hy' : 0 < y := hy
  have hmin : 0 < min x y := lt_min hx' hy'
  have h1 := mul_le_mul_of_nonneg_left (min_le_left x y) ha
  have h2 := mul_le_mul_of_nonneg_left (min_le_right x y) hb
  have h3 : a * min x y + b * min x y = min x y := by rw [← add_mul, hab, one_mul]
  have hz : 0 < a * x + b * y := by linarith
  have tx := mm_tangent hμ hz hx'
  have ty := mm_tangent hμ hz hy'
  have key0 : a * (x - (a * x + b * y)) + b * (y - (a * x + b * y)) = 0 := by
    linear_combination (-(a * x + b * y)) * hab
  have key : a * (3 / 2 * meanMotion μ (a * x + b * y) / (a * x + b * y) * (x - (a * x + b * y)))
      + b * (3 / 2 * meanMotion μ (a * x + b * y) / (a * x + b * y) * (y - (a * x + b * y)))
      = 0 := by
    linear_combination (3 / 2 * meanMotion μ (a * x + b * y) / (a * x + b * y)) * key0
  have hz' : a * meanMotion μ (a * x + b * y) + b * meanMotion μ (a * x + b * y)
      = meanMotion μ (a * x + b * y) := by rw [← add_mul, hab, one_mul]
  have ta := mul_le_mul_of_nonneg_left tx ha
  have tb := mul_le_mul_of_nonneg_left ty hb
  nlinarith [ta, tb, key, hz']

theorem meanMotion_tangent_le (hμ : 0 ≤ μ) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    meanMotion μ a - (3 / 2) * meanMotion μ a / a * (b - a) ≤ meanMotion μ b := by
  exact mm_tangent hμ ha hb

/-- **Along-track bias.** -/
theorem meanMotion_jensen (hμ : 0 ≤ μ) {ι : Type*} (s : Finset ι) (w a : ι → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hsum : ∑ i ∈ s, w i = 1) (ha : ∀ i ∈ s, 0 < a i) :
    meanMotion μ (∑ i ∈ s, w i * a i) ≤ ∑ i ∈ s, w i * meanMotion μ (a i) := by
  have h := (meanMotion_convexOn hμ).map_sum_le hw hsum (fun i hi => Set.mem_Ioi.mpr (ha i hi))
  simpa [smul_eq_mul] using h

theorem hasDerivAt_sma_radius (hμ : μ ≠ 0) {r v : ℝ} (hr : r ≠ 0)
    (hE : 2 / r - v ^ 2 / μ ≠ 0) :
    HasDerivAt (fun r => sma μ r v) (2 * sma μ r v ^ 2 / r ^ 2) r := by
  have h1 : HasDerivAt (fun r => 2 / r - v ^ 2 / μ) (-(2 / r ^ 2)) r := by
    have := ((hasDerivAt_const r (2 : ℝ)).div (hasDerivAt_id r) hr).sub_const (v ^ 2 / μ)
    refine this.congr_deriv ?_
    simp only [id]
    field_simp
    ring
  have h2 := h1.inv hE
  refine h2.congr_deriv ?_
  unfold sma
  field_simp

theorem hasDerivAt_sma_speed (hμ : μ ≠ 0) {r v : ℝ} (hE : 2 / r - v ^ 2 / μ ≠ 0) :
    HasDerivAt (fun v => sma μ r v) (2 * sma μ r v ^ 2 * v / μ) v := by
  have h1 : HasDerivAt (fun v => 2 / r - v ^ 2 / μ) (-(2 * v / μ)) v := by
    have := ((hasDerivAt_pow 2 v).div_const μ).const_sub (2 / r)
    refine this.congr_deriv ?_
    push_cast
    ring
  have h2 := h1.inv hE
  refine h2.congr_deriv ?_
  unfold sma
  field_simp

theorem kepler_inverse_lipschitz {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) (E₁ E₂ : ℝ) :
    |E₁ - E₂| ≤ |kepler e E₁ - kepler e E₂| / (1 - e) := by
  have hpos : 0 < 1 - e := by linarith
  rw [le_div_iff₀ hpos]
  have h := abs_sin_sub_sin_le E₁ E₂
  have h2 : |E₁ - E₂| ≤ |kepler e E₁ - kepler e E₂| + e * |sin E₁ - sin E₂| := by
    calc |E₁ - E₂| = |(kepler e E₁ - kepler e E₂) + e * (sin E₁ - sin E₂)| := by
          congr 1; unfold kepler; ring
      _ ≤ |kepler e E₁ - kepler e E₂| + |e * (sin E₁ - sin E₂)| := abs_add_le _ _
      _ = |kepler e E₁ - kepler e E₂| + e * |sin E₁ - sin E₂| := by
          rw [abs_mul, abs_of_nonneg he0]
  nlinarith [mul_le_mul_of_nonneg_left h he0]

theorem kepler_strictMono {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) : StrictMono (kepler e) := by
  intro a b hab
  have h := abs_sin_sub_sin_le b a
  have h1 : sin b - sin a ≤ b - a := by
    calc sin b - sin a ≤ |sin b - sin a| := le_abs_self _
      _ ≤ |b - a| := h
      _ = b - a := abs_of_pos (by linarith)
  unfold kepler
  nlinarith [mul_le_mul_of_nonneg_left h1 he0]

theorem kepler_existsUnique {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) (M : ℝ) :
    ∃! E, kepler e E = M := by
  have hc : Continuous (kepler e) := by unfold kepler; fun_prop
  have hs1 := Real.neg_one_le_sin (M - 1)
  have hs2 := Real.sin_le_one (M + 1)
  have hlo : kepler e (M - 1) ≤ M := by
    unfold kepler; nlinarith [mul_le_mul_of_nonneg_left hs1 he0]
  have hhi : M ≤ kepler e (M + 1) := by
    unfold kepler; nlinarith [mul_le_mul_of_nonneg_left hs2 he0]
  obtain ⟨E, -, hE⟩ := intermediate_value_Icc (by linarith : M - 1 ≤ M + 1)
    hc.continuousOn ⟨hlo, hhi⟩
  exact ⟨E, hE, fun y hy => (kepler_strictMono he0 he1).injective (hy.trans hE.symm)⟩

theorem kepler_abs_sub_le {e : ℝ} (he0 : 0 ≤ e) (E : ℝ) : |E - kepler e E| ≤ e := by
  have : E - kepler e E = e * sin E := by unfold kepler; ring
  rw [this, abs_mul, abs_of_nonneg he0]
  calc e * |sin E| ≤ e * 1 := mul_le_mul_of_nonneg_left (abs_sin_le_one E) he0
    _ = e := mul_one e

end StatsLab.Orbit
