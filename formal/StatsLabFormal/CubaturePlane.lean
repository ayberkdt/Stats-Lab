/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

ADR-0319 (fully symmetric cubature of degree nine), the plane and the line.

GENERATED FILE: edit `formal/scripts/CubaturePlane.template.lean` and run
`formal/scripts/gen_cubature_plane.py`; the certificate lemmas between the
markers are produced by sympy and re-checked here by `linear_combination`.
-/
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Nat.Factorial.DoubleFactorial
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Exact degree-nine Gaussian rules in one and two dimensions

The standard normal moments are `gm i = (i - 1)!!` for even `i` and `0` for odd
`i` (`StatsLabFormal.GaussianMoments` proves that these are the moments of
`gaussianReal 0 1`). A planar rule is a list of weighted points; `psum L i j` is
`∑ w x^i y^j`.

* `plane21_exact`: a rule made of an origin point, two axis orbits
  `(±a, 0), (0, ±a)`, a pair orbit `(±c, ±c)` and a mixed orbit
  `(±r, ±s), (±s, ±r)` reproduces every Gaussian moment `E x^i y^j` with
  `i + j ≤ 9` as soon as the nine reduced equations of ADR-0319 hold (one per
  partition of `k ≤ 4` into at most two parts). Odd moments vanish for every
  choice of the parameters.
* `T6.exact`, `T6.weights_pos`: a 21-point rule with positive weights whose
  squared radii and weights lie in `ℚ(√33, √3)`; `T6.not_exact_deg10` shows that
  its degree is exactly nine.
* `S20.exact`, `S20.weights_pos`: the closed form, in `ℚ(√3)` and one nested
  surd, of the 20-point rule that `measurement.ninth_degree_rule(2)` stores as
  floating-point numbers (the origin weight is zero, `S20.rule_eq_twenty`).
* `GH5.exact`: the five-point Gauss-Hermite rule stored for `n = 1`.
-/

noncomputable section

open Nat

namespace StatsLab.Cubature

/-- `E X^i` for `X ~ N(0, 1)`: `(i - 1)!!` for even `i` and `0` for odd `i`. -/
def gm (i : ℕ) : ℝ := if Even i then ((i - 1)‼ : ℝ) else 0

lemma gm_of_odd {i : ℕ} (h : Odd i) : gm i = 0 := by
  simp [gm, Nat.not_even_iff_odd.mpr h]

lemma gm_two_mul (k : ℕ) : gm (2 * k) = ((2 * k - 1)‼ : ℝ) := by
  simp [gm]

lemma gm_two_mul_0 : gm (2 * 0) = 1 := by
  rw [gm_two_mul, show (2 * 0 - 1)‼ = 1 by decide]; norm_num
lemma gm_two_mul_1 : gm (2 * 1) = 1 := by
  rw [gm_two_mul, show (2 * 1 - 1)‼ = 1 by decide]; norm_num
lemma gm_two_mul_2 : gm (2 * 2) = 3 := by
  rw [gm_two_mul, show (2 * 2 - 1)‼ = 3 by decide]; norm_num
lemma gm_two_mul_3 : gm (2 * 3) = 15 := by
  rw [gm_two_mul, show (2 * 3 - 1)‼ = 15 by decide]; norm_num
lemma gm_two_mul_4 : gm (2 * 4) = 105 := by
  rw [gm_two_mul, show (2 * 4 - 1)‼ = 105 by decide]; norm_num
lemma gm_two_mul_5 : gm (2 * 5) = 945 := by
  rw [gm_two_mul, show (2 * 5 - 1)‼ = 945 by decide]; norm_num

set_option hygiene false in
/-- Put the defining relations of the surds used below into the context. -/
macro "surd_facts" : tactic => `(tactic| (
  have hu : Real.sqrt 33 ^ 2 = 33 := Real.sq_sqrt (by norm_num)
  have hv : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have h10 : Real.sqrt 10 ^ 2 = 10 := Real.sq_sqrt (by norm_num)
  have he : Real.sqrt (60 + 24 * Real.sqrt 3) ^ 2 = 60 + 24 * Real.sqrt 3 :=
    Real.sq_sqrt (by positivity)))

/-! ## Planar rules and their orbits -/

/-- A planar rule: a list of (point, weight). -/
abbrev PRule := List ((ℝ × ℝ) × ℝ)

/-- `∑ w x^i y^j` over a planar rule. -/
def psum (L : PRule) (i j : ℕ) : ℝ := (L.map fun q => q.2 * q.1.1 ^ i * q.1.2 ^ j).sum

lemma psum_append (L M : PRule) (i j : ℕ) : psum (L ++ M) i j = psum L i j + psum M i j := by
  simp [psum]

/-- The origin with weight `w`. -/
def originOrbit (w : ℝ) : PRule := [((0, 0), w)]

/-- The four points `(±a, 0), (0, ±a)`, each with weight `w`. -/
def axisOrbit (a w : ℝ) : PRule := [((a, 0), w), ((-a, 0), w), ((0, a), w), ((0, -a), w)]

/-- The four points `(±c, ±c)`, each with weight `w`. -/
def pairOrbit (c w : ℝ) : PRule := [((c, c), w), ((-c, c), w), ((c, -c), w), ((-c, -c), w)]

/-- The eight points `(±r, ±s), (±s, ±r)`, each with weight `w`. -/
def mixedOrbit (r s w : ℝ) : PRule :=
  [((r, s), w), ((-r, s), w), ((r, -s), w), ((-r, -s), w),
   ((s, r), w), ((-s, r), w), ((s, -r), w), ((-s, -r), w)]

/-- Origin, two axis orbits, a pair orbit and a mixed orbit: the structure of ADR-0319 for
`n = 2` with an origin point (21 points; 20 when `w0 = 0`). -/
def plane21 (w0 wa a wb b wc c wm r s : ℝ) : PRule :=
  originOrbit w0 ++ axisOrbit a wa ++ axisOrbit b wb ++ pairOrbit c wc ++ mixedOrbit r s wm

/-- The same structure without the origin (20 points). -/
def plane20 (wa a wb b wc c wm r s : ℝ) : PRule :=
  axisOrbit a wa ++ axisOrbit b wb ++ pairOrbit c wc ++ mixedOrbit r s wm

lemma plane21_zero_origin (wa a wb b wc c wm r s : ℝ) (i j : ℕ) :
    psum (plane21 0 wa a wb b wc c wm r s) i j = psum (plane20 wa a wb b wc c wm r s) i j := by
  simp only [plane21, plane20, psum_append]
  simp [psum, originOrbit]

/-! ### Odd moments vanish -/

section Odd

variable {i j : ℕ}

private lemma zero_pow_odd (hi : Odd i) : (0 : ℝ) ^ i = 0 :=
  zero_pow (by rcases hi with ⟨m, rfl⟩; omega)

lemma origin_odd_left (hi : Odd i) (w : ℝ) : psum (originOrbit w) i j = 0 := by
  simp [psum, originOrbit, zero_pow_odd hi]

lemma origin_odd_right (hj : Odd j) (w : ℝ) : psum (originOrbit w) i j = 0 := by
  simp [psum, originOrbit, zero_pow_odd hj]

lemma axis_odd_left (hi : Odd i) (a w : ℝ) : psum (axisOrbit a w) i j = 0 := by
  simp only [psum, axisOrbit, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Odd.neg_pow hi, zero_pow_odd hi]
  ring

lemma axis_odd_right (hj : Odd j) (a w : ℝ) : psum (axisOrbit a w) i j = 0 := by
  simp only [psum, axisOrbit, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Odd.neg_pow hj, zero_pow_odd hj]
  ring

lemma pair_odd_left (hi : Odd i) (c w : ℝ) : psum (pairOrbit c w) i j = 0 := by
  simp only [psum, pairOrbit, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Odd.neg_pow hi]
  ring

lemma pair_odd_right (hj : Odd j) (c w : ℝ) : psum (pairOrbit c w) i j = 0 := by
  simp only [psum, pairOrbit, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Odd.neg_pow hj]
  ring

lemma mixed_odd_left (hi : Odd i) (r s w : ℝ) : psum (mixedOrbit r s w) i j = 0 := by
  simp only [psum, mixedOrbit, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Odd.neg_pow hi]
  ring

lemma mixed_odd_right (hj : Odd j) (r s w : ℝ) : psum (mixedOrbit r s w) i j = 0 := by
  simp only [psum, mixedOrbit, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Odd.neg_pow hj]
  ring

lemma plane21_odd_left (hi : Odd i) (w0 wa a wb b wc c wm r s : ℝ) :
    psum (plane21 w0 wa a wb b wc c wm r s) i j = 0 := by
  simp only [plane21, psum_append, origin_odd_left hi, axis_odd_left hi, pair_odd_left hi,
    mixed_odd_left hi]
  ring

lemma plane21_odd_right (hj : Odd j) (w0 wa a wb b wc c wm r s : ℝ) :
    psum (plane21 w0 wa a wb b wc c wm r s) i j = 0 := by
  simp only [plane21, psum_append, origin_odd_right hj, axis_odd_right hj, pair_odd_right hj,
    mixed_odd_right hj]
  ring

end Odd

/-! ### Even moments: the reduced equations -/

/-- The value of `∑ w x^(2k) y^(2l)` in terms of the squared radii `A = a^2`, `B = b^2`,
`C = c^2`, `R = r^2`, `S = s^2` (with `0^0 = 1`). -/
def E (w0 wa A wb B wc C wm R S : ℝ) (k l : ℕ) : ℝ :=
  w0 * 0 ^ k * 0 ^ l + 2 * wa * (A ^ k * 0 ^ l + 0 ^ k * A ^ l)
    + 2 * wb * (B ^ k * 0 ^ l + 0 ^ k * B ^ l) + 4 * wc * C ^ (k + l)
    + 4 * wm * (R ^ k * S ^ l + S ^ k * R ^ l)

lemma E_symm (w0 wa A wb B wc C wm R S : ℝ) (k l : ℕ) :
    E w0 wa A wb B wc C wm R S k l = E w0 wa A wb B wc C wm R S l k := by
  simp only [E]; ring

section Even

variable (k l : ℕ)

lemma origin_even (w : ℝ) : psum (originOrbit w) (2 * k) (2 * l) = w * 0 ^ k * 0 ^ l := by
  simp only [psum, originOrbit, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, pow_mul]
  ring

lemma axis_even (a w : ℝ) :
    psum (axisOrbit a w) (2 * k) (2 * l) = 2 * w * ((a ^ 2) ^ k * 0 ^ l + 0 ^ k * (a ^ 2) ^ l) := by
  simp only [psum, axisOrbit, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, pow_mul,
    neg_sq]
  ring

lemma pair_even (c w : ℝ) : psum (pairOrbit c w) (2 * k) (2 * l) = 4 * w * (c ^ 2) ^ (k + l) := by
  simp only [psum, pairOrbit, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, pow_mul,
    neg_sq]
  ring

lemma mixed_even (r s w : ℝ) :
    psum (mixedOrbit r s w) (2 * k) (2 * l)
      = 4 * w * ((r ^ 2) ^ k * (s ^ 2) ^ l + (s ^ 2) ^ k * (r ^ 2) ^ l) := by
  simp only [psum, mixedOrbit, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, pow_mul,
    neg_sq]
  ring

lemma plane21_even (w0 wa a wb b wc c wm r s : ℝ) :
    psum (plane21 w0 wa a wb b wc c wm r s) (2 * k) (2 * l)
      = E w0 wa (a ^ 2) wb (b ^ 2) wc (c ^ 2) wm (r ^ 2) (s ^ 2) k l := by
  simp only [plane21, psum_append, origin_even, axis_even, pair_even, mixed_even]
  unfold E
  ring

end Even

/-- **Reduction theorem (ADR-0319, Decision 2, `n = 2`).** If the nine reduced equations
(one for each `l ≤ k` with `k + l ≤ 4`) hold, the rule reproduces every Gaussian moment
`E x^i y^j` of total degree at most nine. No sign condition on the weights is needed. -/
theorem plane21_exact (w0 wa a wb b wc c wm r s : ℝ)
    (hE : ∀ k l : ℕ, l ≤ k → k + l ≤ 4 →
      E w0 wa (a ^ 2) wb (b ^ 2) wc (c ^ 2) wm (r ^ 2) (s ^ 2) k l = gm (2 * k) * gm (2 * l)) :
    ∀ i j : ℕ, i + j ≤ 9 → psum (plane21 w0 wa a wb b wc c wm r s) i j = gm i * gm j := by
  intro i j hij
  rcases Nat.even_or_odd i with ⟨k, rfl⟩ | hi
  · rcases Nat.even_or_odd j with ⟨l, rfl⟩ | hj
    · rw [← two_mul, ← two_mul, plane21_even]
      rcases le_total l k with hlk | hkl
      · exact hE k l hlk (by omega)
      · rw [E_symm, mul_comm (gm (2 * k))]
        exact hE l k hkl (by omega)
    · rw [plane21_odd_right hj, gm_of_odd hj, mul_zero]
  · rw [plane21_odd_left hi, gm_of_odd hi, zero_mul]

/-! ## The 21-point rule with all weights positive (`t = 6` in the family of the note) -/

namespace T6
/-- Origin weight. -/
def w0 : ℝ := 1 / 4
/-- Weight of each point of the outer axis orbit. -/
def wa : ℝ := 53 / 768 - 29 * Real.sqrt 33 / 2816
/-- Squared radius of the outer axis orbit. -/
def A : ℝ := (9 + Real.sqrt 33) / 2
/-- Weight of each point of the inner axis orbit. -/
def wb : ℝ := 53 / 768 + 29 * Real.sqrt 33 / 2816
/-- Squared radius of the inner axis orbit. -/
def B : ℝ := (9 - Real.sqrt 33) / 2
/-- Weight of each point of the pair orbit. -/
def wc : ℝ := 3 / 64
/-- Squared coordinate of the pair orbit. -/
def C : ℝ := 2
/-- Weight of each point of the mixed orbit. -/
def wm : ℝ := 1 / 768
/-- Larger squared coordinate of the mixed orbit. -/
def R : ℝ := 6 + 2 * Real.sqrt 3
/-- Smaller squared coordinate of the mixed orbit. -/
def S : ℝ := 6 - 2 * Real.sqrt 3
/-- The 21 weighted points. -/
def rule : PRule :=
  plane21 w0 wa (Real.sqrt A) wb (Real.sqrt B) wc (Real.sqrt C) wm (Real.sqrt R) (Real.sqrt S)
end T6

lemma sqrt33_lt_six : Real.sqrt 33 < 6 := by
  nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 33 by norm_num), Real.sqrt_nonneg 33]

lemma sqrt3_lt : Real.sqrt 3 < 7 / 4 := by
  nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 3 by norm_num), Real.sqrt_nonneg 3]

lemma sqrt3_gt : 3 / 2 < Real.sqrt 3 := by
  nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 3 by norm_num), Real.sqrt_nonneg 3]

lemma sqrt10_lt : Real.sqrt 10 < 7 / 2 := by
  nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 10 by norm_num), Real.sqrt_nonneg 10]

/-! ## The stored 20-point rule of `measurement.ninth_degree_rule(2)` in closed form -/

namespace S20
/-- Origin weight: zero, so the rule has 20 points (`rule_eq_twenty`). -/
def w0 : ℝ := 0
/-- Weight of each point of the axis orbit of squared radius 6 (stored 0.020833333333333). -/
def wa : ℝ := 1 / 48
/-- Squared radius 6. -/
def A : ℝ := 6
/-- Weight of each point of the inner axis orbit (stored 0.188925845284202). -/
def wb : ℝ := 59 / 624 + 17 * Real.sqrt 3 / 312
/-- Squared radius `4√3 - 6` (stored 0.928203230276). -/
def B : ℝ := 4 * Real.sqrt 3 - 6
/-- Weight of each point of the pair orbit (stored 0.039382009868263). -/
def wc : ℝ := 5 / 39 - 2 * Real.sqrt 3 / 39
/-- Squared coordinate `(3 + √3)/2` (stored 2.366025403784). -/
def C : ℝ := (3 + Real.sqrt 3) / 2
/-- Weight of each point of the mixed orbit (stored 0.000429405757101). -/
def wm : ℝ := 1 / 312 - Real.sqrt 3 / 624
/-- Larger squared coordinate of the mixed orbit (stored 12.771128584843). -/
def R : ℝ := (12 + 2 * Real.sqrt 3 + Real.sqrt (60 + 24 * Real.sqrt 3)) / 2
/-- Smaller squared coordinate of the mixed orbit (stored 2.692973030295). -/
def S : ℝ := (12 + 2 * Real.sqrt 3 - Real.sqrt (60 + 24 * Real.sqrt 3)) / 2
/-- The rule (origin weight zero). -/
def rule : PRule :=
  plane21 w0 wa (Real.sqrt A) wb (Real.sqrt B) wc (Real.sqrt C) wm (Real.sqrt R) (Real.sqrt S)
end S20

/-! ## Certificates (generated) -/

lemma T6.E_0_0 : E T6.w0 T6.wa T6.A T6.wb T6.B T6.wc T6.C
    T6.wm T6.R T6.S 0 0 = gm (2 * 0) * gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_0]
  simp only [E, T6.w0, T6.wa, T6.A, T6.wb, T6.B, T6.wc, T6.C, T6.wm,
    T6.R, T6.S]
  linear_combination

lemma T6.E_1_0 : E T6.w0 T6.wa T6.A T6.wb T6.B T6.wc T6.C
    T6.wm T6.R T6.S 1 0 = gm (2 * 1) * gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_1, gm_two_mul_0]
  simp only [E, T6.w0, T6.wa, T6.A, T6.wb, T6.B, T6.wc, T6.C, T6.wm,
    T6.R, T6.S]
  linear_combination (-29/1408) * hu

lemma T6.E_1_1 : E T6.w0 T6.wa T6.A T6.wb T6.B T6.wc T6.C
    T6.wm T6.R T6.S 1 1 = gm (2 * 1) * gm (2 * 1) := by
  surd_facts
  rw [gm_two_mul_1]
  simp only [E, T6.w0, T6.wa, T6.A, T6.wb, T6.B, T6.wc, T6.C, T6.wm,
    T6.R, T6.S]
  linear_combination (-1/24) * hv

lemma T6.E_2_0 : E T6.w0 T6.wa T6.A T6.wb T6.B T6.wc T6.C
    T6.wm T6.R T6.S 2 0 = gm (2 * 2) * gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_2, gm_two_mul_0]
  simp only [E, T6.w0, T6.wa, T6.A, T6.wb, T6.B, T6.wc, T6.C, T6.wm,
    T6.R, T6.S]
  linear_combination (-983/8448) * hu + (1/24) * hv

lemma T6.E_2_1 : E T6.w0 T6.wa T6.A T6.wb T6.B T6.wc T6.C
    T6.wm T6.R T6.S 2 1 = gm (2 * 2) * gm (2 * 1) := by
  surd_facts
  rw [gm_two_mul_2, gm_two_mul_1]
  simp only [E, T6.w0, T6.wa, T6.A, T6.wb, T6.B, T6.wc, T6.C, T6.wm,
    T6.R, T6.S]
  linear_combination (-1/4) * hv

lemma T6.E_2_2 : E T6.w0 T6.wa T6.A T6.wb T6.B T6.wc T6.C
    T6.wm T6.R T6.S 2 2 = gm (2 * 2) * gm (2 * 2) := by
  surd_facts
  rw [gm_two_mul_2]
  simp only [E, T6.w0, T6.wa, T6.A, T6.wb, T6.B, T6.wc, T6.C, T6.wm,
    T6.R, T6.S]
  linear_combination ((Real.sqrt 3)^2/6 - 5/2) * hv

lemma T6.E_3_0 : E T6.w0 T6.wa T6.A T6.wb T6.B T6.wc T6.C
    T6.wm T6.R T6.S 3 0 = gm (2 * 3) * gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_3, gm_two_mul_0]
  simp only [E, T6.w0, T6.wa, T6.A, T6.wb, T6.B, T6.wc, T6.C, T6.wm,
    T6.R, T6.S]
  linear_combination (-29*(Real.sqrt 33)^2/5632 - 2757/5632) * hu + (3/4) * hv

lemma T6.E_3_1 : E T6.w0 T6.wa T6.A T6.wb T6.B T6.wc T6.C
    T6.wm T6.R T6.S 3 1 = gm (2 * 3) * gm (2 * 1) := by
  surd_facts
  rw [gm_two_mul_3, gm_two_mul_1]
  simp only [E, T6.w0, T6.wa, T6.A, T6.wb, T6.B, T6.wc, T6.C, T6.wm,
    T6.R, T6.S]
  linear_combination (-(Real.sqrt 3)^2/6 - 1/2) * hv

lemma T6.E_4_0 : E T6.w0 T6.wa T6.A T6.wb T6.B T6.wc T6.C
    T6.wm T6.R T6.S 4 0 = gm (2 * 4) * gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_4, gm_two_mul_0]
  simp only [E, T6.w0, T6.wa, T6.A, T6.wb, T6.B, T6.wc, T6.C, T6.wm,
    T6.R, T6.S]
  linear_combination (-2549*(Real.sqrt 33)^2/33792 - 18157/11264) * hu + ((Real.sqrt 3)^2/6 + 19/2) * hv

lemma T6.E_5_0 : E T6.w0 T6.wa T6.A T6.wb T6.B T6.wc T6.C
    T6.wm T6.R T6.S 5 0 = 834 := by
  surd_facts
  simp only [E, T6.w0, T6.wa, T6.A, T6.wb, T6.B, T6.wc, T6.C, T6.wm,
    T6.R, T6.S]
  linear_combination (-29*(Real.sqrt 33)^4/22528 - 7851*(Real.sqrt 33)^2/11264 - 52821/22528) * hu + (5*(Real.sqrt 3)^2 + 105) * hv

lemma S20.E_0_0 : E S20.w0 S20.wa S20.A S20.wb S20.B S20.wc S20.C
    S20.wm S20.R S20.S 0 0 = gm (2 * 0) * gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_0]
  simp only [E, S20.w0, S20.wa, S20.A, S20.wb, S20.B, S20.wc, S20.C, S20.wm,
    S20.R, S20.S]
  linear_combination

lemma S20.E_1_0 : E S20.w0 S20.wa S20.A S20.wb S20.B S20.wc S20.C
    S20.wm S20.R S20.S 1 0 = gm (2 * 1) * gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_1, gm_two_mul_0]
  simp only [E, S20.w0, S20.wa, S20.A, S20.wb, S20.B, S20.wc, S20.C, S20.wm,
    S20.R, S20.S]
  linear_combination (25/78) * hv

lemma S20.E_1_1 : E S20.w0 S20.wa S20.A S20.wb S20.B S20.wc S20.C
    S20.wm S20.R S20.S 1 1 = gm (2 * 1) * gm (2 * 1) := by
  surd_facts
  rw [gm_two_mul_1]
  simp only [E, S20.w0, S20.wa, S20.A, S20.wb, S20.B, S20.wc, S20.C, S20.wm,
    S20.R, S20.S]
  linear_combination ((Real.sqrt 3)/312 - 1/156) * he + (-5*(Real.sqrt 3)/78 - 3/13) * hv

lemma S20.E_2_0 : E S20.w0 S20.wa S20.A S20.wb S20.B S20.wc S20.C
    S20.wm S20.R S20.S 2 0 = gm (2 * 2) * gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_2, gm_two_mul_0]
  simp only [E, S20.w0, S20.wa, S20.A, S20.wb, S20.B, S20.wc, S20.C, S20.wm,
    S20.R, S20.S]
  linear_combination (1/156 - (Real.sqrt 3)/312) * he + (131*(Real.sqrt 3)/78 - 101/39) * hv

lemma S20.E_2_1 : E S20.w0 S20.wa S20.A S20.wb S20.B S20.wc S20.C
    S20.wm S20.R S20.S 2 1 = gm (2 * 2) * gm (2 * 1) := by
  surd_facts
  rw [gm_two_mul_2, gm_two_mul_1]
  simp only [E, S20.w0, S20.wa, S20.A, S20.wb, S20.B, S20.wc, S20.C, S20.wm,
    S20.R, S20.S]
  linear_combination ((Real.sqrt 3)^2/312 + (Real.sqrt 3)/78 - 1/26) * he + (-(Real.sqrt 3)^2/26 - 23*(Real.sqrt 3)/78 - 17/26) * hv

lemma S20.E_2_2 : E S20.w0 S20.wa S20.A S20.wb S20.B S20.wc S20.C
    S20.wm S20.R S20.S 2 2 = gm (2 * 2) * gm (2 * 2) := by
  surd_facts
  rw [gm_two_mul_2]
  simp only [E, S20.w0, S20.wa, S20.A, S20.wb, S20.B, S20.wc, S20.C, S20.wm,
    S20.R, S20.S]
  linear_combination (-(Real.sqrt (60 + 24 * Real.sqrt 3))^2*(Real.sqrt 3)/1248 + (Real.sqrt (60 + 24 * Real.sqrt 3))^2/624 + (Real.sqrt 3)^3/156 + 7*(Real.sqrt 3)^2/156 + 7*(Real.sqrt 3)/104 - 19/52) * he + (-(Real.sqrt 3)^3/39 - (Real.sqrt 3)^2/4 - 14*(Real.sqrt 3)/13 - 85/52) * hv

lemma S20.E_3_0 : E S20.w0 S20.wa S20.A S20.wb S20.B S20.wc S20.C
    S20.wm S20.R S20.S 3 0 = gm (2 * 3) * gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_3, gm_two_mul_0]
  simp only [E, S20.w0, S20.wa, S20.A, S20.wb, S20.B, S20.wc, S20.C, S20.wm,
    S20.R, S20.S]
  linear_combination (-(Real.sqrt 3)^2/104 - (Real.sqrt 3)/26 + 3/26) * he + (541*(Real.sqrt 3)^2/78 - 517*(Real.sqrt 3)/26 + 283/26) * hv

lemma S20.E_3_1 : E S20.w0 S20.wa S20.A S20.wb S20.B S20.wc S20.C
    S20.wm S20.R S20.S 3 1 = gm (2 * 3) * gm (2 * 1) := by
  surd_facts
  rw [gm_two_mul_3, gm_two_mul_1]
  simp only [E, S20.w0, S20.wa, S20.A, S20.wb, S20.B, S20.wc, S20.C, S20.wm,
    S20.R, S20.S]
  linear_combination ((Real.sqrt (60 + 24 * Real.sqrt 3))^2*(Real.sqrt 3)/1248 - (Real.sqrt (60 + 24 * Real.sqrt 3))^2/624 + (Real.sqrt 3)^2/52 + (Real.sqrt 3)/104 - 5/52) * he + (-(Real.sqrt 3)^3/39 - 21*(Real.sqrt 3)^2/52 - 27*(Real.sqrt 3)/13 - 261/52) * hv

lemma S20.E_4_0 : E S20.w0 S20.wa S20.A S20.wb S20.B S20.wc S20.C
    S20.wm S20.R S20.S 4 0 = gm (2 * 4) * gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_4, gm_two_mul_0]
  simp only [E, S20.w0, S20.wa, S20.A, S20.wb, S20.B, S20.wc, S20.C, S20.wm,
    S20.R, S20.S]
  linear_combination (-(Real.sqrt (60 + 24 * Real.sqrt 3))^2*(Real.sqrt 3)/1248 + (Real.sqrt (60 + 24 * Real.sqrt 3))^2/624 - (Real.sqrt 3)^3/52 - 11*(Real.sqrt 3)^2/52 - 25*(Real.sqrt 3)/104 + 77/52) * he + (1087*(Real.sqrt 3)^3/39 - 18695*(Real.sqrt 3)^2/156 + 2094*(Real.sqrt 3)/13 - 425/4) * hv

lemma S20.E_5_0 : E S20.w0 S20.wa S20.A S20.wb S20.B S20.wc S20.C
    S20.wm S20.R S20.S 5 0 = 267*(Real.sqrt 3)/2 + 1377/2 := by
  surd_facts
  simp only [E, S20.w0, S20.wa, S20.A, S20.wb, S20.B, S20.wc, S20.C, S20.wm,
    S20.R, S20.S]
  linear_combination (-5*(Real.sqrt (60 + 24 * Real.sqrt 3))^2*(Real.sqrt 3)^2/1248 - 5*(Real.sqrt (60 + 24 * Real.sqrt 3))^2*(Real.sqrt 3)/312 + 5*(Real.sqrt (60 + 24 * Real.sqrt 3))^2/104 - 5*(Real.sqrt 3)^4/156 - 95*(Real.sqrt 3)^3/156 - 305*(Real.sqrt 3)^2/104 + 5*(Real.sqrt 3)/26 + 435/26) * he + (17405*(Real.sqrt 3)^4/156 - 67027*(Real.sqrt 3)^3/104 + 142735*(Real.sqrt 3)^2/104 - 11747*(Real.sqrt 3)/8 + 21765/104) * hv

lemma GH5.even_0 : 8 / 15 * 0 ^ 0 + 2 * ((7 + 2 * Real.sqrt 10) / 60) * (5 - Real.sqrt 10) ^ 0
    + 2 * ((7 - 2 * Real.sqrt 10) / 60) * (5 + Real.sqrt 10) ^ 0 = gm (2 * 0) := by
  surd_facts
  rw [gm_two_mul_0]
  linear_combination

lemma GH5.even_1 : 8 / 15 * 0 ^ 1 + 2 * ((7 + 2 * Real.sqrt 10) / 60) * (5 - Real.sqrt 10) ^ 1
    + 2 * ((7 - 2 * Real.sqrt 10) / 60) * (5 + Real.sqrt 10) ^ 1 = gm (2 * 1) := by
  surd_facts
  rw [gm_two_mul_1]
  linear_combination (-2/15) * h10

lemma GH5.even_2 : 8 / 15 * 0 ^ 2 + 2 * ((7 + 2 * Real.sqrt 10) / 60) * (5 - Real.sqrt 10) ^ 2
    + 2 * ((7 - 2 * Real.sqrt 10) / 60) * (5 + Real.sqrt 10) ^ 2 = gm (2 * 2) := by
  surd_facts
  rw [gm_two_mul_2]
  linear_combination (-13/15) * h10

lemma GH5.even_3 : 8 / 15 * 0 ^ 3 + 2 * ((7 + 2 * Real.sqrt 10) / 60) * (5 - Real.sqrt 10) ^ 3
    + 2 * ((7 - 2 * Real.sqrt 10) / 60) * (5 + Real.sqrt 10) ^ 3 = gm (2 * 3) := by
  surd_facts
  rw [gm_two_mul_3]
  linear_combination (-2*(Real.sqrt 10)^2/15 - 13/3) * h10

lemma GH5.even_4 : 8 / 15 * 0 ^ 4 + 2 * ((7 + 2 * Real.sqrt 10) / 60) * (5 - Real.sqrt 10) ^ 4
    + 2 * ((7 - 2 * Real.sqrt 10) / 60) * (5 + Real.sqrt 10) ^ 4 = gm (2 * 4) := by
  surd_facts
  rw [gm_two_mul_4]
  linear_combination (-11*(Real.sqrt 10)^2/5 - 56/3) * h10

lemma GH5.even_5 : 8 / 15 * 0 ^ 5 + 2 * ((7 + 2 * Real.sqrt 10) / 60) * (5 - Real.sqrt 10) ^ 5
    + 2 * ((7 - 2 * Real.sqrt 10) / 60) * (5 + Real.sqrt 10) ^ 5 = 825 := by
  surd_facts
  linear_combination (-2*(Real.sqrt 10)^4/15 - 23*(Real.sqrt 10)^2 - 190/3) * h10


/-! ## Exactness, positivity and degree -/

namespace T6

lemma A_nonneg : 0 ≤ A := by unfold A; positivity
lemma B_nonneg : 0 ≤ B := by unfold B; linarith [sqrt33_lt_six]
lemma C_nonneg : 0 ≤ C := by unfold C; norm_num
lemma R_nonneg : 0 ≤ R := by unfold R; positivity
lemma S_nonneg : 0 ≤ S := by unfold S; linarith [sqrt3_lt]

/-- The 21-point rule reproduces every Gaussian moment of total degree at most nine. -/
theorem exact : ∀ i j : ℕ, i + j ≤ 9 → psum rule i j = gm i * gm j := by
  unfold rule
  apply plane21_exact
  intro k l hlk hkl
  rw [Real.sq_sqrt A_nonneg, Real.sq_sqrt B_nonneg, Real.sq_sqrt C_nonneg, Real.sq_sqrt R_nonneg,
    Real.sq_sqrt S_nonneg]
  have hk : k ≤ 4 := by omega
  interval_cases k <;> interval_cases l <;>
    first
    | omega
    | exact E_0_0 | exact E_1_0 | exact E_1_1 | exact E_2_0 | exact E_2_1 | exact E_2_2
    | exact E_3_0 | exact E_3_1 | exact E_4_0

/-- Every weight is positive. -/
theorem weights_pos : 0 < w0 ∧ 0 < wa ∧ 0 < wb ∧ 0 < wc ∧ 0 < wm := by
  refine ⟨by norm_num [w0], ?_, ?_, by norm_num [wc], by norm_num [wm]⟩
  · unfold wa; linarith [sqrt33_lt_six]
  · unfold wb; positivity

/-- The degree is exactly nine: `∑ w x^10 = 834` while `E X^10 = 945`. -/
theorem not_exact_deg10 : psum rule 10 0 ≠ gm 10 * gm 0 := by
  show psum rule (2 * 5) (2 * 0) ≠ gm (2 * 5) * gm (2 * 0)
  unfold rule
  rw [plane21_even, Real.sq_sqrt A_nonneg, Real.sq_sqrt B_nonneg, Real.sq_sqrt C_nonneg,
    Real.sq_sqrt R_nonneg, Real.sq_sqrt S_nonneg, E_5_0, gm_two_mul_5, gm_two_mul_0]
  norm_num

end T6

namespace S20

lemma e_lt : Real.sqrt (60 + 24 * Real.sqrt 3) < 12 + 2 * Real.sqrt 3 := by
  have h3 := Real.sqrt_nonneg 3
  have he : Real.sqrt (60 + 24 * Real.sqrt 3) ^ 2 = 60 + 24 * Real.sqrt 3 :=
    Real.sq_sqrt (by positivity)
  have hv : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  by_contra hcon
  push Not at hcon
  have hs : 0 ≤ 12 + 2 * Real.sqrt 3 := by positivity
  have := mul_self_le_mul_self hs hcon
  nlinarith [he, hv, h3]

lemma A_nonneg : 0 ≤ A := by unfold A; norm_num
lemma B_nonneg : 0 ≤ B := by unfold B; linarith [sqrt3_gt]
lemma C_nonneg : 0 ≤ C := by unfold C; positivity
lemma R_nonneg : 0 ≤ R := by unfold R; positivity
lemma S_nonneg : 0 ≤ S := by unfold S; linarith [e_lt]

/-- The stored rule, in closed form, reproduces every Gaussian moment of degree at most nine. -/
theorem exact : ∀ i j : ℕ, i + j ≤ 9 → psum rule i j = gm i * gm j := by
  unfold rule
  apply plane21_exact
  intro k l hlk hkl
  rw [Real.sq_sqrt A_nonneg, Real.sq_sqrt B_nonneg, Real.sq_sqrt C_nonneg, Real.sq_sqrt R_nonneg,
    Real.sq_sqrt S_nonneg]
  have hk : k ≤ 4 := by omega
  interval_cases k <;> interval_cases l <;>
    first
    | omega
    | exact E_0_0 | exact E_1_0 | exact E_1_1 | exact E_2_0 | exact E_2_1 | exact E_2_2
    | exact E_3_0 | exact E_3_1 | exact E_4_0

/-- The four orbit weights are positive (the origin weight is zero). -/
theorem weights_pos : 0 < wa ∧ 0 < wb ∧ 0 < wc ∧ 0 < wm := by
  refine ⟨by norm_num [wa], by unfold wb; positivity, ?_, ?_⟩
  · unfold wc; linarith [sqrt3_lt]
  · unfold wm; linarith [sqrt3_lt]

/-- With a zero origin weight the rule is the 20-point rule without the origin. -/
theorem rule_eq_twenty (i j : ℕ) :
    psum rule i j
      = psum (plane20 wa (Real.sqrt A) wb (Real.sqrt B) wc (Real.sqrt C) wm (Real.sqrt R)
          (Real.sqrt S)) i j := by
  unfold rule w0
  exact plane21_zero_origin _ _ _ _ _ _ _ _ _ i j

/-- The degree is exactly nine: `∑ w x^10 = (1377 + 267 √3)/2 < 945`. -/
theorem not_exact_deg10 : psum rule 10 0 ≠ gm 10 * gm 0 := by
  show psum rule (2 * 5) (2 * 0) ≠ gm (2 * 5) * gm (2 * 0)
  unfold rule
  rw [plane21_even, Real.sq_sqrt A_nonneg, Real.sq_sqrt B_nonneg, Real.sq_sqrt C_nonneg,
    Real.sq_sqrt R_nonneg, Real.sq_sqrt S_nonneg, E_5_0, gm_two_mul_5, gm_two_mul_0]
  intro h
  linarith [sqrt3_lt]

end S20

/-! ## The five-point rule of the line (`n = 1`) -/

/-- `∑ w x^i` over a weighted list on the line. -/
def lsum (L : List (ℝ × ℝ)) (i : ℕ) : ℝ := (L.map fun q => q.2 * q.1 ^ i).sum

namespace GH5
/-- The five-point Gauss-Hermite rule for `N(0, 1)`: nodes `0, ±√(5 ∓ √10)`. -/
def rule : List (ℝ × ℝ) :=
  [(0, 8 / 15),
   (Real.sqrt (5 - Real.sqrt 10), (7 + 2 * Real.sqrt 10) / 60),
   (-Real.sqrt (5 - Real.sqrt 10), (7 + 2 * Real.sqrt 10) / 60),
   (Real.sqrt (5 + Real.sqrt 10), (7 - 2 * Real.sqrt 10) / 60),
   (-Real.sqrt (5 + Real.sqrt 10), (7 - 2 * Real.sqrt 10) / 60)]

lemma inner_nonneg : 0 ≤ 5 - Real.sqrt 10 := by linarith [sqrt10_lt]
lemma outer_nonneg : 0 ≤ 5 + Real.sqrt 10 := by positivity

lemma odd {i : ℕ} (hi : Odd i) : lsum rule i = 0 := by
  have h0 : (0 : ℝ) ^ i = 0 := zero_pow (by rcases hi with ⟨m, rfl⟩; omega)
  simp only [lsum, rule, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Odd.neg_pow hi,
    h0]
  ring

lemma even (k : ℕ) :
    lsum rule (2 * k) = 8 / 15 * 0 ^ k + 2 * ((7 + 2 * Real.sqrt 10) / 60) * (5 - Real.sqrt 10) ^ k
      + 2 * ((7 - 2 * Real.sqrt 10) / 60) * (5 + Real.sqrt 10) ^ k := by
  simp only [lsum, rule, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, pow_mul, neg_sq,
    Real.sq_sqrt inner_nonneg, Real.sq_sqrt outer_nonneg]
  ring

/-- The five-point rule reproduces `E X^i` for every `i ≤ 9`, with positive weights. -/
theorem exact : ∀ i : ℕ, i ≤ 9 → lsum rule i = gm i := by
  intro i hi
  rcases Nat.even_or_odd i with ⟨k, rfl⟩ | hodd
  · rw [← two_mul, even]
    have hk : k ≤ 4 := by omega
    interval_cases k
    · exact even_0
    · exact even_1
    · exact even_2
    · exact even_3
    · exact even_4
  · rw [odd hodd, gm_of_odd hodd]

theorem weights_pos : 0 < (7 + 2 * Real.sqrt 10) / 60 ∧ 0 < (7 - 2 * Real.sqrt 10) / 60 := by
  constructor
  · positivity
  · linarith [sqrt10_lt]

/-- Degree exactly nine: `∑ w x^10 = 825 ≠ 945`. -/
theorem not_exact_deg10 : lsum rule 10 ≠ gm 10 := by
  show lsum rule (2 * 5) ≠ gm (2 * 5)
  rw [even, even_5, gm_two_mul_5]
  norm_num

end GH5

end StatsLab.Cubature
