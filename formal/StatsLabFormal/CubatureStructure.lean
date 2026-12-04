/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

ADR-0319, Decision 2 and 3: structural facts about weighted point sets in `ℝⁿ`.
-/
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Data.Fintype.Card

/-!
# Which orbits a degree-nine Gaussian rule needs

A cubature rule is a finite family of points `x p ∈ ℝⁿ` with real weights `w p`
(of any sign). Nothing below assumes symmetry unless a hypothesis says so.

* `sum_x6y2_eq_sum_x4y4`: if every point has all its non-zero coordinates of
  one absolute value (every point of an orbit of `(r, …, r, 0, …, 0)` does), the
  rule gives `x_i^6 x_j^2` and `x_i^4 x_j^4` the same value. Their Gaussian
  moments are `15` and `9`, so (`no_degree_eight_of_equal_moduli`) no such rule
  is exact in degree eight: a rule of degree nine needs a point with two
  different non-zero moduli (the mixed orbit of ADR-0319). This holds for any
  weights, positive or not, and any number of points.
* `no_degree_eight_of_small_support`: for `n ≥ 4`, if every point has a zero
  among four fixed distinct coordinates, `x_i^2 x_j^2 x_k^2 x_l^2` (moment `1`)
  gets the value `0`: a rule of degree eight needs a point with at least four
  non-zero coordinates (ADR-0319, Decision 3).
* `sum_odd_eq_zero`: a rule invariant under the sign change of one coordinate
  (as a weighted set) gives every monomial odd in that coordinate the value
  zero, which is why only the even monomials enter the equations.
-/

open Finset

namespace StatsLab.Cubature

variable {ι : Type*} {n : ℕ}

/-- Points whose non-zero coordinates share one absolute value give `x_i^6 x_j^2` and
`x_i^4 x_j^4` the same weighted sum, whatever the weights. -/
theorem sum_x6y2_eq_sum_x4y4 (s : Finset ι) (w : ι → ℝ) (x : ι → Fin n → ℝ) (i j : Fin n)
    (h : ∀ p ∈ s, x p i ≠ 0 → x p j ≠ 0 → |x p i| = |x p j|) :
    ∑ p ∈ s, w p * x p i ^ 6 * x p j ^ 2 = ∑ p ∈ s, w p * x p i ^ 4 * x p j ^ 4 := by
  refine Finset.sum_congr rfl fun p hp => ?_
  by_cases hi : x p i = 0
  · simp [hi]
  by_cases hj : x p j = 0
  · simp [hj]
  have hsq : x p i ^ 2 = x p j ^ 2 := by
    rw [← sq_abs (x p i), h p hp hi hj, sq_abs]
  linear_combination (w p * x p i ^ 4 * x p j ^ 2) * hsq

/-- Hence such a rule cannot reproduce both `E x^6 y^2 = 15` and `E x^4 y^4 = 9`. -/
theorem no_degree_eight_of_equal_moduli (s : Finset ι) (w : ι → ℝ) (x : ι → Fin n → ℝ)
    (i j : Fin n) (h : ∀ p ∈ s, x p i ≠ 0 → x p j ≠ 0 → |x p i| = |x p j|) :
    ¬ (∑ p ∈ s, w p * x p i ^ 6 * x p j ^ 2 = 15 ∧ ∑ p ∈ s, w p * x p i ^ 4 * x p j ^ 4 = 9) := by
  rintro ⟨h15, h9⟩
  have := sum_x6y2_eq_sum_x4y4 s w x i j h
  rw [h15, h9] at this
  norm_num at this

/-- If every point has a zero among the coordinates `i, j, k, l`, the monomial
`x_i^2 x_j^2 x_k^2 x_l^2` has weighted sum zero. -/
theorem sum_four_squares_eq_zero (s : Finset ι) (w : ι → ℝ) (x : ι → Fin n → ℝ)
    (i j k l : Fin n) (h : ∀ p ∈ s, x p i = 0 ∨ x p j = 0 ∨ x p k = 0 ∨ x p l = 0) :
    ∑ p ∈ s, w p * x p i ^ 2 * x p j ^ 2 * x p k ^ 2 * x p l ^ 2 = 0 := by
  refine Finset.sum_eq_zero fun p hp => ?_
  rcases h p hp with h0 | h0 | h0 | h0 <;> simp [h0]

/-- Hence such a rule cannot reproduce `E x_i^2 x_j^2 x_k^2 x_l^2 = 1`. -/
theorem no_degree_eight_of_small_support (s : Finset ι) (w : ι → ℝ) (x : ι → Fin n → ℝ)
    (i j k l : Fin n) (h : ∀ p ∈ s, x p i = 0 ∨ x p j = 0 ∨ x p k = 0 ∨ x p l = 0) :
    ∑ p ∈ s, w p * x p i ^ 2 * x p j ^ 2 * x p k ^ 2 * x p l ^ 2 ≠ 1 := by
  rw [sum_four_squares_eq_zero s w x i j k l h]
  norm_num

/-- A point with fewer than four non-zero coordinates has a zero among any four distinct
coordinates, so `sum_four_squares_eq_zero` applies to rules built from such points. -/
theorem zero_among_four (y : Fin n → ℝ) (i j k l : Fin n)
    (hij : i ≠ j) (hik : i ≠ k) (hil : i ≠ l) (hjk : j ≠ k) (hjl : j ≠ l) (hkl : k ≠ l)
    (hsupp : (univ.filter fun m => y m ≠ 0).card < 4) :
    y i = 0 ∨ y j = 0 ∨ y k = 0 ∨ y l = 0 := by
  by_contra hne
  push Not at hne
  obtain ⟨hi, hj, hk, hl⟩ := hne
  have hsub : ({i, j, k, l} : Finset (Fin n)) ⊆ univ.filter fun m => y m ≠ 0 := by
    intro m hm
    simp only [mem_insert, mem_singleton] at hm
    simp only [mem_filter, mem_univ, true_and]
    rcases hm with rfl | rfl | rfl | rfl <;> assumption
  have hcard : ({i, j, k, l} : Finset (Fin n)).card = 4 := by
    rw [card_insert_of_notMem (by simp [hij, hik, hil]),
      card_insert_of_notMem (by simp [hjk, hjl]),
      card_insert_of_notMem (by simp [hkl]), card_singleton]
  have := card_le_card hsub
  omega

/-- **Odd monomials vanish under a sign symmetry.** Let `σ` be an involution of the index
set that changes the sign of coordinate `k` and keeps the other coordinates and the weight.
Then every monomial `∏ x_m^(α m)` with `α k` odd has weighted sum zero. -/
theorem sum_odd_eq_zero (s : Finset ι) (w : ι → ℝ) (x : ι → Fin n → ℝ) (k : Fin n)
    (α : Fin n → ℕ) (hα : Odd (α k)) (σ : ι → ι) (hσs : ∀ p ∈ s, σ p ∈ s)
    (hσσ : ∀ p ∈ s, σ (σ p) = p) (hw : ∀ p ∈ s, w (σ p) = w p)
    (hxk : ∀ p ∈ s, x (σ p) k = - x p k) (hxm : ∀ p ∈ s, ∀ m, m ≠ k → x (σ p) m = x p m) :
    ∑ p ∈ s, w p * ∏ m, x p m ^ α m = 0 := by
  have hsplit : ∀ q : ι, ∏ m, x q m ^ α m = x q k ^ α k * ∏ m ∈ univ.erase k, x q m ^ α m :=
    fun q => (Finset.mul_prod_erase univ (fun m => x q m ^ α m) (mem_univ k)).symm
  have hflip : ∀ p ∈ s, w (σ p) * ∏ m, x (σ p) m ^ α m = -(w p * ∏ m, x p m ^ α m) := by
    intro p hp
    rw [hsplit (σ p), hsplit p, hw p hp, hxk p hp, Odd.neg_pow hα]
    have hrest : ∏ m ∈ univ.erase k, x (σ p) m ^ α m = ∏ m ∈ univ.erase k, x p m ^ α m :=
      Finset.prod_congr rfl fun m hm => by rw [hxm p hp m (ne_of_mem_erase hm)]
    rw [hrest]
    ring
  refine Finset.sum_involution (fun p _ => σ p) (fun p hp => by rw [hflip p hp]; ring) ?_
    (fun p hp => hσs p hp) (fun p hp => hσσ p hp)
  intro p hp hne hfix
  apply hne
  have hfix' : σ p = p := hfix
  have h0 : x p k = 0 := by
    have := hxk p hp
    rw [hfix'] at this
    linarith
  rw [hsplit p, h0, zero_pow (by rcases hα with ⟨r, hr⟩; omega)]
  ring

end StatsLab.Cubature
