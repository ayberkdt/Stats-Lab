/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

A sparsity barrier for Gaussian cubature with non-negative weights.
-/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Positive Gaussian rules need nodes with many non-zero coordinates

Let a rule have nodes `x p ∈ ℝ^d` and **non-negative** weights `w p`, and let it reproduce
the fourth-order moments of `N(0, I_d)`: `∑ w x_i² x_j² = 3` for `i = j` and `1` otherwise
(true for every rule of degree at least four, in particular for degree five and nine).

`sparse_node_bound`: if every node has at most `k` non-zero coordinates, then
`d (d + 2) ≤ 3 k d`; hence (`dense_node_needed`) `d + 2 ≤ 3 k`. In words: some node has
at least `(d + 2) / 3` non-zero coordinates.

Proof: Cauchy–Schwarz on the support of each node gives `(∑ x_i²)² ≤ k ∑ x_i⁴`;
summing with the weights, the left side is `∑_{i,j} E x_i² x_j² = d (d + 2)` and the right
side `k ∑_i E x_i⁴ = 3 k d`.

Consequence (paper, `docs/research/formal-verification/README.md`, §C3): in a fully
symmetric rule the orbit of a node with `k` non-zero coordinates has at least
`2^k C(d, k)` points, so a fully symmetric rule of degree `≥ 5` with non-negative weights
has at least `min_{k ≥ (d+2)/3} 2^k C(d, k)` points, which grows exponentially in `d`.
No symmetry and no structure is assumed in this file.
-/

open Finset

namespace StatsLab.Cubature

variable {ι : Type*} {d : ℕ}

/-- The non-zero coordinates of a node. -/
noncomputable def support (y : Fin d → ℝ) : Finset (Fin d) := univ.filter fun i => y i ≠ 0

/-- Cauchy–Schwarz on the support of a node. -/
lemma sq_norm_sq_le (y : Fin d → ℝ) :
    (∑ i, y i ^ 2) ^ 2 ≤ (support y).card * ∑ i, y i ^ 4 := by
  have h1 : ∑ i, y i ^ 2 = ∑ i ∈ support y, y i ^ 2 := by
    rw [support, sum_filter]
    refine sum_congr rfl fun i _ => ?_
    by_cases h : y i = 0 <;> simp [h]
  have h2 : ∑ i, y i ^ 4 = ∑ i ∈ support y, (y i ^ 2) ^ 2 := by
    rw [support, sum_filter]
    refine sum_congr rfl fun i _ => ?_
    by_cases h : y i = 0
    · simp [h]
    · rw [if_pos h]
      ring
  rw [h1, h2]
  exact sq_sum_le_card_mul_sum_sq

/-- `∑_j (if i = j then 3 else 1) = d + 2`. -/
lemma sum_ite_three (i : Fin d) : ∑ j, (if i = j then (3 : ℝ) else 1) = d + 2 := by
  have : (fun j => if i = j then (3 : ℝ) else 1) = fun j => 1 + if i = j then 2 else 0 := by
    funext j
    split_ifs <;> norm_num
  rw [this, sum_add_distrib, sum_ite_eq]
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, mem_univ, if_true]

/-- **Sparsity barrier.** -/
theorem sparse_node_bound (s : Finset ι) (w : ι → ℝ) (x : ι → Fin d → ℝ)
    (hw : ∀ p ∈ s, 0 ≤ w p) {k : ℕ} (hk : ∀ p ∈ s, (support (x p)).card ≤ k)
    (hex : ∀ i j : Fin d, ∑ p ∈ s, w p * (x p i ^ 2 * x p j ^ 2) = if i = j then 3 else 1) :
    (d : ℝ) * (d + 2) ≤ 3 * k * d := by
  have hA : ∑ p ∈ s, w p * (∑ i, x p i ^ 2) ^ 2 = d * (d + 2) := by
    calc
      ∑ p ∈ s, w p * (∑ i, x p i ^ 2) ^ 2
          = ∑ p ∈ s, ∑ i, ∑ j, w p * (x p i ^ 2 * x p j ^ 2) := by
            refine sum_congr rfl fun p _ => ?_
            rw [sq, sum_mul_sum, mul_sum]
            refine sum_congr rfl fun i _ => ?_
            rw [mul_sum]
      _ = ∑ i, ∑ j, ∑ p ∈ s, w p * (x p i ^ 2 * x p j ^ 2) := by
            rw [sum_comm]
            refine sum_congr rfl fun i _ => ?_
            rw [sum_comm]
      _ = ∑ i : Fin d, ∑ j : Fin d, (if i = j then (3 : ℝ) else 1) := by
            refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => hex i j
      _ = d * (d + 2) := by
            simp only [sum_ite_three, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hB : ∑ p ∈ s, w p * ∑ i, x p i ^ 4 = 3 * d := by
    calc
      ∑ p ∈ s, w p * ∑ i, x p i ^ 4 = ∑ p ∈ s, ∑ i, w p * (x p i ^ 2 * x p i ^ 2) := by
            refine sum_congr rfl fun p _ => ?_
            rw [mul_sum]
            refine sum_congr rfl fun i _ => ?_
            ring
      _ = ∑ i, ∑ p ∈ s, w p * (x p i ^ 2 * x p i ^ 2) := sum_comm
      _ = ∑ _i : Fin d, (3 : ℝ) := sum_congr rfl fun i _ => by rw [hex i i, if_pos rfl]
      _ = 3 * d := by
            simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
            ring
  have hle : ∀ p ∈ s, w p * (∑ i, x p i ^ 2) ^ 2 ≤ w p * ((k : ℝ) * ∑ i, x p i ^ 4) := by
    intro p hp
    refine mul_le_mul_of_nonneg_left ((sq_norm_sq_le (x p)).trans ?_) (hw p hp)
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast hk p hp)
      (sum_nonneg fun i _ => by positivity)
  have hsum := sum_le_sum hle
  have he : ∑ p ∈ s, w p * ((k : ℝ) * ∑ i, x p i ^ 4) = k * (3 * d) := by
    rw [← hB, mul_sum]
    refine sum_congr rfl fun p _ => ?_
    ring
  rw [hA, he] at hsum
  linarith

/-- **Some node has at least `(d + 2) / 3` non-zero coordinates.** -/
theorem dense_node_needed (s : Finset ι) (w : ι → ℝ) (x : ι → Fin d → ℝ)
    (hw : ∀ p ∈ s, 0 ≤ w p) {k : ℕ} (hk : ∀ p ∈ s, (support (x p)).card ≤ k)
    (hex : ∀ i j : Fin d, ∑ p ∈ s, w p * (x p i ^ 2 * x p j ^ 2) = if i = j then 3 else 1)
    (hd : 0 < d) : d + 2 ≤ 3 * k := by
  have h := sparse_node_bound s w x hw hk hex
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have : (d : ℝ) + 2 ≤ 3 * k := by
    have h' : (d : ℝ) * (d + 2) ≤ d * (3 * k) := by linarith
    exact le_of_mul_le_mul_left h' hd'
  exact_mod_cast this

end StatsLab.Cubature
