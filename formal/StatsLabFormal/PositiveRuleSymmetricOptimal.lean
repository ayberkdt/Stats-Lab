/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Stroud's rule 5-3 (rescaled to `N(0, I_d)`) in every dimension `d ≥ 3`, and the exact minimum
`2^d + 2d`.
-/
import StatsLabFormal.PositiveRuleSymmetric
import StatsLabFormal.GaussianMoments
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.Tactic

/-!
# The minimum `2^d + 2d` is attained: Stroud's rule 5-3

For `d ≥ 3` put `r₁² = (d+2)/2`, `r₂² = (d+2)/(d−2)`, `w₁ = 4/(d+2)²` and
`w₂ = (d−2)²/(2^d (d+2)²)`. The rule puts the weight `w₁` on the `2d` points `±r₁ eᵢ` and the
weight `w₂` on the `2^d` points `(±r₂, …, ±r₂)`. Stroud lists 5-3 for the weight
`exp(−|x|²)`; scaling the radii by `√2` gives this rule for `N(0, I_d)` (the page of Stroud's
book was not checked). The same rule is the fourth-order conjugate unscented transform CUT4-G.
The moment equations fix radii and orbit weights uniquely for this node structure
(`docs/research/formal-verification/README.md`, §C3c), so any correct published version agrees.

* `Stroud53.exact_mono`: the rule integrates every monomial of degree at most five exactly for the
  standard Gaussian measure `N(0, I_d) = Measure.pi (fun _ => gaussianReal 0 1)`.
* `Stroud53.w1_pos`, `Stroud53.w2_pos`: both weights are positive.
* `Stroud53.card_nodes`: the `2^d + 2d` points are distinct.
* `Stroud53.signPermClosed`: the node set is closed under sign changes and permutations.
* `min_card_eq`: among node sets closed under sign changes and permutations that carry a
  non-negative rule exact to degree four, the smallest has exactly `2^d + 2d` points, and a
  positive rule exact to degree five attains it.

Odd monomials vanish because the rule is invariant under the change of sign of one
coordinate (`Q_flip`). An even monomial of degree at most five is `1`, `x_k²`, `x_k⁴` or
`x_k² x_l²` (`shapes`), and these four values are checked directly.
-/

open Finset MeasureTheory ProbabilityTheory

namespace StatsLab.Cubature

namespace Stroud53

variable {d : ℕ}

/-- The radius of the axis points. -/
noncomputable def r1 (d : ℕ) : ℝ := √(((d : ℝ) + 2) / 2)

/-- The radius (per coordinate) of the cube points. -/
noncomputable def r2 (d : ℕ) : ℝ := √(((d : ℝ) + 2) / ((d : ℝ) - 2))

/-- The weight of an axis point. -/
noncomputable def w1 (d : ℕ) : ℝ := 4 / ((d : ℝ) + 2) ^ 2

/-- The weight of a cube point. -/
noncomputable def w2 (d : ℕ) : ℝ := ((d : ℝ) - 2) ^ 2 / (2 ^ d * ((d : ℝ) + 2) ^ 2)

lemma sub_two_pos (hd : 3 ≤ d) : (0 : ℝ) < (d : ℝ) - 2 := by
  have : (3 : ℝ) ≤ d := by exact_mod_cast hd
  linarith

lemma r1_sq : r1 d ^ 2 = ((d : ℝ) + 2) / 2 := Real.sq_sqrt (by positivity)

lemma r2_sq (hd : 3 ≤ d) : r2 d ^ 2 = ((d : ℝ) + 2) / ((d : ℝ) - 2) :=
  Real.sq_sqrt (div_nonneg (by positivity) (sub_two_pos hd).le)

lemma r1_pos : 0 < r1 d := Real.sqrt_pos.mpr (by positivity)

lemma r2_pos (hd : 3 ≤ d) : 0 < r2 d := Real.sqrt_pos.mpr (div_pos (by positivity) (sub_two_pos hd))

lemma w1_pos : 0 < w1 d := by unfold w1; positivity

lemma w2_pos (hd : 3 ≤ d) : 0 < w2 d := by
  unfold w2
  exact div_pos (pow_pos (sub_two_pos hd) 2) (by positivity)

/-- The cube point with the coordinates in `U` negative. -/
noncomputable def cubePt (d : ℕ) (U : Finset (Fin d)) : Fin d → ℝ := flipOn U fun _ => r2 d

/-- The rule applied to `f`. -/
noncomputable def Q (d : ℕ) (f : (Fin d → ℝ) → ℝ) : ℝ :=
  w1 d * ∑ i : Fin d, (f (Pi.single i (r1 d)) + f (Pi.single i (-r1 d))) +
    w2 d * ∑ U : Finset (Fin d), f (cubePt d U)

/-- The monomial `x^α`. -/
def mono (α : Fin d → ℕ) (x : Fin d → ℝ) : ℝ := ∏ j, x j ^ α j

/-! ### Invariance under the change of sign of one coordinate -/

lemma flipOn_flipOn (U V : Finset (Fin d)) (y : Fin d → ℝ) :
    flipOn U (flipOn V y) = flipOn (symmDiff U V) y := by
  ext i
  simp only [flipOn, Finset.mem_symmDiff]
  by_cases hU : i ∈ U <;> by_cases hV : i ∈ V <;> simp [hU, hV]

lemma flipOn_single (U : Finset (Fin d)) (i : Fin d) (t : ℝ) :
    flipOn U (Pi.single i t) = Pi.single i (if i ∈ U then -t else t) := by
  ext j
  simp only [flipOn]
  by_cases hj : j = i
  · rw [hj]
    simp
  · simp [hj]

lemma Q_neg (f : (Fin d → ℝ) → ℝ) : Q d (fun x => -f x) = -Q d f := by
  unfold Q
  simp only [sum_add_distrib, sum_neg_distrib]
  ring

lemma Q_flip (f : (Fin d → ℝ) → ℝ) (k : Fin d) :
    Q d (fun x => f (flipOn {k} x)) = Q d f := by
  unfold Q
  congr 1
  · congr 1
    refine sum_congr rfl fun i _ => ?_
    simp only [flipOn_single, Finset.mem_singleton]
    by_cases hi : i = k
    · rw [if_pos hi, if_pos hi, neg_neg, add_comm]
    · rw [if_neg hi, if_neg hi]
  · congr 1
    simp only [cubePt, flipOn_flipOn]
    exact Fintype.sum_equiv ((symmDiff_right_involutive ({k} : Finset (Fin d))).toPerm _)
      (fun U => f (flipOn (symmDiff {k} U) fun _ => r2 d)) (fun U => f (flipOn U fun _ => r2 d))
      fun U => rfl

lemma mono_flip (α : Fin d → ℕ) (k : Fin d) (x : Fin d → ℝ) :
    mono α (flipOn {k} x) = (-1) ^ α k * mono α x := by
  unfold mono
  rw [← mul_prod_erase univ _ (mem_univ k), ← mul_prod_erase univ (fun j => x j ^ α j) (mem_univ k)]
  have hrest : ∏ j ∈ univ.erase k, flipOn {k} x j ^ α j = ∏ j ∈ univ.erase k, x j ^ α j :=
    prod_congr rfl fun j hj => by simp [flipOn, ne_of_mem_erase hj]
  have hk : flipOn {k} x k = -x k := by simp [flipOn]
  rw [hrest, hk, neg_pow]
  ring

lemma Q_mono_odd (α : Fin d → ℕ) {k : Fin d} (hk : Odd (α k)) : Q d (mono α) = 0 := by
  have h := Q_flip (d := d) (mono α) k
  simp only [mono_flip, hk.neg_one_pow, neg_one_mul] at h
  have hneg := Q_neg (d := d) (mono α)
  linarith

/-! ### The four even monomials of degree at most five -/

lemma Q_one : Q d (fun _ => 1) = 2 * d * w1 d + 2 ^ d * w2 d := by
  unfold Q
  simp only [sum_const, card_univ, Fintype.card_fin, Fintype.card_finset, nsmul_eq_mul]
  push_cast
  ring

lemma Q_pow_coord (k : Fin d) {n : ℕ} (hn : Even n) (hn0 : n ≠ 0) :
    Q d (fun x => x k ^ n) = 2 * r1 d ^ n * w1 d + 2 ^ d * r2 d ^ n * w2 d := by
  have hax : ∑ i : Fin d, ((Pi.single i (r1 d) : Fin d → ℝ) k ^ n +
      (Pi.single i (-r1 d) : Fin d → ℝ) k ^ n) = 2 * r1 d ^ n := by
    rw [Fintype.sum_eq_single k]
    · simp only [Pi.single_eq_same, hn.neg_pow]
      ring
    · intro i hi
      simp [Ne.symm hi, zero_pow hn0]
  have hcube : ∑ U : Finset (Fin d), cubePt d U k ^ n = 2 ^ d * r2 d ^ n := by
    have h1 : ∀ U : Finset (Fin d), cubePt d U k ^ n = r2 d ^ n := fun U => by
      simp only [cubePt, flipOn]
      split_ifs
      · exact hn.neg_pow _
      · rfl
    simp only [h1, sum_const, card_univ, Fintype.card_finset, Fintype.card_fin, nsmul_eq_mul]
    push_cast
    ring
  unfold Q
  simp only [hax, hcube]
  ring

lemma Q_pair {k l : Fin d} (hkl : k ≠ l) :
    Q d (fun x => x k ^ 2 * x l ^ 2) = 2 ^ d * r2 d ^ 4 * w2 d := by
  have hax : ∀ (i : Fin d) (t : ℝ),
      (Pi.single i t : Fin d → ℝ) k ^ 2 * (Pi.single i t : Fin d → ℝ) l ^ 2 = 0 := by
    intro i t
    by_cases hik : k = i
    · rw [← hik]
      simp [Ne.symm hkl]
    · simp [Pi.single_apply, hik]
  have hcube : ∀ U : Finset (Fin d), cubePt d U k ^ 2 * cubePt d U l ^ 2 = r2 d ^ 4 := by
    intro U
    simp only [cubePt, flipOn]
    split_ifs <;> ring
  unfold Q
  simp only [hax, hcube, add_zero, sum_const_zero, mul_zero, zero_add, sum_const, card_univ,
    Fintype.card_finset, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  ring

lemma prod_pow_single (x : Fin d → ℝ) (k : Fin d) (n : ℕ) :
    ∏ j, x j ^ (Pi.single k n : Fin d → ℕ) j = x k ^ n := by
  rw [Fintype.prod_eq_single k]
  · simp
  · intro j hj
    simp [hj]

lemma mono_single (k : Fin d) (n : ℕ) : mono (Pi.single k n) = fun x => x k ^ n := by
  funext x
  exact prod_pow_single x k n

lemma mono_pair (k l : Fin d) :
    mono (Pi.single k 2 + Pi.single l 2) = fun x => x k ^ 2 * x l ^ 2 := by
  funext x
  unfold mono
  simp only [Pi.add_apply, pow_add, prod_mul_distrib, prod_pow_single]

lemma gm_zero : gm 0 = 1 := by simpa using gm_two_mul_0

lemma gm_two : gm 2 = 1 := by simpa using gm_two_mul_1

lemma gm_four : gm 4 = 3 := by simpa using gm_two_mul_2

lemma prod_gm_single (k : Fin d) (n : ℕ) : ∏ j, gm ((Pi.single k n : Fin d → ℕ) j) = gm n := by
  rw [Fintype.prod_eq_single k]
  · simp
  · intro j hj
    simp [hj, gm_zero]

lemma prod_gm_pair {k l : Fin d} (hkl : k ≠ l) :
    ∏ j, gm ((Pi.single k 2 + Pi.single l 2 : Fin d → ℕ) j) = 1 := by
  have hl : l ∈ univ.erase k := mem_erase.mpr ⟨Ne.symm hkl, mem_univ l⟩
  rw [← mul_prod_erase univ _ (mem_univ k), ← mul_prod_erase (univ.erase k) _ hl]
  have hrest : ∏ j ∈ (univ.erase k).erase l, gm ((Pi.single k 2 + Pi.single l 2 : Fin d → ℕ) j)
      = 1 := by
    refine prod_eq_one fun j hj => ?_
    have hjl : j ≠ l := ne_of_mem_erase hj
    have hjk : j ≠ k := ne_of_mem_erase (mem_of_mem_erase hj)
    simp [hjl, hjk, gm_zero]
  rw [hrest]
  simp [hkl, Ne.symm hkl, gm_two]

lemma sum_single (k : Fin d) (n : ℕ) : ∑ j, (Pi.single k n : Fin d → ℕ) j = n := by
  rw [Fintype.sum_eq_single k]
  · simp
  · intro j hj
    simp [hj]

/-- An even exponent vector of degree at most five has one of four shapes. -/
lemma shapes (α : Fin d → ℕ) (hev : ∀ j, Even (α j)) (hs : ∑ j, α j ≤ 5) :
    α = 0 ∨ (∃ k, α = Pi.single k 2) ∨ (∃ k, α = Pi.single k 4) ∨
      (∃ k l, k ≠ l ∧ α = Pi.single k 2 + Pi.single l 2) := by
  by_cases h0 : ∀ j, α j = 0
  · left
    funext j
    exact h0 j
  simp only [not_forall] at h0
  obtain ⟨k, hk⟩ := h0
  have hsplit : α k + ∑ j ∈ univ.erase k, α j = ∑ j, α j := add_sum_erase _ _ (mem_univ k)
  obtain ⟨mk, hmk⟩ := hev k
  by_cases hrest : ∀ j ∈ univ.erase k, α j = 0
  · have hsum0 : ∑ j ∈ univ.erase k, α j = 0 := sum_eq_zero hrest
    have hα : α = Pi.single k (α k) := by
      funext j
      by_cases hj : j = k
      · rw [hj]
        simp
      · simp [hj, hrest j (mem_erase.mpr ⟨hj, mem_univ j⟩)]
    have h24 : α k = 2 ∨ α k = 4 := by omega
    rcases h24 with h | h
    · right; left
      exact ⟨k, by rw [hα, h]⟩
    · right; right; left
      exact ⟨k, by rw [hα, h]⟩
  · simp only [not_forall] at hrest
    obtain ⟨l, hl, hl0⟩ := hrest
    have hlk : l ≠ k := ne_of_mem_erase hl
    obtain ⟨ml, hml⟩ := hev l
    have hsplit2 : α l + ∑ j ∈ (univ.erase k).erase l, α j = ∑ j ∈ univ.erase k, α j :=
      add_sum_erase _ _ hl
    have hk2 : α k = 2 := by omega
    have hl2 : α l = 2 := by omega
    have hz : ∀ j ∈ (univ.erase k).erase l, α j = 0 := by
      intro j hj
      have hle : α j ≤ ∑ i ∈ (univ.erase k).erase l, α i :=
        single_le_sum (fun i _ => Nat.zero_le (α i)) hj
      obtain ⟨mj, hmj⟩ := hev j
      omega
    right; right; right
    refine ⟨k, l, Ne.symm hlk, ?_⟩
    funext j
    simp only [Pi.add_apply, Pi.single_apply]
    by_cases hjk : j = k
    · rw [hjk]
      simp [hk2, Ne.symm hlk]
    · by_cases hjl : j = l
      · rw [hjl]
        simp [hl2, hlk]
      · simp [hjk, hjl, hz j (mem_erase.mpr ⟨hjl, mem_erase.mpr ⟨hjk, mem_univ j⟩⟩)]

/-! ### Exactness -/

/-- `∫ x^α dN(0, I_d) = ∏ⱼ gm (αⱼ)`. -/
lemma integral_mono (α : Fin d → ℕ) :
    ∫ x, mono α x ∂(Measure.pi fun _ : Fin d => gaussianReal 0 1) = ∏ j, gm (α j) :=
  (integral_fintype_prod_eq_prod (fun j (t : ℝ) => t ^ α j)).trans
    (by simp only [integral_gaussian_pow])

/-- **Exactness.** The rule integrates every monomial of degree at most five exactly. -/
theorem exact_mono (hd : 3 ≤ d) (α : Fin d → ℕ) (hα : ∑ j, α j ≤ 5) :
    Q d (mono α) = ∫ x, mono α x ∂(Measure.pi fun _ : Fin d => gaussianReal 0 1) := by
  rw [integral_mono]
  by_cases hodd : ∃ k, Odd (α k)
  · obtain ⟨k, hk⟩ := hodd
    rw [Q_mono_odd α hk]
    exact (prod_eq_zero (mem_univ k) (gm_of_odd hk)).symm
  simp only [not_exists, Nat.not_odd_iff_even] at hodd
  have hne : (d : ℝ) - 2 ≠ 0 := (sub_two_pos hd).ne'
  have h2 : ((d : ℝ) + 2) ≠ 0 := by positivity
  rcases shapes α hodd hα with h | ⟨k, h⟩ | ⟨k, h⟩ | ⟨k, l, hkl, h⟩ <;> subst h
  · have h1 : mono (0 : Fin d → ℕ) = fun _ => 1 := by
      funext x
      simp [mono]
    rw [h1, Q_one]
    simp only [Pi.zero_apply, gm_zero, prod_const_one]
    unfold w1 w2
    field_simp
    ring
  · rw [mono_single, Q_pow_coord k even_two two_ne_zero, prod_gm_single, gm_two, r1_sq,
      r2_sq hd]
    unfold w1 w2
    field_simp
    ring
  · rw [mono_single, Q_pow_coord k (n := 4) ⟨2, by norm_num⟩ (by norm_num), prod_gm_single, gm_four]
    have e1 : r1 d ^ 4 = (r1 d ^ 2) ^ 2 := by ring
    have e2 : r2 d ^ 4 = (r2 d ^ 2) ^ 2 := by ring
    rw [e1, e2, r1_sq, r2_sq hd]
    unfold w1 w2
    field_simp
    ring
  · rw [mono_pair, Q_pair hkl, prod_gm_pair hkl]
    have e2 : r2 d ^ 4 = (r2 d ^ 2) ^ 2 := by ring
    rw [e2, r2_sq hd]
    unfold w2
    field_simp

/-! ### The node set -/

section Nodes

open Classical

/-- The `2^d + 2d` nodes. -/
noncomputable def nodes (d : ℕ) : Finset (Fin d → ℝ) :=
  (univ.image fun i : Fin d => (Pi.single i (r1 d) : Fin d → ℝ)) ∪
    (univ.image fun i : Fin d => (Pi.single i (-r1 d) : Fin d → ℝ)) ∪
    (univ.image fun U : Finset (Fin d) => cubePt d U)

/-- The weight of a node: `w₂` on the cube points (no zero coordinate), `w₁` otherwise. -/
noncomputable def weight (d : ℕ) (x : Fin d → ℝ) : ℝ := if ∀ j, x j ≠ 0 then w2 d else w1 d

lemma cubePt_ne_zero (hd : 3 ≤ d) (U : Finset (Fin d)) (j : Fin d) : cubePt d U j ≠ 0 := by
  have hr := r2_pos hd
  simp only [cubePt, flipOn]
  split_ifs
  · exact neg_ne_zero.mpr hr.ne'
  · exact hr.ne'

lemma exists_ne_of_three (hd : 3 ≤ d) (i : Fin d) : ∃ j, j ≠ i := by
  have : Nontrivial (Fin d) := Fin.nontrivial_iff_two_le.mpr (by omega)
  exact exists_ne i

lemma single_has_zero (hd : 3 ≤ d) (i : Fin d) (t : ℝ) :
    ¬ ∀ j, (Pi.single i t : Fin d → ℝ) j ≠ 0 := by
  obtain ⟨j, hj⟩ := exists_ne_of_three hd i
  exact fun h => h j (by simp [hj])

lemma weight_single (hd : 3 ≤ d) (i : Fin d) (t : ℝ) : weight d (Pi.single i t) = w1 d := by
  unfold weight
  rw [if_neg (single_has_zero hd i t)]

lemma weight_cube (hd : 3 ≤ d) (U : Finset (Fin d)) : weight d (cubePt d U) = w2 d := by
  unfold weight
  rw [if_pos (cubePt_ne_zero hd U)]

lemma single_injective {t : ℝ} (ht : t ≠ 0) :
    Function.Injective fun i : Fin d => (Pi.single i t : Fin d → ℝ) := by
  intro i i' h
  by_contra hne
  have := congrFun h i
  simp only at this
  rw [Pi.single_eq_same, Pi.single_eq_of_ne hne] at this
  exact ht this

lemma cubePt_injective (hd : 3 ≤ d) : Function.Injective (cubePt d) := by
  intro U V h
  ext i
  have hi := congrFun h i
  have hr := r2_pos hd
  simp only [cubePt, flipOn] at hi
  by_cases hU : i ∈ U <;> by_cases hV : i ∈ V <;> simp only [hU, hV, if_true, if_false] at hi
  · simp [hU, hV]
  · exfalso; linarith
  · exfalso; linarith
  · simp [hU, hV]

lemma disjoint_axes :
    Disjoint (univ.image fun i : Fin d => (Pi.single i (r1 d) : Fin d → ℝ))
      (univ.image fun i : Fin d => (Pi.single i (-r1 d) : Fin d → ℝ)) := by
  rw [disjoint_left]
  intro x hx hx'
  obtain ⟨i, -, rfl⟩ := mem_image.mp hx
  obtain ⟨i', -, h⟩ := mem_image.mp hx'
  have := congrFun h i
  have hr := r1_pos (d := d)
  by_cases hii : i = i'
  · rw [hii, Pi.single_eq_same, Pi.single_eq_same] at this
    linarith
  · rw [Pi.single_eq_same, Pi.single_eq_of_ne hii] at this
    linarith

lemma disjoint_axes_cube (hd : 3 ≤ d) :
    Disjoint ((univ.image fun i : Fin d => (Pi.single i (r1 d) : Fin d → ℝ)) ∪
      (univ.image fun i : Fin d => (Pi.single i (-r1 d) : Fin d → ℝ)))
      (univ.image fun U : Finset (Fin d) => cubePt d U) := by
  rw [disjoint_left]
  intro x hx hx'
  obtain ⟨U, -, rfl⟩ := mem_image.mp hx'
  rcases mem_union.mp hx with h | h
  · obtain ⟨i, -, hi⟩ := mem_image.mp h
    have hi' : (Pi.single i (r1 d) : Fin d → ℝ) = cubePt d U := hi
    exact single_has_zero hd i (r1 d) fun j => by rw [hi']; exact cubePt_ne_zero hd U j
  · obtain ⟨i, -, hi⟩ := mem_image.mp h
    have hi' : (Pi.single i (-r1 d) : Fin d → ℝ) = cubePt d U := hi
    exact single_has_zero hd i (-r1 d) fun j => by rw [hi']; exact cubePt_ne_zero hd U j

/-- **The `2^d + 2d` points are distinct.** -/
theorem card_nodes (hd : 3 ≤ d) : (nodes d).card = 2 ^ d + 2 * d := by
  unfold nodes
  rw [card_union_of_disjoint (disjoint_axes_cube hd), card_union_of_disjoint disjoint_axes,
    card_image_of_injective _ (single_injective r1_pos.ne'),
    card_image_of_injective _ (single_injective (neg_ne_zero.mpr r1_pos.ne')),
    card_image_of_injective _ (cubePt_injective hd), card_univ, card_univ, Fintype.card_fin,
    Fintype.card_finset, Fintype.card_fin]
  ring

/-- The weighted sum over the node set is the rule `Q`. -/
theorem sum_nodes (hd : 3 ≤ d) (f : (Fin d → ℝ) → ℝ) :
    ∑ x ∈ nodes d, weight d x * f x = Q d f := by
  unfold nodes
  rw [sum_union (disjoint_axes_cube hd), sum_union disjoint_axes,
    sum_image (single_injective r1_pos.ne').injOn,
    sum_image (single_injective (neg_ne_zero.mpr r1_pos.ne')).injOn,
    sum_image (cubePt_injective hd).injOn]
  simp only [weight_single hd, weight_cube hd]
  unfold Q
  rw [sum_add_distrib, mul_add, mul_sum, mul_sum, mul_sum]

/-- **Positivity of the weights on the nodes.** -/
theorem weight_pos (hd : 3 ≤ d) (x : Fin d → ℝ) : 0 < weight d x := by
  unfold weight
  split_ifs
  · exact w2_pos hd
  · exact w1_pos

/-- Normalisation: the weights sum to one. -/
theorem sum_weight (hd : 3 ≤ d) : ∑ x ∈ nodes d, weight d x = 1 := by
  have h := sum_nodes hd fun _ => 1
  have h0 := exact_mono hd 0 (by simp)
  simp only [mul_one] at h
  rw [h]
  have h1 : mono (0 : Fin d → ℕ) = fun _ => 1 := by
    funext x
    simp [mono]
  rw [integral_mono, h1] at h0
  simpa [gm_zero] using h0

lemma single_comp_perm (i : Fin d) (t : ℝ) (σ : Equiv.Perm (Fin d)) :
    (fun j => (Pi.single i t : Fin d → ℝ) (σ j)) = Pi.single (σ.symm i) t := by
  ext j
  simp only [Pi.single_apply, ← Equiv.eq_symm_apply]

lemma cubePt_comp_perm (U : Finset (Fin d)) (σ : Equiv.Perm (Fin d)) :
    (fun j => cubePt d U (σ j)) = cubePt d (U.map σ.symm.toEmbedding) := by
  ext j
  simp only [cubePt, flipOn, mem_map_equiv, Equiv.symm_symm]

/-- **The node set is closed under sign changes and permutations of coordinates.** -/
theorem signPermClosed : SignPermClosed (nodes d) := by
  constructor
  · intro x hx U
    unfold nodes at hx ⊢
    rcases mem_union.mp hx with h | h
    · rcases mem_union.mp h with h | h
      · obtain ⟨i, -, rfl⟩ := mem_image.mp h
        rw [flipOn_single]
        by_cases hi : i ∈ U
        · rw [if_pos hi]
          exact mem_union_left _ (mem_union_right _ (mem_image_of_mem _ (mem_univ i)))
        · rw [if_neg hi]
          exact mem_union_left _ (mem_union_left _ (mem_image_of_mem _ (mem_univ i)))
      · obtain ⟨i, -, rfl⟩ := mem_image.mp h
        rw [flipOn_single]
        by_cases hi : i ∈ U
        · rw [if_pos hi, neg_neg]
          exact mem_union_left _ (mem_union_left _ (mem_image_of_mem _ (mem_univ i)))
        · rw [if_neg hi]
          exact mem_union_left _ (mem_union_right _ (mem_image_of_mem _ (mem_univ i)))
    · obtain ⟨V, -, rfl⟩ := mem_image.mp h
      have : flipOn U (cubePt d V) = cubePt d (symmDiff U V) := flipOn_flipOn U V _
      rw [this]
      exact mem_union_right _ (mem_image_of_mem _ (mem_univ _))
  · intro x hx σ
    unfold nodes at hx ⊢
    rcases mem_union.mp hx with h | h
    · rcases mem_union.mp h with h | h
      · obtain ⟨i, -, rfl⟩ := mem_image.mp h
        rw [single_comp_perm]
        exact mem_union_left _ (mem_union_left _ (mem_image_of_mem _ (mem_univ _)))
      · obtain ⟨i, -, rfl⟩ := mem_image.mp h
        rw [single_comp_perm]
        exact mem_union_left _ (mem_union_right _ (mem_image_of_mem _ (mem_univ _)))
    · obtain ⟨V, -, rfl⟩ := mem_image.mp h
      rw [cubePt_comp_perm]
      exact mem_union_right _ (mem_image_of_mem _ (mem_univ _))

end Nodes

end Stroud53

open Stroud53

/-- **Optimality.** For `d ≥ 3`, the smallest node set closed under sign changes and
permutations of coordinates that carries a rule with non-negative weights, exact for every
monomial of degree at most four for `N(0, I_d)`, has exactly `2^d + 2d` points; Stroud's rule
`E_n^{r²}: 5-3` attains it with positive weights and is exact to degree five. -/
theorem min_card_eq (hd : 3 ≤ d) :
    (∃ (S : Finset (Fin d → ℝ)) (w : (Fin d → ℝ) → ℝ), (∀ x ∈ S, 0 < w x) ∧
      SignPermClosed S ∧
      (∀ α : Fin d → ℕ, ∑ j, α j ≤ 5 →
        ∑ x ∈ S, w x * mono α x =
          ∫ x, mono α x ∂(Measure.pi fun _ : Fin d => gaussianReal 0 1)) ∧
      S.card = 2 ^ d + 2 * d) ∧
    (∀ (S : Finset (Fin d → ℝ)) (w : (Fin d → ℝ) → ℝ), (∀ x ∈ S, 0 ≤ w x) →
      SignPermClosed S →
      (∀ α : Fin d → ℕ, ∑ j, α j ≤ 4 →
        ∑ x ∈ S, w x * mono α x =
          ∫ x, mono α x ∂(Measure.pi fun _ : Fin d => gaussianReal 0 1)) →
      2 ^ d + 2 * d ≤ S.card) := by
  refine ⟨⟨nodes d, weight d, fun x _ => weight_pos hd x, signPermClosed,
    fun α hα => (sum_nodes hd _).trans (exact_mono hd α hα), card_nodes hd⟩, ?_⟩
  intro S w hw hS hex
  refine card_ge S w hw hS (fun i j => ?_) hd
  by_cases hij : i = j
  · rw [if_pos hij, ← hij]
    have h := hex (Pi.single i 4) (le_of_eq (sum_single i 4))
    rw [integral_mono, prod_gm_single, gm_four, mono_single] at h
    beta_reduce at h
    rw [← h]
    exact sum_congr rfl fun x _ => by ring
  · rw [if_neg hij]
    have h := hex (Pi.single i 2 + Pi.single j 2)
      (by simp [Pi.add_apply, Finset.sum_add_distrib])
    rw [integral_mono, prod_gm_pair hij, mono_pair] at h
    beta_reduce at h
    exact h

end StatsLab.Cubature
