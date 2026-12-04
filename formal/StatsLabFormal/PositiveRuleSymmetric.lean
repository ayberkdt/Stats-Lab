/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

The minimal size of a sign- and permutation-closed positive Gaussian rule of degree four.
-/
import StatsLabFormal.PositiveRuleSparsity
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Data.Finset.Powerset
import Mathlib.Logic.Equiv.Fintype
import Mathlib.Data.Fintype.EquivFin
import Mathlib.Tactic

/-!
# A positive fully symmetric Gaussian rule of degree ≥ 4 has at least `2^d + 2d` nodes

Setting: a finite node set `S ⊆ ℝ^d` with weights `w ≥ 0` that reproduces the
fourth-order moments of `N(0, I_d)`: `∑ w x_i² x_j² = 3` for `i = j` and `1` otherwise
(every rule of degree at least four, in particular degree five).

Symmetry: `S` is closed under every change of sign of coordinates (`flipOn`) and under
every permutation of coordinates. The weights need **not** be invariant; a fully
symmetric rule (invariant under the hyperoctahedral group, weights constant on orbits)
satisfies the hypotheses.

`card_ge`: for `d ≥ 3`, `2^d + 2d ≤ #S`.

The bound is attained for every `d ≥ 3` by the rule with the `2d` points `±r₁ eᵢ` and the
`2^d` points `(±r₂, …, ±r₂)`, `r₁² = (d+2)/2`, `r₂² = (d+2)/(d−2)`, with positive weights
(Stroud's rule 5-3 rescaled to `N(0, I_d)`; the fourth-order conjugate unscented transform).
That rule and the resulting minimum are formalised in `PositiveRuleSymmetricOptimal.lean`.

Proof:
1. `dense_node_needed`: some node has `m ≥ (d+2)/3` non-zero coordinates.
2. If `m < d`, the nodes with `m` non-zero coordinates number at least `2^m C(d,m)`
   (`count_by_support`: every support of size `m` is reached by a permutation and carries
   all `2^m` sign patterns), and `2^m C(d,m) ≥ 2^d + 2d` (`binom_bound`).
3. If `m = d` and the node has two coordinates of different magnitude, its sign class and
   that of the node with the two coordinates swapped are disjoint: `2^{d+1}` nodes.
4. If every coordinate of the node has the same magnitude, the node alone gives `2^d`
   nodes. Not every node can have coordinates of equal magnitude: then
   `x₁⁴ = x₁² x₂²` at every node and the moments `3` and `1` would agree
   (`all_sq_eq_false`). A node with unequal magnitudes and a full support falls under 3;
   one with `1 ≤ k < d` non-zero coordinates adds `2^k C(d,k) ≥ 2d` nodes of another
   support size (`two_mul_le_pow_mul_choose`).
5. Step 2 needs `d ≥ 4`; for `d = 3` and `m = 2` it gives only `12 < 14`
   (`card_ge_three_sparse`). There `F = Σ xᵢ⁴ − 2 Σ_{i<j} xᵢ² xⱼ²` has weighted sum
   `9 − 6 = 3`, so `F(y) ≠ 0` at some node `y`. That node has a zero coordinate, and on the
   other two `F(y) = (y_a² − y_b²)²`. If one of `y_a, y_b` is zero, the `6` nodes with one
   non-zero coordinate join the `12` with two. Otherwise `y` has two non-zero coordinates
   of different magnitude, and every support of size 2 carries two disjoint sign classes:
   `2^3 · 3 = 24` nodes (`count_two_classes`).
-/

open Finset

namespace StatsLab.Cubature

variable {d : ℕ}

/-- Change the sign of the coordinates in `U`. -/
def flipOn (U : Finset (Fin d)) (y : Fin d → ℝ) : Fin d → ℝ :=
  fun i => if i ∈ U then -y i else y i

/-- Closure of a node set under changes of sign and permutations of coordinates. -/
structure SignPermClosed (S : Finset (Fin d → ℝ)) : Prop where
  sign : ∀ x ∈ S, ∀ U : Finset (Fin d), flipOn U x ∈ S
  perm : ∀ x ∈ S, ∀ σ : Equiv.Perm (Fin d), (fun i => x (σ i)) ∈ S

lemma flipOn_sq (U : Finset (Fin d)) (y : Fin d → ℝ) (i : Fin d) :
    flipOn U y i ^ 2 = y i ^ 2 := by
  unfold flipOn
  split_ifs <;> ring

lemma mem_support_iff' (y : Fin d → ℝ) (i : Fin d) : i ∈ support y ↔ y i ≠ 0 := by
  simp [support]

lemma support_flipOn (U : Finset (Fin d)) (y : Fin d → ℝ) :
    support (flipOn U y) = support y := by
  ext i
  rw [mem_support_iff', mem_support_iff']
  unfold flipOn
  split_ifs <;> simp

lemma flipOn_injOn (y : Fin d → ℝ) :
    Set.InjOn (fun U => flipOn U y) ((support y).powerset : Set (Finset (Fin d))) := by
  intro U hU V hV h
  simp only [coe_powerset, Set.mem_preimage, Set.mem_powerset_iff, coe_subset] at hU hV
  ext i
  have hi := congrFun h i
  simp only [flipOn] at hi
  by_cases hs : i ∈ support y
  · have hy : y i ≠ 0 := by simpa [support] using hs
    by_cases hu : i ∈ U <;> by_cases hv : i ∈ V <;> simp only [hu, hv, if_true, if_false] at hi
    · simp [hu, hv]
    · exact absurd (by linarith : y i = 0) hy
    · exact absurd (by linarith : y i = 0) hy
    · simp [hu, hv]
  · exact ⟨fun h' => absurd (hU h') hs, fun h' => absurd (hV h') hs⟩

/-- The nodes with the support of `y` number at least `2^(#support y)`. -/
lemma pow_card_le_filter_support {S : Finset (Fin d → ℝ)} (hS : SignPermClosed S)
    {y : Fin d → ℝ} (hy : y ∈ S) :
    2 ^ (support y).card ≤ (S.filter fun z => support z = support y).card := by
  classical
  have hsub : (support y).powerset.image (fun U => flipOn U y) ⊆
      S.filter fun z => support z = support y := by
    intro z hz
    obtain ⟨U, -, rfl⟩ := mem_image.mp hz
    exact mem_filter.mpr ⟨hS.sign y hy U, support_flipOn U y⟩
  calc 2 ^ (support y).card = ((support y).powerset.image fun U => flipOn U y).card := by
        rw [card_image_of_injOn (flipOn_injOn y), card_powerset]
    _ ≤ _ := card_le_card hsub

/-- A permutation carries the support of `x` onto any set of the same size. -/
lemma exists_perm_support (x : Fin d → ℝ) (T : Finset (Fin d))
    (hT : T.card = (support x).card) :
    ∃ σ : Equiv.Perm (Fin d), support (fun i => x (σ i)) = T := by
  classical
  let e : {i // i ∈ T} ≃ {i // i ∈ support x} :=
    Fintype.equivOfCardEq (by simp only [Fintype.card_coe]; exact hT)
  refine ⟨e.extendSubtype, ?_⟩
  ext i
  rw [mem_support_iff']
  by_cases hi : i ∈ T
  · have h := e.extendSubtype_mem i hi
    rw [mem_support_iff'] at h
    exact ⟨fun _ => hi, fun _ => h⟩
  · have h := e.extendSubtype_not_mem i hi
    rw [mem_support_iff', not_not] at h
    exact ⟨fun h' => absurd h h', fun h' => absurd h' hi⟩

/-- If every support of size `k` carries at least `c` nodes, the nodes with `k` non-zero
coordinates number at least `c · C(d, k)`. -/
lemma count_of_fibre {S : Finset (Fin d → ℝ)} {k c : ℕ}
    (h : ∀ T : Finset (Fin d), T.card = k → c ≤ (S.filter fun z => support z = T).card) :
    c * d.choose k ≤ (S.filter fun z => (support z).card = k).card := by
  classical
  set A := S.filter fun z => (support z).card = k
  have hmaps : (A : Set (Fin d → ℝ)).MapsTo support
      ((powersetCard k (univ : Finset (Fin d)) : Finset (Finset (Fin d))) :
        Set (Finset (Fin d))) := by
    intro z hz
    have hz' := (mem_filter.mp (mem_coe.mp hz)).2
    exact mem_coe.mpr (mem_powersetCard.mpr ⟨subset_univ _, hz'⟩)
  rw [card_eq_sum_card_fiberwise hmaps]
  have hterm : ∀ T ∈ powersetCard k univ, c ≤ (A.filter fun z => support z = T).card := by
    intro T hT
    have hTk : T.card = k := (mem_powersetCard.mp hT).2
    refine (h T hTk).trans (card_le_card ?_)
    intro z hz
    obtain ⟨hzS, hzT⟩ := mem_filter.mp hz
    exact mem_filter.mpr ⟨mem_filter.mpr ⟨hzS, by rw [hzT, hTk]⟩, hzT⟩
  calc c * d.choose k = ∑ _T ∈ powersetCard k (univ : Finset (Fin d)), c := by
        rw [sum_const, card_powersetCard, card_univ, Fintype.card_fin, smul_eq_mul, mul_comm]
    _ ≤ _ := sum_le_sum hterm

/-- **Counting by support size.** -/
lemma count_by_support {S : Finset (Fin d → ℝ)} (hS : SignPermClosed S)
    {x : Fin d → ℝ} (hx : x ∈ S) :
    2 ^ (support x).card * d.choose (support x).card ≤
      (S.filter fun z => (support z).card = (support x).card).card := by
  apply count_of_fibre
  intro T hTk
  obtain ⟨σ, hσ⟩ := exists_perm_support x T hTk
  have h1 := pow_card_le_filter_support hS (hS.perm x hx σ)
  rw [hσ, hTk] at h1
  exact h1

/-- **Two sign classes** when a full-support node has coordinates of different size. -/
lemma two_classes {S : Finset (Fin d → ℝ)} (hS : SignPermClosed S)
    {x : Fin d → ℝ} (hx : x ∈ S) (hfull : support x = univ) {a b : Fin d}
    (hab : x a ^ 2 ≠ x b ^ 2) :
    2 ^ (d + 1) ≤ (S.filter fun z => (support z).card = d).card := by
  classical
  set y : Fin d → ℝ := fun i => x (Equiv.swap a b i) with hydef
  have hyS : y ∈ S := hS.perm x hx _
  have hya : y a = x b := by simp [hydef]
  have hyfull : support y = univ := by
    ext i
    simp only [support, mem_filter, mem_univ, true_and, iff_true, hydef]
    have : Equiv.swap a b i ∈ support x := by rw [hfull]; exact mem_univ _
    simpa [support] using this
  set A := (univ : Finset (Fin d)).powerset.image fun U => flipOn U x
  set B := (univ : Finset (Fin d)).powerset.image fun U => flipOn U y
  have hA : A.card = 2 ^ d := by
    rw [card_image_of_injOn (by rw [← hfull]; exact flipOn_injOn x), card_powerset, card_univ,
      Fintype.card_fin]
  have hB : B.card = 2 ^ d := by
    rw [card_image_of_injOn (by rw [← hyfull]; exact flipOn_injOn y), card_powerset, card_univ,
      Fintype.card_fin]
  have hdisj : Disjoint A B := by
    rw [disjoint_left]
    intro z hzA hzB
    obtain ⟨U, -, rfl⟩ := mem_image.mp hzA
    obtain ⟨V, -, hV⟩ := mem_image.mp hzB
    have h1 := flipOn_sq U x a
    have h2 := flipOn_sq V y a
    rw [hV, hya] at h2
    exact hab (h1.symm.trans h2)
  have hsub : A ∪ B ⊆ S.filter fun z => (support z).card = d := by
    intro z hz
    rcases mem_union.mp hz with hz | hz
    · obtain ⟨U, -, rfl⟩ := mem_image.mp hz
      exact mem_filter.mpr ⟨hS.sign x hx U, by
        rw [support_flipOn, hfull, card_univ, Fintype.card_fin]⟩
    · obtain ⟨U, -, rfl⟩ := mem_image.mp hz
      exact mem_filter.mpr ⟨hS.sign y hyS U, by
        rw [support_flipOn, hyfull, card_univ, Fintype.card_fin]⟩
  calc 2 ^ (d + 1) = A.card + B.card := by rw [hA, hB, pow_succ]; ring
    _ = (A ∪ B).card := (card_union_of_disjoint hdisj).symm
    _ ≤ _ := card_le_card hsub

/-- **Two sign classes on one support.** If two non-zero coordinates of `y` differ in
magnitude, the support of `y` carries at least `2^(k+1)` nodes, `k = #support y`. -/
lemma two_classes_supp {S : Finset (Fin d → ℝ)} (hS : SignPermClosed S)
    {y : Fin d → ℝ} (hy : y ∈ S) {a b : Fin d} (ha : y a ≠ 0) (hb : y b ≠ 0)
    (hab : y a ^ 2 ≠ y b ^ 2) :
    2 ^ ((support y).card + 1) ≤ (S.filter fun z => support z = support y).card := by
  classical
  set y' : Fin d → ℝ := fun i => y (Equiv.swap a b i) with hy'def
  have hy'S : y' ∈ S := hS.perm y hy _
  have hy'a : y' a = y b := by simp [hy'def]
  have hsupp : support y' = support y := by
    ext i
    rw [mem_support_iff', mem_support_iff']
    simp only [hy'def]
    rcases eq_or_ne i a with rfl | hia
    · simp [ha, hb]
    rcases eq_or_ne i b with rfl | hib
    · simp [ha, hb]
    rw [Equiv.swap_apply_of_ne_of_ne hia hib]
  set A := (support y).powerset.image fun U => flipOn U y
  set B := (support y').powerset.image fun U => flipOn U y'
  have hA : A.card = 2 ^ (support y).card := by
    rw [card_image_of_injOn (flipOn_injOn y), card_powerset]
  have hB : B.card = 2 ^ (support y).card := by
    rw [card_image_of_injOn (flipOn_injOn y'), card_powerset, hsupp]
  have hdisj : Disjoint A B := by
    rw [disjoint_left]
    intro z hzA hzB
    obtain ⟨U, -, rfl⟩ := mem_image.mp hzA
    obtain ⟨V, -, hV⟩ := mem_image.mp hzB
    have h1 := flipOn_sq U y a
    have h2 := flipOn_sq V y' a
    rw [hV, hy'a] at h2
    exact hab (h1.symm.trans h2)
  have hsub : A ∪ B ⊆ S.filter fun z => support z = support y := by
    intro z hz
    rcases mem_union.mp hz with hz | hz
    · obtain ⟨U, -, rfl⟩ := mem_image.mp hz
      exact mem_filter.mpr ⟨hS.sign y hy U, support_flipOn U y⟩
    · obtain ⟨U, -, rfl⟩ := mem_image.mp hz
      exact mem_filter.mpr ⟨hS.sign y' hy'S U, (support_flipOn U y').trans hsupp⟩
  calc 2 ^ ((support y).card + 1) = A.card + B.card := by rw [hA, hB, pow_succ]; ring
    _ = (A ∪ B).card := (card_union_of_disjoint hdisj).symm
    _ ≤ _ := card_le_card hsub

/-- Counting with two sign classes on every support of size `k = #support y`. -/
lemma count_two_classes {S : Finset (Fin d → ℝ)} (hS : SignPermClosed S)
    {y : Fin d → ℝ} (hy : y ∈ S) {a b : Fin d} (ha : y a ≠ 0) (hb : y b ≠ 0)
    (hab : y a ^ 2 ≠ y b ^ 2) :
    2 ^ ((support y).card + 1) * d.choose (support y).card ≤
      (S.filter fun z => (support z).card = (support y).card).card := by
  apply count_of_fibre
  intro T hTk
  obtain ⟨σ, hσ⟩ := exists_perm_support y T hTk
  have h1 := two_classes_supp hS (hS.perm y hy σ) (a := σ.symm a) (b := σ.symm b)
    (by simpa using ha) (by simpa using hb) (by simpa using hab)
  rw [hσ, hTk] at h1
  exact h1

/-- Not every node can have coordinates of one magnitude. -/
lemma all_sq_eq_false {S : Finset (Fin d → ℝ)} (w : (Fin d → ℝ) → ℝ) (hd : 2 ≤ d)
    (hex : ∀ i j : Fin d, ∑ x ∈ S, w x * (x i ^ 2 * x j ^ 2) = if i = j then 3 else 1)
    (hall : ∀ x ∈ S, ∀ i j : Fin d, x i ^ 2 = x j ^ 2) : False := by
  let i0 : Fin d := ⟨0, by omega⟩
  let j0 : Fin d := ⟨1, by omega⟩
  have hne : i0 ≠ j0 := by simp [i0, j0, Fin.ext_iff]
  have h3 := hex i0 i0
  have h1 := hex i0 j0
  rw [if_pos rfl] at h3
  rw [if_neg hne] at h1
  have heq : ∑ x ∈ S, w x * (x i0 ^ 2 * x i0 ^ 2) = ∑ x ∈ S, w x * (x i0 ^ 2 * x j0 ^ 2) :=
    sum_congr rfl fun x hx => by rw [hall x hx j0 i0]
  linarith

/-- `2d ≤ 2^k C(d,k)` for `1 ≤ k ≤ d`. -/
lemma two_mul_le_pow_mul_choose {k : ℕ} (hk : 1 ≤ k) (hkd : k ≤ d) :
    2 * d ≤ 2 ^ k * d.choose k := by
  obtain ⟨k, rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
  obtain ⟨n, rfl⟩ : ∃ n, d = n + 1 := ⟨d - 1, by omega⟩
  have hid := Nat.add_one_mul_choose_eq n k
  have hpos : 1 ≤ n.choose k := Nat.choose_pos (by omega)
  have hpow : k + 1 ≤ 2 ^ k := Nat.lt_two_pow_self (n := k)
  -- (2^(k+1) C(n+1,k+1)) (k+1) = 2^(k+1) (n+1) C(n,k) ≥ 2 (k+1) (n+1)
  have key : 2 * (n + 1) * (k + 1) ≤ 2 ^ (k + 1) * (n + 1).choose (k + 1) * (k + 1) := by
    have e : 2 ^ (k + 1) * (n + 1).choose (k + 1) * (k + 1)
        = 2 * 2 ^ k * ((n + 1) * n.choose k) := by
      rw [hid, pow_succ]; ring
    rw [e]
    have : (k + 1) * (n + 1) ≤ 2 ^ k * ((n + 1) * n.choose k) := by
      calc (k + 1) * (n + 1) ≤ 2 ^ k * ((n + 1) * 1) := by nlinarith
        _ ≤ 2 ^ k * ((n + 1) * n.choose k) := by gcongr
    nlinarith
  exact Nat.le_of_mul_le_mul_right key (by omega)

/-- `4 C(n, j) ≤ C(n + 3, j + 2)` when `3j + 2 ≤ 2n`. -/
lemma choose_step {n j : ℕ} (h : 3 * j + 2 ≤ 2 * n) :
    4 * n.choose j ≤ (n + 3).choose (j + 2) := by
  have h1 := Nat.add_one_mul_choose_eq n j
  have h2 := Nat.add_one_mul_choose_eq (n + 1) (j + 1)
  have h3 := Nat.choose_mul_succ_eq (n + 2) (j + 2)
  obtain ⟨e, rfl⟩ : ∃ e, n = j + e := ⟨n - j, by omega⟩
  have hsub : j + e + 2 + 1 - (j + 2) = e + 1 := by omega
  rw [hsub] at h3
  -- C(n,j) (n+1)(n+2)(n+3) = C(n+3,j+2) (j+1)(j+2)(e+1)
  have key : (j + e).choose j * ((j + e + 1) * (j + e + 2) * (j + e + 3))
      = (j + e + 3).choose (j + 2) * ((j + 1) * (j + 2) * (e + 1)) := by
    have h1' : (j + e + 1) * (j + e).choose j = (j + e + 1).choose (j + 1) * (j + 1) := h1
    have h2' : (j + e + 2) * (j + e + 1).choose (j + 1) = (j + e + 2).choose (j + 2) * (j + 2) :=
      h2
    have h3' : (j + e + 2).choose (j + 2) * (j + e + 3) = (j + e + 3).choose (j + 2) * (e + 1) :=
      h3
    calc (j + e).choose j * ((j + e + 1) * (j + e + 2) * (j + e + 3))
        = ((j + e + 1) * (j + e).choose j) * (j + e + 2) * (j + e + 3) := by ring
      _ = (j + e + 1).choose (j + 1) * (j + 1) * (j + e + 2) * (j + e + 3) := by rw [h1']
      _ = ((j + e + 2) * (j + e + 1).choose (j + 1)) * (j + 1) * (j + e + 3) := by ring
      _ = (j + e + 2).choose (j + 2) * (j + 2) * (j + 1) * (j + e + 3) := by rw [h2']
      _ = ((j + e + 2).choose (j + 2) * (j + e + 3)) * (j + 1) * (j + 2) := by ring
      _ = (j + e + 3).choose (j + 2) * (e + 1) * (j + 1) * (j + 2) := by rw [h3']
      _ = _ := by ring
  have hpoly : 4 * ((j + 1) * (j + 2) * (e + 1)) ≤ (j + e + 1) * (j + e + 2) * (j + e + 3) := by
    have he : j + 2 ≤ 2 * e := by omega
    nlinarith [sq_nonneg (j : ℕ), sq_nonneg (e : ℕ), Nat.zero_le (j * e), Nat.zero_le (j * j * e)]
  have hQ : 0 < (j + 1) * (j + 2) * (e + 1) := by positivity
  refine Nat.le_of_mul_le_mul_right ?_ hQ
  calc 4 * (j + e).choose j * ((j + 1) * (j + 2) * (e + 1))
      = (j + e).choose j * (4 * ((j + 1) * (j + 2) * (e + 1))) := by ring
    _ ≤ (j + e).choose j * ((j + e + 1) * (j + e + 2) * (j + e + 3)) := by gcongr
    _ = _ := by rw [key]

/-- `3 · 2^j ≤ 2 C(n, j)` when `1 ≤ j` and `3j + 2 ≤ 2n`. -/
lemma three_pow_le_two_choose : ∀ (j n : ℕ), 1 ≤ j → 3 * j + 2 ≤ 2 * n →
    3 * 2 ^ j ≤ 2 * n.choose j
  | 0, _, hj, _ => absurd hj (by norm_num)
  | 1, n, _, h => by
      have : 3 ≤ n := by omega
      have h' : (3 : ℕ).choose 1 ≤ n.choose 1 := Nat.choose_le_choose 1 this
      norm_num [Nat.choose_one_right] at h' ⊢
      omega
  | 2, n, _, h => by
      have : 4 ≤ n := by omega
      have h' : (4 : ℕ).choose 2 ≤ n.choose 2 := Nat.choose_le_choose 2 this
      have h6 : (4 : ℕ).choose 2 = 6 := by decide
      rw [h6] at h'
      norm_num
      omega
  | j + 3, n, _, h => by
      obtain ⟨m, rfl⟩ : ∃ m, n = m + 3 := ⟨n - 3, by omega⟩
      have ih := three_pow_le_two_choose (j + 1) m (by omega) (by omega)
      have hs := choose_step (n := m) (j := j + 1) (by omega)
      calc 3 * 2 ^ (j + 3) = 4 * (3 * 2 ^ (j + 1)) := by ring
        _ ≤ 4 * (2 * m.choose (j + 1)) := by gcongr
        _ = 2 * (4 * m.choose (j + 1)) := by ring
        _ ≤ 2 * (m + 3).choose (j + 1 + 2) := by gcongr
        _ = _ := by ring_nf

lemma four_mul_le_two_pow {d : ℕ} (hd : 4 ≤ d) : 4 * d ≤ 2 ^ d := by
  induction d, hd using Nat.le_induction with
  | base => norm_num
  | succ n hn ih => rw [pow_succ]; omega

/-- `2^d + 2d ≤ 2^m C(d, m)` for `d ≥ 4` and `(d+2)/3 ≤ m < d`. -/
lemma binom_bound {m : ℕ} (hd : 4 ≤ d) (hm : d + 2 ≤ 3 * m) (hmd : m < d) :
    2 ^ d + 2 * d ≤ 2 ^ m * d.choose m := by
  set j := d - m with hj
  have hP := three_pow_le_two_choose j d (by omega) (by omega)
  have hsymm : d.choose j = d.choose m := Nat.choose_symm hmd.le
  have hpow : 2 ^ m * 2 ^ j = 2 ^ d := by rw [← pow_add]; congr 1; omega
  have h4 := four_mul_le_two_pow hd
  rw [hsymm] at hP
  have h5 : 3 * 2 ^ d ≤ 2 * (2 ^ m * d.choose m) := by
    calc 3 * 2 ^ d = 2 ^ m * (3 * 2 ^ j) := by rw [← hpow]; ring
      _ ≤ 2 ^ m * (2 * d.choose m) := Nat.mul_le_mul_left _ hP
      _ = _ := by ring
  linarith

lemma two_mul_le_two_pow {d : ℕ} (hd : 2 ≤ d) : 2 * d ≤ 2 ^ d := by
  induction d, hd using Nat.le_induction with
  | base => norm_num
  | succ n hn ih => rw [pow_succ]; omega

lemma card_support_eq_one {y : Fin d → ℝ} {b : Fin d} (hb : y b ≠ 0)
    (h : ∀ i, y i ≠ 0 → i = b) : (support y).card = 1 := by
  rw [card_eq_one]
  refine ⟨b, ?_⟩
  ext i
  rw [mem_support_iff', mem_singleton]
  exact ⟨h i, fun hi => by rw [hi]; exact hb⟩

lemma card_filter_add_le (S : Finset (Fin d → ℝ)) {k l : ℕ} (hkl : k ≠ l) :
    (S.filter fun z => (support z).card = k).card +
      (S.filter fun z => (support z).card = l).card ≤ S.card := by
  classical
  have hdisj : Disjoint (S.filter fun z => (support z).card = k)
      (S.filter fun z => (support z).card = l) := by
    rw [disjoint_filter]
    intro z _ h1 h2
    exact hkl (h1.symm.trans h2)
  rw [← card_union_of_disjoint hdisj]
  exact card_le_card (union_subset (filter_subset _ _) (filter_subset _ _))

/-- `d = 3`, a node `y` with a zero coordinate `c` and `y_a² ≠ y_b²` on the other two. -/
lemma three_aux {S : Finset (Fin 3 → ℝ)} (hS : SignPermClosed S) {x0 y : Fin 3 → ℝ}
    (hx0 : x0 ∈ S) (hx0c : (support x0).card = 2) (hmax : ∀ z ∈ S, (support z).card ≤ 2)
    (hy : y ∈ S) {a b c : Fin 3} (hcov : ∀ i, i = a ∨ i = b ∨ i = c) (hc : y c = 0)
    (hab : y a ^ 2 ≠ y b ^ 2) : 14 ≤ S.card := by
  classical
  have hne : a ≠ b := fun h => hab (by rw [h])
  have h32 : (3 : ℕ).choose 2 = 3 := by decide
  have h31 : (3 : ℕ).choose 1 = 3 := by decide
  have hx := count_by_support hS hx0
  rw [hx0c, h32] at hx
  have hsum := card_filter_add_le S (k := 1) (l := 2) (by decide)
  by_cases ha : y a = 0
  · have hb : y b ≠ 0 := fun h => hab (by rw [ha, h])
    have hk : (support y).card = 1 := card_support_eq_one hb fun i hi => by
      rcases hcov i with h | h | h
      · exact (hi (by rw [h]; exact ha)).elim
      · exact h
      · exact (hi (by rw [h]; exact hc)).elim
    have hy1 := count_by_support hS hy
    rw [hk, h31] at hy1
    norm_num at hx hy1
    omega
  · by_cases hb : y b = 0
    · have hk : (support y).card = 1 := card_support_eq_one ha fun i hi => by
        rcases hcov i with h | h | h
        · exact h
        · exact (hi (by rw [h]; exact hb)).elim
        · exact (hi (by rw [h]; exact hc)).elim
      have hy1 := count_by_support hS hy
      rw [hk, h31] at hy1
      norm_num at hx hy1
      omega
    · have hk2 : (support y).card = 2 := by
        refine le_antisymm (hmax y hy) ?_
        exact one_lt_card.mpr ⟨a, (mem_support_iff' y a).mpr ha, b,
          (mem_support_iff' y b).mpr hb, hne⟩
      have h := count_two_classes hS hy ha hb hab
      rw [hk2, h32] at h
      norm_num at h
      have := card_le_card (filter_subset (fun z : Fin 3 → ℝ => (support z).card = 2) S)
      omega

/-- **The case `d = 3`** when no node has full support. -/
lemma card_ge_three_sparse {S : Finset (Fin 3 → ℝ)} (w : (Fin 3 → ℝ) → ℝ)
    (hS : SignPermClosed S)
    (hex : ∀ i j : Fin 3, ∑ x ∈ S, w x * (x i ^ 2 * x j ^ 2) = if i = j then 3 else 1)
    {x0 : Fin 3 → ℝ} (hx0 : x0 ∈ S) (hx0c : (support x0).card = 2)
    (hmax : ∀ z ∈ S, (support z).card ≤ 2) : 14 ≤ S.card := by
  classical
  have hsplit : ∑ x ∈ S, w x * (x 0 ^ 2 * x 0 ^ 2 + x 1 ^ 2 * x 1 ^ 2 + x 2 ^ 2 * x 2 ^ 2
        - 2 * (x 0 ^ 2 * x 1 ^ 2) - 2 * (x 0 ^ 2 * x 2 ^ 2) - 2 * (x 1 ^ 2 * x 2 ^ 2))
      = ∑ x ∈ S, w x * (x 0 ^ 2 * x 0 ^ 2) + ∑ x ∈ S, w x * (x 1 ^ 2 * x 1 ^ 2)
        + ∑ x ∈ S, w x * (x 2 ^ 2 * x 2 ^ 2) - 2 * ∑ x ∈ S, w x * (x 0 ^ 2 * x 1 ^ 2)
        - 2 * ∑ x ∈ S, w x * (x 0 ^ 2 * x 2 ^ 2)
        - 2 * ∑ x ∈ S, w x * (x 1 ^ 2 * x 2 ^ 2) := by
    rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib, ← sum_sub_distrib,
      ← sum_sub_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun x _ => by ring
  have h00 := hex 0 0
  have h11 := hex 1 1
  have h22 := hex 2 2
  have h01 := hex 0 1
  have h02 := hex 0 2
  have h12 := hex 1 2
  rw [if_pos rfl] at h00 h11 h22
  rw [if_neg (by decide)] at h01 h02 h12
  have hpos : ∃ y ∈ S, y 0 ^ 2 * y 0 ^ 2 + y 1 ^ 2 * y 1 ^ 2 + y 2 ^ 2 * y 2 ^ 2
      - 2 * (y 0 ^ 2 * y 1 ^ 2) - 2 * (y 0 ^ 2 * y 2 ^ 2) - 2 * (y 1 ^ 2 * y 2 ^ 2) ≠ 0 := by
    by_contra hcon
    simp only [not_exists, not_and, not_not] at hcon
    have h0 : ∑ x ∈ S, w x * (x 0 ^ 2 * x 0 ^ 2 + x 1 ^ 2 * x 1 ^ 2 + x 2 ^ 2 * x 2 ^ 2
        - 2 * (x 0 ^ 2 * x 1 ^ 2) - 2 * (x 0 ^ 2 * x 2 ^ 2) - 2 * (x 1 ^ 2 * x 2 ^ 2)) = 0 :=
      sum_eq_zero fun x hx => by rw [hcon x hx, mul_zero]
    rw [hsplit, h00, h11, h22, h01, h02, h12] at h0
    norm_num at h0
  obtain ⟨y, hy, hF⟩ := hpos
  have hz : ∃ c, y c = 0 := by
    by_contra hcon
    simp only [not_exists] at hcon
    have hfull : support y = univ := by
      ext i
      simp only [mem_support_iff', mem_univ, iff_true]
      exact hcon i
    have := hmax y hy
    rw [hfull, card_univ, Fintype.card_fin] at this
    omega
  obtain ⟨c, hc⟩ := hz
  have hc3 : c = 0 ∨ c = 1 ∨ c = 2 := by fin_cases c <;> simp
  rcases hc3 with rfl | rfl | rfl
  · refine three_aux hS hx0 hx0c hmax hy (a := 1) (b := 2) (c := 0) (by decide) hc ?_
    intro h
    apply hF
    linear_combination (y 1 ^ 2 - y 2 ^ 2) * h
      + (y 0 ^ 3 - 2 * y 0 * y 1 ^ 2 - 2 * y 0 * y 2 ^ 2) * hc
  · refine three_aux hS hx0 hx0c hmax hy (a := 0) (b := 2) (c := 1) (by decide) hc ?_
    intro h
    apply hF
    linear_combination (y 0 ^ 2 - y 2 ^ 2) * h
      + (y 1 ^ 3 - 2 * y 0 ^ 2 * y 1 - 2 * y 1 * y 2 ^ 2) * hc
  · refine three_aux hS hx0 hx0c hmax hy (a := 0) (b := 1) (c := 2) (by decide) hc ?_
    intro h
    apply hF
    linear_combination (y 0 ^ 2 - y 1 ^ 2) * h
      + (y 2 ^ 3 - 2 * y 0 ^ 2 * y 2 - 2 * y 1 ^ 2 * y 2) * hc

/-- **Main theorem.** A rule with non-negative weights, exact for the fourth-order
moments of `N(0, I_d)`, whose node set is closed under changes of sign and permutations
of coordinates, has at least `2^d + 2d` nodes when `d ≥ 3`. -/
theorem card_ge (S : Finset (Fin d → ℝ)) (w : (Fin d → ℝ) → ℝ) (hw : ∀ x ∈ S, 0 ≤ w x)
    (hS : SignPermClosed S)
    (hex : ∀ i j : Fin d, ∑ x ∈ S, w x * (x i ^ 2 * x j ^ 2) = if i = j then 3 else 1)
    (hd : 3 ≤ d) : 2 ^ d + 2 * d ≤ S.card := by
  classical
  have hne : S.Nonempty := by
    rw [nonempty_iff_ne_empty]
    intro hS0
    have h := hex ⟨0, by omega⟩ ⟨0, by omega⟩
    rw [hS0, sum_empty, if_pos rfl] at h
    norm_num at h
  obtain ⟨x0, hx0, hmax⟩ := exists_max_image S (fun z => (support z).card) hne
  set m := (support x0).card with hm
  have hdense : d + 2 ≤ 3 * m :=
    dense_node_needed S w (fun p => p) hw (k := m) (fun p hp => hmax p hp) hex (by omega)
  have hmd : m ≤ d := by
    rw [hm]; exact (card_le_univ _).trans (by rw [Fintype.card_fin])
  rcases lt_or_eq_of_le hmd with hlt | heq
  · -- a dense node without full support
    rcases (by omega : d = 3 ∨ 4 ≤ d) with hd3 | hd4
    · subst hd3
      have hm2 : m = 2 := by omega
      have h := card_ge_three_sparse w hS hex hx0 (by rw [← hm]; exact hm2)
        (fun z hz => (hmax z hz).trans hm2.le)
      calc 2 ^ 3 + 2 * 3 = 14 := by norm_num
        _ ≤ S.card := h
    · have h1 := count_by_support hS hx0
      rw [← hm] at h1
      exact (binom_bound hd4 hdense hlt).trans (h1.trans (card_le_card (filter_subset _ _)))
  · have hfull : support x0 = univ :=
      eq_univ_of_card _ (by rw [← hm, heq, Fintype.card_fin])
    have h2d : 2 * d ≤ 2 ^ d := two_mul_le_two_pow (by omega)
    by_cases hneq : ∃ a b, x0 a ^ 2 ≠ x0 b ^ 2
    · obtain ⟨a, b, hab⟩ := hneq
      have h := two_classes hS hx0 hfull hab
      have : 2 ^ d + 2 * d ≤ 2 ^ (d + 1) := by rw [pow_succ]; omega
      exact this.trans (h.trans (card_le_card (filter_subset _ _)))
    · -- some node has coordinates of different magnitudes
      have hy : ∃ y ∈ S, ∃ a b, y a ^ 2 ≠ y b ^ 2 := by
        by_contra hcon
        exact all_sq_eq_false w (by omega) hex fun x hx i j =>
          by_contra fun h => hcon ⟨x, hx, i, j, h⟩
      obtain ⟨y, hyS, a, b, hab⟩ := hy
      by_cases hyfull : support y = univ
      · have h := two_classes hS hyS hyfull hab
        have : 2 ^ d + 2 * d ≤ 2 ^ (d + 1) := by rw [pow_succ]; omega
        exact this.trans (h.trans (card_le_card (filter_subset _ _)))
      · set k := (support y).card with hk
        have hkd : k < d := by
          have hle : k ≤ d := by
            rw [hk]; exact (card_le_univ _).trans (by rw [Fintype.card_fin])
          rcases lt_or_eq_of_le hle with h | h
          · exact h
          · exact absurd (eq_univ_of_card _ (by rw [← hk, h, Fintype.card_fin])) hyfull
        have hk1 : 1 ≤ k := by
          rw [hk, Nat.one_le_iff_ne_zero]
          intro h0
          have hy0 : ∀ i, y i = 0 := by
            intro i
            have : i ∉ support y := by rw [card_eq_zero.mp h0]; exact notMem_empty i
            simpa [support] using this
          exact hab (by rw [hy0 a, hy0 b])
        have hx := count_by_support hS hx0
        rw [← hm, heq, Nat.choose_self, mul_one] at hx
        have hyc := count_by_support hS hyS
        rw [← hk] at hyc
        have h2k := two_mul_le_pow_mul_choose (d := d) hk1 hkd.le
        have hdisj : Disjoint (S.filter fun z => (support z).card = d)
            (S.filter fun z => (support z).card = k) := by
          rw [disjoint_filter]
          intro z _ h1 h2
          omega
        have hunion := card_union_of_disjoint hdisj
        have hsub : (S.filter fun z => (support z).card = d) ∪
            (S.filter fun z => (support z).card = k) ⊆ S :=
          union_subset (filter_subset _ _) (filter_subset _ _)
        have := card_le_card hsub
        omega

end StatsLab.Cubature
