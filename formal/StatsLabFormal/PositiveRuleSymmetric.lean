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

`card_ge`: for `d ≥ 4`, `2^d + 2d ≤ #S`.

The bound is attained for every `d ≥ 3` by the rule with the `2d` points `±r₁ eᵢ` and the
`2^d` points `(±r₂, …, ±r₂)`, `r₁² = (d+2)/2`, `r₂² = (d+2)/(d−2)`, with positive weights
(Stroud's `E_n^{r²}: 5-3`; the fourth-order conjugate unscented transform). That rule is
not formalised here; see `docs/research/formal-verification/README.md`.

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

/-- **Counting by support size.** -/
lemma count_by_support {S : Finset (Fin d → ℝ)} (hS : SignPermClosed S)
    {x : Fin d → ℝ} (hx : x ∈ S) :
    2 ^ (support x).card * d.choose (support x).card ≤
      (S.filter fun z => (support z).card = (support x).card).card := by
  classical
  set k := (support x).card with hk
  set A := S.filter fun z => (support z).card = k
  have hmaps : (A : Set (Fin d → ℝ)).MapsTo support
      ((powersetCard k (univ : Finset (Fin d)) : Finset (Finset (Fin d))) : Set (Finset (Fin d))) := by
    intro z hz
    have hz' := (mem_filter.mp (mem_coe.mp hz)).2
    exact mem_coe.mpr (mem_powersetCard.mpr ⟨subset_univ _, hz'⟩)
  rw [card_eq_sum_card_fiberwise hmaps]
  have hterm : ∀ T ∈ powersetCard k univ, 2 ^ k ≤ (A.filter fun z => support z = T).card := by
    intro T hT
    have hTk : T.card = k := (mem_powersetCard.mp hT).2
    obtain ⟨σ, hσ⟩ := exists_perm_support x T (by rw [hTk])
    have hyS : (fun i => x (σ i)) ∈ S := hS.perm x hx σ
    have h1 := pow_card_le_filter_support hS hyS
    rw [hσ, hTk] at h1
    refine h1.trans (card_le_card ?_)
    intro z hz
    obtain ⟨hzS, hzT⟩ := mem_filter.mp hz
    exact mem_filter.mpr ⟨mem_filter.mpr ⟨hzS, by rw [hzT, hTk]⟩, hzT⟩
  calc 2 ^ k * d.choose k = ∑ _T ∈ powersetCard k (univ : Finset (Fin d)), 2 ^ k := by
        rw [sum_const, card_powersetCard, card_univ, Fintype.card_fin, smul_eq_mul, mul_comm]
    _ ≤ _ := sum_le_sum hterm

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

/-- **Main theorem.** A rule with non-negative weights, exact for the fourth-order
moments of `N(0, I_d)`, whose node set is closed under changes of sign and permutations
of coordinates, has at least `2^d + 2d` nodes when `d ≥ 4`. -/
theorem card_ge (S : Finset (Fin d → ℝ)) (w : (Fin d → ℝ) → ℝ) (hw : ∀ x ∈ S, 0 ≤ w x)
    (hS : SignPermClosed S)
    (hex : ∀ i j : Fin d, ∑ x ∈ S, w x * (x i ^ 2 * x j ^ 2) = if i = j then 3 else 1)
    (hd : 4 ≤ d) : 2 ^ d + 2 * d ≤ S.card := by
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
    have h1 := count_by_support hS hx0
    rw [← hm] at h1
    exact (binom_bound hd hdense hlt).trans (h1.trans (card_le_card (filter_subset _ _)))
  · have hfull : support x0 = univ :=
      eq_univ_of_card _ (by rw [← hm, heq, Fintype.card_fin])
    have h2d : 2 * d ≤ 2 ^ d := by have := four_mul_le_two_pow hd; omega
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
