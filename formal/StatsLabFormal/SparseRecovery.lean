/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Uncertainty principles and uniqueness of sparse solutions (the identifiability side of
compressed sensing).
-/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.RingTheory.RootsOfUnity.Complex
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.Matrix.Mul

/-!
# Uncertainty principles and sparse recovery

`supp x` is the set of non-zero entries of a vector.

* `uncertainty`: if `U` preserves the Euclidean norm and every entry has modulus at most
  `μ` (the mutual coherence of the two bases), then for `x ≠ 0`,
  `μ² · |supp x| · |supp (U x)| ≥ 1` (Donoho–Stark for the DFT; Elad–Bruckstein and
  Donoho–Huo for general pairs of orthonormal bases). `uncertainty_sum` is the
  arithmetic-mean form `|supp x| + |supp (U x)| ≥ 2 / μ`.
* `dft_isometry` and `donoho_stark`: the unitary DFT on `ℂᴺ` has `μ = 1/√N`, so a signal
  and its spectrum cannot both have fewer than `N` non-zero entries in product.
* `sparse_unique`: if no non-zero vector with at most `2k` non-zero entries lies in the
  kernel of `A`, a `k`-sparse solution of `A x = b` is unique (Donoho–Elad).
* `kernel_eq_zero_of_coherence` and `sparse_unique_of_coherence`: with unit-norm columns
  of coherence `μ`, a kernel vector with `s` non-zero entries and `(s - 1) μ < 1` is zero,
  so `k`-sparse solutions are unique when `(2k - 1) μ < 1`.

Tao's sharper bound `|supp f| + |supp f̂| ≥ p + 1` for prime `p`, which rests on
Chebotarev's theorem on the minors of the DFT matrix, is in `ChebotarevUncertainty.lean`.
-/

open Matrix Finset Complex

namespace StatsLab.Sparse

variable {m n : Type*} [Fintype m] [Fintype n]

open scoped Classical in
/-- The support of a vector: the indices of its non-zero entries. -/
noncomputable def supp {α : Type*} [Zero α] (x : n → α) : Finset n :=
  univ.filter fun i => x i ≠ 0

open scoped ComplexConjugate

private lemma mem_supp {α : Type*} [Zero α] (x : n → α) (j : n) : j ∈ supp x ↔ x j ≠ 0 := by
  simp [supp]

private lemma sum_supp {α M : Type*} [Zero α] [AddCommMonoid M] (x : n → α) (f : n → M)
    (hf : ∀ j, x j = 0 → f j = 0) : ∑ j ∈ supp x, f j = ∑ j, f j :=
  Finset.sum_subset (Finset.subset_univ _) fun j _ hj => hf j (by simpa [mem_supp] using hj)

/-- **Uncertainty principle for a norm-preserving matrix of coherence `μ`.** -/
theorem uncertainty (U : Matrix m n ℂ) {μ : ℝ} (hμ : ∀ i j, ‖U i j‖ ≤ μ)
    (hU : ∀ x : n → ℂ, ∑ i, ‖(U *ᵥ x) i‖ ^ 2 = ∑ j, ‖x j‖ ^ 2) {x : n → ℂ} (hx : x ≠ 0) :
    1 ≤ μ ^ 2 * (supp x).card * (supp (U *ᵥ x)).card := by
  classical
  have hX : 0 < ∑ j, ‖x j‖ ^ 2 := by
    obtain ⟨j, hj⟩ := Function.ne_iff.mp hx
    exact lt_of_lt_of_le (pow_pos (norm_pos_iff.mpr hj) 2)
      (Finset.single_le_sum (f := fun j => ‖x j‖ ^ 2) (fun _ _ => sq_nonneg _)
        (Finset.mem_univ j))
  have hpt : ∀ i, ‖(U *ᵥ x) i‖ ^ 2 ≤ μ ^ 2 * (supp x).card * ∑ j, ‖x j‖ ^ 2 := by
    intro i
    have h1 : ‖(U *ᵥ x) i‖ ≤ μ * ∑ j ∈ supp x, ‖x j‖ := by
      calc ‖(U *ᵥ x) i‖ = ‖∑ j, U i j * x j‖ := by simp [Matrix.mulVec, dotProduct]
        _ ≤ ∑ j, ‖U i j * x j‖ := norm_sum_le _ _
        _ = ∑ j ∈ supp x, ‖U i j * x j‖ :=
            (sum_supp x (fun j => ‖U i j * x j‖) (fun j hj => by simp [hj])).symm
        _ ≤ ∑ j ∈ supp x, μ * ‖x j‖ :=
            Finset.sum_le_sum fun j _ => by
              rw [norm_mul]
              exact mul_le_mul_of_nonneg_right (hμ i j) (norm_nonneg _)
        _ = μ * ∑ j ∈ supp x, ‖x j‖ := by rw [Finset.mul_sum]
    calc ‖(U *ᵥ x) i‖ ^ 2 ≤ (μ * ∑ j ∈ supp x, ‖x j‖) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) h1 2
      _ = μ ^ 2 * (∑ j ∈ supp x, ‖x j‖) ^ 2 := by ring
      _ ≤ μ ^ 2 * ((supp x).card * ∑ j ∈ supp x, ‖x j‖ ^ 2) := by
          gcongr
          exact sq_sum_le_card_mul_sum_sq
      _ = μ ^ 2 * (supp x).card * ∑ j, ‖x j‖ ^ 2 := by
          rw [sum_supp x (fun j => ‖x j‖ ^ 2) (fun j hj => by simp [hj])]
          ring
  have hsum : ∑ i, ‖(U *ᵥ x) i‖ ^ 2 = ∑ i ∈ supp (U *ᵥ x), ‖(U *ᵥ x) i‖ ^ 2 :=
    (sum_supp (U *ᵥ x) (fun i => ‖(U *ᵥ x) i‖ ^ 2) (fun i hi => by simp [hi])).symm
  have hle : ∑ j, ‖x j‖ ^ 2 ≤
      ∑ i ∈ supp (U *ᵥ x), μ ^ 2 * (supp x).card * ∑ j, ‖x j‖ ^ 2 := by
    exact ((hU x).symm.trans hsum).le.trans (Finset.sum_le_sum fun i _ => hpt i)
  rw [Finset.sum_const, nsmul_eq_mul] at hle
  have h2 : 1 * ∑ j, ‖x j‖ ^ 2 ≤
      (μ ^ 2 * (supp x).card * (supp (U *ᵥ x)).card) * ∑ j, ‖x j‖ ^ 2 := by
    linarith
  exact le_of_mul_le_mul_right h2 hX

/-- Arithmetic-mean form of the uncertainty principle. -/
theorem uncertainty_sum (U : Matrix m n ℂ) {μ : ℝ} (hμ0 : 0 < μ) (hμ : ∀ i j, ‖U i j‖ ≤ μ)
    (hU : ∀ x : n → ℂ, ∑ i, ‖(U *ᵥ x) i‖ ^ 2 = ∑ j, ‖x j‖ ^ 2) {x : n → ℂ} (hx : x ≠ 0) :
    2 / μ ≤ (supp x).card + (supp (U *ᵥ x)).card := by
  have h := uncertainty U hμ hU hx
  have ha : (0 : ℝ) ≤ (supp x).card := Nat.cast_nonneg _
  have hb : (0 : ℝ) ≤ (supp (U *ᵥ x)).card := Nat.cast_nonneg _
  generalize ((supp x).card : ℝ) = a at *
  generalize ((supp (U *ᵥ x)).card : ℝ) = b at *
  rw [div_le_iff₀ hμ0]
  have h1 : 4 ≤ ((a + b) * μ) ^ 2 := by
    nlinarith [mul_nonneg (sq_nonneg μ) (sq_nonneg (a - b))]
  have hs : 0 ≤ (a + b) * μ := by positivity
  by_contra hlt
  push Not at hlt
  nlinarith [mul_pos (sub_pos.2 hlt) (by linarith : 0 < 2 + (a + b) * μ)]

/-- The unitary discrete Fourier transform on `ℂᴺ`. -/
noncomputable def dft (N : ℕ) : Matrix (Fin N) (Fin N) ℂ :=
  fun j k => exp (-(2 * Real.pi * I * j * k / N)) / (Real.sqrt N : ℂ)

private lemma dft_apply {N : ℕ} (i k : Fin N) :
    dft N i k = exp (-(2 * Real.pi * I * ((i : ℕ) : ℂ) * ((k : ℕ) : ℂ) / N)) /
      (Real.sqrt N : ℂ) := rfl

private lemma geom_orth {N : ℕ} (hN : 0 < N) (k l : Fin N) :
    ∑ i : Fin N, exp (2 * Real.pi * I * (((l : ℕ) : ℂ) - ((k : ℕ) : ℂ)) / N) ^ (i : ℕ) =
      if k = l then (N : ℂ) else 0 := by
  have hN0 : N ≠ 0 := hN.ne'
  have hω := Complex.isPrimitiveRoot_exp N hN0
  have hq : exp (2 * Real.pi * I * (((l : ℕ) : ℂ) - ((k : ℕ) : ℂ)) / N) =
      exp (2 * Real.pi * I / N) ^ (l : ℕ) / exp (2 * Real.pi * I / N) ^ (k : ℕ) := by
    rw [← Complex.exp_nat_mul, ← Complex.exp_nat_mul, ← Complex.exp_sub]
    congr 1
    ring
  rw [Fin.sum_univ_eq_sum_range
    (fun i => (exp (2 * Real.pi * I * (((l : ℕ) : ℂ) - ((k : ℕ) : ℂ)) / N)) ^ i) N]
  by_cases hkl : k = l
  · subst hkl
    simp
  · rw [if_neg hkl, hq]
    have hωl : exp (2 * Real.pi * I / N) ^ (l : ℕ) ≠ exp (2 * Real.pi * I / N) ^ (k : ℕ) :=
      fun h => hkl (Fin.ext (hω.pow_inj k.isLt l.isLt h.symm))
    have hωk : exp (2 * Real.pi * I / N) ^ (k : ℕ) ≠ 0 :=
      pow_ne_zero _ (hω.ne_zero hN0)
    have hq1 : exp (2 * Real.pi * I / N) ^ (l : ℕ) / exp (2 * Real.pi * I / N) ^ (k : ℕ) ≠ 1 :=
      fun h => hωl ((div_eq_one_iff_eq hωk).mp h)
    have hqN : (exp (2 * Real.pi * I / N) ^ (l : ℕ) / exp (2 * Real.pi * I / N) ^ (k : ℕ)) ^ N
        = 1 := by
      rw [div_pow, ← pow_mul, ← pow_mul, mul_comm (l : ℕ) N, mul_comm (k : ℕ) N, pow_mul,
        pow_mul, hω.pow_eq_one]
      simp
    rw [geom_sum_eq hq1, hqN]
    simp

private lemma dft_mul_conj {N : ℕ} (hN : 0 < N) (i k l : Fin N) :
    dft N i k * conj (dft N i l) =
      (1 / (N : ℂ)) * exp (2 * Real.pi * I * (((l : ℕ) : ℂ) - ((k : ℕ) : ℂ)) / N) ^ (i : ℕ) := by
  have hs : ((Real.sqrt N : ℝ) : ℂ) * ((Real.sqrt N : ℝ) : ℂ) = N := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]
    simp
  have hc : conj (-(2 * Real.pi * I * ((i : ℕ) : ℂ) * ((l : ℕ) : ℂ) / N)) =
      2 * Real.pi * I * ((i : ℕ) : ℂ) * ((l : ℕ) : ℂ) / N := by
    simp [map_ofNat, Complex.conj_ofReal, Complex.conj_I] <;> ring
  rw [dft_apply, dft_apply, map_div₀, Complex.conj_ofReal, ← Complex.exp_conj, hc,
    div_mul_div_comm, ← Complex.exp_add, hs, ← Complex.exp_nat_mul]
  have he : -(2 * Real.pi * I * ((i : ℕ) : ℂ) * ((k : ℕ) : ℂ) / N) +
      2 * Real.pi * I * ((i : ℕ) : ℂ) * ((l : ℕ) : ℂ) / N =
      ((i : ℕ) : ℂ) * (2 * Real.pi * I * (((l : ℕ) : ℂ) - ((k : ℕ) : ℂ)) / N) := by ring
  rw [he]
  ring

/-- Parseval for the unitary DFT. -/
theorem dft_isometry {N : ℕ} (hN : 0 < N) (x : Fin N → ℂ) :
    ∑ i, ‖(dft N *ᵥ x) i‖ ^ 2 = ∑ j, ‖x j‖ ^ 2 := by
  have hNc : (N : ℂ) ≠ 0 := by exact_mod_cast hN.ne'
  have h1 : ∀ z : ℂ, (((‖z‖ ^ 2 : ℝ)) : ℂ) = z * conj z := fun z => by
    rw [Complex.mul_conj']
    norm_cast
  apply Complex.ofReal_injective
  simp only [Complex.ofReal_sum, h1]
  have hw : ∀ i, (dft N *ᵥ x) i = ∑ k, dft N i k * x k := fun i => by
    simp [Matrix.mulVec, dotProduct]
  have hkl : ∀ k l : Fin N, ∑ i, dft N i k * conj (dft N i l) * (x k * conj (x l)) =
      (1 / (N : ℂ)) * (if k = l then (N : ℂ) else 0) * (x k * conj (x l)) := fun k l => by
    simp_rw [dft_mul_conj hN]
    rw [← Finset.sum_mul, ← Finset.mul_sum, geom_orth hN k l]
  calc ∑ i, (dft N *ᵥ x) i * conj ((dft N *ᵥ x) i)
      = ∑ i, ∑ k, ∑ l, dft N i k * conj (dft N i l) * (x k * conj (x l)) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [hw, map_sum, Finset.sum_mul_sum]
        refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => ?_
        rw [map_mul]
        ring
    _ = ∑ k, ∑ l, ∑ i, dft N i k * conj (dft N i l) * (x k * conj (x l)) :=
        (Finset.sum_comm).trans (Finset.sum_congr rfl fun k _ => Finset.sum_comm)
    _ = ∑ k, ∑ l, (1 / (N : ℂ)) * (if k = l then (N : ℂ) else 0) * (x k * conj (x l)) := by
        refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => hkl k l
    _ = ∑ k, x k * conj (x k) := by
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [Finset.sum_eq_single k]
        · simp
          field_simp
        · intro l _ hl
          rw [if_neg (Ne.symm hl)]
          simp
        · simp

/-- **Donoho–Stark.** `|supp x| · |supp x̂| ≥ N`. -/
theorem donoho_stark {N : ℕ} (hN : 0 < N) {x : Fin N → ℂ} (hx : x ≠ 0) :
    N ≤ (supp x).card * (supp (dft N *ᵥ x)).card := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hnorm : ∀ j k : Fin N, ‖dft N j k‖ ≤ 1 / Real.sqrt N := fun j k => by
    rw [dft_apply, norm_div, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _)]
    have : -(2 * Real.pi * I * ((j : ℕ) : ℂ) * ((k : ℕ) : ℂ) / N) =
        ((-(2 * Real.pi * (j : ℕ) * (k : ℕ) / N) : ℝ) : ℂ) * I := by
      push_cast
      ring
    rw [this, Complex.norm_exp_ofReal_mul_I]
  have h := uncertainty (dft N) hnorm (dft_isometry hN) hx
  rw [div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg _)] at h
  have h2 : (N : ℝ) ≤ ((supp x).card : ℝ) * ((supp (dft N *ᵥ x)).card : ℝ) := by
    calc (N : ℝ) = N * 1 := (mul_one _).symm
      _ ≤ N * (1 / N * (supp x).card * (supp (dft N *ᵥ x)).card) :=
          mul_le_mul_of_nonneg_left h hNpos.le
      _ = _ := by field_simp
  exact_mod_cast h2

/-- **Uniqueness of sparse solutions** (spark condition). -/
theorem sparse_unique {K : Type*} [Field K] (A : Matrix m n K) {k : ℕ}
    (hA : ∀ v : n → K, A *ᵥ v = 0 → (supp v).card ≤ 2 * k → v = 0) {x y : n → K}
    (hx : (supp x).card ≤ k) (hy : (supp y).card ≤ k) (h : A *ᵥ x = A *ᵥ y) : x = y := by
  classical
  have hsub : supp (x - y) ⊆ supp x ∪ supp y := by
    intro j hj
    rw [mem_supp] at hj
    rw [Finset.mem_union, mem_supp, mem_supp]
    by_contra hc
    push Not at hc
    apply hj
    simp [hc.1, hc.2]
  have hcard : (supp (x - y)).card ≤ 2 * k :=
    ((Finset.card_le_card hsub).trans (Finset.card_union_le _ _)).trans (by omega)
  have hker : A *ᵥ (x - y) = 0 := by rw [Matrix.mulVec_sub, h, sub_self]
  exact sub_eq_zero.mp (hA _ hker hcard)

/-- A kernel vector with few non-zero entries is zero when the coherence is small. -/
theorem kernel_eq_zero_of_coherence (A : Matrix m n ℂ) {μ : ℝ}
    (hcol : ∀ j, ∑ i, ‖A i j‖ ^ 2 = 1)
    (hμ : ∀ j l, j ≠ l → ‖∑ i, star (A i j) * A i l‖ ≤ μ) {s : ℕ}
    (hs : ((s : ℝ) - 1) * μ < 1) {v : n → ℂ} (hv : A *ᵥ v = 0) (hsupp : (supp v).card ≤ s) :
    v = 0 := by
  classical
  by_contra hne
  obtain ⟨j₁, hj₁⟩ := Function.ne_iff.mp hne
  have hj₁' : v j₁ ≠ 0 := hj₁
  obtain ⟨j, hjS, hmax⟩ :=
    Finset.exists_max_image (supp v) (fun l => ‖v l‖) ⟨j₁, (mem_supp v j₁).2 hj₁'⟩
  have hvj : v j ≠ 0 := (mem_supp v j).1 hjS
  have hvjpos : 0 < ‖v j‖ := norm_pos_iff.mpr hvj
  have hAv : ∀ i, ∑ l, A i l * v l = 0 := fun i => by
    have := congrFun hv i
    simpa [Matrix.mulVec, dotProduct] using this
  have hG : ∑ l, (∑ i, star (A i j) * A i l) * v l = 0 := by
    calc ∑ l, (∑ i, star (A i j) * A i l) * v l
        = ∑ l, ∑ i, star (A i j) * (A i l * v l) := by
          refine Finset.sum_congr rfl fun l _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun i _ => ?_
          ring
      _ = ∑ i, ∑ l, star (A i j) * (A i l * v l) := Finset.sum_comm
      _ = ∑ i, star (A i j) * ∑ l, A i l * v l :=
          Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
      _ = 0 := by simp [hAv]
  have hGjj : ∑ i, star (A i j) * A i j = 1 := by
    have h1 : ∑ i, star (A i j) * A i j = ((∑ i, ‖A i j‖ ^ 2 : ℝ) : ℂ) := by
      rw [Complex.ofReal_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Complex.star_def, Complex.conj_mul']
      norm_cast
    rw [h1, hcol j]
    simp
  rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ j), hGjj, one_mul] at hG
  set E := (supp v).erase j with hE
  have hsplit : ∑ l ∈ Finset.univ.erase j, (∑ i, star (A i j) * A i l) * v l =
      ∑ l ∈ E, (∑ i, star (A i j) * A i l) * v l := by
    symm
    refine Finset.sum_subset ?_ ?_
    · intro l hl
      rw [hE, Finset.mem_erase] at hl
      exact Finset.mem_erase.2 ⟨hl.1, Finset.mem_univ l⟩
    · intro l hl hlE
      have : v l = 0 := by
        by_contra hvl
        exact hlE (by rw [hE, Finset.mem_erase]; exact ⟨(Finset.mem_erase.1 hl).1,
          (mem_supp v l).2 hvl⟩)
      simp [this]
  rw [hsplit] at hG
  have hvj_eq : v j = -∑ l ∈ E, (∑ i, star (A i j) * A i l) * v l := eq_neg_of_add_eq_zero_left hG
  have hbound : ‖v j‖ ≤ ∑ l ∈ E, μ * ‖v j‖ := by
    calc ‖v j‖ = ‖∑ l ∈ E, (∑ i, star (A i j) * A i l) * v l‖ := by rw [hvj_eq, norm_neg]
      _ ≤ ∑ l ∈ E, ‖(∑ i, star (A i j) * A i l) * v l‖ := norm_sum_le _ _
      _ ≤ ∑ l ∈ E, μ * ‖v j‖ := by
          refine Finset.sum_le_sum fun l hl => ?_
          have hlj : l ≠ j := (Finset.mem_erase.1 hl).1
          have hlS : l ∈ supp v := (Finset.mem_erase.1 hl).2
          have hμl := hμ j l (Ne.symm hlj)
          rw [norm_mul]
          exact mul_le_mul hμl (hmax l hlS) (norm_nonneg _) ((norm_nonneg _).trans hμl)
  rw [Finset.sum_const, nsmul_eq_mul] at hbound
  rcases E.eq_empty_or_nonempty with hEe | hEn
  · rw [hEe] at hbound
    simp at hbound
    exact hvj hbound
  · obtain ⟨l, hl⟩ := hEn
    have hlj : l ≠ j := (Finset.mem_erase.1 hl).1
    have hμ0 : 0 ≤ μ := (norm_nonneg _).trans (hμ j l (Ne.symm hlj))
    have hcardE : (E.card : ℝ) + 1 = (supp v).card := by
      exact_mod_cast Finset.card_erase_add_one hjS
    have hcs : (E.card : ℝ) ≤ (s : ℝ) - 1 := by
      have : ((supp v).card : ℝ) ≤ s := by exact_mod_cast hsupp
      linarith
    have h3 : (E.card : ℝ) * μ < 1 :=
      lt_of_le_of_lt (mul_le_mul_of_nonneg_right hcs hμ0) hs
    have h4 : (E.card : ℝ) * (μ * ‖v j‖) < ‖v j‖ := by
      calc (E.card : ℝ) * (μ * ‖v j‖) = ((E.card : ℝ) * μ) * ‖v j‖ := by ring
        _ < 1 * ‖v j‖ := mul_lt_mul_of_pos_right h3 hvjpos
        _ = ‖v j‖ := one_mul _
    linarith

/-- **Uniqueness of sparse solutions from the coherence.** -/
theorem sparse_unique_of_coherence (A : Matrix m n ℂ) {μ : ℝ}
    (hcol : ∀ j, ∑ i, ‖A i j‖ ^ 2 = 1)
    (hμ : ∀ j l, j ≠ l → ‖∑ i, star (A i j) * A i l‖ ≤ μ) {k : ℕ}
    (hk : (2 * (k : ℝ) - 1) * μ < 1) {x y : n → ℂ}
    (hx : (supp x).card ≤ k) (hy : (supp y).card ≤ k) (h : A *ᵥ x = A *ᵥ y) : x = y := by
  classical
  have hsub : supp (x - y) ⊆ supp x ∪ supp y := by
    intro j hj
    rw [mem_supp] at hj
    rw [Finset.mem_union, mem_supp, mem_supp]
    by_contra hc
    push Not at hc
    apply hj
    simp [hc.1, hc.2]
  have hcard : (supp (x - y)).card ≤ 2 * k :=
    ((Finset.card_le_card hsub).trans (Finset.card_union_le _ _)).trans (by omega)
  have hker : A *ᵥ (x - y) = 0 := by rw [Matrix.mulVec_sub, h, sub_self]
  refine sub_eq_zero.mp (kernel_eq_zero_of_coherence A hcol hμ (s := 2 * k) ?_ hker hcard)
  push_cast
  exact hk

end StatsLab.Sparse
