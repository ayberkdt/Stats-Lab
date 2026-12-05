/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Chebotarev's theorem on the minors of the prime-order Fourier matrix, and Tao's
uncertainty principle for cyclic groups of prime order.
-/
import StatsLabFormal.SparseRecovery
import Mathlib.RingTheory.Polynomial.Cyclotomic.Roots
import Mathlib.RingTheory.Polynomial.Cyclotomic.Eval
import Mathlib.RingTheory.AdjoinRoot
import Mathlib.LinearAlgebra.Vandermonde
import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv
import Mathlib.LinearAlgebra.Matrix.Nondegenerate
import Mathlib.FieldTheory.Minpoly.IsIntegrallyClosed
import Mathlib.RingTheory.Noetherian.UniqueFactorizationDomain
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Algebra.Polynomial.Derivative

/-!
# Chebotarev's theorem and Tao's uncertainty principle

For a prime `p` and a primitive `p`-th root of unity `ω ∈ ℂ`:

* `chebotarev`: every square minor of the Fourier matrix `(ω^(j k))_{j,k ∈ ℤ/p}` has
  non-zero determinant (Chebotarev, 1926). `chebotarev_finset` is the form "for
  `A B : Finset (ZMod p)` with `|A| = |B|`".
* `tao_uncertainty`: for `f : ℤ/p → ℂ`, `f ≠ 0`, `|supp f| + |supp f̂| ≥ p + 1`
  (T. Tao, Math. Res. Lett. 12, 2005). `tao_uncertainty_dft` states it for the unitary
  DFT `StatsLab.Sparse.dft p` of `SparseRecovery.lean`.
* `tao_uncertainty_sharp`: for every `A B` with `|A| + |B| = p + 1` some `f` has
  `supp f = A` and `supp f̂ = B`.

Proof route (Frenkel, arXiv math/0312398, with Tao's operator `x d/dx` in place of
Frenkel's induction on the degree):
1. `det_ne_zero_of_residue` (abstract). Let `R` be a domain in which divisibility chains
   terminate, `φ : R → k` a ring map to a field with `φ ζ = 1`, and `π ≠ 0` a non-unit
   with `ker φ ⊆ (π)`. If the minor `(ζ^(aᵢ bⱼ))` vanished, a kernel vector `c` would
   give `f = Σ cⱼ X^bⱼ` with the `n` distinct roots `ζ^aᵢ`, hence
   `(X - 1)^n ∣ φ(f)`. Applying `(X d/dX)^t` for `t < n` and evaluating at `1` gives
   `Σ φ(cⱼ) bⱼ^t = 0`, a Vandermonde system with distinct nodes `bⱼ ∈ k`, so
   `φ(c) = 0` and `π ∣ c`. Dividing by `π` and repeating is an infinite descent.
2. `R = ℤ[X]/(Φ_p)`, `ζ` the class of `X`, `φ : R → ℤ/p` with `X ↦ 1`, `π = ζ - 1`.
   `ker φ ⊆ (ζ - 1)` because `ζ - 1 ∣ p` (from `Φ_p(1) = p`). `R` is Noetherian, and it
   embeds in `ℂ` by `ζ ↦ ω` because `Φ_p` is the minimal polynomial of `ω`.
3. Tao's bound from the minors (`card_add_card_supp_le`, valid for any matrix whose
   square minors are all non-zero) and sharpness from a dimension count
   (`exists_supp_eq`).
-/

open Polynomial Matrix Finset Function

namespace StatsLab.Chebotarev

open StatsLab.Sparse (supp)

/-- The `p × p` Fourier matrix `(ω^(j k))`, indexed by `ZMod p`. -/
def fourierMatrix (p : ℕ) (ω : ℂ) : Matrix (ZMod p) (ZMod p) ℂ :=
  Matrix.of fun j k => ω ^ (j.val * k.val)

/-! ### The descent over an abstract ring -/

section Residue

/-- The operator `X d/dX` on polynomials. -/
noncomputable def theta {k : Type*} [CommRing k] (g : k[X]) : k[X] := X * derivative g

/-- `(X d/dX)^t (Σ dⱼ X^bⱼ) = Σ dⱼ bⱼ^t X^bⱼ`. -/
lemma theta_iterate_sum {k : Type*} [CommRing k] {n : ℕ} (d : Fin n → k) (b : Fin n → ℕ)
    (t : ℕ) : theta^[t] (∑ j, C (d j) * X ^ b j) = ∑ j, C (d j * (b j : k) ^ t) * X ^ b j := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [Function.iterate_succ_apply', ih, theta, derivative_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [derivative_C_mul_X_pow]
    rcases Nat.eq_zero_or_pos (b j) with h0 | hpos
    · simp [h0]
    · obtain ⟨e, he⟩ : ∃ e, b j = e + 1 := ⟨b j - 1, by omega⟩
      rw [he, Nat.add_sub_cancel]
      simp only [map_mul, map_pow, map_natCast, pow_succ]
      ring

/-- If `(X - 1)^m ∣ g` then `(X - 1)^(m - t) ∣ (X d/dX)^t g`. -/
lemma pow_dvd_theta_iterate {k : Type*} [CommRing k] {g : k[X]} {m : ℕ}
    (h : (X - C 1) ^ m ∣ g) (t : ℕ) : (X - C 1) ^ (m - t) ∣ theta^[t] g := by
  induction t with
  | zero => simpa using h
  | succ t ih =>
    rw [Function.iterate_succ_apply', theta, ← Nat.sub_sub]
    exact dvd_mul_of_dvd_right (pow_sub_one_dvd_derivative_of_pow_dvd ih) X

lemma eval_one_theta_iterate {k : Type*} [CommRing k] {g : k[X]} {m t : ℕ}
    (h : (X - C 1) ^ m ∣ g) (ht : t < m) : (theta^[t] g).eval 1 = 0 :=
  dvd_iff_isRoot.mp ((dvd_pow_self _ (by omega : m - t ≠ 0)).trans (pow_dvd_theta_iterate h t))

/-- **Lacunary polynomials.** A polynomial with `n` terms whose exponents are distinct in
`k` is divisible by `(X - 1)^n` only if it is zero. -/
theorem lacunary_eq_zero {k : Type*} [Field k] {n : ℕ} (d : Fin n → k) (b : Fin n → ℕ)
    (hb : Injective fun j => (b j : k)) (h : (X - C 1) ^ n ∣ ∑ j, C (d j) * X ^ b j) :
    d = 0 := by
  have hsum : ∀ t : Fin n, ∑ j, d j * (b j : k) ^ (t : ℕ) = 0 := by
    intro t
    have := eval_one_theta_iterate h t.isLt
    rw [theta_iterate_sum] at this
    simpa [eval_finsetSum] using this
  have hdet : (vandermonde fun j => (b j : k))ᵀ.det ≠ 0 := by
    rw [det_transpose]
    exact det_vandermonde_ne_zero_iff.mpr hb
  apply eq_zero_of_mulVec_eq_zero hdet
  ext t
  rw [Pi.zero_apply, ← hsum t]
  simp only [mulVec, dotProduct, transpose_apply, vandermonde_apply]
  exact Finset.sum_congr rfl fun j _ => mul_comm _ _

/-- **Frenkel's descent.** -/
theorem det_ne_zero_of_residue {R k : Type*} [CommRing R] [IsDomain R] [WfDvdMonoid R]
    [Field k] (φ : R →+* k) {π ζ : R} (hπ0 : π ≠ 0) (hπ : ¬IsUnit π)
    (hker : ∀ r, φ r = 0 → π ∣ r) (hζ : φ ζ = 1) {n : ℕ} (a b : Fin n → ℕ)
    (ha : Injective fun i => ζ ^ a i) (hb : Injective fun j => (b j : k)) :
    (Matrix.of fun i j => ζ ^ (a i * b j)).det ≠ 0 := by
  set M : Matrix (Fin n) (Fin n) R := Matrix.of fun i j => ζ ^ (a i * b j) with hM
  intro hdet
  obtain ⟨c, hc0, hc⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdet
  obtain ⟨j0, hj0⟩ := Function.ne_iff.mp hc0
  suffices H : ∀ r : R, ∀ c : Fin n → R, c j0 = r → r ≠ 0 → M *ᵥ c = 0 → False from
    H _ c rfl hj0 hc
  intro r
  refine (wellFounded_dvdNotUnit (α := R)).induction
    (C := fun r => ∀ c : Fin n → R, c j0 = r → r ≠ 0 → M *ᵥ c = 0 → False) r ?_
  intro r ih c hcr hr hc
  by_cases hall : ∀ j, φ (c j) = 0
  · -- every coefficient lies in `(π)`: divide by `π` and descend
    choose c' hc' using fun j => hker _ (hall j)
    have hMc' : M *ᵥ c' = 0 := by
      have hsm : M *ᵥ c = π • (M *ᵥ c') := by
        rw [← Matrix.mulVec_smul]
        congr 1
        ext j
        simp [hc' j]
      rw [hsm] at hc
      ext i
      have := congrFun hc i
      simp only [Pi.smul_apply, smul_eq_mul, Pi.zero_apply, mul_eq_zero] at this
      exact this.resolve_left hπ0
    have hc'0 : c' j0 ≠ 0 := by
      intro h0
      apply hr
      rw [← hcr, hc' j0, h0, mul_zero]
    exact ih (c' j0) ⟨hc'0, π, hπ, by rw [← hcr, hc' j0]; exact mul_comm _ _⟩ c' rfl hc'0 hMc'
  · push Not at hall
    obtain ⟨j1, hj1⟩ := hall
    set f : R[X] := ∑ j, C (c j) * X ^ b j with hf
    have hroot : ∀ i, f.eval (ζ ^ a i) = 0 := by
      intro i
      have hci := congrFun hc i
      simp only [mulVec, dotProduct, hM, of_apply, Pi.zero_apply] at hci
      rw [← hci, hf, eval_finsetSum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [eval_mul, eval_C, eval_pow, eval_X, ← pow_mul, mul_comm]
    have hfmap : f.map φ = ∑ j, C (φ (c j)) * X ^ b j := by
      simp [hf, Polynomial.map_sum]
    have hdvd : (X - C 1) ^ n ∣ f.map φ := by
      by_cases hf0 : f = 0
      · rw [hf0, Polynomial.map_zero]
        exact dvd_zero _
      set s : Multiset R := (Finset.univ : Finset (Fin n)).val.map fun i => ζ ^ a i with hs
      have hsnd : s.Nodup := Multiset.Nodup.map ha Finset.univ.nodup
      have hsle : s ≤ f.roots := by
        rw [Multiset.le_iff_subset hsnd]
        intro x hx
        obtain ⟨i, _, rfl⟩ := Multiset.mem_map.mp hx
        exact (mem_roots hf0).mpr (hroot i)
      have hprod := (Multiset.prod_X_sub_C_dvd_iff_le_roots hf0 s).mpr hsle
      have hprod' : (s.map fun x => X - C x).prod = ∏ i, (X - C (ζ ^ a i)) := by
        rw [hs, Multiset.map_map, Finset.prod_eq_multiset_prod]
        rfl
      rw [hprod'] at hprod
      have := Polynomial.map_dvd φ hprod
      simpa [Polynomial.map_prod, hζ] using this
    rw [hfmap] at hdvd
    have hd := lacunary_eq_zero (fun j => φ (c j)) b hb hdvd
    exact hj1 (congrFun hd j1)

end Residue

/-! ### Chebotarev's theorem -/

section Cyclotomic

variable {p : ℕ} [hp : Fact p.Prime]

lemma cyclotomic_eval₂_complex {ω : ℂ} (hω : IsPrimitiveRoot ω p) :
    (cyclotomic p ℤ).eval₂ (Int.castRingHom ℂ) ω = 0 := by
  rw [eval₂_eq_eval_map, map_cyclotomic_int]
  exact hω.isRoot_cyclotomic hp.out.pos

/-- The embedding `ℤ[X]/(Φ_p) → ℂ`, `X ↦ ω`. -/
noncomputable def toComplex {ω : ℂ} (hω : IsPrimitiveRoot ω p) :
    AdjoinRoot (cyclotomic p ℤ) →+* ℂ :=
  AdjoinRoot.lift (Int.castRingHom ℂ) ω (cyclotomic_eval₂_complex hω)

lemma toComplex_root {ω : ℂ} (hω : IsPrimitiveRoot ω p) :
    toComplex hω (AdjoinRoot.root _) = ω :=
  AdjoinRoot.lift_root _

lemma toComplex_injective {ω : ℂ} (hω : IsPrimitiveRoot ω p) :
    Injective (toComplex hω) := by
  rw [injective_iff_map_eq_zero]
  intro r hr
  induction r using AdjoinRoot.induction_on with
  | ih g =>
  rw [toComplex, AdjoinRoot.lift_mk] at hr
  apply AdjoinRoot.mk_eq_zero.mpr
  rw [cyclotomic_eq_minpoly hω hp.out.pos]
  apply minpoly.isIntegrallyClosed_dvd (hω.isIntegral hp.out.pos)
  rw [aeval_def, algebraMap_int_eq]
  exact hr

lemma cyclotomic_eval₂_one :
    (cyclotomic p ℤ).eval₂ (Int.castRingHom (ZMod p)) 1 = 0 := by
  rw [eval₂_at_one, eval_one_cyclotomic_prime]
  simp

/-- The residue map `ℤ[X]/(Φ_p) → ℤ/p`, `X ↦ 1`. -/
noncomputable def residue : AdjoinRoot (cyclotomic p ℤ) →+* ZMod p :=
  AdjoinRoot.lift (Int.castRingHom (ZMod p)) 1 cyclotomic_eval₂_one

lemma residue_root : residue (p := p) (AdjoinRoot.root _) = 1 :=
  AdjoinRoot.lift_root _

omit hp in
lemma root_sub_one_dvd_sub (g : ℤ[X]) :
    AdjoinRoot.root (cyclotomic p ℤ) - 1 ∣
      AdjoinRoot.mk _ g - ((g.eval 1 : ℤ) : AdjoinRoot (cyclotomic p ℤ)) := by
  have h := map_dvd (AdjoinRoot.mk (cyclotomic p ℤ)) (X_sub_C_dvd_sub_C_eval (p := g) (a := 1))
  simpa [AdjoinRoot.mk_X, AdjoinRoot.mk_C, map_sub] using h

/-- `ker φ ⊆ (ζ - 1)`. -/
lemma root_sub_one_dvd_of_residue_eq_zero (r : AdjoinRoot (cyclotomic p ℤ))
    (h : residue r = 0) : AdjoinRoot.root (cyclotomic p ℤ) - 1 ∣ r := by
  induction r using AdjoinRoot.induction_on with
  | ih g =>
  have hp' : AdjoinRoot.root (cyclotomic p ℤ) - 1 ∣ ((p : ℤ) : AdjoinRoot (cyclotomic p ℤ)) := by
    have h1 := root_sub_one_dvd_sub (p := p) (cyclotomic p ℤ)
    rw [AdjoinRoot.mk_self, eval_one_cyclotomic_prime, zero_sub] at h1
    exact (dvd_neg).mp h1
  rw [residue, AdjoinRoot.lift_mk, eval₂_at_one] at h
  obtain ⟨q, hq⟩ := (ZMod.intCast_zmod_eq_zero_iff_dvd _ p).mp h
  have h2 : AdjoinRoot.root (cyclotomic p ℤ) - 1 ∣
      ((g.eval 1 : ℤ) : AdjoinRoot (cyclotomic p ℤ)) := by
    rw [hq, Int.cast_mul]
    exact dvd_mul_of_dvd_left hp' _
  have := dvd_add (root_sub_one_dvd_sub (p := p) g) h2
  rwa [sub_add_cancel] at this

private lemma det_pow_mul_ne_zero_fin {ω : ℂ} (hω : IsPrimitiveRoot ω p) {n : ℕ}
    (a b : Fin n → ℕ) (ha : Injective fun i => (a i : ZMod p))
    (hb : Injective fun j => (b j : ZMod p)) :
    (Matrix.of fun i j => ω ^ (a i * b j)).det ≠ 0 := by
  set ψ := toComplex hω
  have hψ : Injective ψ := toComplex_injective hω
  have : IsDomain (AdjoinRoot (cyclotomic p ℤ)) := hψ.isDomain ψ
  set ζ := AdjoinRoot.root (cyclotomic p ℤ)
  have hψζ : ψ ζ = ω := toComplex_root hω
  have hπ0 : ζ - 1 ≠ 0 := by
    intro h0
    have := congrArg ψ h0
    rw [map_sub, map_one, hψζ, map_zero, sub_eq_zero] at this
    exact hω.ne_one hp.out.one_lt this
  have hres : residue (ζ - 1) = 0 := by
    rw [map_sub, map_one, residue_root, sub_self]
  have hπ : ¬IsUnit (ζ - 1) := by
    intro hu
    have := hu.map (residue (p := p))
    rw [hres] at this
    exact not_isUnit_zero this
  have hmod : ∀ e : ℕ, ω ^ e = ω ^ (e % p) := fun e => by
    conv_lhs => rw [← Nat.mod_add_div e p, pow_add, pow_mul, hω.pow_eq_one, one_pow, mul_one]
  have ha' : Injective fun i => ζ ^ a i := by
    intro i j hij
    have h1 := congrArg ψ hij
    simp only [map_pow, hψζ] at h1
    rw [hmod (a i), hmod (a j)] at h1
    have h2 := hω.pow_inj (Nat.mod_lt _ hp.out.pos) (Nat.mod_lt _ hp.out.pos) h1
    exact ha ((ZMod.natCast_eq_natCast_iff' _ _ _).mpr h2)
  have key := det_ne_zero_of_residue (residue (p := p)) hπ0 hπ
    root_sub_one_dvd_of_residue_eq_zero residue_root a b ha' hb
  have hmap : ψ (Matrix.of fun i j => ζ ^ (a i * b j)).det =
      (Matrix.of fun i j => ω ^ (a i * b j)).det := by
    rw [RingHom.map_det]
    congr 1
    ext i j
    simp [hψζ]
  rw [← hmap]
  exact fun h => key ((map_eq_zero_iff ψ hψ).mp h)

/-- **Chebotarev's theorem**, exponent form: for exponents `aᵢ`, `bⱼ` that are distinct
modulo `p`, `det (ω^(aᵢ bⱼ)) ≠ 0`. -/
theorem det_pow_mul_ne_zero {ω : ℂ} (hω : IsPrimitiveRoot ω p) {ι : Type*} [Fintype ι]
    [DecidableEq ι] (a b : ι → ℕ) (ha : Injective fun i => (a i : ZMod p))
    (hb : Injective fun j => (b j : ZMod p)) :
    (Matrix.of fun i j => ω ^ (a i * b j)).det ≠ 0 := by
  set e := Fintype.equivFin ι
  rw [← Matrix.det_submatrix_equiv_self e.symm]
  exact det_pow_mul_ne_zero_fin hω (a ∘ e.symm) (b ∘ e.symm) (ha.comp e.symm.injective)
    (hb.comp e.symm.injective)

/-- **Chebotarev's theorem.** Every square minor of the Fourier matrix of prime order is
non-zero: rows `a i` and columns `b j` for injective `a b : ι → ZMod p`. -/
theorem chebotarev {ω : ℂ} (hω : IsPrimitiveRoot ω p) {ι : Type*} [Fintype ι]
    [DecidableEq ι] {a b : ι → ZMod p} (ha : Injective a) (hb : Injective b) :
    ((fourierMatrix p ω).submatrix a b).det ≠ 0 := by
  have hval : ∀ c : ι → ZMod p, (fun i => ((c i).val : ZMod p)) = c :=
    fun c => funext fun i => ZMod.natCast_zmod_val (c i)
  have := det_pow_mul_ne_zero hω (fun i => (a i).val) (fun j => (b j).val)
    (by rw [hval]; exact ha) (by rw [hval]; exact hb)
  exact this

/-- **Chebotarev's theorem**, Finset form: for `A B : Finset (ZMod p)` with `|A| = |B|`,
the minor with rows `A` and columns `B` (each listed in some order) is non-zero. -/
theorem chebotarev_finset {ω : ℂ} (hω : IsPrimitiveRoot ω p) (A B : Finset (ZMod p))
    (h : A.card = B.card) :
    ((fourierMatrix p ω).submatrix (fun i : Fin A.card => (A.equivFin.symm i : ZMod p))
      (fun i => (B.equivFin.symm (Fin.cast h i) : ZMod p))).det ≠ 0 :=
  chebotarev hω (Subtype.val_injective.comp A.equivFin.symm.injective)
    (Subtype.val_injective.comp (B.equivFin.symm.injective.comp (Fin.cast_injective h)))

end Cyclotomic

/-! ### Uncertainty principle for matrices with non-zero minors -/

section Uncertainty

variable {m K : Type*} [Fintype m] [DecidableEq m] [Field K]

/-- Every square minor of `U` is non-zero: rows `A`, columns `B`, matched by `σ`. -/
def MinorsNonzero (U : Matrix m m K) : Prop :=
  ∀ (A B : Finset m) (σ : A ≃ B),
    (U.submatrix (fun x : A => (x : m)) (fun x : A => (σ x : m))).det ≠ 0

omit [DecidableEq m] in
lemma mem_supp' {α : Type*} [Zero α] (x : m → α) (j : m) : j ∈ supp x ↔ x j ≠ 0 := by
  simp [StatsLab.Sparse.supp]

omit [DecidableEq m] in
/-- `(U x) i` only sees the entries of `x` on a set `S` that contains `supp x`. -/
lemma mulVec_eq_sum_subtype (U : Matrix m m K) {x : m → K} {S : Finset m}
    (hS : ∀ j, j ∉ S → x j = 0) (i : m) : (U *ᵥ x) i = ∑ s : S, U i s * x s := by
  rw [Finset.sum_coe_sort S (fun j => U i j * x j)]
  simp only [mulVec, dotProduct]
  exact (Finset.sum_subset (Finset.subset_univ S) fun j _ hj => by simp [hS j hj]).symm

/-- **Support uncertainty for a matrix with non-zero minors**:
`|supp x| + |supp (U x)| ≥ N + 1`. -/
theorem card_add_card_supp_le {U : Matrix m m K} (hU : MinorsNonzero U) {x : m → K}
    (hx : x ≠ 0) : Fintype.card m + 1 ≤ (supp x).card + (supp (U *ᵥ x)).card := by
  by_contra hlt
  push Not at hlt
  set S := supp x with hS
  set T := supp (U *ᵥ x) with hT
  have hTc : S.card ≤ Tᶜ.card := by
    rw [Finset.card_compl]
    omega
  obtain ⟨A, hA, hAcard⟩ := Finset.exists_subset_card_eq hTc
  let σ : A ≃ S := Fintype.equivOfCardEq (by rw [Fintype.card_coe, Fintype.card_coe, hAcard])
  have hzero : (U.submatrix (fun y : A => (y : m)) (fun y : A => (σ y : m))) *ᵥ
      (fun y : A => x (σ y)) = 0 := by
    ext y
    have hy : (U *ᵥ x) y = 0 := by
      have hyT : (y : m) ∉ T := Finset.mem_compl.mp (hA y.2)
      by_contra hne
      exact hyT ((mem_supp' _ _).mpr hne)
    rw [mulVec_eq_sum_subtype U (S := S) (fun j hj => by
      by_contra hne; exact hj ((mem_supp' _ _).mpr hne)) y] at hy
    rw [Pi.zero_apply, ← hy]
    simp only [mulVec, dotProduct, submatrix_apply]
    exact Equiv.sum_comp σ (fun s : S => U y s * x s)
  have hv := eq_zero_of_mulVec_eq_zero (hU A S σ) hzero
  apply hx
  ext j
  by_contra hj
  have hjS : j ∈ S := (mem_supp' _ _).mpr hj
  have := congrFun hv (σ.symm ⟨j, hjS⟩)
  simp only [Equiv.apply_symm_apply, Pi.zero_apply] at this
  exact hj this

/-- **Sharpness**: any pair of supports with `|A| + |B| = N + 1` is attained. -/
theorem exists_supp_eq {U : Matrix m m K} (hU : MinorsNonzero U) (A B : Finset m)
    (h : A.card + B.card = Fintype.card m + 1) :
    ∃ x : m → K, supp x = A ∧ supp (U *ᵥ x) = B := by
  let L : (A → K) →ₗ[K] ((Bᶜ : Finset m) → K) :=
    Matrix.toLin' (U.submatrix (fun y : (Bᶜ : Finset m) => (y : m)) (fun z : A => (z : m)))
  have hlt : Module.finrank K ((Bᶜ : Finset m) → K) < Module.finrank K (A → K) := by
    rw [Module.finrank_fintype_fun_eq_card, Module.finrank_fintype_fun_eq_card,
      Fintype.card_coe, Fintype.card_coe, Finset.card_compl]
    have := Finset.card_le_univ B
    omega
  obtain ⟨v, hv, hv0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot
    (LinearMap.ker_ne_bot_of_finrank_lt (f := L) hlt)
  let x : m → K := fun j => if hj : j ∈ A then v ⟨j, hj⟩ else 0
  have hxA : ∀ j, j ∉ A → x j = 0 := fun j hj => by simp [x, hj]
  have hxv : ∀ z : A, x z = v z := fun z => by simp [x, z.2]
  have hx0 : x ≠ 0 := by
    intro h0
    apply hv0
    ext z
    rw [← hxv z, h0]
    rfl
  have hsx : supp x ⊆ A := fun j hj => by
    by_contra hjA
    exact (mem_supp' _ _).mp hj (hxA j hjA)
  have hsU : supp (U *ᵥ x) ⊆ B := by
    intro j hj
    by_contra hjB
    apply (mem_supp' _ _).mp hj
    have hL : L v ⟨j, Finset.mem_compl.mpr hjB⟩ = 0 := by
      rw [LinearMap.mem_ker.mp hv]
      rfl
    rw [mulVec_eq_sum_subtype U hxA j, ← hL]
    simp only [L, Matrix.toLin'_apply, mulVec, dotProduct, submatrix_apply, hxv]
  have hcard := card_add_card_supp_le hU hx0
  have h1 := Finset.card_le_card hsx
  have h2 := Finset.card_le_card hsU
  exact ⟨x, Finset.eq_of_subset_of_card_le hsx (by omega),
    Finset.eq_of_subset_of_card_le hsU (by omega)⟩

end Uncertainty

/-! ### Tao's uncertainty principle -/

section Tao

variable {p : ℕ} [hp : Fact p.Prime]

theorem fourierMatrix_minorsNonzero {ω : ℂ} (hω : IsPrimitiveRoot ω p) :
    MinorsNonzero (fourierMatrix p ω) := fun _ _ σ =>
  chebotarev hω Subtype.val_injective (Subtype.val_injective.comp σ.injective)

/-- **Tao's uncertainty principle** for `ℤ/p`, `p` prime: `|supp f| + |supp f̂| ≥ p + 1`,
with `f̂ ξ = Σₓ ω^(ξ x) f x` for any primitive `p`-th root of unity `ω`. -/
theorem tao_uncertainty {ω : ℂ} (hω : IsPrimitiveRoot ω p) {f : ZMod p → ℂ} (hf : f ≠ 0) :
    p + 1 ≤ (supp f).card + (supp (fourierMatrix p ω *ᵥ f)).card := by
  have := card_add_card_supp_le (fourierMatrix_minorsNonzero hω) hf
  rwa [ZMod.card] at this

/-- **Sharpness of Tao's bound**: every `A B` with `|A| + |B| = p + 1` are the supports of
some `f` and `f̂`. -/
theorem tao_uncertainty_sharp {ω : ℂ} (hω : IsPrimitiveRoot ω p) (A B : Finset (ZMod p))
    (h : A.card + B.card = p + 1) :
    ∃ f : ZMod p → ℂ, supp f = A ∧ supp (fourierMatrix p ω *ᵥ f) = B :=
  exists_supp_eq (fourierMatrix_minorsNonzero hω) A B (by rw [ZMod.card]; exact h)

private lemma fin_natCast_injective {ι : Type*} {a : ι → Fin p} (ha : Injective a) :
    Injective fun i => (((a i : Fin p) : ℕ) : ZMod p) := by
  intro i j hij
  simp only at hij
  rw [ZMod.natCast_eq_natCast_iff', Nat.mod_eq_of_lt (a i).isLt,
    Nat.mod_eq_of_lt (a j).isLt] at hij
  exact ha (Fin.ext hij)

omit hp in
/-- The unitary DFT is `p^(-1/2) (ω^(j k))` with `ω = exp(-2πi/p)`. -/
lemma dft_eq (j k : Fin p) : StatsLab.Sparse.dft p j k =
    (Real.sqrt p : ℂ)⁻¹ * Complex.exp (-(2 * Real.pi * Complex.I / p)) ^ ((j : ℕ) * (k : ℕ)) := by
  show Complex.exp (-(2 * Real.pi * Complex.I * ((j : ℕ) : ℂ) * ((k : ℕ) : ℂ) / p)) /
    (Real.sqrt p : ℂ) = _
  rw [← Complex.exp_nat_mul, div_eq_inv_mul]
  congr 2
  push_cast
  ring

theorem dft_minorsNonzero : MinorsNonzero (StatsLab.Sparse.dft p) := by
  intro A B σ
  set ω : ℂ := Complex.exp (-(2 * Real.pi * Complex.I / p)) with hωdef
  have hω : IsPrimitiveRoot ω p := by
    have := (Complex.isPrimitiveRoot_exp p hp.out.ne_zero).inv
    rwa [← Complex.exp_neg] at this
  have hM : (StatsLab.Sparse.dft p).submatrix (fun y : A => (y : Fin p))
      (fun y : A => (σ y : Fin p)) = (Real.sqrt p : ℂ)⁻¹ •
        Matrix.of fun y z : A => ω ^ (((y : Fin p) : ℕ) * ((σ z : Fin p) : ℕ)) := by
    ext y z
    rw [submatrix_apply, Matrix.smul_apply, of_apply, smul_eq_mul, dft_eq]
  rw [hM, det_smul]
  refine mul_ne_zero (pow_ne_zero _ (inv_ne_zero ?_)) (det_pow_mul_ne_zero hω _ _
    (fin_natCast_injective Subtype.val_injective)
    (fin_natCast_injective (Subtype.val_injective.comp σ.injective)))
  have : 0 < Real.sqrt p := Real.sqrt_pos.mpr (by exact_mod_cast hp.out.pos)
  exact_mod_cast this.ne'

/-- **Tao's uncertainty principle** for the unitary DFT of `SparseRecovery.lean`:
it sharpens `StatsLab.Sparse.donoho_stark` (`|supp x| · |supp x̂| ≥ p`) for prime `p`. -/
theorem tao_uncertainty_dft {x : Fin p → ℂ} (hx : x ≠ 0) :
    p + 1 ≤ (supp x).card + (supp (StatsLab.Sparse.dft p *ᵥ x)).card := by
  have := card_add_card_supp_le dft_minorsNonzero hx
  rwa [Fintype.card_fin] at this

end Tao

end StatsLab.Chebotarev
