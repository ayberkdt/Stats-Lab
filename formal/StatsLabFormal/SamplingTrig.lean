/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Sampling of band-limited periodic signals: uniqueness from 2d + 1 samples, sharpness of
that count, and aliasing.
-/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.RingTheory.RootsOfUnity.Complex
import Mathlib.Algebra.Polynomial.Roots

/-!
# Finite sampling theorem for trigonometric polynomials

A periodic signal whose spectrum lies in the harmonics `-d, …, d` is

  `trigPoly d c θ = ∑_{j < 2d+1} c j · exp(i (j - d) θ)`.

* `trigPoly_eq_zero`: if it vanishes at `N ≥ 2d + 1` angles that are distinct modulo
  `2π`, all its coefficients vanish. The samples need not be equally spaced.
* `trigPoly_eq_of_uniform`: two such signals that agree on `N ≥ 2d + 1` equally spaced
  samples per period are equal. This is the periodic form of the Nyquist rate: more than
  two samples per period of the highest harmonic.
* `trigPoly_uniform_sharp`: with `N = 2d` equally spaced samples there is a non-zero
  signal (`2 i sin(d θ)`) that vanishes at every sample, so `2d + 1` cannot be lowered.
* `cos_alias`, `cos_fold`: sampled at rate `fs`, the frequencies `f + k fs` and `fs - f`
  give the same samples as `f` (the latter with the phase reversed).
-/

open Complex

namespace StatsLab.Sampling

/-- A trigonometric polynomial with harmonics `-d, …, d`. -/
noncomputable def trigPoly (d : ℕ) (c : Fin (2 * d + 1) → ℂ) (θ : ℝ) : ℂ :=
  ∑ j : Fin (2 * d + 1), c j * exp ((((j : ℕ) : ℂ) - d) * θ * I)

private lemma trigPoly_eq_eval (d : ℕ) (c : Fin (2 * d + 1) → ℂ) (θ : ℝ) :
    trigPoly d c θ =
      (∑ j : Fin (2 * d + 1), c j * exp (θ * I) ^ (j : ℕ)) * exp (-(d : ℂ) * θ * I) := by
  unfold trigPoly
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mul_assoc (c j), ← Complex.exp_nat_mul, ← Complex.exp_add]
  refine congrArg _ (congrArg _ ?_)
  ring

private lemma exp_uniform (N k : ℕ) :
    exp (((2 * Real.pi * k / N : ℝ) : ℂ) * I) = exp (2 * Real.pi * I / N) ^ k := by
  rw [← Complex.exp_nat_mul]
  congr 1
  push_cast
  ring

/-- **Uniqueness from `2d + 1` distinct samples.** -/
theorem trigPoly_eq_zero {d N : ℕ} (c : Fin (2 * d + 1) → ℂ) (θ : Fin N → ℝ)
    (hinj : Function.Injective fun i => exp (θ i * I)) (hN : 2 * d + 1 ≤ N)
    (h : ∀ i, trigPoly d c (θ i) = 0) : c = 0 := by
  classical
  set p : Polynomial ℂ :=
    ∑ j : Fin (2 * d + 1), Polynomial.C (c j) * Polynomial.X ^ (j : ℕ) with hp
  have hdeg : p.natDegree < N := by
    have h2 : p.natDegree ≤ 2 * d := by
      refine Polynomial.natDegree_sum_le_of_forall_le _ _ ?_
      intro j _
      calc (Polynomial.C (c j) * Polynomial.X ^ (j : ℕ)).natDegree ≤ (j : ℕ) :=
            Polynomial.natDegree_C_mul_X_pow_le _ _
        _ ≤ 2 * d := Nat.lt_succ_iff.mp j.isLt
    omega
  have hev : ∀ i, p.eval (exp (θ i * I)) = 0 := by
    intro i
    have h1 := h i
    rw [trigPoly_eq_eval] at h1
    have hne : exp (-(d : ℂ) * (θ i) * I) ≠ 0 := Complex.exp_ne_zero _
    have h3 := (mul_eq_zero.mp h1).resolve_right hne
    simpa [hp, Polynomial.eval_finsetSum] using h3
  have hp0 : p = 0 :=
    Polynomial.eq_zero_of_natDegree_lt_card_of_eval_eq_zero p hinj hev
      (by rw [Fintype.card_fin]; exact hdeg)
  funext m
  have h4 := congrArg (fun q => Polynomial.coeff q (m : ℕ)) hp0
  simp only [hp, Polynomial.finsetSum_coeff, Polynomial.coeff_C_mul_X_pow,
    Polynomial.coeff_zero] at h4
  rw [Finset.sum_eq_single m] at h4
  · simpa using h4
  · intro b _ hb
    rw [if_neg]
    intro h'
    exact hb (Fin.ext h').symm
  · simp

/-- **Sampling theorem, periodic form.** `N ≥ 2d + 1` equally spaced samples determine
the signal. -/
theorem trigPoly_eq_of_uniform {d N : ℕ} (hN : 2 * d + 1 ≤ N) (c c' : Fin (2 * d + 1) → ℂ)
    (h : ∀ i : Fin N, trigPoly d c (2 * Real.pi * i / N) = trigPoly d c' (2 * Real.pi * i / N)) :
    c = c' := by
  have hN0 : N ≠ 0 := by omega
  have hω := Complex.isPrimitiveRoot_exp N hN0
  have hinj : Function.Injective
      fun i : Fin N => exp ((((2 * Real.pi * (i : ℕ) / N : ℝ)) : ℂ) * I) := by
    intro i j hij
    simp only [exp_uniform] at hij
    exact Fin.ext (hω.pow_inj i.isLt j.isLt hij)
  have key : c - c' = 0 := by
    refine trigPoly_eq_zero (c - c') (fun i : Fin N => 2 * Real.pi * (i : ℕ) / N) hinj hN ?_
    intro i
    have hi := h i
    have hlin : trigPoly d (c - c') (2 * Real.pi * (i : ℕ) / N) =
        trigPoly d c (2 * Real.pi * (i : ℕ) / N) - trigPoly d c' (2 * Real.pi * (i : ℕ) / N) := by
      unfold trigPoly
      simp only [Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
    rw [hlin]
    exact sub_eq_zero.mpr hi
  exact sub_eq_zero.mp key

/-- **Sharpness.** With `2d` equally spaced samples a non-zero signal is invisible. -/
theorem trigPoly_uniform_sharp {d : ℕ} (hd : 0 < d) :
    ∃ c : Fin (2 * d + 1) → ℂ, c ≠ 0 ∧
      ∀ i : Fin (2 * d), trigPoly d c (2 * Real.pi * i / (2 * d)) = 0 := by
  classical
  have hd0 : (d : ℂ) ≠ 0 := by exact_mod_cast hd.ne'
  let a : Fin (2 * d + 1) := ⟨2 * d, by omega⟩
  let b : Fin (2 * d + 1) := ⟨0, by omega⟩
  have hab : a ≠ b := by
    intro h
    have := congrArg Fin.val h
    simp [a, b] at this
    omega
  refine ⟨fun j => if (j : ℕ) = 2 * d then 1 else if (j : ℕ) = 0 then -1 else 0, ?_, ?_⟩
  · intro h
    have := congrFun h a
    simp [a] at this
  · intro i
    unfold trigPoly
    rw [Finset.sum_eq_add a b hab]
    · have e1 : ((((a : ℕ) : ℂ) - d) * (((2 * Real.pi * (i : ℕ) / (2 * d) : ℝ)) : ℂ) * I) =
          ((i : ℕ) : ℂ) * (Real.pi * I) := by
        simp only [a]
        push_cast
        field_simp
        ring
      have e2 : ((((b : ℕ) : ℂ) - d) * (((2 * Real.pi * (i : ℕ) / (2 * d) : ℝ)) : ℂ) * I) =
          -(((i : ℕ) : ℂ) * (Real.pi * I)) := by
        simp only [b]
        push_cast
        field_simp
        ring
      rw [e1, e2]
      have e3 : exp (((i : ℕ) : ℂ) * (Real.pi * I)) = exp (-(((i : ℕ) : ℂ) * (Real.pi * I))) := by
        have : ((i : ℕ) : ℂ) * (Real.pi * I) =
            -(((i : ℕ) : ℂ) * (Real.pi * I)) + ((i : ℕ) : ℂ) * (2 * Real.pi * I) := by ring
        conv_lhs => rw [this]
        rw [Complex.exp_add, Complex.exp_nat_mul_two_pi_mul_I, mul_one]
      simp [a, b, e3, hd.ne']
    · intro j _ hj
      have h1 : (j : ℕ) ≠ 2 * d := fun h => hj.1 (Fin.ext h)
      have h2 : (j : ℕ) ≠ 0 := fun h => hj.2 (Fin.ext h)
      simp [h1, h2]
    · intro h; exact absurd (Finset.mem_univ a) h
    · intro h; exact absurd (Finset.mem_univ b) h

/-- **Aliasing.** Frequencies differing by a multiple of the sampling rate give the same
samples. -/
theorem cos_alias (f fs φ : ℝ) (hfs : fs ≠ 0) (k n : ℤ) :
    Real.cos (2 * Real.pi * (f + k * fs) * (n / fs) + φ) =
      Real.cos (2 * Real.pi * f * (n / fs) + φ) := by
  have h : 2 * Real.pi * (f + k * fs) * (n / fs) + φ =
      (2 * Real.pi * f * (n / fs) + φ) + ((k * n : ℤ) : ℝ) * (2 * Real.pi) := by
    push_cast
    field_simp
    ring
  rw [h, Real.cos_add_int_mul_two_pi]

/-- **Folding.** `fs - f` is seen as `f` with the phase reversed. -/
theorem cos_fold (f fs φ : ℝ) (hfs : fs ≠ 0) (n : ℤ) :
    Real.cos (2 * Real.pi * (fs - f) * (n / fs) + φ) =
      Real.cos (2 * Real.pi * f * (n / fs) - φ) := by
  have h : 2 * Real.pi * (fs - f) * (n / fs) + φ =
      -(2 * Real.pi * f * (n / fs) - φ) + (n : ℝ) * (2 * Real.pi) := by
    field_simp
    ring
  rw [h, Real.cos_add_int_mul_two_pi, Real.cos_neg]

end StatsLab.Sampling
