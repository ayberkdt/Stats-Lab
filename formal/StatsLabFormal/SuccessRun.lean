/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Success-run (zero-failure) sample size, its monotonicity, the zero-failure Clopper–Pearson
bound, and the monotonicity of the binomial distribution function in the number of trials.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Success-run sample size

Library functions backed by this file:
* `uncertis.engineering.reliability.success_run_sample_size`
  (`src/uncertis/engineering/reliability/data.py`, [EQ-REL-DATA-004]);
* `uncertis.stats.inference.zero_failure_sample_size`
  (`src/uncertis/stats/inference/testing/confidence.py`).

With `n` independent trials of reliability `R`, the probability of no failure is `R ^ n`.
A test of `n` trials without failure demonstrates `R` at confidence `C` when
`R ^ n ≤ 1 - C` (success-run theorem; Rausand, Barros and Høyland, *System Reliability
Theory*, 3rd ed., 2021; Atwood et al., NUREG/CR-6823, 2003, ch. 6).

* `pow_le_iff_mul_log_le`: `R ^ n ≤ α ↔ n log R ≤ log α`, the exact test the code evaluates.
* `pow_le_iff_ceil_le`: `R ^ n ≤ α ↔ ⌈log α / log R⌉₊ ≤ n`, so
  `sampleSize R C = ⌈log (1 - C) / log R⌉₊` is the least such `n` (`sampleSize_isLeast`).
* `sampleSize_mono_confidence`, `sampleSize_mono_reliability`: more confidence or a higher
  reliability target never needs fewer trials.
* `clopperPearson_le_iff`: the zero-failure upper Clopper–Pearson limit
  `1 - (1 - c) ^ (1 / n)` is at most `ε` iff `(1 - ε) ^ n ≤ 1 - c`; with `R = 1 - ε` this is
  the success-run condition, so the two library functions solve the same inequality.
  `clopperPearson_antitone`: the limit decreases in `n`.
* `binomCdf_succ`: `F(r; n + 1, p) = F(r; n, p) - p · b(r; n, p)` for the binomial
  distribution function `F` and mass function `b` (a Pascal-rule identity, e.g. Johnson,
  Kemp and Kotz, *Univariate Discrete Distributions*, 3rd ed., 2005, §3.6).
  `binomCdf_antitone`: `F(r; n, p)` is non-increasing in `n`. Hence the set of `n` passing
  the test `F(r; n, 1 - R) ≤ 1 - C` (`allowed_failures = r`) is closed upwards
  (`passes_of_le`), which is what makes the bisection in `success_run_sample_size` return
  the least passing `n`.
-/

open Real

namespace StatsLab.SuccessRun

/-- The success-run test as evaluated in the code: `n log R ≤ log α`. -/
theorem pow_le_iff_mul_log_le {R α : ℝ} (hR0 : 0 < R) (hα : 0 < α) (n : ℕ) :
    R ^ n ≤ α ↔ (n : ℝ) * Real.log R ≤ Real.log α := by
  rw [← Real.log_le_log_iff (pow_pos hR0 n) hα, Real.log_pow]

/-- **Success-run theorem.** For `0 < R < 1` and `α > 0`, `R ^ n ≤ α` holds exactly from
`n = ⌈log α / log R⌉₊` on. -/
theorem pow_le_iff_ceil_le {R α : ℝ} (hR0 : 0 < R) (hR1 : R < 1) (hα : 0 < α) (n : ℕ) :
    R ^ n ≤ α ↔ ⌈Real.log α / Real.log R⌉₊ ≤ n := by
  have hlog : Real.log R < 0 := Real.log_neg hR0 hR1
  rw [pow_le_iff_mul_log_le hR0 hα, Nat.ceil_le, div_le_iff_of_neg hlog]

/-- The success-run sample size `⌈log (1 - C) / log R⌉₊`. -/
noncomputable def sampleSize (R C : ℝ) : ℕ := ⌈Real.log (1 - C) / Real.log R⌉₊

/-- `sampleSize R C` is the least number of failure-free trials that demonstrates
reliability `R` at confidence `C`. -/
theorem sampleSize_isLeast {R C : ℝ} (hR0 : 0 < R) (hR1 : R < 1) (hC : C < 1) :
    IsLeast {n : ℕ | R ^ n ≤ 1 - C} (sampleSize R C) := by
  have hα : 0 < 1 - C := by linarith
  refine ⟨?_, fun n hn => ?_⟩
  · exact (pow_le_iff_ceil_le hR0 hR1 hα _).2 le_rfl
  · exact (pow_le_iff_ceil_le hR0 hR1 hα n).1 hn

/-- A higher confidence never needs fewer trials. -/
theorem sampleSize_mono_confidence {R C₁ C₂ : ℝ} (hR0 : 0 < R) (hR1 : R < 1)
    (h12 : C₁ ≤ C₂) (hC₂ : C₂ < 1) : sampleSize R C₁ ≤ sampleSize R C₂ := by
  have h2 := (sampleSize_isLeast hR0 hR1 hC₂).1
  have hC₁ : C₁ < 1 := lt_of_le_of_lt h12 hC₂
  refine (sampleSize_isLeast hR0 hR1 hC₁).2 ?_
  show R ^ sampleSize R C₂ ≤ 1 - C₁
  have : R ^ sampleSize R C₂ ≤ 1 - C₂ := h2
  linarith

/-- A higher reliability target never needs fewer trials. -/
theorem sampleSize_mono_reliability {R₁ R₂ C : ℝ} (hR₁ : 0 < R₁) (h12 : R₁ ≤ R₂)
    (hR₂ : R₂ < 1) (hC : C < 1) : sampleSize R₁ C ≤ sampleSize R₂ C := by
  have hR₂0 : 0 < R₂ := lt_of_lt_of_le hR₁ h12
  have hR₁1 : R₁ < 1 := lt_of_le_of_lt h12 hR₂
  have h2 := (sampleSize_isLeast hR₂0 hR₂ hC).1
  refine (sampleSize_isLeast hR₁ hR₁1 hC).2 ?_
  show R₁ ^ sampleSize R₂ C ≤ 1 - C
  exact le_trans (pow_le_pow_left₀ hR₁.le h12 _) h2

/-- **Zero-failure Clopper–Pearson limit.** For `n ≥ 1` trials without failure, the upper
limit `1 - (1 - c) ^ (1 / n)` is at most `ε` iff `(1 - ε) ^ n ≤ 1 - c`. -/
theorem clopperPearson_le_iff {c ε : ℝ} (hc : c < 1) (hε1 : ε ≤ 1) {n : ℕ}
    (hn : 0 < n) :
    1 - (1 - c) ^ ((n : ℝ)⁻¹) ≤ ε ↔ (1 - ε) ^ n ≤ 1 - c := by
  have h1 : 0 ≤ 1 - ε := by linarith
  have h2 : 0 ≤ 1 - c := by linarith
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [show (1 - (1 - c) ^ ((n : ℝ)⁻¹) ≤ ε) ↔ (1 - ε ≤ (1 - c) ^ ((n : ℝ)⁻¹)) from
    ⟨fun h => by linarith, fun h => by linarith⟩,
    Real.le_rpow_inv_iff_of_pos h1 h2 hn', Real.rpow_natCast]

/-- The zero-failure upper limit decreases as the number of trials grows. -/
theorem clopperPearson_antitone {c : ℝ} (hc0 : 0 ≤ c) (hc : c < 1) {m n : ℕ} (hm : 0 < m)
    (hmn : m ≤ n) :
    1 - (1 - c) ^ ((n : ℝ)⁻¹) ≤ 1 - (1 - c) ^ ((m : ℝ)⁻¹) := by
  have h0 : 0 < 1 - c := by linarith
  have h1 : 1 - c ≤ 1 := by linarith
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have hmn' : (m : ℝ) ≤ n := by exact_mod_cast hmn
  have : (1 - c) ^ ((m : ℝ)⁻¹) ≤ (1 - c) ^ ((n : ℝ)⁻¹) :=
    Real.rpow_le_rpow_of_exponent_ge h0 h1 (inv_anti₀ hm' hmn')
  linarith

/-! ## The binomial distribution function in the number of trials -/

/-- Binomial mass `b(k; n, p) = C(n, k) p^k (1 - p)^(n - k)`. -/
noncomputable def binomPmf (n k : ℕ) (p : ℝ) : ℝ :=
  (n.choose k : ℝ) * p ^ k * (1 - p) ^ (n - k)

/-- Binomial distribution function `F(r; n, p) = ∑_{k ≤ r} b(k; n, p)`. -/
noncomputable def binomCdf (n r : ℕ) (p : ℝ) : ℝ :=
  ∑ k ∈ Finset.range (r + 1), binomPmf n k p

/-- With no failure allowed, the binomial test is the success-run test. -/
theorem binomCdf_zero (n : ℕ) (R : ℝ) : binomCdf n 0 (1 - R) = R ^ n := by
  simp [binomCdf, binomPmf]

/-- Pascal's rule for the binomial mass. -/
theorem binomPmf_succ_succ (n r : ℕ) (p : ℝ) :
    binomPmf (n + 1) (r + 1) p = p * binomPmf n r p + (1 - p) * binomPmf n (r + 1) p := by
  unfold binomPmf
  rw [Nat.choose_succ_succ, Nat.cast_add]
  rcases Nat.lt_or_ge r n with h | h
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_lt h
    have e1 : r + k + 1 + 1 - (r + 1) = k + 1 := by omega
    have e2 : r + k + 1 - r = k + 1 := by omega
    have e3 : r + k + 1 - (r + 1) = k := by omega
    rw [e1, e2, e3]
    ring
  · rcases Nat.eq_or_lt_of_le h with h' | h'
    · subst h'
      simp
      ring
    · rw [Nat.choose_eq_zero_of_lt h', Nat.choose_eq_zero_of_lt (by omega : n < r + 1)]
      simp

/-- **One more trial.** `F(r; n + 1, p) = F(r; n, p) - p · b(r; n, p)`. -/
theorem binomCdf_succ (n r : ℕ) (p : ℝ) :
    binomCdf (n + 1) r p = binomCdf n r p - p * binomPmf n r p := by
  induction r with
  | zero =>
    simp [binomCdf, binomPmf, pow_succ]
    ring
  | succ r ih =>
    unfold binomCdf at ih ⊢
    rw [Finset.sum_range_succ (fun k => binomPmf (n + 1) k p), ih,
      Finset.sum_range_succ (fun k => binomPmf n k p) (r + 1), binomPmf_succ_succ]
    ring

/-- The binomial distribution function is non-increasing in the number of trials. -/
theorem binomCdf_antitone {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (r : ℕ) :
    Antitone (fun n => binomCdf n r p) := by
  refine antitone_nat_of_succ_le fun n => ?_
  rw [binomCdf_succ]
  have : 0 ≤ binomPmf n r p := by
    unfold binomPmf
    have : 0 ≤ 1 - p := by linarith
    positivity
  nlinarith

/-- If `n` trials with at most `r` failures demonstrate `R` at confidence `C`, so do any
`m ≥ n` trials: the passing set is closed upwards. -/
theorem passes_of_le {R α : ℝ} (hR0 : 0 ≤ R) (hR1 : R ≤ 1) {r n m : ℕ} (hnm : n ≤ m)
    (hn : binomCdf n r (1 - R) ≤ α) : binomCdf m r (1 - R) ≤ α :=
  le_trans (binomCdf_antitone (by linarith) (by linarith) r hnm) hn

end StatsLab.SuccessRun
