/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

ADR-0291: the excess of the gain about the coefficients under an inverse-Wishart prior
over the known-covariance gain.
-/
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# The excess is a difference of covariance gains

`measurement.design.metrology.unknown_covariance.wishart_noise_information_gain` returns, with
`D(ν; m) = ∑_{i<d} [ψ((ν - i + m)/2) - ψ((ν - i)/2)]`,
`ln K(ν) = -(n d / 2) ln π + ln Γ_d((ν + n)/2) - ln Γ_d(ν/2)` and
`h(ν) = -ln K(ν) + (ν + n)/2 D(ν; n)`:

* `theta - known_noise = h(ν) - h(ν + p) - (n/2) D(ν; p)` (the gain about `B` minus `d G`);
* `covariance = J(ν) = h(ν) - (n d / 2)(ln 2π + 1) + (n/2)(d ln 2 + ∑_{i<d} ψ((ν - i)/2))`.

`thetaExcess_eq` proves `theta - known_noise = J(ν) - J(ν + p)` for **any** functions
`ψ` and `ln Γ` (so it is an identity of the code, not of special-function facts). The
information-theoretic reading, proved on paper in
`docs/research/formal-verification/README.md` (Theorem W1): `J(ν)` is the information
that `n` rows carry about `Σ` under an `IW(Ψ, ν)` prior, and the excess equals the mutual
information `I(E; B)` of the noise matrix and the coefficient matrix, hence it is
positive for every design, every `ν > d - 1` and `n, p ≥ 1`, and symmetric in `n` and
`p`. Its expansion `n p d (d + 1) / (4 ν²) + O(ν⁻³)` is Theorem W2 of the note.

`thetaExcess_eq_sum` writes the excess as a sum of `d` one-dimensional terms; this is the
form used for the asymptotic expansion.
-/

open Finset Real

namespace StatsLab.Wishart

variable (ψ lg : ℝ → ℝ) (n d p : ℕ)

/-- `D(ν; m) = ∑_{i<d} [ψ((ν - i + m)/2) - ψ((ν - i)/2)]` (`_digamma_sum`). -/
noncomputable def Dsum (ν m : ℝ) : ℝ :=
  ∑ i ∈ range d, (ψ ((ν - i + m) / 2) - ψ ((ν - i) / 2))

/-- `ln Γ_d(a) = d (d - 1)/4 ln π + ∑_{i<d} ln Γ(a - i/2)` (`multivariate_log_gamma`). -/
noncomputable def lgd (a : ℝ) : ℝ :=
  (d : ℝ) * (d - 1) / 4 * log π + ∑ i ∈ range d, lg (a - i / 2)

/-- `h(ν) = -ln K(ν) + (ν + n)/2 D(ν; n)` (`_matrix_t_entropy_core`). -/
noncomputable def hcore (ν : ℝ) : ℝ :=
  -(-((n : ℝ) * d / 2) * log π + lgd lg d ((ν + n) / 2) - lgd lg d (ν / 2))
    + (ν + n) / 2 * Dsum ψ d ν n

/-- `theta - known_noise` as computed by `wishart_noise_information_gain`. -/
noncomputable def thetaExcess (ν : ℝ) : ℝ :=
  hcore ψ lg n d ν - hcore ψ lg n d (ν + p) - (n : ℝ) / 2 * Dsum ψ d ν p

/-- The field `covariance` of `wishart_noise_information_gain`: the gain about `Σ`. -/
noncomputable def covGain (ν : ℝ) : ℝ :=
  hcore ψ lg n d ν - (n : ℝ) * d / 2 * (log (2 * π) + 1)
    + (n : ℝ) / 2 * ((d : ℝ) * log 2 + ∑ i ∈ range d, ψ ((ν - i) / 2))

/-- **The excess is a difference of covariance gains**: `theta - known_noise` equals
`covariance(ν) - covariance(ν + p)`, for any `ψ` and `ln Γ`. -/
theorem thetaExcess_eq (ν : ℝ) :
    thetaExcess ψ lg n d p ν = covGain ψ lg n d ν - covGain ψ lg n d (ν + p) := by
  have key : ∑ i ∈ range d, ψ ((ν + p - i) / 2) - ∑ i ∈ range d, ψ ((ν - i) / 2)
      = Dsum ψ d ν p := by
    rw [← Finset.sum_sub_distrib]
    unfold Dsum
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 2
    ring
  simp only [thetaExcess, covGain]
  rw [← key]
  ring

/-- One term of the covariance gain: with `x = (ν - i)/2`, `a = n/2`, `c = i/2`,
`j(x) = -[ln Γ(x + a) - ln Γ(x)] + (x + c + a)[ψ(x + a) - ψ(x)] - a + a ψ(x)`. -/
noncomputable def jterm (a c x : ℝ) : ℝ :=
  -(lg (x + a) - lg x) + (x + c + a) * (ψ (x + a) - ψ x) - a + a * ψ x

/-- **The covariance gain is a sum of `d` one-dimensional terms** `j((ν - i)/2)`. -/
theorem covGain_eq_sum (ν : ℝ) :
    covGain ψ lg n d ν = ∑ i ∈ range d, jterm ψ lg ((n : ℝ) / 2) ((i : ℝ) / 2) ((ν - i) / 2) := by
  have hc : ∀ i : ℕ, (ν + n) / 2 - (i : ℝ) / 2 = (ν - i) / 2 + n / 2 := fun i => by ring
  have hd : ∀ i : ℕ, ν / 2 - (i : ℝ) / 2 = (ν - i) / 2 := fun i => by ring
  have he : ∀ i : ℕ, (ν - i + n) / 2 = (ν - (i : ℝ)) / 2 + n / 2 := fun i => by ring
  have hx : ∀ i : ℕ, (ν - (i : ℝ)) / 2 + i / 2 + n / 2 = (ν + n) / 2 := fun i => by ring
  simp only [covGain, hcore, lgd, Dsum, jterm, hc, hd, he, hx]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_neg_distrib,
    ← Finset.mul_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  rw [Real.log_mul two_ne_zero Real.pi_ne_zero]
  ring

end StatsLab.Wishart
