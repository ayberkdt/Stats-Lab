# ADR-0474: Lean proofs of engineering derivations used by the library

- Status: Accepted (formal proofs; no library API change)
- Date: 2026-12-06

## Context

Several library functions evaluate a closed form whose validity rests on a short
derivation that was stated, not proved:
- the success-run sample size and the bisection used for `allowed_failures > 0`
  ([EQ-REL-DATA-004]);
- the GUM law of propagation and its contribution split ([EQ-MEAS-GUM-003],
  [EQ-MEAS-GUM-004], [EQ-UQ-BUDGET-001]);
- `P_f = Φ(-β)` for FORM, and the Gaussian chance-constraint relation that the
  `robust.py` module docstring marks "derived here" ([EQ-REL-CHANCE-NORMAL-001]);
- the worst case of an affine constraint over an ellipsoid or a box, marked
  "classical, not read, derived here in ADR-0392" ([EQ-REL-ROBUST-001],
  [EQ-REL-ROBUST-002]);
- the log-weight of a normal importance proposal, marked "derived here"
  ([EQ-MEAS-DES-038]), and the unbiasedness and variance of importance sampling.

ADR-0396 already proves the Kalman-gain optimality, the scalar posterior bound
`P⁺ ≤ min(P, R)` and Cantelli's inequality, so those candidates are not repeated here.

## Decision

1. Add five Lean files to `formal/StatsLabFormal/` (no `sorry`, no new axiom). Each module
   docstring names the library function, its file and the published source.

   | Theorem (namespace `StatsLab.…`) | Statement | Source | Backs |
   |---|---|---|---|
   | `SuccessRun.pow_le_iff_mul_log_le`, `pow_le_iff_ceil_le`, `sampleSize_isLeast` | `Rⁿ ≤ 1 − C ⟺ n log R ≤ log(1 − C) ⟺ n ≥ ⌈log(1 − C)/log R⌉`; the ceiling is the least such `n` | Rausand, Barros, Høyland 2021; NUREG/CR-6823 ch. 6 | `engineering.reliability.success_run_sample_size` |
   | `SuccessRun.sampleSize_mono_confidence`, `sampleSize_mono_reliability` | more confidence or a higher target never needs fewer trials | same | same |
   | `SuccessRun.clopperPearson_le_iff`, `clopperPearson_antitone` | `1 − (1 − c)^{1/n} ≤ ε ⟺ (1 − ε)ⁿ ≤ 1 − c`; the limit decreases in `n` | Clopper and Pearson 1934 (zero-failure case) | `stats.inference.zero_failure_sample_size` |
   | `SuccessRun.binomCdf_succ`, `binomCdf_antitone`, `passes_of_le` | `F(r; n+1, p) = F(r; n, p) − p b(r; n, p)`; `F` is non-increasing in `n`, so the passing set is closed upwards and the bisection returns the least `n` | Johnson, Kemp, Kotz 2005, §3.6 | `success_run_sample_size(…, allowed_failures=r)` |
   | `Gum.covariance_linear`, `covariance_matrix_form` | `cov(∑aᵢXᵢ, ∑bⱼXⱼ) = ∑aᵢbⱼΣᵢⱼ`; for `Y = A X`, `(A Σ Aᵀ)ₖₗ` | JCGM 102:2011 §3.21 | `uq.gum.propagate_gum` (output covariance) |
   | `Gum.variance_linear`, `variance_affine`, `variance_linear_contributions` | `u_c² = ∑ᵢⱼ cᵢcⱼΣᵢⱼ = ∑(cᵢuᵢ)² + ∑_{i<j} 2cᵢcⱼΣᵢⱼ` | JCGM 100:2008 §5.2.2 eqs. (13), (16) | `propagate_gum` (contributions, cross terms); `UncertaintyBudget.combined_variance` |
   | `Gum.variance_linear_uncorrelated`, `variance_linear_indep` | `u_c² = ∑cᵢ²uᵢ²` | GUM §5.1.2 eq. (10) | `UncertaintyBudget.root_sum_square` ("equal to the law of propagation for independent inputs") |
   | `Gum.covariance_sq_le`, `sqrt_variance_linear_le`, `sqrt_variance_linear_full` | `|r| ≤ 1`; `u_c ≤ ∑|cᵢ|uᵢ`; with `rᵢⱼ = 1`, `u_c = |∑cᵢuᵢ|` | GUM §5.2.2 note 1 | worst-case budgets |
   | `Gum.variance_mean_uncorrelated` | mean of `n` uncorrelated draws: `σ²/n` | Owen 2013 ch. 2 | Monte Carlo standard errors |
   | `FORM.failure_prob_linear` | `ξ ~ N(m, S)`: `P(a + bᵀξ ≤ 0) = Φ(−(a + bᵀm)/√(bᵀSb))` | Cornell 1969; Ditlevsen and Madsen 1996 ch. 5 | `engineering.reliability.form_hlrf` (`Φ(−β)`) |
   | `FORM.chance_constraint_iff` | `P(a + bᵀξ ≤ 0) ≥ Φ(t) ⟺ a + bᵀm + t√(bᵀSb) ≤ 0` | Ben-Tal, El Ghaoui, Nemirovski 2009 §2.4; Boyd and Vandenberghe 2004 §4.4.2 | `robust.py` module docstring |
   | `FORM.failure_prob_standard`, `hasoferLind_isLeast` | in standard normal space `P_f = Φ(−a/‖b‖)`, and `|a|/‖b‖` is the least distance to the surface, attained at `−(a/‖b‖²) b` | Hasofer and Lind 1974 | `form_hlrf` (exact for a linear limit state) |
   | `FORM.failure_prob_affine`, `adjoint_norm_eq_of_cov_eq`, `beta_smul` | for `x = c + L u` the index is `(a + ⟪b,c⟫)/‖Lᵀb‖`, and it depends on `L` only through `L Lᵀ`; positive scaling of `g` leaves it unchanged | Ditlevsen and Madsen 1996 ch. 5 | FORM routines (choice of standardising transform) |
   | `FORM.stdGaussian_ball_le`, `stdGaussian_ball_lt` | `u ~ N(0, I_k)`, `k ≥ 1`: `P(‖u‖ ≤ ρ) ≤ 2Φ(ρ) − 1`, so with `ρ = Φ⁻¹(1 − ε)` it is `≤ 1 − 2ε < 1 − ε` | elementary (chi-square ordering) | `robust.py` docstring: the ellipsoid is not a `1 − ε` set |
   | `Robust.ellipsoid_support`, `box_support` | maxima `a + bᵀμ + ρ‖Lᵀb‖` and `a + bᵀμ + ∑rᵢ|bᵢ|`, with maximisers | Ben-Tal and Nemirovski 1998; Soyster 1973 | `robust_affine_support`, `robust_affine_constraint` |
   | `ImportanceSampling.gaussian_weight`, `gaussian_weight_prod` | `φ(x)/q(x) = exp(−x²/2 + ln s + e²/2)` for `x = m + s e`; product over coordinates | Owen 2013 §9.1 | `measurement.design.importance_sampling_normal_mean` |
   | `ImportanceSampling.integral_weight`, `integral_sq_weight`, `variance_estimator` | `E_Q[f w] = ∫ f p`; `E_Q[(f w)²] = ∫(f p)²/q`; the variance | Owen 2013 §9.1 eqs. 9.3–9.5 | importance-sampling estimators in `uq.monte_carlo`, `engineering.reliability` |
   | `ImportanceSampling.second_moment_ge`, `optProposal_*`, `optProposal_zero_variance` | `E_Q[(f w)²] ≥ (∫|f p|)²` for every proposal; `q* ∝ |f p|` attains it; for `f p ≥ 0` the estimator is a.s. constant | Kahn and Marshall 1953; Owen 2013 Theorem 9.1 | adaptive and cross-entropy importance sampling (the target they approximate) |

   Read status of the sources: citation only. The books and papers were not reopened for
   this record, so section and equation numbers are as remembered from the standard
   references and may be off by a section; the statements themselves are checked by Lean.
2. Append the five imports to `formal/StatsLabFormal.lean` and 48 main theorems to
   `formal/AxiomAudit.lean`.
3. Add `formal/scripts/check_engineering_foundations.py`, which checks the statements
   against the library: `success_run_sample_size`, `zero_failure_sample_size`,
   `propagate_gum`, `form_hlrf`, `robust_affine_support` and
   `importance_sampling_normal_mean`.
4. Not done:
   - no library code change;
   - no claim of new mathematics: every statement is classical;
   - not attempted: nonlinear FORM and SORM error terms, convergence of HL-RF, Jensen
     bounds for robust design;
   - two weaker forms were kept: the law of `c + L u` is not shown to equal
     `multivariateGaussian c (L Lᵀ)` (the invariance is stated through `‖Lᵀb‖² = ⟪b, L Lᵀ b⟫`
     instead), and the ellipsoid statement is the inequality, not the equality
     `1 − 2ε` for `k = 1`.

## Consequences

- **Verified properties of library code.**
  - The success-run test the code evaluates (`n log R ≤ log α`) is equivalent to
    `Rⁿ ≤ α`, and its closed form is the least solution.
  - With `allowed_failures > 0` the passing set is upward closed, so the bisection is
    correct (Lean for the monotonicity; the script for the code).
  - `propagate_gum` reports contributions and cross terms that add up to the exact
    variance of a linear model; `root_sum_square` equals the law of propagation exactly
    for uncorrelated inputs.
  - FORM is exact for a linear limit state with Gaussian inputs, and its index does not
    depend on the factorisation of the covariance.
  - The worst-case formulas of `robust_affine_support` are maxima, not only bounds.
  - The importance weight of `importance_sampling_normal_mean` is the pdf ratio.
- **Literature and earlier formalisations** (searches on 2026-12-06; "not found" is weak
  evidence: one or two queries per item, snippets only, no Zulip or AFP index query).
  - GUM propagation, FORM/Hasofer–Lind, importance sampling: no formalisation found in
    Lean, Coq or Isabelle.
  - Mathlib already has `variance_sum` and covariance bilinearity, so `variance_linear`
    is a short corollary; Mathlib also has `multivariateGaussian` and `stdGaussian`,
    which the FORM file uses.
  - Related HOL4 work by Hasan, Tahar and co-authors formalises reliability block
    diagrams and fault trees, not FORM.
  - The Isabelle AFP entry `S_Finite_Measure_Monad` has a theory `Montecarlo` (snippet
    only; no variance theorem seen).
  - No novelty is claimed for the mathematics or the formalisation.
- **Cost.** About 1 000 lines of Lean. Each file compiles in about 11 minutes against a
  prebuilt Mathlib on the test machine, mostly loading Mathlib. The script runs in
  seconds.

## Verification evidence

- `MATHLIB_PACKAGES=... formal/check.sh StatsLabFormal/<file>.lean` for each of
  `SuccessRun`, `GumPropagation`, `GaussianLimitState`, `RobustAffineSupport`,
  `ImportanceSampling`: `OK`. A grep finds no `sorry`, `admit`, `axiom` or
  `native_decide` in the five files.
- `formal/check.sh AxiomAudit.lean`, after compiling every file of
  `formal/StatsLabFormal/`: every listed theorem depends only on `propext`,
  `Classical.choice` and `Quot.sound`.
- `PYTHONPATH=src python formal/scripts/check_engineering_foundations.py`: 16 checks pass.
  Among them:
  - `success_run_sample_size` agrees with the closed form and with
    `zero_failure_sample_size` in 25 cases;
  - with `allowed_failures` it agrees with a brute-force least `n` in 18 cases;
  - `form_hlrf` returns `β = 1.309307341` for `a = 3`, `b = (1, −2, 0.5)`, equal to
    `a/‖b‖`;
  - `max_k P(χ²_k ≤ ρ²) − (1 − 2ε) = 5.6e-16` for `k = 1..10`; this is rounding at
    `k = 1`, where equality holds.
