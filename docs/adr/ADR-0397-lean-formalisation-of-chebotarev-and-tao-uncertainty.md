# ADR-0397: Lean formalisation of Chebotarev's theorem and Tao's prime-order uncertainty principle

- Status: Accepted (formal proofs; no library API change)
- Date: 2026-12-05

## Context

ADR-0396 proved Donoho–Stark, `|supp x| · |supp x̂| ≥ N`, for the unitary DFT
(`formal/StatsLabFormal/SparseRecovery.lean`). For a prime length `p`, Tao (arXiv
math/0308286; Math. Res. Lett. 12, 2005) showed the stronger additive bound
`|supp f| + |supp f̂| ≥ p + 1`, and that every pair of supports with
`|A| + |B| = p + 1` occurs. Both rest on Chebotarev's theorem (1926): every square
minor of the `p × p` Fourier matrix is non-zero.

A literature scan on 2026-12-05 (note `docs/research/formal-engineering-theorems/`,
§7) found no formalisation of either result in any proof assistant. The search was
limited: the Lean Zulip archive and the Isabelle AFP index could not be queried. Mathlib
PR #41258 (open, not merged) adds Donoho–Stark on finite abelian groups, not
Chebotarev or Tao.

## Decision

1. Add `formal/StatsLabFormal/ChebotarevUncertainty.lean` (namespace
   `StatsLab.Chebotarev`), with no `sorry`:
   - `chebotarev`, `chebotarev_finset`, `det_pow_mul_ne_zero`: the minors of
     `(ω^(j k))_{j,k ∈ ℤ/p}` are non-zero for any primitive `p`-th root `ω ∈ ℂ`;
   - `tao_uncertainty`, `tao_uncertainty_sharp`: the bound `p + 1` and its sharpness;
   - `tao_uncertainty_dft`: the bound for `StatsLab.Sparse.dft p`, the matrix of
     `donoho_stark`, so the two results are stated for the same transform;
   - `card_add_card_supp_le`, `exists_supp_eq`: the bound and sharpness for any square
     matrix over a field whose square minors are all non-zero.
2. Proof route: Frenkel's proof (arXiv math/0312398) by descent in
   `ℤ[X]/(Φ_p)` modulo `ζ − 1`, with Tao's operator `x d/dx` and a Vandermonde system
   in place of Frenkel's degree induction. Tao's own proof of the lemma (multivariate
   division by the Vandermonde product) was not used because it needs more
   multivariate machinery. The route and its feasibility were recorded in the note
   (§8) before the proofs were filled.
3. Do not depend on Mathlib PR #41258.
4. Register the file in `formal/StatsLabFormal.lean`, its main theorems in
   `formal/AxiomAudit.lean`, and a row in `formal/README.md`.
5. Not done: no library code changes; no claim that the formalisation is the first.

## Consequences

- **Content.** The uncertainty principle for prime length is now proved in the same
  project as Donoho–Stark. For `p = 101` and a signal with 10 non-zero samples,
  Donoho–Stark only forces at least 11 non-zero DFT coefficients; the prime-order
  bound forces at least 92.
- **Reusable pieces.** `det_ne_zero_of_residue` (non-vanishing of `ζ^(aᵢ bⱼ)` minors
  over any domain with a residue map) and `lacunary_eq_zero` (a non-zero polynomial with
  at most `n` terms, whose exponents are distinct in the field, is not divisible by
  `(X − 1)^n`) do not mention `ℂ` or `p`.
- **Not covered.** Composite lengths, where the theorem fails (for `n = 4`, rows and
  columns `{0, 2}` give the zero minor `det [[1, 1], [1, 1]]`); analogues for other
  finite abelian groups.
- **Novelty.** None claimed for the mathematics. For the formalisation, the evidence
  is "no formalisation found in a limited search" (note §7), nothing stronger.
- **Cost.** About 500 lines of Lean; the file compiles in a few minutes against a
  prebuilt Mathlib, most of it import loading.

## Verification evidence

- `MATHLIB_PACKAGES=... formal/check.sh StatsLabFormal/ChebotarevUncertainty.lean`:
  `OK`.
- `formal/check.sh AxiomAudit.lean`: every new main theorem depends only on
  `propext`, `Classical.choice` and `Quot.sound`.
- grep: no `sorry`, `admit`, `axiom`, `native_decide` or `set_option` in the file.
