# ADR-0377: A deflated Hutchinson trace estimator

- Status: Accepted (one new module, meant to be experimental; no existing function changes)
- Date: 2026-12-04

## Context

`linalg.hutchinson_trace` (EQ-LINALG-KRY-003) estimates `tr(M)` from Rademacher
probes; its variance `2 (||M||_F^2 - sum_i M_ii^2) / s` does not fall with the
spectral decay of `M`. ADR-0363 audited it and listed a variance-reduced
estimator as not covered. A search of `src/`, `docs/` and `tests/` for
`Hutch++`, `Musco`, `deflat` and `hutchpp` found no such estimator (the hits
are the unrelated Slepian-taper inverse iteration and the functional PCA power
iteration). The existing trace consumers are `design.linear_optimal_extended`
(Hutchinson with an inner CG solve), `design.fisher_trace` (ADR-0367; the
quantity is `z' R^-1 R_i R^-1 R_j z`, a quadratic form of a solve product, not
`z'Az` of an operator), `measurement.structured_covariance` and
`inverse.parameter_selection`; they were not changed.

No source was read for this change. The identity and the variance are derived
here. The structure is the one known as Hutch++ (Meyer, Musco, Musco and
Woodruff, 2021). That paper was not read, no reference key is added for it, and
no equivalence of the split, the constants or the guarantees with the published
algorithm is claimed. The function is named for what it computes: a Hutchinson
estimate of a deflated operator.

## Decision

`probstat.linalg.deflated_hutchinson_trace(operator, *, budget, deflation_rank=None,
exact_when_covered=True, seed=0)` in the new module `linalg/deflated_trace.py`,
returning the frozen dataclass `DeflatedTraceEstimate`. `hutchinson_trace` and
`stochastic_lanczos_logdet` are untouched (the module imports private helpers
of `krylov`, as `minres` does).

1. **Identity** (EQ-LINALG-KRY-013, derived here). For a square `A` and any `Q`
   with orthonormal columns, `P = Q Q'`: `A = P A P + P A (I-P) + (I-P) A P +
   (I-P) A (I-P)`, and `tr(P A (I-P)) = tr(A (I-P) P) = 0` by the cyclic
   property, likewise for the other cross term, so `tr(A) = tr(Q'AQ) + tr((I-P)
   A (I-P))`. Nothing needs `A` symmetric or definite, or `Q` to span anything
   in particular.
2. **Estimator.** `Q` is the thin Householder QR basis (existing
   `_orthonormal_columns`) of `A S` for `k` Gaussian columns (`k` forward
   applications). The exact part `tr(Q'AQ)` costs `k` more. The remainder is
   estimated by `p` Rademacher probes: `z = (I-P) g` (two Gram-Schmidt passes)
   and `z'Az = g'(I-P)A(I-P)g`, one application each. The budget counts forward
   applications: `2k + p`. Default `k = budget // 3`, `p = budget - 2k`;
   `deflation_rank` overrides (0 is plain probes of `A`; `k = n` needs
   `budget >= 2n`, draws no probe and is exact up to rounding).
3. **Unbiasedness and variance.** `E[g g'] = I` gives `E[z'Az | Q] = tr((I-P) A
   (I-P))`, so `E[T | Q] = tr(A)` for every `Q`. With `B` the symmetric part of
   `(I-P) A (I-P)`, `Var(T | Q) = 2 (||B||_F^2 - sum_j B_jj^2) / p` (the
   Hutchinson formula for `p` probes), and `Var(T) = E[Var(T | Q)] <= 2
   ||A_sym||_F^2 / p` because the deflation is a Frobenius contraction. Since
   `E[T | Q]` does not depend on `Q`, the total variance is the mean of the
   conditional variance, and the sample variance of the probe values divided by
   `p` (`stochastic_variance`, `standard_error`) is an unbiased estimate of
   `Var(T)` under independent probes; it is `nan` for one probe and `0` when
   there is no probe.
4. **Reported fields.** The estimate, the exact part, the stochastic part, the
   deflation rank, the probe count, the three application counts, the mode,
   the variance estimate, the individual probe values and the counted
   operator applications.
5. **Exact route when the budget covers the dimension.** With
   `deflation_rank=None`, `exact_when_covered=True` and `budget >= n` the `n`
   unit vectors give the diagonal (`mode="basis"`, `n` applications).
6. **Streams.** Sketch column `j` and probe `i` come from the children
   `("deflated_trace", "sketch", j)` and `("deflated_trace", "probe", i)` of
   the resolved stream, so a seed fixes the result.
7. **Refusals.** A non-square operator; a budget that is not a positive `int`;
   a default budget below 3; a deflation rank that is not an `int`, is negative
   or exceeds `n`; a budget below `2k + 1` (below `2n` for `k = n`).

## Consequences

- At equal budget the estimator can be much better on a decaying spectrum and
  much worse on a flat one. On `A = U diag(lambda) U'` with `n = 40`, budget
  30 (`k = 10`, `p = 10`) against 30 Hutchinson probes and 200 seeds each, the
  ratio of sample variances (Hutchinson over deflated) is 578 for `lambda_i =
  (i + 1)^-2`, 66 for `lambda_i = 0.7^i` and 0.036 for `lambda_i` linearly
  spaced in `[1, 2]`. The asymptotic rate of the published method was neither
  claimed nor measured.
- A diagonal operator is where plain Hutchinson is exact (every probe has
  `z_i^2 = 1`); the deflated probe `(I-P) g` is not a sign vector, so a
  multiple of the identity gives a nonzero variance (`A = 3 I`, `n = 12`, `k =
  3`, `p = 3`: estimates 39.04, 38.15, 33.34, 42.75 for seeds 0 to 3 against
  36). This is documented in the module pitfalls.
- The standard error describes the symmetric part; for a nonsymmetric `A` the
  estimator is still unbiased.
- Not covered: second-order or adaptive splits of the budget, a deflated
  log-determinant (the Lanczos quadrature of ADR-0363 is unchanged), Gaussian
  probes, `A'` products (a symmetric-part or transposed route), the Fisher
  trace term of ADR-0367 (its probe quantity is a product of solves and is not
  rewritten), and the guarantees of the published algorithm.

## Verification evidence

All commands from the repository root with `PYTHONPATH="src;tests"`.

- `python -m unittest test_deflated_trace`: 13 tests, OK on Windows Python 3.12
  (about 15 s) and OK under Python 3.11.15.
- Exact cases against `Fraction` traces of integer matrices: basis mode, `k =
  n` for a nonsymmetric matrix (error below `1e-12 * 63`, probes 0, 14
  applications), a symmetric rank-3 matrix with `k = 4` for five seeds (stochastic
  part below `1e-9` of the trace).
- Accounting for budgets 3, 4, 5, 17, 30, 31: `k = budget // 3`, probes `budget -
  2k`, counted forward applications equal to the budget, transpose applications
  zero, estimate equal to the exact part plus the probe mean.
- Unbiasedness over 150 seeds for the three test spectra under two stated rules
  (Chebyshev bound `5 sqrt(2 ||A||_F^2 / (p R))`, false alarm at most 0.04; and
  `4.5 sd / sqrt(R)`, about 7e-6 for a normal mean). Variance formula at rank 0
  (10 probes, 300 seeds): sample variance 0.1150 against the formula 0.1295,
  accepted within `4 sqrt((kurtosis - 1) / R)`; the mean reported variance is
  within four standard errors of the formula. The mean reported variance of
  the deflated estimate matches the sample variance of its estimates within
  four combined standard errors (0.00095 against 0.00088 for the geometric
  spectrum, 200 seeds, seeds 0 to 199 of the replication loop in the test).
- Variance ratios as given in Consequences; the tests assert above 10 for the
  two decaying spectra and below 0.5 for the flat one (150 seeds).
- Refusals as in Decision item 7.
- `ruff check` and `ruff format` on the module, `__init__`, and the test file,
  `mypy --strict` on the module: clean. `tests/test_documentation_contract.py`,
  `tests/test_architecture.py`, `tests/test_stability.py`,
  `tests/test_api_reference.py` and `tests/test_release_evidence.py`: see the
  final message for the counts.
