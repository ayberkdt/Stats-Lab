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

The identity and the variance are derived here. The deflation idea is that of
Hutch++ [REF-MEYER-MUSCO-MUSCO-WOODRUFF-2021] (Meyer, Musco, Musco and
Woodruff, arXiv:2010.09649): only the arXiv abstract page was read, not the
body of the paper, so its budget split, constants and guarantees are not
claimed; the split used here (`k = budget // 3` by default) is this module's
own choice. The function is named for what it computes: a Hutchinson estimate
of a deflated operator.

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
   `deflation_rank` overrides (0 gives probes of `A` with the distribution of
   `hutchinson_trace` but other draws, because the stream children differ; `k = n` needs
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
  `z_i^2 = 1`) and its variance does not depend on a shift `c I`; the deflated
  probe `(I-P) g` is not a sign vector, so a multiple of the identity gives a
  nonzero variance (`A = 3 I`, `n = 12`, `k = 3`, `p = 3`: estimates 39.04,
  38.15, 33.34, 42.75 for seeds 0 to 3 against 36). The loss on the third test
  spectrum is mostly this effect: its deflated variance is 3.45 against 0.196
  for the same matrix minus `1.5 I` (exact conditional formula, 2000 sketches),
  while Hutchinson's is unchanged. Any `c I + (decaying part)` is therefore a
  bad case, and the `2k` applications moved from probes to the subspace are a
  minor part of the loss. This is documented in the module pitfalls.
- For a nonsymmetric `A` the estimator is unbiased and `stochastic_variance`
  estimates its variance; only the conditional variance formula uses the
  symmetric part of the deflated operator. `stochastic_variance` estimates the
  variance of `estimate`, not that of `stochastic_part` alone (which also
  contains the variance of the exact part), and `standard_error`, its square
  root, is biased low.
- Not covered: second-order or adaptive splits of the budget, a deflated
  log-determinant (the Lanczos quadrature of ADR-0363 is unchanged), Gaussian
  probes, `A'` products (a symmetric-part or transposed route), the Fisher
  trace term of ADR-0367 (its probe quantity is a product of solves and is not
  rewritten), and the guarantees of the published algorithm.

## Verification evidence

All commands from the repository root with `PYTHONPATH="src;tests"`.

- `python -m unittest test_deflated_trace`: 15 tests, OK on Windows Python 3.12
  (about 24 s) and OK under Python 3.11.15.
- Exact cases against `Fraction` traces of integer matrices: basis mode, `k =
  n` for a nonsymmetric matrix (error below `1e-12 * 63`, probes 0, 14
  applications), a symmetric rank-3 matrix with `k = 4` for five seeds (stochastic
  part below `1e-9` of the trace), and `k = n` with `exact_when_covered=False`
  for budgets 15 and 20 (10 applications, no probe).
- Accounting for budgets 3, 4, 5, 17, 30, 31: `k = budget // 3`, probes `budget -
  2k`, counted forward applications equal to the budget, transpose applications
  zero, estimate equal to the exact part plus the probe mean. At rank 0 every
  probe value is recomputed from the seed's Rademacher vector (error below 1e-12).
- Unbiasedness over 150 seeds for the three spectra and a nonsymmetric matrix
  (the first spectrum plus an antisymmetric part): the mean within `5 sqrt(V /
  R)` of the exact trace, `V` the total variance recomputed in the test from 50
  independent sketches with the closed form of the conditional variance
  (relative Monte Carlo error of `V`: 5 percent, 10 percent, 0.25 percent and 5
  percent); false alarm about 6e-7 for a normal mean. A second rule,
  `4.5 sd / sqrt(R)`, about 7e-6. Wrong estimators written for this check
  (mean divided by `p - 1`, no projection of the probes, exact part counted
  twice, probes drawn from the sketch stream) all fail the first rule on the
  three spectra.
- Variance formula at rank 0 (10 probes, 1000 seeds): the mean reported
  variance is within 3.5 standard errors (about 9 percent) of `2 (||A||_F^2 -
  sum A_ii^2) / p`, so a factor `p / (p - 1)` fails; false alarm about 5e-4.
  The sample variance of the estimates is also within `4 sqrt((kurtosis - 1) /
  R)` of it.
- Calibration: the mean reported variance matches the sample variance of the
  estimates within four combined standard errors (geometric spectrum), and
  matches `V` for the nonsymmetric matrix. Over 200 seeds (outside the tests,
  which use 150) the geometric values are 0.00095 reported against 0.00088
  sample variance.
- Variance ratios as given in Consequences (200 seeds, outside the tests). The
  tests use 150 seeds (ratios 544, 70 and 0.035) and assert above 10 for the
  two decaying spectra and below 0.5 for the shifted one; the measured ratios
  are 22, 7.2 and 18 combined standard deviations beyond these thresholds
  (kurtosis-based).
- Refusals as in Decision item 7.
- `ruff check` and `ruff format` on the module, `__init__`, and the test file,
  `mypy --strict` on the module: clean. `python -m pytest
  tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py
  tests/test_release_evidence.py -q -p no:cacheprovider`: 81 passed, 104
  subtests passed (146.5 s, before the review fixes; rerun results in the
  next item). `python -m pytest tests/test_deflated_trace.py
  tests/test_oracle_registry.py tests/test_trace_logdet.py -q -p
  no:cacheprovider`: 69 passed, 13 subtests passed (56.2 s, before the review
  fixes).
