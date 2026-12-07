# ADR-0483: Stored reference values for quadrature and optimization

- Status: Accepted
- Date: 2026-12-07

## Context

The tests of `numerics.quadrature.integrate`, of the minimizers and of
`brent_root` compared results with closed forms written in the test
modules, at tolerances chosen next to the code under test. Two things were
missing. There was no stored set of problems whose reference values are
produced by a program that does not import the library, and there was no
rule, fixed before the comparison, for what a result that reports
convergence must satisfy. The assurance programme asks for both (item
NA-B4), without adding a run-time dependency.

## Decision

1. **Two data files, each with an offline producer that imports mpmath and
   nothing from the library.**
   `tools/oracles/generate_quadrature_oracles.py` writes
   `tests/data/quadrature_oracles.json`, and
   `tools/oracles/generate_optimization_oracles.py` writes
   `tests/data/optimization_oracles.json`. Numbers are stored as decimal
   text with 40 digits. A reference is the value for the doubles that
   `float()` gives for the stored inputs, because that is the problem the
   library is handed.
2. **Quadrature records.** 52 integrals in ten classes: smooth (9),
   oscillatory (3), endpoint-singular (6), peaked (5), kinked (3),
   half-line (9), whole-line (5), wide (3), tiny or huge magnitude (6) and
   shifted (3). Each reference is an antiderivative evaluated at 60 and at
   90 digits, which must agree to 45, and is cross-checked by mpmath's own
   quadrature, which must agree to 30. The integrand is stored as an
   identifier with parameters; the producer and the test module each map
   the identifiers to functions separately.
3. **Optimization records.** Six nonlinear regressions whose data are the
   exact model plus the fixed perturbation `1e-3 sin(7 i + 1)`, so that the
   residual at the minimum is not zero; the stored minimiser is the Newton
   solution of the gradient equations at 60 digits, accepted only with a
   gradient norm below `1e-45`, a positive-definite Hessian and agreement
   to 40 digits with a run at 90 digits, and it comes with the residual
   sum of squares and the standard errors. Four smooth minimisation
   problems with closed-form minimisers (Rosenbrock, a quadratic of
   condition number `1e8`, Beale, a convex function of six variables) and
   six scalar roots complete the file. Every record carries labelled
   starting points, `near` and `far`.
4. **Acceptance rules written before the comparison.**
   - Quadrature: a result that reports convergence must be within ten times
     the largest of its own error estimate, the requested relative
     tolerance times the reference, and eight rounding units of the
     reference. A result that reports non-convergence is listed, not
     failed, except that `method="auto"` must converge on the smooth,
     half-line and whole-line classes.
   - Optimization: with `LRE = -log10(|x - r| / |r|)`, a least-squares run
     that reports convergence must meet declared minimum digits for every
     parameter and every standard error; BFGS and L-BFGS at least 6 digits
     of the minimiser, Nelder-Mead at least 3; the `near` starts of the
     first three regressions must converge.
   - A record that falls short is listed in the test module with the error
     measured when it was found. The test fails when a listed record
     starts to meet the rule and when its error moves, so a repair or a
     regression cannot pass unnoticed.
   - Negative controls. Each test module scores the same results against
     references that are wrong by a known amount, and requires every row
     to be rejected: the quadrature references multiplied by `1 + 1e-5`
     and with the sign reversed, the optimization references multiplied
     by `1.01`. A comparison that accepted these would show nothing.
5. **Registration.** The two files are entries `QUAD-REF-01` and
   `OPT-REF-01` of the oracle registry, with producer, consumer, record
   counts and the tolerance tokens.

## Consequences

- New files: the two producers, the two data files, and
  `tests/test_quadrature_reference_parity.py` and
  `tests/test_optimization_reference_parity.py`. The tests need no
  third-party package: references are parsed with `fractions.Fraction`.
  mpmath is needed only to regenerate the data.
- No library code changes with this record.
- The first run of the optimization comparison found a result that was
  wrong and reported as converged: `minimize_nelder_mead` on Beale's
  function from `(-2, 3)`. It was listed as a known shortfall and is
  repaired, and removed from the list, by ADR-0491.
- The quadrature rule is deliberately loose (a factor of ten on the
  result's own estimate). It tests that a converged result is consistent
  with what it reports, not that the estimate is sharp.
- The requirements were not committed before the data, since both entered
  together; the statement that they were fixed in advance is a statement
  by the authors, not something the history can show. The module
  docstrings say so.

## Verification

| Check | Result |
|---|---|
| `tests/test_quadrature_reference_parity.py` | 6 passed |
| `tests/test_optimization_reference_parity.py` | 7 passed |
| Quadrature references moved by `1e-5` or negated | rejected on all 143 converged rows with a non-zero reference (of 156) |
| Optimization references moved by 1 % | rejected on all 53 judged rows (of 60) |
| Quadrature records, three methods each | no converged result breaks the rule; the list of known shortfalls is empty |
| Records per file | 52 and 16 (`meta.record_count`) |
| Oracle registry | regenerated; `QUAD-REF-01` and `OPT-REF-01` present |

## References

- [REF-PIESSENS-QUADPACK-1983] and [REF-TAKAHASI-MORI-1974] for the two
  quadrature rules whose results are compared.
- [REF-NIST-STRD-LLS] for the practice of certified values with a
  log-relative-error measure, on which the optimization comparison is
  modelled; the certified data sets themselves are not stored here.
- ADR-0478 and ADR-0481 for the defects in least squares and quadrature
  that this comparison is meant to keep from returning.
