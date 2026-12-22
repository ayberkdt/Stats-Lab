# ADR-0613: Reliability comparisons survive a failed design-point search

- Status: Accepted
- Date: 2026-12-22

## Context

`compare_reliability_methods` and `UQStudy.reliability` run several estimators
on one limit state. FORM runs first, because SORM, importance sampling and line
sampling reuse its design point. When its search raised, the whole comparison
raised, and the estimators that need no design point were never run.

This happens on a standard benchmark. The four-branch series system of Echard
et al. (2011) has a symmetric kink at the origin, where the central difference
gradient is exactly zero. The benchmark report lists FORM, SORM and both
importance-sampling rows as failed there, while subset simulation and crude
Monte Carlo work when they are called one by one. A user of
`UQStudy.reliability` got an exception and no number at all.

A search that ends without convergence had the same effect, because `sorm`
refuses such a point.

## Decision

1. A FORM search whose gradient vanishes no longer ends the comparison. Its
   dependent rows are listed in `MethodComparison.failures` as
   `(method, reason)`, in the labels of `rows`, and the other methods run.
   SORM is listed there too when the search did not converge.
2. `failures` has the default `()`, so `rows` and every result without a
   failure are unchanged. `row(label)` repeats the reason in its `KeyError`.
3. The error is raised as before when no requested method is left. Invalid
   arguments are never turned into failures: only the private
   `_VanishedGradientError`, a `ValueError`, is caught.
4. `compare_reliability_methods`, `UQStudy.reliability` and `UQStudy.form`
   accept `start`, which `form_hlrf` and `UQStudy.design_points` already had.
5. The study records the failed methods and warns with the reason.

**No automatic restart.** Restarting FORM from another point would fill the
missing rows, and ADR-0065 already decided against following one branch
silently. The four-branch system shows why. From `(0.5, 0.5)` the search finds
one of four design points, and importance sampling around it gives 9.3e-4
against the reference 4.457e-3. A failure that is named is better than a
number that is too small by a factor of five.

## Consequences

- Code that relied on the exception to detect a failed FORM search inside a
  mixed comparison has to read `failures`.
- Benchmark adapters run one method per call and still see the exception.

## Verification

`tests/test_model_reliability.py::FailedDesignPointSearchTests`: the two
sampling rows agree with the quadrature reference within four reported standard
errors, every lost row is named once, `start` restores the rows with
`beta = 3`, single-method calls and invalid arguments still raise, and the
study reports what is missing. Eight of the nine tests fail on the previous
code; the ninth guards the unchanged exception.
