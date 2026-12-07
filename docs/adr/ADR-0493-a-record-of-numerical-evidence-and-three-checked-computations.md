# ADR-0493: A record of numerical evidence, and three checked computations

- Status: Accepted (provisional interface)
- Date: 2026-12-07

## Context

A solver in this library returns a number and a `converged` flag. The flag
says that the solver's own stopping test passed. It does not say how far
the number can be from the quantity it stands for, and the two are easy to
confuse. Two measured examples:

1. **A small residual with a large error.** For the Hilbert matrix of order
   ten with right-hand side `H 1` (both rounded to binary64), `lu_solve`
   returns a solution whose scaled residual is `9.5e-18`. Its error against
   the exact rational solution of the rounded system is of order `1e-4`. A
   caller who reads the residual as accuracy is wrong by thirteen digits.
2. **A fit that runs away.** For
   `y = b1 (x^2 + x b2) / (x^2 + x b3 + b4)` on eleven noise-free points,
   the start `(2.5, 3.9, 4.15, 3.9)` drives three parameters to magnitudes
   of `1e6` to `1e10` along a direction in which the model tends to a
   limit. First-order data at the returned point do not separate this from
   a distant minimum.

Higher-precision pieces already exist (double-double kernels for normal
tails, exact rational paths in a few modules, decimal reference
evaluations for benchmarks, iterative refinement in the indefinite
solver), but no common way to say which statement a result supports. This
record adds one, as an opt-in pilot. It does not change any existing
function or default.

## Decision

1. **One record type, `uncertis.numerics.NumericalEvidence`.** It is an
   immutable record with the method, the arithmetic, the requested
   tolerance and its scale, the assumptions that were checked, a status, an
   error kind and value, the residual, a condition estimate, the rank, the
   history of precision steps, any fallback, counts and warnings, and one
   sentence of scope. A missing diagnostic is `None`, never zero.
2. **Four error kinds.** `rigorous_bound` (a proved upper bound of the
   absolute error for the binary64 inputs exactly as given),
   `estimated` (a formula or the behaviour of an iteration),
   `empirical` (a difference to an independent recomputation),
   `not_available`.
3. **Four statuses.** `bounded` requires a rigorous bound that meets the
   requested tolerance (or no tolerance). `checked` means an independent
   recomputation met the tolerance and nothing is proved. `estimated`
   means an estimate exists, or only the solver's own diagnostics.
   `limit_reached` means the tolerance was not shown to be met within the
   budget; the best value is returned with what is known about it.
4. **The record refuses contradictory contents.** A `bounded` status
   without a rigorous bound, without listed assumptions, or with a bound
   larger than the tolerance times the scale cannot be constructed; nor
   can an error value without a kind, a negative or NaN diagnostic, or an
   infinite value outside the condition estimate. `to_json` is canonical
   (sorted keys, no NaN token; every float is written with its
   hexadecimal form), and `from_dict` refuses unknown keys, missing keys
   and another schema version.
5. **Three modes**, defined in `uncertis.numerics.checked`: `standard`
   (the library result, no claim), `checked` (an independent check, and a
   bound where one can be proved), `reference` (exact or enclosed
   arithmetic where the problem allows it). Each checked routine lives in
   the package of the routine it checks, so that no package imports one
   above it: the linear solve in `uncertis.numerics`, the least-squares
   check in `uncertis.numerics.optimize`, the normal tail in
   `uncertis.stats.distributions`.
6. **`solve_linear_checked`.** In `checked` mode the binary64 LU solution
   is refined while the exact rational residual decreases. Then, with `R`
   the binary64 approximate inverse and `G = I - R A` formed exactly, if
   `||G||_inf < 1` the matrix is non-singular and
   `||x* - x||_inf <= ||R r||_inf / (1 - ||G||_inf)`, with `R r` exact and
   the result rounded upwards. This follows from
   `A^-1 = (I - G)^-1 R` (Neumann series). If `||G||_inf >= 1` no bound is
   given: the status is `limit_reached` and the value `||R|| ||r||` is
   labelled an estimate. In `reference` mode the system is solved by
   fraction-free elimination on the exact dyadic entries and each
   component is rounded to the nearest double; the bound is the exact
   rounding error. Both exact modes refuse orders above `max_exact_size`
   (40 by default) instead of falling back silently.
7. **`least_squares_checked`.** After the Levenberg-Marquardt solve it
   evaluates the residual once more, takes the Jacobian from the caller or
   from the central-difference Jacobian with an error estimate
   (ADR-0480), and reports the largest cosine between a Jacobian column
   and the residual, the numerical rank and condition number of the
   Jacobian, and the Gauss-Newton step that would still be taken. The
   status is `checked` when the solver converged, the rank is full and
   that step is below the tolerance. The status is never `bounded`, and
   `reference` mode is a `ValueError`: a callback that returns binary64
   values cannot support a stronger statement, whatever precision the
   solver uses. A separate flag says whether the covariance is usable
   (convergence, full rank, `condition * eps < 1e-3`, more residuals than
   parameters), because a point can be usable while its standard errors
   are not.
8. **`normal_upper_tail_checked`.** The library value of `P(Z > z)` is
   compared with an enclosure computed in decimal interval arithmetic:
   lower end points under rounding towards minus infinity, upper end
   points towards plus infinity, at 30, 50, 80 and 120 digits. For
   `|z| <= 3` the positive series of `Phi(z) - 1/2` with a geometric bound
   of its remainder is used; for `3 < z <= 1000` two consecutive
   convergents of the continued fraction of Mills' ratio, which lie on
   either side of its limit; beyond that `0 < Q(z) <= exp(-z^2/2)/2`. The
   constant `pi` comes from Machin's formula with alternating series. In
   `checked` mode the library value is never replaced: a value that is off
   by more than the tolerance is reported as `limit_reached` with the
   measured bound. In `reference` mode the value becomes the double to
   which every point of the enclosure rounds, when there is one.

## Consequences

- New public names in `uncertis.numerics`: `NumericalEvidence`,
  `PrecisionStep`, `ERROR_KINDS`, `EVIDENCE_STATUSES`,
  `EVIDENCE_SCHEMA_VERSION`, `solve_linear_checked` and
  `CheckedLinearSolve`; in `uncertis.numerics.optimize`:
  `least_squares_checked` and `CheckedLeastSquares`; in
  `uncertis.stats.distributions`: `normal_upper_tail_checked` and
  `CheckedTail`. All are marked provisional in their docstrings: names
  and fields may change before they are declared stable.
- No existing function returns the record, and no existing result or
  default changes.
- What the bounds cover. A linear bound is about the system with the
  binary64 entries as given. Rounding before the call (decimal input,
  measured data) is outside it. The tail enclosure relies on the
  documented correct rounding of `exp` and `sqrt` in Python's `decimal`
  module, and says so in `assumptions_checked`; that property was not
  verified independently here.
- What they do not cover. The least-squares check is local and first
  order. It does not show that a point is the global minimum, and model
  error is outside it. More precision cannot remove a discretization
  error, a statistical error or a wrong model, and the record has no field
  that could suggest otherwise.
- Limits found while testing. `checked` mode starts from `lu_solve`, so a
  matrix that `lu_solve` calls singular to working precision is a
  `ValueError` there (the Hilbert matrix of order twelve, and diagonal
  matrices whose entries differ by hundreds of decades); `reference` mode
  solves those. A solution outside the double range is a `ValueError` in
  both exact modes. With a difference Jacobian, two identical columns can
  come out as numerically independent with a large condition number, so
  the rank test is reliable only with an analytic Jacobian or a clear
  rank gap.
- Cost, one run on a loaded machine, in milliseconds per call for
  matrices with integer entries of order 5, 10 and 20: `standard` 0.35,
  0.75, 2.4; `checked` 1.4, 6.3, 40; `reference` 0.48, 1.4, 7.8. For such
  entries the exact solve is cheaper than the checked one; its operands
  grow with the number of significant bits of the entries. The tail costs
  0.06 ms in `standard` mode and about 1.5 ms in the other two.
- Not done: no other function has a checked form; there is no
  process-wide precision switch; the record is not yet attached to
  existing result types.

## Verification

All references are independent of the code under test: exact rational
solves written in the test or the check script, and mpmath at 60 or 80
digits for the tail.

| Check | Result |
|---|---|
| `tests/test_assurance_numerical_evidence.py` | 49 passed, 308 subtests |
| Record: each listed contradiction | refused, one subtest each |
| Linear, 150 random systems of order 1 to 9, entries over 300 decades, both exact modes | status `bounded` in all 300; true error at most the bound in all; `reference` equals the correctly rounded exact solution |
| Linear, 80 systems with one row nearly equal to another | 54 `checked` and 76 `reference` results with a bound, none violated; 26 and 4 refusals |
| Hilbert matrices of order 6, 8, 10, 11, `checked` | bounds `1.2e-10`, `1.9e-15`, `1.2e-4`, `1.6e-9`, each above the true error |
| Hilbert matrix of order 10, `standard` | scaled residual `9.5e-18`, no claim made |
| Vandermonde matrices of order 12, 13; Pascal 14, 15 | `limit_reached`, no bound |
| Tail, 537 arguments (zero, signed zero, subnormal, the branch points, 38.4 to 1e308, 510 random), both modes | enclosure contains the 80-digit value in all 1074 calls; error bound at least the true error; widest enclosure one unit in the last place; `reference` values equal the correctly rounded value |
| Tail at `z = 5`, tolerance `1e-30` | `limit_reached` with a rigorous bound of `1.8e-25` |
| A kernel made wrong by `1e-9`, tolerance `1e-12` | `limit_reached`; the value is not replaced |
| The runaway fit of the Context | `limit_reached`; Jacobian rank 3 of 4, condition `6.8e16`, covariance flagged as not valid |
| The same model from a near start | `checked`; Gauss-Newton step `2.1e-15`, condition 335 |

## References

- [REF-HIGHAM-2002, Chapters 7 and 12] for forward error, backward error
  and iterative refinement; [REF-GOLUB-VANLOAN-2013, Sections 3.4 and 3.5]
  for the LU solve and its residual.
- [REF-NOCEDAL-WRIGHT-2006, Chapter 10] for the Gauss-Newton step and the
  first-order conditions of least squares.
- [REF-NIST-DLMF] for the series of the error function and the continued
  fraction of Mills' ratio.
- [REF-PYTHON-DECIMAL] and [REF-PYTHON-FRACTIONS] for the arithmetic the
  enclosures and exact residuals are computed in.
- ADR-0480 for the difference Jacobian with an error estimate.
