# ADR-0671: Numbers that are not finite

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0637 to ADR-0670, ADR-0453

## Context

A sensor that fails, a gap in a table or an overflow gives an infinite number or none (`nan`). After all methods of this step were finished, 267 calls were made
once with good numbers and then with one number replaced, 3,186 times in all. Most of them refused. About thirty functions did not, for example:

- `coherent_sets` returned sets for a table with a missing share. Its check was `if min(row) < 0 or abs(sum(row) - 1) > 1e-9: raise`. A comparison with `nan`
  is never true, so nothing was raised.
- `point_persistence` returned features of points without a position, and `SquaredPathLaw` a law with a missing eigenvalue.
- `StochasticField.mean_square(time=-1)` returned a negative variance.
- `CompressedOperator.evaluate` filled a short list of coefficients with zeros, and `restricted` accepted vectors that are not orthonormal.
- `growth_rate_bound` ignored the last column of a matrix that is not square. The bound of `exponential_action` rests on this number.
- The error of an integral equation was `max(abs(a - b) ...)`. `max` passes over `nan` unless it comes first, so a failed calculation could show a small error.
- `worst_case_output` did not end, and other calls ended with a `TypeError` that said nothing about the number.

## Decision

1. Functions of this step refuse a number that is not finite with a `ValueError` that names the argument. Values that a given function returns are checked
   too: a kernel, a right-hand side, a likelihood, the rates of a system.
2. Three helpers in `core._checks` do this in one way: `finite_entries` for nested lists, `interval_ends`, and `largest_error`, which returns infinity if a
   difference is no number. Dual numbers, fractions and intervals pass `finite_entries`, so that derivatives and proofs still work.
3. An infinite number is allowed where it has a meaning: a time span without end, a limit that does not exist, a level above all values.
4. Functions that only evaluate a formula at a point, such as `GroupElement.act`, pass the number on. The result is then visibly not a number.
5. `safe_region` and `arrival_times` evaluate the system at a few points first. Before, a system without values gave a true and useless answer: every
   cell undecided.

## Consequences

- `tests/test_wrong_numbers.py` holds a table of 117 calls and makes them 774 times with one wrong number. A new function belongs into this table.
- The check of a vector takes less than a microsecond. An exponential of a rotation takes about a tenth longer.
- A filter refuses a reading that is `nan`. Leave out what was not measured: the readings of a step are given by the names of the sensors.
- 40 functions of the two steps before (tensors, proofs, geometric integration, control, polynomials) were tried in the same way. Five were corrected:
  `smallest_value` did not end for a missing coefficient, `rotation_logarithm` accepted any matrix, and `rotation_exponential`, `integrate_gauss` and
  `integrate_on_group` passed missing numbers on.
- **Other packages were not examined.**
