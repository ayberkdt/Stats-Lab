# ADR-0673: Missing numbers in the older packages

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0671

## Context

ADR-0671 made the functions of one step refuse numbers that are infinite or missing (`nan`). It ended with the sentence "Other packages were not
examined." This step examined them.

The test suite already calls almost every public function with sensible arguments. A script recorded these calls and repeated each of them with one
number replaced by `nan`, and with given functions that return `nan` from the first or the third call on. Later it also set one numeric option that the
call leaves out. Infinite numbers were tried in the same way.

The first run recorded 16,009 calls of 5,961 functions, methods and classes in 814 of 936 test files. 352 names gave an ordinary answer for `nan` at
least once. The options that the tests leave out added 403 pairs of a function and an option in 278 functions. In most of them the call did not use the
option; in 34 the answer changed. Some of all these answers are right. The others had few causes:

- **A comparison lets it pass.** `normal_sequential_decide` said "continue" for ever after a missing reading. `score_function_monte_carlo` counted a
  limit state without a value as safe. `solve_hjb` left out a step whose rate was missing. `DenseCovariance` took an unsymmetric matrix when its
  tolerance was missing. `minimize_nelder_mead` did not end within the time limit.
- **A label that is missing is no label.** `nan` is different from itself, so every missing entry opened a group of its own. `gwet_ac1`,
  `three_level_fit` and `unbalanced_gauge_study` returned other variances and degrees of freedom without a word.
- **`random.Random` takes a float.** The seed of the caller was passed on at 88 places. With `seed=nan` they gave other numbers in every run, because the
  hash of `nan` depends on the object.
- **A distribution function answers 0 or 1.** `PBox.cdf_bounds(nan)` was `(1, 1)`, and `ConvexPolygon.contains(nan, 0)` was `False`, which a study of
  conformity counts as a rejected part.
- **The derivative of a constant is zero.** A function that fails and returns `nan` depends on no input. `gradient`, `hessian`, `jacobian` and the
  reverse forms returned zeros, the mark of a stationary point. This was the most dangerous case: the value itself is not returned by these functions.
- **A search does not end.** `abc_tolerance_study` tested its seeds with `seed in range(2**62)`. Python compares a number that is no integer with every
  element, and this loop inside of the interpreter cannot be interrupted.
- **A triangle is not read.** The upper half of a covariance could hold anything.
- **An option was not used**, because another option switched it off.

An infinite limit, time or level has a meaning, and most answers for it are right limits. Some 30 functions refuse it now. In the worst cases it made a
result look better than it is: an infinite lower bound of the smallest singular value gave an error bound of zero, an infinite tolerance ended a search at
its start as "converged", and infinite standard deviations, coefficients and sums of squares gave zeros.

## Decision

1. ADR-0671 holds in all packages. Four helpers join the three of that record in `core._checks`: `known_labels` for groups and categories, `known_number`
   for a number that may be infinite but not missing, and `integer_seed` and `seeded_generator` for seeds. `check_seed` in `core.random_streams` is for a
   call that may end before it draws a number. The random streams of integer seeds are unchanged.
2. A given function that returns `nan` is an error where its values decide something. The error names the function. Where a method has a documented
   answer to a failure, it stays: optimizers stop and say so, samplers count divergent steps, performance profiles count a failed solver.
3. The derivatives of a value that is infinite or missing are `nan`, in forward and in reverse mode, also if the value does not depend on the inputs.
4. An option is checked although it is not used in this call. The same call with another option would use it.
5. Infinite numbers stay allowed where the documentation gives them a meaning. They are refused as data, as an error bound and as a tolerance that ends a
   search.
6. The script is now `tools/missing_number_screen.py`. The cases that are right are listed with their reason in
   `docs/research/missing-number-screen-expected.txt`; with `--expect` the tool fails for a case that is not in the list. It is run by hand, like the
   screen of ADR-0502, because it needs about half an hour on two processors.

## Consequences

- Calls that passed a missing number in an option they did not use now fail.
- `tests/test_missing_numbers.py` makes 95 calls with one wrong number at a time. 83 of them gave an ordinary answer before. In the others only a status or
  one number of the result showed it, or the check was there and the test keeps it.
- The last run, on the code of this record, covered 951 test files and 6,702 names. Of 79,272 calls changed to `nan`, 73,071 were
  refused, 5,512 gave a result that shows it, 344 changed a status, a count of failures or gave a warning, and 345 gave an ordinary
  answer. These belong to 123 arguments, and each has a reason in the list.
- Infinite numbers were read through once by hand. They are not part of the list.
- The checks cost little: a list of 1,000 numbers takes 25 microseconds. Two comparisons were changed in place where a check would be made in a hot loop.
- Private copies of the shared checks were replaced by the shared ones where the code was the same.
- The method register quotes 15 of the changed conditions from the code; these quotes follow. Its review queue grew from 30 to 418 contracts, because a check
  at the start changes the fingerprint of a function. Nothing was marked as reviewed.
- **What was not examined.** The screen sees only calls that a test makes itself, with at most three kinds of arguments per function and file, and in every
  argument only the first, the last and one more number. One number is changed at a time, so an option that matters only together with another one can stay
  unnoticed. Calls that take longer than 0.4 seconds or hold more than 3,000 numbers are not repeated.
