# ADR-0356: The exact score of the Kalman innovation likelihood, checked against the stacked Gaussian, with dual-number derivative callables

- Status: Accepted (experimental API; two small corrections of refusal messages)
- Date: 2026-12-04

## Context

The log-likelihood of a linear Gaussian state-space model through the filter
innovations and its exact gradient already exist:
`inverse.filtering.StateSpaceObservationModel` (ADR-0250, ADR-0278) differentiates the
covariance recursion, the innovation covariance, the gain and the predicted
mean along a record, with missing readings, and returns `log_likelihood`,
`score` and the exact Fisher information ([EQ-MEAS-DES-090], [EQ-MEAS-DES-091],
[EQ-MEAS-DES-092]). Writing a second routine would duplicate it, so this change
does not. An audit of that module against the requirements of exact dynamic
readings found four gaps:

1. The score was checked against the dense stacked Gaussian only through the
   information; the score itself was checked by central differences and by
   simulation. No test used a dense route with exact derivatives, a step study
   with a Taylor slope, exact fraction arithmetic, or the design module as an
   oracle.
2. A derivative function that returned a matrix of the wrong shape ended in an
   internal `zip() argument 2 is shorter than argument 1` message, and a
   refused innovation matrix was reported as `matrix must be positive
   definite` without the step.
3. A model whose objects are written with arithmetic and `admath` had to give
   hand-written derivatives or accept central differences (step
   `step (1 + |theta_i|)`, error about 1e-11 on the example below).
4. The filter takes time-invariant `F`, `Q`, `H`, `R` and no control matrix in
   the parameter model; a step-dependent matrix is not possible without a new
   filter, and a control is not an argument of `log_likelihood` or `score`.

No source was read for this change. The filter likelihood is
[EQ-FILT-KF-004]; the derivative recursions are those of [EQ-MEAS-DES-090] to
[EQ-MEAS-DES-092]; the dual-number rule is the classical `eps^2 = 0` algebra,
[EQ-FILT-KF-006], cited from [REF-GRIEWANK-WALTHER-2008] as background and not
read. The specification this work package came from is a proposal and is not
cited as a source.

## Decision

1. **`inverse.filtering.dual_matrix_derivatives(function, n_parameters)` and
   `inverse.filtering.dual_vector_derivatives(function, n_parameters)`**, in the new
   experimental module `inverse.filtering.state_space_dual_derivatives`. Each returns a
   callable `theta -> derivatives` that the model accepts as its
   `*_derivatives` argument. The model function is called once per evaluation
   with the parameters replaced by `numerics.Dual` numbers that carry one unit
   seed per parameter; the tangent of every entry is its exact partial
   derivative. A plain float entry has derivative zero. Refused: a nested dual,
   a non-finite value or derivative, a ragged or empty matrix, an empty vector,
   a wrong-length `theta`, a non-integer or non-positive parameter count, a
   non-real entry (`TypeError`); a model function that calls `math.exp` and the
   like raises `numerics.AutodiffUnsupportedError`.
2. **Two corrections in `StateSpaceObservationModel`** (no change of any value):
   every derivative matrix or vector, supplied or differenced, must have the
   shape of its object, else `ValueError("<object> derivative <i> must have
   shape r by c")` (`"initial_mean derivative must have length n"` for the
   prior mean); and a refused innovation covariance in `log_likelihood`,
   `score` and `stats.information` names the one-based step,
   `"innovation covariance is not positive definite at step k"`. The same message
   covers an overflow that makes the log-density sum non-finite
   (`-inf + inf in fsum`). The step is found by running the filter on the
   prefixes of the record only after the full run has failed. The shapes are
   checked in `_tangent` against the model already evaluated at the parameter,
   so no model function is called more often than on commit dea6915b (10 calls
   of each function per `score` and per `information` with central
   differences in the counting test, measured on both commits). Both messages are regression-tested and the tests fail
   on the old code (message `zip() argument 2 ...` and `matrix must be positive
   definite`). A model validated by `LinearGaussianStateSpace` (positive
   definite `R`, semidefinite `Q` and `P_0`) has a positive definite
   innovation covariance in exact arithmetic, so the refusal is reached by
   overflow or rounding; the test uses a transition of `1e100` with two missing
   readings, so the predicted covariance is `1e200` at step 1, infinite at
   step 2, and step 3 is the first innovation matrix. A second test uses an
   overflow that gives `inf - inf` at step 1. Other failures of the filter
   (a wrong-length observation, a non-finite entry) keep their own messages.
3. **No new likelihood, score or information routine.** The expected Fisher
   information of the model is `StateSpaceObservationModel.information`
   (sensitivity recursions with exact second-moment propagation); it is
   compared here with `measurement.design.state_space_fisher_information` in the one case
   where the two models coincide (parameters are the initial state, flat
   prior, `P_0 = 0`, scalar reading, sample `t` of the design is the reading at
   step `t`). The design function is not re-implemented.
4. **Test oracles** (`tests/test_kalman_score.py`, 19 tests): the stacked
   Gaussian of the small series with every number an exact fraction and a
   value-and-derivative pair of fractions through the Gaussian elimination
   (`log det` and `r' Sigma^-1 r` get exact derivatives, no filter step);
   three models (one state and one reading; two states with readings missing at
   steps 2 and 4; three states, two readings, a missing step); closed forms for
   one reading and for the scalar random walk plus noise; central differences
   with steps 0.2, 0.1, 0.05, 0.025 and a Taylor slope; score moments over
   800 seeded records with a bound of four Monte Carlo standard errors fixed
   before the run; the design oracle; the refusals.
5. **Not covered.** Parameters that differ by time step (the filter model is
   time-invariant), a control input in the score, nonlinear filters, derivatives
   of smoothers, EM, Student-t and other non-Gaussian likelihoods, and
   derivatives through a second-order (Hessian) sweep. Also not covered: a
   reading with only some components missing (a step is either observed or
   `None`), a diffuse or infinite prior covariance, correlated process and
   measurement noise, and a singular `R` (it must be positive definite). The
   reused code forms `S^-1` with `inverse_spd` instead of solving against the
   factor; the review measured a relative score error of about 4e-9 at
   `cond(S)` near 1e8 (2e-13 at `R = 1e-4`), against about 1e-15 for a well
   conditioned `S`. No change was made here. The module
   `inverse.filtering.state_space_dual_derivatives` is new in a provisional package and
   must be registered as experimental in `uncertis.core.stability`
   (done at integration; the file is not touched by this change).
6. **No other behaviour changes.** Signatures, defaults, numerical output and
   seed streams of the existing routines are unchanged; the only edits outside
   new files are the corrections of item 2, the export in
   `inverse/filtering/__init__.py`, the regenerated API reference and the equation
   record [EQ-FILT-KF-006].

## Consequences

- A model written with arithmetic and `admath` gets exact derivatives of all
  six objects with one call of the model function per evaluation; on the
  example of the guide (three parameters, five steps, one missing reading) the
  dual score and the central-difference score differ by at most 3.0e-11 and the
  dual score and a central difference of the log-likelihood (step 1e-5) by at
  most 3.7e-11.
- A wrongly shaped derivative function now fails with a message that names the
  object and the parameter, instead of an internal `zip` error.
- The score of every dense-oracle case (A, B, C and D, a gap at steps 1 and 5)
  equals the exact stacked-Gaussian derivative within `1e-12 (1 + |value|)`,
  an absolute-plus-relative bound, with dual derivatives; the information
  equals the dense one within `1e-10 (1 + |value|)`, with parameters in `H` and
  `P_0` (case B); with central
  differences the bound asserted is 1e-6.

## Verification evidence

All commands from the repository root, with
`PYTHONPATH="src;tests"` and `TMP`/`TEMP` set as in the engineering brief.

- `python -m pytest tests/test_kalman_score.py -q -p no:cacheprovider`: 19
  passed, 19 subtests passed (Python 3.12.1, about 10 s). Under Python 3.11.15
  (`python.exe -m unittest test_kalman_score`): 19 tests, OK.
- The two refusal tests fail on the unmodified
  `state_space_observation_information.py` (stashed): `2 failed, 1 passed,
  12 deselected` for `-k RefusalTests`. The overflow and call-count tests fail on
  the first commit of this change (`2 failed` for `-k Overflow`).
- `python -m pytest tests/test_kalman_score.py
  tests/test_state_space_observation_information.py
  tests/test_state_space_information.py -q -p no:cacheprovider`: 48 passed, 19
  subtests passed (19 + 13 + 16).
- `python tools/generate_api_reference.py`, then `python -m pytest
  tests/test_api_reference.py tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py -q -p no:cacheprovider`: 16
  passed.
- `python -m ruff check` and `python -m ruff format --check` on the changed and
  new files: all checks passed, 3 files already formatted;
  `python -m mypy --strict` on the two source files: no issues found.
