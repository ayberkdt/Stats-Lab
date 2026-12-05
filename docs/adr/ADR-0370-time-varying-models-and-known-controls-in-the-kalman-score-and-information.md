# ADR-0370: Step-dependent matrices and known controls in the Kalman score, likelihood and information

- Status: Accepted (experimental API; no change to any existing result)
- Date: 2026-12-04

## Context

`inverse.filtering.StateSpaceObservationModel` (ADR-0250, ADR-0278, ADR-0356) gives
the log-likelihood through the filter innovations, its exact gradient and the
exact expected Fisher information of parameters in the transition, both
covariances, the observation matrix and the prior ([EQ-MEAS-DES-090],
[EQ-MEAS-DES-091], [EQ-MEAS-DES-092]). ADR-0356 listed two things it did not
cover: matrices that differ by time step, and a control input in the score.
`inverse.filtering.kalman_filter` already takes `controls=` and
`inverse.filtering.LinearGaussianStateSpace` already has a `control_matrix`, but the
parameter models could neither carry a control matrix that depends on `theta`
nor pass controls to `log_likelihood`, `score` or `stats.information`, and the model
objects were the same at every step.

Audit of what exists, read in this change:

- `inverse/filtering/state_space_observation_information.py`: the model, with
  `log_likelihood`, `score`, `stats.information`, `derivatives`, `at` and `simulate`;
  the six objects are constants or functions of `theta`, each with optional
  exact derivatives (central differences otherwise). This is the module that
  was extended; no second implementation was written.
- `inverse/filtering/state_space_information.py` (`StateSpaceParameterModel`) is the
  special case with constant `H`, `m_0` and `P_0`. It is not changed: the
  observation model reproduces it (EQ-MEAS-DES-091) and now generalises it.
- `inverse/filtering/state_space_dual_derivatives.py` builds exact derivative callables
  from dual numbers; they are used as they are for a step-dependent object
  (one callable per step) and need no change.
- `inverse/filtering/kalman.py`: `kalman_filter(model, observations, controls=...)`,
  `kalman_predict(model, state, control)` and `kalman_update`; the stepwise
  filter below is built from the last two, so the arithmetic of a step is
  that of `kalman_filter`.
- `inverse/filtering/state_space.py`: `LinearGaussianStateSpace` (controls through
  `control_effect`), `simulate(..., controls=...)` and `_control_plan`, which
  refuses a control sequence of the wrong length.

No source was read for this change. The filter likelihood is [EQ-FILT-KF-004];
the extension is the product rule applied to the recursions of
[EQ-MEAS-DES-090] and [EQ-MEAS-DES-091], derived here. The specification this
work package came from is a proposal and is not cited as a source.

## Decision

1. **`PerStep`**, a small frozen dataclass exported from `uncertis.inverse.filtering`,
   makes one object depend on the step. It holds either `items`, one entry per
   step (a constant matrix or a function of `theta`), or `function`, a
   function of `(theta, k)` with `k = 1, ..., T`. It may replace `transition`,
   `process_covariance`, `observation_covariance`, `observation_matrix` and the
   new `control_matrix`. The model of step `k` is `x_k = F_k x_{k-1} + B_k u_k
   + w_k`, `y_k = H_k x_k + v_k`, with the prior `m_0`, `P_0` of `x_0` as
   before. The choice of a wrapper over a bare sequence is deliberate: a
   constant matrix is itself a sequence of rows, so a bare sequence of
   matrices could not be told from a matrix without guessing nesting depth.
2. **Exact derivatives of a step-dependent object** are a `PerStep` of the same
   form (a function of `theta` returning the `p` matrices for each step, or
   `None` for a step that is to be differenced; a function of `(theta, k)`).
   Without them a step entry that is a function is differentiated by central
   differences and a constant entry has derivative zero. An exact-derivative
   argument that is a `PerStep` while its object is not, or the reverse, is
   refused at construction.
3. **Controls.** New constructor arguments `control_matrix` (constant,
   function of `theta`, or `PerStep`) and `control_matrix_derivatives`,
   appended after `step` so that every positional call keeps its meaning. New
   keyword-only argument `controls` of `log_likelihood`, `score`, `stats.information`
   and `simulate`, in the form of `kalman_filter(..., controls=...)` (one
   vector or `None` per step). `ModelDerivatives` gets a seventh field
   `control_matrix`, default `()`. `at(theta, step=None)` and
   `derivatives(theta, step=None)` return the model and derivatives of one
   step, and a model that depends on the step refuses a call without `step`
   (`is_time_varying` tells which models do).
4. **The recursion.** The covariance recursion, the gain and the derivative
   of the innovation covariance of [EQ-MEAS-DES-090] are unchanged in form;
   the step-`k` matrices are used at step `k`. The control enters only the
   means, as `m^-_k = F_k m_{k-1} + B_k u_k`, so `dP`, `dS` and `dK` do not
   change, and the derivative of the predicted mean gains one term,
   `g_{i,k} = dF_{i,k} m_{k-1} + F_k dm_{i,k-1} + dB_{i,k} u_k`; the score
   formula is then that of EQ-MEAS-DES-092. For the information the second
   moment of `(x, m, g_1, ..., g_p)` receives the deterministic shifts
   `(B_k u_k, B_k u_k, dB_{1,k} u_k, ..., dB_{p,k} u_k)` at the prediction of
   step `k`. A shift is an affine map, so the vector is extended by the
   constant `1`: with `M` the second moment of `(z, 1)` and `Phi = [[Phi_k,
   c_k], [0, 1]]`, the step is `M -> Phi M Phi' + N` and the update is the
   previous one with an identity block on the constant. The extension is
   present only when some control is not `None`; otherwise the code runs on
   the vectors of the base. The information with a control is the
   information of `theta` for a record generated with that control, and it is
   [EQ-MEAS-DES-141], derived here.
5. **Same results for the same model.** A model with no `PerStep` object and
   a call without controls takes `kalman_filter` and the same sequence of
   operations as before, so its log-likelihood, score, information, `at`,
   `derivatives` and `simulate` are those of the base bit for bit
   (compared with a frozen copy of the base module, below). The counts of
   model-function calls are also those of the base (10 per object for `score`
   and for `stats.information`, 1 for `log_likelihood`, with central differences,
   `tests/test_kalman_score.py::test_call_counts_equal_the_base`); this
   keeps the base's habit of evaluating the model a second time in `score` and
   `information`, which a later change may remove together with its test.
6. **Stepwise filter.** A model that depends on the step is run by a loop of
   `kalman_predict` and `kalman_update` with the model of each step, with the
   same record of results as `kalman_filter`. A `PerStep` of equal entries
   gives exactly the plain results (tested bit for bit).
7. **Refusals.** A `PerStep` sequence whose length is not the number of
   readings (`steps` for `stats.information` and `simulate`) is refused with the
   object name and both counts (`transition has 4 entries for 3 steps`), as
   is an exact-derivative sequence. A step-dependent matrix of the wrong shape
   is refused with the step (`transition must have shape 2 by 2 (step 3)`), a
   wrong-shaped derivative or control derivative with the step as well, and an
   innovation covariance that is not positive definite or whose log-density
   overflows is named at its step, as in the base (`... at step 3`). Controls
   of the wrong count, of the wrong length, or given to a model without a
   control matrix are refused with the filter's message, and with the suffix
   `(step k)` when the model depends on the step (`model has no control_matrix
   (step 1)`). A `PerStep` for `initial_mean`, `initial_covariance` or their
   derivatives is refused at construction (`initial_covariance cannot be a
   PerStep: the prior m_0, P_0 does not depend on the step`). A `step`
   argument of `at` or `derivatives` that is not an integer at least 1 is
   refused for every model, also one that does not depend on the step; a
   function-form `PerStep` has no length and accepts any such step.
   `controls` is read once at entry (`tuple(controls)`), so an iterator works
   as it does for `kalman_filter`.
8. **Not covered.** Nonlinear filters and the derivatives of smoothers; a prior
   that depends on the step; an observation dimension that changes with the
   step (`H_k` must have the row count of `H_1`); readings with only some
   components missing; random or unknown controls (the control is known and
   fixed, so it adds no variance). `simulate` of a step-dependent model uses the same
   child streams and the order of draws of `inverse.filtering.simulate`, and equals it
   for equal entries (tested), but is not otherwise validated beyond the score
   moments.
9. **Frozen copy of the base module.** `tests/frozen_state_space_observation_base.py`
   is the module of `fc630761` with absolute imports and one added docstring
   paragraph. It is a second implementation kept only as a comparator: the
   bit-identity test runs the same grid through it and through the current
   module in one process, which, unlike stored digests, is immune to a
   difference in the C library (`log` enters the log-likelihood). It guards
   against drift inside this one module and nothing else, and it imports
   private helpers of `state_space_information`, so renaming one of them
   breaks the fixture as well. It may be deleted at the first intended change
   of this module's results, or when the grid is replaced by stored
   `float.hex` literals of `score` and `stats.information` (portable, since they use
   only correctly rounded arithmetic and `math.fsum`; not verified here for
   every helper) with a few-ulp tolerance on the log-likelihood.

## Consequences

- A sensor whose gain, noise or dynamics change with time, and a model with a
  known input such as a commanded manoeuvre, have an exact likelihood, score
  and expected information from the same code as before, without forming the
  stacked covariance.
- The information of a parameter that appears only in the control matrix is
  exactly zero without a control and positive with one (tested).
- An existing call is unchanged in value, shape of the result, refusal text and
  call counts. The dataclasses gain fields with defaults (`ModelDerivatives`
  from 6 to 7 fields, `StateSpaceObservationModel` from 14 to 16), so their
  `repr`, `fields` and `astuple` change; no test or digest depends on them.
  `at` and `derivatives` now refuse an invalid `step` even for a model that
  does not depend on the step (before they had no such argument). The new names are `PerStep`, `StateSpaceObservationModel.
  is_time_varying`, the constructor arguments `control_matrix` and
  `control_matrix_derivatives`, the keyword `controls`, the argument `step`
  of `at` and `derivatives`, and the field `ModelDerivatives.control_matrix`;
  the API reference and the signature snapshot are regenerated.
- No defect of existing code was found. A cost: the model of every step is
  built as a `LinearGaussianStateSpace`, which validates and factors `Q`, `R`
  and `P_0`, `O(T n^3)` per build. For a step-dependent model `score` and
  `information` build the models and the derivatives twice, as the
  time-invariant path does to keep the base's call counts, so each
  step-dependent function is called twice per step per call, and with central
  differences `2 (1 + 2p)` times per step (`p` parameters); `log_likelihood`
  once. Measured on a scalar model with one parameter, five steps: 30 calls of
  `F_k` for `score`, 30 for `stats.information`, 5 for `log_likelihood`. The
  step-dependent path has no base to match, so the repeat could be removed
  later.

## Verification evidence

Commands run at the repository root (base `fc630761`) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_state_space_stepwise_information.py -q
  -p no:cacheprovider`: 32 passed (16.3 s). Python 3.11.15
  (`python.exe -m unittest test_state_space_stepwise_information`): 32 tests,
  OK (8.7 s). The review fixes added a two-column `B` on the path without
  `PerStep` (compared with the dense route: score 2.9e-16 and information
  2.7e-16 exact, 1.6e-11 and 2.6e-11 central), constant `F`, `Q`, `H` and `P_0`
  in the bit-identity grid, an iterator for `controls`, the refusal of a
  `PerStep` prior, `step` validation and a Cholesky check of the information.
- Dense exact oracle (no filter step, `Fraction` arithmetic, values and
  derivatives by the product rule, dyadic parameters and data), largest
  differences measured by a script over every pattern of the test:
  model A (two states, one reading, every object step dependent, four
  parameters, five steps, controls at four of them, six reading patterns):
  log-likelihood 4.4e-16 absolute, score 3.8e-16 and information 2.2e-16
  (scaled by the largest entry) with exact derivatives, score 3.2e-11 and
  information 3.8e-11 with central differences; model B (two readings per
  step, no controls): 3.1e-16 and 2.8e-16 exact, 1.3e-11 and 2.6e-11 central;
  the model linear in `theta` (exact rational score and information): 1.7e-16
  and 1.7e-16 exact. The test tolerances are 1e-12 (exact) and 1e-9 (central).
- Bit identity with the base, `tests/frozen_state_space_observation_base.py`
  (the module of `fc630761` with absolute imports): 60 cases (scalar model with
  six parameters, central and exact; two-state model; a model with constant
  `F`, `Q`, `H` and `P_0`; three parameter points;
  five reading patterns) agree in `score`, `stats.information`, `log_likelihood` by
  `float.hex`, as do `at`, `derivatives` and `simulate` for the same points, and
  five refusals have the same text. Timing of `score` plus `information` on the
  two-state model, on one machine (best of several runs, interleaved):
  no measurable difference, within 5 % (about 8.5 ms against 8.2 ms in a
  review run; the figure depends on the machine).
- Mutation checks of the oracle (each fails `DenseExactTests`): dropping the
  `dB u` term of the score, dropping the `dB u` shift of the information,
  using the transition of step 1 in the covariance recursion, using the
  observation matrix of step 1 in the score, using `R_1` in the information,
  and dropping `B u` from the state shift in the information; all six were
  caught.
- `python -m pytest tests/test_state_space_stepwise_information.py
  tests/test_kalman_score.py tests/test_state_space_observation_information.py
  tests/test_state_space_information.py -q -p no:cacheprovider`: 80 passed,
  19 subtests passed. The same three existing files under Python 3.11.15: 48
  tests, OK.
- `python tools/generate_api_reference.py` and `python
  tools/generate_api_signatures.py` regenerated `docs/api-reference.md` and
  `docs/api-signatures.json`. `python -m pytest tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py
  tests/test_release_evidence.py -q -p no:cacheprovider`: 81 passed, 89 subtests passed;
  `python -m unittest test_oracle_registry`: 29 tests, OK (first version of
  this change).
- `python -m ruff check` and `python -m ruff format --check` on the module, the
  package `__init__`, the new test and the frozen copy: clean; `python -m mypy
  --strict` on the module and `__init__`: no issues.
- The Linux (Docker) check of the repository checklist was not run for this
  change: no value is hashed and no test compares a library-dependent float
  exactly across machines (the bit-identity test compares two modules on one
  machine).
