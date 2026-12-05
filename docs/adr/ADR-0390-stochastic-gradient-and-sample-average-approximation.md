# ADR-0390: Stochastic gradient descent, scenario batches and sample-average approximation

- Status: Accepted (two new modules, experimental; no existing function changes)
- Date: 2026-12-04

## Context

`numerics.optimize.adam_minimize` (ADR-0096 family, `numerics/optimize/stochastic/adam.py`)
is the only stochastic first-order method. It has no plain SGD step, no
projection, no step schedule other than a constant rate, and an average of the
tail iterates only as an option of Adam. A search of the base commit for
`sgd`, `stochastic_gradient`, `svrg`, `saga`, `sample average` and `saa` over
`src`, `tests` and `docs/api-reference.md` found no SGD and no
sample-average-approximation (SAA) module; the only hit of the last kind is
`engineering.reliability.solve_chance_constrained`, a sample-average chance-constrained
program (ADR-0142), which is a different problem. The projection
`numerics.optimize.project_box` exists but no stochastic loop uses it.

The pieces for reproducible scenario batches exist: `core.RandomStream`
(SplitMix64 path derivation), `core.block_ranges`, `block_stream` and
`run_blocks` (ADR-0350, ADR-0359, ADR-0374; blocks cut by sample count and
block size only, results in block order, optional checkpoint). They are not
documented as a contract for scenarios, which need an identifier, a seed and a
declared treatment of a failed sample. The deterministic solvers
(`minimize_bfgs`, `minimize_nelder_mead`) exist and are reused unchanged.

## Decision

Two new modules, `numerics/optimize/stochastic/sgd.py` and `numerics/optimize/stochastic/sample_average.py`, both
registered experimental in `MODULE_STABILITY` and exported from
`uncertis.numerics.optimize`. `stochastic.py`, `quasi_newton.py`, `proximal.py` and
the executor are not edited.

### SGD (`sgd.py`)

`sgd_minimize(objective, x0, *, iterations, step_size, momentum, bounds,
projection, tail_fraction, on_nonfinite, seed)` with the calling convention of
`adam_minimize` (`objective(x, stream) -> (loss, gradient)`; step `k` uses the
child stream `("sgd", k)`). The update is [EQ-OPT-SGD-001] (this module's
form): `v = mu d - alpha_k g`, `x_new = P(x + v)`, `d = x_new - x`. With
`mu = 0` it is `x_{k+1} = P(x_k - alpha_k g_k)`. The velocity is the realized
displacement, so a bound removes the part of the motion it blocks; this is a
choice of the code and no convergence statement is made for it.

- `PowerDecayStep(scale, offset, power)` gives `alpha_k = scale / (k + offset)^power`.
  For `power` in `(1/2, 1]` the steps satisfy `sum alpha_k = infinity` and
  `sum alpha_k^2 < infinity` (derived here: compare with the `p`-series, which
  diverges for `p <= 1` and converges for `p > 1`; apply it with `p = power`
  and `p = 2 power`). These are the Robbins-Monro conditions (classical, not
  read); they are typical hypotheses of convergence theorems, not sufficient
  alone, and the module claims no convergence for a given problem.
- Projection: `bounds=(lower, upper)` uses `project_box`; `projection=` takes a
  callback for any set with a Euclidean projection. The two are exclusive and
  the start must be feasible (the projection must leave it unchanged).
- Averaging: `tail_fraction` in `[0, 1]` averages the last
  `max(1, round(tail_fraction * iterations))` iterates after their updates
  (1 averages all). The reported `x` is the average; `final_iterate` is kept.
  Polyak-Ruppert averaging is cited from [REF-POLYAK-JUDITSKY-1992] as for
  Adam; its asymptotic efficiency is not claimed here.
- Result `SGDResult`: `x`, `final_iterate`, `averaged_iterate`, `losses`,
  `iterations`, `gradient_evaluations`, `averaged_over`, `projected_steps`,
  `nonfinite_steps`, `status`, `stop_reason`, `converged`. `converged` is
  always `False`: a stochastic run has no residual that certifies a minimum,
  and an unknown state never maps to success. `status` is `"max_iterations"`
  or `"nonfinite"` (from the list of solve statuses of the solver results).
- Non-finite loss or gradient: `on_nonfinite="raise"` (default, as Adam) or
  `"stop"` (status `"nonfinite"`, the failing call counted, the iterate before
  it kept).
- `box_gradient_mapping(x, g, lower, upper, step=t)` returns
  `G_t(x) = (x - P(x - t g)) / t` [EQ-OPT-SGD-002]. It is zero exactly at the
  stationary points of the box problem (derived here per coordinate: at a lower
  bound `x - max(l, l - t g) = min(0, t g)` vanishes iff `g >= 0`, at an upper
  bound iff `g <= 0`, in the interior iff `g = 0`). It is the solve residual
  used for bounded SAA solves.

### Scenarios and SAA (`saa.py`)

- `Scenario(sample_id, seed, value, weight)` and `ScenarioSet` are frozen.
  `ScenarioSet` also records the root seed, partition, replicate, block size,
  rule name, units, fidelity, and the blocks computed and resumed by the call
  that drew it. `ScenarioSet.from_values` builds a batch from caller values
  (no seeds, `partition="user"`). `digest()` hashes the lineage, the
  identifiers, the seeds and the weights (integers and caller weights only),
  never the realizations, which are floating-point results of the sampler.
- `ScenarioProvider(sampler, root_seed, block_size, units, fidelity,
  config_digest).draw(n, partition, replicate, executor, workers, checkpoint)`.
  Scenario `i` of block `b` in partition `q`, replicate `r` draws from
  `block_stream(derive_seed(root, "scenarios", q, r), b).child("scenario", i)`
  [EQ-OPT-SAA-002]. The partitions are `numerics.optimize`, `tuning` and `holdout`;
  they use unrelated seeds (distinct with overwhelming probability: each seed
  is the end of a 64-bit hash chain, not distinct by construction), so scenarios
  used to fit, to tune and to validate do not coincide in practice. Blocks come from `block_ranges` and run through
  `run_blocks`, so ids, seeds, values and the digest do not depend on the
  executor or on the worker count; a checkpoint resumes a partly finished
  draw (values are finite JSON; sequences come back as tuples both fresh and
  resumed). A sampler that raises stops the draw with the executor's
  `BlockExecutionError`; a failed draw is never dropped.
- `SampleAverageObjective(scenarios, loss, gradient, failure, penalty)` is
  `F_N(x) = sum w_i f(x, xi_i) / sum w_i` with `math.fsum` sums
  [EQ-OPT-SAA-001], with counters (loss and gradient callback calls, scenario
  visits, failed visits per sample id, failure rate). A scenario fails if the
  callback raises `ValueError` or `ArithmeticError` or returns a non-finite
  loss or gradient. Policies: `"refuse"` (default; `SampleFailureError` with
  the identifier; it derives from `RuntimeError` on purpose, because the BFGS
  line search catches `ValueError` and `ArithmeticError` and would otherwise
  swallow the refusal), `"penalty"` (the loss of a failed scenario is a declared
  finite constant and its gradient is zero, derived here: the constant function
  has zero gradient) and `"exclude"` (the scenario leaves the average; the
  rate is reported because excluding can bias the average when failure depends
  on the decision or the noise). If no scenario is usable the objective raises
  under every policy. Under `"penalty"` and `"exclude"` with a gradient callback,
  `value()`, `gradient()` and `value_and_gradient()` all evaluate both the loss
  and the gradient of every scenario, so they average the same scenarios at a
  point (a loss that fails while its gradient is finite would otherwise be kept
  by one and dropped by the other, and BFGS would be handed an inconsistent
  pair). A gradient of the wrong length is a defect of the callback and raises
  `TypeError`, uncounted; it is not a `ValueError`, which the BFGS line search
  treats as a failed trial point and would hide. `gradient()` without a callback
  raises; there is no hidden finite-difference fallback.
- `solve_saa(loss, scenarios, x0, gradient=..., solver="bfgs" | "nelder_mead",
  bounds=..., failure=..., penalty=..., solver_options=...)` runs the existing
  `minimize_bfgs` (with the gradient callback when given, otherwise BFGS's own
  central differences, chosen by omitting the callback) or
  `minimize_nelder_mead`, and returns `SAAResult`: minimizer, `F_N` at it,
  `stationarity` (gradient norm, or the norm of the box gradient mapping with
  bounds; `nan` without a gradient), the solver result and flag, a `status`
  (`converged`, `max_iterations` or `stagnation`), the batch digest and all
  counts. It is a conditional answer for one fixed batch.
- `replicated_saa(loss, provider, x0, n_scenarios, n_replicates, n_holdout,
  ...)` solves `n_replicates` independent batches (`numerics.optimize`, replicate
  `r`) and evaluates every decision on one `holdout` batch. The report
  (`SAAValidationReport`) holds the optimal values, `L`, the mean of the
  optimal values, and its standard error; the holdout mean and standard error
  of every decision; `gap_r = U_r - L` with `se = sqrt(se(U_r)^2 + se(L)^2)`;
  the mean, per-coordinate standard deviation and largest distance to the mean
  of the decisions; and, kept apart from them, the solve residuals
  (`max_stationarity`, `n_unconverged`, `gap_reliable`), the counts and the
  failure rate, plus the assumptions as text. Derived here [EQ-OPT-SAA-003]:
  for every feasible `x`, `F(x) = E F_N(x) >= E min_x' F_N(x')`, so
  `min F >= E v` with `v = min F_N` and the replicate mean `L` estimates a
  quantity below the optimum, and `U_r - L` estimates a quantity at least the
  gap of `x_r`. This needs global solves (a solve that stops with a residual
  leaves an upward bias in `L`, and a local solver on a nonconvex problem gives
  no bound) and `E F_N = F`, which fails after failures under `"penalty"` or
  `"exclude"`: `F_N` then estimates a modified objective, and the "conservative"
  reading of the gap does not apply (an `exclude` run with `xi > 2` failing had
  a mean gap estimate far below the true gap). `gap_reliable` is therefore
  `False` when any solve did not converge or any scenario failed (necessary,
  not sufficient). The standard error ignores the
  dependence of `x_r` on its own optimal value inside `L`. The construction is
  the classical Monte Carlo bounding of stochastic programs (classical, not
  read), so no published guarantee is claimed.
- Adapters for SGD: `finite_sum_objective(objective, batch_size)` draws
  positions uniformly with replacement from the child `("batch",)` of the step
  stream and returns the mean loss and gradient (unbiased for `F_N` and its
  gradient with equal weights); `streaming_objective(sampler, loss, gradient,
  batch_size)` draws fresh realizations from the children `("xi", j)`; the
  exchange of gradient and expectation is the caller's assumption.

Equation records EQ-OPT-SGD-001, EQ-OPT-SGD-002, EQ-OPT-SAA-001,
EQ-OPT-SAA-002 and EQ-OPT-SAA-003 are added after EQ-OPT-ADAM-002 in
`docs/equation-registry.md`. No bibliography key is added: nothing new was
read, and the classical results are labelled "classical, not read".

## Consequences

- Plain, momentum, projected and averaged SGD exist next to Adam, with one
  documented stream rule. For `alpha_k = 1/k` and `f = (x - xi)^2/2` the
  iterate after `n` steps is exactly the mean of the first `n` draws (an
  identity used as a test oracle).
- At an equal budget of gradient evaluations the averaged SGD was not worse
  than a BFGS solve of the fixed batch (see the evidence below); this is one
  problem and says nothing in general. The BFGS solve used about four
  gradient evaluations per scenario, so a fixed batch of `N` scenarios costs
  about `4 N` evaluations, not `N`. Counts of callbacks are in the results so
  a comparison at an equal model-call budget can be made by the caller.
- `ScenarioProvider` costs one `random.Random` construction per scenario
  (a Mersenne Twister state); 10^4 scenarios take about 1 s and 10^5 about
  12 s on the development machine, which is why the 10^5 test is in the slow
  tier. The batch is held in memory (O(n)); nothing of size n x n is built.
- `replicated_saa` shares one holdout batch among all decisions. The
  standard errors treat the holdout losses as independent and the replicates
  as independent; the dependence between a decision and its own optimal value
  is ignored.
- Not covered: variance-reduced finite-sum methods (SVRG, SAGA), multifidelity
  gradients, CVaR and mean-variance objectives (a separate package), a
  confidence interval (no normality or coverage claim is made for the gap), the
  preregistered calibration study (at least 200
  development replicates and a frozen validation design, equal-budget
  comparisons across Adam, SGD and SAA), a stopping rule from a validation
  gradient or a bounded confidence sequence (the module only spends its
  budget), a stale-cache invalidation (this module caches nothing), and
  threads or processes inside `solve_saa` (only the drawing uses the
  executor). The process executor is tested with two workers only.

## Verification evidence

Commands run at the repository root (base 63c6e0a5), with
`PYTHONPATH="src;tests"`.

- `python -m unittest test_sgd_saa`: 51 tests run, OK, 1 skipped (the 10^5 tier)
  under Python 3.12.1 (about 12 s); under Python 3.11.15 (uv interpreter) 52
  tests, OK, 1 skipped (about 17 s). `python -m pytest tests/test_sgd_saa.py`:
  51 passed, 1 skipped. With `UNCERTIS_SLOW=1`,
  `python -m unittest test_sgd_saa.SlowLargeBatchTests` (10^5 scenarios): OK in
  12.0 s.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py tests/test_math_reference.py
  tests/test_oracle_registry.py -q -p no:cacheprovider`: 83 passed, 7745
  subtests passed (518.8 s), after `tools/generate_api_reference.py`,
  `tools/generate_api_signatures.py` and `tools/generate_math_reference.py`
  (only `docs/math-reference/numerics.optimize.md` and `index.md` changed in content).
- `python -m ruff check` and `python -m ruff format --check` on the two modules
  and the test file: all checks passed, 3 files formatted;
  `python -m mypy --strict` on the two modules: no issues.
- Fixtures (each test names its fixture in the docstring):
  - MI-47: the exact population objective `((x+1)^2 + (x-3)^2)/4` against
    `Fraction` values (F(1) = 2, gradient `x - 1`); the SAA optimum against the
    exact sample mean of seeded batches of 10 and 101 (with the gradient to
    1e-8, with BFGS's own differences to 1e-5, and `F_N` at the optimum against
    half the biased variance); SGD with `alpha_k = 1/k`, whose iterate equals the
    exact mean of the first `n` draws, with the draws recomputed from an
    independent rewrite of the stream derivation, to 1e-12 for `n = 400`.
  - MI-48: projected SGD ends at exactly `x = 1` with a zero gradient mapping
    for both `xi = 2` and `xi = 4` (the same run without a projection ends above
    2); the signs of the gradient at the bounds decide stationarity; bounded SAA
    gives `x = 1` within 1e-6 and `F_N = 5/2`.
  - MI-50: the mean gradient of a linear regression (40 dyadic rows, 3
    coefficients) against `(A'A b - A'y)/N` in `Fraction` (1e-13) and against an
    independent central difference (1e-8); the BFGS solution against the exact
    normal equations (1e-7); a callback with the wrong sign is visible against
    the differences.
  - MI-51: noise scales 0.5 to 5 with failures when `|scale z| > 3`: the failure
    counts equal an independent count, are monotone in the scale, and the
    excluded mean equals the exact mean of the kept values; the refusal names the
    first failed identifier; the penalty case equals an exact fraction value and
    gradient; NaN and infinite results are counted as failures; every
    policy raises when nothing is usable; a refusal passes through BFGS; SGD
    raises or stops with `status="nonfinite"`.
  - MI-52: identifiers, seeds, values and digest equal for serial, thread 1, 2,
    4 and process 2; the sample-average value and gradient equal bit for bit for
    serial and thread 2, 4; every scenario seed equals an independent derivation;
    a checkpoint resumes blocks 0 and 1 after a crash in block 2 and equals an
    uninterrupted draw; partitions and replicates share no seed.
- Replicated SAA for `f = (x - xi)^2/2`, `xi ~ N(1, 4)`, 40 replicates of 40
  scenarios, holdout 2000: each replicate's decision equals the exact sample mean
  (1e-7) and its optimal value half the biased variance (1e-9), recomputed from
  the seeds with `Fraction`; the holdout means equal the exact values (2e-6);
  the lower-bound estimate is within five standard errors of the closed form
  `sigma^2 (N-1)/(2N) = 1.95` (derived here); the summary statistics equal
  independent recomputations to 1e-14; a one-iteration solver gives unconverged
  solves, a positive residual and `gap_reliable=False`.
- Equal gradient-evaluation budget (from a scratch script outside the repository; the
  same problem, 100 seeds, root mean square error of the reported `x` against
  the optimum 1): budget 200: averaged SGD 0.1649, Adam with `tail_fraction=0.5`
  0.1778, BFGS on a fixed batch of 50 scenarios (200 evaluations) 0.2735;
  budget 2000: 0.0511, 0.0567 and 0.0989 (batch of 500, 1500 evaluations). A
  fixed batch of the budget's size used 600 and 8000 evaluations and gave 0.1588
  and 0.0475. One problem, one tuning of each method, no claim in general.
- Negative controls (variants written for this check by a script outside the
  repository, not kept): SGD with the
  wrong sign (9 tests fail), without the projection (3), a gradient mapping with
  the wrong sign (2), the refusal policy silently excluding (4), the partition
  missing from the scenario seed (8), the gradient not divided by the total
  weight (7), the lower bound taken as the maximum of the optimal values (2), the
  penalty without a zero gradient (1).

Corrections after review (one further commit): the failure-consistency of
`value()` and `gradient()` above, the `TypeError` for a wrong-length gradient
(checked through `solve_saa`, where a length that changes away from the start
point used to end the solve quietly), `gap_reliable=False` after failures
(checked with `xi ~ N(1, 4)` failing above 2 under `"exclude"`), a note in
`SGDResult.averaged_iterate` that a non-finite stop before the averaging window
leaves it `None`, and a test that the mean of `F(x_r) - L` over 150 replicates
(`N = 10`) matches the derived `sigma^2 / N` within four standard errors. The
`REF-NOCEDAL-WRIGHT-2006` key is kept only where BFGS is called (`solve_saa`).
