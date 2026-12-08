# Numerical assurance: progress ledger

This ledger tracks a numerical assurance programme against the checkout. The
programme has five gates:
- freeze and reproduce;
- numerical core;
- dynamics and scientific consumers;
- assurance expansion;
- independent acceptance.

Its first wave triages twelve findings of an external evaluation round
(D01 to D12) and re-runs the library against certified references. The
programme is a proposal. Its claims about the library are hypotheses until
they are reproduced here.

Status values follow the other ledgers:
- `verified`: reproduced, fixed or confirmed, with a covering test that
  fails on the previous code and passes here.
- `partial`: part verified; the rest is listed as open.
- `proposed`: not started.
- `blocked`, `deferred`, `rejected`: as in the engineering ledger.

Case outcomes use the programme's terms, which are not interchangeable:
`PASS`, `FAIL`, `VALID_REFUSAL`, `UNSUPPORTED`, `INCONCLUSIVE`,
`INFRA_ERROR`, `NOT_RUN` and `SKIP`. A declared failure (the routine returns
`converged=False` or raises with a reason) is a `FAIL` of a solve
requirement. Only a silent wrong answer is a false success.

No item here is a certification claim.

## Baseline (gate A, step 1)

| Item | Value | Source |
|---|---|---|
| Commit | `42ff8b88` (equal to `origin/main` at the time) | `git rev-parse --short HEAD` |
| Platform | Windows 11, Python 3.12.1, NumPy 2.2.6 | `python -c "import sys, numpy; ..."` |
| Test modules | 653 | `git ls-tree --name-only HEAD tests/ \| grep -c '^tests/test_.*\.py$'` |
| Test functions | 16,084 | `git grep -E "^\s*def test_" HEAD -- 'tests/test_*.py'` |
| `subTest` uses | 887 | `git grep "subTest(" HEAD -- 'tests/test_*.py'` |
| Skip and xfail markers | 175 | `git grep -E "@unittest.skip\|skipIf\|skipUnless\|pytest.mark.skip\|pytest.mark.xfail\|self.skipTest" HEAD -- 'tests/*.py'` |
| Decision records | 442 | `git ls-tree --name-only HEAD docs/adr/` |
| Registered oracle fixtures | 25 (`docs/oracle-coverage.md`) | `docs/oracle-registry.json` |
| Equation entries | 3,406 | `grep -c "^### EQ-" docs/equation-registry.md` |

The raw counts measure volume, not evidence. Independent evidence is listed
separately in the coverage map below.

The frozen executable and scorer of the external round are held outside the
repository. Replayed against `42ff8b88`, they reproduce the round's outcome
on its 30 problems. The certified NIST StRD data files are public
(<https://www.itl.nist.gov/div898/strd/>). They are not stored in the
repository. The runs below used all 58 files: 27 nonlinear, 11 linear,
11 ANOVA and 9 univariate. Every file present in both places was
byte-identical to the round's copy.

## Finding ledger (gate A, step 2)

Severity is P0 to P3, as the programme proposes. Consumers are the public
routines that inherit the behaviour.

| ID | Finding | Severity | Reproduced at `42ff8b88` | Resolution and evidence | Status |
|---|---|---|---|---|---|
| D01 | `one_way_anova` returns 3.91 correct digits on SmLs09 without a warning | P0 | Yes, 3.91 / 4.26 digits for the two sums of squares. Exact rational arithmetic on the same binary64 inputs gives the same digits, so the loss is input rounding, not the algorithm. | `Decimal` and `Fraction` input is centred exactly: 14.5 to 15 digits on all 11 ANOVA sets. The float limit is documented, and `InputRoundingWarning` reports it at run time with a guaranteed digit count (ADR-0478 addendum). On the NIST sets it fires on SmLs07 to 09 (float) only. `tests/test_numerical_regressions_round3.py::AnovaExactCentringTests`. | `verified` |
| D02 | Nonlinear least squares fails from the first start of BoxBOD and Eckerle4 | P1 | Yes. BoxBOD and MGH17 crash with `OverflowError`; Eckerle4 hits the iteration limit. | Trust-region Levenberg-Marquardt. Eckerle4 is solved. BoxBOD start 1 is a declared plateau failure (the model is constant there). `LevenbergMarquardtTests`. | `verified` |
| D03 | Minima reported as not converged | P1 | Yes ("damping exceeded" at minima). | Convergence is decided by the trust-region tests. A stop is accepted only if the largest cosine between `r` and a Jacobian column is at most `10 sqrt(tol)` or within ten times the measured rounding noise of `r`. With `tol 1e-15` and 1000 trials the only declared failure among the 54 NIST solves is BoxBOD start 1, a plateau. Degenerate minima are declared failures with that reason (ADR-0478). | `verified` |
| D04 | `central_jacobian` with typical scale 1 is wrong for coefficients near `1e-7` | P1 | Yes. Without analytic Jacobians, Kirby2 "converged" from both starts with 2.6 digits and Hahn1 from the first start with none (silent failures). | A claimed convergence without `jacobian` is checked with a Richardson-extrapolated difference Jacobian; Kirby2 and Hahn1 are now declared failures by default. The new `least_squares(typical_scale=...)` keyword solves both starts of both problems. No automatic scale is chosen. `test_inaccurate_difference_jacobian_is_not_reported_as_a_minimum`. A difference Jacobian with a step chosen per entry and an error estimate is the opt-in `checked_central_jacobian` (ADR-0480); `least_squares` does not use it by default. | `verified` |
| D05 | Covariance loses digits through the normal equations | P1 | Yes on Bennett5: at the certified solution, standard errors have 7.4 digits, against 10.3 to 10.5 through QR. On the other problems the difference is below the effect of evaluating the residuals. A synthetic Jacobian of condition `5.7e11` had relative error `8e-4` before and `2.4e-10` after. | `gauss_newton_covariance` uses `R^-1 R^-T`. `GaussNewtonCovarianceTests`. | `verified` |
| D06 | Eccentricity of near-circular orbits loses digits to cancellation | P0 if open | No. Already fixed by ADR-0476; absolute error near `1e-16`. | Existing ADR-0476 tests. | `verified` |
| D07 | `directional_cubature_transform(line_points=1)` gives a wrong covariance | P1 | Yes. Identity map, `P = [[1, 0.5], [0.5, 2]]`, gradient `(1, 0)`: returned `[[0, 0], [0, 1.75]]`. | Refused with `ValueError`. Two points are exact for linear maps. `tests/test_measurement_directional_cubature.py`, `tests/test_aerospace_orbit_uncertainty.py`. | `verified` |
| D08 to D11 | External-validation findings on modelling studies | research | Not library defects by themselves | Held with the evaluation records outside the repository | `deferred` |
| D12 | Evaluation-infrastructure findings | process | Not library code | Held with the evaluation records | `deferred` |

## Core audit findings (wave B, ADR-0479)

Probes of the core routines at scales other than one. "Reproduced" means
re-run independently of the probe that reported it. Evidence files are the
`tests/test_assurance_*.py` modules named in ADR-0479; each fails on
`f5a3923d` and passes after the change.

| ID | Finding | Severity | Reproduced | Disposition | Status |
|---|---|---|---|---|---|
| C01 | `solve_convex_qp` returns `converged` at `x = 0` for `min x^2/2 + q x`, `x <= 1`, `q = -2e9` | P0 | Yes | Start band without the minimiser length; row-wise acceptance | `fixed` |
| C02 | Same solver, variables of mixed size: 26 of 400 seeded box problems (nine decades of `q`) converged to a wrong point, 145 of 400 at thirteen | P0 | Yes (found by the review of C01) | Row-wise acceptance; 3 and 12 remain, all inside the stated rounding floor | `fixed`, floor open |
| C03 | `solve_saddle_point_minres` converged with stationarity residual 2.39 behind a `1e12` constraint row | P1 | Yes | Block residuals gate `converged`; no equilibration | `declared` |
| C04 | `minimize_bfgs` and `minimize_nelder_mead` converge on `f(x) = x` | P1 | Yes | Relative-gradient gate; divergence bound | `fixed` |
| C05 | `cholesky_semidefinite` and `symmetrize` absolute floors; tiny indefinite covariance accepted | P1 | Yes | Relative floors | `fixed` |
| C06 | `log_beta(1e15, 1) = -32.0`, `log_beta(1e300, 1) = 0.0` | P1 | Yes | Stirling difference | `fixed` |
| C07 | `variance` with a rounded mean; `standard_deviation` 0 or overflow at extreme scale; `median` and `mean` overflow | P1 | Yes | Corrected two-pass sums, power-of-two scaling | `fixed` |
| C08 | `WeightedRunningMoments` depends on the weight scale | P1 | Yes | Power-of-two reference for the weight sums; the saved state by ADR-0494, item 5 | `fixed` |
| C09 | `log(exp(a) - exp(b))` in `non_gaussian_laws` raises or loses digits | P1 | Yes | Shared routine with `expm1` | `fixed` |
| C10 | SVD and pseudo-inverse below `1e-154` and above `1e154` | P2 | Yes | Power-of-two scaling | `fixed` |
| C11 | `tanh` derivative loses digits; `atan2` gradient fails at small radius | P2 | Yes | `sech^2` from `exp(-2|x|)`; `hypot` form | `fixed` |
| C12 | Implicit tangent certified at mixed scales with an unconverged small component | P2 | Yes | Componentwise gate with a rounding-level exception | `fixed` |
| C13 | Short right-hand side truncated by `solve_lower`; 2 x 3 argument factorised by `cholesky`, `symmetric_eigen` | P3 | Yes | Refused | `fixed` |
| C14 | `brent_root(tan, 1, 2)` reports a root at the pole | P2 | Yes | Not changed: callers pass step functions on purpose | `open` |
| C15 | `minres_qlp` status `converged` on an inconsistent system (least-squares solution) | P2 | Yes | Status vocabulary to be decided | `open` |
| C16 | BFGS absolute gradient tolerance: `1e-10 * quadratic` converges at the start | P2 | Yes | Needs a scale-free first-order test; behaviour change for callers. The same test in three more optimizers is item 8 of ADR-0494 | `open` |
| C17 | Nested forward `derivative` of the same variable returns 4.0 for 6.0 | P2 | Yes | Perturbation tagging; design work | `open` |
| C18 | `normal_cdf` relative error `1.2e-13` at `z = -30` | P2 | Yes | Argument formed with its rounding error (ADR-0494, item 1) | `fixed` |
| C19 | `RunningMoments` returns nan or inf at `1.7e308` and `1e160` | P2 | Yes | Central sums kept in a power-of-two unit (ADR-0494, item 4) | `fixed` |
| C20 | `logsumexp([inf, 0])` is nan, `logsumexp([-inf, nan])` is `-inf` | P3 | Yes | NaN policy to be stated | `open` |
| C21 | `is_admissible` absolute floor | P2 | Yes | Relative comparison (ADR-0494, item 2) | `fixed` |
| C22 | `dot_unchecked` documented as correctly rounded; returns 0.0 where the exact value is `2^-60` | P3 | Yes | Docstring states the exact sum of rounded products (ADR-0494, item 3) | `fixed` |
| C23 | Forward Hessian of `x**y` at `(1e-160, 1)` is `-inf`/nan (reverse is correct) | P3 | Yes | Wave C | `open` |
| C24 | BFGS with a `1e12` additive constant and an analytic gradient stops at gradient `1.28e-3` | P2 | No: converged at the minimum in the re-run | None | `UNREPRODUCED` |
| C25 | LSQR `condition_limit` stop reported as converged; L-BFGS and SQP false failures on rescaled objectives; interior-point error on `1e-8 f`; noise statistics of `fit_linear_model` on exactly consistent data | P1 to P2 | Yes | Re-run and recorded as items 6 to 9 of ADR-0494: the fit statistics `fixed`, the LSQR stop `declared`, the stopping tests of the optimizers `open` | see ADR-0494 |

### Follow-up (ADR-0492)

The stricter tests of ADR-0479 exposed three results that the old tests
let through. Each was reproduced before the change.

| ID | Finding | Severity | Reproduced | Disposition | Status |
|---|---|---|---|---|---|
| C26 | `solve_convex_qp` keeps the slack of a row that was only near the start: step wrong by up to `6e-10` on a bound `4e-10` away, reported as `stagnation` | P1 | Yes, against exact rational solutions | Only a slack at the row's own rounding starts in the working set | `fixed` |
| C27 | Regularized `fit_gaussian_process` reports `converged=False` on Linux at a point that is stationary to the rounding noise of the objective | P2 | Yes, in a Linux container | `minimize_bfgs(objective_noise=...)`, stated by the fit | `fixed` |
| C28 | A guide example quotes four decimals of a Bayesian optimization result that the budget resolves to three | P3 | Yes, Windows and Linux | Example shows the resolved digits | `fixed` |

## Second audit and science wave (ADR-0481 to ADR-0496)

The second pass probed the routines that consume the core: quadrature and
ODE steps, special functions and distributions, uncertainty propagation,
regression and tests, filtering, reliability, the study workflow and the
aerospace models. Every finding counted below was reproduced on the
previous code before any change and has a test that fails on it; the
"Tests" column is a re-run on the working tree, one file at a time. A
finding is identified by its record and its number in the record's
Context section.

| Record | Area | Findings (P0 / P1 / P2 / P3) | Tests (passed, subtests) | Status |
|---|---|---|---|---|
| ADR-0481 | Quadrature, Gauss rules, eigenvalues, spline, ODE steps | 12 (1 / 2 / 6 / 3) | `test_assurance_quadrature_support` 16, 92; `_gauss_rules` 10, 79; `_eigen_scale` 14, 135; `_smoothing_spline` 21, 109; `_ode_events` 14, 31; `_ode_adaptive` 23 | `fixed`; a peak or an event narrower than the sample spacing stays undetectable and is documented |
| ADR-0482 | Incomplete gamma and beta, discrete mass functions, log tails, quantile ends, F log-density | 10 (0 / 8 / 2 / 0) | `test_assurance_incomplete_gamma_beta` 13, 58; `_discrete_pmf` 23; `_log_tails` 24, 635; `_quantile_endpoints` 14, 69; `_f_density_ends` 5, 264 | `fixed`, two items `partial` (below) |
| ADR-0484 | GUM propagation, covariance validity, Sobol estimators | 6 (0 / 3 / 3 / 0) | `test_assurance_gum_scale` 14, 32; `_sobol_estimators` 9, 88 | `fixed` |
| ADR-0485 | Regression scale and offset, t tests, Student t and F tails | 8 (0 / 3 / 5 / 1) | `test_assurance_regression_scale` 11, 27; `_t_tests` 12, 66; `_sampling_tails` 7, 211 | `fixed`; fits outside response scales `1e-150` to `1e150` are refused |
| ADR-0486 | Kalman filter and smoother, particle filter, truncated SVD, conjugate updates | 8 (0 / 1 / 7 / 0) | `test_assurance_kalman_conditioning` 21; `_inverse_bayes` 12, 161 | `fixed` except the diffuse prior, which is `declared` (warning) |
| ADR-0487 | FORM saddle points, bivariate normal tails, sampling runs without a failure | 4 (0 / 2 / 2 / 0) | `test_assurance_reliability_checks` 17, 147 | `fixed` |
| ADR-0488 | Cache keys, seed folding, comparison caveats, strict records | 6 (0 / 0 / 4 / 2) | `test_assurance_workflow_integrity` 35 | `fixed` |
| ADR-0489 | Measurement utilities at extreme scale, calibration lines, conformity risks in the far tail, global consumer and producer risks | 14 (0 / 10 / 4 / 0) | `test_assurance_measurement_scale` 26, 87; `_calibration_scale` 25, 100; `_conformity_tails` 19, 336; `_global_risks` 25, 68 (with ADR-0496) | `fixed`; the two items left `partial` here (the general polyhedron and the ellipsoid with a much wider acceptance region) are repaired by ADR-0495, and the correlated block that had no independent reference by ADR-0496 |
| ADR-0490 | Collision probability scale, coast arc, nozzle and entry limits | 6 (0 / 1 / 2 / 3) | `test_assurance_aerospace_checks` 21, 219 | `fixed` or `declared` (warnings) |
| ADR-0491 | Nelder-Mead convergence in a valley without a minimiser | 1 (0 / 1 / 0 / 0) | `test_assurance_nelder_mead` 13, 2 | `fixed` |
| ADR-0494 | Normal tail, admissible maps, streaming moments at extreme scale, exactly consistent fits, stopping rules of five solvers (the core observations left open above) | 9 (0 / 2 / 6 / 1) | `test_assurance_core_remainder` 26, 44; `test_streaming_state` 38, 216 | six `fixed`; the LSQR condition-limit stop `declared`; two `open` without a failing test (below) |
| ADR-0495 | Specific and global risks of a general polyhedron in the tail, ellipsoid global risks with a much wider acceptance region, stated resolution of the planar nested rule | 6 (0 / 4 / 1 / 1) | `test_assurance_polyhedron_tails` 26, 81; `test_assurance_ellipsoid_wide_acceptance` 4, 8 | `fixed` for `k <= 3`; for `k >= 4` a small specific risk is an upper bound and the smaller of two global tail risks is bounded (`declared`); the planar rule's resolution is `declared` |
| ADR-0496 | Lot risks of a block of correlated items in the tail and between `1e-8` and `1e-4` of the minuend, stated error of the lot risks, rectangle probability beyond 7.5 standard deviations and with a wide interval before a tail coordinate | 8 (0 / 4 / 4 / 0) | `test_assurance_global_risks` 25, 68 (with ADR-0489); `test_assurance_box_tails` 11, 24 | `fixed`; a block of three or more items stays limited by the nodes per level where its difference is above the stated error (`declared`: error estimate, guide) |

Two further records add evidence, not repairs.

- **Stored references (ADR-0483).** `QUAD-REF-01` (52 integrals at 50
  digits) and `OPT-REF-01` (16 optimization problems) are registered
  fixtures whose generators import no library code. The parity tests
  include a negative control: every reference changed by `1e-5`
  (quadrature) or one per cent (optimization) must be rejected where the
  rule or the optimizer resolves the unchanged one.
  `tests/test_quadrature_reference_parity.py`: 6 passed;
  `tests/test_optimization_reference_parity.py`: 7 passed.
- **Evidence record (ADR-0493).** `NumericalEvidence` separates a proved
  bound from an estimate, an independent recomputation and no statement,
  and three checked computations use it (linear solve, least squares,
  normal upper tail). `tests/test_assurance_numerical_evidence.py`: 49
  passed, 308 subtests. The interface is provisional and attached to no
  existing result type.

A table relating the Lean theorems of the repository to the code and the
tests that use them is in
`docs/research/formal-verification/proof-to-code-matrix.md` (91 rows over
33 Lean files; 36 rows have no independent test, 27 of them because no
library function uses the statement).

## Guard branches of the numerical core (ADR-0497)

A branch coverage run of the whole suite left 874 of the 8,282 branches of
`numerics` and `core` unexecuted. Boundary tests were written for the
guards among them (`tests/test_assurance_cov_*.py`, 37 files: 698 passed
with 230 subtests on Windows; 687 passed and 11 skipped on Linux without
SciPy). Writing a test for a guard means stating what the routine must do
there, and in eleven places the routine did something else. Each was
reproduced on the previous code before any change. Ten have a test that
fails on that code; item 11 is recorded and left open.

| Record | Area | Findings (P0 / P1 / P2 / P3) | Tests (passed, subtests) | Status |
|---|---|---|---|---|
| ADR-0497 | Inner products and triangular solves at the edge of the double range, BFGS and Riemannian L-BFGS with quantities that are not representable, reasons given by the restoration, overflowing steps of the interior-point, SQP and quadratic-programming solvers, entries of callback results, preconditioned MINRES-QLP on a solved system | 11 (0 / 2 / 7 / 2) | `test_assurance_guard_overflow` 19, 717; `_guard_range_edge` 13, 407; `_guard_linalg` 28, 53; `_guard_constrained` 13, 50; `_guard_qp_overflow` 12, 50 | nine `fixed`; the matrix-free route `declared` (item 7); the acceptance of a zero difference gradient at the start `partial` (item 11, below) |

No value changes for input away from the edge of the range: `dot` and the
triangular solves return the same double wherever the first sum is finite,
and 1,129 existing tests that use them pass unchanged. One public name is
new, `numerics.linalg.kkt.SolutionOverflowError`, a subclass of
`ValueError`.

## Guard branches of the consumer packages (ADR-0498)

Boundary tests were also written for the guards of the packages that use
the numerical core (`tests/test_assurance_cov_*.py`, 56 more files, no
source change). In twenty places the routine did something other than
what its guard has to do. Each was reproduced on the previous code before
any change and has a test that fails on it; the ten test files below hold
111 tests with 375 subtests.

| Record | Area | Findings (P0 / P1 / P2 / P3) | Tests (passed, subtests) | Status |
|---|---|---|---|---|
| ADR-0498 | A diverged Newton iterate of the implicit propagation reported as converged, non-normal location posteriors on narrow priors and at extreme scales, truncation bound and Lanczos restart of the likelihood-informed subspace, stop reasons of three inverse solvers, simulator failures, padded sites of traced programs, refusals of the maximum-entropy fit, the subsonic Mach bracket, profile return levels, the posterior spread after a reading, held basal rates, Richardson factors, three figures | 20 (6 / 2 / 7 / 5) | `test_assurance_guard_engineering_risk` 13, 62; `_guard_implicit_propagation` 12, 49; `_guard_inverse` 27, 32; `_guard_latent_force_fixed` 6, 8; `_guard_maximum_entropy_refusals` 15, 31; `_guard_nonnormal_posterior` 12, 46; `_guard_nozzle_mach` 6, 106; `_guard_plots` 9, 10; `_guard_ppl_padding` 5, 18; `_guard_richardson` 6, 13 | twenty `fixed`; the restrictions that remain are listed under the open observations |

44 mutants of the repaired lines are registered in
`tools/mutation_check.py` and all are killed. Behaviour that changes for
existing callers: `implicit_propagation` can report `converged=False`
where it reported success; `lis_stop_reason` can be `rank_cap` where it
was `full_dimension` or `invariant_subspace`; a traced program returns a
finite density at points where it returned `-inf`; `draw_dataset` counts
a simulator `ValueError` as a failure. One field is new,
`ImplicitPropagation.diagnostic`.

## Line-by-line reading of the modules behind the guards (ADR-0499, ADR-0500)

The boundary tests of ADR-0497 and ADR-0498 kept finding the same faults:
a quantity squared before it is scaled, a tolerance with an absolute
floor, a least-squares problem solved in the monomial basis of the raw
values, a success flag for something the routine had not established.
Sixteen modules behind those guards were therefore read line by line.
Each finding was reproduced on the previous code before any change and
has a test that fails on it. The eight test files of ADR-0499 hold 162
tests with 4475 subtests, the seven of ADR-0500 217 tests with 1607
subtests.

| Record | Area | Findings (P0 / P1 / P2 / P3) | Tests (passed, subtests) | Status |
|---|---|---|---|---|
| ADR-0499 | Bayesian and Student-t Gaussian processes, proper orthogonal decomposition, sparse regression of dynamics, physics-informed networks, streaming accumulators, truncated laws, expert elicitation, discrete causal tables, jets, the Hamiltonian sampler | 40 (8 / 3 / 14 / 15) | `test_assurance_guard_gp_bayes` 31, 243; `_guard_reduced_order` 22, 111; `_guard_physics_informed` 12, 18; `_guard_streaming` 27, 3631; `_guard_truncated` 18, 279; `_guard_elicitation` 27, 133; `_guard_causal_discrete` 13, 30; `_guard_jet_hamiltonian` 12, 30 | thirty-eight `fixed`, two `declared` (outputs outside the working range of the standardisation; a correlation whose co-moments overflow) |
| ADR-0500 | Foundation figures, calibration models, two-level and optimal designs, quadratic gain calibration, instrument models, the local approximation sampler | 37 (9 / 1 / 16 / 11) | `test_assurance_guard_foundation_plots` 43, 57; `_guard_calibration_models` 43, 153; `_guard_design_optimal` 27, 157; `_guard_design_two_level` 26, 57; `_guard_calibration_quadratic` 23, 159; `_guard_instruments` 43, 987; `_guard_local_approximation` 12, 37 | thirty-six `fixed`, one `declared` (effects of rows with entries other than -1 and +1) |

83 mutants of the repaired lines of ADR-0499 and
109 of ADR-0500 are registered in `tools/mutation_check.py`
and all are killed. New fields: `QuadraticGainInverse.reason`,
`GuentherPossoloMonteCarlo.unconverged_refits`;
`FractionalFactorial.resolution` can be `None`. Calls that returned a
number and are now refused, and the reverse, are listed in the
consequences of the two records.

## A mechanical screen for the unit and the origin of data (ADR-0501, ADR-0502)

The records before this one found their defects by reading, which does
not say which routines were not read. `tools/metamorphic_screen.py` calls
every public function whose arguments it can supply, with the data
multiplied by powers of two from `2^-997` to `2^997` and moved by powers
of two up to `2^40`, and compares each number of the result with the one
that the change requires. The changed data are exact doubles, so a
deviation is the routine's own. On the code before ADR-0501 the screen
called 357 functions and reported 80. A report is a lead: each was
reproduced, with a value derived independently, before it was recorded.
Forty-four defects were repaired, each with a test that fails on the
previous code; two more are recorded and open, one of them of the
second rank. The 46 test files hold 498 tests with 6152
subtests.

| Record | Area | Findings (P0 / P1 / P2 / P3) | Tests (passed, subtests) | Status |
|---|---|---|---|---|
| ADR-0501 | Distributions with a scale, quantile types, weighted and shape moments, dependence measures, bandwidths and kernel densities, robust means, diagnostics of Markov chains, the Laplace approximation, Gaussian-process surrogates, sparse distillation, the Bayesian straight line, the matrix gain fit, polygon area, the AR(1) baseline, agreement statistics, confidence sequences, linear models and variance inflation, kernel and spline smoothers, the normal fit of incomplete data, effect sizes, norms of inverse problems, the modal assurance criterion, the inverse prediction of the matrix gain fit, the concordance interval, the dispersion ellipse, L-moments and the mean residual life, robust location, the common-mean fit, the inverse prediction from a straight line and from the quadratic gain model, the cubic gain fit | 46 (21 / 3 / 21 / 1) | `test_assurance_guard_agreement_origin` 14, 46; `_guard_ar1_origin` 7, 28; `_guard_bandwidth_scale` 17, 158; `_guard_bayesian_gp_inputs` 7, 11; `_guard_campaign_inverse_origin` 11, 16; `_guard_common_mean_scale` 6, 11; `_guard_concordance_scale` 8, 11; `_guard_confidence_sequence_origin` 21, 41; `_guard_correlation_scale` 8, 126; `_guard_dispersion_ellipse_scale` 8, 11; `_guard_distance_correlation` 8, 47; `_guard_distribution_moments` 16, 665; `_guard_distribution_moments_bounded` 11, 159; `_guard_distribution_moments_discrete` 7, 45; `_guard_edmd_index` 4, 5; `_guard_effect_size_scale` 9, 47; `_guard_euclidean_norm` 14, 33; `_guard_extremes_scale` 9, 62; `_guard_gp_output_scale` 17, 35; `_guard_huber_origin` 6, 14; `_guard_incomplete_normal_origin` 10, 49; `_guard_kernel_regression_origin` 11, 100; `_guard_line_inverse_origin` 34, 69; `_guard_line_posterior` 6, 24; `_guard_matrix_gain_inverse_origin` 9, 33; `_guard_matrix_gain_origin` 11, 48; `_guard_mcmc_diagnostics` 27, 233; `_guard_modal_mac` 8, 38; `_guard_moment_refusals` 7, 92; `_guard_multivariate_kde_fields` 3, 4; `_guard_multivariate_kde_scale` 12, 55; `_guard_observed_order` 9, 27; `_guard_polygon_area_origin` 9, 328; `_guard_quadratic_gain_inverse_origin` 19, 44; `_guard_quantile_types` 6, 449; `_guard_rank_correlation` 9, 22; `_guard_reliability_variance` 15, 65; `_guard_robust_location_offset` 4, 7; `_guard_robust_mean_scale` 13, 46; `_guard_shape_moments_scale` 7, 43; `_guard_sparse_distillation` 11, 22; `_guard_spline_origin` 11, 45; `_guard_three_point_quantiles` 11, 996; `_guard_triangular_scale` 9, 1200; `_guard_vif_origin` 11, 519; `_guard_warped_gp_scale` 8, 23 | `fixed`; items 45 and 46 `open` |
| ADR-0502 | The screen as a tool of the repository, the file of functions it is expected to report, the declared range of sums of squares | none of its own | `test_assurance_metamorphic_screen` 27, 0 | tool and declared limits |

Nine of the twenty-one findings of the first rank occur at ordinary
magnitudes: a Laplace approximation reported as converged away from the
mode for a scale of `1e8` and above, `catoni_mean` for data of the order
of `1e-20`, and seven routines whose data lie away from zero in
proportion to their spread (the matrix gain fit and its inverse
prediction, the area of a polygon, the Gaussian confidence sequence, the
variance inflation factors with the linear model behind them, the
inverse prediction from a straight line, and the inverse prediction of
the quadratic gain model). Time stamps, coordinates on a grid and
frequencies near a carrier are such data. The last of the seven
needed the least: with twelve references moved by `32`, or by
`273.15`, its default call returned a root of the fitted parabola
outside their range, with `converged=True`. The other twelve need data
of magnitude `1e-81` and below or `1e100` and above. The cubic gain
fit, of the second rank and open, refuses the same references moved by
`2^10`.

302 mutants of the repaired lines are registered in
`tools/mutation_check.py` and all are killed. Eleven mutants written for
these repairs are not registered, and the score does not count them.
Five are claimed to be equivalent and have not been reviewed by a second
person: the centre of the shape moments and of the multivariate kernel
density taken as the plain mean (a later pass removes the error of the
centre), an overflow in an off-diagonal entry of the spline system
returned as `inf`, and the error term of a sum in the matrix gain fit
taken in the short form that is exact when the first term is the
larger, and the power of two of `concordance_interval` taken from the
first sample alone (it differs only where the two samples are more than
`2^511` apart). Two remove a step that is redundant on the merged code:
the centring and the scaling of the abscissae in the bandwidth rule of
kernel regression, which calls a bandwidth rule that is free of the
origin and the unit since item 10; on 200 samples the rule with and
without them differed by at most `2.1e-16`. Four survive their tests: the floor of the scaled
threshold of the sparse distillation at the smallest double, the
reference reading of the Gaussian and of the universal confidence
sequence taken as zero (the running update is exact for the data of the
tests without it), and the stopping rule of `huber_location` taken as
absolute.

New in a signature: `catoni_mean(tolerance=None)`, which means `1e-12`
times the sample range; `predict_with_standard_deviation` of the
Gaussian-process regression; the field `WarpedGPRegression.scale_exponent`;
four fields of `MatrixGainFit`, three of `StraightLineFit` and three of
`QuadraticGainFit` that hold the fit relative to a centre of the
reference values; the keyword
`centre` of `inverse_prediction` and the method
`StraightLineFit.inverse_prediction`.
`laplace_approximation` can report `converged=False` where it reported
`True`. New refusals are listed in the consequences of ADR-0501; one of
them is narrow enough to meet in practice: `fit_bayesian_gp` with the
default prior refuses an input whose spread is outside about `2.5e-5` to
`6.5e5`. The inverse prediction from the coefficients of a straight
line at zero is refused where its terms cancel beyond forty bits, which
for the example is from an offset of `2^22`; it returned a wrong
uncertainty there.

On the repaired code the screen reports the functions listed, each with
its reason, in `docs/research/metamorphic-screen-expected.txt`. ADR-0502
declares what is not repaired: a sum of squares of the data as given is
exact for data between about `1.5e-154` and `1.3e154`, and a loss of
digits in proportion to an offset, as distinct from its square, is
accepted.

## Discrete Fourier transform at the edge of the range (ADR-0510)

The tests written for the transform of any length
(`uncertis.numerics.transforms`) were also run against the transform that
`measurement.signal` had. Three findings; each was reproduced on the
previous code before any change (`tests/test_assurance_fourier_scale.py`:
4 of 9 tests failed) and has a test that fails on it.

| Record | Area | Findings (P0 / P1 / P2 / P3) | Tests | Status |
|---|---|---|---|---|
| ADR-0510 | `dft` and `idft` returning `inf` and `nan` for finite input near the top of the range, `rfft` returning a Nyquist bin with an imaginary part for an even length that is not a power of two | 2 / 0 / 0 / 1 | `tests/test_assurance_fourier_scale.py`, 10 passed | `fixed` |

Both P0 findings need samples within a factor `N` of the largest double.
The three functions keep their selectors and the messages of their
refusals; 35 mutants of the new package and of the three wrappers are
registered in `tools/mutation_check.py` (`adr0510_*`) and all are killed.

## Toeplitz product at the edge of the range (ADR-0513)

The products of `SymmetricToeplitz.apply` were measured before the class
was moved to the product of `numerics.transforms.ToeplitzOperator`. One
finding, reproduced on the previous code before any change and covered by
a test that fails on it.

| Record | Area | Findings (P0 / P1 / P2 / P3) | Tests | Status |
|---|---|---|---|---|
| ADR-0513 | `SymmetricToeplitz.apply` returning `inf` entries for finite input whose product is not a binary64 number | 1 / 0 / 0 / 0 | `tests/test_assurance_fourier_consumers.py`, 19 passed | `fixed` |

It needs entries of the matrix and of the vector whose product is beyond
the largest double. The product now raises `OverflowError`. The same
record moves `"auto"` of `dft`, `idft` and `rfft` to the fast kernels at
lengths that are not a power of two; 44 mutants of the convolution,
correlation, circulant and Toeplitz kernels and of the two consumers are
registered in `tools/mutation_check.py` (`adr0511_*`, `adr0512_*`,
`adr0513_*`) and all are killed.

## Certified-reference results (new protocol, not the round's)

These are a new run, with the procedure stated here, not a replay of the
external round. Correct digits are the log relative error (LRE) against the
certified value, capped at 15. Below, "before" is `42ff8b88` and "after" is
the working tree of ADR-0478. `python tools/nist_strd_check.py <dir>`
reproduces the "after" rows from the public data files.

**Nonlinear, 27 problems from both starts (54 solves).**
- Models are typed from the files' model lines.
- Analytic Jacobians come from symbolic differentiation (independent of the
  library).
- Acceptance: at least 4 digits in every parameter.

| Settings | Code | PASS | FAIL, declared | FAIL, silent | Crash |
|---|---|---|---|---|---|
| `tol 1e-10`, `max_iterations=200` (the defaults before) | before | 46 | 5 | 1 | 2 |
| `tol 1e-10`, `max_iterations=200` | after | 48 | 6 | 0 | 0 |
| `tol 1e-10`, `max_iterations=1000` (the defaults now) | after | 53 | 1 | 0 | 0 |
| `tol 1e-15`, `max_iterations=1000` | before | 34 | 18 | 0 | 2 |
| `tol 1e-15`, `max_iterations=1000` | after | 53 | 1 | 0 | 0 |

Before, `max_iterations` bounded accepted steps only; after, it bounds every
trial step. The budgets are therefore not equal.

- **Iteration limit.** With 200 trials, five of the six failures stop at
  the limit. MGH09 start 1 passed before (4.8 digits) and fails there.
- **Trial budget.** The default is now 1000 trials (ADR-0478 addendum), from
  the equal-budget measurement below. At the limit the message gives the
  largest cosine between `r` and a Jacobian column and the level a minimum
  needs.

**Cost of the 54 analytic-Jacobian solves at `tol 1e-10`** (residual plus
Jacobian evaluations, counted by the solver).

| Code | Limit | PASS | Total | Median | Largest |
|---|---|---|---|---|---|
| before | 200 accepted steps | 46 | 8,288 | 21.5 | 602 |
| before | 1000 accepted steps | 49 | 15,404 | 21.5 | 3,002 |
| after | 200 trials | 48 | 3,745 | 19.5 | 396 |
| after | 1000 trials | 53 | 6,132 | 19.5 | 1,507 |

- The two crashes of the previous code count as zero evaluations.
- On the 45 solves that pass under both codes at 200, the totals are 4,720
  before and 1,505 after.
- MGH09 start 1 is the one solve that costs more: 509 evaluations before,
  902 after (510 trials). MINPACK through SciPy 1.14.1 (`method="lm"`, its
  defaults) takes 740 there.
- A solve that never converges now stops after at most 1000 trials. The
  largest observed cost was 1,507 evaluations, against 602 before.

**SciPy 1.14.1 at its own defaults** (`ftol = xtol = gtol = 1e-8`,
`max_nfev = 100 n`), same models and Jacobians. This is a parity run with
different stopping rules, not an equal-configuration comparison.

| Method | PASS | Converged below 4 digits | Declared | Crash |
|---|---|---|---|---|
| `lm` (MINPACK) | 47 | 2 (ENSO, 3.1 and 3.3) | 2 (Bennett5) | 3 (`OverflowError`: MGH17, BoxBOD and MGH10 start 1) |
| `trf` | 48 | 4 (ENSO 2.9 and 3.1, MGH09 3.9 and 3.8) | 1 (Bennett5 start 1) | 1 (MGH17 start 1) |
- **Standard errors.** With `tol 1e-15`, standard errors agree with an
  independent NumPy QR computation to 0.1 digit on all 53 correct solves.
  They reach at least 6.4 digits except on Lanczos1 (about 3). Lanczos1 has
  a zero residual: its residuals are near `8e-14`, against about `5e-16` of
  rounding in the model. Above about nine digits the evaluation of the
  residuals, not the factorization, sets the digits.

**Nonlinear without `jacobian`, 54 solves** (central differences).

| Settings | Scale | Code | PASS | FAIL, declared | FAIL, silent | Crash |
|---|---|---|---|---|---|---|
| `tol 1e-10`, `max_iterations=200` | default | before | 42 | 6 | 4 | 2 |
| `tol 1e-10`, `max_iterations=200` | default | after | 44 | 10 | 0 | 0 |
| `tol 1e-10`, `max_iterations=200` | `typical_scale=\|x0\|` | after | 48 | 6 | 0 | 0 |
| `tol 1e-10`, `max_iterations=1000` (the defaults now) | default | after | 49 | 5 | 0 | 0 |
| `tol 1e-10`, `max_iterations=1000` | `typical_scale=\|x0\|` | after | 53 | 1 | 0 | 0 |
| `tol 1e-15`, `max_iterations=1000` | default | before | 30 | 20 | 2 | 2 |
| `tol 1e-15`, `max_iterations=1000` | default | after | 41 | 13 | 0 | 0 |
| `tol 1e-15`, `max_iterations=1000` | `typical_scale=\|x0\|` | after | 51 | 3 | 0 | 0 |

- The previous code has no `typical_scale`.
- With `tol 1e-15` and the default scale, the difference-Jacobian check
  declares Misra1a to Misra1d (6.3 to 7.6 digits). Seven of these eight
  solves fall short of `sqrt(tol)`; Misra1d start 2 (error `2.5e-8`) is a
  false alarm. With `typical_scale` it also declares MGH09 and MGH17
  start 1.
- Where it fired, the estimate was `1.1e-3` against an actual
  worst-parameter error of `2.8e-3` on Kirby2, `1.3e-7` to `5.1e-7` against
  `2.5e-8` to `5.5e-7` on Misra1a to Misra1d, and `2.4e-7` and `4.5e-8`
  against `1.9e-7` and `6.3e-8` on MGH09 and MGH17.

**Linear, 11 problems** (`fit_linear_model`, Householder QR).

| Quantity | Smallest digits | Note |
|---|---|---|
| Coefficients | 6.1 (Wampler5), 7.1 (Filip); 8.1 or more elsewhere | Within 0.1 digit of NumPy QR, or better, on the Wampler and Pontius sets (Wampler5 6.0 there). On Filip (condition `1.8e15`) one digit below NumPy QR (8.1) and seven above LAPACK `lstsq` (0). The exact solution of the binary64 data reaches 15 and 14 digits. The gap is the conditioning of a backward-stable QR. |
| Standard errors | 7.2 (Filip); 9.7 or more elsewhere | |
| Residual SD, R^2 | 9.6, 11.8 (Filip); 9.7 or more elsewhere | |

**ANOVA, 11 problems.**
- Float input: 15 digits on SmLs01 to 03, 13 to 14 on SiRstv, 9.9 to 10.9
  on SmLs04 to 06 and AtmWtAg, and 3.9 to 4.4 on SmLs07 to 09. Those three
  now carry `InputRoundingWarning`, so the tool reports them as declared.
- `Decimal` input: 14.5 to 15 digits everywhere.

**Univariate, 9 problems** (mean, standard deviation, lag-1
autocorrelation).
- Mean: 15 digits everywhere.
- Standard deviation: 8.3 (NumAcc4) and 9.5 (NumAcc3); 13 or more elsewhere.
- Both NumAcc values equal the exact result on the binary64 inputs, so they
  are input-limited.

## Coverage map (gate A, step 3)

The raw columns are upper bounds: test modules naming at least one public
function or class of the area, and the test functions in them.
Independent evidence is the registered oracle fixtures whose estimand lies
in the area.

| Area | Source files | Test modules (raw) | Tests (raw) | Registered independent oracles | Known false-success paths and gaps |
|---|---|---|---|---|---|
| Floating point, reductions (`stats.descriptive`) | 15 | 486 | 11,921 | AF-06 (moments near `1e12`), RPARITY-01 | None found. NIST univariate is input-limited only. |
| Dense linear algebra (`numerics.linalg`) | 23 | 323 | 8,823 | AF-01, AF-02, AF-05, AF-15, BATCH-GAUSS-01, CALIB-TL-01 | Least-squares digits match NumPy QR except on Filip (one digit lower). No registered rank-revealing or backward-error fixture. |
| Differentiation, adjoints | 17 | 299 | 8,493 | AF-04, AF-07 | D04: the finite-difference step has no error estimate of its own; `least_squares` checks a claimed convergence with a Richardson Jacobian (ADR-0478). |
| Optimization, roots (`numerics.optimize`) | 37 | 69 | 2,097 | OPT-REF-01 (16 problems, ADR-0483) | LM stall, plateau and difference-Jacobian false successes closed on the NIST set (ADR-0478). The NIST nonlinear check is not a registered fixture because the data are outside the repository. Nelder-Mead in a valley without a minimiser closed (ADR-0491). |
| ODE, events (`numerics.ode`) | 7 | 15 | 511 | AF-08 (fixed-step RK4 sensitivities) | No adaptive-step or stiff-domain oracle. |
| Quadrature (`numerics.quadrature`) | 7 | 52 | 1,412 | QUAD-REF-01 (52 integrals, ADR-0483) | A peak between the nodes is reported through `nonzero_samples` where the samples are all zero (ADR-0481); it cannot be detected in general. |
| Special functions, distributions | 53 | 337 | 8,624 | TAIL-DIST-01, TAIL-QUANT-01, TAIL-DITHER-01, RPARITY-01 | Arbitrary-precision tail values for 19 families. |
| `stats.inference` | 90 | 410 | 10,610 | AF-12, CALIB-MM-01, CALIB-SC-01, CALIB-SEQ-01, RPARITY-01 | D01 float path warns (`InputRoundingWarning`); other routines with offset-sensitive sums are not yet audited. |

## Wave plan (gate A, step 4)

Budgets are allocations, not measured timings. Each item names its
independent check and its review point.

| ID | Wave | Work | Command | Budget | Acceptance | Review |
|---|---|---|---|---|---|---|
| NA-A1 | A | D01 to D07 fixes (ADR-0478) | `python -m pytest tests/test_numerical_regressions_round3.py`; `python tools/ci_test_report.py` | one full suite run per change set | Covering tests fail on `42ff8b88` and pass here. Full suite green. No silent failure on the 58 NIST files. | Independent numerical review before commit |
| NA-A2 | A | Runtime diagnostic for float ANOVA input with a large common offset (D01 remainder) (done) | `tests/test_numerical_regressions_round3.py::AnovaExactCentringTests` | one module | `InputRoundingWarning` when fewer than six digits are guaranteed; results unchanged; no measurable cost on `1e6` values. | Contract review (public behaviour): a new exported warning class |
| NA-B1 | B | NIST StRD check as a tool that reads a user-supplied data directory (done) | `python tools/nist_strd_check.py <dir>` | 11 s for all 96 cases on the development machine | Reproduces the "after" rows above. Its defaults are the library's: 53/1/0/0 nonlinear, 49/5/0/0 with `--difference`, 53/1/0/0 with `--difference --start-scale`, and the 200-trial rows with `--max-iterations 200`. Data are never committed. `tests/test_nist_strd_check.py` uses synthetic files. | Maintainer decides whether to register it as an oracle fixture |
| NA-B2 | B | Finite-difference step with an error estimate (CORE-04, D04 remainder) (done as the opt-in `checked_central_jacobian`, ADR-0480; the consumers of `central_jacobian` are unchanged) | exact symbolic partials on rational, exponential and near-pole cases | one module plus consumers | A bounded step policy with a reported error estimate. Every derivative consumer re-run. | Design review before code |
| NA-B3 | B | Default trial budget of 1000 and a first-order measure in the limit message (done) | `python tools/nist_strd_check.py <dir>`; `tests/test_numerical_regressions_round3.py::LevenbergMarquardtTests::test_far_start_of_a_rational_model_fits_the_default_budget` | as NA-B1 | MGH09, MGH10 and MGH17 start 1 and Bennett5 solved at the defaults (53 of 54). Total cost below the previous default's. | Equal-budget table above. The wrappers that pass their own `max_iterations=200` keep it, now counted in trials. |
| NA-B5 | B | Runaway parameters reported as a minimum (detected by the opt-in `least_squares_checked`, ADR-0493; `least_squares` itself is unchanged) | synthetic rational model whose cost has an infimum at infinity | one module | A solve whose parameters grow without bound while the cosines fall is declared, or the limitation is documented with a measured example | Design review: no test separates a far minimum from an infimum by first-order data alone |
| NA-B4 | B | Registered oracles for optimization and quadrature (done, ADR-0483) | `python tools/generate_oracle_registry.py --write` | one fixture each | Producers import no uncertis code | Registry review |

## Gate status

The gates are those of the programme. Each row gives what was measured, on
which commit and by which command; a clause that was not measured is listed
as such. Coverage was measured on commit `82d28fec`, which precedes
ADR-0498 to ADR-0502: it has not been measured on the code of those
records. The campaign of 523 mutants was run on commit `b25e1e4e`,
which holds the mutants of ADR-0498 to ADR-0500 and precedes ADR-0501;
the mutants of ADR-0501 were each run against their own tests. The two
whole-suite runs of the table were made on commit `8a5250c2`. The commits
after it add the repairs of items 43 and 44 of ADR-0501 and the use of
the centred line by a campaign, with their tests; each reaches the main
branch only after both suites have passed on it, and their totals are
not in the table. None of this is a certification claim.

| Gate | Measured | Not met, or not measured |
|---|---|---|
| A, freeze and reproduce | Baseline, finding ledger, coverage map and wave plan of this document. `python tools/assurance_ledger.py --gate`: 291 findings, consistent | Nothing open in steps 1 to 4 of this document |
| B, numerical core | The findings of the core audit (C01 to C28) and of the guard branches (ADR-0497) with their tests; the certified-reference results above | One P0 `partial` (C02, the rounding floor of the convex QP), one P1 `open` (ADR-0494, item 8: absolute stopping tests of four optimizers) and one P1 `partial` (ADR-0497, item 11: a zero difference gradient accepted at the start). The three block the ledger gate, as does the open P1 of gate C |
| C, dynamics and scientific consumers | ADR-0481 to ADR-0496: 98 findings; ADR-0498 to ADR-0501: 143 findings; each reproduced, and all but two repaired | Declared restrictions (the open observations below). The screen of ADR-0502 could call 357 of 4,068 public functions; the others were not screened. One P1 `open` (ADR-0501, item 45: the cubic gain fit refuses references that lie away from zero); it blocks the ledger gate. No adaptive-step or stiff ODE oracle. Statistical validation and error budgets are covered in part only |
| D, assurance expansion | Coverage, mutation and suite numbers in the table below | P0 and P1 are not all closed (gate B). The branch coverage of the whole package is below its target and was not measured on the code of ADR-0498 to ADR-0502. One mutant of the campaign survives; it is proposed as equivalent, and the programme lets one surviving mutant block the gate until a reviewer has classified it. The 302 mutants of ADR-0501 were each run against their own tests only; the campaign has not been run on a commit that holds them. Eleven mutants written for ADR-0501 are not listed: five claimed to be equivalent, two that remove a step that is redundant, and four that survive. The mutants are a list written by hand, not a generated mutation of the code base. The branches without a test carry reasons that have not been reviewed by a second person |
| E, independent acceptance | Not run | All of it |

| Quantity (gate D) | Value | Target | Command |
|---|---|---|---|
| Branch coverage, `numerics` and `core` | 98.10 % (8,197 of 8,356) | 95 % | Linux, Python 3.12, without SciPy: `coverage run --branch` over the whole suite in three shards, combined |
| Branch coverage, whole package | 88.58 % (62,159 of 70,174) | 90 %, not met | the same run |
| Line coverage, whole package | 95.98 % (217,981 of 227,100) | | the same run |
| Lines and branches together | 94.24 % | | the same run |
| Mutants listed at the campaign | 523 | | `python tools/mutation_check.py --timeout 1500 --json <file>` in an untouched tree of commit `b25e1e4e` |
| Killed, survived, invalid | 521, 1, 1 | all killed, not met | the same run; the source and test trees were byte-identical before and after |
| Mutation score | 99.81 % | 90 % | killed / (killed + survived); no mutant timed out or failed to import. The invalid mutant named a line that a repair had changed on that commit; its text was corrected afterwards, and on `8a5250c2` it is killed |
| Mutants listed now | 974 | | `python tools/mutation_check.py --list` |
| Mutants added since the campaign | 302 (ADR-0501), 35 (ADR-0510), 44 (ADR-0511 to ADR-0513), 32 (ADR-0560) and 38 (ADR-0561 to ADR-0563): each killed by the tests named for it | all killed | the same tool with `--only` or the same mutation applied to a copy of the tree, on the commit that registered each; not one run over the whole list |
| Whole suite, Linux (Python 3.12) | 19,895 passed, 155 skipped, 68,182 subtests passed, no failure | all pass | `python -m pytest` on a copy of commit `8a5250c2` unpacked in a `python:3.12-slim` container, six shards |
| Whole suite, Windows (Python 3.12) | 19,937 tests, 118 skipped, no failure | all pass | `python -m unittest` over the modules that `python tools/ci_test_report.py` discovers, in four processes, on commit `8a5250c2` |
| Open P0 and P1 | 1 P0 `partial` (C02), 1 P1 `open` (ADR-0494.8), 1 P1 `open` (ADR-0501.45), 1 P1 `partial` (ADR-0497.11) | 0 | `python tools/assurance_ledger.py --gate` |

The coverage of `numerics` and `core` quoted in ADR-0497 (98.12 per cent,
8,126 of 8,282 branches) is the union of two runs made before the repairs
of that record. The figure above is one run of the whole suite on the
repaired source, which has 8,356 branches in the two packages; it
leaves 159 of them unexecuted. By package the branch coverage of that
run is: `core` 98.42 %, `engineering` 87.63 %, `inverse` 87.00 %, `measurement` 89.44 %, `methodlab` 86.50 %, `numerics` 98.05 %, `stats` 85.14 %, `uq` 87.83 %, `visualization` 76.93 %, `workflow` 85.79 %.

Two tests failed in the traced run, neither on a library value.
`tests/test_assurance_discrete_pmf.py` failed `test_deviance_term` with a
reference computed at the precision an earlier module had left behind;
nine test modules now set their reference precision when they start.
`tests/test_real_data_case_studies.py` failed
`test_runs_in_under_a_minute` with 134 s against its limit of 60 s:
the traced run took between two and three times as long as the plain one.
Both tests pass in the plain runs of the suite.

An earlier campaign of 287 mutants, on `82d28fec`, killed 286 and left
the same survivor. The surviving mutant is
`adr0487_bivariate_tail_peak_not_compared_with_the_edge`: it removes the
comparison of the located peak of the tail integrand with its value at
the edge of the interval, and the 17 tests named for it pass with the
defect installed. An analysis of the early return for a negligible peak
suggests that no input changes the result. That analysis has not been
reviewed by a second person, and the mutant is counted as survived.

Coverage is not measured in continuous integration. The campaign does not
run on a push; the workflow `assurance.yml`, which is started by hand,
runs it. The numbers of this section come from local runs, not from that
workflow.

## Open observations

- **Convex QP floor (C02).** A component of `x` wrong by less than about
  `8 eps max(||x||, ||q|| / ||H||)` is accepted. On the seeded box problems
  with thirteen decades of `|q|` that is 12 of 400: for example a bound
  `0.0074` missed by `4.7e-4` beside a variable of `2.6e12`. The active-set
  steps work at the length of the whole problem; resolving such a component
  needs a scaling of the variables, not a stricter test.
- **Convex QP stagnation.** On the same problems 9 of 400 end in
  `stagnation` at six decades and 47 at thirteen. They are honest refusals,
  not wrong answers, but a separable problem has a closed form and should
  be solved.
- **Saddle point without equilibration (C03).** A badly scaled constraint
  row is declared (`stagnation`), not solved. The dense
  `solve_symmetric_indefinite` equilibrates.
- **Absolute stopping tests of four optimizers (ADR-0494, items 8 and
  9).** `minimize_lbfgs`, `minimize_bfgs`, `minimize_sqp` and
  `minimize_interior_point` compare the gradient or the first-order
  residual with an absolute tolerance. Rosenbrock's function multiplied by
  `1e-12` is reported as converged at the start, at distance `2.2` from
  the minimiser; multiplied by `1e8` and `1e12` it makes `minimize_sqp`
  and, once, `minimize_bfgs` report a failure at a correct point. The
  first is a wrong convergence report of severity P1 and counts against
  the release rule. A scale-free default changes every existing call and
  is a decision of its own.
- **A zero difference gradient accepted at the start (ADR-0497, item
  11).** `minimize_bfgs` with a difference gradient accepts
  `||g|| <= r`, where `r` is the rounding error of that gradient. When the
  difference step is far below the scale of the variables the objective
  does not change over it, the gradient is zero and the start is returned
  with `converged=True`: `(x - 1)^2` from zero with `typical_scale=1e-12`
  ends at zero with `r = 36.7`. The message gives the resolution; the flag
  does not. An infinite `r` is now refused. This is a wrong convergence
  report of severity P1 and counts against the release rule; it belongs to
  the decision on the stopping tests in the item above, because a start at
  an optimum with a large objective value is accepted by the same rule.
- **Overflow inside the matrix-free iteration (ADR-0497, item 7).**
  `minimize_interior_point_sparse(..., route="matrix_free")` reports a
  preconditioned right-hand side that overflows as `"nonfinite"`. A
  product that overflows later, inside the MINRES iteration (a Hessian of
  `1e-200` with a gradient of `1e200`), is still raised by the operator
  layer as `ValueError`.
- **Projection of a gradient beyond the range (ADR-0497).**
  `riemannian_trust_region` on the sphere at `(1, 1, 1) / sqrt(3)` with a
  gradient of `(1.5e308, 1.5e308, 1.5e308)` raises `ValueError` "u[0] must
  be finite" from the projection. The type is the documented one; the
  message does not name the overflow.
- **What the repairs of ADR-0499 and ADR-0500 leave.** Limits that are
  stated: a log determinant of an optimal design is certified up to a
  condition number of `1e14` and variances and certificates up to `1e10`,
  and a design at `1 / (p eps)` or beyond is reported as singular although
  it may not be in exact arithmetic; `quadratic_gain_fit` refuses a
  condition number above `1e10` in centred variables; a quantizer whose
  noise spans more than one million codes is refused; `fit_sindy` keeps
  an absolute threshold; `proportional_eiv_fit` fits positive slopes
  only; `two_level_effects` refuses centre runs and definitive screening
  rows. Repaired since by ADR-0501: `fit_gaussian_process`,
  `fit_warped_gp` and `distill_sparse_regression` follow the unit of the
  outputs; `split_rhat`, `effective_sample_size` and
  `monte_carlo_standard_error` do not depend on the unit of the draws;
  the reliability variance of the weighted accumulator no longer cancels
  for a weight far below the others; `Normal(0, 1e200).std` is `1e200`,
  and its variance, which is not a double, raises `OverflowError` with a
  message that says so; the inputs of a Bayesian Gaussian process
  multiplied by `1e200` are refused with a message that names the input
  and the spread that the default prior supports. Not repaired:
  `triangular_from_quantiles` does not reproduce its statements for a law
  of width `1e-250`; the order routine of `uq.verification` still
  returns an order for an oscillating triple; `origin_line_posterior`, the
  profile and bootstrap methods of the logistic fit and the
  errors-in-variables Monte Carlo are not free of the unit of the data;
  36 of 100 refits of `guenther_possolo_monte_carlo` did not converge in
  one configuration, which is now counted and was not examined. One of
  the two mutants of the unit-free step of
  `quadratic_gain_inverse_prediction` is killed by a single subtest.
  The slope posterior loses accuracy without a refusal when the repeat
  standard deviations approach the rounding of the readings (a relative
  error of `7e-4` in the posterior standard deviation at `2^-40` of the
  readings, 9 % at `2^-48`). Three changes of `origin_line_posterior`
  have no test and no mutant: the scan without the prior standard
  deviation among its scales, the tail check removed, and the residual
  formed from the sum of the mode and the offset; no input was found on
  which they change a result, and that has not been reviewed by a second
  person.
- **Calibration curves whose references lie away from zero (ADR-0501,
  items 43 to 46).** The inverse prediction from a straight line is
  repaired: the fit carries its line about a centre, and a call with
  the coefficients at zero is refused where it cannot resolve its
  answer. The same check on the other calibration models found three
  more defects. `quadratic_gain_inverse_prediction` started at the
  tangent of the model at zero; for twelve references moved by `32` or
  more in the example of the record, a temperature in kelvin among
  them, it returned the root of the fitted parabola on the other side
  of the vertex, outside the range of the references, with
  `converged=True`. That was a wrong answer given as a success, of
  severity P0, at ordinary magnitudes; it is repaired, for the case of
  one channel and one input that was tested. Two are open:
  `cubic_gain_fit` refuses the same references moved by `2^10` (P1),
  and `joint_inverse_prediction` loses digits in proportion to the
  offset (P2). `multichannel_inverse_prediction` and
  `correlated_standards_study` are refused far from zero, where they
  returned wrong values. The inference of an `ExperimentCampaign`
  returned a standard uncertainty of zero for reference levels moved
  by `2^30`; its calibrate event now stores the centre of the line,
  and the inference and the validation are those of the unmoved
  levels.
- **What the repairs of ADR-0501 leave, and what the screen of ADR-0502
  does not cover.** The record lists what was measured and not repaired
  (among others the entropy of a gamma law of shape `1e16` and the log
  density of a triangular law of width `1e200`) and the leads
  that were not examined. The screen called 357 of the 4,068 public
  functions it found, each on one sample; a function that takes a model,
  a callable or a structured matrix was not called. The 52 functions it
  still reports are listed with their reasons in
  `docs/research/metamorphic-screen-expected.txt`: 25 of them fail
  outside the declared range of about `1.5e-154` to `1.3e154` with a bare
  error or a loss of digits, two of those return `nan` without an error,
  and five differ in proportion to an offset. Eleven mutants written for
  the repairs are not registered; five of them are claimed to be
  equivalent and two to remove a redundant step, and no second person
  has reviewed either claim.
- **What the repairs of ADR-0498 leave.** `implicit_propagation` of
  `y^4 = 1e300` from a start far below the root ends unresolved; it does
  not converge. Its finite-difference derivative options return a zero
  Jacobian column for an input of zero uncertainty, as their docstring
  describes. `maximum_entropy` on a half line refuses a mean of `1e110`
  and above (it fits `1e100`) and a mean of `1e-20`, the latter with a
  reason about the moment space that does not hold; the exponential law
  exists in both cases. The supersonic `local_mach`
  refuses an area ratio beyond its Mach bracket. `location_posterior`
  refuses a scale of the location below `cells_per_unit` times the
  smallest normal double. The guard on the tabulated mass of
  `location_posterior` has no test and no mutant: no input was found that
  reaches it. A restarted Lanczos search that fills the whole space
  reports `invariant_subspace`, a name that describes the first block.
- **Guard branches without a test (ADR-0497).** 156 of the 8,282 branches
  of `numerics` and `core` were not executed by the suite with the
  boundary tests either. For 95 of them the
  author of the boundary tests gave a reason why no input reaches them or
  why no test was constructed; those reasons have not been reviewed by a
  second person. Six guards added by ADR-0497 have no input that reaches
  them and no mutant: the `nan` of the preconditioned norm for an
  indefinite preconditioner, the norm test of a finite L-BFGS direction,
  the non-finite refinement candidate of the sparse and of the symmetric
  indefinite solve, the overflow of the elastic subproblem of SQP and the
  preconditioned residual of the matrix-free refinement.
- **Conformity risks that are bounded, not computed (ADR-0495).** For
  four and more components a small specific risk of a general polyhedron
  is the upper bound `sum_i Q(c_i)`; it is sharp when one face carries the
  risk and overstates otherwise. The smaller of two global risks of a
  polyhedron far in the tail is returned with an error field that covers
  it, not as a value. `region_global_risks` does not resolve a risk below
  about `5e-15`.
- **Lot risks of three or more items in one block (ADR-0496).** The
  nested rule has 13 nodes per level for three items at the default size.
  A difference that is not above its stated error is replaced by the sum
  of positive terms, which was within `0.1 %` to `0.43 %` in the cases
  run; a difference above its stated error is returned with the error of
  the rule (`1.3 %` for an error standard deviation of `0.5` and limits at
  three process standard deviations). The error estimate covered the error
  in the cases run and overstated it by a factor of ten to forty. Four and
  more items in one block use the lattice rule and have no references of
  this kind.
- **Rectangle probability, what the order of the coordinates does not
  cover (ADR-0496).** `normal_box_probability` moves the coordinates that
  exclude the mean to the front. A rectangle whose coordinates all contain
  the mean keeps the given order; the bound of the mass outside the
  windows, at most `6.4e-14` per outer level, states what such a case can
  lose. The bound is absolute, so the error estimate of a probability far
  below it is not a relative accuracy. The lattice rule has no tail
  references.
- **Angular error of the ellipsoid integral (ADR-0489, ADR-0495).**
  `converged` of `ellipsoid_global_risks` covers the radial integrals
  only. In the three-component case with an acceptance region five times
  the tolerance region the producer's risk is `7.9e-22`, `2.07e-21`,
  `2.30e-21` and `1.89e-21` at the angular orders 8, 10, 12 and 16, with
  `converged=True` at the first two.
- **Weighted moments of data at extreme scale.** `WeightedRunningMoments`
  returns a variance of `inf` for four values near `1e160`, where
  `RunningMoments` now refuses; its saved state is repaired for extreme
  weights only (ADR-0494, item 5).
- **Other quantile types.** Types other than 7 and 1 keep
  `lower + fraction (upper - lower)`, which overflows for `[-1e308, 1e308]`.
  `core._scalar.sorted_quantile` does not validate its probability.

- **Runaway parameters (NA-B5).** For
  `y = b1 (x^2 + x b2) / (x^2 + x b3 + b4)` on eleven points with
  noise-free data from `b = (0.19, 0.19, 0.12, 0.14)`, the start
  `(2.5, 3.9, 4.15, 3.9)` ends with `converged=True` at
  `b = (2.6e8, -12.9, -1.1e10, -7.1e9)` and a residual sum of squares of
  `6.5e-4`, where the minimum is zero. Three parameters grow together along
  a direction in which the model tends to a limit, so the cost has an
  infimum that no finite point attains, and the cosines fall below the
  first-order level. Other starts reach the minimum. This is not specific
  to this solver, and `least_squares` does not detect it. The opt-in
  `least_squares_checked` (ADR-0493) does: it reports `limit_reached`, a
  Jacobian of rank 3 of 4 with a condition number of `6.8e16`, and a
  covariance that is not usable.
- **Features narrower than the sample spacing (ADR-0481).** No quadrature
  rule can see a peak that lies between its nodes, and `integrate_to_event`
  can miss a pair of crossings narrower than the spacing of its interior
  samples. Both are reported where they can be (`nonzero_samples`,
  `UnresolvedEventError`) and documented where they cannot.
- **Tails still open (ADR-0482).** `Truncated(Normal(0, 1), 40, 41)`
  still raises. `TruncatedNormal` with a lower limit of 300 has an absolute
  error of `3.3e-12` in its logarithmic tail, and the generalized extreme
  value law with shape `-0.01` a relative error of `1.2e-12`. Two
  references for the deep tail of the incomplete beta function agree to
  `1.4e-9` only, so that region has no settled reference.
- **Diffuse priors in the Kalman filter (ADR-0486).** The loss arises in
  the prediction `F P F' + Q` and is reported, not removed: `P_0 = 1e30 I`
  still gives a log-likelihood off by 0.25. An exact diffuse initialisation
  is the repair. The extended and unscented filters have no conditioning
  record.
- **Sobol estimators changed for every model (ADR-0484).** `saltelli2002`
  and `sobol2007` now centre the output on the pooled mean, so their values
  differ from the earlier ones on any model (by up to `7.1e-2` on the
  Ishigami function at 500 rows). The default estimator, `jansen` and
  `martinez` are bit-identical.
- **Nelder-Mead on a badly conditioned quadratic (ADR-0491).** With a
  condition number of `1e8` the routine used to report convergence with an
  error of `4.2e-5` after 258 evaluations; the restart test now runs to the
  evaluation limit and returns `converged=False`. The earlier report was
  not accurate to the tolerance, so this is a declared failure in place of
  a loose success, at a much higher cost.
- **Workflow cache (ADR-0488).** A forward map whose captured state changes
  between calls is not detected by the cache key. `CampaignIntegrityError`
  is not a subclass of `ValueError`.
- **Solid motor separation limit (ADR-0490).** The Summerfield ratio of 0.4
  used for the over-expansion warning is a common rule of thumb; the cited
  reference entry does not state it.
- **Evidence record (ADR-0493).** Three functions have a checked form. The
  names and fields are provisional and need a review before they are
  declared stable.
