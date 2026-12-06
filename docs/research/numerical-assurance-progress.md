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
| D04 | `central_jacobian` with typical scale 1 is wrong for coefficients near `1e-7` | P1 | Yes. Without analytic Jacobians, Kirby2 "converged" from both starts with 2.6 digits and Hahn1 from the first start with none (silent failures). | A claimed convergence without `jacobian` is checked with a Richardson-extrapolated difference Jacobian; Kirby2 and Hahn1 are now declared failures by default. The new `least_squares(typical_scale=...)` keyword solves both starts of both problems. No automatic scale is chosen. `test_inaccurate_difference_jacobian_is_not_reported_as_a_minimum`. | `partial`: an adaptive step policy with an error estimate (programme CORE-04) is open |
| D05 | Covariance loses digits through the normal equations | P1 | Yes on Bennett5: at the certified solution, standard errors have 7.4 digits, against 10.3 to 10.5 through QR. On the other problems the difference is below the effect of evaluating the residuals. A synthetic Jacobian of condition `5.7e11` had relative error `8e-4` before and `2.4e-10` after. | `gauss_newton_covariance` uses `R^-1 R^-T`. `GaussNewtonCovarianceTests`. | `verified` |
| D06 | Eccentricity of near-circular orbits loses digits to cancellation | P0 if open | No. Already fixed by ADR-0476; absolute error near `1e-16`. | Existing ADR-0476 tests. | `verified` |
| D07 | `directional_cubature_transform(line_points=1)` gives a wrong covariance | P1 | Yes. Identity map, `P = [[1, 0.5], [0.5, 2]]`, gradient `(1, 0)`: returned `[[0, 0], [0, 1.75]]`. | Refused with `ValueError`. Two points are exact for linear maps. `tests/test_measurement_directional_cubature.py`, `tests/test_aerospace_orbit_uncertainty.py`. | `verified` |
| D08 to D11 | External-validation findings on modelling studies | research | Not library defects by themselves | Held with the evaluation records outside the repository | `deferred` |
| D12 | Evaluation-infrastructure findings | process | Not library code | Held with the evaluation records | `deferred` |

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
| Optimization, roots (`numerics.optimize`) | 37 | 69 | 2,097 | none registered | LM stall, plateau and difference-Jacobian false successes closed on the NIST set (ADR-0478). The NIST nonlinear check is not a registered fixture because the data are outside the repository. |
| ODE, events (`numerics.ode`) | 7 | 15 | 511 | AF-08 (fixed-step RK4 sensitivities) | No adaptive-step or stiff-domain oracle. |
| Quadrature (`numerics.quadrature`) | 7 | 52 | 1,412 | none registered | No independent fixture. |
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
| NA-B2 | B | Finite-difference step with an error estimate (CORE-04, D04 remainder) | exact symbolic partials on rational, exponential and near-pole cases | one module plus consumers | A bounded step policy with a reported error estimate. Every derivative consumer re-run. | Design review before code |
| NA-B3 | B | Default trial budget of 1000 and a first-order measure in the limit message (done) | `python tools/nist_strd_check.py <dir>`; `tests/test_numerical_regressions_round3.py::LevenbergMarquardtTests::test_far_start_of_a_rational_model_fits_the_default_budget` | as NA-B1 | MGH09, MGH10 and MGH17 start 1 and Bennett5 solved at the defaults (53 of 54). Total cost below the previous default's. | Equal-budget table above. The wrappers that pass their own `max_iterations=200` keep it, now counted in trials. |
| NA-B5 | B | Runaway parameters reported as a minimum | synthetic rational model whose cost has an infimum at infinity | one module | A solve whose parameters grow without bound while the cosines fall is declared, or the limitation is documented with a measured example | Design review: no test separates a far minimum from an infimum by first-order data alone |
| NA-B4 | B | Registered oracles for optimization and quadrature | `python tools/generate_oracle_registry.py --write` | one fixture each | Producers import no uncertis code | Registry review |

## Open observations

- **Runaway parameters (NA-B5).** For
  `y = b1 (x^2 + x b2) / (x^2 + x b3 + b4)` on eleven points with
  noise-free data from `b = (0.19, 0.19, 0.12, 0.14)`, the start
  `(2.5, 3.9, 4.15, 3.9)` ends with `converged=True` at
  `b = (2.6e8, -12.9, -1.1e10, -7.1e9)` and a residual sum of squares of
  `6.5e-4`, where the minimum is zero. Three parameters grow together along
  a direction in which the model tends to a limit, so the cost has an
  infimum that no finite point attains, and the cosines fall below the
  first-order level. Other starts reach the minimum. This is not specific
  to this solver, and it is not detected.

