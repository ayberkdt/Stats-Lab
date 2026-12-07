# ADR-0498: Results that claim more than was computed in the consumer packages

- Status: Accepted
- Date: 2026-12-07

## Context

Boundary tests were written for the guard branches of the packages that
consume the numerical core (`uq`, `inverse`, `stats`, `engineering`,
`measurement`, `visualization`; `tests/test_assurance_cov_*.py`, 56 files
beside the 37 of ADR-0497). They add no source change. Writing a test
for a guard means stating what the routine must do there, and on the
inputs below the routine did something else. Each finding was reproduced
on the previous code before any change and has a test that fails on it.
Severity follows ADR-0481: P0 is a wrong answer reported as success, P1 a
wrong answer or a false refusal in ordinary use, P2 a loss of accuracy or
a misleading report, P3 a malformed-input or documentation matter.

1. **A diverged Newton iterate reported as converged (P0).**
   `uq.gum.propagation.implicit_propagation` accepted an iterate when
   `max |F| <= tolerance (1 + max |y|)`. An iterate that runs away makes its
   own threshold grow until any residual passes: `atan(y) = 0` from
   `y0 = 2` returned `converged=True` with an estimate of order `1e20` and
   a residual of `pi / 2` (the root is 0), and `1 / y - x = 0` with
   `x = 0.1` from `y0 = 100` returned `converged=True` with an estimate of
   order `-1e16`, a residual of `0.1` and a standard uncertainty of order
   `1e30` (the root is 10).
2. **An overflowing Newton step raised (P2).** The docstring promises an
   unresolved result instead of an exception when Newton fails;
   `y^4 - x = 0` with `x = 1e300` from `y0 = 1e-10` raised
   `ValueError("x[0] must be finite")` from the next residual call.
3. **A narrow scale prior refused (P1).** `location_posterior` and
   `rectangular_posterior` of `uq.bayesian.nonnormal` scan `log sigma` with
   a step of 0.5. A prior support narrower than the step was scanned at its
   two ends only, where the density of an open support is zero, and
   `uniform_prior(1.0, 1.3)` was refused with "the posterior of sigma
   vanishes on the window". The posterior exists.
4. **A scale near the bottom of the double range (P2).** With readings
   `(0, s)` and known scale `s = 1e-305`, `location_posterior` returned
   `total = inf`, `truncated_mass = 1` and `cdf(0) = 0`; the problem is the
   unit problem times `s`, whose value at 0 is `0.2543`. At `s = 1e-310` it
   raised a bare `OverflowError`.
5. **A huge reading (P2).** Readings `(0, 1e260)` with a log-uniform scale
   prior raised a bare `OverflowError` from the square of an offset.
6. **A capped rank with a truncation bound of zero (P0).** For a
   linear-Gaussian study of dimension 4 whose four Gauss-Newton eigenvalues
   are all above the threshold, the Laplace stage with `max_rank=1` returned
   rank 1, the stop reason `full_dimension`, `converged=True`, a log
   evidence of `-2.57` and a truncation bound of `0`; the evidence is
   `-5.88`. In `matrix_free_lis` the reason `full_dimension` took
   precedence over `rank_cap`, and `laplace_approximation` maps
   `full_dimension` to a bound of zero.
7. **A Lanczos breakdown read as a finished spectrum (P0).** For a Hessian
   `4 I` of dimension 40 one start vector spans a one-dimensional Krylov
   space. The breakdown was reported as `invariant_subspace` with rank 1,
   a bound of zero and `converged=True`, and the log evidence was `-9.92`
   where the closed form is `-41.30`. An invariant Krylov space says
   nothing about the spectrum outside it; a repeated eigenvalue is the
   standard case.
8. **An ascent direction would be reported as converged (P2).** In
   `maximum_likelihood_linear` of `inverse.forward.laws` the test
   `decrement <= tolerance (1 + |objective|)` came before the test
   `decrement < 0`, so a negative decrement was convergence and the failure
   branch could not run. The laws of the library do not reach a clearly
   negative decrement; an observation law supplied by the caller whose
   working response points the wrong way does, and was reported as
   converged at the start.
9. **A non-finite forward derivative raised (P3).**
   `bounded_gauss_newton` documents the stop reason `nonfinite` for
   non-finite derivative output. A model whose `vjp` returns NaN ended that
   way; one whose `jvp` returns NaN raised `ValueError` from the inner
   solve. `robust_gauss_newton` shared the path.
10. **`simulate_summary` did not convert a `ValueError` (P1).** The
    docstring says a `ValueError` or `ArithmeticError` of the simulator or
    the summary becomes a `SimulationFailure`; only `ArithmeticError` was
    converted. A simulator that raises `ValueError` left
    `draw_dataset(failure_policy="discard")` with the exception and with
    `failures=0` in the work ledger.
11. **A failing configuration removed the configurations that pad its
    sites (P0).** In a traced probabilistic program with a marginalised
    discrete site, a configuration that does not declare a continuous site
    pads it with the prior taken from the configuration that declares it.
    When a later statement of the declaring configuration failed
    numerically (which by the documentation gives that configuration zero
    weight), the padding configurations were dropped with it:
    `log_density` returned `-inf` where the hand value is `-4.46`, and
    `constrain` reported the site as NaN. The padded prior was thereby cut
    to the region where the other configuration is valid.
12. **Refusals of `maximum_entropy` that name the wrong reason (P2).**
    Start multipliers that give a non-integrable or overflowing exponent
    were refused with "a constraint function is constant on the support",
    which is false for the feature `x`. A `scale` of `1e302` was refused
    with "function(3.3e-05) must be finite" and a mean of `1e303` with
    "abs_tol must be finite", messages of the quadrature below.
13. **The subsonic Mach number stopped at its bracket floor (P0).**
    `engineering.aerospace.nozzle_cooling.local_mach` searched the subsonic
    root on a bracket whose lower end was `1e-9`. For an area ratio of
    `1e9` and beyond it returned `1e-9`, whose area ratio is `5.9e8` for
    `gamma = 1.2`.
14. **The profile return level of a fit without a maximum (P2).** For a
    GEV fit that did not converge, `return_level` refuses with "the GEV fit
    has no covariance matrix"; `profile_return_level` raised
    `ValueError("root bracket must change sign")` from the root search.
15. **The posterior spread after a reading (P2).** The conformity routines
    formed the spread of a normal posterior after one more reading as
    `sqrt(s^2 n^2 / (s^2 + n^2))`. For a retest noise of `1e-170` and below
    `vector_best_retest` and `two_sided_retest_gain` raised
    `ZeroDivisionError`; for `1e200` and above they raised "upper must be
    finite".
16. **`fixed=("basals",)` did not hold the basal rates (P0).**
    `fit_latent_force_model` documents that the named groups are held at
    their initial values. The optimiser's parameter is the equilibrium level
    `B / D`, so holding it let `B` move with the free decay rates: initial
    basals `(0, 0.1)` came back as `(0, 0.22)`.
17. **`richardson_extrapolation` raised `ZeroDivisionError` (P3).** For a
    ratio of `1 + 2^-52` and an order of `1e-300` the factor `r^p - 1` is
    exactly zero and only finiteness was checked.
18. **The design-point figure read a coordinate before checking the
    dimension (P3).** A one-dimensional sample raised `IndexError`; the
    intended refusal was unreachable.
19. **`plot_ak_mcs_classification(lowest=0)` (P3).** The argument check
    admits zero; the ring caption then took the minimum of an empty set.
20. **The tail figure announced dots that are not drawn (P3).** The
    subtitle of `plot_tail_analysis` ended with "dots: empirical" also
    when no dot is drawn.

## Decision

1. `implicit_propagation` accepts an iterate only when two tests hold at
   the same iterate: the residual test as before, and a last Newton step of
   at most `sqrt(tolerance) (1 + max |y|)`. A runaway sequence takes steps
   as large as its iterate and never meets the second test; a quadratically
   convergent one whose residual has just reached the tolerance has a last
   step of the order of its square root. The docstring states both tests.
2. An overflow inside a Newton step, a non-finite candidate or residual,
   and an overflow of the final Jacobian end with `converged=False`, the
   last finite iterate and no covariance. `ImplicitPropagation` has a new
   field `diagnostic` (not a constructor argument) that names the reason:
   a singular `dF/dy`, an iterate outside the double range, a last step
   that is not small, an exhausted budget.
3. The scan of `log sigma` has at least five points, ends included, so a
   support narrower than the step has interior points.
4. `location_posterior` accumulates cell masses and moments in units of the
   scale of the location and multiplies by it once at the end, and forms
   the standardized error by a division. A scale of the location below
   `cells_per_unit` times the smallest normal double is refused with a
   message that names it. The docstring states the scale invariance and
   both ends.
5. The tabulation grid stops where it would pass the largest double;
   `truncated_mass` reports the mass beyond it. Readings that leave no room
   for a grid are refused with a message that says so.
6. In `matrix_free_lis` a rank cap that drops a direction above the
   threshold is reported as `rank_cap` whatever else ended the search.
   `laplace_approximation` states the exact omitted term
   `0.5 sum log(1 + lambda_i)` as the bound when the dropped eigenvalues
   were computed, and counts the dropped directions at the cap and the
   bracket otherwise. The Laplace stage of the inverse study warns when
   the cap dropped informed directions.
7. After a Lanczos breakdown the search restarts with a start vector drawn
   from the same seeded stream and projected out of the subspace found so
   far, until the subspace has the full dimension, the rank cap is met, or
   a restarted block shows no eigenvalue above the threshold. An unfinished
   restarted search does not decide the rank.
8. A decrement below minus the rounding level of the objective ends with
   the stop reason `ascent_direction` and `converged=False`; a decrement
   within rounding of zero is still convergence.
9. A non-finite `jvp` or `vjp` inside the inner solve ends
   `bounded_gauss_newton` and `robust_gauss_newton` with the documented
   stop reason.
10. `simulate_summary` converts a `ValueError` or `ArithmeticError` of the
    simulator or the summary to `SimulationFailure`. The contract check
    "summary must be non-empty" is made outside that conversion and stays a
    `ValueError`.
11. A configuration whose run fails after it has declared its sites keeps
    the terms of those sites, is marked as failed and gets zero weight; the
    configurations that pad from it keep their totals. A site whose own
    declaration failed still drops the configurations that would pad it.
12. `maximum_entropy` reports a start that concentrates the density on one
    node as a matter of the start multipliers, and a normalization or an
    integrand outside the double range as a magnitude out of the working
    range, naming the arguments. `MaximumEntropyLaw.expect` of a function
    that is not finite on the support raises `ValueError`, as documented.
13. The lower end of the subsonic bracket is the small-Mach asymptote of
    the area relation, which lies below the root; the search bisects
    geometrically while the bracket spans decades. A ratio whose root
    underflows is refused. The supersonic branch names the ratio when it
    lies beyond its Mach bracket, instead of passing on the bracket error.
14. `profile_return_level` raises `ArithmeticError` with a reason of its
    own when the profile deviance at the point estimate already exceeds the
    critical value.
15. The spread after a reading is `min(s, n) / sqrt(1 + (min / max)^2)`,
    one definition in the shared module of the conformity package; the
    vector and the two-sided routines use it.
16. With `fixed=("basals",)` the basal rates themselves are held and the
    gradient with respect to the decay rates is that of the held
    parametrisation. With both groups fixed nothing changes.
17. The refinement factor is `expm1(p log r)`. A factor of zero returns the
    fine value when the two values agree and raises the documented
    `OverflowError` otherwise.
18. The dimension of the samples is checked before a coordinate is read.
19. `lowest=0` draws no ring and no ring caption; the docstring says so.
20. The clause about dots is left out of the subtitle when none is drawn.

The Returns section of `monte_carlo_standard_error` now says that constant
chains give NaN.

## Consequences

- `implicit_propagation` can report `converged=False` where it reported
  success: a sequence that met the residual test without a small last
  step. A caller that built `ImplicitPropagation` by hand is unaffected;
  the new field has a default and is not a constructor argument.
- `matrix_free_lis` with Lanczos does more operator applications on a
  spectrum with repeated eigenvalues, and `lis_stop_reason` can be
  `rank_cap` where it was `full_dimension` or `invariant_subspace`. The
  truncation bound of a capped Laplace approximation is no longer zero.
- `draw_dataset` counts a simulator `ValueError` as a failure under both
  policies.
- A traced program returns a finite density at points where it returned
  `-inf`; samplers that rejected those points now visit them.
- Restrictions that are stated, not removed: the supersonic `local_mach`
  refuses an area ratio beyond its Mach bracket; `location_posterior`
  refuses a scale of the location below `cells_per_unit` times the smallest
  normal double, and readings so close to the largest double that the grid
  would have less than one scale of the location on a side.
- Open observations, recorded in the progress document and not changed
  here: `implicit_propagation` of `y^4 - 1e300` from a start far below the
  root ends unresolved instead of converging; the finite-difference
  derivative options return a zero Jacobian column for an input of zero
  uncertainty, as their docstring describes; `maximum_entropy` on a half
  line refuses a mean of `1e110` and above and a mean of `1e-20`, where
  the exponential law exists; the guard on the tabulated mass of
  `location_posterior` has no test.

## Verification

"Before" is the code preceding this record. Each test file was run
against both trees with the same command. Failed counts include failed
subtests; a subtest that passes is counted with the passed ones.

| Test file | Before | After |
|---|---|---|
| `tests/test_assurance_guard_implicit_propagation.py` | 27 failed, 8 passed | 12 passed, 49 subtests |
| `tests/test_assurance_guard_nonnormal_posterior.py` | 32 failed, 11 passed | 12 passed, 46 subtests |
| `tests/test_assurance_guard_inverse.py` | 33 failed, 14 passed | 27 passed, 32 subtests |
| `tests/test_assurance_guard_ppl_padding.py` | 9 failed, 5 passed | 5 passed, 18 subtests |
| `tests/test_assurance_guard_maximum_entropy_refusals.py` | 25 failed, 6 passed | 15 passed, 31 subtests |
| `tests/test_assurance_guard_nozzle_mach.py` | 77 failed, 4 passed | 6 passed, 106 subtests |
| `tests/test_assurance_guard_engineering_risk.py` | 30 failed, 10 passed | 13 passed, 62 subtests |
| `tests/test_assurance_guard_latent_force_fixed.py` | 9 failed, 5 passed | 6 passed, 8 subtests |
| `tests/test_assurance_guard_richardson.py` | 11 failed, 6 passed | 6 passed, 13 subtests |
| `tests/test_assurance_guard_plots.py` | 7 failed, 8 passed | 9 passed, 10 subtests |

Other checks of the repaired tree:

- The ten files together pass on Python 3.11, 3.12 and 3.13: 111 tests,
  375 subtests on each.
- Every `tests/test_assurance_*.py` file with the documentation contract
  and the API reference test, on Python 3.12: 3005 passed, 7282 subtests,
  none failed.
- 44 mutants of the repaired lines are registered in
  `tools/mutation_check.py` under the names `adr0498_*`; a run of
  `tools/mutation_check.py --only adr0498` kills all 44.
- The tests of the modules that use the repaired routines pass on the
  repaired tree: 367 tests for the propagation and the non-normal
  posteriors, 686 for the conformity and engineering callers.
- `ruff check .` reports no finding; `mypy src/uncertis` reports no issue
  in 1058 source files.
- The grid of `location_posterior` reaches its overflow branch between
  1716 and 2579 times for an unbounded scale prior with readings of
  `1e290` and above; the distribution function at two fixed quantiles is
  the same number at every scale tried.
- `maximum_entropy(0, inf, mean)` was run for means from `1e-20` to
  `1e120`: it fits `1e-10` to `1e100` and refuses `1e110` and above and
  `1e-20`, as the consequences state.

Not verified here: the whole test suite on Windows and on Linux, which
is run before the record reaches the main branch, and branch coverage
of the repaired lines, which the next whole-suite coverage measurement
gives.

## References

- ADR-0481, ADR-0497.
- `docs/research/numerical-assurance-progress.md`.
