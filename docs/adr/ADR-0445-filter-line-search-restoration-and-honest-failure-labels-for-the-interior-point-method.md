# ADR-0445: Filter line search, feasibility restoration and honest failure labels for the interior-point method

- Status: Accepted (one new experimental module; an opt-in route in `minimize_interior_point`; one label fix in existing behaviour)
- Date: 2026-12-05

## Context

`minimize_interior_point` (ADR-0421) globalizes with an l1 merit function and
has no restoration phase (row MR-06-03 of the ledger: "no restoration phase, no
second-order correction and no filter"). From an infeasible start the merit
line search can stall: on the three-variable problem below, started at
`(-2, 3, 1)`, the default route ends in `stagnation` at about
`(-1.04, 5e-10, 3e-10)` with scaled infeasibility `1.54` after 78 accepted and
155 rejected steps. Document 06 asks for an optional filter (objective versus
infeasibility) "with explicit acceptance and restoration criteria".

The ledger also records an open finding (ADR-0428 review): a run of
`minimize_interior_point` that ends in `max_iterations`, `stagnation`,
`singular` or `nonfinite` is relabelled `suspected_infeasible` when the
violation is stationary after Levenberg-Marquardt steps, without the extra
requirement that `minimize_sqp` makes (no probed direction decreases the
violation). A breakdown of the iteration could therefore be reported as
suspected infeasibility without evidence. A reproducer: `min x^2` subject to
`1 - x^2 = 0` from `x = 0` (feasible at `x = +-1`, `Jc = 0`, `c = 1`): the
violation `1/2 (1 - x^2)^2` is stationary at the value `1/2`, a local maximum
along `x`, and the run (1206 callback evaluations, `x` never moves) was
labelled `suspected_infeasible`.

## Decision

1. **Module.** `uncertis.numerics.optimize.constrained.filter_line_search` (experimental,
   exported from `uncertis.numerics.optimize`): `FilterOptions` (the margins),
   `FeasibilityFilter` (corners, acceptance, `f`/`h` classification, minimal
   step length), `restore_feasibility` and `RestorationOutcome` (damped
   Gauss-Newton restoration on a residual given as a callback),
   `FilterStatistics` and `FilterNLPResult` (a subclass of `NLPResult` that
   adds `filter_stats` and `globalization == "filter"`). The acceptance rules
   are EQ-OPT-FILTER-001 and the restoration phase is EQ-OPT-FILTER-002 in
   `docs/equation-registry.md`.
2. **Opt-in route.** `minimize_interior_point(..., globalization="merit" |
   "filter", filter_options=None)`. The default `"merit"` is the iteration of
   ADR-0421 unchanged (the same loop and the same code under the same
   conditions; see Verification). With `"filter"` the pair
   `(theta, phi) = (||T c||_1 + ||T (g + s)||_1, omega f - mu sum log s)`
   replaces the merit value: a trial is acceptable if no corner of the filter
   dominates it, and is an `f` step (switching condition and Armijo decrease
   of `phi`) or an `h` step (sufficient decrease of `theta` or `phi`; the
   filter gains the margin corner). The filter is emptied when `mu` changes.
   The line search stops at the minimal step length of EQ-OPT-FILTER-001 (the
   linear model's bound; floor `1e-10`). If it fails at an iterate with
   `theta > 0` the restoration phase runs from the last valid iterate: damped
   Gauss-Newton steps on `1/2 ||(T c, [T g]_+)||^2`, slacks re-initialised,
   exit at the first point with `theta <= 0.9 theta_k` that the filter
   accepts; then `nu = mu / s` and `lambda` is re-estimated by least squares.
   A restoration that ends at a stationary violation, exhausts its steps or
   cannot reduce the violation ends the run with `stagnation`. At a feasible
   iterate a failed line search follows the old path (dual reset, then
   `stagnation`). Counts (`f`/`h` steps, augmentations, resets, rejections by
   the filter and by the conditions, restoration entries, exits, failures,
   Gauss-Newton steps and rejections) are in `FilterNLPResult.filter_stats`.
3. **Failure labels.** For both globalizations: a run that ends in
   `max_iterations`, `stagnation`, `singular` or `nonfinite` keeps that
   status. It becomes `infeasible_certified` (an exactly verified Farkas
   vector, unchanged) or `suspected_infeasible` only on evidence: a compensated
   Farkas vector (unchanged), or a violation that is stationary at a positive
   value AND that no probed direction decreases at that stationary point. The
   stationary point is the END POINT of up to 200 Levenberg-Marquardt steps on
   the violation (`_violation_stationary_point`), not the last iterate, which
   can be far from it; the probes (the test that `minimize_sqp` also uses, now
   `_no_probe_decreases` in `interior_point.py`, imported by `sqp`) run there,
   and the message names the point. In the filter route a restoration that
   ends stationary supplies the starting point of those steps. A stationary
   violation that a probe decreases is written into the message and does not
   change the status. The same wiring is used by `minimize_sqp`. `singular` keeps its name (the factorization found no
   shift that gives the inertia): it is in the vocabulary of
   `core.solver_status` and in the documented statuses of `NLPResult`;
   `breakdown` stays the name used by `minimize_sqp`.
4. **Sources.** Waechter and Biegler 2006 (the paper named by document 06)
   and Fletcher and Leyffer were NOT read for this work (no file or page was
   obtained); nothing here claims to reproduce their algorithms, constants or
   theory. The structure of a filter line search (corners, switching
   condition, restoration) is classical, not read. Every formula used is
   written out in EQ-OPT-FILTER-001 and EQ-OPT-FILTER-002; the minimal step
   length is derived there from the linear model ("derived here"); the
   restoration exit rule and the default margins are design choices made here. The
   problem of Waechter and Biegler (2000) used as the main fixture is stated
   as recalled, NOT verified against the paper; the tests rely only on
   properties derived from the statement itself (below), so a misremembered
   statement would still be a valid test problem but not necessarily theirs.

## Consequences

- Reference scope: dense, pure Python. No second-order correction; no
  restoration with its own barrier problem or a proximal term; no restoration
  on the slack variables; no convergence theorem (the method is a heuristic
  globalization with checked acceptance rules). `converged` is still decided
  only on the original KKT residual.
- The default route's outcome on the three-variable problem is recorded, not
  fixed: it stagnates (see Verification). The filter route solves it from the
  four starts tried; this is not a statement about all starts.
- Runs that end in a failure status and have an infeasibility above the
  threshold now run the probes (extra evaluations) and carry the new message.
  Over 90 default-route runs (23 fixture and hand-built problems and 60 random
  ones) the base tree and this tree agree exactly on 62; 28 differ only in the
  label path (evaluations and message), and in one of them the status changes:
  the feasible circle from `x = 0`, `suspected_infeasible` to
  `max_iterations`. Iterates, step counts and multipliers are the same in all
  90.
- The previously mislabelled feasible problem now ends as `max_iterations`
  (default; the iteration does not move from `x = 0`, a defect of the
  iteration that this change does not touch) or `stagnation` (filter).
- The first version of this change probed the last iterate while the
  stationarity was decided at the end of the Levenberg-Marquardt steps. At an
  iterate that those steps move away from, a probe in the descent direction
  always decreases the violation, so genuine evidence (for example `min x^2`
  with `x + 1 <= 0` not declared linear and the bound `x >= 0`: infeasible,
  violation minimum `1/4` at `x = -1/2`) was discarded and the message said the
  opposite of the truth. The probe now runs at the end point (regression tests
  `EvidencePointTests`, also for `minimize_sqp`, which had the same wiring and
  the same false message since ADR-0428). The probe length `1e-3 (1 + ||x||_inf)`
  remains a coarse test of a local minimizer.
- The statement of the three-variable problem is recalled and is not verified
  against the paper that is said to contain it; no claim in this record depends
  on it being that example.
- A restoration resets `nu = mu / s` (a dual reset that `dual_resets` does not
  count) and re-estimates `lambda` by least squares.
- An A/B run that adds the entry iterate to the filter at the start of every
  restoration gave identical results on 120 random problems (1376 accepted steps
  and 70 restoration entries both ways, no status differs) and on the four
  starts of the three-variable problem; the code is unchanged.
- Defects fixed in existing code: `minimize_interior_point` labelled a feasible
  problem `suspected_infeasible` (circle from `x = 0`); `minimize_sqp` probed the
  last iterate instead of the end point of the Levenberg-Marquardt steps and
  printed a false message (`sqp.py`, regression tests `EvidencePointTests`).
- Out of scope and not verified: `minimize_interior_point_sparse` (it has no
  such relabelling), events or other solvers.

## Verification evidence

Commands run at the repository root (base 9d3ca1af) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_filter_line_search.py`: see the notes for the
  count. Fixtures: the filter rules by hand in `Fraction` (corner
  `(3/2, 19/4)` from `(2, 5)` with margins `1/4`, `1/8`; acceptance and
  domination; switching boundary `alpha = 1/4`; `f` and `h` classification with
  hand values; minimal step `1/64`; a scan of the linear model confirming that
  the `h` test fails below the bound and holds just above it); restoration on
  `c = x1 + x2 - 1` from `(3, 3)` and from `(3, 2)` (the damped step
  `c_new = c d / (|J|^2 + d)` recomputed in `Fraction`), a stationary violation
  (`c = x^2 + 1`, `psi = 1/2` at `0`), a step budget; the three-variable
  problem `min x1` s.t. `x1^2 - x2 - 1 = 0`, `x1 - x3 - 1/2 = 0`, `x2, x3 >= 0`
  (feasible set `x1 >= 1` scanned on a rational grid; exact KKT point
  `(1, 0, 1/2)`, `lambda = (-1/2, 0)`, `nu_2 = 1/2`, checked in `Fraction`) from
  `(-2, 3, 1)`, `(-2, 3, 1/2)`, `(-2, 3, 3)` and `(-3, 2, 2)`: the filter route
  converges with 19 to 20 accepted steps, 3 restoration entries and 3 exits
  (6 or 7 Gauss-Newton steps, none rejected), 4 filter resets, KKT residual
  recomputed exactly below `5e-8`; the default route (`max_iterations=300`)
  ends in `stagnation` at `x1 = -1.0355, -1.0333, -1.0326, -1.9925`, scaled
  infeasibility `1.5355, 1.5333, 1.5326, 2.9701`, 71 to 80 accepted and 139 to
  161 rejected steps; MI-23 to MI-30 with the filter against the closed forms
  and against the default route (same status, points within `1e-5`; MI-27
  stays `infeasible_certified` with an exact certificate); a feasible problem
  that is no longer called infeasible; a real infeasibility
  (`x^2 + 1 = 0`) that still is `suspected_infeasible` with the probe
  evidence.
- Default route unchanged: 19 problems (MI-23 to MI-30 variants, the
  three-variable problem from two starts, the circle problems, a tiny row with
  `row_norm`) run on the base tree and on this tree compared field by field
  (status, point, iterations, accepted, rejected, resets, evaluations, value,
  multipliers, stop reason, message): identical except the label path (one
  run, the stationary positive violation: extra evaluations and message). The
  90-run comparison after the correction of the probe point is in Consequences.
- Negative controls (kept out of the commit): the acceptance test with `and`
  instead of `or`, the sign of `gamma_phi` in the corner, the sign test of the
  switching condition, the filter not emptied when `mu` changes, no
  augmentation, the `h` test with `and`, the restoration exit without the
  filter test, the exit without the reduction factor, and the probe replaced by
  `True` each fail at least one test of the module.
- `ruff check`, `ruff format --check` on the touched files and `mypy --strict`
  on the two source modules: clean.
