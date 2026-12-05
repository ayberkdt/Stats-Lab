# ADR-0384: Restarted GMRES with right and flexible preconditioning

- Status: Accepted (one new module, registered as experimental; no existing function changes)
- Date: 2026-12-04

## Context

The Krylov solvers of `uncertis.numerics.linalg` cover symmetric positive-definite systems
(`conjugate_gradient`, with an optional preconditioner), symmetric indefinite systems
(`minres`) and least squares (`cgls`, `lsqr`, `lsmr`). A general square nonsymmetric
system had no solver other than the dense LU. A search of `src`, `tests` and `docs/adr` at
the base commit for `gmres`, `fgmres`, `bicgstab` and `qmr` (whole words, case
insensitive) and of `src` for `arnoldi` found no hit. The fixture MI-09 (non-normal 3x3
system) and the nonsymmetric part of MI-11 (convection-diffusion, scaling by 1e+-100,
zero and invalid preconditioner, restart reproducibility) could therefore not be run.

The recurrences below were derived here. The published papers on the method (Saad and
Schultz for GMRES, Saad for the flexible variant) were NOT read, so the module claims
the property it computes (the minimum-residual iterate over a Krylov space) and no
equivalence with a published implementation, the same stance as ADR-0367 for `minres`.
The Arnoldi process and Givens rotations are cited as classical material of
[REF-GOLUB-VANLOAN-2013] (Chapter 10, classical, not read in this work). No new
bibliography key is added.

## Decision

`uncertis.numerics.linalg.gmres(operator, data, *, initial, tolerance=1e-8, atol=0.0, restart,
max_iterations, preconditioner, flexible=False, reorthogonalize=False,
stagnation_tolerance=1e-12, callback)` in the new module `numerics/linalg/gmres.py`, returning the
frozen dataclass `GMRESResult`, a subclass of the existing `KrylovResult` (all new fields
have defaults, so positional construction of `KrylovResult` is untouched). The module
imports the private vector helpers of `krylov` (as `minres` does), wraps the operator and
the preconditioner in `CountingOperator`, and uses only `matvec` (the transpose is never
applied). `krylov.py`, `minres.py` and `preconditioners.py` are unchanged.

1. **Residual identity** (EQ-LINALG-GMRES-001, derived here). Let `P` be the right
   preconditioner (`P = I` if none), `beta = ||r_0||`, `v_1 = r_0 / beta`. The Arnoldi
   process with modified Gram-Schmidt gives `A P V_j = V_(j+1) H_j`, `V_(j+1)` with
   orthonormal columns and `H_j` upper Hessenberg of size `(j+1) x j`. For
   `x = x_0 + P V_j y`: `b - A x = r_0 - A P V_j y = V_(j+1) (beta e_1 - H_j y)`, so
   `||b - A x|| = ||beta e_1 - H_j y||` exactly. The minimized quantity is therefore the
   unpreconditioned residual and the stopping test needs no conversion.
2. **Least squares by rotations, no normal equations.** Each new column of `H` is
   rotated by the stored rotations, then by a new rotation `(c, s)` with
   `c = a / hypot(a, h)`, `s = h / hypot(a, h)` that annihilates the subdiagonal
   entry; the right-hand side `g = beta e_1` is rotated in step, `g_(j+1) = -s g_j`,
   `g_j <- c g_j`. Then `||r_j|| = |g_(j+1)|` (the recurrence estimate) and
   `y = R^-1 g(1:j)` by back substitution. A column whose rotated pivot is at most
   `8 eps` times the norm of the unrotated column is rejected as singular. Before this
   guard, `A = [[1,0],[0,0]]`, `b = (1,1)` produced an iterate of size 4.2e15 (the second
   Hessenberg pivot was rounding noise); with the guard the iterate of step one,
   `(1, 1)`, is kept (stop reason `"breakdown"`, status `"singular"`). A rejected
   step still applied `A` (and `P`); such products are reported in `rejected_steps`.
3. **Happy breakdown.** `h_(j+1,j)` at most `16 eps` times the norm of `A P v_j` before
   orthogonalization ends the cycle. Then `A P V_j = V_j H_j` with `H_j` square and the
   residual is `V_j (beta e_1 - H_j y)`: it vanishes in exact arithmetic if `H_j` is
   nonsingular, and in general only when `beta e_1` lies in the range of `H_j`. The run
   counts the breakdown as success only if the TRUE residual `b - A x` of the new
   iterate, recomputed with one counted product, meets
   `||r|| <= max(atol, tolerance ||b||)`. Otherwise (and likewise after a rejected
   singular pivot) only the cycle ends: the accepted steps are kept and the next cycle
   restarts from the true residual, an iterative refinement. In floating point the
   n-th Arnoldi step of an n x n system is always flagged as a breakdown, and one
   restart then often removes a rounding-level miss (`diag(1, 1e-12)`, the 1e-12
   diagonal with `reorthogonalize=True`, MI-09 at tolerance 1e-30). The run stops with
   `"breakdown"` (status `"breakdown"` or `"singular"`) only when a cycle accepts no
   step, and with `"stagnation"` when cycles accept steps but the true residual stops
   falling. A zero target (`tolerance = 0 = atol`, or `b = 0` with a nonzero start) is
   met only by an exactly zero residual; reaching rounding level ends as
   `"stagnation"` or `"max_iterations"`, never as success or breakdown.
4. **Restart and stagnation.** The residual norm at the end of a cycle is at most the
   one at its start in exact arithmetic (`y = 0` is feasible), with equality exactly
   when `y = 0` is optimal, that is when `H_m' e_1 = 0`, the first row of `H_m` (the
   products `v_1' A P v_k`). For `m = 1` and `P = I` this is `r_0' A r_0 = 0`; a plane
   rotation `A = [[0,1],[-1,0]]` with `b = (1,0)` is the example. GMRES(1) makes no
   progress there while GMRES(2) solves it in two steps. The run stops with
   `"stagnation"` when the true residual of a cycle is not below
   `(1 - stagnation_tolerance)` times that of the previous cycle, and returns the best
   iterate; this is a heuristic signal and says so.
5. **Flexible variant.** With `z_i = P_i v_i` stored, `A Z_j = V_(j+1) H_j` holds for any
   sequence `P_i`, and `x = x_0 + Z_j y` has the same residual identity. The ordinary
   form forms `P (V_j y)` at the end of a cycle, which is the same vector only when `P`
   is the same at every application; the module therefore applies `P` once per cycle at
   the end (ordinary) or stores `Z_j` (`flexible=True`, one more vector basis).
6. **Result and statuses.** `iterations = inner_steps` (Arnoldi steps), `restart_cycles`
   (cycles started), `restart_residuals` (true residual at every cycle start and at
   termination), `preconditioner_applications`, `happy_breakdown`, `flexible`, and a
   `status` from the vocabulary of document 01: `converged` (reasons `zero_rhs`,
   `exact`, `residual_tolerance`), `max_iterations` (the inner-step budget is a budget,
   not a separate `budget_exhausted`), `stagnation`, `breakdown`, `singular`,
   `nonfinite` (a Hessenberg entry overflowed) and `cancelled`. Only `converged` is
   success. `residual_norm`, `true_residual_norm` and `augmented_residual_norm` are the
   same recomputed true residual; `normal_residual_norm` is `nan` (it would need the
   transpose). The products with `A` equal `inner_steps + rejected_steps +
   len(restart_residuals)`; the products with `P` equal the applied Arnoldi products
   (accepted plus rejected) plus, without `flexible`, one per cycle that accepted a step.
7. **Callback.** The callback is called after each cycle with the total steps, the
   iterate and its true residual. Returning `True` ends the run as
   `stop_reason = "callback"`, `status = "cancelled"`, `converged = False` unless the
   criterion is already met. This differs from the older solvers, where a callback stop
   counts as converged; those are not changed here (the question is open for them).
8. **Refusals.** A non-square operator, a preconditioner of another shape, a
   non-finite input or operator or preconditioner output (`ValueError` from the operator
   layer), `restart` or `max_iterations` that is not a positive `int`, a negative
   tolerance, `stagnation_tolerance >= 1`, a non-bool flag.

## Consequences

- Not covered, stated as such: left preconditioning (the residual would be
  preconditioned; the spec requires checking the true residual first, which the right
  form gives for free); GMRES with deflated restarting; BiCGStab and QMR; complex
  arithmetic; comparison with SciPy `gmres` (not run, the maxiter semantics differ and an
  optional comparison is never the oracle); the performance study of document 03 (no
  timing was measured, only operator counts); the published algorithm's guarantees and
  the papers' conventions (unread).
- The `"singular"` guard and the happy-breakdown threshold are choices of this module
  (`8 eps` and `16 eps`), not published constants. The rejection ends one cycle only: a
  badly scaled system such as `diag(1, 1e-16)` or `A = I` with `P = diag(1, 1e-16)` is
  solved by the restart; a system that is singular in every cycle ends as `"singular"`.
- MGS loses orthogonality on ill-conditioned problems; `reorthogonalize=True` adds one
  full second pass (twice the inner products, same operator counts). Its benefit was not
  measured beyond the tests of the ill-conditioned diagonal (conditioning `1e12`), which
  check that the reported residual is the true one, not that the pass is needed.
- Memory is `O(n m)` (`O(2 n m)` flexible); a restart of 30 on `n = 10^5` stores about
  `3.1e6` floats of basis.

## Verification evidence

Commands run at the repository root (base 63c6e0a5) with `PYTHONPATH="src;tests"`.

- `python -m unittest tests/test_linalg_gmres.py`: 48 tests (1 skipped, the slow tier),
  OK on Python 3.12; with `UNCERTIS_SLOW=1` 48 tests OK; the 3.11.15 interpreter of
  earlier waves runs it OK as well. The fast tier finishes in about 2 s, the slow tier
  (n = 100000) in about 9 s.
- MI-09 against `Fraction` routes written in the test: elimination gives `(1, 2, 3)`;
  full GMRES ends in 3 steps with a happy breakdown and 5 operator products (3 steps
  and 2 true residuals); the iterate after 1 and 2 steps has the residual norm of the
  exact minimizer over `K_k(A, b)` (normal equations in rational arithmetic) to 1e-10
  relative; GMRES(1) with 3 steps does not converge (residual 27.86 against the
  38.39 start) where GMRES(3) with 3 steps does; the plane rotation stagnates exactly
  under GMRES(1) and is solved by GMRES(2) to `(0, 1)`.
- MI-11 nonsymmetric parts: convection-diffusion (central differences, cell Peclet
  number 1) against rational elimination for n = 7; scaling of `A` and `b` by 1e+100
  and 1e-100 (same iteration count, solutions equal to 1e-9 relative) and of `b`
  alone; a zero preconditioner ends as `breakdown` with the zero iterate; wrong-shape
  and non-finite preconditioners are refused; an exact inverse of a nearby matrix
  reduces the steps (reported residual equals the one recomputed in rational
  arithmetic); a changing preconditioner (three different approximate inverses used in turn,
  not multiples of one matrix): the ordinary form stagnates (best iterate the start,
  residual 6.76) while `flexible=True` converges in 24 steps to a true residual of
  2.1e-14, and a 4-step flexible iterate equals the exact minimizer over `span(Z)` from a
  rational Gram-Schmidt oracle; a restarted (2 cycles of 2 steps) right-preconditioned
  iterate with a nonsymmetric `P` equals the exact rational iterate (1e-13);
  restarts after breakdown: `diag(1,1e-12)`, `[[1,1e6],[0,1]]`, the 1e-12 diagonal
  with `reorthogonalize=True`, MI-09 at tolerance 1e-30, `diag(1,1e-16)` and `A = I` with
  `P = diag(1,1e-16)` all converge; genuinely singular systems keep their status; restart reproducibility (two cycles of 4 steps equal one
  restart from the first, bit for bit).
- Matrix-free: n = 10^4, restart 12, tridiagonal nonsymmetric operator, no transpose
  (the callback raises if called), `materialize` patched to fail, forward error at most
  half the true residual (`||A^-1||_2 <= 1/2` by diagonal dominance, derived in the
  test); n = 10^5 in the slow tier.
- Negative controls (mutants of `gmres.py`, kept out of the commit, each run against
  the test module): wrong Givens sign gives 29 failures (subtests counted); skipping the
  back-mapping through the preconditioner 4; counting a breakdown as success 5; the
  flexible option using the unpreconditioned basis 2; omitting the first Gram-Schmidt
  projection 24; reporting the recurrence estimate as the residual 7; making a breakdown
  or singular cycle end the run again (the earlier behaviour) 7.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py tests/test_math_reference.py
  tests/test_oracle_registry.py tests/test_linalg_gmres.py -q -p no:cacheprovider`:
  130 passed, 1 skipped (the slow tier), 7753 subtests passed. `ruff check` and `ruff
  format --check` on the new files and `mypy --strict` on `numerics/linalg/gmres.py`: clean.
