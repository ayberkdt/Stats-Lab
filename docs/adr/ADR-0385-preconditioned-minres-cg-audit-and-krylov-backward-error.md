# ADR-0385: Preconditioned MINRES, a CG audit and a Krylov backward error

- Status: Accepted (additive; the unpreconditioned `minres` path is unchanged bit for bit)
- Date: 2026-12-04

## Context

`linalg.minres` (ADR-0367) had no preconditioner, `conjugate_gradient` has one
(EQ-LINALG-KRY-011), and the Krylov results report `converged = True` also when
the caller's callback stopped the run. The mathematical-infrastructure plan
(document 03) asks for a symmetric preconditioned MINRES in the M-induced inner
product, a check that CG refuses non-positive curvature and a non-positive
`r'z`, an optional normwise backward error labelled as an estimate, and a
decision about the callback stop.

## Decision

### Preconditioned MINRES (derived here, EQ-LINALG-PMR-001)

Let `M = C C'` be symmetric positive definite and `P = M^-1` the operator the
caller supplies (same convention as the CG hook). Plain MINRES is not applied
to `P A`, which is generally nonsymmetric. Apply it to the symmetric system
`A~ u = b~` with `A~ = C^-1 A C^-T`, `b~ = C^-1 b`, `x = C^-T u`. Then
`b~ - A~ u = C^-1 (b - A x)`, so `||b~ - A~ u||^2 = r'(C C')^-1 r = r'P r`.

The Lanczos recurrence of `A~` from `v~_1 = C^-1 r_0 / beta_1` reads
`beta_(k+1) v~_(k+1) = A~ v~_k - alpha_k v~_k - beta_k v~_(k-1)`. Put
`q_k = C v~_k` and `z_k = C^-T v~_k`. Since `C^-T C^-1 = P`, `z_k = P q_k`.
Multiplying the recurrence by `C` gives
`beta_(k+1) q_(k+1) = A z_k - alpha_k q_k - beta_k q_(k-1)`, and
`alpha_k = v~_k' A~ v~_k = z_k' A z_k`. Unit length of `v~` means
`q'P q = 1`: `beta_1 = sqrt(r_0' P r_0)`, `beta_(k+1) = sqrt(y' P y)` for
`y = A z_k - alpha_k q_k - beta_k q_(k-1)`, and `z_(k+1) = P y / beta_(k+1)`.
The rotations and `phibar` are those of EQ-LINALG-KRY-012 (they depend only on
`alpha`, `beta`). The iterate update `x_k = x_(k-1) + phi_k w_k` with
`w_k = C^-T w~_k` uses `z_k` in place of `v_k` in the direction recursion. The
factor `C` is never formed. The recursive residual is
`|phibar_k| = ||C^-1 r_k|| = sqrt(r_k' P r_k)`. With `P = I` every line reduces
to plain MINRES.

Stopping. The recursive test is `sqrt(r'P r) <= tol sqrt(b'P b)`. The two norms
differ (`||r||_P` can differ from `||r||` by about the condition number of
`M`), so success is declared only when the true Euclidean residual satisfies
`||b - A x|| <= tol ||b||` (no slack, unlike the unpreconditioned test that
allows `10 tol`). If the recursive test fires and the true residual is too
large the run continues with the internal gate multiplied by
`min(1/2, tol ||b|| / ||b - A x||)`; each such check costs one counted product.
The drift stop `true_residual_check` is kept for the unpreconditioned path.
A non-positive or non-finite `r_0' P r_0` or `y' P y` stops with
`preconditioner_breakdown` (not converged; raises with `raise_on_breakdown`).
The preconditioner's symmetry is probed like the operator's. `residual_norm`
and the history are the `P`-norm estimates, `true_residual_norm` the Euclidean
residual. The result is a `PreconditionedKrylovResult` with the count of
applications of `P`.

### CG audit (no source change)

`conjugate_gradient` already stops with `breakdown` when `p'Ap <= 0` (the test is
`curvature <= 0.0`, so a negative or exactly zero curvature is refused, a tiny
positive one from rounding is accepted) and with `preconditioner_breakdown`
when `r'Pr <= 0` or non-finite; neither is in the converged set. Tests pin
these on `[[0,1],[1,0]]` (`b = (2,3)`: the second curvature is negative in
exact arithmetic), `b = (1,-1)` (first curvature `-2`), `diag(1,-1)` with
`b = (1,1)` (curvature exactly 0), a preconditioner `diag(1,-1)` and the zero
preconditioner. No result on SPD problems changed because CG was not edited.

### Callback stop

`converged = True` for the reason `callback` is existing behaviour and is kept.
`KrylovResult` gets two read-only properties (no new field, so `repr`,
`dataclasses.fields` and equality are unchanged): `stopped_by_callback` and
`status`, which maps the stop reasons to the plan's status strings:
criterion-based reasons to `converged`, `callback` to `cancelled`,
`max_iterations`, `stagnation` and `true_residual_check` to `stagnation`,
`breakdown` and `preconditioner_breakdown` to `breakdown`, any other reason to
`unsupported`. The mapping of `true_residual_check` is this ADR's choice (the
plan's list has no drift status).

### Backward error (EQ-LINALG-PMR-002)

`normwise_backward_error(operator, b, x, operator_norm=None, ...)` returns
`eta = ||b - A x|| / (||A|| ||x|| + ||b||)` with the residual computed from the
operator. `||A||_2` is given or estimated by `power_iteration`, a lower bound,
so `eta` is an estimate that leans high (`operator_norm_source` says which). A
zero denominator gives 0 (it forces `b = 0`, `A x = 0`). The formula is
classical and was not read here; the cited key is the standard reference.

## Consequences

Existing calls and results are unchanged (a frozen copy of the base `minres`
is compared repr for repr on ten cases). New public names: `normwise_backward_error`,
`BackwardErrorEstimate`, the `preconditioner` keyword of `minres`, and the
`status` and `stopped_by_callback` properties. Not done: a preconditioned
MINRES-QLP, a flexible variant, a backward-error argument in the solvers
themselves, and a `Preconditioner` declaration of SPD-ness (the symmetry probe
cannot certify positive definiteness; a bad `P` is caught only when a
product is non-positive).

References: [EQ-LINALG-KRY-012], [EQ-LINALG-PMR-001], [EQ-LINALG-PMR-002],
[REF-LANCZOS-1950], [REF-HIGHAM-2002] (cited, not read).

## Verification evidence

Commands run at the repository root (base 63c6e0a5):

- `PYTHONPATH="src;tests" python -m pytest tests/test_linalg_minres_preconditioned.py -q -p no:cacheprovider`: 31 passed.
- The same module under Python 3.11 with `python -m unittest`: see the notes of the package for the outcome.
- Deliberate mutants (direction with `v` instead of `z`, `alpha` with `v`, `beta` without the root, no true-residual confirmation, `z` never updated) each fail at least one test (1 to 12 failures).
