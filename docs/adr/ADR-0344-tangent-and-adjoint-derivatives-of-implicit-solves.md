# ADR-0344: Tangent and adjoint derivatives of implicit solves, with a certificate

- Status: Accepted (experimental module)
- Date: 2026-12-04

## Context

A model output is often defined by a solve, either a linear system
`A(theta) u = b(theta)` or a root of a residual `F(u, theta) = 0`. The library
had the pieces around it (`linalg.lu_solve`, forward and reverse automatic
differentiation, `inverse.pde_models.adjoint_gradient` for a specific model
class) but no function that differentiates a generic solve without
differentiating the solver, and none that refused to return a derivative at a
singular system or at an unconverged point. The wrong transpose in the adjoint
of a nonsymmetric system is a silent error (the result looks plausible), so the
check has to be part of the tests.

No source was read for this change. The formulas below are derived here; they
are the standard implicit-function results and are cited only through the
general key `REF-GRIEWANK-WALTHER-2008` (not read for this change).

## Decision

1. **New module `numerics.implicit_derivatives`** (layer 0; imports only
   `foundations`, `numerics.autodiff` and `linalg.dense`), standard library
   only. Public names, exported from `probstat.numerics`:
   `linear_implicit_tangent`, `linear_implicit_adjoint`,
   `residual_implicit_tangent`, `residual_implicit_adjoint`,
   `ImplicitTangent`, `ImplicitAdjoint`, `ImplicitCertificate`,
   `ImplicitDerivativeError`, `SingularSystemError`,
   `PrimalNotConvergedError`, `IMPLICIT_TOLERANCE`,
   `IMPLICIT_RESIDUAL_TOLERANCE` [EQ-IMPL-LIN-001], [EQ-IMPL-LIN-002],
   [EQ-IMPL-RES-001], [EQ-IMPL-RES-002], [EQ-IMPL-CERT-001]. No existing
   function, default or numerical output changes.
2. **Derivation.** Differentiating `A(theta) u(theta) = b(theta)` along a
   direction `d` gives `A du + dA u = db`, hence `du = A^-1 (db - dA u)`
   with `dA = sum_j d_j dA/dtheta_j`. For a scalar goal `q(u, theta)`,
   `dq = q_u' du + q_theta' d`. Writing `q_u' A^-1 = lambda'` with
   `A' lambda = q_u` gives `dq/dtheta_j = q_theta_j + lambda' (db_j - dA_j u)`.
   For `F(u(theta), theta) = 0` the chain rule gives `F_u du = -F_theta d`,
   and the same transposition gives `F_u' lambda = q_u` and
   `dq/dtheta = q_theta - F_theta' lambda`. The adjoint solve uses the
   transposed matrix explicitly (`linalg.transpose`), never a symmetry
   assumption.
3. **Inputs.** `A`, `b` and their parameter derivatives are matrices/vectors or
   callables of `theta`; a missing derivative means no dependence. For the
   residual form the caller supplies a converged `u` or a `solver`
   (`theta -> u`) and `F_u`, `F_theta` as callables; missing Jacobians come
   from one forward-mode pass of `F` over `(u, theta)`, and a missing goal
   gradient from forward-mode differentiation of the goal. The existing
   reverse-mode driver is not used: the Jacobians here are small dense blocks
   and one forward pass gives all columns.
4. **Certification (no silent fallback).** Every result carries an
   `ImplicitCertificate` with the scaled residuals, the tolerance and the
   number of solves. A derivative is refused when the pivot test of
   `lu_solve` fails (`SingularSystemError`; the pivot must exceed `1e-14 *
   max(1, max|A|)`), when a linear solve has a scaled normwise backward error
   above the tolerance (`SingularSystemError`), when the tangent or adjoint
   equation has a scaled residual above the tolerance
   (`ImplicitDerivativeError`), when the primal residual
   `|F|_inf / (1 + |F_u|_inf |u|_inf)` (`|b - A u|_inf / (|A|_inf |u|_inf +
   |b|_inf)` for the linear form) is above the tolerance
   (`PrimalNotConvergedError`), and on a shape mismatch, a non-finite number or
   a non-positive tolerance (`ImplicitDerivativeError`). For the residual form
   only, `allow_uncertified=True` returns the result with
   `certificate.certified == False`; singularity is never waived. The
   singularity check runs before the primal check, so a point with `F_u = 0`
   reports the singular system. The tolerances are `1e-10` (linear) and `1e-8`
   (residual); the scalings are conventions of this module, not error bounds.
5. **Known limits.** No condition number is estimated, so an ill-conditioned
   but pivot-passing matrix is accepted (a test records this). The pivot test is
   not scale free: it treats entries below about `1e-14` as zero when all
   entries are small, so the system should be scaled to order one. Each
   linear solve factorizes again (`lu_solve` does not expose a factorization);
   the certificate counts solves. There is no bound on the gradient error of
   an inexact primal solution. Constrained (KKT) systems, adaptive-step
   sensitivities and the ODE and PDE adjoints are not covered.
6. **Stability label.** Because `numerics` is a stable package and this module
   is new, `foundations.stability` gains `MODULE_STABILITY`, a mapping of
   module names to labels; `package_stability` returns the module label for the
   listed module (or a name below it) and the package label otherwise. The
   mapping `PACKAGE_STABILITY` and its test are unchanged. The module is
   `experimental`.

## Consequences

- A generic solve can be differentiated by one transposed solve per goal, with
  evidence of how well the primal and adjoint equations were satisfied.
- The adjoint of a nonsymmetric system is checked against exact fractions and a
  negative control that shows the wrong transpose fails the defining identity.
- Cost: `p` matrix-vector products per gradient and two or one factorization;
  the module is meant for small dense systems, not for large sparse or
  matrix-free solves (no operator interface yet).
- A caller that wants a gradient at an unconverged point must say so with
  `allow_uncertified=True` and read the certificate.

## Verification evidence

Commands run in the worktree with `PYTHONPATH="src;tests"`. Expected values
come from `fractions.Fraction` closed forms, an exact Gauss-Jordan
elimination in the test file, and central differences of an independent exact
(or Newton) solve; none is taken from the module.

- AF-07 scalar `F = theta u - 4`, `theta = 2`, `u = 2`: closed forms
  `du/dtheta = -4/theta^2 = -1`, `q = 2`, `lambda = 1`, `dq/dtheta = -16/theta^3
  = -2` as `Fraction`; the residual and the linear forms return exactly
  `-1.0`, `2.0`, `1.0`, `-2.0`. At `theta = 0` (any `u`) and for `A = [[0]]`
  `SingularSystemError`; at `u = 2.1` `PrimalNotConvergedError`, and with
  `allow_uncertified=True` the gradient is `-2.205` (`-2.1 * 2.1 / 2`),
  scaled primal residual `0.2 / 5.2 = 0.0384615`, `certified` false.
- Nonsymmetric `A = [[2,1],[0,3]]`, `b = (1,3)`: `u = (0, 1)`, adjoint `(1/2,
  -1/6)` (exact `A' lambda = (1, 0)`); the wrong system `A lambda = (1, 0)`
  gives `(1/2, 0)` exactly, whose defect in `<lambda, A e_j> = <q_u, e_j>` is
  `(0, 1/2)` against `(0, 0)` for the correct vector.
- Five by five nonsymmetric system with two parameters (`A = A0 + t1 A1 + t2
  A2`, `b = b0 + t1 b1 + t2 b2`, goal `sum w_i u_i^2 / 2 + t1 t2 u_0`, point
  `(3/10, -1/5)`): tangents against exact fractions to `4.2e-17`; adjoint
  gradient `(-0.68249569, -1.35932448)` against the exact tangent route to
  `8.9e-16`; against central differences of the exact solve (step `1/1000`)
  `3.8e-8` and `1.6e-6` (truncation, `O(h^2)`); the dot identity
  `<lambda, db - dA u> = <q_u, du>` to `1e-12` relative; certificate residuals
  `<= 6e-17`.
- Nonlinear two-unknown system `F = (u0^2 + u1 - t0, u0 - u1^3 + t1 u1)`,
  `theta = (2, 1)`, root from an independent Newton iteration: adjoint
  gradient `(2.6476107, -0.31090125)` against central differences of the
  re-solved goal (step `1e-5`) `5.7e-11` and `5.0e-13`, and equal to the
  tangent-route chain rule to `1e-12`; `solves` equals 1.
- Refusals tested: exactly singular, `1 + 1e-15` near-singular, `F_u = 0` at a
  root, a patched solver whose residual is large (backward-error gate), wrong
  lengths, ragged or non-square matrices, NaN, infinity, a zero tolerance, a
  wrong goal-gradient length, both or neither of `u` and `solver`.
- `python -m pytest tests/test_implicit_derivatives.py -q -p no:cacheprovider`:
  23 passed (11 subtests). Under Python 3.11.15
  (`python.exe -m unittest tests.test_implicit_derivatives`): 23 tests OK, 1
  skipped (the optional NumPy comparator, NumPy absent there).
- `python -m ruff check` and `ruff format --check` on the new files, and
  `python -m mypy --strict` on the module and `foundations/stability.py`:
  clean.
- Not checked: any published table or source (none was read), large `n`,
  sparse or matrix-free systems, and a bound on the gradient error at an
  inexact primal solution.
