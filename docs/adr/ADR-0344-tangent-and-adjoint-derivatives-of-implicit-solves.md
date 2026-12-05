# ADR-0344: Tangent and adjoint derivatives of implicit solves, with a certificate

- Status: Accepted (experimental module)
- Date: 2026-12-04

## Context

A model output is often defined by a solve, either a linear system
`A(theta) u = b(theta)` or a root of a residual `F(u, theta) = 0`. The library
had the pieces around it (`numerics.linalg.lu_solve`, forward and reverse automatic
differentiation, `inverse.forward.elliptic.adjoint_gradient` for a specific model
class) but no function that differentiates a generic solve without
differentiating the solver, and none that refused to return a derivative at a
singular system or at an unconverged point. The wrong transpose in the adjoint
of a nonsymmetric system is a silent error (the result looks plausible), so the
check has to be part of the tests.

No source was read for this change. The formulas below are derived here; they
are the standard implicit-function results and are cited only through the
general key `REF-GRIEWANK-WALTHER-2008` (not read for this change).

## Decision

1. **New module `numerics.implicit.tangent_adjoint`** (layer 0; imports only
   `core`, `numerics.autodiff.forward` and `numerics.linalg.dense`), standard library
   only. Public names, exported from `uncertis.numerics`:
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
   transposed matrix explicitly (`numerics.linalg.transpose`), never a symmetry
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
   number of solves. A derivative is refused when:
   - the pivot test of `lu_solve` fails (`SingularSystemError`; the pivot must
     exceed `1e-14 * max(1, max|A|)`);
   - a linear solve has a scaled normwise backward error above the tolerance
     (`SingularSystemError`). For the linear form the primal solve is computed
     here, so its backward error is the primal residual, and it is refused as
     `SingularSystemError`; the linear functions never raise
     `PrimalNotConvergedError`;
   - the tangent equation (`A du + dA u - db`, or `F_u du + F_theta d`,
     recomputed from the unsolved inputs) or the adjoint equation (`sum_i
     lambda_i M[i][j] - q_u[j]`, computed from the columns of the untransposed
     matrix, so a wrong transpose is caught) has a scaled residual above the
     tolerance (`ImplicitDerivativeError`);
   - for the residual form, the Newton correction `delta = F_u^-1 F(u, theta)`
     exceeds `tolerance * max(|u|_inf, u_floor)` (`PrimalNotConvergedError`).
     `delta` does not change when `F` is multiplied by a constant. `u_floor`
     (default `1e-12`) is the magnitude below which a root counts as zero; a
     caller with a root near zero in other units passes its own floor. This
     replaces a first rule (`|F| / (1 + |F_u||u|)`) that was absolute when
     `|F_u||u|` was small and certified `u = 0` for `F = theta u - 4e-9`;
   - the input has a wrong shape or a non-finite number, a goal value or goal
     gradient is unusable, `tolerance` or `u_floor` is not positive, or a
     callable `A` or `b` is given without its derivative argument, which would
     silently mean zero (`ImplicitDerivativeError`).
   For the residual form only, `allow_uncertified=True` returns the result with
   `certificate.certified == False`; singularity is never waived. The
   singularity check runs before the primal check, so a point with `F_u = 0`
   reports the singular system. The tolerances are `1e-10` (linear) and `1e-8`
   (residual); the scalings are conventions of this module, not error bounds.
5. **Known limits.** No condition number is estimated, so for the linear form
   an ill-conditioned but pivot-passing matrix is accepted (a test records
   this). The residual form's Newton-correction test is stricter in that case:
   it can refuse an accurate root when `F_u` is badly conditioned (about
   `4e9`) or when `F` is written with cancellation (`exp(u) - 1 - theta` at
   small `theta` instead of `expm1`), because rounding in `F` is amplified by
   `F_u^-1`. The pivot test is
   not scale free: it treats entries below about `1e-14` as zero when all
   entries are small, so the system should be scaled to order one. Each
   linear solve factorizes again (`lu_solve` does not expose a factorization);
   the certificate counts solves. There is no bound on the gradient error of
   an inexact primal solution. Constrained (KKT) systems, adaptive-step
   sensitivities and the ODE and PDE adjoints are not covered. A pole of a
   forward-mode function in the goal or residual raises the autodiff error
   unchanged.
6. **Stability label.** Because `numerics` is a stable package and this module
   is new, `core.stability` gains `MODULE_STABILITY`, a mapping of
   module names to labels; `package_stability` returns the module label for the
   listed module (or a name below it) and the package label otherwise. The
   mapping `PACKAGE_STABILITY` and its test are unchanged. The module is
   `experimental`.

## Consequences

- A generic solve can be differentiated by one transposed solve per goal, with
  evidence of how well the primal and adjoint equations were satisfied.
- The adjoint of a nonsymmetric system is checked against exact fractions and a
  negative control that shows the wrong transpose fails the defining identity.
- Cost: `p` matrix-vector products per gradient and two factorizations (the
  linear form: primal and derivative; the residual form: derivative and Newton
  correction);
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
  `allow_uncertified=True` the gradient is `-2.205` (`-2.1 * 2.1 / 2`), `|F| =
  0.2`, Newton correction `0.1`, relative correction `0.1 / 2.1 = 0.047619`,
  `certified` false; the residual form uses 2 solves.
- Scale regression, `F = s (theta u - 4e-9)`, `theta = 1` (root `4e-9`):
  `u = 0` and `u = 2e-9` are refused at `s = 1` and `s = 1e9`; the root
  `4e-9` is certified with tangent `-4e-9` at `s = 1, 1e9, 1e-9`; `u = 0` with
  `u_floor = 1` is accepted; a point 2.5 % off at scale `4e9` is refused.
- Nonsymmetric `A = [[2,1],[0,3]]`, `b = (1,3)`: `u = (0, 1)`, adjoint `(1/2,
  -1/6)` (exact `A' lambda = (1, 0)`); the wrong system `A lambda = (1, 0)`
  gives `(1/2, 0)` exactly, whose defect in `<lambda, A e_j> = <q_u, e_j>` is
  `(0, 1/2)` against `(0, 0)` for the correct vector. With the transpose step
  patched to return `A`, the module raises `ImplicitDerivativeError` from the
  adjoint residual (not from the solve).
- Five by five nonsymmetric system with two parameters (`A = A0 + t1 A1 + t2
  A2`, `b = b0 + t1 b1 + t2 b2`, goal `sum w_i u_i^2 / 2 + t1 t2 u_0`, point
  `(3/10, -1/5)`): largest absolute tangent error against exact fractions
  `4.2e-17` along `(1, 0)`, `1.7e-16` along `(0, 1)` and `2.2e-16` along the
  general direction `(0.7, -1.3)`; adjoint gradient `(-0.68249569,
  -1.35932448)` against the exact tangent route to `8.9e-16`; against central
  differences of the exact solve (step `1/1000`) `3.8e-8` and `1.6e-6`
  (truncation, `O(h^2)`); the dot identity `<lambda, db - dA u> = <q_u, du>` to
  `1e-12` relative; tangent, adjoint and solve residuals `<= 6e-17`.
- Nonlinear two-unknown system `F = (u0^2 + u1 - t0, u0 - u1^3 + t1 u1)`,
  `theta = (2, 1)`, root from an independent Newton iteration: adjoint
  gradient `(2.6476107, -0.31090125)` against central differences of the
  re-solved goal (step `1e-5`) `5.7e-11` and `5.0e-13`, compared to `1e-9`
  (truncation of that step is about `1e-10`); the tangent along `(0.7, -1.3)`
  is compared with the central difference of the re-solved root to the same
  bound.
- Three unknowns, two parameters, explicit `3 x 2` `F_theta` (`F = (u0^3 + t0
  u1 - 2, u1 u2 - t1 + u0, u2 + t0 t1 u0 - 1.5)`, `q = u0 u1 + t1 u2^2`,
  `theta = (0.8, 1.3)`): tangent along `(0.7, -1.3)` and both gradient
  components against Richardson-extrapolated central differences of a Newton
  re-solve with exact rational linear solves. Scan of the step for the
  tangent (largest component difference): `1.8e-10` at `h = 1e-4`, `8.3e-11`
  at `3e-5`, `5.4e-11` at `1e-5`, `1.2e-9` at `1e-6` (roundoff); plain central
  differences at `3e-5` differ by `9e-7` (large higher derivatives). The test uses
  `h = 3e-5` and the bound `5e-10`. A transposed `F_theta` is refused by
  shape; the automatic Jacobians agree with the explicit ones to `1e-12`.
- Refusals tested: exactly singular, `1 + 1e-15` near-singular, `F_u = 0` at a
  root, a patched solver whose residual is large (backward-error gate), wrong
  lengths, ragged or non-square matrices, NaN, infinity, a zero tolerance and
  a zero `u_floor`, NaN, infinite and tuple goal values, a goal gradient with
  three entries or a float, a wrong goal-gradient length, a callable `A` or
  `b` without derivatives, both or neither of `u` and `solver`.
- `package_stability` for the module entry, a name below it, the package, a
  name that only shares a prefix and another `numerics` module.
- Commands and counts: see the final message of the work package.
- Not checked: any published table or source (none was read), large `n`,
  sparse or matrix-free systems, a bound on the gradient error at an inexact
  primal solution, and a case in which the independent tangent residual
  (recomputed from the unsolved inputs) exceeds the tolerance while the solve
  passes; that branch is a guard against future changes and has no test.
