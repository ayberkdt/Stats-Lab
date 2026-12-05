# ADR-0442: The polar retraction on the Stiefel manifold and a Riemannian L-BFGS with transported memory

- Status: Accepted (one new experimental module; additions to `numerics.optimize.manifold.embedded`; no existing function changes)
- Date: 2026-12-05

## Context

The Stiefel manifold of `numerics.optimize.manifold.embedded` has the QR retraction only
(ADR-0420). Document 09 lists the polar retraction as optional and asks for a
quasi-Newton method with a stated vector transport as a follow-up of the
steepest descent, conjugate gradient and trust-region methods (ADR-0420,
ADR-0425). The conjugate gradient already transports its old gradient and
direction by the projection transport and states that this is a vector
transport, not parallel transport.

## Decision

1. **Polar retraction** (EQ-OPT-RIEM-011). `Stiefel.polar_retract(x, v)`
   returns `A (A'A)^(-1/2)` for `A = X + V`, computed from the symmetric
   eigendecomposition of the `p x p` matrix `A'A`. `PolarStiefel` is a
   `Stiefel` whose `retract` is this map (`name == "stiefel_polar"`), so every
   existing optimizer can use it. `Stiefel.retract` keeps the QR retraction.
   Labelled a retraction, not the exponential map: `R_X(0) = X` and, since
   `A'A = I + t^2 V'V` for the step `t V` (derived here from `X'V + V'X = 0`),
   `(A'A)^(-1/2) = I - t^2 V'V/2 + O(t^4)` and `R_X(tV) = X + tV + O(t^2)`.
   For `p = 1` it equals the sphere retraction; for `p > 1` it differs from QR.
   Second order (derived here): `R_X(tV) = X + tV - t^2 X V'V/2 + O(t^3)` and
   the `t^2` term lies in the normal space `{X S : S symmetric}`, so the polar
   retraction is a second-order retraction for the embedded metric; the test
   checks the limit `||X V'V||_F / 2` of `||R_X(tV) - X - tV|| / t^2` and that
   the tangent part of the `t^2` term vanishes. A numerically rank-deficient `A`
   (smallest eigenvalue of `A'A` at most `1e-13` of the largest) raises
   `ValueError`, as the QR retraction does. Accuracy (corrected after review):
   forming `A'A` squares the condition number, so the orthogonality error of
   the Gram route is about `eps lambda_max/lambda_min` of `A'A`; for a tangent
   `V` that is `eps (1 + s_max^2)/(1 + s_min^2)`, a few `eps` for a step of
   length one but large for a long tangent step (measured: `1e-9` at
   `||V|| = 1e4`, `1e-6` at `1e5`, `4e-4` at `3e6`, on `X = [e1 e2] Q`,
   `V = b e3 e1' Q`). Up to three Newton-Schulz steps `Z <- Z (3I - Z'Z)/2`
   follow (the orthogonality error `e` becomes about `1.5 e^2`), and a result
   whose residual still exceeds the tolerance of the manifold is refused, so a
   returned point always passes `check_point`. After the correction the
   difference to the closed-form factor is `2e-16` at `b = 1e2`, `4e-13` at
   `1e4`, `3e-12` at `1e5` and `1e-11` at `3e6` (the orthogonality residual is
   below `1e-12` in all four).
2. **Riemannian L-BFGS** (EQ-OPT-RIEM-012), `numerics.optimize.riemannian_lbfgs`.
   `riemannian_lbfgs(manifold, objective, gradient, x0, ...)` returns
   `RiemannianLBFGSResult`, a subclass of `RiemannianResult` (same fields,
   `algorithm == "lbfgs"`, `resets` the number of memory clearings) with the
   memory length, the transport class name, and the counters `pairs_stored`,
   `pairs_skipped`, `pairs_dropped`, `pairs_transported`, `memory_resets` and
   `final_pairs`. Status values `converged`, `max_iterations`,
   `budget_exhausted` (optional `max_evaluations`, tested between iterations),
   `stagnation`, `nonfinite`. The direction is `-H g` by the two-loop recursion
   with `gamma = <s,y>/<y,y>` of the newest stored pair (after a skipped pair this is a transported older pair), by the existing `numerics.optimize.unconstrained.lbfgs.two_loop_direction` (EQ-OPT-LBFGS-001), which uses the ambient dot product: this is the metric of every manifold of `numerics.optimize.manifold.embedded`, and the run is refused (`ValueError`) if `manifold.inner` differs from the dot product at the start (a private metric-generic copy of the recursion, present in the first version, was removed); the
   step is an Armijo backtracking along the retraction (the helper of
   `riemannian.py`, read-only reuse), first trial `t = 1` for a quasi-Newton
   direction and a metric length `initial_step` for steepest descent.
3. **Transport of the memory.** After an accepted step `x -> x+`, with the
   manifold's vector transport `T` (the projection `Pi_{x+}` for the embedded
   manifolds of the package): `s = T(t d)`, `y = g+ - T(g)`, and every stored
   pair is transported to `x+`. **The curvature condition `<s,y> > c ||s|| ||y||`
   (`c = curvature_threshold`, default `1e-8`) is tested for every new pair and
   again for every transported pair**: a new pair that fails is skipped, a
   stored pair that fails after the transport is dropped, both are counted. If
   the quasi-Newton direction is not a descent direction
   (`<g,d> >= -1e-10 ||g|| ||d||`) or the Armijo search along it fails, the
   memory is cleared and steepest descent is used (`memory_resets`). Because
   every stored pair has `<s,y> > 0`, the two-loop matrix is positive definite
   and the first cause can arise from rounding only: a wrong transport does
   not show in `memory_resets` (the wrong-sign run below has zero resets); it
   shows in `check_vector_transport` and as stagnation.
4. **`check_vector_transport`** tests what the update relies on: the transport
   to the same point is the identity on a tangent vector, the image of
   `T_{x -> R_x(v)}` is tangent, the map is linear; it reports the norm ratio
   (the projection transport is not an isometry, so a ratio below one is
   expected) and a small-step scan. It does not test isometry or agreement
   with the differentiated retraction, which the projection transport does not
   have. A zero `w1` is refused with `ValueError` (the norm ratio is undefined).
5. **Source and hypotheses.** The method follows the Riemannian BFGS family of
   Huang, Gallivan and Absil (SIAM J. Optim. 25(3), 2015). **That paper was not
   read in this work** (no web access; no copy in the repository); it is cited
   from its title and the idea, and no bibliography key is added. Its
   convergence hypotheses (as far as they are known to the authors of this
   record, not verified against the text) concern the retraction, an
   isometric or retraction-compatible vector transport and a Wolfe-type line
   search. The implementation meets what it can check: tangent-valued and
   linear transport with the identity at zero, the curvature condition per
   pair, a descent test and the Armijo condition. It does not use an isometric
   transport (projection transport) and does not enforce the Wolfe conditions,
   so **no convergence theorem is claimed**; `converged` is first-order
   stationarity (tangent gradient norm within tolerance) of the run. The
   Euclidean two-loop recursion is cited as classical, not read
   ([REF-NOCEDAL-WRIGHT-2006, Section 7.2]), and is checked here against the
   explicit BFGS matrix in exact arithmetic.
6. **Registration.** `numerics.optimize.riemannian_lbfgs` is registered
   experimental; `PolarStiefel`, `RiemannianLBFGSResult`, `VectorTransportCheck`,
   `check_vector_transport` and `riemannian_lbfgs` are exported from
   `uncertis.numerics.optimize` (no name collision in any other package `__init__`);
   `numerics.optimize.manifold.embedded` keeps its stability label.

## Consequences

- Reference scope, pure Python; the timings of the tests are not a speed claim.
- With an Armijo-only search nothing guarantees `<s,y> > 0`. On the diagonal
  Brockett and Rayleigh fixtures no pair was skipped or dropped; on the
  non-diagonal Brockett fixture below pairs fail the curvature condition
  naturally (one skipped pair with each retraction), so the skip path is
  covered without the threshold trick (which is also tested). The drop path
  after a transport is covered only by the mutants and by the pair-accounting
  identity, not by an observed natural drop.
- A wrong transport is detectable (`check_vector_transport`) and harmful: the
  negated transport stagnates after 46 iterations on the Rayleigh fixture at
  `|f - f*| = 0.82` (below), with no memory reset, skipped or dropped pair.
- Not covered: a Wolfe line search, an isometric transport (parallel transport,
  or the differentiated polar retraction), a Hessian-based initial matrix,
  `ProductManifold` fixtures, the SPD manifold, and any convergence rate.
- The polar retraction is not used to change the default retraction of
  `Stiefel`.

## Verification evidence

Commands run at the repository root (base 9d3ca1af) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_riemannian_lbfgs.py`: 27 tests passing.
  Polar retraction: `R_X(0) = X`; a rotation block in closed form
  (`A / sqrt(1 + a^2)`, error below `1e-14`); equality with a Newton-Schulz
  polar iteration (below `1e-12`), `Z'A` symmetric with positive leading
  minors, no sampled orthonormal matrix closer to `A`; equality with the thin
  SVD factor `U V'` when NumPy is present; the second-order ratio
  `||R(tV) - X - tV||/t^2` is 6.816 at `t = 1e-2` and 6.818 at `t = 1e-3`, and
  `check_retraction` gives slope 1.992; `p = 1` equals the sphere retraction
  and differs from the exponential map by more than `0.05` at a unit step; for
  `p = 3` it differs from QR by more than `1e-3`; `X + V = 0` is refused.
  Two-loop recursion equal to the explicit BFGS matrix built in `Fraction`
  (three pairs, `n = 5`, difference below `1e-12`) and the secant equation
  `H y = s`. Spy on the recursion over a full run: every pair handed to it is
  tangent at the current iterate and has positive curvature. Rayleigh quotient
  of the path-graph Laplacian: `n = 50`, converged in 161 iterations (169
  objective evaluations), `lambda_1 = 2 - 2 cos(pi/51)` to `1.6e-16`, overlap
  with `sin(pi j/(n+1))` above `1 - 1e-10`; `diag(1,2,5)` gives `+-e1`.
  Brockett cost `tr(X'AXN)`, `A = diag(1..8)`, `N = diag(1,2,3)`, on `St(8,3)`:
  optimum `1*3 + 2*2 + 3*1 = 10` (closed form), reached to `1e-9` from three
  seeds through the QR retraction (51 to 61 iterations) and through the polar
  retraction (52 to 62 iterations), each column on the expected unit vector.
  Comparison with `riemannian_conjugate_gradient`. Counting rule: the cost of
  a run is `objective_evaluations + gradient_evaluations`; the conjugate
  gradient is run with the largest iteration limit that fits the cost of the
  converged L-BFGS run. Rayleigh `n = 40`: L-BFGS converged in 114 iterations
  (120 objective, 115 gradient calls, cost 235, gradient norm `8.5e-9`); the
  conjugate gradient needs 113 iterations (196 objective, 114 gradient calls)
  to converge, and at the equal cost 235 it reaches 79 iterations (153 + 80
  calls) with gradient norm `8.3e-7`, a ratio of 98 (under the objective-only
  rule it would be 7.2e3, which came from the extra objective call the
  conjugate gradient makes per iteration for its interpolation trial, not from
  the memory). The ratio under the stated rule is not a large margin, so the
  test reports the runs and asserts validity only. Diagonal Brockett
  (`St(8,3)`, cost f + g): L-BFGS 120 to 139, conjugate gradient 228 to 531.
  Non-diagonal Brockett `tr(X'AXN)`, `A = Q diag(0.5, 1.25, 2, 3, 4.5, 6, 9) Q'`
  (`Q` a fixed random orthogonal matrix), `N = diag(1, 3)` on `St(7,2)`,
  optimum `3 * 0.5 + 1 * 1.25 = 2.75` (von Neumann, closed form): L-BFGS
  reaches it (error below `2e-15`) with one naturally skipped pair, at cost 89
  (QR) and 90 (polar); the conjugate gradient needs 166 and 205. The test
  asserts a factor of 1.5.
- Transport mutant: the transport with the wrong sign (a subclass in the test)
  is flagged by `check_vector_transport` (identity error above `0.1`), and
  L-BFGS with it stagnates (46 iterations, final value error `0.82` on the
  Rayleigh fixture; on the Brockett fixture 47, 300 and 203 iterations against
  57, 61 and 51, final value errors 8.5, 5.5 and 7.6 above the optimum).
- Source mutants run on a copy of `src/` (kept out of the commit): the sign of
  `y` in `y = g - T g_old`, the sign of `s`, the omission of the transport of
  the old pairs, the sign in the first loop of the recursion, the removal of
  the curvature test, and, in the polar retraction, a missing and an inverted
  square root. The result of each run is in the notes of the package.
- Review fixes (second commit): the long-step polar cases, the zero-vector and
  missing-transport refusals, the second-order limit `||X V'V||_F / 2` and the
  natural-skip fixture were added to the same test file (27 tests); the mutants
  were rerun (notes).
- `python -m ruff check` and `ruff format --check` on the two new files and the
  edited ones, `python -m mypy --strict` on `riemannian_lbfgs.py` and
  `manifolds.py`: clean.
