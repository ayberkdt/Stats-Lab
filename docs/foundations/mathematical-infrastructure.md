# Mathematical Infrastructure: Sparse Systems, Krylov Solvers, Constrained Optimization, Solution Derivatives and Robust Design

This guide covers the numerical layer under the optimization and design
methods. It adds sparse matrices that are operators, restarted GMRES and its
flexible variant, preconditioned MINRES with a backward-error measure, the
linear algebra of KKT systems with an equality-constrained quadratic program,
limited-memory BFGS and a projected method for boxes, a matrix-free
Levenberg-Marquardt method, manifolds with Riemannian first-order methods,
stochastic gradient descent and sample average approximation, CVaR as an
optimization form with finite-scenario ambiguity sets, robust counterparts
with the zero-failure sample size, and variable scaling with the fixtures that
check all of it (sections 1 to 11). A second wave (sections 12 to 19) adds
inequality-constrained quadratic programs by an active-set method, a
primal-dual interior-point reference solver for nonlinear programs, derivatives
of a solution with respect to its parameters, reduced functionals with adjoint
gradients, the posterior variance of a goal from Hessian products, the manifold
of symmetric positive-definite matrices with a Riemannian trust region,
incomplete-factorization and SSOR preconditioners, and sparse direct
factorization with fill-reducing orderings. Every API it introduces is
experimental. The progress of the work is recorded in the
[mathematical-infrastructure ledger](../research/math-infrastructure-progress.md).

Three limits apply throughout:

- A solver reports a status, and only `converged` (or the equivalent success
  status of the routine) is success. A budget stop, a stagnation stop and a
  callback stop are answers about the run, not about the problem.
- A local method finds a local point. Where a routine returns a certificate
  (an infeasibility certificate, a KKT report, a dual bound) it says what the
  certificate covers; where it does not, none is claimed.
- A passing fixture covers the cases that were written. The fixtures are
  computed in `tests/math_infra_oracles.py` from definitions alone (exact
  fractions, closed forms, high-precision decimals), and the ledger lists which
  of them a library routine answers and which not.

Prerequisites: the operator interface of the
[large-scale inverse problems](large-scale-inverse-problems.md) guide and the
checks against independent oracles of the
[engineering infrastructure](engineering-infrastructure.md) guide.

## 1. Sparse matrices that are operators

A matrix with a few nonzeros per row should cost memory and time in proportion
to those nonzeros, not to `m n`. `CSRMatrix` and `CSCMatrix` store the nonzeros
of an `m x n` matrix in three tuples (`indptr`, `indices`, `data`) and are
`LinearOperator` objects: they have `matvec`, `rmatvec` (the Euclidean
transpose) and `shape`, so `conjugate_gradient`, `minres`, `lsqr`, `lsmr`,
`lanczos_eigenpairs`, `CountingOperator` and the stack classes take them
unchanged. They differ from a matrix-free operator: a sparse matrix has
entries you can read (`entry`, `diagonal`, `to_triplets`), and a dense copy
exists only if you pass an explicit `max_entries`.

`from_triplets` (or `COOBuilder`, which validates each triplet when you add
it) turns `(row, column, value)` triplets into the canonical form. The order
of the triplets does not matter. A repeated position is summed from left to
right in input order, so the result does not depend on the Python version. An
exact zero that appears after summing is kept as an explicit zero by default
(`explicit_zeros="drop"` removes it). No small coefficient is ever dropped.
The constructors `CSRMatrix(...)` and `CSCMatrix(...)` accept canonical
arrays only and name the first violated invariant. `transpose()` costs
`O(nnz + m + n)`, and `A.rmatvec(y)` equals `A.transpose().matvec(y)` bit for
bit. `shift_diagonal` is an explicit `A + sigma I`, and `symmetry_report`
compares `A` with `A'` without a dense matrix. `sparse_poisson_1d`,
`sparse_poisson_2d` (a Kronecker sum) and `assemble_bar_stiffness` build the
standard test matrices. A bar with no fixed node is singular: the assembly
returns its rigid modes and never shifts the diagonal.

```python
from probstat.linalg import (
    assemble_bar_stiffness,
    conjugate_gradient,
    from_triplets,
    sparse_poisson_1d,
    sparse_poisson_2d,
)

triplets = [(0, 0, 2.0), (0, 0, 1.0), (0, 2, -1.0), (1, 1, 4.0), (2, 0, 5.0), (2, 2, 2.0)]
a = from_triplets((3, 3), triplets)
a.indptr  # (0, 2, 3, 5)
a.indices  # (0, 2, 1, 0, 2)
a.data  # (3.0, -1.0, 4.0, 5.0, 2.0)
a.matvec((1.0, 2.0, 3.0))  # (0.0, 8.0, 11.0)
a.rmatvec((1.0, 2.0, 3.0))  # (18.0, 8.0, 5.0)
a.transpose().transpose() == a  # True
a.to_csc().indices  # (0, 2, 1, 0, 2)
t = sparse_poisson_1d(100000)
t.nnz  # 299998
sparse_poisson_2d(32).nnz  # 4992
t.symmetry_report().symmetric  # True
free = assemble_bar_stiffness(4, [(0, 1), (1, 2), (2, 3)], [1.0, 2.0, 4.0])
free.singular  # True
free.rigid_modes  # ((1.0, 1.0, 1.0, 1.0),)
fixed = assemble_bar_stiffness(4, [(0, 1), (1, 2), (2, 3)], [1.0, 2.0, 4.0], fixed=[0])
fixed.singular  # False
tip = conjugate_gradient(fixed.matrix, [0.0, 0.0, 1.0], tolerance=1e-12)
tuple(round(u, 6) for u in tip.solution)  # (1.0, 1.5, 1.75)
```

The first triplet position `(0, 0)` appears twice and is summed to 3. The last
line is the series-spring result `1/k_1`, `1/k_1 + 1/k_2` and
`1/k_1 + 1/k_2 + 1/k_3` for a unit tip load. The Poisson matrix of order
100000 is built and tested without a dense copy.

## 2. Nonsymmetric systems: restarted GMRES

`gmres` solves a general square system `A x = b` using only `matvec`. Each
cycle builds an orthonormal Krylov basis by the Arnoldi process, solves the
small least-squares problem on the Hessenberg matrix with Givens rotations
(never normal equations), updates the iterate and then restarts from the TRUE
residual `b - A x`. Success means that this recomputed residual meets
`max(atol, tolerance ||b||)`: the recurrence estimate only decides when a
cycle may end. A happy breakdown or a rejected singular pivot ends the cycle,
not the run, and the run is a success only when the true residual meets the
criterion. A user callback that stops the run is `cancelled`, not converged.
Restart cycles and inner steps are counted separately (`restart_cycles`,
`inner_steps`), the operator products are counted exactly, and the
preconditioner `P ~ A^-1` acts on the right, so the minimized residual is the
unpreconditioned one. `flexible=True` stores the preconditioned vectors
(FGMRES) and is valid for a preconditioner that changes between applications.

The products with `A` equal `inner_steps + rejected_steps +
len(restart_residuals)`: the starting residual, every Arnoldi product and one
true residual per cycle. The default restart is `min(n, 30)`.

```python
from probstat.linalg import gmres

A = [[1, 10, 0], [0, 1, 10], [0, 0, 1]]
b = [21, 32, 3]
full = gmres(A, b, tolerance=1e-12)
[round(v, 6) for v in full.solution]  # [1.0, 2.0, 3.0]
full.status  # converged
full.iterations  # 3
full.counts.forward  # 5
short = gmres(A, b, restart=1, max_iterations=3)
short.status  # max_iterations
(short.restart_cycles, short.inner_steps)  # (3, 3)
rotation = [[0.0, 1.0], [-1.0, 0.0]]
gmres(rotation, [1.0, 0.0], restart=1).status  # stagnation
gmres(rotation, [1.0, 0.0], restart=2).status  # converged
```

The matrix is non-normal, and the restart length is a memory choice with a
price in operator products. The figure runs `gmres` on a central-difference
convection-diffusion matrix of order 100 with a right-hand side of ones and
the tolerance `1e-8`.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/math-infrastructure-gmres-restart-dark.png"><img alt="Relative residual of restarted GMRES against operator products on a logarithmic axis, for restart lengths 5, 10, 20 and the full length on one nonsymmetric convection-diffusion matrix" src="../images/guides/math-infrastructure-gmres-restart.png"></picture>

*GMRES on the central-difference matrix of order 100 with `Pe = 1` and a right-hand side of ones, tolerance 1e-8: the restart lengths 5, 10 and 20 need 184, 210 and 315 operator products, and the full length 100 needs 102. The residual of the full basis stays above 0.06 until its last step and then falls to rounding level, while the restarted runs fall earlier and then creep towards the tolerance. The curves show the recurrence estimate of every inner step, which agrees with the true residual at each restart to within a relative 1e-6; the product counts are those of `result.counts.forward`.*

## 3. Preconditioned MINRES and backward error

`minres` takes an optional SPD preconditioner `P` that applies `M^-1`, like the
`preconditioner` of `conjugate_gradient`. The plain method is applied to the
symmetric system `C^-1 A C^-T u = C^-1 b` (`M = C C'`), which in the original
variables is the Lanczos process in the `P`-inner product. The recursive
residual is then the `P`-norm `sqrt(r'P r)`, and success needs the true
Euclidean residual. A callback stop gives `converged = False`, with `status`
`"cancelled"` and `stopped_by_callback` true. A
preconditioner that returns a non-positive product ends the run with
`preconditioner_breakdown`. `normwise_backward_error` returns
`||b - A x|| / (||A|| ||x|| + ||b||)`; the operator norm is an estimate unless
given, and the result says which.

The unpreconditioned `minres` is unchanged bit for bit.

```python
from probstat.linalg import (
    DenseOperator,
    jacobi_preconditioner,
    minres,
    normwise_backward_error,
)

A = DenseOperator([[4.0, 1.0], [1.0, 3.0]])
r = minres(A, [1.0, 2.0], preconditioner=jacobi_preconditioner([4.0, 3.0]))
round(r.solution[0], 6)  # 0.090909
round(r.solution[1], 6)  # 0.636364
r.iterations  # 2
r.status  # converged
r.preconditioner_applications  # 3
eta = normwise_backward_error(A, [1.0, 2.0], r.solution, operator_norm=5.0)
eta.operator_norm_source  # given
eta.eta < 1e-14  # True
```

## 4. KKT systems and the equality-constrained quadratic program

The optimality conditions of `min 1/2 x'Hx + q'x` subject to `A x = b` are the
saddle-point system `[H A'; A 0] [x; lambda] = [-q; b]`, with the Lagrangian
`L = f + lambda'(A x - b)`. The multiplier of the constraint `x1 + x2 = 3` for
`H = diag(2, 4)` is `-4`: minus the sensitivity of the optimal value to the
right-hand side. `solve_equality_qp` solves the system by three dense routes
(`method="kkt"`, `"schur"` and `"nullspace"`) and always reports the
second-order test, the residuals of the original problem and the status.

The KKT matrix has inertia `(n, m, 0)` exactly when `H` is positive definite on
the null space of `A`. It is therefore never positive definite when there is a
constraint, and conjugate gradients does not apply to it as a whole. A
symmetric indefinite factorization with 1x1 and 2x2 pivots
(`symmetric_indefinite_factorization`) reports that inertia. An inconsistent
constraint set returns a tested certificate `y` with `A'y = 0` and `b'y != 0`;
redundant but consistent rows leave the multipliers non-unique.
`SaddlePointOperator` and `solve_saddle_point_minres` do the matrix-free
version with a preconditioner of the caller and accept the result only by the
unscaled residual. Inequality constraints and sparse factorizations are not
part of this package.

```python
from probstat.linalg import (
    analyze_equality_constraints,
    symmetric_indefinite_factorization,
)
from probstat.optimization import solve_equality_qp

fixed = solve_equality_qp([[2, 0], [0, 4]], [0, 0], [[1, 1]], [3], method="kkt")
tuple(round(v, 6) + 0.0 for v in fixed.x)  # (2.0, 1.0)
round(fixed.multipliers[0], 6) + 0.0  # -4.0
round(fixed.objective, 6) + 0.0  # 6.0
fixed.inertia  # (2, 1, 0)
fixed.status  # 'converged'
symmetric_indefinite_factorization([[0.0, 1.0], [1.0, 0.0]]).inertia  # (1, 1, 0)
mixed = solve_equality_qp([[-1, 0], [0, 2]], [1, -2], [[1, 0]], [0])
(mixed.method, mixed.status)  # ('kkt', 'converged')
tuple(round(v, 6) + 0.0 for v in mixed.x)  # (0.0, 1.0)
solve_equality_qp([[-1, 0], [0, 2]], [1, -2]).status  # 'unbounded_certified'
infeasible = solve_equality_qp([[1]], [0], [[1], [1]], [1, 2])
infeasible.status  # 'infeasible_certified'
round(infeasible.analysis.certificate_gap, 6) + 0.0  # 0.707107
analyze_equality_constraints([[1.0], [2.0]], [1.0, 2.0]).status  # 'redundant_consistent'
```

`H = diag(-1, 2)` is indefinite but positive on the null space of
`A = (1, 0)`, so the constrained problem has a minimizer. Without the
constraint the same `H` is unbounded below, and the answer says so with a
certified descent direction instead of returning the stationary point.

## 5. Large smooth problems and boxes: L-BFGS and a projected-gradient method

`minimize_bfgs` stores a dense inverse Hessian, so its memory grows as `n^2`.
`minimize_lbfgs` keeps the last `memory` pairs `(s, y)` of steps and gradient
changes and applies the inverse-Hessian approximation to the gradient by the
two-loop recursion: `O(n m)` work and storage, no matrix. It needs a gradient
callback and reuses the strong-Wolfe line search of `minimize_bfgs`. A pair
enters the history only if its curvature `s'y` is positive relative to
`||s|| ||y||`; otherwise it is skipped (default) or damped, and counted.

For `min f(x)` on a box, a bare gradient norm is not an optimality measure: at
a bound the gradient does not vanish. The projected-gradient residual
`G_t(x) = (x - P(x - t g)) / t` is zero exactly at the KKT points, and the KKT
signs say what each bound sees: `g_i >= 0` at a lower bound, `g_i <= 0` at an
upper bound and `g_i = 0` for a free coordinate. `minimize_box_projected` is a
projected-gradient method with an active/free partition, a projected Cauchy
step and a quasi-Newton step on the free coordinates. It is not L-BFGS-B. Its
objective is only ever evaluated inside the box, and it returns a KKT report
with signed multipliers.

```python
from probstat.optimization import (
    box_kkt_report,
    minimize_box_projected,
    minimize_lbfgs,
    two_loop_direction,
)

d, b = (1.0, 10.0, 100.0), (1.0, 2.0, 3.0)
f = lambda x: 0.5 * sum(di * xi * xi for di, xi in zip(d, x)) - sum(bi * xi for bi, xi in zip(b, x))
g = lambda x: [di * xi - bi for di, xi, bi in zip(d, x, b)]
r = minimize_lbfgs(f, g, (0.0, 0.0, 0.0), memory=5)
[round(v, 6) for v in r.x]  # [1.0, 0.2, 0.03]
round(r.value, 6)  # -0.745
r.status  # 'converged'
r.history_size  # 5
two_loop_direction([1.0, 0.0], [([1.0, 0.0], [2.0, 0.0])])  # (0.5, 0.0)

box = minimize_box_projected(
    lambda x: 0.5 * ((x[0] - 2.0) ** 2 + (x[1] + 1.0) ** 2),
    lambda x: [x[0] - 2.0, x[1] + 1.0],
    (0.5, 0.5), 0.0, 1.0,
)
box.x  # (1.0, 0.0)
box.gradient  # (-1.0, 1.0)
box.kkt.upper_multipliers  # (1.0, 0.0)
box.kkt.lower_multipliers  # (0.0, 1.0)
box.kkt.satisfied  # True
box_kkt_report((0.0, 1.0), (-2.0, 2.0), 0.0, 1.0).satisfied  # False
```

The raw gradient at the box solution is `(-1, 1)`, not small. The report reads
it through the bound signs: the multiplier of the upper bound of `x1` is 1 and
that of the lower bound of `x2` is 1.

## 6. Least squares from Jacobian products only

When the residual `r(x)` has too many parameters for a dense Jacobian, give the
solver the two products `J(x) v` and `J(x)' w` instead. `operator_least_squares`
runs Levenberg-Marquardt on `1/2 ||r||^2`. Each attempt solves the damped
problem `min ||J p + r||^2 + lambda ||D p||^2` with LSQR (or LSMR) on the
operator `J D^-1`, so neither `J` nor `J'J` is formed. It then accepts or
rejects the step by the ratio of the true cost decrease to the decrease the
linear model predicted. The damping `lambda` is a device of the step, not a
prior: the cost is the plain half sum of squares. The result lists every
attempt (accepted or rejected, with its gain ratio) and counts residual
evaluations and both products separately.

`derivative_product_callbacks` builds the two products from one function
written for the library's dual numbers and reverse variables.
`jacobian_operator` wraps hand-written products so that
`probstat.linalg.adjoint_test` can check them against each other before a run,
and a wrong adjoint is refused by a built-in dot test. The dense
`least_squares` stays the reference for small problems.

```python
from probstat.optimization import derivative_product_callbacks, operator_least_squares

residual, jvp, vjp = derivative_product_callbacks(lambda x: (x[0] ** 2 - 4.0, x[0] - 2.0))
fit = operator_least_squares(residual, jvp, vjp, (1.0,), gradient_tolerance=1e-10)
round(fit.x[0], 6)  # 2.0
fit.converged  # True
fit.status  # 'converged'
fit.attempts  # 5
fit.rejected_steps  # 0
fit.history[0].accepted  # True
round(fit.history[0].rho, 6)  # 0.688505
```

The counts of products depend on the inner solver and are not part of the
example. The same package pins the trust-region subproblem of
`trust_region_newton_cg` for `f = -x^2/2` at `x = 1` with radius `1/2`: the
negative-curvature step has length `1/2` and the predicted reduction is `5/8`.
That test needed no change to `steihaug_cg`.

## 7. Optimization on manifolds: sphere, Stiefel, SO(3)

An orthogonality, unit-norm or rotation constraint is geometry, not a penalty.
`probstat.optimization` describes a manifold by a point check, a tangent check,
a metric, the tangent projection and a retraction (a cheap map from a tangent
step back onto the manifold). Points and tangent vectors are flat tuples
(matrices row by row). The Riemannian gradient of the embedded metric is the
tangent projection of the ambient gradient, and `riemannian_steepest_descent`
and `riemannian_conjugate_gradient` take Armijo steps along the retraction.

Two statements are easy to get wrong. A stop on the tangent gradient norm
(`converged`) is a first-order stationarity statement: on the sphere the
function `x'diag(1,2,5)x` is stationary at the maximizer `e3` too, and a run
started there stops at once. The second-order check is separate:
`riemannian_hessian_eigenvalues` builds the Riemannian Hessian (the projected
ambient Hessian minus a curvature term) in a tangent basis for small problems.
And the sphere and Stiefel retractions are retractions, not exponential maps;
only SO(3) with the Frobenius metric has the exponential map as its retraction.
`check_retraction` tests the identity, the point residual and the first-order
slope of a scan, and calls a single measurable error inconclusive.

```python
from probstat.optimization import (
    Sphere,
    Stiefel,
    riemannian_conjugate_gradient,
    riemannian_hessian_eigenvalues,
    riemannian_steepest_descent,
)

d = (1.0, 2.0, 5.0)
f = lambda x: sum(di * xi * xi for di, xi in zip(d, x))
g = lambda x: tuple(2 * di * xi for di, xi in zip(d, x))
hv = lambda x, v: tuple(2 * di * vi for di, vi in zip(d, v))
tidy = lambda values: tuple(round(v, 6) + 0.0 for v in values)
sphere = Sphere(3)
x0 = (0.6, 0.0, 0.8)
run = riemannian_conjugate_gradient(sphere, f, g, x0, gradient_tolerance=1e-7)
run.status  # converged
round(run.value, 6)  # 1.0
round(abs(run.x[0]), 6)  # 1.0
sphere.dimension  # 2
round(sphere.check_point(run.x, tolerance=1.0), 6)  # 0.0
tidy(riemannian_hessian_eigenvalues(sphere, (0.0, 0.0, 1.0), g, hv))  # (-8.0, -6.0)
tidy(riemannian_hessian_eigenvalues(sphere, run.x, g, hv))  # (2.0, 8.0)
stop = riemannian_steepest_descent(sphere, f, g, (0.0, 0.0, 1.0))
(stop.iterations, round(stop.value, 6))  # (0, 5.0)
stiefel = Stiefel(3, 2)
c = (5.0, 3.0, 1.0)
fp = lambda x: -sum(c[i] * x[2 * i + j] ** 2 for i in range(3) for j in range(2))
gp = lambda x: tuple(-2 * c[i] * x[2 * i + j] for i in range(3) for j in range(2))
start = stiefel.retract((1, 0, 0, 1, 0, 0), stiefel.project_tangent((1, 0, 0, 1, 0, 0), (0.1, 0.3, -0.2, 0.1, 0.4, 0.2)))
pca = riemannian_steepest_descent(stiefel, fp, gp, start, gradient_tolerance=1e-7)
round(pca.value, 6)  # -8.0
stiefel.dimension  # 3
```

The Hessian spectrum at `e3` is negative, so the stop there is a stationary
point that is not a minimum. The principal-component columns are not unique:
compare the projectors `X X'`, not the columns.

## 8. Stochastic gradient and sample-average approximation

Minimizing `F(x) = E f(x, xi)` from samples has two routes. Sample-average
approximation (SAA) fixes a batch of scenarios and minimizes the deterministic
`F_N`. Stochastic gradient descent (SGD) takes one noisy step per scenario.
`ScenarioProvider` draws immutable batches whose identifiers and seeds depend
only on the root seed, the partition (`optimization`, `tuning`, `holdout`), the
replicate and the block size, never on the executor or the worker count.
`SampleAverageObjective` averages with exactly rounded sums and counts every
failed scenario under a declared rule (refuse, penalty or exclude); nothing is
dropped silently. `solve_saa` hands `F_N` to `minimize_bfgs`, and
`replicated_saa` repeats it on independent batches and checks the decisions on
a holdout batch. The mean of the optimal values estimates a quantity below the
true optimum (for global solves), the holdout gives the empirical gap, and the
solver residuals are reported apart from the sampling spread. `sgd_minimize`
runs plain, momentum, projected and averaged SGD. It never reports
`converged=True`, because a stochastic run carries no certificate.

```python
from probstat.optimization import (
    PowerDecayStep,
    SampleAverageObjective,
    ScenarioProvider,
    ScenarioSet,
    box_gradient_mapping,
    sgd_minimize,
    solve_saa,
    streaming_objective,
)

def draw(stream):
    return -1.0 if stream.generator().random() < 0.5 else 3.0

def loss(x, xi):
    return 0.5 * (x[0] - xi) ** 2

def grad(x, xi):
    return (x[0] - xi,)

exact = SampleAverageObjective(ScenarioSet.from_values([-1.0, 3.0]), loss, grad)
provider = ScenarioProvider(draw, root_seed=7, block_size=8)
batch = provider.draw(32)
saa = solve_saa(loss, batch, [0.0], gradient=grad)
run = sgd_minimize(
    streaming_objective(draw, loss, grad),
    [5.0],
    iterations=200,
    step_size=PowerDecayStep(1.0),
    seed=3,
)
box = sgd_minimize(
    lambda x, stream: (0.0, (-2.0,)),
    [0.5],
    iterations=5,
    step_size=0.4,
    bounds=(0.0, 1.0),
)

exact.value((1.0,))  # 2
exact.gradient((3.0,))  # (2.0,)
batch.sample_ids[:4]  # (0, 1, 2, 3)
sum(batch.values) / 32  # 1.5
round(saa.x[0], 6)  # 1.5
saa.status  # converged
saa.failed_visits  # 0
batch.digest() == provider.draw(32, executor="thread", workers=4).digest()  # True
round(run.final_iterate[0], 6)  # 1.1
run.converged  # False
box.final_iterate  # (1.0,)
box_gradient_mapping((1.0,), (-2.0,), 0.0, 1.0)  # (0.0,)
box_gradient_mapping((0.5,), (-2.0,), 0.0, 1.0)  # (-0.5,)
```

With `alpha_k = 1/k`, SGD on `(x - xi)^2/2` is exactly the running mean of the
draws, which is also the SAA optimum of the same draws. A constant step leaves
noise that the tail average removes (`tail_fraction`). Two cautions the code
enforces. A failed scenario under `"refuse"` raises `SampleFailureError` (a
`RuntimeError`, so the line search of BFGS, which catches `ValueError`, cannot
swallow it). And `gap_reliable` only says that every solve converged and no
scenario failed, which is necessary and not sufficient for the lower bound.

## 9. CVaR as an optimization problem and finite-scenario ambiguity sets

`risk.conditional_value_at_risk` returns a number. To minimize a risk over a
design you need more: the Rockafellar-Uryasev function
`F(eta) = eta + E[(L - eta)^+] / (1 - alpha)` whose minimum over `eta` is the
CVaR, the set of minimizers (an interval when the distribution function equals
`alpha` on a plateau), and a subgradient of the risk with respect to every
scenario loss. `cvar_representation` returns them. The tail mass `1 - alpha`
is filled from the largest loss and the atom at the boundary is split, so ties
are counted once. The subgradient is a gradient only when the boundary does
not cut a group of equal losses (`quantile_tie` says so). `smoothed_cvar` is
an approximation: the softplus form lies above `F` by at most
`tau log 2 / (1 - alpha)`, its minimum lies above the CVaR by the same bound
and never below it, and a `converged` flag reports the inner solve.

`mean_variance_objective` offers `E[L] + lambda Var[L]` with the gradient with
respect to the losses. `variance="sample"` is the unbiased divisor `n - 1` for
an equally weighted independent sample, and `variance="scenario"` is the
variance of the scenario law.

`worst_case_expectation_tv` is the largest expectation over probability vectors
within an L1 distance `radius` of the nominal ones (the total-variation
distance is half of it). The worst vector moves mass from the lowest to the
highest losses. `worst_case_expectation_kl` is the largest expectation over a
Kullback-Leibler ball: the worst vector is an exponential tilt of the nominal
one, and the result carries a feasible primal value and a dual upper bound.
The radius is an input. Nothing here says which radius corresponds to what
confidence.

```python
from probstat.risk import (
    cvar_representation,
    mean_variance_objective,
    smoothed_cvar,
    worst_case_expectation_kl,
    worst_case_expectation_tv,
)

losses = [0.0, 1.0, 4.0, 10.0]
rep = cvar_representation(losses, 0.625)
rep.value  # 8
rep.eta  # 4
rep.tail_weights  # (0, 0, 0.125, 0.25)
rep.loss_subgradient  # (0, 0, 0.333333, 0.666667)
smooth = smoothed_cvar(losses, 0.625, 0.1)
smooth.value  # 8.04621
smooth.bias_bound  # 0.184839
mean_variance_objective(losses, 0.5).value  # 11.3438
mean_variance_objective(losses, 0.5, variance="sample").variance  # 20.25
tv = worst_case_expectation_tv([0.0, 10.0], [0.5, 0.5], 0.4)
tv.value  # 7
tv.weights  # (0.3, 0.7)
kl = worst_case_expectation_kl([0.0, 10.0], [0.5, 0.5], 0.1)
kl.value  # 7.19795
kl.weights  # (0.280205, 0.719795)
kl.regime  # interior
worst_case_expectation_kl([0.0, 10.0], [0.5, 0.5], 1.0).value  # 10
```

The fractional tail is the point of the first lines: at `alpha = 0.625` the tail
mass is `3/8`, the loss 10 takes `1/4` and the loss 4 takes the remaining
`1/8`, so the CVaR is `(10/4 + 4/8) / (3/8) = 8`. The KL routine evaluates
around the nominal mean with `expm1` and `log1p`, returns feasible weights
also for tiny radii, and never reports a dual value below the primal value.

## 10. Robust counterparts, scenario minimax and the zero-failure sample size

A robust constraint holds for every point of a stated uncertainty set. It is a
statement about the set, not a probability. For an affine constraint
`a + b'xi` the worst case over an ellipsoid or a box is exact
(`reliability.robust_affine_support`), and the maximizing point is returned. A
finite-scenario minimax is solved through its epigraph
(`reliability.minimize_scenario_maximum`); the result is local and never
certified, and it counts as converged only with a multiplier sum of 1 and a
stationary `x`. A sampled inner search (`reliability.sampled_worst_case`) is
only a lower bound on the worst case. With no failure in `n` independent
trials the one-sided upper bound on the failure probability is below `eps`
once `n >= log(1 - c) / log(1 - eps)` (`inference.zero_failure_sample_size`,
computed through `log1p`).

```python
from probstat.inference import zero_failure_sample_size
from probstat.reliability import (
    BoxUncertainty,
    EllipsoidalUncertainty,
    robust_affine_support,
)

ball = EllipsoidalUncertainty((0.0, 0.0), 0.5)
ellipsoid = robust_affine_support(-3.0, (3.0, 4.0), ball)
round(ellipsoid.worst_value, 6) + 0.0  # -0.5
tuple(round(v, 6) for v in ellipsoid.worst_point)  # (0.3, 0.4)
box = robust_affine_support(-3.0, (3.0, 4.0), BoxUncertainty((0.0, 0.0), (0.5, 0.5)))
round(box.worst_value, 6) + 0.0  # 0.5
zero_failure_sample_size(0.95, 1e-3)  # 2995
```

The constraint `-3 + 3 xi1 + 4 xi2 <= 0` holds on the whole disc of radius
`1/2` (worst value `-1/2`) and is violated at a corner of the box
(worst value `1/2`). The sample size 2995 is exact: 2994 zero-failure trials
leave the bound above `1e-3`.

## 11. Scaling the variables and constraints of a problem

A problem whose variables differ by six orders of magnitude is solved in the
scaled variable `z` with `x = S z`. A tolerance on the scaled gradient
`g_z = S g_x` is not a tolerance on the physical gradient, so convert before
comparing. `VariableScaling` converts points, gradients, Hessians and
Jacobians between the two. `ConstraintScaling` does the same for constraint
rows scaled by `t` and an objective multiplied by `omega`: the multiplier of
the original problem is `lambda = t lambda_hat / omega`, and the scaled
stationarity residual is `omega S r`. The helpers only convert; no solver uses
them yet.

```python
from probstat.numerics import ConstraintScaling, VariableScaling

scaling = VariableScaling([1e-3, 1e3])
tidy = lambda values: tuple(round(v, 9) + 0.0 for v in values)
tidy(scaling.to_scaled((2.0, -1.0)))  # (2000.0, -0.001)
gradient_z = scaling.gradient_to_scaled((7.0, -1.0))
tidy(gradient_z)  # (0.007, -1000.0)
tidy(scaling.gradient_to_physical(gradient_z))  # (7.0, -1.0)
hessian_z = scaling.hessian_to_scaled([[4.0, 1.0], [1.0, 3.0]])
tuple(tidy(row) for row in hessian_z)  # ((4e-06, 1.0), (1.0, 3000000.0))
rows = ConstraintScaling([1e6], objective_scale=5.0)
multiplier_scaled = rows.multipliers_to_scaled([-4.0])
tidy(multiplier_scaled)  # (-2e-05,)
tidy(rows.multipliers_to_physical(multiplier_scaled))  # (-4.0,)
tuple(tidy(row) for row in rows.jacobian_to_scaled([[4.0, 1.0]], scaling))  # ((4000.0, 1000000000.0),)
```

The objective is `f(x) = 1/2 x'Qx` with `Q = [[4, 1], [1, 3]]`, whose gradient
at `x = (2, -1)` is `(7, -1)`. The Hessian entry `(i, j)` becomes
`s_i H_ij s_j`, and the constraint `x1 + x2 = 3` scaled by `t = 1e6` with the
objective multiplied by 5 has the scaled multiplier `-2e-05` for the physical
multiplier `-4`.

The fixtures that check this layer live in `tests/math_infra_oracles.py`, a
module that imports nothing from `probstat`. It holds an independent expected
value for each of the 58 fixtures MI-01 to MI-58, and every value is exact or a
60-digit evaluation with its derivation in a comment. The helpers in
`tests/linalg_helpers.py` (an adjoint probe, a Taylor remainder scan, call
counters and a guard against dense materialization) are the shared test code of
the packages above. The ledger table lists which fixture a library routine
answers (`pass`), which only in part (`partial`) and which not yet
(`not implemented`); the name in its Test column is resolved by a test.

## 12. Inequality-constrained convex QP: a primal active-set method

`solve_convex_qp` solves `min 1/2 x'Hx + q'x` with `A_eq x = b_eq` and
`A_in x <= b_in` for a symmetric positive semidefinite `H` and small dense
data. The Lagrangian is `L = f + lambda'(A_eq x - b_eq) + nu'(A_in x - b_in)`
with `nu >= 0`, the convention of the equality QP of section 4. Bounds are
ordinary rows (`box_constraint_rows`). The method keeps a working set of
independent active rows, solves the equality subproblem on that face (through
`solve_equality_qp` when the reduced Hessian is positive definite), cuts the
step at the blocking row and releases the most negative multiplier at a
stationary point. A start that is not feasible is repaired by a phase I, a
linear program solved by the same loop. Rows are divided by their largest entry
and the multipliers are mapped back.

Failure statuses are claims with evidence:

- `infeasible_certified` carries an exact Farkas vector in
  `infeasibility_certificate`, a `QPInfeasibilityCertificate`: `y_in >= 0`,
  `A'y = 0` and `b'y < 0` with `Fraction` entries.
- `unbounded_certified` carries an exact recession direction (`Hd = 0`,
  `A_eq d = 0`, `A_in d <= 0`, `q'd < 0`) and an exactly feasible base point
  (`recession_certificate.base_point`). A start `x0` is accepted only if its
  inequality rows hold exactly.
- Without an exact check the status is `suspected_infeasible` or `stagnation`.

At a degenerate vertex (more active rows than unknowns) the multipliers are not
unique and `multipliers_unique` says so. A positive semidefinite `H` can give a
whole face of solutions, and then `solution_unique` is `False`.

```python
from probstat.optimization import box_constraint_rows, solve_convex_qp

r = solve_convex_qp([[1, 0], [0, 1]], [-2, 0], None, None, [[1, 1]], [1])
r.status  # 'converged'
round(r.x[0], 6)  # 1.5
round(r.x[1], 6)  # -0.5
round(r.inequality_multipliers[0], 6)  # 0.5
r.active_set  # (0,)
r.solution_unique  # True

inactive = solve_convex_qp([[1, 0], [0, 1]], [-2, 0], None, None, [[1, 1]], [3])
inactive.x  # (2.0, 0.0)
inactive.inequality_multipliers  # (0.0,)

empty = solve_convex_qp([[2]], [0], None, None, [[-1], [1]], [-1, 0])
empty.status  # 'infeasible_certified'
[str(v) for v in empty.infeasibility_certificate.inequality]  # ['1', '1']
str(empty.infeasibility_certificate.gap)  # '-1'

ray = solve_convex_qp([[0, 0], [0, 1]], [-1, 0], None, None, [[0, -1]], [0])
ray.status  # 'unbounded_certified'
[str(v) for v in ray.recession_certificate.direction]  # ['1', '0']

rows, rhs = box_constraint_rows([0, 0], [1, 1], 2)
box = solve_convex_qp([[1, 0], [0, 1]], [-3, -0.5], None, None, rows, rhs)
[round(v, 6) + 0.0 for v in box.x]  # [1.0, 0.5]
[round(v, 6) + 0.0 for v in box.inequality_multipliers]  # [0.0, 0.0, 2.0, 0.0]

cone = solve_convex_qp([[1, 0], [0, 1]], [1, 3], None, None,
                       [[1, -1], [0, -1], [-1, 0]], [0, 0, 0])
cone.degenerate  # True
cone.multipliers_unique  # False
cone.active_rows  # (0, 1, 2)
```

The first problem is the projection of `(2, 0)` on `x1 + x2 <= 1`: the
solution is `(3/2, -1/2)` with multiplier `1/2`. With the bound 3 the row is
inactive and its multiplier is zero. The objective is `f` without the constant
`1/2 ||p||^2` of the projection form. The cone `0 <= x1 <= x2` has three
active rows at the origin in two unknowns, so the multipliers form a family.
No finiteness proof is claimed for the anti-cycling rule (Bland's rule, a
result for the simplex method): a repeated working set is reported as
`stagnation`.

## 13. Nonlinear programs and a primal-dual interior-point reference solver

A `NonlinearProblem` states `min f(x)` subject to `c(x) = 0`, `g(x) <= 0` and
`l <= x <= u` with one sign convention, `L = f + lambda'c + nu'g` and
`nu >= 0`. For `min (x - 2)^2` subject to `x - 1 <= 0` the multiplier is `+2`.
For `min x^2 + y^2` subject to `x + y = 1` it is `-1`. The problem carries
callbacks: the objective, the gradient, an exact Hessian, and blocks with value,
Jacobian or Jacobian products, a weighted Hessian, scales and a declaration
that the rows are affine. A solver counts every callback and enforces a
budget. A callback that raises `ValueError` or `ArithmeticError`, or returns a
value that is not finite, marks a point outside the domain; it is not a crash.

`minimize_interior_point` takes primal-dual barrier Newton steps on the slack
form `g + s = 0`, `s > 0`, `nu > 0` from a start that need not be feasible.

- The eliminated symmetric system is factored with the symmetric indefinite
  factorization and must have the inertia `(n, m, 0)`. If it has not, the shift
  that repaired it is recorded in the iteration and in the diagnostics.
- A merit function and a backtracking line search decide the step. A trial
  whose objective or constraints are outside the domain is rejected and the last
  valid state is kept.
- The result reports the barrier residual and the original KKT residual, in
  unscaled and scaled form, and says `converged` only on the original one.
- Rows that are badly scaled need `constraint_scaling="row_norm"` (or the block
  `scale`), and a tiny objective needs `objective_scale`. The stopping test is
  in the units of the scaled problem, and its divisors come from the multipliers
  of that problem.
- `infeasible_certified` is declared only for an affine system whose Farkas
  vector is verified in exact rational arithmetic. A vector that is only nearly
  in the null space is evidence (`suspected_infeasible`), and a failed search
  says nothing about feasibility. The certificate is an
  `InfeasibilityCertificate` of `optimization.nlp`, for rows written
  `A x + b <= 0` with `b'y > 0`; it is not the `QPInfeasibilityCertificate` of
  section 12, whose rows are `A x <= b` with `b'y < 0`.
- A converged point is a first-order point (a saddle can be returned), and
  convergence is not a statement that the solution map is differentiable
  (`diagnostics.derivative_claim` is `"none"`).

```python
from probstat.optimization import (
    ConstraintBlock,
    NonlinearProblem,
    minimize_interior_point,
    nlp_kkt_residual,
)

problem = NonlinearProblem(
    2,
    lambda x: (x[0] - 2.0) ** 2 + x[1] ** 2,
    lambda x: (2.0 * (x[0] - 2.0), 2.0 * x[1]),
    hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
    inequality=ConstraintBlock(
        "inequality",
        1,
        lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0,),
        jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
        hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
    ),
)
result = minimize_interior_point(problem, (3.0, 3.0))
result.status  # 'converged'
tuple(round(v, 6) + 0.0 for v in result.x)  # (1.0, 0.0)
round(result.inequality_multipliers[0], 6)  # 1.0
round(result.value, 6)  # 1.0
tuple(tuple(round(v, 4) for v in row) for row in problem.lagrangian_hessian((1.0, 0.0), (), (1.0,)))  # ((4.0, 0.0), (0.0, 4.0))
result.kkt.max_scaled <= 1e-8  # True
result.diagnostics.licq  # 'holds'
result.diagnostics.derivative_claim  # 'none'
wrong = nlp_kkt_residual(problem, (1.0, 0.0), (), (-1.0,))
wrong.stationarity  # 4.0
wrong.dual_sign_violation  # 1.0
tiny = NonlinearProblem(
    1, lambda x: x[0], lambda x: (1.0,), hessian=lambda x: ((0.0,),),
    inequality=ConstraintBlock(
        "inequality", 1, lambda x: (1e-6 * (1.0 - x[0]),), jacobian=lambda x: ((-1e-6,),),
        hessian=lambda x, w: ((0.0,),), linear=True),
)
loose = minimize_interior_point(tiny, (3.0,), tolerance=1e-3)
(loose.status, round(loose.x[0], 2), round(loose.kkt.complementarity, 2))  # ('converged', -0.47, 1.47)
rows = minimize_interior_point(tiny, (3.0,), tolerance=1e-3, constraint_scaling="row_norm")
(rows.status, round(rows.x[0], 2))  # ('converged', 1.0)
small = NonlinearProblem(
    1, lambda x: (x[0] - 2.0) ** 2, lambda x: (2.0 * (x[0] - 2.0),), hessian=lambda x: ((2.0,),),
    inequality=ConstraintBlock(
        "inequality", 1, lambda x: (1e-12 * (x[0] - 1.0),), jacobian=lambda x: ((1e-12,),),
        hessian=lambda x, w: ((0.0,),)),
)
row = minimize_interior_point(small, (0.0,), constraint_scaling="row_norm")
(row.status, round(row.x[0], 6), round(row.inequality_multipliers[0] * 1e-12, 6))  # ('converged', 1.0, 2.0)
infeasible = NonlinearProblem(
    1, lambda x: x[0] ** 2, lambda x: (2.0 * x[0],), hessian=lambda x: ((2.0,),),
    inequality=ConstraintBlock(
        "inequality", 2, lambda x: (1.0 - x[0], x[0]), jacobian=lambda x: ((-1.0,), (1.0,)),
        hessian=lambda x, w: ((0.0,),), linear=True),
)
cert = minimize_interior_point(infeasible, (0.5,))
(cert.status, cert.certificate.verification, cert.certificate.inequality)  # ('infeasible_certified', 'exact', (0.5, 0.5))
```

The constraint of the first problem is the unit disc, so the solution is `(1, 0)`
with multiplier `1`. At that point the Lagrangian Hessian is `2 I + 2 nu I`,
and `nlp_kkt_residual` with the wrong sign `nu = -1` has a stationarity
residual of 4 and a dual-sign violation of 1. The second problem,
`min x` subject to `1e-6 (1 - x) <= 0`, has the solution `x = 1`. With the
tolerance `1e-3` and no row scaling the solver stops at `x = -0.47`, because
the raw complementarity 1.47 is divided by a large multiplier scale. The row
scaling `"row_norm"` removes this, and the multipliers come back in the units of
the problem either way. The last problem has the rows `x >= 1` and `x <= 0`;
`y = (1/2, 1/2)` is an exact Farkas vector.

## 14. Derivatives of an optimization solution with respect to parameters

A constrained problem has, near a regular solution, a smooth solution map
`theta -> (x, lambda, nu)`. `numerics.kkt_solution_map` differentiates it from
a record that the caller supplies: the solution, its multipliers and callables
for the gradient, the constraints and their derivative blocks. It does not run
a solver and is not bound to one. The Lagrangian is `L = f + lambda' c + nu' g`
with `c = 0`, `g <= 0` and `nu >= 0`.

- The matrix of the derivative is the unregularized KKT matrix. It is factored
  once and reused for every direction (`jvp`) and every outer goal (`vjp`).
- A weakly active constraint (zero multiplier and zero constraint value) is
  refused as `nondifferentiable`, a singular KKT matrix as `singular`, and a
  record that is not a KKT point as `unsupported`. No one-sided value is
  returned.
- The certificate of the map carries the active and weakly active sets, the
  inertia with a reliability flag, a second-order flag, independent tangent and
  adjoint residuals and a condition estimate that is labelled a lower bound.
- `finite_difference_study` compares a derivative with re-solves on the step
  grid 1e-1 to 1e-7. `BilevelObjective` differentiates only inner solves that
  converged. `ImplicitSolutionMap` does the same for a nonsymmetric residual map.

```python
from probstat.numerics import (
    KKTPoint, ParametricKKTProblem, kkt_solution_map, finite_difference_study,
)

# min (x - theta)^2 / 2 subject to x >= 0, written as g(x) = -x <= 0.
problem = ParametricKKTProblem(
    gradient=lambda x, th: (x[0] - th[0],),
    lagrangian_hessian=lambda x, lam, nu, th: ((1.0,),),
    lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,),),
    inequality=lambda x, th: (-x[0],),
    inequality_jacobian=lambda x, th: ((-1.0,),),
    inequality_theta=lambda x, th: ((0.0,),),
)


def record(theta):
    x = max(theta, 0.0)
    return KKTPoint((x,), (theta,), (), (x - theta,))


inactive = kkt_solution_map(problem, record(2.0))
active = kkt_solution_map(problem, record(-3.0))
kink = kkt_solution_map(problem, record(0.0))
inactive.jvp((1.0,)).dx  # (1.0,)
active.jvp((1.0,)).dx  # (0.0,)
active.jvp((1.0,)).dnu  # (-1.0,)
kink.status  # 'nondifferentiable'
kink.jvp((1.0,)).dx  # None
study = finite_difference_study(
    lambda th: (max(th[0], 0.0),), (2.0,), (1.0,), reference=(1.0,)
)
study.agrees  # True
```

The solution of the problem is `x = max(theta, 0)`. For `theta = 2` the bound
is inactive and `dx/dtheta = 1`. For `theta = -3` it is active, `x` does not
move and the multiplier moves with slope `-1`. At `theta = 0` the multiplier
and the constraint value are both zero: the solution map has a kink, and the
routine returns no derivative.

## 15. Reduced adjoint gradients for state-constrained problems

A state equation `R(u, m) = 0` with a goal `Q(u, m)` defines the reduced
functional `J(m) = Q(u(m), m)`. One state solve gives `J`. One adjoint solve
`R_u' p = -Q_u` gives the whole gradient `Q_m + R_m' p`, however many
parameters there are. The adjoint is that of the discrete residual that is
actually solved (boundary treatment, quadrature weights, ordering), not a
discretization of a continuous adjoint, and the two can differ.

- `ResidualModel` bundles the residual with solves and products with `R_u` and
  `R_m`. `affine_residual_model` builds one for `A u = B m + c`.
- `ReducedFunctional` solves the state and recomputes the state and adjoint
  residuals from products; it never trusts the solver. It counts state and
  adjoint solves separately and caches one state per parameter vector. The key
  is the type and value of each entry, floats by bit pattern, so `0.0` and
  `-0.0`, or `0.5` and `Fraction(1, 2)`, are different points.
- A state is accepted when its residual is small against a backward-error
  scale. The scale is the model's `residual_scale` (`affine_residual_model`
  supplies `|A||u| + |B||m| + |c|`; an operator `A` needs its entrywise `|A|`
  as `absolute_a`) or else the residual at the starting guess.
- The cache cannot see a change behind the callbacks: bump `model_version` or
  call `invalidate()`.
- `taylor_test` checks any such functional: the remainder
  `|J(m + h dm) - J(m) - h g'dm|` must fall with slope two over a window that is
  reported. A goal whose change is hidden by rounding (a large constant) is
  `unresolved`, not passed, and a refused gradient record is `refused`.
- `directional_derivative` returns a record with the residual of its own tangent
  solve. It shares the solver and the `R_m` products with the gradient, so it
  checks the transposed callbacks against the plain ones; it is not an
  independent derivative.
- `Rk4ReducedFunctional` wraps the exact gradient of the discrete objective of
  fixed-step RK4. It differs from the continuous gradient by the global error of
  the scheme.

```python
from fractions import Fraction as F
from probstat.inverse import (
    ReducedFunctional, Rk4ReducedFunctional, affine_residual_model,
    misfit_objective, taylor_test,
)

model = affine_residual_model([[F(2), F(-1)], [F(-1), F(2)]], [[F(1)], [F(0)]])
goal = misfit_objective([[F(1), F(0)]], [F(1)], prior_mean=[F(0)], prior_scale=F(1, 10))
f = ReducedFunctional(model, goal)
r = f.gradient([F(3)])
r.state  # (Fraction(2, 1), Fraction(1, 1))
r.value  # Fraction(19, 20)
r.gradient  # (Fraction(29, 30),)
r.adjoint  # (Fraction(-2, 3), Fraction(-1, 3))
r.status  # 'converged'
(f.counts.state_solves, f.counts.adjoint_solves)  # (1, 1)
f.directional_derivative([F(3)], [F(1)]).value  # Fraction(29, 30)
taylor_test(f, [F(3)], [F(1)]).passed  # True

rk = Rk4ReducedFunctional(
    lambda t, x, th: [-th[0] * x[0]], [2.0], step=0.125, steps=8,
    observations={8: [0.3]},
)
g = rk.gradient([1.5])
round(g.value, 6)  # 0.010697
round(g.gradient[0], 6)  # -0.065271
g.method  # 'rk4_adjoint'
```

The first model is `A u = B m` with `A = [[2, -1], [-1, 2]]` and `B = (1, 0)'`.
At `m = 3` the state is `(2, 1)`. The goal is
`1/2 (u1 - 1)^2 + (s/2) m^2` with `s = 1/10`, so its value is `1/2 + 9/20 =
19/20`. The adjoint solves `A p = -(1, 0)'`, and the gradient is
`s m + 2/3 = 29/30`. The inputs are `Fraction` objects, so the state, the value,
the adjoint and the gradient come out as exact rationals, and one state solve
and one adjoint solve were counted. The second functional is the discrete objective of `x' = -theta x`
with eight RK4 steps of length `1/8`.

## 16. Goal posterior variance from Hessian products

For data `y = G(m) + eps` with Gaussian noise `Gamma` and a Gaussian prior
`C0`, the Gauss-Newton Hessian is `H = J' Gamma^-1 J + C0^-1`.
`GaussNewtonOperator` applies it from products with the Jacobian `J` and `J'`
and from solves with the two covariances. No dense Jacobian and no `n x n` array
is formed. The posterior variance of a linear goal `c'm` is `c' H^-1 c`, found
by one conjugate-gradient or MINRES solve. It is exact when `G` is linear and
the prior Gaussian. For a nonlinear `G` it is the Gauss-Newton Laplace
approximation at the linearization point. The result's `label` says which:
`forward_model="linear"` is the caller's statement, and the default is
`"linearized"`.

With `r = c - H x` recomputed, the exact identity
`c'H^-1 c = c'x + x'r + r'H^-1 r` holds, and
`0 <= r'H^-1 r <= min(r'C0 r, ||r||^2/ell)`. This gives a one-sided interval
`[variance, variance + error_bound]` whose width is quadratic in the residual.

- `r'C0 r` needs only the prior covariance (a dense library prior has it).
- `ell` is a lower bound of the spectrum of `H`. It is automatic for a diagonal
  prior or precision, and otherwise supplied by the caller and labelled as the
  caller's claim.
- The bounds assume a symmetric positive definite noise covariance (library
  classes) and a `rmatvec` that is the adjoint of `matvec`.
- The low-rank route keeps the leading eigenpairs of the prior-preconditioned
  data-misfit Hessian. Its truncation bound needs exact leading eigenpairs and
  is not certified. The result reports the Lanczos steps, the requested and the
  obtained rank, and a flag when fewer pairs were found.
- Products with `J` and `J'` are counted separately. The low-rank counts
  include one product pair for the unused mean.

```python
from probstat.inverse import GaussNewtonOperator, goal_posterior_covariance
from probstat.linalg import DenseOperator, DiagonalCovariance

# G = I, prior N(0, diag(4, 9)), noise N(0, I): H = diag(5/4, 10/9).
hessian = GaussNewtonOperator(
    DenseOperator([[1.0, 0.0], [0.0, 1.0]]),
    noise=DiagonalCovariance([1.0, 1.0]),
    prior=DiagonalCovariance([4.0, 9.0]),
    forward_model="linear",
)
result = goal_posterior_covariance(hessian, (1.0, 2.0))
round(result.variance, 6)  # 4.4
result.label  # 'exact_linear_gaussian'
result.error_bound < 1e-8  # True
result.jacobian_counts.forward == result.hessian_applications  # True
low = goal_posterior_covariance(hessian, (1.0, 2.0), method="low_rank", rank=2)
round(low.variance, 6)  # 4.4
round(low.smallest_retained_eigenvalue, 6)  # 4.0
```

With `G = I` the posterior variance of the goal `m1 + 2 m2` is
`c' H^-1 c = 1 / (5/4) + 4 / (10/9) = 4/5 + 18/5 = 22/5 = 4.4`. Each application of `H` costs one product with `J` and one with
`J'`, which the counts show. Only one goal is handled per call; use
`inverse.qoi_posterior_covariance` for a matrix of goals.

## 17. SPD matrices and a Riemannian trust region

The set of symmetric positive-definite matrices with the metric
`<U, V>_P = tr(P^-1 U P^-1 V)` is a manifold. Its Riemannian gradient is
`P sym(G) P`, not the symmetric part of the Euclidean gradient `G`. The
exponential map keeps every iterate symmetric and positive definite without any
eigenvalue clipping, and a matrix that is not positive definite is refused.

`riemannian_trust_region` minimizes over any manifold with a Hessian action. It
solves the tangent model by Steihaug CG, retracts, and accepts or rejects the
step by the ratio of actual to predicted reduction. `check_second_order` is a
Taylor test of the gradient and the Hessian along the retraction.

```python
import math
from probstat.optimization import (
    SymmetricPositiveDefinite,
    riemannian_trust_region,
    check_second_order,
)

spd = SymmetricPositiveDefinite(1)
spd.exponential((2.0,), (1.0,))[0]  # 3.29744
spd.distance((2.0,), (9.0,))  # 1.50408

m = SymmetricPositiveDefinite(2)
m.check_point((2.0, 1.0, 1.0, 2.0))  # 0.0
m.exponential((2.0, 1.0, 1.0, 2.0), (1.0, 0.0, 0.0, 0.0))[0]  # 3.42160

# f(P) = tr(A P) - log det P over 2 x 2 SPD matrices has its minimum at P = A^-1
a = ((2.0, 0.5), (0.5, 1.0))
def f(x):
    # log det of a 2 x 2 matrix from its determinant
    det = x[0] * x[3] - x[1] * x[2]
    return a[0][0] * x[0] + a[0][1] * x[2] + a[1][0] * x[1] + a[1][1] * x[3] - math.log(det)
def grad(x):
    det = x[0] * x[3] - x[1] * x[2]
    inv = (x[3] / det, -x[1] / det, -x[2] / det, x[0] / det)
    return (a[0][0] - inv[0], a[0][1] - inv[1], a[1][0] - inv[2], a[1][1] - inv[3])
def hess(x, v):
    det = x[0] * x[3] - x[1] * x[2]
    inv = ((x[3] / det, -x[1] / det), (-x[2] / det, x[0] / det))
    vm = ((v[0], v[1]), (v[2], v[3]))
    t = [[sum(inv[i][k] * vm[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    u = [[sum(t[i][k] * inv[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    return (u[0][0], u[0][1], u[1][0], u[1][1])

result = riemannian_trust_region(m, f, grad, hess, (1.0, 0.0, 0.0, 1.0))
result.status  # 'converged'
round(result.x[0], 6), round(result.x[1], 6)  # (0.571429, -0.285714)
check = check_second_order(m, f, grad, hess, (1.0, 0.0, 0.0, 1.0), (0.5, 0.2, 0.2, -0.3))
round(check.hessian_slope)  # 3
```

On the scalar manifold the exponential map is `p exp(u/p)`, so the first value
is `2 exp(1/2)` and the distance is `|ln(9/2)|`. The minimizer of
`tr(AP) - log det P` is `A^-1`, whose first row is `(4/7, -2/7)` because
`det A = 7/4`. The Hessian slope of the Taylor test is 3 when the connection
term of the Hessian is present.

Negative curvature at a stationary start (a maximum or a saddle) is invisible
to any first-order test. `escape_saddles=True` runs a dense second-order test
there, and the result says whether such a test ran: `second_order_checked` and
`minimum_curvature` (the smallest Hessian eigenvalue at the last point where the
test ran; `nan` if none ran). A run that ends `converged` with
`second_order_checked == False` shows first-order stationarity only. A start
close to a saddle leaves it by itself only while the gradient at the start
exceeds the tolerance.

`riemannian_steepest_descent` and `check_gradient` also work on
`SymmetricPositiveDefinite`, because they use `riemannian_gradient` where a
manifold has one. Conjugate gradient needs a transport and refuses it. A product
manifold with an SPD factor is refused by every method.

## 18. Incomplete factorization and SSOR preconditioners

`ilu0`, `ic0` and `ssor` build a preconditioner from a `CSRMatrix`. Each one is
an operator whose `matvec` SOLVES `M z = r` (it is the action of `M^-1`) and
whose `rmatvec` solves `M' z = r`. Each declares a property (`"spd"` or
`"general"`), counts its applications and reports its setup cost as operation
counts.

- `ilu0` keeps the sparsity pattern of `A`: `L U` equals `A` at every stored
  position, and the fill outside it is dropped. It is declared general.
- `ic0` needs a symmetric matrix with a positive diagonal. When a pivot is not
  positive it either refuses (`shift="none"`) or factors `A + alpha diag(A)` for
  a growing `alpha`. Every attempt is recorded, and a `RuntimeWarning` is issued
  when a shift above zero was needed. Success of IC(0) does not show that `A` is
  positive definite: an indefinite matrix with a positive diagonal ends in a
  heavy shift.
- `ssor` is a splitting and needs no factorization.
- `preconditioned_cg` and `preconditioned_minres` refuse a preconditioner that
  is not declared SPD. An operator with no declaration needs `assume_spd=True`;
  the check reads a declaration and does not test the operator.
  `preconditioned_gmres` accepts any of them.
- `preconditioner_study` runs the solvers over a list of preconditioners and
  returns one row per pair, with operation counts and a recomputed residual.

```python
from probstat.linalg import (
    conjugate_gradient, from_triplets, ic0, ilu0, preconditioned_cg,
    sparse_poisson_2d, ssor,
)
A = sparse_poisson_2d(12)
b = [1.0] * 144
plain = conjugate_gradient(A, b, tolerance=1e-8)
pre = ic0(A)
with_ic = preconditioned_cg(A, b, pre, tolerance=1e-8)
with_ic.iterations < plain.iterations  # True
pre.shifted  # False
pre.declared_property  # 'spd'
ilu0(A).declared_property  # 'general'
ssor(A, omega=1.5).declared_property  # 'spd'
try:
    preconditioned_cg(A, b, ilu0(A))
except ValueError:
    refused = True
refused  # True
rows = [[3.0, -2.0, 0.0, 2.0], [-2.0, 3.0, -2.0, 0.0],
        [0.0, -2.0, 3.0, -2.0], [2.0, 0.0, -2.0, 3.0]]
K = from_triplets((4, 4), [(i, j, v) for i, r in enumerate(rows)
                           for j, v in enumerate(r) if v]).to_csr()
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # the shift is reported by a RuntimeWarning
    shifted = ic0(K)
shifted.shift_attempts[0].failed_row  # 3
round(shifted.shift, 3)  # 0.256
len(shifted.shift_attempts)  # 10
```

The matrix `K` is symmetric positive definite, yet its zero-fill factorization
breaks down at the fourth row, and the shift schedule (`1e-3`, doubling) needs
ten attempts, the first one without a shift. A large shift gives a preconditioner close to a scaled diagonal,
so read `shift` before trusting an iteration count. On the 2-D Poisson matrix
IC(0) needs no shift and fewer conjugate-gradient iterations than the plain
method. An iteration count belongs to its matrix and its tolerance, and no
general speedup follows; with pure Python arithmetic one application of
`M^-1` can cost more than one product with `A`, so fewer iterations can still
mean more time.

## 19. Sparse direct factorization with a fill-reducing ordering

A sparse Cholesky factorization separates the work in the classical way. The
ordering `P` is chosen from the graph of the matrix. The elimination tree and
the exact pattern of the factor `L` of `P A P'` follow from the pattern alone,
so the fill-in and the operation count are known before any value is read
(`symbolic_cholesky`). The numeric phase then fills that pattern row by row.

- A pivot that is not positive is refused (`status` `'singular'`, no factor,
  `solve` raises). It is never shifted.
- For an arrow matrix with the hub numbered first every column fills (6 new
  entries for 5 unknowns). Numbered last, there is no fill, and both reverse
  Cuthill-McKee and minimum degree find such an order by themselves.
- `sparse_ldl_quasidefinite` factors `[H A'; A -D2]` (`H`, `D2` symmetric
  positive definite) in a static order. Every primal pivot is positive and every
  dual pivot negative, so the inertia is `(n, m, 0)` without pivoting. It
  certifies the two blocks by their own Cholesky factors, because the pivot
  signs alone do not prove quasi-definiteness.
- Everything is pure Python with storage `O(nnz(L) + n)`. It is a reference and
  an oracle, not a fast solver.

```python
from probstat.linalg import (
    from_triplets,
    sparse_cholesky,
    sparse_ldl_quasidefinite,
    symbolic_cholesky,
)

n = 5
arrow = [(i, i, 5.0) for i in range(n)]
arrow += [(0, j, 1.0) for j in range(1, n)] + [(j, 0, 1.0) for j in range(1, n)]
a = from_triplets((n, n), arrow)
natural = symbolic_cholesky(a, "natural")
natural.parent  # (1, 2, 3, 4, -1)
natural.column_counts  # (4, 3, 2, 1, 0)
(natural.nnz_factor, natural.fill_in, natural.flops_cholesky)  # (15, 6, 55)
rcm = symbolic_cholesky(a, "rcm")
rcm.permutation  # (4, 3, 2, 0, 1)
(rcm.nnz_factor, rcm.fill_in, rcm.flops_cholesky)  # (9, 0, 17)
md = symbolic_cholesky(a, "min_degree")
md.permutation  # (1, 2, 3, 0, 4)
f = sparse_cholesky(a, "min_degree")
f.status  # 'converged'
[round(v, 6) + 0.0 for v in f.solve([9.0, 6.0, 6.0, 6.0, 6.0])]  # [1.0, 1.0, 1.0, 1.0, 1.0]
bad = from_triplets((2, 2), [(0, 0, 1.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 1.0)])
refused = sparse_cholesky(bad, "natural")
(refused.status, refused.failed_index, refused.failed_pivot)  # ('singular', 1, -3.0)
k = from_triplets(
    (3, 3),
    [(0, 0, 2.0), (1, 1, 2.0), (2, 2, -1.0)]
    + [(0, 2, 1.0), (2, 0, 1.0), (1, 2, 1.0), (2, 1, 1.0)],
)
ldl = sparse_ldl_quasidefinite(k, 2, "natural")
(ldl.status, ldl.inertia, ldl.diagonal)  # ('converged', (2, 1, 0), (2.0, 2.0, -2.0))
[round(v, 9) + 0.0 for v in ldl.solve([3.0, 3.0, 1.0])]  # [1.0, 1.0, 1.0]
```

The arrow matrix has the hub in row 0. The natural order eliminates it first,
so the factor has 15 stored entries against 9 for the reverse Cuthill-McKee
order. The failed factorization of the last matrix uses the natural order, so
the failing pivot is the second one, original index 1, with the value
`1 - 4 = -3`. The quasi-definite matrix has blocks `H = diag(2, 2)` and
`-D2 = (-1)`; its dual pivot is `-1 - 1/2 - 1/2 = -2`.

## Common pitfalls

- `from_triplets` keeps a position whose duplicates cancel as a stored `0.0`
  (it counts in `nnz` and in the stored pattern): use `explicit_zeros="drop"`
  or `eliminate_zeros()` if the pattern must not contain it. A scaled matrix
  (`scale(0.0)`) also keeps its structure.
- The sparse matrices are immutable and `transpose()` keeps the format: to
  change the format use `to_csc()` or `to_csr()`. `to_dense` has no default
  size limit on purpose. A free-free bar from `assemble_bar_stiffness` is
  singular and says so in `rigid_modes`; no shift is added for you.
- A small restart length can stall on a non-normal operator: GMRES(1) makes no
  progress when `r'A r = 0` (a plane rotation), although GMRES(2) solves it in
  two steps. `stop_reason == "stagnation"` is a heuristic signal; raise
  `restart` before raising the iteration budget.
- A small residual is not a small error: the forward error can be the
  condition number times the relative residual. The preconditioner is an
  approximate inverse `P`, applied on the right. With a preconditioner that
  changes between calls use `flexible=True`; otherwise the fixed-`P` algebra no
  longer holds (the reported true residual stays honest, the run just does not
  converge).
- `tolerance=0` (or `b = 0` with a nonzero start and `atol=0`) asks GMRES for
  an exactly zero residual. A solve that reaches rounding level is then
  reported as stagnation or as an exhausted budget, never as success. Give
  `atol > 0`.
- With a preconditioner the reported `residual_norm` and `residual_history` of
  `minres` are `P`-norm estimates; only `true_residual_norm` is Euclidean, and
  success is declared on the Euclidean one. `P` must apply `M^-1` (a solve),
  not multiply by `M`; a probe checks symmetry but cannot certify positive
  definiteness. After a callback stop `converged` is `False` and `status` is
  `"cancelled"`.
- The multiplier sign follows `L = f + lambda'(A x - b)`: `lambda = -4` for the
  `diag(2, 4)` example and `df*/db = -lambda`. A solver with the opposite
  convention returns `+4`; `kkt_residual` of the right point with the wrong
  sign has a stationarity residual of 8.
- A KKT matrix is never positive definite when there is a constraint (it has
  `m` negative eigenvalues), so conjugate gradients on the whole matrix stops
  with a curvature breakdown. Use the indefinite factorization, the null-space
  route or MINRES, and look at the inertia `(n, m, 0)` before calling a
  stationary point a minimizer. A stationary point with a negative reduced
  curvature is returned with `is_minimizer = False` and status
  `unbounded_certified`, never as a solution.
- Rows of very different size need scale-aware decisions. The factorization
  equilibrates symmetrically by powers of two, the rank test scales every row
  to unit maximum entry, and `constraint_scaling=True` maps the multipliers
  back (`lambda = T lambda_hat`). A KKT matrix with rows scaled by `1e-6` was
  called singular by an absolute drop threshold before the equilibration was
  added. A regularized solve is a solve of a different problem: the shifts are
  returned and the residual is computed on the original one; a regularized
  point that misses the tolerance has status `stagnation`.
- An absolute gradient tolerance can be out of reach when `|f|` is large: the
  line search may find no representable decrease, and `minimize_lbfgs` returns
  `status="stagnation"` with `converged=False`. `stop_reason="resolution"` is a
  heuristic label for this (the estimated decrease `0.5 g'Hg` is below
  `16 eps |f|`); it is not established that rounding is the cause. Loosen the
  tolerance or shift and scale the objective.
- At a bound the raw gradient is not small: judge a box solution by
  `result.kkt` (signs, multipliers) or `projected_gradient_residual`, and note
  that `BoxResult.gradient_norm` is the projected residual, not `||g||`.
  `minimize_box_projected` is not L-BFGS-B and does not accept a start outside
  the box.
- `initial_damping` of `operator_least_squares` is absolute and `D` is the
  identity by default. With parameters of very different scale the relative
  gradient test can stop on a wrong weak parameter (the gradient component of a
  parameter whose column of `J` is small is invisible). Pass `scaling` (the
  diagonal of `D`) or rescale the parameters. The Marquardt column-norm scaling
  of the dense routine is not computed, because it needs one product per
  parameter.
- Converging with `J'r = 0` is not a statement about rank or uniqueness. For a
  rank-deficient `J` the run ends at the point of the solution set reached from
  `x0` by steps in the row space of `J`; a different start gives another
  minimizer with the same cost, and the result has no rank field. A tiny
  accepted step with a poor or unresolved gain ratio is `small_step`
  (stagnation), not convergence. Set `adjoint_tolerance` to the accuracy of the
  products (finite-difference products need about their own accuracy) and still
  run `adjoint_test`.
- `trust_region_newton_cg` stopping with `"gradient"` at a saddle is
  first-order stationarity only; a negative-curvature step to the boundary is
  a model decrease, not a convexity certificate.
- `converged=True` of a Riemannian run means the tangent gradient norm met its
  absolute tolerance: a saddle or a maximum qualifies. A start exactly at `e3`
  of the Rayleigh quotient stops at iteration zero, and a run confined to the
  `e2`-`e3` plane ends at the saddle `e2`. Use `riemannian_hessian_eigenvalues`
  before calling a point a minimum. On a Stiefel manifold an objective
  invariant under `X -> X Q` has `p(p-1)/2` zero Hessian eigenvalues by
  symmetry, not by degeneracy of the problem.
- The Armijo test of the Riemannian methods compares function values, so
  gradient tolerances near `sqrt(eps)` (about `1e-8` for `|f|` of order one)
  can end as `max_iterations`, and the result then says `converged=False`.
- A fixed batch is one draw of a random function: `solve_saa` minimizes it very
  accurately and says nothing about `E f` by itself. Use `replicated_saa` and
  read `lower_bound_se`, `gap_ses` and the holdout standard errors, and do not
  reuse the `holdout` partition to choose settings (use `tuning`).
- Excluding failed scenarios (`failure="exclude"`) changes the average if the
  failure depends on the decision or the noise; the failure rate is reported
  for this reason. `"penalty"` replaces the loss by a constant with zero
  gradient, so the objective is discontinuous where a scenario starts to fail.
- `SGDResult.converged` is always `False`; judge the averaged iterate on an
  independent sample. The Robbins-Monro conditions on the steps are typical
  hypotheses, not a guarantee, and the momentum rule (velocity equals the
  realized displacement) has no convergence claim.
- The smoothed CVaR is not the CVaR: it is never smaller and can exceed it by
  `tau log 2 / (1 - alpha)`, which grows as `alpha` approaches one. Report the
  bound with the value, and do not use it to decide a compliance question.
- A radius is a modelling choice. The L1 radius `rho` bounds `||q - p||_1`,
  which is twice the total-variation distance. The L1 ball may put mass on a
  scenario of probability zero, while the KL ball cannot (zero probabilities
  are refused or removed and listed). A larger radius needs no justification
  from the code and none is given.
- A plug-in variance gradient (divisor `n`) is smaller than the unbiased one by
  `(n - 1) / n` in its variance part; choose the convention on purpose.
- A robust design over an ellipsoid is not a chance-constrained design for the
  same level beyond the single affine form: the set has no stated probability
  unless a model supplies it. A sampled search that finds no violation proves
  nothing.
- Zero failures in `n` trials bound the probability by `1 - (1 - c)^(1/n)`; they
  do not show it is zero, and they do not apply to trials used to choose the
  design. `minimize_scenario_maximum` is local and always `certified=False`;
  near a zero iterate pass `typical_scale` if you call `minimize_constrained`
  directly.
- Dividing by the scales where the chain rule multiplies: the gradient of
  `f(S z)` is `S g`, not `S^-1 g`. A Taylor scan of the scaled objective with
  the wrong map shows slope 1 instead of 2. Forgetting `omega` in the
  multiplier: with the objective multiplied by `omega`, the scaled multiplier is
  `omega lambda / t`. A convergence test on `||g_z||` after scaling is a
  different test from one on `||g_x||`.
- `no_dense_guard` (a test helper) patches the name `materialize` in `probstat`
  modules. A test module that did `from probstat.linalg import materialize`
  keeps the original, so call it through the package. A guard patches names, not
  behaviour: densifying through `matvec` is invisible to it.
- The library's `normal_linear_chance_margin` is the margin of
  `P(a'x <= b) >= 1 - eps` and is non-negative when feasible; formulations
  written as `g <= 0` have the opposite sign.
- The inequality multiplier sign is `L = f + nu'(A_in x - b_in)`, `nu >= 0`: for
  `min (x - 2)^2` with `x <= 1` it is `+2`. A row scaled by `s` has multiplier
  `nu / s`; compare multipliers only after mapping back (the solver does). The
  same holds for the interior-point method: a constraint written `1 - x <= 0`
  instead of `x - 1 <= 0` is a different problem, and a negative `nu` or a
  nonzero dual-sign component is a wrong sign somewhere, not a numerical error.
  Bound multipliers of `minimize_interior_point` are in `lower_multipliers` and
  `upper_multipliers`, not in `inequality_multipliers`.
- A certificate is a statement about the data as stored. Rows that are parallel
  only up to one rounding unit (`(1, 0.1)` and `-(1, 0.1')`) give an exactly
  feasible system far away, so the status is `suspected_infeasible`, not
  `infeasible_certified`. A Farkas vector with `A'y` small but not zero proves
  infeasibility only in a box: `x + y + 1 <= 0`, `-x - (1 + 1e-10) y <= 0` is
  feasible at a point with entries of size `2e10`. A positive semidefinite `H`
  may have many solutions (`solution_unique` is `False`) and, at a degenerate
  vertex, many multipliers.
- `dual_lower_bound` of `solve_convex_qp` is a lower bound only for a converged
  solution with `nu >= 0` and positive definite `H`. For a singular `H` it is an
  approximation, at rounding-level stationarity only; otherwise it is `nan`. A
  weakly active row (`nu = 0`) does not pin the solution to its boundary:
  `min 0` subject to `x <= 0` has every `x <= 0` as solution.
- A small barrier residual is not optimality: at `mu = 0.1` the barrier solution
  of `min (x - 2)^2`, `x <= 1` is `x = 0.952...`. `converged` is decided on the
  original KKT residual of the returned point, so read `result.kkt` and
  `result.mu`, not `result.barrier_residual`.
- A constraint row of size `1e-6` (or `1e6`) distorts a tolerance given in the
  units of the row. The divisors of the stopping test are computed from the
  multipliers of the SCALED problem, so `constraint_scaling="row_norm"` (or the
  block `scale`) repairs a row of size `1e-12`, and a tolerance does not. A tiny
  OBJECTIVE is converged in its own units: `min 1e-10 (x - 2)^2`, `x <= 1` from
  `x0 = -3` ends `converged` near `x = -3.45`, because its gradient is below the
  tolerance everywhere. The message says the stationarity test is vacuous, and
  `objective_scale = 1e10` reaches `x = 1`. No automatic objective scaling
  exists.
- `converged` of the interior-point method is first-order: a saddle (`min -x1 x2`
  on an ellipse from `(0, 0)`) is returned, and a singular Jacobian (`x^2 = 0`)
  converges to `x` of about `6e-5` with `licq == "fails"` in the message. With
  a weakly active bound the accuracy is about `sqrt(mu)` in the multiplier and
  in the distance to the bound; with redundant equality rows only a combination
  of the multipliers is determined. Do not differentiate the solution map from a
  converged solve (`derivative_claim = "none"`).
- The mixed callback `lagrangian_mixed` of `kkt_solution_map` is the derivative
  with respect to `theta` of the whole Lagrangian gradient, including the
  multiplier-weighted parameter dependence of the constraint gradients (for
  `theta x = 1` it is `lambda`, not zero). Omitting it returns the derivative of
  another problem with every residual small; `finite_difference_study` against
  re-solves catches it.
- Weak activity depends on the tolerances: a solution computed to 1e-6 can be
  classified as weakly active at the default 1e-8 threshold of a clean record,
  and a loose threshold refuses a regular problem. A refusal as `singular` (for
  example for `min (x - theta)^4`) means that the implicit system cannot certify
  the derivative, not that the solution map is not smooth. The older
  `residual_implicit_tangent` differentiates the residual it is given: for
  `F = u - theta` that is the smooth equation, not the bound problem, and with
  the residual `min(u, u - theta)` at `theta = 0` it returns `-0.0` with
  `certified=True`, a one-sided value. The condition estimate of the new module
  is a lower bound.
- A solver that "succeeded" is not a converged state: `ReducedFunctional`
  recomputes the residual of the returned state, and an unconverged, singular or
  non-finite state makes `value` and `gradient` raise `StateSolveError`. An
  adjoint solve that ignores the transpose on a nonsymmetric `R_u` is caught
  only because the adjoint residual is recomputed from `R_u' p + Q_u`; keep
  `state_product` independent of the solver.
- A relative residual test with the start residual as scale refuses exact solves
  of badly scaled systems (a second-difference matrix on a fine mesh: the
  residual of a backward-stable solve is `eps |A||u|`). Give the model a
  `residual_scale`; for an operator `A` pass its entrywise absolute value as
  `absolute_a`, otherwise the scale is `|A u|`, which can be far smaller. A
  start residual that is not finite (`R = 1/u - m` at `u = 0`) is `nonfinite`:
  give an `initial_state` or a `residual_scale`. Raise `SingularStateError` (or
  any `ArithmeticError`) from a solve callback to say `R_u` is singular; a
  `ValueError` is not read as singular and propagates.
- The state cache holds one state keyed on `m` and `model_version`. Changing a
  mesh, coefficient or data array behind the callbacks is invisible to it. The
  discrete adjoint gradient is the gradient of the discrete objective in the
  Euclidean inner product: a mass matrix `M` needs `M^-1 g`, and it is not the
  discretized continuous adjoint.
- A small residual does not bound the error of `c'x` of a goal variance by
  itself; the error is `x'r + r'H^-1 r`. The reported interval is only as good
  as its assumptions: a noise object that is not a library covariance gets no
  bound (supply `ell` and read the label `residual_caller_ell` as the caller's
  claim), and a Jacobian whose `rmatvec` is not its adjoint is refused by the
  symmetry probe only when the error is visible. Run `linalg.adjoint_test` on a
  new operator.
- `H^-1` of a nonlinear problem is the Laplace approximation: for `G(m) = m^2`,
  `y = 1`, prior variance 4 the Gauss-Newton variance at `m = 1` is `4/17`
  (0.235) while a quadrature of the bimodal posterior gives 0.822. The low-rank
  bound `tau ||(I - V V')P'c||^2` is loose when the omitted spectrum is far
  below the smallest retained eigenvalue (6.8 against an actual excess of 0.325
  in the test) and holds only for exact leading eigenpairs. Do not pass `rank`
  or `oversampling` to a Krylov route, or `max_iterations` or
  `smallest_eigenvalue_lower_bound` to the low-rank route: they raise
  `ValueError`. The Jacobian counters of an operator are cumulative; a result
  reports the difference of one call.
- `project_tangent` of the SPD manifold is the Frobenius projection `sym`; the
  affine-invariant gradient is `P sym(G) P` (`riemannian_gradient`). Code that
  uses `project_tangent` as the gradient is wrong on SPD. A retraction result
  that is numerically singular raises: the quadratic retraction is positive
  definite in exact arithmetic and is refused once the condition number of the
  result exceeds `1/(16 n eps)` (step norms above about 1e8). Positive
  definiteness is refused for every tolerance, `math.inf` included; the
  tolerance of `check_point` is for symmetry only.
- Dropping the term `sym(V sym(G) P)` of the SPD Hessian action leaves a correct
  gradient and a wrong Hessian: the Taylor error along the geodesic has slope 2
  instead of 3, and `check_second_order` shows it. A Riemannian trust region
  started exactly at a saddle or maximum stops at once with `converged`
  (gradient zero): that is first-order stationarity, not a minimum. Use
  `escape_saddles=True` or perturb the start. A start in an invariant subspace
  stays there: MI-42 from a point with `x_1 = 0` converges to the saddle `e2`,
  not to `e1`. `escape_saddles` builds a dense Hessian and is refused above an
  ambient size of 400.
- The action of the preconditioners of `ilu0`, `ic0` and `ssor` is a solve with
  `M`: `ilu0(A).matvec(r)` is `(L U)^-1 r`, not `L U r`. ILU(0) of a symmetric
  matrix is declared general (`L D L'` with a possibly negative `D`); use `ic0`
  or `ssor` for CG and MINRES. A symmetric positive-definite matrix can have no
  IC(0) factor. The default policy then shifts the diagonal and says so
  (`shift`, `shift_attempts`, a `RuntimeWarning`); use `shift="none"` to refuse.
- After a callback stop `converged` is `False` in `conjugate_gradient`, `cgls`,
  `lsqr`, `lsmr`, `minres` and `gmres`. `stop_reason` is `"callback"` and
  `status` is `"cancelled"`. Code that treated a callback stop as success must
  now test the residual it cares about. The same holds for the
  `krylov.converged` of an iterative-regularization result.
- The setup of ILU(0) is not `O(nnz)` in time for every pattern: for each stored
  `(i, k)` it scans row `k`, so a matrix with a dense row and column is
  quadratic in `n` (`setup_cost.index_probes`) although the counted
  multiply-adds stay linear. The test helper `RemainderTable.window_slope` warns
  when a window holds `nan` slopes (exact cancellations), and `strict=True`
  refuses it.
- `status == 'converged'` of a sparse factorization means "completed". A failed
  one (`'singular'`, `'nonfinite'`, `'invalid_structure'`) holds no factor, and
  its `solve` raises `SparseFactorizationError`: test the status. A relative
  pivot threshold of `1e-12` refuses a matrix whose pivot lost twelve digits;
  the smallest accepted ratio is reported in `min_pivot_ratio`.
- The ordering decides the fill, not the values. Natural order on a saddle-point
  chain with all dual variables last filled 377,749 entries against 3,499 for
  reverse Cuthill-McKee and minimum degree (500 blocks). Measure
  `symbolic_cholesky(...).nnz_factor` and `flops_cholesky` before a numeric run:
  pure Python ran between 1.8e6 and 3.1e6 counted operations per second on the
  development machine of ADR-0427, so a factorization of 100e6 operations takes
  about half a minute.
- Pivot signs do not prove quasi-definiteness: `[[-1, 1], [1, -0.1]]` has the
  right signs when the dual variable is eliminated first. Keep
  `check_blocks=True` unless both blocks are known to be positive definite. The
  matrix must be exactly symmetric; a matrix symmetric to rounding is refused.
  Stored zeros are ignored, so a pattern built with explicit zeros does not
  create fill.

## References

[REF-GOLUB-VANLOAN-2013], [REF-NOCEDAL-WRIGHT-2006], [REF-PAIGE-SAUNDERS-1982],
[REF-FONG-SAUNDERS-2011], [REF-LANCZOS-1950], [REF-MORE-1978],
[REF-GRIEWANK-WALTHER-2008], [REF-ROCKAFELLAR-URYASEV-2000],
[REF-ROCKAFELLAR-URYASEV-2002], [REF-POLYAK-JUDITSKY-1992],
[REF-BECK-TEBOULLE-2009], [REF-BERTSEKAS-1982], [REF-CLOPPER-PEARSON-1934],
[REF-BLAND-1977].
