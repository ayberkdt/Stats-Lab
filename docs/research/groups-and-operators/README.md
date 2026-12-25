# Lie groups and operators: audit, order of work and acceptance targets

Written on 2026-12-24 against the branch `tensor-mathematics` at `6ca8c410`, **before**
any code of this branch. The targets in section 4 were fixed before the first
measurement. If a target is missed, the reports of section 6 say so; the number here is
not changed.

## 1. What exists

The class of every proposed method: **1** already there, **2** partly there, **3** the
mathematics is there and the method is not, **4** missing, **5** does not fit.

### Lie algebras, groups and manifolds

| Method | Class | What was found |
|---|---|---|
| Integration on matrix groups | 1 | `dynamics.geometric`: `integrate_on_group`, `magnus_propagator`, `RigidBody` |
| Exponential and logarithm of SO(3) | 1 | `rotation_exponential`, `rotation_logarithm`, `measurement.Quaternion`; each in floats only |
| Poses (SE(2), SE(3)), extended poses SE_2(3), products | 4 | nothing; no adjoint, no Jacobian of the exponential |
| Lie algebra as an object (structure, radical, Levi factor, type) | 4 | nothing |
| Baker-Campbell-Hausdorff series, errors of splitting methods | 4 | nothing; composition methods have fixed coefficients |
| Spheres, Stiefel, SPD, fixed rank, products | 1 | `numerics.optimize`: retractions, transports and Hessians for optimizers |
| Grassmann manifold | 4 | nothing |
| Curves, interpolation | 2 | `slerp`, `squad` for quaternions; no curve on another group, no accelerations |
| Intrinsic means | 4 | nothing; no statement about uniqueness |
| Brackets of vector fields | 1 | `numerics.geometry.lie_bracket`, exact with fractions |
| Controllability and observability of nonlinear systems | 4 | linear systems only |

### Probability and filters on groups

| Method | Class | What was found |
|---|---|---|
| Laws on circles, spheres and rotations | 4 | nothing; no Bessel functions except inside one test |
| Fourier analysis on SO(3) | 4 | nothing |
| Rotation with uncertainty | 2 | `rotate_with_attitude_uncertainty` (orders 1 and 2), chains of links |
| Covariance of a product of poses | 4 | nothing |
| Kalman, extended, unscented and particle filters | 1 | `inverse.filtering`, for states in a vector space |
| Attitude filter | 2 | `engineering.aerospace`: one axis with gyro bias, linear |
| Invariant, unscented and particle filters on groups | 4 | nothing |
| Attitude from directions, rotation and pose graphs | 4 | nothing |

### Functions of matrices and operators

| Method | Class | What was found |
|---|---|---|
| Matrix exponential | 2 | `matrix_exponential`: Taylor of degree 18 with scaling, no error estimate |
| Eigenvalues of general matrices | 1 | `eigen_nonsymmetric`; no Schur form in the interface |
| Logarithm, roots, sign, powers, derivatives, condition | 4 | nothing |
| `exp(A) v` without `exp(A)`, exponential integrators | 4 | nothing |
| Pseudospectra, numerical range, transient growth, stability radius | 4 | nothing |
| Lyapunov equations | 2 | dense and small; no Sylvester equation, no low rank |
| Riccati equations | 2 | dense and small |
| Gramians, balanced truncation | 4 | nothing |
| DMD, EDMD, POD, operator inference, SINDy | 1 | `uq.surrogates`; EDMD reports eigenvalues **without** a test for false ones |
| Koopman generator, transfer operators, Ulam, coherent sets, Carleman | 4 | nothing |
| Markov chains and processes | 1 | `stats.processes`; no metastable sets |
| Diffusions on grids, exit times, committors | 1 | `dynamics.stochastic` |
| Covariance operators, Karhunen-Loeve | 1 | `stats.processes` |
| Fredholm and Volterra equations, Fredholm determinants | 4 | one kernel matrix for inverse problems |

### Sets, safety and the rest

| Method | Class | What was found |
|---|---|---|
| Boxes, affine forms, zonotopes, Taylor models | 1 | `numerics.verified` |
| Reachable sets of linear systems with disturbances | 1 | `linear_reachable_sets` |
| Verified flows of nonlinear systems | 1 | `verified_flow`, `verified_flow_map` |
| Constrained zonotopes, ellipsoids, support functions | 4 | nothing |
| Lyapunov functions, regions of attraction with rational certificates | 1 | `dynamics` |
| Barrier certificates, invariant sets | 3 | the certificates of sums of squares are there |
| Randomized SVD, traces, Lanczos quadrature | 1 | `numerics.linalg` |
| Stochastic partial differential equations | 4 | nothing |
| Persistent homology, fractional derivatives | 4 | nothing |

## 2. What depends on what

```text
Lie algebras ── BCH series ── groups ──┬── curves, means
                                       ├── harmonic analysis on SO(3) ──┐ (exact answers)
                                       ├── laws on spheres and groups ──┼── covariance of products
                                       └── filters, attitude, graphs ───┘
brackets of vector fields ── controllability, observability

Schur form ──┬── functions of matrices ── derivatives, condition
             ├── pseudospectra, numerical range ── transient growth, stability radius
             └── Sylvester ── low-rank equations ── balanced truncation
exp(A) v with a bound ── exponential integrators, generators of processes

EDMD with residuals ──┬── measure-preserving form, spectral measures
                      ├── generators of flows and diffusions ── rates with two bounds
                      └── Ulam ── proved densities; metastable and coherent sets
polynomial systems ── Carleman with a bound; barrier certificates
```

## 3. Order of work

1. Lie algebras and groups. Everything about rotations and poses rests on them.
2. Laws, harmonic analysis and filters. The harmonic analysis comes first, because it gives
   exact answers against which the approximations are measured.
3. Functions and spectra of matrices that are not normal.
4. Koopman and transfer operators. They need the spectra of step 3.
5. Matrix equations, model reduction, integral equations.
6. Controllability, sets and barrier certificates.
7. Randomized, multiscale, stochastic partial differential equations, topology and
   fractional calculus, only as far as the first six steps leave room and only with a use
   inside this library.

## 4. Targets, fixed in advance

"Reference" means a computation that shares no code with the method: 50 or more digits with
another library, closed forms, or a different algorithm.

| Class of problem | Target |
|---|---|
| Structure of Lie algebras | Exact in rational numbers. Dimensions of the series, radical, Levi factor and type are right for at least 40 algebras from the literature and stay the same in 200 random changes of the basis |
| Baker-Campbell-Hausdorff | Coefficients exact up to degree 10. The proved remainder holds in 1,000 random pairs of matrices |
| Group operations | SO(2), SO(3), SE(2), SE(3), SE_2(3): exponential, logarithm, adjoint and both Jacobians within `1e-14` of the reference relative to the size of the result, in 2,000 random cases each, with angles from `1e-300` to `pi - 1e-9` |
| Cut locus | A logarithm that is not unique is reported in every case. Both signs of a quaternion give the same result |
| Intrinsic means | Where the call says the mean is unique, 20 other starting points end there in 500 random sets. Sets without a unique mean are never called unique |
| Directional laws | Normalizing constants within `1e-11` of the reference for concentrations from `0` to `1e6`. Moments from the constant agree with quadrature within `1e-9` |
| Harmonic analysis on SO(3) | Transform and back within `1e-11` up to degree 32. Convolution agrees with quadrature within `1e-10` |
| Covariance of products | Against the exact harmonic answer the error of the second-order formula falls with the fourth power of the angle, that of the fourth-order formula with the sixth: observed exponents within 0.3 |
| Filters on groups | With models that satisfy the assumptions, the mean normalized error lies in its 99 % interval in 200 runs. The error of a group-affine system obeys its linear equation within `1e-12` |
| Global attitude and rotation averaging | No false certificate of optimality in 500 random problems, compared with many local searches. Problems without a certificate are reported |
| Controllability and observability | Exact ranks for at least 15 systems from the literature |
| Functions of matrices | Error at most `50 n` times the condition number times `2^-53` in 500 random matrices, normal, not normal, defective and nearly defective |
| `exp(A) v` | The error bound holds in all of 500 random cases and is at most 100 times the error in the median |
| Pseudospectra and growth | Upper and lower bounds contain the reference in all of 300 cases |
| Koopman operators | On systems with known spectra no false eigenvalue passes the residual test. For a map without eigenfunctions nothing but the constant passes |
| Rates of reversible diffusions | Lower and upper bounds contain the exact rate in every case with a closed form |
| Ulam's method with proof | Densities and Lyapunov exponents of maps with known answers lie in the enclosures; width at most `1e-2` with 4,096 intervals |
| Carleman linearization | The proved bound holds in all of 300 random systems. Outside its condition the call refuses |
| Matrix equations | Relative residual at most `1e-10`; agreement with the dense solvers within the condition of the problem; 10,000 unknowns in at most 60 s |
| Balanced truncation | The error of the transfer function is below the bound in all of 200 random systems |
| Integral equations | Closed-form solutions within `1e-10`; the Tracy-Widom distribution within `1e-10` of published values |
| Barrier certificates | Every certificate is checked in rational arithmetic. No unsafe system among 100 is certified |

### Further parts, fixed on 2026-12-25 before their code

The first six steps are done and leave room. These parts were added, again with targets that
were written down before the first line of code. A part that is not finished is named as such
in the reports.

What existed: nothing on conserved quantities, symmetries of differential equations, motion
planning with brackets, linear predictors with inputs, persistent homology, effective
properties of media, the Grassmann manifold or fractional derivatives (class 4). Used from
this library: exact linear algebra and the classification of Lie algebras, polynomials with
rational coefficients, enclosures of functions, sets and disturbed tubes, the solver for
quadratic programs.

| Class of problem | Target |
|---|---|
| Conserved quantities and symmetries of polynomial systems | Exact in rational numbers. Number of independent conserved quantities and type of the algebra right for at least 15 systems from the literature. Every conserved quantity is constant along solutions of a reference with 30 digits |
| Closed sets of observables (exact Koopman models) | In 100 systems made from linear ones by random polynomial changes of coordinates the closed set is found and predicts the state within `1e-10`. Moments of at least 6 processes with noise within `1e-10` of closed forms |
| Steering with brackets | At least 5 systems with 100 random pairs of start and goal each: the end lies within `1e-9` of the goal, or the call says that it failed; at least 95 of 100 succeed for every system |
| Koopman predictors with inputs | 300 random solutions of at least 5 systems stay in the predicted tubes at every step. No constraint is violated in 100 closed-loop runs that the call declares safe |
| Topology of sets of parameters | 200 random sets with known topology: no wrong Betti number, and at least 90 % decided |
| Modes of a sample | At the level 95 % the number of laws with one mode that are given a second one stays inside the 99 % range of the binomial law in 200 samples |
| Effective properties of periodic media | Both bounds contain the exact value in every case with a closed form. For smooth coefficients with contrast 10 on `128 x 128` cells the gap is at most 1 % |
| Subspaces and models that depend on parameters | Exponential and logarithm on the Grassmann manifold within `1e-12` of the reference. The interpolated model is closer than the nearest given one for at least 90 % of 50 parameters |
| Fractional derivatives | Mittag-Leffler function within `1e-12` of the reference relative to its size where it is not close to a zero. Solutions with known forms within `1e-8` |

### One more part, fixed on 2026-12-25 after the comparisons and before its code

Section 9 of [COMPARISONS.md](COMPARISONS.md) shows that barriers of polynomials miss safe states and that boxes answer only for given starts and a finite time.
The programme also asks for sets from which a controller can keep the limits, and for reachable sets of nonlinear systems on grids.

| Class of problem | Target |
|---|---|
| States from which limits can be kept, and least times to a target, for nonlinear systems with inputs and unknown forces | Six systems with a known answer, two of them with unknown forces and one with three states: no cell that is called safe has a state outside of the exact set, no cell that is called lost a state inside. At most 5 % of the volume stays undecided for two states and 20 % for three. 1,000 closed-loop runs with random forces keep the limits. The bounds of the least time contain the exact one for 1,000 random states |

## 5. Words for the strength of a result

As in the step on tensors: **proved** only when all rounding errors are inside the bound;
**bounded** when a theorem is evaluated with an allowance for rounding; **statistical** with a
confidence level; **estimated**; **assumed**. For sets the interface says **exact**, **inner**,
**outer** or **heuristic**. For spectra of operators the error of the finite basis, the error of
the data and the rounding error are reported separately; an eigenvalue of a finite matrix is
not called an eigenvalue of the operator without a residual.

## 6. Reports

Written at the end of the branch, next to this file. The sections above are not changed.

- [CAPABILITIES.md](CAPABILITIES.md): what exists now, what it promises, and how the parts depend on each other.
- [verification.md](verification.md): the targets of section 4 against what was measured, with the misses.
- [COMPARISONS.md](COMPARISONS.md): twelve questions for which a simpler method exists, with the cases in which it is as good.
- [LIMITATIONS.md](LIMITATIONS.md): what the parts do not do.
- [OPPORTUNITIES.md](OPPORTUNITIES.md): claims with their evidence, and questions that look open.
- [derivations.md](derivations.md): the mathematics behind every record of the registry.
- Decisions: [ADR-0637](../../adr/ADR-0637-lie-algebras-with-exact-arithmetic.md) to [ADR-0670](../../adr/ADR-0670-regions-that-a-controller-can-keep.md). Guides: steps A12 to A25 of
  the [learning path](../../learning-path.md).

Not done from the programme: systems whose state jumps or whose equations have kinks (an input can switch between equations), the equation of Hamilton and Jacobi as an equation (cells
answer its question with a proof), randomized least squares, elastic media and materials with a direction at every point, fractional derivatives in space and noise with a memory as an
input. A systematic search of the literature was not made either.
