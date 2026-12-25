# Tensor mathematics: audit, order of work and acceptance targets

Written on 2026-12-23 against `main` at `a96ba785`, **before** any code of this
branch. The targets in section 4 were fixed before the first benchmark. If a target is
missed, the reports of section 5 say so; the number here is not changed.

## 1. What exists

The class of every proposed method: **1** already there, **2** partly there, **3** the
mathematics is there and the method is not, **4** missing, **5** does not fit.

| Topic | Method | Class | What was found |
|---|---|---|---|
| Trains | TT-SVD, sum, product, inner product, norm, rounding | 2 | `TensorTrain`. A rank limit breaks the tolerance without a word; entries below about `1e-154` underflow in the norm, and the result is wrong without a message |
| Trains | rank-adaptive cross interpolation | 1 | `interpolate_tensor`, tested at random entries |
| Trains | functions of many variables | 1 | `fit_function_train`, mean, variance, Sobol indices |
| Operators | matrices in train format | 4 | nothing |
| Operators | `LinearOperator` and Krylov methods for full vectors | 1 | `numerics.linalg.operators`, `krylov`, `gmres`, `minres` |
| Solvers | ALS, MALS, AMEn, conjugate gradients and GMRES on trains | 4 | ADR-0624 left them out on purpose |
| Decompositions | sequential HOSVD, canonical form by ALS | 1 | `tucker_decomposition`, `canonical_decomposition` |
| Decompositions | HOOI | 3 | the start (HOSVD) is there |
| Decompositions | randomized TT-SVD | 3 | `randomized_svd` for operators is there |
| Decompositions | quantics (QTT), hierarchical Tucker | 4 | nothing |
| Decompositions | missing data, weights, outliers, nonnegative factors | 4 | nothing |
| Geometry of low rank | fixed-rank manifolds | 3 | `Manifold` protocol and four optimizers; no low-rank manifold |
| Dynamics | dynamical low-rank approximation | 4 | nothing |
| Derivatives | contraction, solves | 3 | forward and reverse differentiation of scalar programs |
| Probability | densities in train format | 4 | Gaussian, copula and transport-map models exist |
| Inverse problems | posterior, evidence and sampling from a train | 4 | MCMC, SMC, Laplace, ensemble methods exist |
| Equations | Poisson and parametric elliptic problems in many dimensions | 4 | finite elements in one and two dimensions with goal estimates |
| Equations | Fokker-Planck in many dimensions | 3 | `DiffusionGrid`: conservative scheme on full grids |
| Equations | Hamilton-Jacobi-Bellman in many dimensions | 3 | `solve_hjb` for one and two states |
| Certificates | interval and Taylor arithmetic, verified matrices | 1 | `numerics.verified`; no link to tensors |
| Calculus | metric, connection, curvature, geodesics, forms | 4 | Fisher information of single families only |

## 2. What depends on what

```text
kernels ── truncation report ──┬── train matrix ──┬── solvers ──┬── elliptic equations
                               │                  │             ├── Fokker-Planck
                               │                  │             └── Hamilton-Jacobi-Bellman
                               │                  └── inverse of Kronecker sums (proved error)
                               ├── decompositions (randomized, quantics, completion)
                               ├── tangent space ── low-rank dynamics
                               ├── derivatives of contractions and solves
                               └── square-root density ── sampling ── Bayesian inversion
recorded programs, series ──────── tensor calculus on manifolds (separate interface)
```

## 3. Order of work

1. Kernels and error accounting, because every later error statement rests on them.
2. Train matrices and solvers with independent residuals.
3. Decompositions, low-rank geometry, dynamics and derivatives.
4. Densities and Bayesian inversion.
5. Equations: elliptic, Fokker-Planck, Hamilton-Jacobi-Bellman.
6. Tensor calculus on manifolds. It shares only the word "tensor" with the rest, so it
   gets its own area and its own interface.

The other phases of the programme (Lie-group filtering, reachable sets, operator
theory, matrix functions, stochastic partial differential equations, topology,
fractional calculus) are not part of this branch.

## 4. Targets, fixed in advance

| Class of problem | Target |
|---|---|
| Truncation | The reported error agrees with the error against the full table within `1e-12` of its norm, for scales from `1e-300` to `1e300`, in 2,000 random cases. A rank limit that breaks the tolerance is reported in every case |
| Operator algebra | Difference to dense matrices at most `1e-12` relative in 1,000 random cases. Bounds of the spectral norm hold in all of them |
| Solvers: honesty | No system in 1,000 random ones (definite, not symmetric, condition up to `1e10`, limited ranks) is called converged while the residual of the dense matrix is above the tolerance |
| Solvers: accuracy | Poisson problems with 3 to 20 indices of length 32 and tolerance `1e-8` converge, and the error against the closed form is at most the condition number times the residual |
| Solvers: time | Ten indices of length 32, tolerance `1e-6`: at most 60 s in plain Python and 5 s with NumPy on two cores |
| Inverse of Kronecker sums | The proved error bound holds in every random case; at most 80 terms for a condition number of `1e6` and an error of `1e-8` |
| Completion | Tables of known rank are found from five times as many entries as unknowns with a held-out error below `1e-6`. With too few entries, success is never reported in 200 cases |
| Low-rank dynamics | Observed orders within 0.2 of the theory. The error changes by less than a factor of 3 when the smallest singular value falls from `1e-2` to `1e-12` |
| Derivatives | Agreement with differences of high precision or with dense adjoints within `1e-9` relative |
| Densities | Normal laws with up to ten variables: evidence within `1e-4`, quantiles of the margins within `1e-3` standard deviations. Intervals of the corrected estimates cover between 92 % and 98 % at the nominal 95 % |
| Elliptic equations | The guaranteed bound is above the true error in every case with a closed form |
| Fokker-Planck | Mass is constant within `1e-10`. Moments of linear processes within 1 % at 64 points per axis. Agreement with `DiffusionGrid` in two dimensions within `1e-6` |
| Hamilton-Jacobi-Bellman | Linear-quadratic problems with up to six states within `1e-6` relative |
| Tensor calculus | Curvatures of spheres, hyperbolic spaces and black-hole metrics within `1e-10` relative; the Bianchi identities within `1e-10` |

## 5. Reports

Written at the end of the branch, next to this file. The sections above were not changed.

| Report | Content |
|---|---|
| [Capability matrix](APPLIED_MATHEMATICS_CAPABILITY_MATRIX.md) | what exists now, what it promises, and against what it was checked |
| [Architecture](TENSOR_COMPUTING_ARCHITECTURE.md) | layers, kernels, how errors are accounted for, rules for new parts |
| [Benchmark report](HIGH_DIMENSIONAL_BENCHMARK_REPORT.md) | the targets of section 4 and four comparisons, with the cases where other methods are better |
| [Verification report](SCIENTIFIC_VERIFICATION_REPORT.md) | campaigns, negative controls, defects that were found, formal proofs, sources |
| [Known limitations](KNOWN_MATHEMATICAL_LIMITATIONS.md) | what the methods cannot do or cannot promise |
| [Research opportunities](RESEARCH_OPPORTUNITIES.md) | open questions, nearest known work, counterexamples |
| [Derivations](derivations.md) | the formulas, in 34 sections |

Of the fourteen targets thirteen are met and one is missed: the error of the method with
fixed ranks changes by more than a factor of three in ten of 24 cases when a singular value
becomes small. It falls in eight of them and grows in two, from `5e-10` to `2e-9`; see section 1
of the benchmark report.
In the first run completion missed its target too, with 89 of 100 tables and one false claim.
The method was changed (ADR-0630), the target was not.
