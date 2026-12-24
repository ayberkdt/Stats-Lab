# Architecture of the tensor computations

This page says how the tensor code is divided, which rule every part follows, and where a
new method belongs. How to use it is described in the guide
[Tensor computing](../../foundations/tensor-computing.md); the formulas are in
[derivations.md](derivations.md).

## 1. Two meanings of the word tensor

| | `numerics.tensor` | `numerics.geometry` |
|---|---|---|
| Object | a table with many indices | a multilinear map at a point of a space |
| An index is | a number from 0 to `n - 1`: a grid point, a degree, a component | upper or lower, and it belongs to a chart |
| Change of coordinates | not defined | a rule for every kind of index |
| The problem | the table has more entries than any computer can store | derivatives and signs |
| The way out | small ranks | local power series |

The two packages share no class. A metric is not a train, and nothing in the geometry
depends on ranks.

## 2. Layers

```text
 uq.propagation      certify_response, response_from_coefficients, error budgets
 inverse             tensor_posterior
 dynamics.stochastic TensorDiffusionGrid          dynamics.control   solve_tensor_feedback
 numerics.pde        solve_box_problem            uq.modeling        TensorCopula
 ───────────────────────────────────────────────────────────────────────────────────────
 numerics.tensor
   functions     functions · cross · densities · density_fitting · piecewise · enclosures
   equations     systems · krylov · separable · certified · parametric · dynamics
   geometry      tangent · derivatives
   forms         decompositions · completion · hierarchical · quantics
   objects       train (TensorTrain) · matrix (TensorMatrix)
   inside        _sweeps · _acting · _local · _bounded · _shares · _norms
   kernels       _kernels: plain Python or NumPy
 ───────────────────────────────────────────────────────────────────────────────────────
 numerics.linalg · numerics.verified · numerics.quadrature · numerics.autodiff
```

An arrow may only point down; `tests/test_architecture.py` checks the imports. Modules with
a leading underscore are used inside of the package only.

## 3. The objects

- **`TensorTrain`**: a table as a product of matrices, one factor per index. It is
  immutable, holds plain nested tuples of floats, and has the algebra: sum, product by
  entries, contraction, inner product, norm, truncation. Every other result that is a table
  is one, or contains one.
- **`TensorMatrix`**: a matrix whose rows and columns are numbered by several indices. It has
  products with trains and matrices, transposes, traces, norms with bounds, and
  `as_operator`, so that the Krylov methods for complete vectors accept it.
- **`TrainModel`**: a function on a box. The train holds Chebyshev coefficients, and one
  number bounds the largest difference between the train and the function.
- **`TensorDensity`**, **`LayeredDensity`**: laws of probability, as squares of trains.
- **Results** (`TensorSolution`, `CompletedTrain`, `TrainEvolution`, `ParametricSolution`,
  `BoxSolution`, …) carry the train, the number that says how good it is, and a reason if
  the target was missed.

## 4. Kernels

The algorithms work on small matrices: a core with the sizes `(before, n, after)` is a
matrix with `before` rows. `Kernels` lists the operations they need (products, QR, singular
values, eigenvalues, changes of the order of indices). There are two implementations.

| | plain Python | NumPy |
|---|---|---|
| Chosen by | default | `use_backend("numpy")` |
| Good for | ranks up to about 30 | ranks up to some hundred |
| Poisson problem, 32^10 unknowns, tolerance `1e-6` | 7 s | 0.5 s |
| Singular values | QR with exchanges of columns, then one-sided Jacobi | LAPACK |

No result changes because a package happens to be installed: the backend is chosen by the
caller. The tests compare both.

Sizes are kept apart from numbers. `Working` stores the size of a table as a power of two,
so that neither squares nor products of many cores leave the range of the floats. Tables with
entries near `1e-300` or `1e300` are handled like all others.

## 5. How errors are accounted for

Every algorithm belongs to one of four groups. The group decides what its result may say.

1. **Computed from what was dropped.** A truncation knows its error: the root of the sum of
   the squares of the dropped singular values. The allowed error is spent like a budget over
   the bonds. If a rank limit breaks the tolerance, `Truncation` says so and the short forms
   warn.
2. **Computed anew from the equation.** Solvers form the residual of the train that they
   return, from the matrix and the right side that they were given. `converged` depends on
   this number and on nothing that the iteration has estimated on its way.
3. **Bounded.** `invert_kronecker_sum`, `evolve_linear_train` with a known growth,
   `solve_box_problem` and `solve_parametric_system` turn a residual or a closed formula into
   a bound of the error.
4. **Proved with all rounding errors.** `certify_solution` and its relatives compute with
   integers. `TrainModel` measures after every operation what the operation has changed, and
   bounds the rounding errors of this measurement alone. Nothing depends on the quality of a
   factorization.

Errors of a different kind are never added without a word. `ErrorBudget` holds parts with
names and kinds, and the weakest kind names the sum.

An error in the mean square is not an error at every point, and neither is an error of a
probability. `CertifiedResponse` keeps them apart: an error at every point moves the
threshold of an event; an error in the mean square moves it and adds a term.

## 6. From one part to the next

```text
 formula ──────────────► TrainModel ─────────────┐
 values at points ─────► FunctionTrain            │    moments of ┌─► mean, deviation, indices
 linear system ────────► ParametricSolution ──────┼──► the values ┼─► bounds of probabilities
 elliptic equation ────► BoxSolution ─────────────┘               └─► budget of the errors
 log likelihood ───────► LayeredDensity ─► TensorPosterior ─► samples with weights
 any density ──────────► TensorDensity ──► JointInput ──────► all methods for uncertain inputs
```

A solution with parameters is a train of Legendre coefficients. `response_from_coefficients`
takes it over together with its error, so that no sample is needed between an equation and
a probability.

## 7. What it costs

`d` indices of length `n`, ranks `r`, ranks of the matrix `R`.

| Operation | Numbers or operations | Remark |
|---|---|---|
| Storage | `d n r^2` | |
| Sum, product by entries | ranks add, ranks multiply | truncate afterwards |
| Truncation | `d n r^3` | after a product `r` is the product of the ranks |
| Matrix times train | `d n^2 r^2 R^2` | with sparse cores much less |
| Small system of a solver | `n r^3 R` per product | solved with a preconditioner |
| Interpolation | `d n r^2` values | more for a safe choice of the points |
| Moments of values of a function | trains with ranks `r r_k` | the ranks `r_k` of the polynomials grow |

The power of the rank decides everything. All numbers above are useless if `r` grows with the
number of variables. The [benchmark report](HIGH_DIMENSIONAL_BENCHMARK_REPORT.md) contains a
family of functions with ranks from 2 to 32 that shows where the methods stop to pay off.

Tables that would be formed completely have limits: `product` and the direct solution of
small systems state them in their descriptions. The recurrence for moments ends before a
train would need more than 100 million numbers.

## 8. Rules for new parts

1. Write the algorithm against `Kernels`, not against NumPy. Test both kernels.
2. Return a result object with the error and a reason. Do not return a train alone if it can
   be wrong by more than rounding errors.
3. Compute the number that decides about success from the returned object, after all
   truncations.
4. State the kind of the error: exact, proved, bounded, statistical, estimated. Use the word
   `proved` only for results that hold with all rounding errors or say what they leave out.
5. Give the equation a key in the registry and a derivation. Test against something that does
   not use the same code.
6. Add a mutant: a wrong line that a test must notice.
7. New kinds of tensors with coordinates belong to `numerics.geometry`.
