# Known mathematical limitations

What the methods of this branch cannot do, or cannot promise. Every entry says how the
library behaves when the limit is reached. Numbers come from the
[benchmark report](HIGH_DIMENSIONAL_BENCHMARK_REPORT.md) and from the decision records
ADR-0629 to ADR-0636.

## 1. Low rank is a property of the problem

- **A train saves nothing if the ranks are full.** The value functions of two and three
  masses in double wells have the largest ranks that their tables allow. There the train is
  only a way to store a polynomial. The results report the ranks; no method claims a gain.
- **Smooth functions can have large ranks.** A sum of `m` waves with random directions has the
  rank `2 m`, however smooth it is. The number of model runs grows with the square of the
  rank. For 16 waves in twelve variables a function train needs hundreds of thousands of
  runs, and quasi-random points are the better choice.
- **The order of the variables changes the ranks**: from 16 to 1 in a test with four indices.
  `TensorTrain.permuted` gives a table in another order with its error. Nothing in the
  library searches for the best one.
- **Ranks cannot be known in advance.** A rank limit is an assumption. If it is reached, the
  result says so and does not count as converged.
- **Polynomials of a function have larger ranks than the function.** Moments of the values, and
  with them proved probabilities, are out of reach for functions with ranks above about ten.
  `probability_above` then uses fewer moments and names the degree. The bounds stay right and
  become wide.

## 2. What single values cannot show

- **Interpolation from chosen entries** (`interpolate_tensor`, `fit_function_train`) tests
  itself at random entries. A narrow peak that no visited line meets stays unseen. The errors
  that are reported are estimates. The tolerance refers to the largest value: for the flight
  to the Moon a tolerance of 0.1 was met with an error of 41 % of the standard deviation.
- **Completion from scattered entries** (`complete_train`) solves a problem with local minima.
  Success needs four tests and is still a statement about most entries, not about all.
  `wrong_share` bounds the share of wrong entries, with a confidence.
- **Densities.** The error of an approximation is estimated with samples of the approximation. A
  peak that it has missed has no samples. In a test with two peaks and four variables the
  result was called converged and the evidence was wrong by a factor of two. Known peaks can
  be given as starts. No method that sees only values of a function can exclude this case.

## 3. What a bound does not say

- **A small residual is not a small error.** They differ by the condition number. A bound of the
  error needs a lower bound of the smallest singular value. It is known for Kronecker sums,
  for elliptic problems and for symmetric systems with parameters, not in general.
- **An error at every point is not an error of a probability.** It moves the threshold of the
  event. An error in the mean square moves it and adds a term. Neither is used as if it were
  the other.
- **Bounds from moments are far from sharp for rare events.** Many laws have the same first
  sixteen moments. For a probability of 0.01 the bounds were 0.002 and 0.027 with sixteen
  moments of the weight of a wing. More moments help slowly. This is a property of moments.
- **A residual of Bellman's equation is not a proof of optimality.** It is measured on a grid
  inside of a box. The value function must be smooth, and the closed loop must stay in the
  box. `TensorFeedback.closed_loop` measures the cost that a path really has; it does not
  prove that no better feedback exists.
- **"Bounded" is weaker than "proved".** The bounds for elliptic equations and for the inverse
  of Kronecker sums, and the last step of the systems with parameters, are evaluated in
  floating-point numbers. An allowance for rounding errors is added there. It is not proved
  and says so. `certify_solution` and `TrainModel` cover all rounding errors.
- **A proof is one about the model.** It says nothing about physics that the formula leaves
  out, and the laws of the inputs are taken as given. Laws with infinite tails are cut to a
  box; the probability outside is a part of every bound.

## 4. Functions with a proved error

- The error is one for the worst point of the box. Its typical size is much smaller.
- **Differences of large terms** can make the enclosure useless. The cycle time of a piston has
  none on the full ranges of its seven inputs. The flow through a borehole with normal and
  lognormal inputs has an error of 0.33 for values near 74; `converged` is false.
- **The series of a function passes through larger ranks than the function has.** The limit is 96
  with NumPy and 32 in plain Python, if the caller gives none. When it is reached the error
  grows quickly: `cos(2 (a + b c + d))` for four inputs has an error of `9e-6` with the first limit
  and of `2e-2` with the second one. `converged` is false then.
- Steep functions need degrees above the limit of 60. `tanh(100 x)` on the interval from -1 to 1 has
  an error of 0.56, and its fourth moment has bounds from the range and the deviation only.
- Functions with kinks (`abs`, `max`, branches on the inputs) are refused, unless the sign is
  the same in the whole box.
- A number that Python computes before it meets a model has a rounding error that no
  enclosure can see.

## 5. Equations

- **Elliptic problems**: boxes only, zero values on the surface, coefficients that are bounded
  from below. At edges and corners the solution is not smooth if the source does not vanish
  there; the degree grows.
- **Systems with parameters**: symmetric matrices, independent uniform parameters, complete
  storage of the matrix (some hundred unknowns). If the lower bound of the matrix over the box
  is not positive the call raises an error, even if the matrix is regular for all parameters.
  The mean value has an error that is a product of two small numbers; the standard deviation
  and probabilities do not.
- **Evolution**: an implicit method with a bound exists for linear equations, if the growth of
  the solutions is known. The explicit methods return estimates. With fixed ranks the second
  order is lost if the ranks cannot follow the solution.
- **Fokker-Planck**: all errors refer to the grid. The error of the cells falls with the square of
  their size, for noise that vanishes in some directions only with the size. The noise must
  act on every state separately; constant noise can be brought into this form. Negative
  values of the size of the error occur. Three coupled double wells did not reach their
  tolerance.
- **Hamilton-Jacobi-Bellman**: a start that stabilizes the system, quadratic cost of the control,
  no limits of the control, no constraints on the states, smooth value functions, a box. For
  one of the test systems the iteration did not settle in a larger box; it says so.

## 6. Low-rank geometry and derivatives

- The tangent space exists only for minimal ranks. A train with a vanishing singular value is
  refused.
- The derivative of a truncation is given for matrices only. It does not exist if the last
  value that is kept equals the first one that is dropped. A small gap raises an error.
- There is no dynamical Tucker approximation and no second-order adjoint.

## 7. Geometric tensors

- One chart at a time. There are no global manifolds, bundles or torsion.
- `logarithm` finds a geodesic, not always the shortest one. No statement about conjugate
  points is made.
- The cost grows quickly with the dimension: the derivative of the curvature in four
  dimensions takes about a second with fractions.
- Fields on a manifold are not discretized.

## 8. Speed and memory

- Plain Python is ten to fifty times slower than NumPy, more for ranks above 30.
- Work grows with the third power of the ranks, exact certificates are a hundred times slower
  than floating-point products.
- Nothing runs in parallel, and there is no GPU backend.

## 9. What is not part of this branch

Stochastic partial differential equations, filtering on Lie groups, reachable sets with
train formats, barrier certificates for systems in train form, Koopman and transfer operators,
functions of large matrices, homogenization, computational topology, and fractional
derivatives. They were excluded in the [audit](README.md) before the work started. The next
step, ADR-0637 to ADR-0669, covers all of them except the parts in train form; its limits
have [their own page](../groups-and-operators/LIMITATIONS.md).

No result was compared with another library for tensor trains. The references are complete
tables, closed forms, exact arithmetic, and other methods of this library that share no code
with the method under test.
