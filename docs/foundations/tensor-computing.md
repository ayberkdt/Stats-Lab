# Computing with Tensor Trains

A tensor train is a compressed table with many indices; [Tensor trains](tensor-trains.md)
explains how one is found from a few entries. This guide is about what can be done with
trains: solve equations whose unknown is such a table, follow a table in time, describe a
probability law in many variables, and prove statements about a network with uncertain
parts or a formula with ten inputs.

One rule holds everywhere: a method says how large its error is, and what kind of statement
this is. A residual is measured. An estimate is called an estimate. The word *proved* is
used only for bounds that contain all errors, with those of the floating-point numbers.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom. They use plain Python. For larger problems choose the
NumPy kernels with `uncertis.numerics.linalg.use_backend("numpy")`.

Background: [EQ-TEN-OP-001] to [EQ-TEN-PAR-003] and [EQ-CERT-TEN-001] to
[EQ-CERT-TEN-004] in the [equation registry](../equation-registry.md), decisions in
[ADR-0629](../adr/ADR-0629-tensor-operators-and-solvers-that-know-their-error.md) to
[ADR-0634](../adr/ADR-0634-functions-of-many-variables-with-a-proved-error.md) and
[ADR-0636](../adr/ADR-0636-linear-systems-with-uncertain-parameters.md), and
derivations in
[`research/tensor-mathematics`](../research/tensor-mathematics/derivations.md).

## 1. A linear system with sixteen million unknowns

The steady temperature in a box with six coordinates, on a grid with sixteen points for
each, solves a linear system with `16^6` unknowns. The matrix is a sum of six matrices that
act on one index each.

```python
import math
from uncertis.numerics.tensor import TensorMatrix, TensorTrain, solve_tensor_system

n, d = 16, 6
h = 1 / (n + 1)
second = [
    [(2.0 if i == j else -1.0 if abs(i - j) == 1 else 0.0) / h**2 for j in range(n)]
    for i in range(n)
]
matrix = TensorMatrix.kronecker_sum([second] * d)
heat = TensorTrain.from_vectors([[1.0] * n] * d)

found = solve_tensor_system(matrix, heat, tolerance=1e-6)
print(f"{n**d:,}", found.converged, found.residual < 1e-6)
print(found.solution.stored_numbers < 4_000)
```

```text
16,777,216 True True
True
```

`converged` is decided by the residual of the complete system. It is computed again after
the iteration, without the numbers that the iteration used. If a limit for the ranks is too
small, `converged` is false and `reason` says why.

A small residual does not say how large the error of the solution is. For this the smallest
eigenvalue is needed. If it is known, `certify_solution` gives a proof in exact arithmetic:

```python
from uncertis.numerics.tensor import certify_solution

smallest = d * (2 - 2 * math.cos(math.pi * h)) / h**2
proof = certify_solution(matrix, found.solution, heat, 0.999 * smallest)
print(proof.relative < 1e-6)
```

```text
True
```

## 2. Entries with errors

Often a table is known at scattered places only, and some of the entries are wrong.
`complete_train` keeps a share of the entries back, chooses the ranks with them and reports
the error there. With the loss `"huber"` it also names the entries that do not fit.

```python
import random
from uncertis.numerics.tensor import complete_train

def table(i):
    return math.exp(-0.1 * i[0]) * (1 + 0.2 * i[1]) + 0.3 * math.sin(0.5 * i[2]) * i[3]

rng = random.Random(4)
places = [tuple(rng.randrange(8) for _ in range(4)) for _ in range(700)]
values = [table(i) for i in places]
values[5] += 10.0
values[77] -= 4.0

fit = complete_train(places, values, (8,) * 4, loss="huber", max_rank=4, seed=1)
print(fit.converged, fit.train.ranks, fit.outliers)
print(abs(fit.train[(7, 7, 7, 7)] - table((7, 7, 7, 7))) < 1e-9)
```

```text
True (2, 2, 2) (5, 77)
True
```

The table has 4,096 entries, and 84 numbers describe it.

## 3. Tables that change with time

`evolve_linear_train` integrates `X' = A X + B` with an implicit method of high order and
truncates the solution in every step. If the largest growth rate of the equation is known
(for a diffusion it is zero), the defect gives a bound of the error.

```python
from uncertis.numerics.tensor import evolve_linear_train

m, k = 8, 4
width = 1 / (m + 1)
bend = [
    [(-2.0 if i == j else 1.0 if abs(i - j) == 1 else 0.0) / width**2 for j in range(m)]
    for i in range(m)
]
diffusion = TensorMatrix.kronecker_sum([bend] * k)
places = [width * (i + 1) for i in range(m)]
bump = TensorTrain.from_vectors([[x * (1 - x) for x in places]] * k)
run = evolve_linear_train(
    diffusion, bump, [0.0, 0.01, 0.02], growth=0.0, tolerance=1e-5
)
print(run.completed, run.bounded, run.errors[-1] < 1e-5 * bump.norm)
```

```text
True True True
```

For nonlinear equations there are `evolve_train`, `evolve_projected` with fixed ranks, and
`evolve_split` for a reaction at every place with diffusion between them.

## 4. Probability laws in many variables

A density is approximated by the square of a train, so it is never negative. Margins,
conditional laws, moments and independent samples follow without an integral over many
variables. In an inverse problem the density is that of the parameters given the data.

```python
from uncertis.inverse import tensor_posterior
from uncertis.stats.distributions import Normal
from uncertis.uq.modeling import JointInput, RandomInput

# Two rates of decay, seen as a sum of two exponentials.
times = (0.2, 0.5, 1.0, 2.0)
data = (1.55, 1.12, 0.66, 0.25)

def log_likelihood(x):
    model = (math.exp(-x[0] * t) + math.exp(-x[1] * t) for t in times)
    return -0.5 * sum((a - b) ** 2 for a, b in zip(model, data)) / 0.03**2

prior = JointInput(
    (RandomInput("fast", Normal(2.0, 0.5)), RandomInput("slow", Normal(1.0, 0.4)))
)
posterior = tensor_posterior(log_likelihood, prior)
draws = posterior.sample(1000, seed=1)
print(posterior.converged, draws.effective_size > 800)
print([round(draws.expectation(lambda x, k=k: x[k]).estimate, 2) for k in (0, 1)])
```

```text
True True
[1.67, 0.8]
```

The samples are independent, and weights correct the error of the approximation. An
effective size close to the number of samples shows that this error is small. A second peak
that no evaluation has touched stays unseen; give `starts` if several peaks are possible.

## 5. Differential equations with uncertain coefficients

`solve_box_problem` solves elliptic equations on boxes. Uncertain parameters are treated as
further coordinates. The bound of the error comes from the equation itself and contains the
truncation, the polynomials in the parameters and the solution of the linear system.

```python
from uncertis.numerics.pde import BoxProblem, solve_box_problem

one = lambda v: 1.0
rod = BoxProblem(
    box=[(0.0, 1.0)],
    parameters=[(-1.0, 1.0)] * 3,
    source=[[1.0] * 4],
    # 1 + 0.3 x a + 0.2 x^2 b + 0.1 c, as a sum of products.
    coefficient=[
        [1.0] * 4,
        [lambda x: 0.3 * x, lambda a: a, 1.0, 1.0],
        [lambda x: 0.2 * x * x, 1.0, lambda b: b, 1.0],
        [0.1, 1.0, 1.0, lambda c: c],
    ],
    smallest=0.4,
    data_degree=2,
)
solution = solve_box_problem(rod, tolerance=1e-5)
mean_value = solution.quantity([[1.0]])
print(solution.converged, mean_value.bounded, mean_value.error < 1e-5)
```

```text
True True True
```

`bounded` is true because the data are declared as polynomials of a degree and are such
polynomials. The error is one in the mean square over the parameters. What does this say
about a probability? Not that it is known to five digits. The next step takes this into
account:

```python
from uncertis.uq.propagation import ErrorPart, response_from_coefficients

response = response_from_coefficients(
    mean_value.coefficients,
    mean_square_error=ErrorPart("equation", mean_value.error, "bounded"),
)
event = response.probability_above(0.1, count=6)
print(event.kind, round(event.lower, 2), round(event.upper, 2))
```

```text
bounded 0.03 0.17
```

`bounded` says that a theorem stands behind the numbers, and that the rounding errors of the
equation entered with an allowance. `proved` is kept for bounds that include all of them.

Diffusions with several states and optimal feedback work in the same way; see
[Stochastic dynamics](stochastic-dynamics.md) and [Optimal control](optimal-control.md).

## 6. Networks and structures with uncertain parts

A network of conductors or a structure of springs is a linear system whose matrix is a sum
with one term per uncertain part. `solve_parametric_system` solves it for all values of
the parts at once. No single run is needed, and the error follows from the equation.

```python
from uncertis.numerics.tensor import ParametricSystem, solve_parametric_system

# Eight conductors in two loops; heat enters at node 0, node 5 has the temperature zero.
ends = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (3, 5), (4, 5)]
nodes = 5

def conductor(i, j):
    row = [float(k == i) - float(k == j) for k in range(nodes)]
    return [[a * b for b in row] for a in row]

nothing = [[0.0] * nodes for _ in range(nodes)]
network = ParametricSystem(
    matrices=[nothing, *(conductor(i, j) for i, j in ends)],
    right=[1.0, 0.0, 0.0, 0.0, 0.0],
    ranges=[(0.5, 1.5)] * len(ends),
)
hottest = solve_parametric_system(network, tolerance=0.03).quantity([1.0, 0, 0, 0, 0])
print(round(hottest.mean, 4), hottest.mean_error < 1e-4)
print(round(hottest.standard_deviation, 3), hottest.error < 0.02)
```

```text
1.5921 True
0.207 True
```

The mean value has a much smaller error than single values, since its error is a product
of two small numbers. `hottest.coefficients` goes into `response_from_coefficients` like
the quantity of the rod above, and gives sensitivity indices and bounds of probabilities.

For a network of 24 conductors a function train needed 150,000 runs and gave three
percent of the standard deviation. The equation took 47 seconds with NumPy, without a run,
and proves the mean value to `5e-6`.

## 7. A formula with ten inputs and a proof

The error of a function train is usually measured at random points. A `TrainModel` proves
it: the formula itself is evaluated with trains, and every truncation, every series and
every rounding error is added up.

```python
from uncertis.numerics import admath
from uncertis.numerics.tensor import train_model

ranges = [
    (150, 200), (220, 300), (6, 10), (-10, 10), (16, 45),
    (0.5, 1), (0.08, 0.18), (2.5, 6), (1700, 2500), (0.025, 0.08),
]

def wing_weight(x):
    area, fuel, aspect, sweep, q, taper, thick, load, gross, paint = x
    cosine = admath.cos(sweep * (math.pi / 180))
    return (
        0.036 * area**0.758 * fuel**0.0035 * (aspect / cosine**2) ** 0.6
        * q**0.006 * taper**0.04 * (100 * thick / cosine) ** -0.3
        * (load * gross) ** 0.49 + area * paint
    )

model = train_model(wing_weight, ranges, tolerance=1e-8)
print(max(model.ranks), model.error.total < 1e-5)
print([round(v, 1) for v in (model.bound().lo, model.bound().hi)])
```

```text
10 True
[122.7, 520.0]
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/train-model-errors-dark.png"><img alt="Proved bound of the error of a function train and the largest error at a thousand points against the tolerance, on logarithmic axes" src="../images/guides/train-model-errors.png"></picture>

*The weight of a wing as a function of ten inputs. The proved bound is 3.4 to 5.2 times the
largest error at a thousand points, over nine powers of ten.*

With laws for the inputs the mean value, the standard deviation, the moments and the
indices of Sobol are sums, and the error of the train bounds what is left.

```python
from uncertis.stats.distributions import Uniform
from uncertis.uq.propagation import certify_response

weight = certify_response(wing_weight, [Uniform(a, b) for a, b in ranges])
mean = weight.mean()
print(mean.kind, round(mean.lower, 4), round(mean.upper, 4))
print(round(weight.sensitivity_indices()[7][0].middle, 4))
heavy = weight.probability_above(350.0, count=6)
print(heavy.kind, round(heavy.lower, 3), round(heavy.upper, 3))
checked = weight.sampled_probability(350.0, samples=10_000)
print(checked.kind, round(checked.lower, 3), round(checked.upper, 3))
```

```text
proved 268.0752 268.0752
0.4116
proved 0.014 0.127
statistical 0.044 0.059
```

The first bounds of the probability are proved without a sample, but they are wide: they
use the moments of the weight only, and many laws have the same moments. The second bounds
come from random points and hold with a probability of 0.999. `budget` lists the parts of
an error and their kinds. It also names the degree of the polynomials that was reached: if
their ranks would exceed `max_rank`, fewer moments are used, and the bounds are wider.

## 8. When is a train worth it?

Small ranks are a property of the model, not of the method. The figure shows functions that
are equally smooth: sums of waves in random directions of twelve variables. Only the rank
differs.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/error-against-runs-dark.png"><img alt="Error of the standard deviation against the runs of a model, on logarithmic axes: lines for random and Sobol points, and one dot for each of five function trains with ranks from 2 to 32" src="../images/guides/error-against-runs.png"></picture>

*Every dot is a function train for a function of another rank. It needs 1,550 runs at the
rank 2 and 219,775 at the rank 32, and is right to eight digits then. Sobol points reach one
per cent with about 1,200 runs, whatever the rank is.*

| Situation | Method |
| --- | --- |
| some hundred runs of a smooth model | `fit_sparse_polynomial_chaos`, a Gaussian process |
| some thousand runs, small ranks, high accuracy | `fit_function_train` |
| the model is a formula and a proof is wanted | `certify_response` |
| the model is a linear system with uncertain parts | `solve_parametric_system` |
| an accuracy of one per cent is enough, or the ranks are large | scrambled Sobol points |

The ranks of a fit are in `train.ranks`. If they grow with every smaller tolerance, use
points. More comparisons, with the cases that a train loses, are in the
[benchmark report](../research/tensor-mathematics/HIGH_DIMENSIONAL_BENCHMARK_REPORT.md).

## Common pitfalls

- **The order of the indices.** Ranks depend on it. Put variables that interact next to each
  other.
- **A small residual and a large error.** They differ by the condition number. Use
  `certify_solution`, or the bound of the method, if the error matters.
- **Errors in the mean square and probabilities.** An error that is small on average can
  still move a rare event completely. Give it as `mean_square_error`, never as a bound at
  every point.
- **Poles near the box.** The proved error of a model grows without limit if a divisor comes
  close to zero, as for a normal law of a radius. `converged` is false then.
- **Differences of large numbers.** Ranks and errors become large. Write the formula in
  another way if possible.
- **Constants with rounding errors.** `(0.1 * 0.7) * x` is evaluated by Python before the
  model sees it. Write `x * 0.1 * 0.7`.
