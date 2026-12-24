# Tensor Trains

A model with twenty uncertain inputs cannot be tabulated: ten values for each input
give `1e20` combinations. Many such models have a hidden simplicity. If the first ten inputs act on the last ten only through a
few combinations, a handful of small matrices describes the whole table. This guide
covers `uncertis.numerics.tensor` and the surrogate `fit_tensor_train`.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Equations whose unknown is a table, laws of probability, and functions with a proved error are
the subject of [Computing with tensor trains](tensor-computing.md). When a train is worth it, and
when random points are better, is measured in the
[benchmark report](../research/tensor-mathematics/HIGH_DIMENSIONAL_BENCHMARK_REPORT.md).

Background: [EQ-TEN-TT-001] to [EQ-TEN-CP-001] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0624](../adr/ADR-0624-tensor-trains-for-many-inputs.md). The basic paper is
[REF-OSELEDETS-2011].

## 1. A table from a few of its entries

The table below has a million entries. `interpolate_tensor` asks for the entries it
needs.

```python
from uncertis.numerics.tensor import interpolate_tensor

table = interpolate_tensor(lambda i: 1 / (1 + sum(i)), shape=(10,) * 6)
print(table.converged, table.evaluations < 12_000)
print(max(table.train.ranks), table.train.stored_numbers < 5_000)
print(abs(table.train[(3, 1, 4, 1, 5, 9)] - 1 / 24) < 1e-8)
```

```text
True True
11 True
True
```

`converged` means two things: the pivots of the construction are below the tolerance,
and random entries that played no part in it are reproduced as well.

## 2. Mean, variance and sensitivity of a function

A function of continuous variables is described by its values at Gauss points. Mean
and variance are then sums of matrix products, with no sampling error. The function
of Ishigami is a common test, because its Sobol indices are known.

```python
import math
from uncertis.numerics import uniform_gauss_rule
from uncertis.numerics.tensor import fit_function_train

def ishigami(x):
    return math.sin(x[0]) + 7 * math.sin(x[1]) ** 2 + 0.1 * x[2] ** 4 * math.sin(x[0])

rule = uniform_gauss_rule(16, -math.pi, math.pi)
train = fit_function_train(ishigami, [rule] * 3, tolerance=1e-10)
print(train.evaluations < 1_000, train.train.ranks)
print(round(train.mean, 10))
print([round(train.closed_index([k]), 6) for k in range(3)])
print([round(train.total_index([k]), 6) for k in range(3)])
print(round(train.interaction_index([0, 2]), 6))
```

```text
True (2, 2)
3.5
[0.313905, 0.442411, 0.0]
[0.557589, 0.442411, 0.243684]
0.243684
```

The third variable has no effect of its own (its first index is zero), but it acts
through the first one. A Monte Carlo estimate of these indices needs many thousand
runs for three digits.

## 3. Twenty inputs of a probabilistic model

`fit_tensor_train` does the same for a model with named inputs of any continuous law.

```python
from uncertis.stats.distributions import LogNormal
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.surrogates import fit_tensor_train

names = [f"k{i}" for i in range(20)]
springs = ProbabilisticModel(
    JointInput.independent(
        *(RandomInput(n, LogNormal(0.0, 0.1 + 0.01 * i)) for i, n in enumerate(names))
    ),
    # Twenty springs in series: the compliances add.
    lambda x: {"stiffness": 1 / sum(1 / x[n] for n in names)},
    (QuantityOfInterest("stiffness", "N/m"),),
)
surrogate = fit_tensor_train(springs, nodes=5, tolerance=1e-6)
print(surrogate.function.converged, springs.evaluations < 10_000)
print(round(surrogate.mean, 5), round(math.sqrt(surrogate.variance), 5))
indices = surrogate.sobol_indices()
print(round(indices.first_order["k0"], 4), round(indices.first_order["k19"], 4))
print(round(surrogate.closed_index(names[10:]), 3))
```

```text
True True
0.04908 0.00227
0.0114 0.1049
0.744
```

All inputs matter here, so a sparse expansion has nothing to leave out. The last line
is the share of the variance that the ten springs with the larger scatter explain
together.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/tensor-train-runs-dark.png"><img alt="Runs of the model for a full table and for a tensor train against the number of random inputs, on a logarithmic axis" src="../images/guides/tensor-train-runs.png"></picture>

*Runs of the model for two to twenty springs. A full table with five nodes per input would
need 9.5e13 runs for twenty of them. The tensor train reads 4,360 entries, and its
estimated error is below the tolerance.*

## 4. Working with trains

A train is a compressed array. Sums and products are formed without expanding it. The
ranks grow, and `round` brings them back with a known error.

```python
from uncertis.numerics.tensor import TensorTrain

a = TensorTrain.from_vectors([[1.0, 2.0, 3.0]] * 8)
b = a.product(a)
c = a + b + a.scaled(2.0)
print(c.ranks, c.round(1e-12).ranks)
print(c[(2,) * 8] == 3 * 3.0**8 + 9.0**8)
```

```text
(3, 3, 3, 3, 3, 3, 3) (2, 2, 2, 2, 2, 2, 2)
True
```

For a table that is known completely two other forms are available.
`tucker_decomposition` finds the directions of each index that matter;
`canonical_decomposition` writes the table as a sum of products.

```python
from uncertis.numerics.tensor import tucker_decomposition

data = [
    [[(i + 1) * (j + 1) + 0.5 * (i - k) for k in range(6)] for j in range(5)]
    for i in range(4)
]
form = tucker_decomposition(data)
print(form.ranks, form.error < 1e-10)
```

```text
(2, 2, 2) True
```

## Common pitfalls

- **The order of the inputs.** The ranks depend on it. Put inputs that interact next to
  each other, for example the properties of one component.
- **Too few nodes.** The tolerance controls the error at the nodes. Repeat the fit with
  more nodes and compare the variance.
- **Kinks and jumps.** `max(0, x + y)` has a large rank. Smooth the quantity, or use a
  method for reliability problems.
- **Random models.** The table must be deterministic. Average the replications of a
  random simulator first.
- **Dependent inputs.** Moments remain correct with the basis `"hermite"`, but Sobol
  indices are refused, because their usual meaning is lost.
