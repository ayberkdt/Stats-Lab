# Functions of Matrices, and What Eigenvalues Do Not Say

The solution of `y' = A y` is `exp(t A) y(0)`. Covariances have square roots, rotations have
logarithms, and a stable system splits into fast and slow motions by the sign of a matrix. All
of these are functions of matrices. They are not the functions of the entries, and their errors
can be much larger than rounding errors.

This guide covers `uncertis.numerics.spectral`: functions of matrices with a statement about
their errors, exponentials of large matrices with a bound, and quantities that show when
eigenvalues are misleading.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-SPEC-SCHUR-001] to [EQ-SPEC-PSEUDO-005] in the
[equation registry](../equation-registry.md) and the decisions
[ADR-0643](../adr/ADR-0643-functions-of-matrices.md),
[ADR-0644](../adr/ADR-0644-exponentials-of-large-matrices.md) and
[ADR-0645](../adr/ADR-0645-pseudospectra-and-growth.md). The textbooks are [REF-HIGHAM-2008]
for the functions and [REF-TREFETHEN-EMBREE-2005] for the behaviour of matrices that are far
from normal.

## 1. A function of a matrix

```python
import math

from uncertis.numerics import admath
from uncertis.numerics.spectral import matrix_function

block = ((2.0, 1.0), (0.0, 2.0))
found = matrix_function(admath.exp, block)
print([[round(v / math.exp(2.0), 12) for v in row] for row in found])
print([[round(v, 6) for v in row] for row in matrix_function(admath.sin, block)])
```

```text
[[1.0, 1.0], [0.0, 1.0]]
[[0.909297, -0.416147], [0.0, 0.909297]]
```

The corner of `exp` is `exp(2)`, not `exp(1)`: it is the **derivative** of the function at the
double eigenvalue. The function is written with operators and `admath`, and the program finds
the derivatives itself. Any analytic function will do:

```python
from uncertis.numerics.spectral import matrix_function_with_error

steep = ((1.0, 40.0, 0.0), (0.0, 1.2, 40.0), (0.0, 0.0, 1.4))
value, error = matrix_function_with_error(lambda x: 1 / (x - 7), steep)
print(f"{value[0][2]:.6f}", error < 1e-11)
```

```text
-8.210181 True
```

The error is an estimate of what rounding does inside the method. The error that comes from
the matrix itself is a different matter:

```python
from uncertis.numerics.spectral import function_condition

coupled = ((-1.0, 100.0), (0.0, 2.0))
calm = ((1.0, 0.2), (0.0, 2.0))
for matrix in (coupled, calm):
    print(f"{function_condition(admath.atan, matrix).relative:.1f}")
```

```text
989.9
0.8
```

For the first matrix a relative change by one millionth can change the inverse tangent by one
thousandth. No method can do better, because the loss is a property of the problem.

## 2. Logarithms, roots and the sign

```python
from uncertis.numerics.spectral import (
    BranchCutError,
    matrix_logarithm,
    matrix_sign,
    matrix_square_root,
)

quarter = ((0.0, -1.0), (1.0, 0.0))
print([[round(v, 6) for v in row] for row in matrix_logarithm(quarter)])
print([[round(v, 6) for v in row] for row in matrix_square_root(quarter)])
try:
    matrix_logarithm(((-1.0, 0.0), (0.0, -1.0)))
except BranchCutError as reason:
    print(reason)
```

```text
[[-0.0, -1.570796], [1.570796, -0.0]]
[[0.707107, -0.707107], [0.707107, 0.707107]]
the principal logarithm does not exist: -1+0j is an eigenvalue
```

A turn by 90 degrees has a real logarithm. A turn by 180 degrees has two, and no rule could
choose one, so the call refuses.

The sign of a matrix separates motions that grow from motions that decay. The same is
available as a projection:

```python
from uncertis.numerics.spectral import spectral_projector

saddle = ((1.0, 3.0), (0.0, -2.0))
decaying = spectral_projector(saddle, lambda z: z.real < 0.0)
print([[round(v, 6) for v in row] for row in decaying])
print([[round(v, 6) for v in row] for row in matrix_sign(saddle)])
```

```text
[[0.0, -1.0], [0.0, 1.0]]
[[1.0, 2.0], [-0.0, -1.0]]
```

## 3. Large matrices

For a grid with many points `exp(t A)` cannot be stored. Its product with one vector
needs only products `A v`, and it comes with a bound of the error.

```python
from uncertis.numerics.linalg import from_triplets
from uncertis.numerics.spectral import exponential_action

points = 200
h = 1.0 / (points + 1)
entries = [(i, i, -2.0 / h**2) for i in range(points)]
for i in range(1, points):
    entries += [(i, i - 1, 1.0 / h**2), (i - 1, i, 1.0 / h**2)]
heat = from_triplets((points, points), entries)
start = [math.sin(math.pi * (i + 1) * h) for i in range(points)]
later = exponential_action(heat, start, 0.1, tolerance=1e-8)
exact = math.exp(-0.1 * 4.0 / h**2 * math.sin(0.5 * math.pi * h) ** 2)
error = math.dist(later.value, [exact * v for v in start])
print(error <= later.bound, f"{later.bound:.0e}", later.products)
```

```text
True 8e-10 245
```

The bound needs an upper limit for the growth rate of the equation. It is computed from the
entries of a matrix. For an operator that only knows products, you have to give it.

`exponential_rosenbrock` uses the same tool as an integrator for stiff equations. It needs no
linear systems:

```python
from uncertis.numerics.spectral import exponential_rosenbrock


def relaxation(y):
    pull = -10_000.0 * (y[0] - admath.cos(y[1]))
    return [pull - admath.sin(y[1]), 1.0 + 0.0 * y[1]]


run = exponential_rosenbrock(relaxation, (1.0, 0.0), (0.0, 2.0), tolerance=1e-6)
print(abs(run.states[-1][0] - math.cos(2.0)) < 1e-6, run.steps < 200)
```

```text
True True
```

An explicit method would need about 7,000 steps to stay stable.

## 4. What eigenvalues do not say

Two systems have the same eigenvalues, all of them equal to minus one. In the first one every
state decays by itself. In the second one each state feeds the next.

```python
from uncertis.numerics.spectral import distance_to_instability, transient_growth


def chain(count, gain):
    return [
        [-1.0 if i == j else gain if j == i + 1 else 0.0 for j in range(count)]
        for i in range(count)
    ]


for gain in (0.0, 1.8):
    growth = transient_growth(chain(8, gain))
    margin = distance_to_instability(chain(8, gain))
    print(gain, f"growth {growth.lower:.2f} to {growth.upper:.2f}", end=", ")
    print(f"margin {margin.lower:.4f} to {margin.upper:.4f}")
```

```text
0.0 growth 1.00 to 1.00, margin 0.9990 to 1.0000
1.8 growth 12.95 to 12.96, margin 0.0113 to 0.0113
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/same-eigenvalues-dark.png"><img alt="Norm of the exponential against time for two matrices with the same eigenvalues: one falls from one, the other rises far above it before it decays, below an upper bound for all times" src="../images/guides/same-eigenvalues.png"></picture>

*Largest growth of a state after the time `t` for two matrices whose eigenvalues are all equal to
minus one. Without coupling every state falls. In the chain the largest one grows to 12.9 times
its size at the time 6.2. The dashed line is the upper bound for all times. It is
0.1 percent above the largest value.*

A disturbance of the second system grows thirteenfold before it decays. In a nonlinear system
this can be enough to leave the region in which the linear equation holds. The second number
is as striking: a change of the matrix of the size 0.011 makes the second system unstable,
although its eigenvalues have the distance one from the axis.

Both numbers are suprema over infinitely many points, and a search can miss a peak. Here the
upper bounds hold for **all** times and for **all** frequencies. The line of all points is
covered with discs on which the bound is proved up to rounding errors.

The largest gain of a system with inputs and outputs is of the same kind:

```python
from uncertis.numerics.spectral import h_infinity_norm

damped = ((0.0, 1.0), (-1.0, -0.02))
gain = h_infinity_norm(damped, ((0.0,), (1.0,)), ((1.0, 0.0),))
print(f"{gain.lower:.2f} to {gain.upper:.2f} at the frequency {abs(gain.point):.3f}")
```

```text
50.00 to 50.05 at the frequency 1.000
```

## Common pitfalls

- **Entries and functions.** `math.exp` of every entry is not `exp(A)`.
- **Units.** Growth and margins depend on the units of the states. Scale the states such that
  one means the same importance for all of them.
- **Close eigenvalues near a branch cut.** A pair such as `-1 + 0.001 i` and `-1 - 0.001 i` has
  logarithms that are far apart. The result is right and very sensitive;
  `function_condition` shows it.
- **Bounds and estimates.** `bound`, `lower` and `upper` are bounds with an allowance for rounding
  errors. `error` and `relative` are estimates.
- **Size.** Everything except `exponential_action` works with full matrices and is meant for some
  dozens of rows.
