# Functions, Boundary Value Problems and Partial Differential Equations

Many engineering calculations end with one number that comes from a differential
equation: a natural frequency, a heat flow, the deflection under a load. This guide
covers `uncertis.numerics.approximation`, which treats functions of one variable like
numbers and solves boundary value problems, and `uncertis.numerics.pde`, which
calculates one number of an elliptic equation in the plane together with its
discretization error and its derivatives.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-APX-CHEB-001] to [EQ-PDE-DWR-001] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0626](../adr/ADR-0626-one-number-from-a-differential-equation.md).

## 1. A function as an object

`approximate` replaces a smooth function by a polynomial that agrees with it to
rounding. The degree is found automatically.

```python
import math
from uncertis.numerics.approximation import approximate

signal = approximate(lambda t: math.exp(-0.3 * t) * math.sin(2 * t * t), 0, 5)
print(signal.degree)
print(f"{abs(signal(3.3) - math.exp(-0.99) * math.sin(2 * 3.3**2)):.0e}")

print(len(signal.roots()), "zeros, the last at", round(signal.roots()[-1], 6))
(where_low, low), (where_high, high) = signal.extrema()
print("largest value", round(high, 6), "at", round(where_high, 6))
print("integral", round(signal.integral(), 10))
```

```text
75
7e-16
16 zeros, the last at 4.854065
largest value 0.769365 at 0.861378
integral 0.3623906988
```

All zeros are found, not only one near a first guess. The largest value is the
largest one of all peaks. `derivative()`, `antiderivative()` and arithmetic with
other series on the same interval work in the same way.

A function with a kink is refused:

```python
from uncertis.numerics.approximation import ApproximationError

try:
    approximate(lambda t: abs(t - 1), 0, 5)
except ApproximationError as error:
    print(str(error)[:62])
```

```text
the function is not resolved with the degree 2048: the last co
```

## 2. A natural frequency

The bending vibration of a blade that becomes thinner towards its tip has no closed
solution. With the deflection `w`, the slope, the moment `M = EI w''` and its
derivative as states the equation has order one, and the squared frequency is an
unknown parameter.

```python
from uncertis.numerics.approximation import solve_boundary_value_problem

stiffness = lambda x: (1 - 0.6 * x) ** 3
mass = lambda x: 1 - 0.6 * x

def blade(x, y, p):
    w, slope, moment, shear = y
    return [slope, moment / stiffness(x), shear, p[0] * mass(x) * w]

def clamped_and_free(root, tip, p):
    return [root[0], root[1], tip[2], tip[3], tip[0] - 1]

mode = solve_boundary_value_problem(
    blade, clamped_and_free, 0, 1,
    guess=lambda x: [x**2, 2 * x, 2 * (1 - x), -2],
    parameters=[15.0],
)
print(round(math.sqrt(mode.parameters[0]), 8))
print(mode.degree, mode.residual < 1e-9)
```

```text
3.93427749
32 True
```

`residual` is measured after the solution at points that the method did not use. The
fifth condition fixes the size of the mode, which is arbitrary.

## 3. A heat flow with its numerical error

A corner of a building loses heat. The wall is an L-shaped region; the inner sides
are warm and the outer sides cold. The heat flow is wanted within a tenth of a per
cent.

```python
from uncertis.numerics.pde import Goal, WeakForm, rectangle_mesh, solve_for_goal

wall = rectangle_mesh((0, 0), (3, 3), (6, 6)).without(
    lambda x: x[0] > 1 and x[1] > 1
)
conduction = WeakForm(
    flux=lambda x, u, g: g,
    fixed={"left": 0.0, "bottom": 0.0, "cut": 1.0},
)
flow = solve_for_goal(conduction, wall, Goal(through={"cut": 1.0}), tolerance=0.005)
for step in flow.history[::2]:
    print(step.unknowns, round(step.value, 4), round(step.estimate, 4))
print(round(flow.value, 3), "+-", round(flow.error, 3), flow.converged)
```

```text
33 4.7113 -0.1295
43 4.6209 -0.0524
71 4.5918 -0.0292
117 4.5734 -0.0131
209 4.5671 -0.0077
409 4.5624 -0.0034
4.559 +- 0.003 True
```

`without` cuts the inner part out and calls the new sides `"cut"`. The estimate has a
sign: the coarse meshes give too much heat, and the program knows how much. It has
refined the mesh at the inner corner, where the flow is concentrated:

```python
mesh = flow.solution.mesh
sizes = sorted((mesh.measure(i), mesh.center(i)) for i in range(len(mesh.cells)))
print(round(math.dist(sizes[0][1], (1, 1)), 2), round(sizes[-1][0] / sizes[0][0]))
```

```text
0.05 1024
```

The smallest cell touches the corner. Two straight walls of the length two and the
thickness one would lose `4`; the rest is the effect of the corner, for which
textbooks of heat transfer give about `0.54`.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/pde-goal-refinement-dark.png"><img alt="Error of the heat flow through an L-shaped wall against the number of unknowns, for uniform meshes and for meshes refined for the heat flow, with the error estimate" src="../images/guides/pde-goal-refinement.png"></picture>

*Error of the heat flow, measured against the finest result 4.5587. Refined for the heat
flow, a mesh with 209 unknowns is as accurate as a uniform mesh with 1,377. The points are
the estimates of the program, which does not know the reference.*

## 4. Numerical error and uncertain parameters in one budget

The same calculation gives the derivatives by all parameters. The conductivity of a
fin falls with the temperature, and the heat transfer coefficient is not known well.

```python
fin = WeakForm(
    flux=lambda x, u, g, p: [(p[0] - p[1] * u) * v for v in g],
    fixed={"left": 1.0},
    boundary={"top": lambda x, u, p: -p[2] * u, "right": lambda x, u, p: -p[2] * u},
    parameters=3,
)
plate = rectangle_mesh((0, 0), (2, 0.5), (8, 2))
result = solve_for_goal(
    fin, plate, Goal(through={"left": 1.0}), tolerance=1e-3,
    parameters=[1.0, 0.2, 0.3],
)
print(round(result.value, 4), result.error < 1e-3)
print([round(v, 3) for v in result.gradient])

standard = [0.03, 0.02, 0.045]
from_parameters = math.hypot(*(g * s for g, s in zip(result.gradient, standard)))
print(round(from_parameters, 4), round(result.error / from_parameters, 3))
```

```text
0.3395 True
[0.177, -0.127, 0.628]
0.0289 0.034
```

The bottom is not named; it is a plane of symmetry without a flow. The last line
answers a question that is rarely asked: the discretization error is a small part of
the uncertainty of the result, and a finer mesh would be wasted.

## 5. Two unknown functions: a plate under tension

With `states=2` the solution is a vector and `g[i]` is the gradient of its component
`i`. The flux is the matrix of stresses. One component of a side can be fixed alone.

```python
young, ratio = 1.0, 0.3

def plane_stress(x, u, g):
    factor = young / (1 - ratio**2)
    shear = young / (2 * (1 + ratio)) * (g[0][1] + g[1][0])
    return [
        [factor * (g[0][0] + ratio * g[1][1]), shear],
        [shear, factor * (g[1][1] + ratio * g[0][0])],
    ]

plate = WeakForm(
    plane_stress,
    states=2,
    fixed={"left": [0.0, None], "bottom": [None, 0.0]},
    boundary={"right": lambda x, u: [0.01, 0.0]},
)
square = rectangle_mesh((0, 0), (1, 1), (2, 2))
from uncertis.numerics.pde import solve_weak_form

moved = solve_weak_form(plate, square)
print([round(v, 6) for v in moved((1.0, 1.0))])
```

```text
[0.01, -0.003]
```

The strain is `0.01` along the load and `-0.003` across, as it must be.

## Common pitfalls

- **The estimate is not a bound.** It becomes accurate when the mesh shows the
  features of the solution. The history tells: the corrected values,
  `value + estimate`, must have settled.
- **`boundary` is what enters.** The condition is `F . n = g`. A loss has a negative
  sign.
- **Parts without a condition are closed.** This is right for a plane of symmetry and
  wrong for a forgotten side.
- **Curved boundaries** are polygons. Give their curves in `mapped`, and refine there
  first; this error is not part of the estimate.
- **A boundary value problem can have several solutions.** Try another first guess.
- **Dominant convection** needs cells that resolve the layers. No stabilization is
  added.
