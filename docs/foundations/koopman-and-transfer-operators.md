# Linear Operators for Nonlinear Systems

A nonlinear system moves its state in a complicated way. But it moves *functions* of the state
linearly: `(K g)(x) = g(F(x))` is the function `g` one step later, and `K (a g + b h)` is
`a K g + b K h` whatever `F` is. Densities move linearly too. Decay rates, slow processes, long-time
laws and forecasts are statements about these operators.

The price is that they act on infinitely many dimensions. A matrix fitted to data always has
eigenvalues, also when the system has none. This guide covers `uncertis.dynamics.operators`. Every
result there comes with what the finite matrix leaves out: a residual, a bound or a proof.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-OPER-GAL-001] to [EQ-OPER-LIFT-003] and [EQ-CARL-001] to [EQ-CARL-003] in the
[equation registry](../equation-registry.md) and the decisions
[ADR-0646](../adr/ADR-0646-operators-with-residuals.md),
[ADR-0647](../adr/ADR-0647-proved-relaxation-rates.md),
[ADR-0648](../adr/ADR-0648-proved-invariant-densities.md),
[ADR-0649](../adr/ADR-0649-carleman-with-a-sharp-bound.md) and
[ADR-0662](../adr/ADR-0662-lifted-models-with-inputs.md). The method of residuals is that of
[REF-COLBROOK-TOWNSEND-2024].

## 1. Eigenvalues that belong to the system

`x -> 0.9 x`, `y -> 0.5 y + 0.3 x^2` is nonlinear, but the functions `1, x, y, x^2` move only among
themselves. Its operator therefore has the eigenvalues 1, 0.9, 0.5 and 0.81. We add two functions that
do not fit.

```python
import math
import random

from uncertis.dynamics.operators import koopman_operator

rng = random.Random(1)
states = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(400)]


def step(s):
    return 0.9 * s[0], 0.5 * s[1] + 0.3 * s[0] ** 2


def functions(s):
    x, y = s
    return [1.0, x, y, x * x, math.sin(3 * x), math.exp(-4 * y * y)]


operator = koopman_operator(functions, states, step)
for mode in sorted(operator.modes(), key=lambda mode: -mode.value.real):
    print(f"{mode.value.real:7.4f}  residual {mode.residual:.4f}", mode.residual < 1e-6)
```

```text
 1.0000  residual 0.0000 True
 0.9000  residual 0.0000 True
 0.8100  residual 0.0000 True
 0.8050  residual 0.0059 False
 0.5000  residual 0.0000 True
 0.4912  residual 0.0071 False
```

All six numbers are eigenvalues of the matrix, and 0.8050 looks as good as 0.8100. The residual
`|K g - value g|/|g|` tells which are eigenvalues of the system. It is known because
`koopman_operator` also keeps the part of `K g` that leaves the span of the functions.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/false-eigenvalues-dark.png"><img alt="Residual against the value for fifteen eigenvalues of a matrix: nine at the level of rounding lie on known eigenvalues, six with residuals from 0.005 to 0.14 lie elsewhere" src="../images/guides/false-eigenvalues.png"></picture>

*Residuals of all eigenvalues for the same map with 15 functions: nine monomials that move among
themselves and six bumps. The 9 eigenvalues of the system have residuals at the level of rounding. The
other six come from the matrix alone; their residuals lie between 0.005 and 0.14. Pairs of
complex numbers share one point.*

The points were used twice here, to find the functions and to judge them. With few points per
function this is too kind. `check_mode` takes new points and gives a standard error:

```python
from uncertis.dynamics.operators import check_mode

few = states[:12]
found = koopman_operator(functions, few, step)
fresh = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(2000)]
worst = found.modes()[-1]
check = check_mode(found, worst, fresh, [step(s) for s in fresh])
print(f"{worst.residual:.2f} on the points of the fit, {check.residual:.2f} on new ones")
print(f"below {check.upper(0.99):.2f} with 99 percent confidence")
```

```text
0.03 on the points of the fit, 0.05 on new ones
below 0.05 with 99 percent confidence
```

## 2. A system without eigenvalues

Doubling an angle is chaotic and mixing: no function except the constant is an eigenfunction. The
matrix has eigenvalues all the same.

```python
def waves(s):
    return [1.0] + [f(k * s[0]) for k in range(1, 9) for f in (math.cos, math.sin)]


angles = [(math.tau * k / 128,) for k in range(128)]
doubling = koopman_operator(waves, angles, lambda s: (2 * s[0],))
print([round(m.residual, 2) for m in doubling.modes()[:6]])
lower, upper = doubling.without_constants().least_residual()
print(f"no function of mean zero comes below {lower:.2f}")
```

```text
[0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
no function of mean zero comes below 0.60
```

The last line is a statement about *all* combinations of the 16 waves and all numbers on the unit
circle, with a lower and an upper bound.

## 3. Forecasts that know their error

For a law that the system conserves, `forecast` returns the function some steps later and a bound of
the root of the mean square error.

```python
from uncertis.dynamics.operators import generator_operator
from uncertis.dynamics.stochastic import DiffusionProcess
from uncertis.numerics import admath
from uncertis.numerics.quadrature.gauss import normal_gauss_rule

process = DiffusionProcess(lambda t, x: [-x[0]], lambda t, x: [[math.sqrt(2.0)]], 1)
nodes, weights = normal_gauss_rule(40)
points = [(x,) for x in nodes]


def powers(x):
    return [1.0] + [x[0] ** k for k in range(1, 8)] + [admath.sin(x[0])]


generator = generator_operator(powers, process, points, weights=weights)
later = generator.forecast([0.0] * 8 + [1.0], 0.5)
value = generator.evaluate(later.coefficients, (1.2,))
decay = math.exp(-0.5)
exact = math.sin(1.2 * decay) * math.exp(-0.5 * (1 - decay**2))
print(f"{value:.6f} {exact:.6f}, error below {later.error:.0e} in the mean")
```

```text
0.484982 0.484982, error below 2e-03 in the mean
```

The value is the mean of `sin X` after the time 0.5 for a start at 1.2, from a generator and without
simulating a path. For reversible processes `rate_bounds` turns the same matrices into bounds of the
relaxation rates.

## 4. How long until the start is forgotten?

A particle in a double well mostly shakes in one of them and rarely changes the side. The rate of this
change decides how long a simulation has to run. For one state `relaxation_rate` proves it from both
sides, with all rounding errors:

```python
from uncertis.dynamics.operators import relaxation_rate


def drift(x):
    return x - x**3


for noise in (0.5, 0.05, 0.005):
    rate = relaxation_rate(drift, noise, (-4.0, 4.0) if noise > 0.1 else (-2.0, 2.0))
    width = (rate.upper - rate.lower) / rate.lower
    print(f"{noise}: {rate.lower:.9g} to {rate.upper:.9g}, relative width {width:.0e}")
low, high = rate.time_to(0.01)
print(f"to one percent of the start: {low:.3g} to {high:.3g}")
```

```text
0.5: 0.422944645 to 0.422944645, relative width 5e-10
0.05: 0.00277614064 to 0.00277614064, relative width 2e-10
0.005: 8.61620069e-23 to 8.61620074e-23, relative width 6e-09
to one percent of the start: 5.34e+22 to 5.34e+22
```

The last rate is about `1e-22`. A simulation could never see it, and a grid would lose it in rounding
errors. The proof uses only sums of positive numbers.

## 5. The long-time law of a chaotic map

A computer cannot follow the map `x -> 2 x mod 1`: each step shifts out one binary digit.

```python
x, count = 0.1, 0
while x > 0.0:
    x, count = (2 * x) % 1.0, count + 1
print(count, x)
```

```text
55 0.0
```

After 55 steps every orbit is at zero. The histogram of a computed orbit is therefore no statement
about the map. `invariant_density` proves one. The map is given by its branches, or folded from one
increasing function:

```python
from uncertis.dynamics.operators import ExpandingMap, invariant_density

curved = ExpandingMap.folded(lambda x: 2 * x + x * (1 - x) / 2)
law = invariant_density(curved)
print(f"error of the density {law.error:.0e}")
growth = law.lyapunov_exponent()
print(f"exponent {growth.lo:.12f} to {growth.hi:.12f}")
print(f"half of the interval: {law.probability(0, 0.5).midpoint:.10f} of the time")
```

```text
error of the density 2e-13
exponent 0.657661780007 to 0.657661780007
half of the interval: 0.4278157400 of the time
```

The enclosures hold for almost every starting point. The same proof gives the **error bar of a time
average**, which the usual formula for independent points gets wrong:

```python
spread = law.time_average_variance(lambda x: x).midpoint
single = law.mean(lambda x: x * x).midpoint - law.mean(lambda x: x).midpoint ** 2
print(f"variance of a mean over n steps: {spread:.4f}/n, not {single:.4f}/n")
```

```text
variance of a mean over n steps: 0.2930/n, not 0.0830/n
```

If a branch does not cover the interval, the density has jumps. The pieces of the approximation then
follow the jumps:

```python
from fractions import Fraction

steep = ExpandingMap.folded(lambda x: Fraction(17, 10) * x)
law = invariant_density(steep)
share = law.probability(0, 0.7)
print(f"error {law.error:.0e}, first part {share.midpoint:.8f}")
equal = invariant_density(steep, degree=0, cells=4096)
print(f"with 4096 equal cells: error {equal.error:.0e}")
```

```text
error 7e-11, first part 0.81378577
with 4096 equal cells: error 4e-03
```

## 6. Sets that are left rarely

For chains with many states, `metastable_sets` looks for groups that are left rarely. The division
comes from a heuristic; the bound holds for every division.

```python
from uncertis.dynamics.operators import metastable_sets

groups = [k % 3 for k in range(24)]
rows = []
for a in groups:
    row = [(1.0 if a == b else 0.01) * rng.uniform(0.5, 1.0) for b in groups]
    total = math.fsum(row)
    rows.append([v / total for v in row])
sets = metastable_sets(rows, 3)
print(len(set(zip(sets.labels, groups))) == 3, [round(v, 3) for v in sets.stay])
print(f"{sets.total:.4f} of at most {sets.bound:.4f}")
```

```text
True [0.98, 0.98, 0.981]
2.9410 of at most 2.9410
```

`coherent_sets` does the same for a time span of a flow that never returns, with one division before
and one after. `box_transitions` makes the matrix from samples of a flow.

## 7. A nonlinear equation as a linear one

The products `z, z^2, z^3, ...` of a polynomial equation obey a linear system without end. Cut after
some order, it is an ordinary linear system, and the error of the cut has a bound. A linear system
carries mean values, so it moves a whole law:

```python
from uncertis.dynamics.operators import carleman_system


def field(x):
    return [-0.5 * x[0] + 2 * x[1] + 0.1 * x[0] * x[1], -2 * x[0] - 0.5 * x[1] + 0.2 * x[0] ** 2]


def box(powers):
    # Mean values of x^a y^b for uniform x in (-0.3, 0.3) and y in (-0.2, 0.2).
    a, b = powers
    return 0.0 if a % 2 or b % 2 else 0.3**a / (a + 1) * 0.2**b / (b + 1)


for order in (2, 4, 6):
    system = carleman_system(field, (0.0, 0.0), order=order)
    result = system.moments(box, math.hypot(0.3, 0.2), 1.5)
    print(order, system.unknowns, f"mean {result.mean[0]:.7f}, error below {result.mean_error:.0e}")
```

```text
2 5 mean 0.0014564, error below 1e-03
4 14 mean 0.0014570, error below 6e-06
6 27 mean 0.0014570, error below 4e-08
```

The mean moves away from zero because of the squares; a linearization would miss this. No samples
were drawn, and nothing was assumed to be normal.

```python
print(f"{system.horizon((0.3, 0.2)):.0f}")
strong = carleman_system(lambda x: [x[0] ** 2], (0.0,), order=8)
print(f"{strong.horizon((0.5,)):.2f}")
try:
    strong.solution((0.5,), 2.5)
except ValueError as reason:
    print(str(reason).split(":")[0])
```

```text
1000000
2.00
there is no bound for this start and time
```

`x' = x^2` with the start 0.5 is infinite at the time 2. The first system has a bound for all times (the
number is the largest time that is tried).

## 8. Predict and control with limits

With inputs the functions `v(x)` obey `v' = (A + u N) v + r(x, u)`. `lifted_predictor` chooses the matrices for a region of
states and proves how large the rest `r` can be there. A prediction then needs only products of small matrices,
and the rest gives the radius of a tube that contains the true state. Here is an arm that swings under a torque, with
60 random torques:

```python
import random

from uncertis.dynamics.control import ControlAffineSystem
from uncertis.dynamics.operators import LiftedController, lifted_predictor
from uncertis.numerics import admath

arm = ControlAffineSystem(
    2,
    (lambda x: [0 * x[0], 1 + 0 * x[0]],),
    drift=lambda x: [x[1], -1 * admath.sin(x[0]) - 0.3 * x[1]],
)
draw = random.Random(1)
torques = [(draw.uniform(-0.3, 0.3),) for _ in range(60)]
for degree, products in ((1, True), (5, False), (3, True), (5, True)):
    model = lifted_predictor(arm, [(-1, 1), (-1, 1)], degree, products=products)
    tube = model.tube((0.4, 0.0), torques, 0.05)
    kind = "with" if products else "without"
    print(f"{model.functions:2} functions, {kind} products: {tube.radii[-1][0]:.1g}")
```

```text
 3 functions, with products: 0.1
21 functions, without products: 0.2
10 functions, with products: 0.04
21 functions, with products: 0.005
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/products-make-it-sharp-dark.png"><img alt="Radius of the proved tube against time for four models of a swinging arm: without products of input and functions many functions are no better than a linearization, with products the radius falls with their number" src="../images/guides/products-make-it-sharp.png"></picture>

*Radius of the tube for the angle, in radians, for one plan of 60 torques. After 3 seconds the linearization with 3 functions proves
the angle within 0.11, 21 functions without products within 0.17, and 21 functions with products within 0.005.*

The first line is the usual linearization. More functions do not help as long as the model stays linear in the input: the
products of the input with the functions land in the rest, and it is as large as the input. With the products the radius falls
by a factor of about ten whenever the degree grows by two.

`LiftedController` plans with such a model. It moves the limits of the states inwards by the radius of the tube, solves a few
quadratic programs, and says for how many steps the limits are proved to hold:

```python
model = lifted_predictor(arm, [(-1.5, 1.5), (-1.5, 1.5)], 3)
control = LiftedController(
    model,
    step=0.1,
    horizon=12,
    state_weights=(10, 1),
    input_weights=(0.01,),
    limits=[(-1.0, 0.5), (-0.8, 0.8)],
    effort=[(-1, 1)],
    target=(0.6, 0.0),
)
action = control.act((-0.3, 0.4))
print(f"torque {action.inputs[0]:.2f}, limits kept for {action.guaranteed} steps")
end = action.plan.tube
print(f"angle at the end {end.states[-1][0]:.2f}, radius {end.radii[-1][0]:.3f}")
```

```text
torque 1.00, limits kept for 12 steps
angle at the end 0.41, radius 0.018
```

The target lies behind the limit. The plan stops in front of it, as close as the proof allows. If a later search finds no
plan with a proof, `act` continues the last one, whose guarantee still holds. Pass `force` for unknown forces and `start_error`
for measured states; both widen the tube.

This is a tool for moderate nonlinearities and few states. For one given plan
[`verified_flow`](verified-numerics.md) gives a much narrower enclosure, but it says nothing about how to change the plan.

## Common pitfalls

- **An eigenvalue of a matrix from data proves nothing.** Look at its residual. A small one is
  evidence for an eigenvalue; a large one says only that these functions do not contain the
  eigenfunction.
- **For chaotic systems decay is not an eigenvalue.** Correlations of the doubling map decay fast,
  but in the mean square no function decays: the residuals stay large.
- **Noise is part of the residual.** If the data come from a system with random steps, `K` is the mean
  over the noise, and one successor per state leaves its variance in the residual.
- **Choose the measure.** Norms, residuals and forecast errors refer to the law of the points. Bounds of
  forecasts need a law that the system conserves.
- **A proved rate belongs to the equation you wrote down**, with its boundary conditions. The interval
  has to contain nearly all of the stationary law, or the bounds are wide.
- **The Carleman bound depends on the center and on the size of the start.** Choose an equilibrium as
  the center.
- **A lifted model is proved on its region only.** `valid` counts the steps before the tube reaches the
  border. A larger region needs a higher degree.
