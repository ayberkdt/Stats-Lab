# Optimal Control

Which thrust brings a vehicle to its target with the least fuel? How should a
controller react when the plan is disturbed, and what can be promised when the
disturbances are random? This guide covers `uncertis.dynamics.control`. It solves
one problem with several methods, because their agreement is the best check.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-CTL-LQR-001] to [EQ-CTL-STO-003] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0622](../adr/ADR-0622-optimal-control-by-methods-that-check-each-other.md).
Textbooks: [REF-BRYSON-HO-1975] and [REF-BETTS-2010]; [REF-KELLY-2017] is a good
introduction to collocation.

## 1. Which method?

| Question | Function | Strength | Limit |
| --- | --- | --- | --- |
| linear system, quadratic cost | `solve_continuous_riccati`, `solve_discrete_riccati` | exact, immediate | no limits |
| a trajectory from a poor first guess | `solve_by_collocation` | robust, takes limits | accuracy of the grid |
| the same trajectory with twelve digits | `solve_extremal` | independent of any grid | needs a good start, no active limits |
| a trajectory with feedback | `optimize_trajectory` | gains for free | needs a first guess that stays finite |
| a control for every state | `solve_hjb` | global minimum, noise | one or two states |
| the same for more states | `solve_tensor_feedback` | noise, up to six states | needs a start that stabilizes, no limits of the control |
| a promise about random disturbances | `steer_distribution` | global minimum, risks | linear system |

## 2. The regulator

A unit mass is driven by a force. The regulator for a unit weight on the position
and on the force has a well known gain.

```python
from uncertis.dynamics.control import solve_continuous_riccati

regulator = solve_continuous_riccati(
    [[0, 1], [0, 0]], [[0], [1]], [[1, 0], [0, 0]], [[1]]
)
print([round(k, 12) for k in regulator.gain[0]])
print(regulator.residual < 1e-14)
```

```text
[1.0, 1.414213562373]
True
```

The gain is `(1, sqrt 2)`. The control is `u = -K x`.

## 3. A trajectory by collocation

A pole hangs from a cart. A force on the cart shall bring it upright in two
seconds, one unit further along, with the least effort. The functions are written
once with `admath`; all derivatives follow from the recording.

```python
import math
from uncertis.numerics import admath
from uncertis.dynamics.control import OptimalControlProblem, solve_by_collocation

def cart_pole(t, x, u):
    s, c = admath.sin(x[1]), admath.cos(x[1])
    mass = 1.0 + 0.3 * (1 - c * c)
    return [
        x[2],
        x[3],
        (0.15 * s * x[3] ** 2 + u[0] + 2.943 * c * s) / mass,
        -(0.15 * c * s * x[3] ** 2 + u[0] * c + 12.753 * s) / (0.5 * mass),
    ]

swing = OptimalControlProblem(
    dynamics=cart_pole,
    initial=[0.0, 0.0, 0.0, 0.0],
    controls=1,
    duration=2.0,
    running_cost=lambda t, x, u: u[0] ** 2,
    terminal_constraint=lambda t, x: [x[0] - 1, x[1] - math.pi, x[2], x[3]],
)
plan = solve_by_collocation(
    swing, lambda s: ([s, math.pi * s, 0.0, 0.0], [0.0]), tolerance=1e-4
)
print(plan.converged, plan.minimum, len(plan.times))
print(round(plan.cost, 2), plan.error < 1e-4)
```

```text
True True 41
58.81 True
```

The first guess is a straight line, which is no motion at all. `minimum` says that
the curvature of the discrete problem is positive in all free directions, and
`error` is measured between the grid points, for the states and for the cost. Limits
are given by `control_bounds`, `state_bounds` and `path_constraint`.

## 4. The same trajectory without a grid

The conditions of Pontryagin are a boundary value problem. `solve_extremal` derives
it from the same statement and starts from the solution above.

```python
from uncertis.dynamics.control import solve_extremal

extremal = solve_extremal(swing, plan)
print(round(extremal.cost, 6), extremal.residual < 1e-9)
print(extremal.hamiltonian_change < 1e-9)
print(max(abs(plan.state(0.02 * k)[1] - extremal.state(0.02 * k)[1])
          for k in range(101)) < 2e-3)
```

```text
58.807667 True
True
True
```

Both methods agree although they have nothing in common but the statement of the
problem. The Hamiltonian is constant, as it must be when time does not occur.

The word *local* matters. With another first grid the collocation finds a second
solution for this problem, which moves the cart back before it moves forward and
costs 57.945. Both satisfy all conditions.

## 5. Feedback around a trajectory

Differential dynamic programming works in discrete time. Its result contains a gain
for every stage, so that a small disturbance is answered.

```python
from uncertis.dynamics.control import optimize_trajectory, runge_kutta_step

def pendulum(t, x, u):
    return [x[1], -9.81 * admath.sin(x[0]) - 0.1 * x[1] + u[0]]

step = runge_kutta_step(pendulum, 0.05)
path = optimize_trajectory(
    dynamics=step,
    stage_cost=lambda k, x, u: 0.0005 * u[0] ** 2,
    terminal_cost=lambda x: 100 * ((x[0] - math.pi) ** 2 + x[1] ** 2),
    initial=[0.0, 0.0],
    guess=[[0.5]] * 60,
)
print(path.converged, path.iterations)

def end(feedback):
    x = [0.05, 0.0]
    for k in range(60):
        u = path.control(k, x) if feedback else path.controls[k]
        x = [float(v) for v in step(k, x, u)]
    return math.hypot(x[0] - math.pi, x[1])

print(round(end(False), 2), end(True) < 0.01)
```

```text
True 20
3.55 True
```

## 6. A control for every state

For one or two states the equation of Hamilton, Jacobi and Bellman can be solved on a
grid. Noise is no complication. The shortest mean time to leave the interval
from -1 to 1, with a speed of at most one and a noise of 0.5:

```python
from uncertis.dynamics.control import solve_hjb

law = solve_hjb(
    drift=lambda x, u: [u[0]],
    running_cost=lambda x, u: 1.0,
    controls=[[-1.0], [1.0]],
    axes=[(-1.0, 1.0, 81)],
    noise=lambda x: [0.5],
    exit_cost=lambda x: 0.0,
)
print(round(law.value([0.0]), 3), law.control([0.4]))
b = 2 / 0.25
print(round(1 - (1 - math.exp(-b)) / b, 3))
```

```text
0.876 (1.0,)
0.875
```

The second line is the exact value for this problem.

A grid for three states and more is too large. `solve_tensor_feedback` writes the value
function as a polynomial in every state and stores it as a tensor train. It needs a first
feedback that stabilizes the system. A body that turns freely shall come to rest, with equal
prices for its three rates and three torques:

```python
from uncertis.dynamics.control import solve_tensor_feedback

inertia = (1.0, 2.0, 3.0)


def turning(w):
    a, b, c = inertia
    return [
        (b - c) / a * w[1] * w[2],
        (c - a) / b * w[2] * w[0],
        (a - b) / c * w[0] * w[1],
    ]


body = solve_tensor_feedback(
    drift=turning,
    actuators=lambda w: [
        [1 / inertia[i] if i == j else 0.0 for j in range(3)] for i in range(3)
    ],
    state_cost=lambda w: w[0] ** 2 + w[1] ** 2 + w[2] ** 2,
    control_weights=[1.0, 1.0, 1.0],
    box=[(-1.0, 1.0)] * 3,
    start=lambda w: [-0.5 * v for v in w],
    degree=2,
)
spin = (0.3, -0.5, 0.8)
print(body.converged, round(body.value(spin), 9))
print([round(u, 9) for u in body.control(spin)])
```

```text
True 2.51
[-0.3, 0.5, -0.8]
```

This is exact: the best torque is minus the rate, and the cost is twice the kinetic energy.
In general the value is a polynomial of the chosen degree, and `residual` says how well it
solves the equation. The [benchmark report](../research/tensor-mathematics/HIGH_DIMENSIONAL_BENCHMARK_REPORT.md)
compares it with the linear regulator and with optimized trajectories.

## 7. A promise about random disturbances

A linear system with noise has a distribution, not a trajectory.
`steer_distribution` plans the mean and the feedback together, so that limits hold
with a given probability.

```python
from uncertis.dynamics.control import (
    ChanceConstraint, LinearStochasticSystem, steer_distribution
)

stages = 8
system = LinearStochasticSystem(
    transitions=[[[1.0, 0.2], [0.0, 1.0]]] * stages,
    controls=[[[0.02], [0.2]]] * stages,
    noises=[[[0.0], [0.1]]] * stages,
    mean=[1.0, 0.0],
    covariance=[[0.01, 0.0], [0.0, 0.02]],
)
speed = [ChanceConstraint(k, [0.0, -1.0], 0.45) for k in range(1, stages + 1)]
weights = {"state_cost": [[1.0, 0.0], [0.0, 0.1]], "control_cost": [[0.1]]}
free = steer_distribution(system, **weights)
safe = steer_distribution(system, **weights, constraints=speed, risk=0.05)
print(round(free.cost, 2), round(safe.cost, 2))
print(safe.joint_risk <= 0.05 + 1e-6)
print([round(m[1], 2) for m in safe.means])
```

```text
4.75 6.68
True
[0.0, -0.19, -0.19, -0.19, -0.18, -0.17, -0.15, -0.11, -0.08]
```

Without the speed limit the plan is a linear-quadratic regulator. With it the mean speed stays far enough below the limit of 0.45 to leave room for
the noise. `law="any"` replaces the normal quantile by a factor that holds for
every distribution with the same covariance.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/control-speed-limit-dark.png"><img alt="Planned mean speed with the range of 99 per cent of the random motions against time, without and with a speed limit" src="../images/guides/control-speed-limit.png"></picture>

*Speed toward the target, planned without and with the limit of 0.45. Without it the
expected cost is 4.75, and in the worst stage the speed exceeds the limit with a
probability of 99 per cent. With it the cost rises to 6.68, and the risk of all stages
together is 5 per cent.*

## Common pitfalls

- **One first guess.** Collocation and the indirect method find local minima. A
  second guess, for example with the opposite direction of the first move, is a
  cheap test.
- **A guess that hides a size.** The problem is solved without units; the sizes come
  from the first guess, the bounds and the equation of motion. A state that is zero in
  the guess and acts on nothing else has no size, and one is assumed.
- **A jump of the control.** Collocation with a smooth control cannot represent it
  exactly. The refinement puts small intervals there; the cost is usually accurate
  long before the control is.
- **An active limit and `solve_extremal`.** The conditions used there assume an
  interior control. The function refuses such a problem.
- **A reflecting edge.** `solve_hjb` keeps the process on the grid. If the optimal
  paths want to leave it, the value near the edge is too small.
- **Joint and single risks.** `risk` is the probability that *any* constraint is
  violated. Giving every constraint this risk would promise much less.
