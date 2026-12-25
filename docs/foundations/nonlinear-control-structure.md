# What a Nonlinear System Can Reach and What Its Outputs Show

A car has two inputs, speed and steering, and four coordinates. It cannot move sideways, and
yet every driver knows how to get it into a parking space. A satellite with two working
reaction wheels can be turned into every attitude, unless its body is symmetric in one
particular way. A robot that measures the distance to a beacon can compute its position up to
one unknown, however long it drives. These statements follow from brackets and derivatives at
one point.

This guide covers `ControlAffineSystem` and the functions around it in
`uncertis.dynamics.control`. Optimal control is the subject of
[another guide](optimal-control.md).

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-CTRL-LIE-001] to [EQ-CTRL-LIE-005], [EQ-CTRL-STEER-001] and [EQ-CTRL-STEER-002] in the
[equation registry](../equation-registry.md),
[ADR-0642](../adr/ADR-0642-structure-of-control-systems.md) and
[ADR-0666](../adr/ADR-0666-inputs-that-reach-a-goal.md). The textbook is [REF-ISIDORI-1995].

## 1. Directions that no input has

A system `x' = f(x) + u_1 g_1(x) + ...` is given by its fields, written as functions. Here the
car has the coordinates position, heading and steering angle:

```python
from fractions import Fraction

from uncertis.dynamics.control import ControlAffineSystem, accessibility
from uncertis.numerics import admath


def drive(x):
    return (admath.cos(x[2]), admath.sin(x[2]), admath.tan(x[3]), 0)


def wheel(x):
    return (0, 0, 0, 1)


car = ControlAffineSystem(4, (drive, wheel), input_names=("drive", "steer"))
start = (Fraction(0),) * 4
found = accessibility(car, start)
print(found.growth, found.exact)
for name, direction in zip(found.brackets, found.directions):
    print(name, [int(v) for v in direction])
```

```text
(2, 3, 4) True
drive [1, 0, 0, 0]
steer [0, 0, 0, 1]
[drive, steer] [0, 0, -1, 0]
[drive, [drive, steer]] [0, 1, 0, 0]
```

Drive, steer, drive back, steer back: the car has turned a little. That is the bracket
`[drive, steer]`. Driving combined with this turn moves the car sideways. With three nested
fields all four directions are there, so the car can reach every nearby state.

The numbers are fractions, so the ranks are **exact**. This works at points where the fields
and all their derivatives are rational. At other points the ranks are decided with a
tolerance, and `exact` is false.

If the rank is too small, `unreached` shows what no input can change. A satellite on a circular
orbit has a thruster that points away from the Earth:

```python
def orbit(x):
    distance, climb, angle, rate = x
    return (
        climb,
        distance * rate**2 - 1 / distance**2,
        rate - 1,  # Seen from a frame that turns once per orbit.
        -2 * climb * rate / distance,
    )


circle = (Fraction(1), Fraction(0), Fraction(0), Fraction(1))
radial = ControlAffineSystem(4, (lambda x: (0, 1, 0, 0),), orbit)
found = accessibility(radial, circle)
print(found.rank, [int(v) for v in found.unreached[0]])
```

```text
3 [2, 0, 0, 1]
```

The covector `(2, 0, 0, 1)` is the gradient of `distance^2 * rate`: the angular momentum. A
radial force cannot change it. A thruster along the path can.

## 2. Every state, in any short time

A full rank says that the states that can be reached fill an open set. They need not surround
the start. In the system `x' = u`, `y' = x^2` the second coordinate only grows.

```python
from uncertis.dynamics.control import small_time_controllability


def one_input(drift):
    return ControlAffineSystem(2, (lambda x: (1, 0),), drift)


origin = (Fraction(0), Fraction(0))
for power in (2, 3):
    system = one_input(lambda x, power=power: (0, x[0] ** power))
    answer = small_time_controllability(system, origin)
    print(power, accessibility(system, origin).rank, answer.verdict)
```

```text
2 2 not controllable
3 2 controllable
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/one-sided-brackets-dark.png"><img alt="States after one second for 500 random inputs of two systems: with a square all of them are above the start, with a cube they lie on both sides" src="../images/guides/one-sided-brackets.png"></picture>

*States after one second for 500 random inputs of each system, all starting at the origin.
With a square no input leads below the start. With a cube, 52 percent of the end points lie
below it. The points are samples. They illustrate the answer, they do not prove it.*

The bracket `[g, [g, f]]` contains the input twice. Changing the sign of the input does not
change it, so it pushes in one direction. The condition of Sussmann asks whether all such
brackets are balanced by lighter ones. It is sufficient. For one input the program also knows
a necessary condition. Between the two it answers `undecided`, and says which brackets are the
problem.

A satellite with two torques passes. The coordinates are the attitude as a vector of Gibbs and
the rates:

```python
MOMENTS = (3, 2, 1)


def body(x):
    g, w = x[:3], x[3:]
    along = sum(a * b for a, b in zip(g, w))
    cross = (
        g[1] * w[2] - g[2] * w[1],
        g[2] * w[0] - g[0] * w[2],
        g[0] * w[1] - g[1] * w[0],
    )
    a, b, c = MOMENTS
    return (
        *((p + q + r * along) / 2 for p, q, r in zip(w, cross, g)),
        Fraction(b - c, a) * w[1] * w[2],
        Fraction(c - a, b) * w[2] * w[0],
        Fraction(a - b, c) * w[0] * w[1],
    )


wheels = (lambda x: (0, 0, 0, 1, 0, 0), lambda x: (0, 0, 0, 0, 1, 0))
satellite = ControlAffineSystem(6, wheels, body)
answer = small_time_controllability(satellite, (Fraction(0),) * 6)
print(answer.verdict, answer.exact)
MOMENTS = (2, 2, 1)
print(accessibility(satellite, (Fraction(0),) * 6).rank)
```

```text
controllable True
5
```

With two equal moments the rate about the axis of symmetry cannot be changed, and the rank
falls.

## 3. What the outputs show

A robot knows its speed and its rate of turn, and measures the distance to a beacon at the
origin.

```python
from uncertis.dynamics.control import observability

robot = ControlAffineSystem(
    3,
    (lambda x: (admath.cos(x[2]), admath.sin(x[2]), 0), lambda x: (0, 0, 1)),
    outputs=lambda x: (x[0] ** 2 + x[1] ** 2,),
)
seen = observability(robot, (Fraction(1), Fraction(2), Fraction(0)))
print(seen.rank, seen.functions)
print([int(v) for v in seen.unobservable[0]])
```

```text
2 ('h1', 'L_g1 h1')
[-2, 1, 1]
```

Two of three coordinates can be found. The direction `(-2, 1, 1)` is a turn about the beacon
that takes the heading along. No driving helps. A filter for this robot must not become certain
about this direction; the [guide on uncertain poses](uncertainty-on-groups.md) shows what
happens if it does.

## 4. A feedback that makes the output linear

How many derivatives does an output need until the input appears? If this number is known, the
input can be chosen such that the output behaves like a chain of integrators. A robot arm has
a motor that acts through a spring:

```python
from uncertis.dynamics.control import (
    LinearizingFeedback,
    feedback_linearizability,
    relative_degree,
)


def arm(x):
    return (x[1], -admath.sin(x[0]) - x[0] + x[2], x[3], x[0] - x[2])


motor = ControlAffineSystem(4, (lambda x: (0, 0, 0, 1),), arm, lambda x: (x[0],))
print(relative_degree(motor, (Fraction(0),) * 4).degrees)
law = LinearizingFeedback(motor, (0.0,) * 4)
state, step = [1.0, 0.0, 0.0, 0.0], 0.01
for _ in range(1000):
    angle, rate, second, third = law.coordinates(state)[0]
    wanted = -(angle + 4 * rate + 6 * second + 4 * third)
    (torque,) = law.control(state, (wanted,))
    slope = [float(v) for v in arm(state)]
    slope[3] += torque
    state = [x + step * v for x, v in zip(state, slope)]
print(f"{abs(state[0]):.3f}")
```

```text
(4,)
0.035
```

The closed loop obeys `(d/dt + 1)^4 y = 0`, for large angles as well. All derivatives come from
the power series of the fields; nothing was derived by hand.

This does not always work. A ball that rolls on a beam loses its relative degree at rest, and
no change of coordinates repairs that:

```python
def ball(x):
    return (x[1], x[0] * x[3] ** 2 - admath.sin(x[2]), x[3], 0)


beam = ControlAffineSystem(4, (lambda x: (0, 0, 0, 1),), ball, lambda x: (x[0],))
print(relative_degree(beam, (Fraction(0),) * 4).is_defined)
print(feedback_linearizability(beam, (Fraction(0),) * 4).reason)
```

```text
False
brackets of G_1 leave G_1
```

The failure is a proof, because all numbers are rational. A positive answer compares fields up
to the order of their power series that the call states.

## 5. Inputs that reach a goal

Section 1 says that the car can move sideways. `steer` finds out how. The goal is one car length to the left, with the same
heading and straight wheels, within ten seconds:

```python
from uncertis.dynamics.control import steer

plan = steer(car, (0, 0, 0, 0), (0, 1, 0, 0), duration=10.0, waves=3, typical=(1.0, 0.1))
path = plan.trajectory()
speeds = [plan.inputs(0.01 * k)[0] for k in range(1001)]
print("reached:", plan.reached, " distance below 1e-10:", plan.miss < 1e-10)
print("changes of direction:", sum(a * b < 0 for a, b in zip(speeds, speeds[1:])))
print(f"largest angle of the wheels: {max(abs(path(0.1 * k)[3]) for k in range(101)):.2f}")
```

```text
reached: True  distance below 1e-10: True
changes of direction: 2
largest angle of the wheels: 0.19
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/parking-by-brackets-dark.png"><img alt="Path of a car that moves one length sideways: it swings forward, back behind its start and forward again, and ends beside the start with the same heading" src="../images/guides/parking-by-brackets.png"></picture>

*A car moves sideways by one length in 10 seconds, with 2 changes of direction. The wheels turn by at most 11 degrees.*

The inputs are sums of a constant and a few waves. `typical` gives the sizes at which both inputs count the same: one length per
second and 0.1 radians per second. A larger value for the wheel would allow large angles and a shorter way.

Methods that start from rest or from a straight line cannot find such a plan. To first order nothing that the inputs do near rest
moves the car sideways ([EQ-CTRL-STEER-001]). `steer` starts from random loops, moves their end to the goal, and then
lowers the effort. A different `seed` can end in a different way.

The plan is a formula, so its end point can be proved. `rates` runs in interval arithmetic:

```python
from uncertis.numerics.verified import verified_flow

end = verified_flow(plan.rates, plan.start, plan.duration).state
far = max(max(abs(v.lo - g), abs(v.hi - g)) for v, g in zip(end, plan.goal))
print("proved distance below 1e-8:", far < 1e-8)
```

```text
proved distance below 1e-8: True
```

If nothing is found, `reached` is false, and the message says how many directions the brackets give:

```python
def push(x):
    return (1, 0, x[1])


def lift(x):
    return (0, 1, x[0])


level = ControlAffineSystem(3, (push, lift))  # The third state is x * y.
print(steer(level, (0, 0, 0), (0, 0, 1), attempts=2).message)
```

```text
no inputs were found in 2 attempts; brackets at the start give only 2 of 3 directions
```

## Common pitfalls

- **A small rank is no proof.** `accessibility` looks at brackets up to a depth. If the rank
  grew with the last length, try a larger depth. If a conserved quantity explains the missing
  direction, check its gradient at a second point.
- **Special points.** At a point with much symmetry the rank can be smaller than next to it.
  `growth` differs then as well.
- **Directions, not sizes.** To move a small distance `d` along a bracket of three fields takes
  a path of about the length `d^(1/3)`, which is much longer than `d`.
- **A plan is an open loop.** `steer` knows no obstacles, no limits and no disturbances. Give its plan to
  `solve_by_collocation` as first guess to add limits, and plan again on the way.
- **Hidden motions.** After the linearization of an output the coordinates counted by
  `internal` move on their own. If they are unstable, the output is perfect and the system
  breaks.
- **Discrete symmetries.** Observability here is local. Two states that are far apart can still
  give the same outputs.
