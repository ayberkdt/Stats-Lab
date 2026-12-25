# Regions of Safety for Nonlinear Systems

A pole that leans too far falls, whatever its motor does. A car that comes too close to a wall too fast hits it. In both cases a limit is
broken long after the moment at which it became inevitable. This guide shows how to

- find the states from which a controller can keep all limits for ever, with a proof from both sides,
- guard another controller, however strange its commands are,
- include walls, angles, regions to keep out of, and forces that are not known, and
- find how long it takes to reach a target, between two proved bounds.

The tools are in `dynamics.reachability`. The decision is recorded in [ADR-0670](../adr/ADR-0670-regions-that-a-controller-can-keep.md), the
derivations in sections 44 and 45 of the [derivations](../research/groups-and-operators/derivations.md). For linear systems and for proofs with
polynomials see [safe sets](safe-sets.md).

## 1. From where can it still be saved?

A pole stands on a hinge with a motor. The motor holds it up to an angle of 37 degrees, because its torque is 0.6 of what gravity needs at 90
degrees. It decides ten times per second between three torques, and gusts push with up to 0.05. The angle shall stay below one radian and the rate
below 1.2 radians per second:

```python
from uncertis.dynamics.reachability import safe_region
from uncertis.numerics import admath


def pole(x, torque):
    angle, rate = x
    return rate, admath.sin(angle) + torque


region = safe_region(
    pole,
    limits=[(-1.0, 1.0), (-1.2, 1.2)],
    inputs=[-0.6, 0.0, 0.6],
    period=0.1,
    forces=[0.0, 0.05],
    cells=128,
)
low, high = region.volume
print(f"between {low:.2f} and {high:.2f} of an area of {2.0 * 2.4:.2f}")
for state in ([0.4, 0.0], [0.4, 0.3], [0.8, -0.6], [0.8, -0.2]):
    print(state, region.verdict(state).value)
```

```text
between 1.98 and 2.33 of an area of 4.80
[0.4, 0.0] safe
[0.4, 0.3] unsafe
[0.8, -0.6] safe
[0.8, -0.2] undecided
```

`safe` means that some choice of torques keeps both limits for ever, whatever the gusts do. `unsafe` means that nothing helps: no controller with
this motor, however fast it is, keeps the limits against the worst gusts. The third state has a larger angle than the second one and is safe, because
it moves back. Between the two sets a thin strip stays undecided.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/still-to-be-saved-dark.png"><img alt="Rate against angle of a pole: a slanted band of states that can be saved, states beyond it that fall, a thin undecided strip between them, one path that leaves the band and one that stays inside" src="../images/guides/still-to-be-saved.png"></picture>

*Rate against angle of the pole. Between 41 and 48 percent of all states within the limits can be saved; the strip between the two colours is
undecided. With random commands the pole breaks a limit after 2.5 seconds. The guard of section 2 changes about 40% of 600 commands and keeps both limits
for a minute.*

## 2. A guard for any controller

`allowed` returns the inputs that are proved to lead to another safe state. A guard compares the command of another controller with this list and
replaces it only if it is not there. The other controller can be a neural network, a person, or here a random number:

```python
import math
import random

rng = random.Random(7)


def driven(guarded):
    state, changed = [0.0, 0.0], 0
    for step in range(600):
        torque, parts = rng.choice([-0.6, 0.0, 0.6]), 1
        if guarded:
            choices = region.allowed(state)
            if (torque, 0.1) not in [(c.value, c.duration) for c in choices]:
                torque = choices[0].value
                parts = round(choices[0].duration / 0.1)
                changed += 1
        for _ in range(parts):
            gust = rng.uniform(-0.05, 0.05)
            for _ in range(20):
                rate = math.sin(state[0]) + torque + gust
                state = [state[0] + 0.005 * state[1], state[1] + 0.005 * rate]
        if abs(state[0]) > 1.0 or abs(state[1]) > 1.2:
            return f"a limit was broken in period {step}"
    return f"kept both limits, about {round(changed / 600, 1):.0%} of the commands changed"


print("alone:  ", driven(guarded=False))
print("guarded:", driven(guarded=True))
```

```text
alone:   a limit was broken in period 24
guarded: kept both limits, about 40% of the commands changed
```

Some inputs have a `duration` of two or four periods. The proof then needs the input for all of this time, and the guard has to hold it. A state that
is safe always has at least one allowed input.

The guard is a table. Looking up a state takes less than a millisecond, and the long calculation is done before.

## 3. Walls, angles and things to keep away from

A car drives with constant speed beside two walls and can only turn slowly. Its state is the distance from the middle and the heading. The heading is
an angle, so the state after a full turn is the first one again. `wraps` names such states:

```python
road = safe_region(
    lambda x, turn: (admath.sin(x[1]), turn),
    limits=[(-1.0, 1.0), (-math.pi, math.pi)],
    inputs=[-1.0, 1.0],
    period=0.2,
    wraps=[1],
    cells=64,
)
for offset, degrees in ((0.5, 45), (0.9, 45), (0.5, 135)):
    state = [offset, math.radians(degrees)]
    turns = sorted({c.value for c in road.allowed(state)})
    print(offset, degrees, road.verdict(state).value, turns)
```

```text
0.5 45 safe [-1.0]
0.9 45 unsafe []
0.5 135 safe [1.0]
```

At 45 degrees the car can still turn away from the wall, but only to one side. The second car is closer, and no turn is tight enough. At 135
degrees the car still moves towards the wall, and turning on is the shorter way out.

`keep_out` takes functions of the state that must stay negative, such as `lambda x: 0.25 - x[0]**2 - x[1]**2` for a disc with the radius one half. A car in
the plane has three states; with 32 cells per state its answer takes 20 seconds.

An input can be anything that the function of the system understands. With names such as `"coast"` and `"burn"` the controller switches between two sets of equations.

A system without inputs is given `inputs=[None]`. The answer is then the largest set that no solution leaves. If all solutions in it end in one equilibrium, it is the
basin of attraction of this equilibrium within the limits.

## 4. How long does it take?

`arrival_times` asks for a target and returns two bounds of the least time. A cart has to stop near the origin with an acceleration of at most one:

```python
from uncertis.dynamics.reachability import arrival_times

times = arrival_times(
    lambda x, thrust: (x[1], thrust),
    limits=[(-1.0, 1.0), (-1.5, 1.5)],
    target=[(-0.1, 0.1), (-0.15, 0.15)],
    inputs=[-1.0, 0.0, 1.0],
    period=0.1,
    cells=64,
)
for state in ([0.8, 0.0], [0.8, 0.5], [0.8, 0.9]):
    low, high = times.bounds(state)
    print(state, f"{low:.1f} to {high:.1f}")
print(times.next_input([0.8, 0.0]))
```

```text
[0.8, 0.0] 1.3 to 1.9
[0.8, 0.5] 1.8 to 2.6
[0.8, 0.9] inf to inf
HeldInput(value=-1.0, duration=0.4)
```

From rest at 0.8 the exact time is 1.54. No controller is faster than the lower bound, and the inputs of `next_input` arrive within the upper one. For the
last state the lower bound is infinite: at this speed the cart cannot stop before the wall.

## 5. How good is the answer?

Every cell that has an answer is right. How many have none depends on the size of the cells. For the pole of section 1:

| Cells per state | Area proved safe | Area that may be safe | Undecided | Time |
|---:|---:|---:|---:|---:|
| 32 | 1.42 | 2.89 | 31 % | 2 s |
| 64 | 1.80 | 2.51 | 15 % | 3 s |
| 128 | 1.98 | 2.33 | 7.3 % | 9 s |
| 256 | 2.06 | 2.24 | 3.8 % | 20 s |
| 512 | 2.10 | 2.19 | 1.9 % | 74 s |

Half the width leaves half the strip. The grid is refined step by step, and only cells without an answer are looked at again, so the time does not grow
with the number of all cells.

The bounds of the least time are farther apart. For the cart they differ from the exact time by about 23 % on each side with 64 cells per state and by 15 % with 128,
because every decision adds about one cell of uncertainty.

## Common pitfalls

- **The motion during a period has to be larger than a cell.** Otherwise a state seems to stay in its cell whatever it does, and nothing is proved. Use
  a longer `period`, longer `holds` or more cells.
- **`unsafe` is about the inputs that were given.** If the input enters linearly, all values between the smallest and the largest one are covered. A motor with more
  torque, or another actuator, is another system.
- **Forces work in both directions.** A safe state is safe against all of them. An unsafe state may survive if the forces are kind.
- **The proofs are about the equations.** An error of the model has to be part of `forces`, with the size of the error in the rates of change.
- **A kink in the equations stops the proof.** Dry friction changes its sign with the speed, and cells where this happens stay undecided. Give the friction as an unknown force of its
  largest size instead.
- **A sensor can fail.** `verdict`, `allowed` and `next_input` raise a `ValueError` for a state with a number that is infinite or missing. Decide
  beforehand what the controller does then.
- **The number of cells grows with the number of states.** Two are easy and three take minutes. For four or more use the tools for linear systems or
  barrier functions, or leave out what matters little.
- **The equations are also used a little outside of the limits**, because a motion that leaves them is followed to the end of a step. A square root of a state whose
  limit is zero has no value there, and the cells beside it stay undecided.

## What each word means

| Word | Statement | Kind |
|---|---|---|
| `safe` | a controller with the given inputs and period keeps the limits for ever, against all forces | proved |
| `unsafe` | no controller does, if the forces are the worst ones | proved |
| `undecided` | nothing | — |
| upper bound of a time | the time of a controller that exists, `next_input` returns its inputs | proved |
| lower bound of a time | no controller is faster | proved |

Here proved means that all rounding errors and all errors of the solutions of the differential equations are inside of the bounds. The motions come from
`numerics.verified`, the bounds for unknown forces from a linear system that dominates the difference of two solutions.

## Reference

- Equations: [EQ-REACH-CELL-001], [EQ-REACH-CELL-002], [EQ-REACH-KEEP-001], [EQ-REACH-TIME-001] in the
  [equation registry](../equation-registry.md).
- Sources: [REF-AUBIN-2009] for the set of all states from which limits can be kept, which is called the viability kernel there, [REF-SAINT-PIERRE-1994] for
  its approximation on a grid, [REF-MITCHELL-BAYEN-TOMLIN-2005] for the same questions with a differential equation. All three were recorded from memory and
  are marked as unchecked.
- Related guides: [safe sets](safe-sets.md), [optimal control](optimal-control.md) and
  [what a nonlinear system can reach](nonlinear-control-structure.md).
