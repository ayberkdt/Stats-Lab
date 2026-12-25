# Sets, Reachability and Safety

Will the arm hit the wall? Can the spacecraft still stop in time? Simulations answer such questions for the
cases that were simulated. This guide shows how to answer them for all cases at once:

- compute sets of states and say whether they are exact, too large or too small,
- find where disturbances can drive a system, and from where it can still be steered to a target,
- compute the worst force and what it does,
- prove that a nonlinear system stays out of a region, or find a start that leads into it, and
- change the input of a controller as little as needed to keep a limit.

The tools are in `numerics.sets`, `dynamics.reachability`, `dynamics` and `dynamics.control`. The decisions are recorded in
[ADR-0656](../adr/ADR-0656-sets-that-say-what-they-prove.md), [ADR-0657](../adr/ADR-0657-reachable-sets-and-safety.md),
[ADR-0658](../adr/ADR-0658-invariant-sets-with-proof.md) and [ADR-0659](../adr/ADR-0659-barriers-and-safety-filters.md), the
derivations in sections 29 to 32 of the [derivations](../research/groups-and-operators/derivations.md).

## 1. Sets that can be cut

A thruster changes the position and the speed of a small spacecraft once per second. The thrust is limited to one
unit. From where can it reach a position and a speed near zero, and how?

```python
from uncertis.dynamics.reachability import controllable_sets
from uncertis.numerics.sets import ConstrainedZonotope

motion, thrust = [[1, 1], [0, 1]], [[0.5], [1]]
target = ConstrainedZonotope.from_box([(-0.2, 0.2), (-0.2, 0.2)])
found = controllable_sets(
    motion,
    thrust,
    controls=ConstrainedZonotope.from_box([(-1, 1)]),
    target=target,
    steps=8,
    limits=ConstrainedZonotope.from_box([(-20, 20), (-4, 4)]),
)
state = [6.0, 0.5]
answers = [s.contains(state) for s in found.sets]
print(answers)
for k in range(answers.index(True), 0, -1):
    (u,) = found.control(state, k)
    state = [state[0] + state[1] + 0.5 * u, state[1] + u]
    print(f"thrust {u:6.3f}, position {state[0]:6.3f}, speed {state[1]:6.3f}")
```

```text
[False, False, False, False, False, False, True, True, True]
thrust -0.888, position  6.056, speed -0.388
thrust -0.829, position  5.253, speed -1.217
thrust -0.665, position  3.703, speed -1.882
thrust  0.189, position  1.915, speed -1.693
thrust  0.735, position  0.590, speed -0.958
thrust  0.850, position  0.056, speed -0.108
```

`found.sets[k]` holds exactly the states from which `k` steps lead to the target. For this start six steps are enough. Fewer
steps are not only hard to find, they are impossible: `contains` answers `False` only with a proof, and `None` if it has
none.

A `ConstrainedZonotope` is a sum of line segments with linear conditions. Linear images, sums and intersections of
such sets are made by copying numbers, so they stay exact. Only the number of segments grows. `reduced` makes a simpler
set around a set, and `relation` tells what a set is worth:

```python
last = found.sets[5]
simpler = last.reduced(6, 4)
print(last.relation, len(last.generators), "segments")
print(simpler.relation, len(simpler.generators), "segments")
print(f"reach {last.support([1, 0]):.2f} and {simpler.support([1, 0]):.2f}")
```

```text
Relation.EXACT 17 segments
Relation.OUTER 6 segments
reach 12.90 and 15.30
```

An outer set can prove that something is not reached. It cannot prove that something is reached.

## 2. Where disturbances lead

With a feedback the spacecraft holds its position. Unknown pushes change the speed by up to 0.05 in every step.
How far from zero can they drive it, over any length of time?

```python
from uncertis.dynamics.reachability import smallest_invariant_set

# Thrust ``-0.2 x - 0.6 v``.
closed = [[0.9, 0.7], [-0.2, 0.4]]
pushes = ConstrainedZonotope((0.0, 0.0), ((0.025, 0.05),))
held = smallest_invariant_set(closed, pushes, tolerance=1e-4)
for name, d in (("position", [1, 0]), ("speed", [0, 1])):
    print(f"{name}: at most {held.region.support(d):.4f}")
print("not larger than needed by more than", f"{held.excess([1, 0]):.0e}")
```

```text
position: at most 0.2862
speed: at most 0.1395
not larger than needed by more than 2e-05
```

Once the state is in this set, it never leaves it. No sequence of pushes, however unlucky, leads further.

The other question is from where the limits are kept forever:

```python
from uncertis.dynamics.reachability import largest_invariant_region
from uncertis.numerics.sets import HalfSpaces

# Position below 5, speed below 2, thrust below 0.5.
region = largest_invariant_region(
    closed,
    box=[(-5, 5), (-2, 2)],
    limits=HalfSpaces(((-0.2, -0.6), (0.2, 0.6)), (0.5, 0.5)),
    disturbance=pushes,
)
print(len(region.region.levels), "inequalities")
for x, v in ([4.0, -1.0], [4.0, -1.9]):
    now = abs(0.2 * x + 0.6 * v) <= 0.5
    print(x, v, "limits kept now:", now, "and always:", region.inside.contains([x, v]))
```

```text
10 inequalities
4.0 -1.0 limits kept now: True and always: True
4.0 -1.9 limits kept now: True and always: False
```

The second start keeps all limits at first. It comes in too fast, and stopping it needs more thrust than there is.

## 3. The worst force

Forces that change with time are harder to guess than constant ones: the worst ones push in step with the system. For
a linear system they can be computed. Two satellites fly next to each other, and an acceleration of up to a millionth
of a metre per second squared is not known on either axis. How far do they drift apart in one revolution?

```python
import math

from uncertis.dynamics.reachability import worst_case_output

n = 1.1e-3  # The orbit turns by this angle per second.
turn = 2 * math.pi / n
orbit = [[0, 0, 1, 0], [0, 0, 0, 1], [3 * n**2, 0, 0, 2 * n], [0, 0, -2 * n, 0]]
push = [[0, 0], [0, 0], [1, 0], [0, 1]]
for name, goal in (("radially", [1, 0, 0, 0]), ("along the track", [0, 1, 0, 0])):
    worst = worst_case_output(orbit, push, goal, sizes=[1e-6, 1e-6], duration=turn)
    print(f"{name} at most {worst.largest[-1]:.1f} m")
signs = [worst.forces(turn * (1 - k / 8))[1] > 0 for k in range(9)]
print("push along the track:", "".join("+" if s else "-" for s in signs))
```

```text
radially at most 13.7 m
along the track at most 60.0 m
push along the track: -------++
```

The numbers are no estimates. `forces` returns the forces that reach them, here for the motion along the track: against the
direction of flight for most of the revolution, and forward at the end. With `duration=math.inf` the same call gives the
largest output of a stable system over all time, which is the number to compare with a limit in a design.

## 4. A nonlinear system for a finite time

A pendulum starts somewhere in a box of angles and speeds. Does it pass an angle of 0.85?

```python
from uncertis.dynamics.reachability import verify_safety
from uncertis.numerics import admath


def pendulum(t, x):
    return (x[1], -admath.sin(x[0]) - 0.2 * x[1])


for limit in (0.85, 0.75):
    answer = verify_safety(
        pendulum, [(0.5, 0.7), (0.2, 0.4)], [lambda x: x[0] - limit], duration=6
    )
    print(limit, answer.verdict.value)
print("from the start", [round(v, 3) for v in answer.witness])
```

```text
0.85 safe
0.75 unsafe
from the start [0.675, 0.35]
```

`safe` is a theorem about all starts in the box. `unsafe` comes with a start that is proved to get there. The third
answer, `undecided`, means that the largest number of parts was not enough.

If forces are unknown and change with time, `disturbed_tube` returns boxes around all possible solutions:

```python
from uncertis.dynamics.reachability import disturbed_tube

tube = disturbed_tube(pendulum, [(0.6, 0.6), (0.3, 0.3)], 3, forces=[0, 0.02])
low, high = tube.final[0].lo, tube.final[0].hi
print(f"angle after 3 s between {low:.2f} and {high:.2f}")
```

```text
angle after 3 s between -0.43 and -0.31
```

## 5. For all times

A chaser approaches a station with a feedback. The range `r` is in metres, the speed `v` in metres per second:

`r' = v`, `v' = -0.0004 r - 0.04 v + w`, with an unknown acceleration `|w| <= 0.0001`.

Contact with more than 0.1 m/s would do damage. A function that is not positive at the start, positive for such
contacts and never rises through zero proves that they do not happen:

```python
from fractions import Fraction as F

from uncertis.dynamics import find_barrier


def docking(z):
    r, v, w = z
    return (v, -F(4, 10000) * r - F(4, 100) * v + w)


barrier = find_barrier(
    docking,
    2,
    start=[lambda x: 100 - (x[0] - 100) ** 2 - 2500 * x[1] ** 2],
    unsafe=[lambda x: -x[0], lambda x: -x[1] - F(1, 10)],
    region=[
        lambda z: 150**2 - z[0] ** 2 - 2500 * z[1] ** 2,
        lambda z: F(1, 10**8) - z[2] ** 2,
    ],
    unknowns=1,
    contained=True,
)
print("proved in rational arithmetic:", barrier.verify())
print("for all times:", barrier.holds_for_all_times)
print("reachable in principle:", barrier([50.0, -0.6]) <= 0, barrier([5.0, -0.6]) <= 0)
```

```text
proved in rational arithmetic: True
for all times: True
reachable in principle: True False
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/soft-docking-dark.png"><img alt="Speed against range for a docking: solutions run from the start at 100 m to rest at zero, a line surrounds them, and the region of fast contacts lies beyond this line" src="../images/guides/soft-docking.png"></picture>

*Speed against range for 12 solutions with the largest unknown acceleration of either sign. The chaser flies at up to
0.82 m/s and arrives softly. No solution crosses the line, which meets the station at 100 mm/s.*

All sets are given by polynomials that are not negative inside. The start is 90 to 110 m away with at most 0.2 m/s. The first
polynomial of the region bounds the states, the second one the unknown acceleration. `contained=True` also proves
that no solution leaves the region. The numbers are fractions, because the proof is checked without rounding.

If no function is found, nothing is known. A higher `degree`, a smaller region or a smaller start can help.

For two or three states there is a way that needs no function: [regions of safety](regions-of-safety.md) finds all states from which limits can be kept, also with
inputs, and says which states are lost.

## 6. With noise

Noise without a bound reaches every state sooner or later. What can be proved is a bound of the probability in a given
time. A pointing error returns to zero with a time constant of one second and is pushed by noise:

```python
from uncertis.dynamics import bound_reach_probability
from uncertis.stats.processes import OrnsteinUhlenbeck, first_passage

bound = bound_reach_probability(
    lambda x: (-x[0],),
    lambda x: ((F(1, 2),),),
    1,
    start=[lambda x: F(1, 100) - x[0] ** 2],
    unsafe=[lambda x: x[0] - 1],
    region=[lambda x: (x[0] + 3) * (F(1001, 1000) - x[0])],
    duration=1,
    degree=6,
)
exact = first_passage(OrnsteinUhlenbeck(1.0, 0.0, 0.5), 1.0, 0.1, 1.0).probability
print(f"proved bound {bound.probability:.3f}, exact {exact:.4f}")
```

```text
proved bound 0.078, exact 0.0095
```

The bound is right and eight times too large. It is worth its price for systems without a formula, when a guarantee
matters more than the number itself. For the number see [stochastic dynamics](stochastic-dynamics.md).

## 7. Keep a limit with any controller

A controller that knows nothing about a limit can be corrected on the way to the system. `SafetyFilter` returns the
input that is closest to the wanted one and keeps `h(x) >= 0`. A cart is always told to drive towards a wall:

```python
from uncertis.dynamics.control import ControlAffineSystem, SafetyFilter

cart = ControlAffineSystem(
    2, inputs=(lambda x: (0.0, 1.0),), drift=lambda x: (x[1], 0.0 * x[0])
)
# The wall is at the position one; the thrust acts on the second derivative.
guard = SafetyFilter(cart, [lambda x: 1.0 - x[0]], rate=2.0, delay=2)
for state in ([0.0, 0.0], [0.5, 0.8], [0.9, 0.3]):
    found = guard(state, [1.0])
    print(state, f"allowed {found.value[0]:.2f}, covered: {found.covered}")
```

```text
[0.0, 0.0] allowed 1.00, covered: True
[0.5, 0.8] allowed -1.20, covered: True
[0.9, 0.3] allowed -0.80, covered: False
```

The first command passes, the second one is turned into braking. In the third state the cart is already too fast for the
rate of the filter, which `covered` reports: the filter brakes, but does not promise to stop in time. Unknown forces or
speeds are given by `uncertainty`, and the bounds of the input by `effort`.

## What each answer covers

| Tool | Time | Disturbance | Kind |
|---|---|---|---|
| `forward_sets`, `controllable_sets` | finite | any sequence in a set | exact, or outer after a reduction |
| `smallest_invariant_set`, `largest_invariant_region` | all | any sequence in a set | proved |
| `worst_case_output` | finite, or all for stable systems | any function within bounds | proved, and reached by a force |
| `verify_safety` | finite | none | proved, or a proved counterexample |
| `disturbed_tube` | finite | any function within bounds | proved, outer |
| `find_barrier` | all, with `contained=True` | any function within bounds | proved in rational arithmetic |
| `bound_reach_probability` | finite | white noise | proved bound of a probability |
| `SafetyFilter` | all | any function within bounds | a rule for the input; time steps are not covered |

All proofs are about the equations. If the model is wrong, the difference has to be part of the disturbance.

## Speed

In pure Python the support function of a set with 15 segments takes 0.5 ms. The examples of sections 1 to 3 take a few
milliseconds, a pendulum 0.1 to 1 s, the barrier 3 s and the bound with noise 1 s.

## Common pitfalls

- **Touching a limit.** A set that touches a limit exactly is not proved to keep it, because of rounding. Leave a small
  margin.
- **Simulated trajectories in place of a set.** They show that something can happen, never that it cannot.
- **A region that is left.** Without `contained=True` a barrier says nothing about the time after the region is left.
- **No barrier found.** This is no proof of danger. `verify_safety` can find a dangerous start.
- **A far limit.** The condition of a barrier has to hold in the whole region up to the limit, also where solutions run away. For an oscillator with a repelling
  limit cycle a limit at the distance 2 was proved with degree 6, and one at 3 was not. Ask for the near limit first; it implies the far one.
- **A filter with a long time step.** The condition holds for a continuous input. Between two steps the limit can be
  passed by a little; choose the limit with room.
