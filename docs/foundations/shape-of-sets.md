# How many separate regions?

A search for the most likely failure finds one region of the inputs and says nothing about others. A map on a grid can miss an island
or a passage between its points. A histogram shows as many peaks as its bins allow. In all three cases the question is not how
large something is but how many pieces it has. This guide shows how to

- prove how many separate regions of the inputs lead to an event, with bounds of the probability of each,
- prove that a set of allowed states is in one piece, or that there is a way between two obstacles,
- find the limit at which two regions join,
- find a cycle in measured states, and
- say with a confidence how many modes the law behind a sample has at least.

The tools are in `numerics.topology`, `uq.propagation` and `stats.descriptive`. The decision is recorded in
[ADR-0663](../adr/ADR-0663-shape-of-sets.md), the derivations in section 36 of the
[derivations](../research/groups-and-operators/derivations.md).

## 1. All regions of an event

A machine runs near the resonance of its foundation, and an absorber with a twentieth of its mass takes the energy out. The ratio of
speed and resonance scatters, and so does the damping of the absorber. The event is a motion of more than nine times the
static one. Write it without the division, so that a zero of the denominator does no harm:

```python
import math

from uncertis.stats.distributions import LogNormal, Normal
from uncertis.uq.propagation import certify_regions

MASS = 0.05
TUNED = 1.0 / (1.0 + MASS)


def margin(x):
    speed, damping = x
    s, c = speed**2, (2.0 * damping * speed) ** 2
    above = c + (s - TUNED**2) ** 2
    below = c * (s * (1.0 + MASS) - 1.0) ** 2
    below = below + (MASS * TUNED**2 * s - (s - 1.0) * (s - TUNED**2)) ** 2
    return 9.0**2 * below - above


laws = [Normal(1.0, 0.05), LogNormal(math.log(0.1), 0.4)]
found = certify_regions(margin, laws, outside=1e-6, gap=0.05)
print("regions:", len(found), " proved:", found.complete)
for region in found.regions:
    speed, damping = region.point
    print(f"speed {speed:.2f}, damping {damping:.2f}: "
          f"probability {region.lower:.4f} to {region.upper:.4f}")
low, high = found.probability
print(f"event: {low:.4f} to {high:.4f}")
```

```text
regions: 3  proved: True
speed 0.98, damping 0.21: probability 0.0135 to 0.0141
speed 1.08, damping 0.06: probability 0.0083 to 0.0087
speed 0.88, damping 0.05: probability 0.0004 to 0.0005
event: 0.0222 to 0.0234
```

There are three regions and no fourth one. The first is a surprise: with too much damping the absorber is locked to the machine, and
the old resonance is back. The other two are the resonances on both sides of the tuned one, with too little damping. A
sample of 200,000 machines gave 0.0228, inside of the bounds.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/three-regions-dark.png"><img alt="Speed ratio against absorber damping with three separate coloured regions: one at high damping, two narrow ones at low damping, and random machines around the middle" src="../images/guides/three-regions.png"></picture>

*The 3 regions as the cells that prove them, dark where a cell lies inside, light at the edge, with 300 machines at random. The
regions have probabilities of 1.4 %, 0.8 % and 0.04 %.*

What a search from the mean values does here is typical: it wanders between the regions and stops after 100 steps without
converging, near the first one. The points of the regions are proved to lie in them and are good starts. From them the search
converges for the first two. Its probabilities, 0.030 and 0.027, are two to three times too large, because the regions are
narrow wedges and not half planes.

How the proof works: the plane is divided into cells, and on each the smallest and largest value of the margin and of its slopes
are enclosed. If a slope keeps its sign on a cell, the part of the region in the cell can be pushed to one side without
tearing. There one variable is gone, and the same is repeated until a corner is left ([EQ-TOP-CELL-001]). So the region
in every cell is empty or in one piece, and the pieces are joined where they touch.

## 2. Is there a way between two obstacles?

The dose rate around two sources is known as a formula. Where it is below a limit, a vehicle may drive. Is this area in one piece, and can
the vehicle pass between the sources?

```python
from uncertis.numerics.topology import set_shape


def dose(x):
    first = 1.0 / (1.0 + ((x[0] + 1.0) ** 2 + x[1] ** 2) / 0.3)
    second = 0.8 / (1.0 + ((x[0] - 1.0) ** 2 + (x[1] - 0.3) ** 2) / 0.3)
    return first + second


area = [(-3.0, 3.0), (-2.5, 2.5)]
for limit in (0.5, 0.4):
    shape = set_shape(lambda x: dose(x) - limit, area)
    parts, holes = shape.numbers
    print(f"limit {limit}: parts {parts}, forbidden islands {holes}")
```

```text
limit 0.5: parts 1, forbidden islands 2
limit 0.4: parts 1, forbidden islands 1
```

With the limit 0.5 there are two islands and a way between them; with 0.4 they have grown together. In both cases every
allowed place can be reached. In space `numbers` has three entries, for parts, tunnels and cavities. The three numbers come from
three separate counts, and in the plane one of them is not needed and is compared with the others.

## 3. The limit at which two regions join

Raise a level and watch the set below it: parts appear and join, loops close and are filled. `function_persistence` lists for each
feature the two levels between which it exists. With `descending=True` it looks at large values, here at the two islands:

```python
from uncertis.numerics.topology import function_persistence

diagram = function_persistence(dose, area, 150, descending=True, last=0.3)
for part in diagram.lasting(0):
    print(f"appears at {part.birth:.2f}, ends at {part.death:.2f}")
print(f"proved error of all levels: {diagram.error:.3f}")
```

```text
appears at 1.05, ends at -inf
appears at 0.87, ends at 0.41
proved error of all levels: 0.065
```

The first island never ends, and the second one joins it at 0.41, up to the proved error of the grid. Features that last less than twice the error may come
from the grid and are left out. The same picture for a limit state shows how the number of separate failure
regions depends on the requirement.

## 4. A cycle in measured states

Does a system swing by itself, or are the motions only noise? A cycle is a loop in the plane of position and speed, and a loop does not
depend on units, on the shape of the motion or on a model. For points the level is a distance: two points are joined when
they are nearer than it.

```python
import random

from uncertis.numerics.topology import point_persistence


def measured(growth, rng, steps=4000, keep=60):
    x, v = 1.0, 0.0
    states = []
    for k in range(steps):
        a = growth * (1.0 - x * x) * v - x if growth > 0.0 else 2.0 * growth * v - x
        x, v = x + 0.02 * v, v + 0.02 * a + 0.03 * rng.gauss(0.0, 1.0)
        if k >= steps - 16 * keep and k % 16 == 0:
            states.append((x + rng.gauss(0.0, 0.05), v + rng.gauss(0.0, 0.05)))
    return states


for name, growth in (("swings by itself", 0.4), ("damped, pushed by noise", -0.2)):
    states = measured(growth, random.Random(3))
    loops = point_persistence(states).lasting(1, 0.0)
    print(name + ":", ", ".join(f"{f.birth:.2f} to {f.death:.2f}" for f in loops[:3]))
```

```text
swings by itself: 0.70 to 3.19, 0.29 to 0.33, 0.60 to 0.63
damped, pushed by noise: 0.13 to 0.20, 0.13 to 0.18, 0.11 to 0.16
```

The first system has one loop that exists over a long range of distances, the second only short ones. How long is long enough is a
question of statistics; resample the points, or compare with data of a system that is known not to swing.

## 5. Modes of a sample

A batch of springs has two peaks in its histogram. Did two processes make them? `count_modes` smooths nothing. With the given confidence the
true distribution function lies in a band around the empirical one, and the simplest curve in the band has the smallest
number of modes that is possible ([EQ-STAT-MODES-001]).

```python
from uncertis.stats.descriptive import count_modes

rng = random.Random(4)
for size in (100, 400, 1600):
    batch = [rng.gauss(rng.choice((-2.0, 2.0)), 1.0) for _ in range(size)]
    result = count_modes(batch, seed=1)
    print(f"{size:5d} springs: at least {result.at_least}, "
          f"p-value of one mode {result.p_value:.3f}")
```

```text
  100 springs: at least 1, p-value of one mode 0.001
  400 springs: at least 1, p-value of one mode 0.001
 1600 springs: at least 2, p-value of one mode 0.001
```

There are two answers because there are two questions. The band holds for every law and every number of values, and it needs more
than a thousand springs to show two modes here. If the question is only whether there is more than one, the
distance to the nearest law with one mode is compared with that of uniform samples, and a hundred springs are enough. In
200 samples each of five laws with one mode the test gave a second mode at most as often as its level allows.

## Common pitfalls

- **The number belongs to the box.** Regions that are separate in the box may meet outside of it. `certify_regions` reports the
  probability of the outside, and `at_border` says which regions reach the border.
- **Not decided is not zero.** Where the function touches zero with a zero slope, no finite number of cells decides. `complete` is
  then false, and the number is a proved lower bound.
- **Write the function so that intervals work.** Every use of a variable is enclosed separately, so `x * (1 - x)` is better than
  `x - x**2`, and expanded polynomials of a high degree need many cells.
- **A region says nothing about its importance.** Three regions are found also if one has the probability `1e-5`. Decide with the
  bounds.
- **At least two modes is a statement, at least one is none.** A small second group stays invisible until there are enough values.
- **Two groups are not two modes.** Two normal laws with the same width that are less than two deviations apart have one
  mode together.

## What it costs

| Question | Cells or points | Time |
|---|---|---|
| Three regions of section 1 | 2,000 cells | 0.4 s |
| One limit of section 2 | 150 to 270 cells | 0.05 s |
| A solid ring or a shell in space, all numbers | 1,100 and 4,000 cells | 0.1 s, 0.4 s |
| Bent and turned shells and hollow rings | 40,000 to 170,000 cells | 8 to 40 s |
| Two bumps in three, four and five variables | 75, 900 and 7,300 cells | 0.03 s, 0.4 s, 4 s |
| Loops of 100, 200 and 400 points | — | 0.3 s, 3 s, 37 s |

All times are for pure Python. More than about five variables that matter are out of reach; fix the unimportant ones first,
for example after a sensitivity analysis.

## Reference

- Equations: [EQ-TOP-CELL-001] to [EQ-TOP-PERS-003], [EQ-CERT-REGION-001], [EQ-STAT-MODES-001], [EQ-STAT-MODES-002] in the
  [equation registry](../equation-registry.md).
- Sources: [REF-EDELSBRUNNER-LETSCHER-ZOMORODIAN-2002] and [REF-ZOMORODIAN-CARLSSON-2005] for the features of all levels,
  [REF-COHEN-STEINER-ETAL-2007] for their stability, [REF-FASY-ETAL-2014] for confidence bands, [REF-HARTIGAN-HARTIGAN-1985],
  [REF-DONOHO-1988] and [REF-DAVIES-KOVAC-2004] for modes, [REF-DELANOUE-JAULIN-COTTENCEAU-2006] for the nearest method that proves the
  number of parts. The last four were recorded from memory and are marked as unchecked.
- Related guides: [uncertainty propagation](uncertainty-propagation.md) for certified probabilities,
  [adaptive reliability](adaptive-reliability.md) for searches of design points, [safe sets](safe-sets.md).
