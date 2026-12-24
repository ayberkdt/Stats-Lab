# Stochastic Dynamics

Noise does more than blur a trajectory. It lets a system leave a stable state after
a long time, it can destroy stability, and it can create it. This guide covers
`uncertis.dynamics.stochastic`: paths of systems with several noises, densities and
rare events on a grid, stability under noise, and nonlinear diffusion.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-SDE-VEC-001] to [EQ-SDE-JKO-001] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0625](../adr/ADR-0625-stochastic-dynamics-from-one-description.md).

## Which function answers which question

| Question | Function |
| --- | --- |
| What do typical paths look like? | `simulate_paths(..., scheme="milstein")` |
| What is the mean of a quantity at a later time? | `simulate_paths(..., scheme="weak2")`, for up to two states `DiffusionGrid.expectation` |
| How does the density change, where does it end? | `DiffusionGrid.evolve`, `.stationary` |
| How long until the system leaves a region? | `DiffusionGrid.mean_exit_time` |
| Which of two states will be reached first? | `DiffusionGrid.committor` |
| The same questions for three states and more | `TensorDiffusionGrid`, best with NumPy |
| Is a linear system with a noisy parameter stable? | `mean_square_rate`, `almost_sure_rate` |
| How does a gas or a crowd spread? | `descend_free_energy` |

## 1. A system with two noises

A mass on a spring is pushed at random, and the stiffness fluctuates. The state is
`(x, v)`. The noise matrix has one row per state and one column per noise.

```python
from uncertis.dynamics.stochastic import DiffusionProcess, simulate_paths

process = DiffusionProcess(
    lambda t, x: [x[1], -x[0] - 0.4 * x[1]],
    lambda t, x: [[0.0, 0.0], [0.3, 0.2 * x[0]]],
    dimension=2,
)
paths = simulate_paths(process, [1.0, 0.0], 2.0, steps=20, paths=20_000,
                       scheme="weak2", seed=1)
print(paths.states.shape)
print(paths.mean()[-1].round(2))
```

```text
(21, 20000, 2)
[-0.13 -0.63]
```

`"weak2"` has the order two for mean values, so that twenty steps are enough here.
The derivatives of the noise that it needs come from the recorded functions.

If the noise depends on the state, the calculus matters. A noise that is the limit of
a physical one with a short memory belongs to the calculus of Stratonovich:

```python
no_drift = lambda t, x: [0.0]
random_rate = lambda t, x: [[0.5 * x[0]]]
ito = DiffusionProcess(no_drift, random_rate, 1)
stratonovich = DiffusionProcess(no_drift, random_rate, 1, calculus="stratonovich")
print(ito.drift(0.0, [2.0]), stratonovich.drift(0.0, [2.0]))
```

```text
[0.0] [0.25]
```

Both are printed as the drift in the calculus of Ito. The mean of the first process
stays constant, that of the second one grows.

## 2. An event that no simulation would see

A bistable device rests at `x = -1`. The barrier to the other state at `x = 1` is
twenty times higher than the noise. How long does the device hold its state?

```python
import math
from uncertis.dynamics.stochastic import DiffusionGrid

noise = 0.05
device = DiffusionProcess(
    lambda t, x: [-4 * x[0] * (x[0] ** 2 - 1)],
    lambda t, x: [[math.sqrt(2 * noise)]],
    dimension=1,
)
grid = DiffusionGrid(device, [(-2.0, 2.0, 400)])
times = grid.mean_exit_time(lambda x: x[0] > 1)
rest = min(range(400), key=lambda i: abs(grid.centers[i][0] + 1))
print(f"{times[rest]:.3e}")

kramers = 2 * math.pi / math.sqrt(8 * 4) * math.exp(1 / noise)
print(f"{kramers:.3e}")
```

```text
5.493e+08
5.389e+08
```

The second number is the classical formula of Kramers for weak noise. A simulation of
one such event would take about `1e11` steps. The grid needs one linear system.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/stochastic-escape-times-dark.png"><img alt="Mean escape time of a bistable device against the height of the barrier over the noise, from a linear system, a formula and simulations" src="../images/guides/stochastic-escape-times.png"></picture>

*Mean time until the device leaves its state. Every point of the line is one linear
system; the last one is 5.5e8. Simulations of 400 paths agree where they are possible. The
formula of Kramers is 20 per cent too small when the barrier is twice as high as the noise,
and 2 per cent when it is twenty times as high.*

The committor tells how likely the other state is before a return, from every point:

```python
chance = grid.committor(lambda x: x[0] < -1, lambda x: x[0] > 1)
for x in (-0.2, 0.0, 0.2):
    cell = min(range(400), key=lambda i: abs(grid.centers[i][0] - x))
    print(x, round(chance[cell], 2))
```

```text
-0.2 0.04
0.0 0.48
0.2 0.96
```

## 3. A noisy parameter and two notions of stability

The stiffness of a lightly damped oscillator fluctuates. Does the oscillation die
out?

```python
from uncertis.dynamics.stochastic import almost_sure_rate, mean_square_rate

system = [[0.0, 1.0], [-1.0, -0.1]]
for size in (0.3, 0.5, 0.8):
    stiffness = [[0.0, 0.0], [size, 0.0]]
    print(size, round(almost_sure_rate(system, [stiffness]), 4),
          round(mean_square_rate(system, [stiffness]), 4))
```

```text
0.3 -0.0387 -0.0549
0.5 -0.0191 0.0248
0.8 0.025 0.2131
```

With the noise `0.5` almost every path decays, but the mean square grows, because a
few paths become very large. A fatigue analysis that uses the mean square must not
rely on the first number. The functions are exact up to the grid of the angle; no
paths are simulated.

## 4. A density in two states

The equation of Fokker and Planck is solved in time with positive densities and a
constant total. The flow below turns around the origin while it contracts.

```python
flow = DiffusionProcess(
    lambda t, x: [-x[0] - 2 * x[1], 2 * x[0] - x[1]],
    lambda t, x: [[1.0, 0.0], [0.0, 1.0]],
    dimension=2,
)
plane = DiffusionGrid(flow, [(-4.0, 4.0, 32), (-4.0, 4.0, 32)])
start = lambda x: math.exp(-((x[0] - 2) ** 2 + x[1] ** 2) / 0.4)
density = plane.evolve(start, math.pi / 4, steps=40)
total = sum(density) * plane.volume
mean = [sum(p * x[k] for p, x in zip(density, plane.centers)) * plane.volume
        for k in (0, 1)]
print(round(total, 12), min(density) >= 0)
print([round(m, 2) for m in mean], round(2 * math.exp(-math.pi / 4), 2))
```

```text
1.0 True
[0.05, 0.9] 0.91
```

After a quarter turn the mean lies on the second axis, as it must. The small
difference to the exact distance is the error of the grid and of the implicit steps;
`second_order=True` removes most of the latter.

Four states with 32 cells each would need a million cells. `TensorDiffusionGrid` answers the
same questions and keeps the matrix and the densities as tensor trains; see
[Computing with tensor trains](tensor-computing.md). Select NumPy for it. In its largest test, a
linear process with four states and 64 cells for each, mean and covariance after half a unit
of time were right within 0.7 per cent. Its densities can have small negative values, no larger
than the reported error.

## 5. A gas in a porous medium

The faster diffusion where the density is high makes a front that moves with a finite
speed. A linear equation cannot show this.

```python
from uncertis.dynamics.stochastic import descend_free_energy

start = [(i + 0.5) / 60 - 0.5 for i in range(60)]
gas = descend_free_energy(start, 8.0, steps=80, diffusion=1.0, exponent=2.0)
for k in (0, 10, 80):
    print(round(gas.times[k], 1), round(gas.positions[k][-1], 2),
          round(gas.energies[k], 3))
```

```text
0.0 0.49 0.983
1.0 1.81 0.294
8.0 3.68 0.145
```

The front follows the third root of the time at last. The energy falls in every step;
this holds for any size of the step.

## Common pitfalls

- **Order one for paths needs commuting noises.** `"milstein"` and `"heun"` test this
  and refuse other processes. `"weak2"` has no such restriction, but its paths are
  not approximations of single paths.
- **Reflecting edges are part of the model.** Check that the density at the edge is
  negligible, or that a wall is what you mean.
- **A set must contain centers of cells.** For the exit from the whole grid take
  `edges="absorbing"`; the edge is then placed exactly.
- **Almost sure decay is not safety.** Moments can grow at the same time.
- **Coupled noises** on a grid are refused. Rotate the coordinates first.
