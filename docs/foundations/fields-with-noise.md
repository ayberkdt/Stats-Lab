# Fields with Noise in Space and Time

The temperature of a boom in orbit changes from place to place and from second to second, because the heat that it
receives fluctuates. This guide shows how to

- tell noise in time from random numbers that do not change with time,
- compute variances and covariances of a field, with a bound of what a finite calculation misses,
- see when a field with noise has no values at all, and
- learn from sensors, and add reactions that are not linear.

The tools are in `dynamics.stochastic`. The decision is recorded in [ADR-0660](../adr/ADR-0660-fields-with-noise.md), the derivations
in section 33 of the [derivations](../research/groups-and-operators/derivations.md).

## 1. Two kinds of randomness

A boom of two metres has a fixed temperature at both ends. The deviation `u(x, t)` from the mean temperature obeys a
diffusion equation. Consider two unknown heat inputs:

- A **random force** `F(x)` is not known, but it does not change. Every outcome is an ordinary problem with a smooth
  solution, and all the uncertainty is in a set of random numbers. The same holds for a conductivity that is not known.
- **Noise** `dW(x, t)` acts anew at every moment. No outcome is a solution in the usual sense, and every path is rough.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/rough-and-smooth-dark.png"><img alt="Temperature along a boom: with noise in time the outcomes are jagged, with a random force that stays constant they are smooth arcs of the same size" src="../images/guides/rough-and-smooth.png"></picture>

*Temperature along the boom, 3 outcomes for each kind of randomness, with the same variance in the middle. Two places that
are 2 cm apart differ by 20 percent of the standard deviation with noise, and by 2 percent with a constant force.*

The two answers also depend on the equation in different ways:

```python
import math

from uncertis.dynamics.stochastic import FieldNoise, StochasticField


def mean_squares(conductivity):
    boom = StochasticField((2.0,), conductivity, FieldNoise(0.3))
    noise = boom.mean_square(modes=400).value
    waves = [math.pi * k / 2.0 for k in range(1, 400)]
    force = math.fsum((0.3 / (conductivity * w**2)) ** 2 for w in waves)
    return noise, force


slow, fast = mean_squares(0.7), mean_squares(1.4)
print(f"noise: the variance falls by a factor of {slow[0] / fast[0]:.2f}")
print(f"force: the variance falls by a factor of {slow[1] / fast[1]:.2f}")
```

```text
noise: the variance falls by a factor of 2.00
force: the variance falls by a factor of 4.00
```

Twice the conductivity halves the effect of noise, but leaves only a quarter of the effect of a constant force. Whoever
takes one for the other is wrong by the wrong factor.

| | Random numbers that stay constant | Noise in time |
|---|---|---|
| Example | conductivity of a batch, a heater that is set wrongly | clouds, turbulence, switching of devices |
| One outcome | smooth solution of an ordinary equation | rough in space and time |
| Variance of one wave | `q/a^2` | `q/(2 a)` |
| Tools | `numerics.pde.solve_box_problem`, `numerics.tensor`, `uq.propagation` | `StochasticField`, `simulate_reaction` |

## 2. Variances with a bound

In waves that fit the boom the equation falls apart into independent processes with known laws. Only their number is
finite in a calculation, and the rest has a bound:

```python
boom = StochasticField((2.0,), conductivity=0.7, noise=FieldNoise(0.3))
for modes in (16, 256):
    found = boom.covariance((1.0,), (1.0,), modes=modes)
    print(f"{modes} waves: {found.value:.5f}, at most {found.neglected:.5f} missing")
print(f"exact: {0.3**2 / (2 * 0.7) * 2.0 / 4:.5f}")
later = boom.covariance((1.0,), (0.5,), lag=0.2)
print(f"covariance with another place 0.2 later: {later.value:.5f}")
```

```text
16 waves: 0.03133, at most 0.00163 missing
256 waves: 0.03209, at most 0.00010 missing
exact: 0.03214
covariance with another place 0.2 later: 0.01295
```

## 3. Fields without values

The same noise on a plate gives something else:

```python
plate = StochasticField((1.0, 1.0), 1.0, FieldNoise(1.0))
try:
    plate.covariance((0.5, 0.5), (0.5, 0.5))
except ValueError as error:
    print(error)
smoother = StochasticField((1.0, 1.0), 1.0, FieldNoise(1.0, length=0.1, smoothness=0.5))
print("exponents in space and time:", smoother.regularity)
```

```text
the variance at a point is infinite; the smoothness of the noise must be above 0
exponents in space and time: (0.5, 0.25)
```

With noise that is independent at all places the variance at a point of the plate is infinite. A simulation on a grid gives
finite numbers, but they grow without limit when the grid is refined. Real noise is correlated over some length; give it
as `length`, with a `smoothness` above zero for a plate and above one half for a solid.

## 4. Learn from sensors

Three sensors read the temperature every 0.05 hours. How well do they show the conductivity? The likelihood
follows all waves at once and needs no small time steps:

```python
import numpy as np

truth = StochasticField((2.0,), 0.7, FieldNoise(0.3, length=0.2, smoothness=1.0))
times = [0.05 * k for k in range(200)]
sensors = [(0.4,), (1.0,), (1.5,)]
path = truth.simulate([10 + t for t in times], modes=64, seed=4).at(sensors)[0]
errors = np.random.default_rng(1).normal(size=path.shape)
readings = (path + 0.01 * errors).tolist()
found = {}
for conductivity in (0.35, 0.5, 0.7, 1.0, 1.4):
    model = StochasticField((2.0,), conductivity, truth.noise)
    found[conductivity] = model.log_likelihood(sensors, times, readings, 0.01)
best = max(found, key=lambda c: found[c].value)
for conductivity, result in found.items():
    print(f"{conductivity}: {result.value - found[best].value:.0f}")
scores = found[best].scores
print("mean square of the scores:", round(sum(v * v for v in scores) / len(scores), 1))
print(f"share of omitted waves: {found[best].unresolved:.2f}")
```

```text
0.35: -18
0.5: -7
0.7: 0
1.0: -6
1.4: -37
mean square of the scores: 1.0
share of omitted waves: 0.01
```

The scores are the forecast errors in units of their standard deviation. If their mean square is far from one, the model is
wrong, even if one conductivity is better than the others.

## 5. Reactions

A hot boom radiates with the fourth power of its temperature. It loses more heat when it is too warm than it keeps when it
is too cold, so fluctuations lower the mean temperature. `simulate_reaction` integrates the linear part exactly and computes
every path a second time with half of the steps:

```python
from uncertis.dynamics.stochastic import simulate_reaction
from uncertis.uq.monte_carlo import multilevel_monte_carlo

hot = StochasticField((2.0,), 0.05, FieldNoise(2.0, length=0.2, smoothness=1.0))


def radiation(u):
    return 2.0 * (1.0 - (1.0 + 0.1 * u) ** 4)


for steps in (8, 16, 32):
    pair = simulate_reaction(hot, radiation, 1.0, steps=steps, paths=500, seed=1)
    print(steps, f"error of the time step about {pair.step_error:.3f}")


def middle(level, count, stream):
    pair = simulate_reaction(
        hot, radiation, 1.0, steps=4 * 2**level, paths=count, seed=stream
    )
    fine, coarse = pair.at([(1.0,)])
    return fine[:, 0], coarse[:, 0]


mean = multilevel_monte_carlo(middle, (40000, 4000, 1000), seed=7)
print(f"mean temperature in the middle {mean.estimate:.2f}")
print("below zero by more than 5 standard errors:", mean.estimate < -5 * mean.standard_error)
```

```text
8 error of the time step about 0.148
16 error of the time step about 0.070
32 error of the time step about 0.033
mean temperature in the middle -0.15
below zero by more than 5 standard errors: True
```

The error halves with the time step, although the paths themselves are rough. The pairs of paths are what a multilevel
Monte Carlo method needs: most paths use long steps, and a few correct them.

If the strength of the noise depends on the temperature, pass `intensity`. The error then falls much more slowly, for white
noise with the fourth root of the step.

## Speed

Covariances with 256 waves take half a millisecond in pure Python, a likelihood with 600 readings and 32 waves 0.1 s. Paths
need NumPy: 500 paths with 32 steps take 0.1 s.

## Common pitfalls

- **Noise with the wrong time.** A random number drawn once per time step without the factor `1/sqrt(step)` is no noise: its
  effect vanishes when the step gets smaller.
- **White noise on a plate.** The numbers of a simulation depend on the grid. Ask `is_function` first.
- **An insulated body without losses.** Its mean temperature wanders without limit, so there is no law after a long time.
  Give a time, or a `decay`.
- **Too few waves for the sensors.** `unresolved` compares the omitted waves with the errors of the sensors. If it is
  not small, use more `modes`.
- **Data with a finer step than the model.** Readings in quick succession see waves that the calculation omits. The
  likelihood treats them as independent errors, which they are not.
