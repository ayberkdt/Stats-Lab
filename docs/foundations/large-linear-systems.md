# Large linear systems

A heated plate, a building with many rooms or an electric network gives a linear system with thousands
of states, but only a few inputs and outputs. This guide shows how to

- replace such a system by one with a few states, with a bound of the error at every frequency,
- follow noise through it, and
- compute the best feedback for all states at once.

The functions are in `dynamics.reduction` and `numerics.matrix_equations`. The decisions are recorded in
[ADR-0650](../adr/ADR-0650-covariances-of-low-rank.md), [ADR-0651](../adr/ADR-0651-feedback-for-many-states.md)
and [ADR-0652](../adr/ADR-0652-few-states-with-a-bound.md), the derivations in sections 20 to 22 of the
[derivations](../research/groups-and-operators/derivations.md).

## 1. A plate with four states

A square plate of steel, 1 m wide, has its edges at the temperature of the room. A heater warms one corner,
and a sensor shows the mean temperature of a patch in the opposite corner. On a grid of 30 by 30 points the
plate has 900 temperatures. Times are in hours.

```python
from uncertis.dynamics.reduction import LinearSystem, balanced_truncation
from uncertis.numerics.linalg import sparse_poisson_2d

m = 30  # points per side
h = 1 / (m + 1)
# Heat spreads in steel with 0.0432 square metres per hour.
plate = sparse_poisson_2d(m).scale(-0.0432 / h**2)


def patch(left, right):
    inside = [float(left <= (i + 1) * h <= right) for i in range(m)]
    return [a * b for a in inside for b in inside]


heater, spot = patch(0.1, 0.3), patch(0.6, 0.9)
sensor = [v / sum(spot) for v in spot]
system = LinearSystem(plate, [[v] for v in heater], [sensor])

reduced = balanced_truncation(system, tolerance=1e-4)
print(reduced.order, "states, error below", f"{reduced.error:.1e}", "at every frequency")
for w in (0, 1, 10):
    full = system.transfer(1j * w)[0][0]
    small = reduced.model.transfer(1j * w)[0][0]
    print(f"w = {w:2d}: response {abs(full):.5f}, error {abs(full - small):.1e}")
```

```text
4 states, error below 7.9e-06 at every frequency
w =  0: response 0.00969, error 7.2e-06
w =  1: response 0.00535, error 7.2e-06
w = 10: response 0.00002, error 6.0e-06
```

The response is the amplitude of the sensor in kelvin if the heater adds 1 kelvin per hour with the
frequency `w`. `reduced.model` is an ordinary system with small matrices, `reduced.lift` gives all 900 temperatures
back.

The states of the small model are not temperatures of single points. They are mixtures that the heater
reaches easily and the sensor sees well. The numbers `reduced.singular_values` measure both at once, and the error
is at most twice the sum of the ones that were left out.

The bound holds for every frequency, not only for the ones that were tried. It has two parts. The first step
moves the system into a space of about thirty functions; the energy that is lost there is bounded without
solving the large system again. The second step is balanced truncation of a small system, for which the
bound is a theorem.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/few-balanced-states-dark.png"><img alt="Error of small models of a plate against their number of states: for balanced states bound and error fall together, for sine waves the bound falls slowly and lies far above the error" src="../images/guides/few-balanced-states.png"></picture>

*Error of small models of the plate with 900 temperatures. With 5 balanced states it is below 4e-7 at every
frequency. A space of 56 functions, 54 of them sine waves, only has a bound of 4e-4. Its error at the
frequencies that were tried is far smaller, but nothing in the computation shows it.*

## 2. Your own functions

`project` takes any functions, such as patterns from measurements or from a simulation, and returns the same
kind of bound:

```python
import math

from uncertis.dynamics.reduction import project


def wave(k, n):
    x = [math.sin(math.pi * k * (i + 1) * h) for i in range(m)]
    y = [math.sin(math.pi * n * (j + 1) * h) for j in range(m)]
    return [a * b for a in x for b in y]


for count in (2, 5, 8):
    waves = [wave(k, n) for k in range(1, count + 1) for n in range(1, count + 1)]
    found = project(system, waves)
    print(found.model.size, "states, error below", f"{found.gain_error:.1e}")
```

```text
6 states, error below 3.1e-02
27 states, error below 2.2e-03
66 states, error below 3.2e-04
```

The bound is the product of two numbers. One tells how well the functions follow the plate behind the
heater, the other how well they follow the sensor backwards. Sine waves do both badly near the sharp edges
of the patches, and the bound shows it. The factors of both Gramians do both well; `balanced_truncation` uses them.

## 3. Noise

If the heat supply fluctuates, the sensor fluctuates too. For white noise of unit intensity:

```python
low, high = system.noise_deviation()[0]
print(f"{low:.9f} to {high:.9f} for 900 states")
print(f"{reduced.model.noise_deviation()[0][0]:.9f} for {reduced.order} states")
print(f"standard deviation of the difference: at most {reduced.noise_error[0]:.1e}")
```

```text
0.005048363 to 0.005048365 for 900 states
0.005048336 for 4 states
standard deviation of the difference: at most 1.7e-05
```

The last number belongs to the difference of the two signals, not of the two deviations. It also limits the
difference at every time for any input with `integral u^2 dt <= 1`.

## 4. Feedback for all temperatures

Let the heater sit under the sensor now. Which heating brings a warm plate back with the least cost
`integral (10 y)^2 + u^2 dt`? The answer is `u = -K' x` with one number per temperature:

```python
from uncertis.numerics.matrix_equations import low_rank_lyapunov, low_rank_riccati

best = low_rank_riccati(plate, [[v] for v in spot], [[10 * v for v in sensor]])
free = low_rank_lyapunov(plate, [[10 * v] for v in sensor])
warm = [1.0] * 900
print("without control %.6f to %.6f" % free.quadratic(warm))
print("best feedback   %.6f to %.6f" % best.quadratic(warm))
print(best.rank, "columns instead of 900")
```

```text
without control 47.599414 to 47.599414
best feedback   14.512014 to 14.512015
21 columns instead of 900
```

Both solutions are matrices with 810,000 entries. Only a factor with a few columns is computed. The factor is
always below the solution, so the first number is a lower bound for every feedback, and the second one is an
upper bound for the cost of the feedback `best.gain`.

`decay_rate` gives the rate at which the energy of the plate falls without control, with a proof by one
factorization. The bounds use it. If the energy can grow, there is no upper bound, and `quadratic` refuses.

## 5. Small equations

`solve_sylvester` and `solve_stein` solve `A X + X B = C` and `X - A X B = C` for full matrices. The separation tells how
much a change of the right-hand side can do:

```python
from uncertis.numerics.matrix_equations import solve_sylvester

found = solve_sylvester([[1, 2], [0, 3]], [[-0.9, 0], [0, 4]], [[1, 0], [0, 1]])
print([[round(v, 4) for v in row] for row in found.solution])
print(f"separation {found.separation:.3f}")
```

```text
[[10.0, -0.0571], [0.0, 0.1429]]
separation 0.072
```

`1` and `-(-0.9)` are close, so an error of 0.01 in `C` can change `X` by 0.14.

## 6. What the bound does not say

Three errors are different things, and only the first one is bounded here:

| Error | Known from |
|---|---|
| small model against large model | `reduced.error`, `reduced.noise_error` |
| large model against the equation of heat | the grid: compare two grids, or see [guaranteed errors for equations](approximation-and-pde.md) |
| equation of heat against the plate | measurements |

## Speed

In pure Python a plate with 10,000 temperatures takes about half a minute for the reduction and a quarter of
a minute for one covariance or one feedback. With transport of heat by a moving fluid the matrix is no longer
symmetric, and the work takes two to three times as long. The numbers are in the
[verification report](../research/groups-and-operators/verification.md).

## Common pitfalls

- **A variance from the factor alone.** `diagonal()` and `image()` use the factor, which is below the solution.
  `quadratic` gives both bounds.
- **Stable is not enough.** The bounds need an energy that falls from every start. A stable system can let it
  grow for a while. `ReducedModel.proved` is false then, and `error` is an estimate.
- **Many inputs.** The rank grows with the number of inputs or outputs, whichever is computed. With hundreds
  of them a full solver is better.
- **Units.** Singular values depend on the units of inputs and outputs. A sensor in millikelvin counts a
  thousand times as much as one in kelvin.
