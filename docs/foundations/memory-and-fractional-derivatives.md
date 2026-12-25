# Materials and flows that remember

A steel spring answers to the present stretch, a damper to the present velocity. Rubber answers to all stretches of the past, and it forgets
them slowly: the influence of an event falls like a power of the time and not like an exponential. The same happens when heat enters a
thick wall, when an ion moves through a battery, and in slow diffusion. A derivative whose order is not a whole number describes this
with one number. This guide shows how to

- take such derivatives, of functions and of noisy samples,
- see which starting values each definition needs,
- solve equations with memory, and
- replace the memory by a few ordinary states with a bound of the error, so that everything for linear systems applies.

The functions are in `numerics.fractional` and `dynamics.reduction`. The decision is recorded in
[ADR-0668](../adr/ADR-0668-memory-and-fractional-derivatives.md), the derivations in sections 41 to 43 of the
[derivations](../research/groups-and-operators/derivations.md).

## 1. Between a value and its rate

The integral of order `a` weighs the past with `(t - s)^(a - 1)/Gamma(a)`. For `a = 1` it is the ordinary integral. The derivative of order `a`
is the integral of order `1 - a` of the ordinary derivative ([EQ-FRAC-DEF-001]). For `t^2` at `t = 1` it moves from the value one to the rate two:

```python
import math

from uncertis.numerics.fractional import fractional_derivative, fractional_integral

for order in (0.01, 0.3, 0.5, 0.7, 0.99):
    found = fractional_derivative(lambda t: t * t, order, 1.0)
    print(f"order {order:4.2f}: {found:.4f}")

half = fractional_integral(lambda t: fractional_derivative(math.sin, 0.5, t) if t else 0.0,
                           0.5, 2.0, nodes=200)
print(f"half an integral of half a derivative of sin at 2: {half:.4f}, sin(2) = {math.sin(2.0):.4f}")
```

```text
order 0.01: 1.0093
order 0.30: 1.2948
order 0.50: 1.5045
order 0.70: 1.7142
order 0.99: 1.9915
half an integral of half a derivative of sin at 2: 0.9093, sin(2) = 0.9093
```

A force `c D^a x` with `a` around 0.1 to 0.6 fits rubber and polymers over many decades of frequency, where a spring and a damper fit only one
decade. Its size grows like `w^a` with the frequency, and its phase is the same at all frequencies.

## 2. Two definitions and what they ask at the start

There are two derivatives of the order `a < 1`, and the difference is the start of the memory:

| | Caputo | Riemann and Liouville |
|---|---|---|
| recipe | first the rate, then the integral of order `1 - a` | first the integral, then the rate |
| derivative of a constant | zero | `f(0) t^(-a)/Gamma(1 - a)`, infinite at the start |
| `D^a x = -x` needs at the start | the value `x(0)` | the limit of the integral of order `1 - a` of `x` |
| its solution at the start | finite, `x(0)` | infinite, like `t^(a - 1)`, unless that limit is zero |
| meaning | the body was at rest at `x(0)` forever | the body jumps from zero to `x(0)` |

Both agree if the function starts at zero. The sum of Grunwald and Letnikov, which many programs apply to samples, has the second one as its limit;
samples that do not start at zero then have a false peak at the start.

```python
for time in (0.01, 1.0, 100.0):
    first, second = (fractional_derivative(lambda t: 3.0, 0.3, time, kind=kind)
                     for kind in ("caputo", "riemann-liouville"))
    print(f"constant 3 at t = {time:6.2f}: {first:.2f} and {second:.2f}")
```

```text
constant 3 at t =   0.01: 0.00 and 9.20
constant 3 at t =   1.00: 0.00 and 2.31
constant 3 at t = 100.00: 0.00 and 0.58
```

An instrument shows values and not limits of fractional integrals, so equations in this library use the derivative of Caputo ([EQ-FRAC-DEF-002]).

`sampled_derivative` works on a record of measurements. It also says how much noise it makes from the noise of the samples, because a small step is
not a good step:

```python
from uncertis.numerics.fractional import sampled_derivative

exact = fractional_derivative(math.sin, 0.5, 2.0)
for step in (0.2, 0.02, 0.002):
    samples = [math.sin(k * step) for k in range(round(2.0 / step) + 1)]
    found = sampled_derivative(samples, step, 0.5)
    print(f"step {step:5.3f}: error {abs(found.values[-1] - exact):.4f}, "
          f"noise of 0.01 becomes {0.01 * found.gains[-1]:.3f}")
```

```text
step 0.200: error 0.0445, noise of 0.01 becomes 0.026
step 0.020: error 0.0045, noise of 0.01 becomes 0.080
step 0.002: error 0.0005, noise of 0.01 becomes 0.252
```

## 3. Equations with memory

`solve_fractional` takes systems in which every component has its own order. The solution of `D^a x = -x` is the function of Mittag-Leffler
([EQ-FRAC-ML-001]). It falls faster than an exponential at first and much more slowly later:

```python
from uncertis.numerics.fractional import mittag_leffler, solve_fractional

creep = solve_fractional(lambda t, x: [-x[0]], 0.5, [1.0], 100.0)
print("   time   order 1/2   Mittag-Leffler   exponential")
for time in (0.01, 1.0, 10.0, 100.0):
    print(f"{time:7.2f} {creep(time)[0]:11.6f} {mittag_leffler(-time**0.5, 0.5):16.6f} {math.exp(-time):13.6f}")
print(f"{creep.pieces} pieces, estimated error below 1e-9: {creep.error < 1e-9}")
```

```text
   time   order 1/2   Mittag-Leffler   exponential
   0.01    0.896457         0.896457      0.990050
   1.00    0.427584         0.427584      0.367879
  10.00    0.170578         0.170578      0.000045
 100.00    0.056141         0.056141      0.000000
4 pieces, estimated error below 1e-9: True
```

Solutions have no Taylor series at the start, only powers such as `t^0.5`. Ordinary solvers lose their order there. This one uses polynomials in a root of the
time on the first piece ([EQ-FRAC-IVP-002]).

Terms with a derivative in the middle of an equation become components. For `x'' + c D^a x + k x = u` take `v = x'` and `w = D^a x`; then `D^(1 - a) w = v` with
`w(0) = 0`. A mass on rubber, let go at one:

```python
c, k, order = 0.6, 4.0, 0.3
swing = solve_fractional(
    lambda t, y: [y[1], -c * y[2] - k * y[0], y[1]],
    [1.0, 1.0, 1.0 - order],
    [1.0, 0.0, 0.0],
    20.0,
)
print("position at t = 5, 10, 20:", " ".join(f"{swing(t)[0]:.6f}" for t in (5.0, 10.0, 20.0)))
```

```text
position at t = 5, 10, 20: -0.075808 -0.297247 0.165889
```

If a load is switched, name the time with `switches`. The solution then has powers of the time since the switch, and a polynomial across it would
be wrong. Without the name the call refuses.

## 4. Memory as ordinary states

A power of the time is a mixture of exponentials with all rates. An even sum over the logarithm of the rate replaces the integral, and its error is known in closed
form ([EQ-REDUCE-MEM-001]). A few dozens of states are enough:

```python
from uncertis.dynamics.reduction import memory_states

print("accuracy  states for 5 decades  bound of the relative error")
for accuracy in (1e-2, 1e-4, 1e-6):
    memory = memory_states(0.7, (1.0, 1e5), accuracy)
    print(f"{accuracy:8.0e} {len(memory.rates):21d} {memory.error:28.1e}")
```

```text
accuracy  states for 5 decades  bound of the relative error
   1e-02                    12                      7.9e-03
   1e-04                    20                      8.2e-05
   1e-06                    30                      8.4e-07
```

Take an instrument on rubber mounts with a resonance near 20 Hz. The mounts have the force `k x + c D^0.3 x`. The signal that is remembered is the velocity,
and the memory has the order `1 - 0.3`:

```python
from uncertis.dynamics.reduction import LinearSystem, balanced_truncation, with_memory

turn = 2.0 * math.pi * 20.0
k = turn**2


def isolator(order, loss=0.35):
    c = loss * k / turn**order
    base = LinearSystem([[0.0, 1.0], [-k, 0.0]], [[0.0], [-1.0]], [[1.0, 0.0]])
    memory = memory_states(1.0 - order, (1.0, 1e5), 1e-4)
    full = with_memory(base, memory, into=[[0.0], [-c]], seen=[[0.0, 1.0]])
    # The second output is the acceleration of the instrument, the row of ``v'``.
    return LinearSystem(full.state, full.inputs, [full.outputs[0], full.state[1]])


rubber = isolator(0.3)
small = balanced_truncation(rubber, order=8)
print(f"{rubber.size} states, small model with {small.order}: error below {small.error:.0e}")
```

```text
22 states, small model with 8: error below 3e-05
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/rubber-isolates-dark.png"><img alt="Vibration that passes the mounts against the frequency: both curves have one peak at the resonance, and far above it the curve of the damper falls more slowly than that of the rubber" src="../images/guides/rubber-isolates.png"></picture>

*Acceleration of an instrument over that of its base, with a resonance near 20 Hz. At 1000 Hz the damper lets 3.9 times as much through as
rubber of order 0.3.*

A damper with the same loss at the resonance lets much more vibration through at high frequencies, because its force grows with the velocity. This is why
rubber is used, and why a model with a damper is wrong there.

Now the whole library for linear systems applies. Random vibration of a launcher with 0.04 g^2/Hz, for three orders that a test of the
material might leave open:

```python
unit = 9.81 * math.sqrt(0.04 / 2.0)  # from g^2/Hz to white noise in (m/s^2)^2 s
for order in (0.2, 0.3, 0.4):
    (stretch, _), (shake, _) = isolator(order).noise_deviation()
    print(f"order {order}: {1000.0 * unit * stretch:.2f} mm, {unit * shake / 9.81:.2f} g")
```

```text
order 0.2: 1.97 mm, 4.25 g
order 0.3: 1.63 mm, 3.48 g
order 0.4: 1.44 mm, 3.02 g
```

## 5. How good is it

The function of Mittag-Leffler agreed with a reference of 45 digits within `1e-12` for 1802 of 1803 random arguments and orders; the last one was off by `4e-12`, at
an argument where the function itself changes by that much when the last digit of the argument changes. In 100 random problems with known
solutions the errors were below `6e-9`. The bound of the memory held in 100 random bands and was at most 1.23 times the error.

The usual method for such equations is a predictor and corrector with even steps. For a relaxation of order 1/2 over two time constants it needs 3200
steps and 0.9 seconds for an error of `5e-7`; `solve_fractional` takes 0.02 seconds for `1e-11`. The older method has one advantage: it does
not need to know when a load is switched. It then passes the jump with an error of a few percent close by and `3e-5` later, while
`solve_fractional` refuses until the time is named, and is then as accurate as before.

## Common pitfalls

- **An equation cannot be restarted.** The value `x(5)` is not the state at `t = 5`; the whole past is. To continue a simulation, keep the memory states
  of section 4.
- **The band of the memory must contain the times of interest.** Below its lowest frequency the states forget like an ordinary system. A creep test over
  a year needs a lower end near `1e-8` per second.
- **A bound of the memory is not a bound of the system.** In a closed loop with the gain `L` the relative error grows by `|L|/|1 + L|`, which is large at a sharp
  resonance ([EQ-REDUCE-MEM-002]).
- **The order is a fitted number.** It holds for the frequencies of the test. Three decades of data do not justify six decades of predictions.
- **`error` of `solve_fractional` is an estimate.** It compares two solutions. Very stiff equations and solutions without limit are refused, not guessed.

## Related guides

- [Large linear systems](large-linear-systems.md): bounds of small models, families with parameters.
- [Integral equations](integral-equations.md): general kernels with memory and proofs for smooth ones.
- [Fields with noise](fields-with-noise.md): diffusion without memory.
