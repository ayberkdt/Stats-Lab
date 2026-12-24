# Integral equations

Heat that is reflected between two plates, creep of a material, the time until a drifting sensor leaves its
limits: in each case the unknown function appears inside an integral. This guide shows how to

- solve such equations, with a proof of the error where the kernel is smooth,
- follow materials that remember their past,
- find the law of the time at which a limit is first reached, and
- answer two questions about noise that lead to the same mathematics.

The equations are in `numerics.integral_equations`, the laws in `stats.processes` and `stats.multivariate`. The
decisions are recorded in [ADR-0653](../adr/ADR-0653-integral-equations-with-proof.md),
[ADR-0654](../adr/ADR-0654-memory-and-first-passage.md) and
[ADR-0655](../adr/ADR-0655-laws-from-determinants.md), the derivations in sections 23 to 28 of the
[derivations](../research/groups-and-operators/derivations.md).

## 1. Heat between two plates

Two long plates, 1 m wide and 1 m apart, face each other. Each one emits 400 W per square metre and reflects 40
percent of what arrives. The heat that leaves a point is what it emits plus what it reflects:

`B(x) = 400 + 0.4 integral K(x, t) B(t) dt`, `K(x, t) = 1/2 (1 + (x - t)^2)^(-3/2)`.

`K` is the share of the view that a strip of the other plate takes. By symmetry both plates have the same `B`.

```python
from uncertis.numerics import admath
from uncertis.numerics.integral_equations import SmoothKernel


def view(x, t):
    square = 1 + (x - t) ** 2
    return 0.5 / (square * admath.sqrt(square))


kernel = SmoothKernel(view, (0.0, 1.0))
leaving = kernel.solve(lambda x: 400.0 + 0 * x, factor=0.4)
for x in (0.0, 0.5):
    print(f"x = {x}: {leaving(x).midpoint:.4f} W/m2, error below {leaving.error:.0e}")

arriving = (leaving.integral() - 400.0) / 0.4
lost = leaving.integral() - arriving
print(f"net loss of a plate: {lost.midpoint:.5f} W per metre")
print("proved to 1e-6:", lost.width < 1e-6)
```

```text
x = 0.0: 467.8243 W/m2, error below 2e-08
x = 0.5: 485.8740 W/m2, error below 2e-08
net loss of a plate: 280.73427 W per metre
proved to 1e-6: True
```

The kernel is written with operators and `admath`. The class replaces it by a short sum of products and proves how
much this changes. The bound covers this step, the linear system that is left and every rounding error. The
exact solution of the equation lies in the interval `leaving(x)`.

It is the solution of the equation, not the heat of real plates. How well the equation describes them is another
question.

If no unique solution can be proved, nothing is returned:

```python
largest = kernel.eigenvalues(1)[0]
print(f"largest eigenvalue {largest.midpoint:.10f}, width {largest.width:.0e}")
try:
    kernel.solve(lambda x: 400.0 + 0 * x, factor=1 / largest.midpoint)
except ArithmeticError as error:
    print(error)
```

```text
largest eigenvalue 0.4162231597, width 1e-10
it cannot be proved that the equation has one solution; the factor may belong to an eigenvalue, or the kernel needs a smaller tolerance
```

With a factor of `1/0.416 = 2.4` each round trip would return as much as it took. No reflecting plate does this,
but an amplifier can.

## 2. A kernel with a kink

The covariance of many processes, such as `exp(-|s - t|)`, has a kink where both times are equal. It has no short
sum of products, and there is no proof. `SampledKernel` takes values of the kernel and estimates its errors from
two resolutions. `split=True` tells it about the kink.

```python
import math

from uncertis.numerics.integral_equations import SampledKernel


def covariance(s, t):
    return math.exp(-abs(s - t))


for split in (True, False):
    sampled = SampledKernel(covariance, (0.0, 1.0), nodes=24, split=split)
    value, error = sampled.eigenvalues(3)[2]
    print(f"split = {split}: {value:.8f}, estimated error {max(error, 1e-12):.0e}")
```

```text
split = True: 0.04508849, estimated error 1e-12
split = False: 0.04550199, estimated error 5e-04
```

These eigenvalues are the variances of the terms in the expansion of Karhunen and Loeve; see
[random fields](stochastic-processes-and-random-fields.md). The lines show the third one, for which the closed form
gives 0.04508849. Without the split only two digits are right, and the estimate says so.

## 3. Materials with a memory

In many polymers a stress does not fade like `exp(-t/T)`. It falls fast at first and then more and more slowly.
A common model uses a derivative of the order `s` between zero and one. With the stress one at the start and the
time in units of the relaxation time it is an integral over the whole past:

`u(t) = 1 - integral_0^t (t - r)^(s - 1) u(r) dr/Gamma(s)`.

The kernel is infinite at `r = t`. `solve_volterra` takes the power as an argument of its own:

```python
from uncertis.numerics.integral_equations import solve_volterra


def relaxation(order):
    size = -1 / math.gamma(order)
    return solve_volterra(
        lambda t, r: size,
        lambda t: 1.0,
        (0.0, 10.0),
        power=order - 1,
        grading=2,
        nodes=60,
    )


half = relaxation(0.5)
for t in (0.01, 1.0, 10.0):
    print(f"t = {t:5}: with memory {half(t):.6f}, without {math.exp(-t):.6f}")
print("estimated error below 1e-12:", half.error < 1e-12)
```

```text
t =  0.01: with memory 0.896457, without 0.990050
t =   1.0: with memory 0.427584, without 0.367879
t =  10.0: with memory 0.170578, without 0.000045
estimated error below 1e-12: True
```

`grading=2` makes the unknown a polynomial in the square root of the time, because the solution starts like
`1 - 2 (t/pi)^(1/2)`. For the order `1/3` or `2/3` use three. A wrong grading gives a large estimated error.

If the memory has no such singularity, `MemoryKernel` proves the error. Here the load rises slowly, and the
memory fades at a rate of 2 per hour:

```python
from uncertis.numerics.integral_equations import MemoryKernel

fading = MemoryKernel(lambda t, r: -0.8 * admath.exp(-2 * (t - r)), (0.0, 5.0))
stress = fading.solve(lambda t: 1.0 + 0.1 * t)
print(f"after 5 hours {stress(5.0).midpoint:.8f}, proved to 1e-9: {stress.error < 1e-9}")
```

```text
after 5 hours 1.08163288, proved to 1e-9: True
```

**Two definitions, two initial conditions.** The two usual derivatives of the order `s` differ in what has to be
known at the start:

| Derivative | Known at the start | Right-hand side of the equation |
|---|---|---|
| Caputo | the value `u(0)` | `u(0)` |
| Riemann-Liouville | the limit `w` of the integral of the order `1 - s` | `w t^(s-1)/Gamma(s)` |

With the second definition the solution is infinite at the start unless `w` is zero. A measured initial value
belongs to the first one.

## 4. When is a limit reached?

The error of a pressure sensor drifts at random, by 0.3 units in the first year and like the square root of the
time. It has to stay below 1. A second requirement tightens the limit from 1 to 0.5 over the years. How likely is a
sensor out of its limits after five years?

```python
from uncertis.stats.processes import BrownianMotion, first_passage

drift = BrownianMotion(0.0, 0.3)
fixed = first_passage(drift, 1.0, 0.0, 10.0)
tighter = first_passage(
    drift, lambda t: 0.5 + 0.5 * admath.exp(-t / 3), 0.0, 10.0
)
for name, law in (("fixed", fixed), ("tighter", tighter)):
    early = law.quantile(0.01)
    print(f"{name}: {law.cdf(5):.4f} within 5 years, one percent within {early:.2f}")
print("estimated error of the density below 1e-10:", tighter.error < 1e-10)
```

```text
fixed: 0.1360 within 5 years, one percent within 1.67
tighter: 0.3210 within 5 years, one percent within 1.20
estimated error of the density below 1e-10: True
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/limit-that-tightens-dark.png"><img alt="Density of the time at which a drifting sensor leaves its limits: for a limit that tightens its peak is about twice as high as for a fixed one, and simulated sensors lie near both curves" src="../images/guides/limit-that-tightens.png"></picture>

*Density of the time at which a drifting sensor first leaves its limits. With the limit that tightens 32
percent are outside after 5 years and 52 percent after 10 years, with the fixed limit 14 and 29 percent. The
points are 20,000 simulated sensors for each case.*

The density solves an equation of Volterra. The process may be a `BrownianMotion` with drift or an
`OrnsteinUhlenbeck` process, and the limit any smooth function. Checking the limit only at the end is not enough: a
sensor that left its limits in the third year can be back inside in the fifth.

## 5. The energy of noise

The pointing error of a camera is a process with a standard deviation of one microradian and a correlation time
of 0.2 s. The blur of an image with an exposure of 1 s depends on the mean square of the error over the exposure.
Which value is exceeded in one image of a hundred?

```python
from uncertis.stats.processes import SquaredPathLaw

blur = SquaredPathLaw.from_covariance(
    lambda s, t: math.exp(-abs(s - t) / 0.2), (0.0, 1.0)
)
level = blur.quantile(0.99)
spread = math.sqrt(blur.variance)
print(f"mean {blur.mean:.3f}, standard deviation {spread:.3f}")
print(f"exceeded in 1 of 100 images: {level:.3f}")
print(f"a normal law would say {blur.mean + 2.3263 * spread:.3f}")
print(f"above 6: {blur.sf(6.0):.2e}")
print("estimated error below 1e-9:", blur.error(6.0) < 1e-9)
```

```text
mean 1.000, standard deviation 0.600
exceeded in 1 of 100 images: 3.091
a normal law would say 2.396
above 6: 8.23e-05
estimated error below 1e-9: True
```

The energy is a weighted sum of squares of normal variables. Its law has a long upper tail, and a normal law
misses it. The probabilities come from an integral in the complex plane. Tiny ones keep their digits, because
nothing is subtracted.

The statistics of Cramer and von Mises and of Anderson and Darling are energies of this kind.

## 6. Is the first principal component more than noise?

Principal components are sorted by size, so the first one always looks large. For pure noise with a known
variance the largest eigenvalue of the sample covariance follows a law of its own.

```python
from uncertis.stats.multivariate import largest_eigenvalue_test

for eigenvalue in (2.0, 2.6):
    found = largest_eigenvalue_test(eigenvalue, 100, 20, noise_variance=1.0)
    limit = found.threshold
    print(f"{eigenvalue}: p = {found.p_value:.2g}, limit for 5 percent {limit:.3f}")
```

```text
2.0: p = 0.35, limit for 5 percent 2.175
2.6: p = 1.3e-05, limit for 5 percent 2.175
```

The noise has the variance one, but an eigenvalue of two is nothing special with 20 variables and 100 observations.
The law is a limit for large tables. With 20,000 tables of pure noise the threshold for 5 percent was exceeded in
4.4 percent of the cases for 10 observations of 3 variables and in 4.6 percent for 50 of 10.

## How sure is each number?

| Result | Kind |
|---|---|
| `SmoothKernel`, `MemoryKernel` | proved, with all rounding errors |
| `SampledKernel`, `solve_volterra`, `first_passage` | estimated from two resolutions |
| `SquaredPathLaw` | estimated; the high eigenvalues follow a power law |
| `TracyWidom` | no estimate at run time; checked against another method to 14 digits |
| `largest_eigenvalue_test` | a limit law; see section 6 for small tables |

## Speed

In pure Python the plates take 2 s, a kernel like `exp(x t)` 0.05 s and a fading memory 1 s. A first passage takes 0.2 s, a law of an
energy 0.7 s, and a probability from one of the laws 2 to 25 ms.

## Common pitfalls

- **A kink without `split`.** The result looks smooth and has two or three right digits. The error estimate
  shows it, so read it.
- **The power inside of the kernel.** `solve_volterra` multiplies the kernel with the power itself. If the kernel
  contains it too, the equation is a different one.
- **A noise variance from the same data.** The test in section 6 needs the variance from another source, such as a
  calibration. With an estimate from the same table the p-value is wrong.
- **Equations of the first kind.** If the unknown appears only inside the integral, small errors of the data become
  large ones of the solution. Use [regularization](inverse-problems-and-calibration.md) for these.
