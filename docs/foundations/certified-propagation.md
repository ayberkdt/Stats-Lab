# Certified Propagation of Uncertainty

"The failure probability is about `2e-5`" is an estimate. "It lies between `1.913e-5`
and `1.924e-5`" can be a theorem. This guide shows when the second kind of statement is
within reach: `certify_probability`, `certify_quantile` and `certify_mean` of
`uncertis.uq.propagation`.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-CERT-PROB-001] to [EQ-CERT-MEAN-001] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0627](../adr/ADR-0627-certified-propagation-of-uncertainty.md). The enclosures are
those of [Verified Numerics](verified-numerics.md). Related work on models of chemical
processes is [REF-ENSZER-ETAL-2011].

## How it works

On a box of inputs the model is a polynomial plus an interval that contains everything
else. The linear part of the polynomial decides about the event, except in a thin
layer. Boxes are halved until the probability of all layers together is below the
tolerance. The probability of a box is a product of values of `erfc` with proved
rounding. Nothing is sampled.

## 1. A small failure probability

A limit state with two standard normal variables and a curved boundary, as they appear
in every course on structural reliability. Failure is `g <= 0`.

```python
import math
from uncertis.stats.distributions import Normal
from uncertis.uq.propagation import certify_probability

def margin(u):
    return 4 - (u[0] + u[1]) / math.sqrt(2) + 0.1 * (u[0] - u[1]) ** 2

standard = [Normal(0, 1), Normal(0, 1)]
failure = certify_probability(margin, standard, tolerance=1e-7)
print(f"{failure.lower:.3e} <= P <= {failure.upper:.3e}")
print(failure.converged, failure.boxes < 1_000, failure.models)
```

```text
1.913e-05 <= P <= 1.923e-05
True True 1
```

The method of first order replaces the boundary by a plane at the distance four:

```python
from statistics import NormalDist

first_order = NormalDist().cdf(-4)
print(f"{first_order:.3e}", first_order in failure)
```

```text
3.167e-05 False
```

Its result is not an inaccurate estimate of unknown quality any more. It is proved to be
wrong by more than half of the value. A plain Monte Carlo estimate with a standard error
of a quarter per cent needs `1 / (0.0025**2 * 1.9e-5)`, about eight thousand million runs.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/certified-boxes-dark.png"><img alt="Boxes of two standard normal variables around a curved limit of failure, with the plane of the first-order method" src="../images/guides/certified-boxes.png"></picture>

*The two standard variables after a division into 138 boxes. Large boxes decide most of the
plane, and the small ones follow the limit where it comes closest to the origin. Together
they prove a failure probability between 1.8e-5 and 2.0e-5. The plane of the first order gives
3.2e-5.*

## 2. Parameters that nobody knows

The mean of a load is only known to lie between `1.8` and `2.2`. No distribution is
assumed for it. An interval is given instead of a law, and the model does the rest.

```python
def strength_minus_load(x):
    strength, noise, mean = x
    return strength - (mean + 0.4 * noise)

inputs = [Normal(4.0, 0.3), Normal(0, 1), (1.8, 2.2)]
failure = certify_probability(strength_minus_load, inputs, tolerance=1e-6)
print(f"{failure.lower:.2e} <= P <= {failure.upper:.2e}")
print(failure.open < 1e-6)
```

```text
5.36e-06 <= P <= 1.60e-04
True
```

The bounds are wide because the knowledge is poor; `open` is the part that a longer
calculation would remove, and it is negligible. For this linear case the ends can be
checked:

```python
for mean in (1.8, 2.2):
    print(f"{NormalDist().cdf(-(4 - mean) / 0.5):.2e}")
```

```text
5.41e-06
1.59e-04
```

## 3. A model with a differential equation

A spacecraft performs a burn on a circular orbit. The two components of the velocity have
normal errors of 0.2 per cent. What is the probability to arrive within `0.012` radii of
the target after half a revolution?

```python
from uncertis.numerics.verified import verified_flow_map

def gravity(t, state):
    x, y, u, v = state
    pull = (x * x + y * y) ** -1.5
    return [u, v, -x * pull, -y * pull]

def squared_miss(error):
    start = [1.0, 0.0, error[0], 1.0 + error[1]]
    flow = verified_flow_map(gravity, start, math.pi, tolerance=1e-9)
    x, y, _, _ = flow.models
    return (x + 1) ** 2 + y**2

burn = [Normal(0, 0.002), Normal(0, 0.002)]
arrival = certify_probability(squared_miss, burn, 0.012**2, tolerance=1e-2)
print(f"{arrival.lower:.3f} <= P <= {arrival.upper:.3f}")
print(arrival.boxes, "boxes,", arrival.models, "verified integrations")
```

```text
0.401 <= P <= 0.411
593 boxes, 5 verified integrations
```

The bounds contain the error of the integrator. A sampling study contains it as well,
but does not show it. `verified_flow_map` accepts the inputs as they are, because they
are polynomials here, and returns the final state in the same form.

## 4. Quantiles and mean values

A quantile is enclosed by two numbers for which the probability is certified:

```python
from uncertis.stats.distributions import LogNormal, Uniform
from uncertis.uq.propagation import certify_mean, certify_quantile

def pressure_drop(x):
    velocity, factor = x
    return factor * velocity**2

flow = [LogNormal(0.0, 0.1), Uniform(0.9, 1.1)]
limit = certify_quantile(pressure_drop, flow, 0.99, tolerance=1e-4)
print(f"{limit.lower:.4f} <= q <= {limit.upper:.4f}")

mean = certify_mean(pressure_drop, flow, tolerance=1e-9)
print(f"{mean.lower:.9f} <= E <= {mean.upper:.9f}")
print(math.exp(0.02) in mean, mean.outside < 1e-12)
```

```text
1.6191 <= q <= 1.6198
1.020201340 <= E <= 1.020201340
True True
```

For a smooth model the mean has many digits, because polynomials are integrated exactly.
The lognormal law has no largest value; `mean.outside` is the probability that was left
out, and the bounds hold for the integral over the rest. Give `limits` if the model is
bounded; the statement then holds for the whole space.

## What it costs

```python
for tolerance in (1e-2, 1e-3, 1e-4):
    found = certify_probability(
        lambda x: x[0] ** 2 + x[1] ** 2, standard, 2.0, tolerance=tolerance
    )
    print(tolerance, found.boxes, 1 - math.exp(-1) in found)
```

```text
0.01 315 True
0.001 847 True
0.0001 2487 True
```

A width that is ten times smaller needs about three times as many boxes with two inputs,
ten times as many with three, and thirty times as many with four.

## Common pitfalls

- **The proof covers the equations.** If the law of an input is a guess, the bounds are
  exact consequences of a guess. Replace doubtful parameters by intervals.
- **Independent inputs.** Dependence is written into the model:
  `x2 = 0.6 * z1 + 0.8 * z2`.
- **Few inputs.** Use a sensitivity analysis first and keep the two to four inputs that
  matter; put the others into intervals. For a smooth formula with more inputs use
  `certify_response`; see [Computing with tensor trains](tensor-computing.md).
- **Functions of `math`** do not know Taylor models. Use `uncertis.numerics.admath`.
- **Branches** such as `if x > 0` cannot be decided for a whole box. The boxes at the
  branch stay undecided and make the result wide, but not wrong.
