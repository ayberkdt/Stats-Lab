# Lie Groups and Lie Algebras

Rotations do not commute. Two turns of a satellite by 90 degrees about two axes give
another attitude when their order is changed, so attitudes cannot be added, averaged or
interpolated like positions. The same holds for poses, which consist of an attitude and a
position. The brackets of a Lie algebra measure how much two motions fail to commute, and
the exponential map leads from velocities, which can be added, to motions, which cannot.

This guide covers `uncertis.numerics.lie`: algebras with exact arithmetic, products of
exponentials, rotations and poses with their derivatives, smooth curves, mean values with a
statement about uniqueness, and Fourier series on the rotations.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-LIE-ALG-001] to [EQ-LIE-HARM-005] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0637](../adr/ADR-0637-lie-algebras-with-exact-arithmetic.md) and
[ADR-0638](../adr/ADR-0638-rotations-and-poses.md). The textbooks are [REF-HALL-2015] for
the algebra, [REF-SOLA-ETAL-2018] and [REF-BARFOOT-2024] for rotations and poses, and
[REF-CHIRIKJIAN-KYATKIN-2000] for Fourier series. Laws of uncertain attitudes and poses are
the subject of [another guide](uncertainty-on-groups.md).

## 1. An algebra is a table of brackets

```python
from fractions import Fraction

from uncertis.numerics.lie import LieAlgebra, classify, named_algebra

rotations = LieAlgebra.from_brackets(
    ("x", "y", "z"),
    {("x", "y"): {"z": 1}, ("y", "z"): {"x": 1}, ("z", "x"): {"y": 1}},
)
print(rotations.bracket((1, 0, 0), (0, 1, 0)) == (0, 0, 1))
print(rotations.is_semisimple, rotations.signature())
motions = named_algebra("se(3)")
print(motions.names)
print(classify(motions))
```

```text
True
True (0, 3, 0)
('r1', 'r2', 'r3', 'p1', 'p2', 'p3')
Classification(dimension=6, type=('A1',), radical=3, nilradical=3, radical_kind='abelian', signature=(0, 3, 3), invariant_metric=False)
```

A table that violates the identity of Jacobi is refused. All ranks are computed with
fractions, so there is no tolerance that could turn a small number into zero. The last line
says that the motions of a rigid body consist of the rotations (type `A1`) and three
translations that commute.

Three practical questions have their answer in this table.

**Is there a distance between poses that does not depend on the frame?** No. It would need
a positive definite form that is invariant, and `se(3)` has none. Every distance between
poses contains a choice, for example a length that corresponds to one radian. Rotations
have such a distance: the angle.

```python
print(rotations.has_invariant_metric(), motions.has_invariant_metric())
for polynomial in motions.invariants(2):
    print({powers: str(factor) for powers, factor in polynomial.items()})
```

```text
True False
{(1, 0, 0, 1, 0, 0): '1', (0, 1, 0, 0, 1, 0): '1', (0, 0, 1, 0, 0, 1): '1'}
{(0, 0, 0, 2, 0, 0): '1', (0, 0, 0, 0, 2, 0): '1', (0, 0, 0, 0, 0, 2): '1'}
```

**What does a rigid body conserve, whatever its energy is?** The polynomials above: the
product of angular and linear momentum, and the square of the linear momentum. They hold
for every system on this space, because they depend on the brackets only.

**Which motions can some generators produce together?** All brackets of them.
`generated_algebra` adds brackets until nothing new appears. Here a robot can roll forward
and turn; sideways motion comes from the bracket.

```python
from uncertis.numerics.lie import generated_algebra

forward = [[0, 0, 1], [0, 0, 0], [0, 0, 0]]
turn = [[0, -1, 0], [1, 0, 0], [0, 0, 0]]
reach = generated_algebra([forward, turn])
print(reach.dimension, classify(reach) == classify(named_algebra("se(2)")))
```

```text
3 True
```

## 2. Products of exponentials

`exp(X) exp(Y)` is `exp(Z)`, and `Z` is a series of brackets.

```python
from uncertis.numerics.lie import baker_campbell_hausdorff, logarithm_of_product

print(baker_campbell_hausdorff(3))
quarter = Fraction(1, 4)
found = logarithm_of_product(
    (quarter, 0, 0), (0, quarter, 0), rotations, order=8
)
print([float(round(v, 9)) for v in found.value])
print(found.kind, f"{found.remainder:.1e}")
```

```text
X + Y + 1/2 [X, Y] + 1/12 [X, [X, Y]] + 1/12 [[X, Y], Y]
[0.248693848, 0.248693848, 0.031249659]
proved 1.7e-07
```

The remainder is a proved bound of everything that was left out. It needs that the vectors
are not too long; otherwise the call refuses, because the series need not converge.

The same series tells how good a splitting method is. A method that integrates two parts of
an equation in turn solves a changed equation exactly; the change consists of brackets.

```python
from uncertis.numerics.lie import splitting_error

half = Fraction(1, 2)
strang = splitting_error([("A", half), ("B", 1), ("A", half)])
print(strang.order, "|", strang.leading)
```

```text
2 | -1/24 [A, [A, B]] + 1/12 [[A, B], B]
```

## 3. Rotations and poses

`SO3`, `SE3` and `SE23` are the rotations, the poses and the extended poses with velocity
and position. An element is built with `exp` from a vector; products are written with `@`.
Rotations come first in every vector.

```python
import math

from uncertis.numerics.lie import SE3, SO3

ninety = 0.5 * math.pi
first = SO3.exp((ninety, 0.0, 0.0))
second = SO3.exp((0.0, ninety, 0.0))
print(round(math.degrees(SO3.angle(first @ second, second @ first)), 6))

camera = SE3.exp((0.0, 0.0, ninety, 0.0, 0.0, 0.0)).plus((0, 0, 0, 1.0, 0.0, 0.0))
print([round(v, 12) + 0.0 for v in camera.act((2.0, 0.0, 0.0))])
print([round(v, 6) + 0.0 for v in camera.log()])
```

```text
120.0
[0.0, 3.0, 0.0]
[0.0, 0.0, 1.570796, 0.785398, 0.785398, 0.0]
```

`plus` applies a step that is given in the body frame, and `minus` returns the step between
two elements. The adjoint matrix moves a velocity from the body frame to the base frame.
The Jacobian says how a change of the vector changes the element:

```python
v = (0.8, -0.4, 0.3)
change = (1e-6, 2e-6, -1e-6)
moved = SO3.exp([a + b for a, b in zip(v, change)])
step = moved.minus(SO3.exp(v))
jacobian = SO3.right_jacobian(v)
predicted = [sum(a * b for a, b in zip(row, change)) for row in jacobian]
print(all(math.isclose(a, b, rel_tol=1e-5) for a, b in zip(step, predicted)))
```

```text
True
```

At a half turn the logarithm has two values. The call does not choose one in silence:

```python
from uncertis.numerics.lie import CutLocusError

try:
    SO3.exp((math.pi, 0.0, 0.0)).log()
except CutLocusError as error:
    print(error)
    print([round(v, 6) for v in error.first], [round(v, 6) for v in error.second])
```

```text
the rotation is a half turn; its logarithm has two values
[3.141593, 0.0, 0.0] [-3.141593, -0.0, -0.0]
```

All functions accept dual numbers, so `uncertis.numerics.gradient` differentiates programs
with poses exactly.

## 4. Smooth curves through attitudes

A star tracker gives an attitude every few seconds. Turning with constant velocity from one
to the next makes the rate jump at every measurement. `interpolating_spline` finds the
curve with continuous rate and continuous angular acceleration.

```python
from uncertis.numerics.lie import interpolate, interpolating_spline

def attitude(t):
    return SO3.exp((0.0, 0.0, 0.4 * t)) @ SO3.exp((0.5 * math.sin(0.6 * t), 0.0, 0.0))

times = [2.0 * k for k in range(9)]
seen = [attitude(t) for t in times]
curve = interpolating_spline(times, seen)
point = curve.at(7.0)
print([round(v, 4) for v in point.velocity])
gap = SO3.angle(point.element, attitude(7.0))
straight = SO3.angle(interpolate(seen[3], seen[4], 0.5), attitude(7.0))
print(round(math.degrees(gap), 3), round(math.degrees(straight), 3))
```

```text
[-0.1475, -0.1699, 0.3624]
0.413 4.649
```

The rate and the acceleration are those that a gyroscope in the body measures. They come
from formulas, not from differences.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/rates-between-attitudes-dark.png"><img alt="Rate of a satellite about its first axis against time: the true rate, steps from turns with constant velocity between measured attitudes, and the rate of a smooth curve through them" src="../images/guides/rates-between-attitudes.png"></picture>

*Rate about the first body axis of a satellite whose attitude is known every two seconds.
Turns with constant velocity make the rate jump by up to 17 degrees per second at the
measurements. The rate of the smooth curve is within 1.1 degrees per second of the true one
between the second and the last but one measurement.*

## 5. Mean values, and whether they are the only ones

The mean of attitudes is the attitude with the smallest sum of squared angles. For data
that are spread widely there can be several candidates, and an iteration ends at the one
that is near its start.

```python
from uncertis.core import RandomStream
from uncertis.numerics.lie import intrinsic_mean, intrinsic_median

draw = RandomStream(5).generator().gauss
wide = [SO3.exp([draw(0.0, 1.5) for _ in range(3)]) for _ in range(9)]

def spread(center):
    return sum(SO3.angle(center, x) ** 2 for x in wide)

plain = intrinsic_mean(wide)
best = intrinsic_mean(wide, search=True)
print(plain.converged, plain.unique, round(spread(plain.element), 3))
print(best.converged, best.unique, round(spread(best.element), 3))
```

```text
True None 40.843
True True 32.874
```

Both calls converged. The first one found a mean that is not the best one, and `unique` is
`None` because the data do not fit into a ball of 90 degrees, where a theorem excludes a
second solution. With `search=True` all rotations are examined with bounds, and `True` means
that no rotation is better.

For poses the mean satisfies an equation that is symmetric in both frames. It moves with the
data when the base frame or the body frame is changed. `intrinsic_median` is the choice when
some elements may be wrong.

## 6. Fourier series on the rotations

A density of a rotation is a function on a curved space with three dimensions. In a Fourier
series the law of a product of two rotations is a product of matrices, and drift and
diffusion are solved exactly.

```python
from uncertis.numerics.lie import RotationFunction

known = RotationFunction.heat_kernel(0.04, 24)
rate = (0.0, 0.0, 0.5)
noise = ((0.02, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.001))
later = known.evolved(rate, noise, 6.0)
print(round(later.mean_matrix()[2][2], 6), f"{later.tail():.0e}")

def likelihood(g):
    x = g.act((1.0, 0.0, 0.0))
    return math.exp(20.0 * (x[0] * math.cos(3.0) + x[1] * math.sin(3.0) - 1.0))

product = later.multiplied(likelihood)
print("evidence", round(product.integral, 6))
posterior = product.normalized()
print([round(v, 3) for v in posterior.expectation(lambda g: g.act((1.0, 0.0, 0.0)))])
```

```text
0.852144 1e-06
evidence 0.355044
[-0.959, 0.137, 0.0]
```

The first line of the output shows how much of the direction of the third axis is left, and
that the last two degrees of the series are negligible. Then a measured direction is taken
into account with the rule of Bayes. No small angle was assumed anywhere. This is slower
than a Kalman filter; its use is to say how good a filter is.

## Common pitfalls

- **Order of the coordinates.** Here the rotation comes first in the vectors of poses. Some
  books put the translation first; their covariance matrices have the blocks exchanged.
- **Frames of errors.** `a.plus(v)` moves in the body frame. The same vector in the base
  frame is `exp(v) @ a`. The adjoint matrix leads from one to the other.
- **Distances between poses.** The length of `a.minus(b)` mixes radians and metres. Decide
  how many metres correspond to one radian before you compare lengths.
- **Quaternions.** `q` and `-q` are the same attitude. Averages of the numbers fail when the
  signs differ; `intrinsic_mean` does not see the sign.
- **Screw motions.** `interpolate` between two poses moves the origin on a helix. If it
  should move on a straight line, interpolate the position on its own.
- **Narrow densities.** A Fourier series needs about `7 / s` degrees for a standard deviation
  of `s` radian. Below `0.1` radian use the laws for small angles.
