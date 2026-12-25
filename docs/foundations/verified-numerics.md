# Verified Numerics

A numerical result usually comes with an estimate of its error. This guide is
about results that come with a proof: `uncertis.numerics.verified` returns
intervals that contain the exact answer, rounding errors included. It is the tool
for questions that an estimate cannot settle. Are these all the equilibria? Does
this periodic orbit exist? Is the minimum really global?

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-VER-INT-001] to [EQ-VER-ODE-005] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0619](../adr/ADR-0619-verified-numerics-prove-their-error.md). The usual
textbooks are [REF-MOORE-KEARFOTT-CLOUD-2009] and [REF-TUCKER-2011].

## 1. An interval is a statement

`Interval(lo, hi)` stands for one unknown number between two doubles. Operations
round outward, so the statement stays true.

```python
from uncertis.numerics import admath
from uncertis.numerics.verified import Interval, evaluate_enclosure

tenth = Interval.parse("0.1")
print(tenth.lo < tenth.hi, (10 * tenth).contains(1.0))
print(0.1 + 0.2 == 0.3, (tenth + Interval.parse("0.2")).contains(0.3))

# A comparison that is true for some points only is refused.
try:
    Interval(1, 4) < 3
except ValueError as error:
    print(type(error).__name__)
```

```text
True True
False True
UndecidedComparisonError
```

`0.1` is not a double. `Interval(0.1)` means the stored double, `Interval.parse`
the decimal number. The refused comparison matters for programs with a branch:
they are never run along a branch that holds for a part of the box only.

A function written with operators and `admath` runs on a box unchanged. The
result contains all values, but it can be too wide, because two occurrences of a
variable are treated as unrelated:

```python
def f(x):
    return (1 - 5 * x[0] + x[0] ** 3 / 3) * admath.exp(-x[0] ** 2)

box = [(-0.5, 0.5)]
wide = evaluate_enclosure(f, box)
print(f"[{wide.lo:.3f}, {wide.hi:.3f}]")
```

```text
[-1.542, 3.542]
```

Searches evaluate one formula on thousands of boxes. `compiled_enclosure` turns it into one function that performs the same
operations without the objects. The bounds are the same numbers, and heavy searches run about five times as fast
([ADR-0665](../adr/ADR-0665-enclosures-as-straight-code.md)):

```python
from uncertis.numerics.verified import compiled_enclosure

fast = compiled_enclosure(lambda x: x[0] * x[1] - x[0], 2)
print(fast([Interval(1.0, 2.0), Interval(3.0, 4.0)]))
```

```text
(Interval(0.9999999999999996, 7.000000000000002),)
```

## 2. Keeping the dependence

Three representations remember where a quantity came from. An `AffineForm` keeps
the linear part, a `TaylorModel` a polynomial. The true range of `f` above is
`[-1.13575, 2.69335]`.

```python
from uncertis.numerics.verified import AffineForm, taylor_model

x = AffineForm.from_interval(Interval(1, 2))
print((x - x).to_interval(), Interval(1, 2) - Interval(1, 2))

model = taylor_model(f, box, order=12)
tight = model.tight_bound()
print(f"[{tight.lo:.5f}, {tight.hi:.5f}]", model.remainder.width < 1e-5)
```

```text
[0.0, 0.0] [-1.0, 1.0]
[-1.13575, 2.69335] True
```

A Taylor model is a surrogate with a proved error: `model.polynomial` plus
`model.remainder` encloses `f` at every point of the box, not only at training
points.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/verified-excess-width-dark.png"><img alt="Relative excess width of interval, affine and Taylor model enclosures of one function against the radius of the box, on logarithmic axes" src="../images/guides/verified-excess-width.png"></picture>

*Excess width of three enclosures relative to the true range, for boxes around 0.3. At a
radius of 0.01 the interval is too wide by 0.17 of the range, and smaller boxes do not
help. The affine form loses 0.0043 and the Taylor model of order 4 loses 1.3e-9. The order
of a method decides how much a subdivision pays.*

## 3. Zeros: one, or all of them

`verify_zero` proves that there is exactly one zero near a guess. `find_all_zeros`
searches a box and says whether the list is complete.

```python
from uncertis.numerics.verified import find_all_zeros, verify_zero

root = verify_zero(lambda x: x[0] - admath.cos(x[0]), [0.7])
print(f"{root.midpoint[0]:.14f}", root.width < 1e-14)

mu = 0.012150585609624  # Earth-Moon mass ratio

def equilibria(p):
    x, y = p
    r1 = admath.hypot(x + mu, y) ** 3
    r2 = admath.hypot(x - 1 + mu, y) ** 3
    return (
        x - (1 - mu) * (x + mu) / r1 - mu * (x - 1 + mu) / r2,
        y - (1 - mu) * y / r1 - mu * y / r2,
    )

search = find_all_zeros(equilibria, [(-1.5, 1.5), (-1.2, 1.2)], tolerance=1e-6)
points = [[round(v, 9) + 0.0 for v in zero.midpoint] for zero in search.zeros]
for point in sorted(points):
    print(point)
print(len(search.undecided))
```

```text
0.73908513321516 True
[-1.005062646, 0.0]
[0.487849414, -0.866025404]
[0.487849414, 0.866025404]
[0.836915126, 0.0]
[1.155682165, 0.0]
4
```

The five Lagrange points are proved, and apart from the boxes left undecided there
is no other equilibrium. Those four boxes lie at the two primaries, where the
equations are singular; an interval method cannot decide there and says so.

## 4. A global minimum

`certify_minimum` returns a lower and an upper bound of the minimum of a
nonconvex function, with constraints `g(x) <= 0` if wanted.

```python
from uncertis.numerics.verified import certify_minimum

def camel(x):
    a, b = x
    return (4 - 2.1 * a**2 + a**4 / 3) * a**2 + a * b + 4 * (b**2 - 1) * b**2

best = certify_minimum(camel, [(-3, 3), (-2, 2)])
print(f"{best.lower:.7f} {best.upper:.7f}", best.converged, len(best.candidates) > 1)
```

```text
-1.0316285 -1.0316285 True True
```

The function has two global minimizers; `candidates` are the boxes that can hold
them.

## 5. Differential equations

`verified_flow` encloses the solutions from a set of initial states. The set is
stored in a frame that moves with the flow, so a rotating box does not grow.

```python
import math
from uncertis.numerics.verified import verified_flow

def oscillator(t, x):
    return (x[1], -x[0])

flow = verified_flow(oscillator, [(0.9, 1.1), (-0.1, 0.1)], 20 * math.pi)
print([f"[{v.lo:.6f}, {v.hi:.6f}]" for v in flow.state])
```

```text
['[0.900000, 1.100000]', '[-0.100000, 0.100000]']
```

A nonlinear flow bends a wide set. `verified_flow_map` keeps the bending in
polynomials of the initial state and bounds only what they miss:

```python
from uncertis.numerics.verified import VerificationError, verified_flow_map

def van_der_pol(t, x):
    return (x[1], (1 - x[0] ** 2) * x[1] - x[0])

start = [(1.9, 2.0), (-0.05, 0.05)]
try:
    verified_flow(van_der_pol, start, 2.5)
except VerificationError:
    print("the set is too wide for the linear form")
bent = verified_flow_map(van_der_pol, start, 2.5, degree=6)
print(max(m.remainder.width for m in bent.models) < 5e-5)
```

```text
the set is too wide for the linear form
True
```

## 6. Proving that an orbit exists

`verify_periodic_orbit` applies the same fixed-point test as `verify_zero` to the
closing condition of an orbit. The statement printed below is a theorem about the
oscillator of van der Pol, not a simulation result.

```python
from uncertis.numerics.verified import verify_periodic_orbit

orbit = verify_periodic_orbit(van_der_pol, [2.0086, 0.0], 6.6633)
print(f"period {orbit.period.midpoint:.10f}", orbit.period.width < 1e-11)
print("stable:", orbit.multipliers[1].modulus.hi < 1)
```

```text
period 6.6632868593 True
stable: True
```

In a conservative system the periodic orbits form families, and the test has to
fail for lack of uniqueness. `verify_shooting` takes the conditions instead:
`tests/test_verified_ode.py` proves a planar orbit about the libration point L1 of
the Earth-Moon problem from its symmetry and encloses its unstable multiplier.

## Common pitfalls

- A proof concerns the equations with the stored numbers. It says nothing about
  the model that the equations came from, and a decimal parameter needs
  `Interval.parse`.
- A failed proof is not a disproof. The set may be too wide, the problem too badly
  conditioned or the solution not isolated.
- An interval constant is treated as independent at every occurrence. Give an
  uncertain parameter of a differential equation as a state with derivative zero;
  then its influence is kept.
- `find_all_zeros` and `certify_minimum` divide boxes. The cost grows
  exponentially with the number of variables; more than about six need a
  structure that these routines do not know.
- Do not test an interval result with `==` or `in` for equality. Ask
  `contains`, `lo` and `hi`.
