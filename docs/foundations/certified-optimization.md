# Certified Optimization

A local optimizer returns a point and hopes that it is the best one. For problems
that consist of polynomials much more is possible: a lower bound with a proof, all
global minimizers, a bound of a probability that holds for every distribution, or a
proof that a system is stable. This guide covers
`uncertis.numerics.optimize.polynomial`, the conic solver behind it, and the
stability functions of `uncertis.dynamics`.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-OPT-CONE-001] to [EQ-OPT-MOM-003] and [EQ-DYN-STAB-001] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0623](../adr/ADR-0623-conic-programs-and-exact-proofs.md). The original papers
[REF-PARRILO-2003] and [REF-LASSERRE-2001] are readable.

## 1. A global minimum with a proof

The six-hump camel function has six local minima. Two of them are global.

```python
from uncertis.numerics.optimize.polynomial import minimize_polynomial

def camel(x):
    return (
        4 * x[0] ** 2 - 2.1 * x[0] ** 4 + x[0] ** 6 / 3
        + x[0] * x[1] - 4 * x[1] ** 2 + 4 * x[1] ** 4
    )

found = minimize_polynomial(camel, 2)
print(round(found.lower_bound, 6), round(found.upper_bound, 6))
for x in sorted(found.minimizers):
    print([round(v, 4) for v in x])
print(found.certificate.verify())
```

```text
-1.031629 -1.031628
[-0.0898, 0.7127]
[0.0898, -0.7127]
True
```

The function is ordinary Python code; it is turned into a polynomial with rational
coefficients. No starting point is needed. The two bounds enclose the minimum, and
the lower one is a theorem: `verify` checks an identity between polynomials and the
sign of the pivots of a matrix, both with whole numbers.

Constraints are polynomials that must not be negative:

```python
region = minimize_polynomial(
    lambda x: -x[0] - x[1],
    2,
    inequalities=[
        lambda x: 2 * x[0] ** 4 - 8 * x[0] ** 3 + 8 * x[0] ** 2 + 2 - x[1],
        lambda x: 4 * x[0] ** 4 - 32 * x[0] ** 3 + 88 * x[0] ** 2
        - 96 * x[0] + 36 - x[1],
        lambda x: x[0] * (3 - x[0]),
        lambda x: x[1] * (4 - x[1]),
    ],
    scale=[2.0, 4.0],
)
print(round(region.lower_bound, 4), [round(v, 3) for v in region.minimizers[0]])
print(region.order)
```

```text
-5.508 [2.33, 3.178]
3
```

The feasible set of this standard problem has two parts that touch in a single
point. A local method that starts in the wrong one returns the wrong answer.

## 2. How the proof works

A sum of squares is not negative. `certify_nonnegative` looks for such a
representation.

```python
from fractions import Fraction
from uncertis.numerics.optimize.polynomial import certify_nonnegative

proof = certify_nonnegative(lambda x: x[0] ** 4 - 2 * x[0] ** 2 + 2, 1)
print(proof.verify())
print(proof.square_sum(0) == proof.polynomial)
print(all(isinstance(v, Fraction) for row in proof.grams[0] for v in row))
```

```text
True
True
True
```

A missing certificate proves nothing. The polynomial below is not negative, but it is
no sum of squares. With the constraint of a ball and a higher degree the bound
becomes provable:

```python
from uncertis.numerics.optimize.polynomial import CertificateError

def motzkin(x):
    return x[0]**4 * x[1]**2 + x[0]**2 * x[1]**4 - 3 * x[0]**2 * x[1]**2 + 1

try:
    certify_nonnegative(motzkin, 2, bound=Fraction(-1, 1000))
except CertificateError:
    print("no certificate on the whole plane")
ball = [lambda x: 4 - x[0] ** 2 - x[1] ** 2]
print(
    certify_nonnegative(
        motzkin, 2, bound=Fraction(-1, 1000), inequalities=ball, order=4
    ).verify()
)
```

```text
no certificate on the whole plane
True
```

## 3. Probabilities from moments alone

A measured load has mean 100 and standard deviation 5. Nothing else is known. How
likely is a load above 110?

```python
from uncertis.numerics.optimize.polynomial import bound_probability

bound = bound_probability({(1,): 100, (2,): 100**2 + 25}, [lambda x: x[0] - 110])
print(round(bound.value, 6), bound.verify())
```

```text
0.2 True
```

At most one in five, for *every* distribution: this is the inequality of Cantelli. The
function does not know it; it finds the best inequality of its kind for any event and
any number of moments. With skewness zero and the kurtosis of a normal law:

```python
m = {(1,): 0, (2,): 1, (3,): 0, (4,): 3, (5,): 0, (6,): 15}
for order in (1, 2, 3):
    print(2 * order, round(bound_probability(m, [lambda x: x[0] - 3], order=order).value, 5))
```

```text
2 0.1
4 0.02381
6 0.01042
```

The normal law itself gives 0.00135. The difference is the price for not assuming it.
The event may involve several variables, and `support` adds what is known about the
range. If the load is never below 98 or above 130:

```python
known = [lambda x: x[0] - 98, lambda x: 130 - x[0]]
moments = {(1,): 100, (2,): 100**2 + 25}
print(round(bound_probability(moments, [lambda x: x[0] - 110], support=known).value, 4))
```

```text
0.1536
```

## 4. Stability as a theorem

For a polynomial system the search for a Lyapunov function is a problem of the same
kind.

```python
from uncertis.dynamics import find_lyapunov_function, region_of_attraction

def cubic(x):
    return [
        -x[0] ** 3 - x[0] * x[2] ** 2,
        -x[1] - x[0] ** 2 * x[1],
        -4 * x[2] + 3 * x[0] ** 2 * x[2],
    ]

stable = find_lyapunov_function(cubic, 3)
print(stable.is_global, stable.verify())
```

```text
True True
```

The linearization of this system has an eigenvalue zero, so that it decides nothing.
The certificate proves that every solution tends to the origin.

Often stability holds near the equilibrium only. How large a disturbance does the
system survive?

```python
def oscillator(x):
    return [-x[1], x[0] + (x[0] ** 2 - 1) * x[1]]

basin = region_of_attraction(oscillator, 2)
print(basin.certificate.function)
print(float(basin.level) > 2.3, basin.verify())
print(basin.contains([1.0, 0.5]), basin.contains([2.0, 0.0]))
```

```text
Polynomial(x1^2 - x0*x1 + 1.5*x0^2)
True True
True False
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/certified-attraction-region-dark.png"><img alt="Proved region of attraction inside the unstable limit cycle of the Van der Pol oscillator in backward time, with solutions that end at the origin" src="../images/guides/certified-attraction-region.png"></picture>

*The proved region, where the function is at most 2.302, inside the true region of
attraction, which is bounded by an unstable cycle. It covers 47 per cent of the area. The
proof promises convergence from every point of the shaded region. It says nothing about
the points between the two curves.*

## 5. Conic programs

The solver behind these results is available as well. The smallest circle around
three points is a second-order cone program: minimize the radius `r` with
`|p_i - c| <= r`.

```python
import math
from uncertis.numerics.optimize import Cone, solve_conic

points = [(0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(3) / 2)]
matrix, right = [], []
for a, b in points:
    matrix += [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    right += [0.0, -a, -b]
circle = solve_conic([1, 0, 0], matrix, right, [Cone("second_order", 3)] * 3)
print(circle.status, round(circle.value, 6), round(1 / math.sqrt(3), 6))
```

```text
optimal 0.57735 0.57735
```

An infeasible problem is not an error. The status says so, and the multipliers are a
certificate:

```python
from uncertis.numerics.optimize import solve_linear_program

wrong = solve_linear_program(
    [1.0, 1.0], upper=[[1.0, 1.0], [-1.0, -1.0]], upper_level=[1.0, -2.0]
)
print(wrong.status, [round(v, 6) for v in wrong.cone_multipliers])
```

```text
primal_infeasible [1.0, 1.0]
```

The first inequality plus the second one reads `0 <= -1`.

## Common pitfalls

- **An unbounded set.** Convergence is guaranteed on bounded sets that contain a ball
  or box among their inequalities. Rosenbrock's function on the whole plane is
  minimized correctly but gets no certificate.
- **Badly scaled variables.** Moments of degree six of a variable near 1000 reach
  `1e18`. The sizes of the variables are therefore read from the coefficients. A
  variable without a pure power, such as `y` in `x^2 y^2 - x y`, gives no size; then
  give typical ones by `scale`.
- **Decimal numbers.** `0.1` enters with its exact binary value. A theorem about one
  tenth needs `Fraction(1, 10)`.
- **Size.** The number of monomials grows like a binomial coefficient. Six variables of
  degree four are the practical limit in plain Python.
- **Estimated moments.** A bound from sample moments is a statement about
  distributions with exactly these moments.
