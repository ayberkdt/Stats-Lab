# Geometric Integration

A satellite, a molecule and a robot arm are mechanical systems. Their energy,
momentum and constraints obey exact laws, and an integrator can keep these laws.
This guide covers `uncertis.dynamics.geometric`: which method fits which problem,
what its remaining error does, and how to get nonlinear frequencies without
integrating at all.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-GEO-SYM-001] to [EQ-GEO-NF-001] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0621](../adr/ADR-0621-integrators-that-keep-the-structure.md). The standard
textbook is [REF-HAIRER-LUBICH-WANNER-2006].

## 1. Which method?

| Problem | Function | What is exact |
| --- | --- | --- |
| `H = T(p) + V(q)`, long time | `integrate_symplectic` | symplectic form, linear momenta |
| any Hamiltonian, or quadratic invariants | `integrate_gauss` | symplectic form, quadratic invariants |
| Lagrangian, constraints, friction | `VariationalIntegrator` | constraints, momenta of symmetries |
| rigid body | `RigidBody.integrate` | rotation, momentum in space |
| `Y' = A(t, Y) Y` on a group | `integrate_on_group` | the group |
| linear `Y' = A(t) Y` | `magnus_propagator` | determinant, unitarity |
| short time, highest accuracy | `uncertis.numerics.TaylorFlow` | nothing; error `1e-15` |

## 2. A bounded energy error

A Kepler orbit with the eccentricity 0.3 runs for 1000 revolutions with 100 steps
each. The explicit Verlet method needs one force per step.

```python
import math
from uncertis.numerics import admath
from uncertis.dynamics.geometric import HamiltonianSystem, integrate_symplectic

kepler = HamiltonianSystem(
    lambda q, p: (p[0] ** 2 + p[1] ** 2) / 2 - 1 / admath.hypot(q[0], q[1]), 2
)
q0, p0 = [0.7, 0.0], [0.0, math.sqrt(1.3 / 0.7)]
period = 2 * math.pi
short = integrate_symplectic(
    kepler, q0, p0, step=period / 100, count=100, method="verlet"
)
long = integrate_symplectic(
    kepler, q0, p0, step=period / 100, count=100_000, method="verlet", every=7
)
print(kepler.separable)
print(f"{short.energy_error:.2e} {long.energy_error:.2e}")
```

```text
True
1.08e-03 1.08e-03
```

The error of the energy after 1000 revolutions is that of the first one. The
position is a different matter: its phase error grows with time, for every
method.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/geometric-energy-error-dark.png"><img alt="Relative energy error of a Runge-Kutta, a Verlet and a fourth-order symplectic method over a thousand revolutions of a Kepler orbit, on logarithmic axes" src="../images/guides/geometric-energy-error.png"></picture>

*Largest energy error in each revolution, with 400 forces per revolution for every method.
The error of the Runge-Kutta method grows by the factor 777, to 1.6e-3. The symplectic
method of the same order stays at 1.8e-6, the error of its first revolution.*

`integrate_symplectic` refuses a Hamiltonian that does not separate, for example
in a rotating frame. The Gauss methods take over:

```python
from uncertis.dynamics.geometric import integrate_gauss

rotating = HamiltonianSystem(
    lambda q, p: (p[0] ** 2 + p[1] ** 2) / 2
    + q[1] * p[0]
    - q[0] * p[1]
    - 1 / admath.hypot(q[0], q[1]),
    2,
)
print(rotating.separable)
times, states = integrate_gauss(
    lambda t, z: rotating.field(z), [*q0, *p0], step=period / 60, count=600
)
turn = [z[0] * z[3] - z[1] * z[2] for z in states]
print(max(turn) - min(turn) < 1e-14)
```

```text
False
True
```

## 3. Which system does the method follow?

The Verlet method does not follow the given Hamiltonian, but it follows another
one very closely. `modified_hamiltonian` computes it.

```python
from uncertis.dynamics.geometric import modified_hamiltonian

for steps in (150, 300):
    h = 6.0 / steps
    run = integrate_symplectic(
        kepler, q0, p0, step=h, count=steps, method="verlet"
    )
    nearby = modified_hamiltonian(kepler, step=h, order=4)
    kept = [nearby.energy(q, p) for q, p in zip(run.coordinates, run.momenta)]
    print(steps, f"{run.energy_error:.1e} {max(kept) - min(kept):.1e}")
```

```text
150 4.4e-04 1.0e-09
300 1.1e-04 1.6e-11
```

Halving the step divides the first error by 4 and the second by 64. That is a
practical test: if the modified energy is not kept much better than the energy,
the step is too large for the theory to hold.

## 4. Constraints and friction from a Lagrangian

A pendulum in Cartesian coordinates needs no angle. The constraint is kept at each
grid point, and the multiplier is the impulse in the rod.

```python
from uncertis.dynamics.geometric import VariationalIntegrator

g = 9.81
pendulum = VariationalIntegrator(
    lambda q, v: (v[0] ** 2 + v[1] ** 2) / 2 - g * q[1],
    dimension=2,
    step=0.005,
    constraints=lambda q: [(q[0] ** 2 + q[1] ** 2 - 1) / 2],
)
motion = pendulum.integrate([math.sin(1.0), -math.cos(1.0)], [0.0, 0.0], 2000)
length = [math.hypot(*q) for q in motion.positions]
print(max(abs(v - 1) for v in length) < 1e-14)
print(round(max(m[0] for m in motion.multipliers) / 0.005, 2))
print(round(g * (3 - 2 * math.cos(1.0)), 2))
```

```text
True
18.83
18.83
```

The largest force in the rod agrees with `m g (3 - 2 cos a)`. A force without a
potential is given as `force=lambda q, v: ...`.

## 5. Rotations

A body that spins about its middle axis turns over again and again. The momentum
in space stays where it is.

```python
from uncertis.dynamics.geometric import RigidBody

body = RigidBody((1.0, 2.0, 2.5))
start = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
run = body.integrate(start, [0.01, 1.0, 0.0], step=0.05, count=4000)
space = [
    [sum(a * b for a, b in zip(row, m)) for row in r]
    for r, m in zip(run.attitudes, run.momenta)
]
print(round(min(m[1] for m in run.momenta), 3))
print(max(math.dist(v, space[0]) for v in space) < 1e-11)
```

```text
-1.0
True
```

## 6. Frequencies without integration

Near a stable equilibrium the Birkhoff normal form gives the frequency as a
function of the amplitude. For a pendulum the exact value follows from an
arithmetic-geometric mean, which makes a check possible.

```python
from uncertis.dynamics.geometric import birkhoff_normal_form

swing = HamiltonianSystem(lambda q, p: p[0] ** 2 / 2 - admath.cos(q[0]), 1)
form = birkhoff_normal_form(swing, [0.0, 0.0], degree=8)
print([round(form.coefficients[(k,)], 10) for k in range(5)])
amplitude = 0.5
action = form.actions([amplitude, 0.0])
a, b = 1.0, math.cos(amplitude / 2)
while abs(a - b) > 1e-15:
    a, b = (a + b) / 2, math.sqrt(a * b)
print(round(form.frequency(action)[0], 6), round(a, 6))
```

```text
[-1.0, 1.0, -0.0625, -0.00390625, -0.0006103516]
0.984395 0.984395
```

With two degrees of freedom the same call decides questions that the
linearization leaves open. At the triangular points of the restricted three-body
problem one frequency is negative: the point is no minimum of the energy, and
stability depends on a determinant of the quartic coefficients.

```python
def triangular(mu):
    def energy(q, p):
        r1 = admath.sqrt((q[0] + mu) ** 2 + q[1] ** 2)
        r2 = admath.sqrt((q[0] - 1 + mu) ** 2 + q[1] ** 2)
        kinetic = (p[0] ** 2 + p[1] ** 2) / 2 + q[1] * p[0] - q[0] * p[1]
        return kinetic - (1 - mu) / r1 - mu / r2

    x, y = 0.5 - mu, math.sqrt(3) / 2
    return birkhoff_normal_form(HamiltonianSystem(energy, 2), [x, y, -y, x])

moon = triangular(0.0121505856)
w, c = moon.frequencies, moon.coefficients
print([round(v, 6) for v in w])
print(round(c[2, 0] * w[1] ** 2 - c[1, 1] * w[0] * w[1] + c[0, 2] * w[0] ** 2, 3))
```

```text
[0.954501, -0.298208]
-0.169
```

The determinant is not zero, so for the planar Earth-Moon problem the point is
stable. It vanishes at the mass ratio 0.0109136677, where the quartic terms alone
decide nothing.

## 7. The motion of a cloud of states

An uncertain initial state is a cloud, and its motion bends the cloud. `symplectic_map`
runs the integrator on polynomials instead of numbers and returns the final state as a
function of the initial one:

```python
from uncertis.dynamics.geometric import symplectic_defect, symplectic_map
from uncertis.numerics import flow_expansion, gaussian_moments_of_map

steps = {"step": period / 100, "order": 3}
kept = symplectic_map(kepler, q0, p0, count=300, **steps)
usual = flow_expansion(lambda t, z: kepler.field(z), [*q0, *p0], steps=300, **steps)
print(symplectic_defect(kept) < 1e-12, f"{symplectic_defect(usual.map):.0e}")

variance = 0.001**2
cloud = [[variance if i == j else 0.0 for j in range(4)] for i in range(4)]
moments = gaussian_moments_of_map(kept, cloud)
for degree in (1, 2, 3):
    spread = moments.covariance_by_order[degree]
    print(degree, [round(math.sqrt(spread[i][i]), 4) for i in (0, 1)])
```

```text
True 3e-06
1 [0.001, 0.1891]
2 [0.0278, 0.1891]
3 [0.0278, 0.1839]
```

The flow of a mechanical system preserves the symplectic form. The polynomials of the
Runge-Kutta method lose it slowly, those of `symplectic_map` keep it to rounding. The
second part shows why a polynomial is needed at all. After three revolutions the cloud
is stretched along the orbit and bent with it. The linear map does not see the bending.
It gives a radial spread of 0.001, where a sample of 100,000 orbits from
`integrate_ensemble` has 0.0265. The cubic map gives 0.0278, and along the orbit the same
0.1839 as the sample.

## Common pitfalls

- **A bounded energy error read as an accurate orbit.** The energy says nothing
  about the phase. Compare positions for two steps, or with `TaylorFlow`.
- **A step that changes.** Adapting the step in the usual way destroys the
  property for which the method was chosen.
- **`Y' = A Y` or `Y' = Y A`.** `integrate_on_group` multiplies from the left. The
  attitude with body rates is the other case; use `RigidBody` or integrate the
  transpose.
- **A normal form of a high degree.** The series is asymptotic. Compare two
  degrees at the largest amplitude of interest.
- **A resonance.** The error names the integers. The motion near a resonance is
  not a function of the actions, and no choice of the degree repairs that.
