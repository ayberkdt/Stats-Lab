# Nonlinear Dynamics

What does a system do in the long run, and when does that change? This guide
covers `uncertis.dynamics`: Lyapunov exponents, equilibria and periodic orbits,
their dependence on parameters, invariant manifolds and transport. The last
section applies it to the restricted three-body problem.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-DYN-LYAP-001] to [EQ-DYN-FTLE-002] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0620](../adr/ADR-0620-dynamics-from-one-recorded-program.md). The usual
textbooks are [REF-KUZNETSOV-2004] and [REF-GUCKENHEIMER-HOLMES-1983].

## 1. One record of the system

A `TaylorFlow` records the equations once. Everything below takes this record:
the solution, its derivative with respect to the initial state, and the higher
derivatives of normal forms come from it without a difference quotient.

```python
from uncertis.numerics import TaylorFlow

def lorenz(t, x):
    return (
        10 * (x[1] - x[0]),
        x[0] * (28 - x[2]) - x[1],
        x[0] * x[1] - 8 * x[2] / 3,
    )

flow = TaylorFlow(lorenz, 3)
run = flow.integrate([1.0, 1.0, 1.0], 2.0, derivative=True)
print([round(v, 10) for v in run.final], run.step_count)
```

```text
[-8.1734999322, -9.5620236868, 24.6207020497] 65
```

The function uses operators and `uncertis.numerics.admath` only; a branch on the
state is refused when it is recorded.

## 2. Is it chaotic?

Lyapunov exponents are the mean growth rates of small perturbations. The
standard error comes from the scatter between blocks of the run.

```python
from uncertis.dynamics import lyapunov_spectrum

spectrum = lyapunov_spectrum(flow, [1.0, 1.0, 1.0], 100.0, transient=20.0)
first, second, third = spectrum.exponents
print(first - 3 * spectrum.standard_errors[0] > 0)
print(abs(second) < 3 * spectrum.standard_errors[1])
print(round(first + second + third, 10), round(-41 / 3, 10))
print(round(spectrum.kaplan_yorke_dimension, 1))
```

```text
True
True
-13.6666666667 -13.6666666667
2.1
```

The sum is the divergence of the equations. It holds exactly for every run,
which makes it a check of the computation and not of the attractor.

## 3. Equilibria and their bifurcations

`continue_equilibria` follows an equilibrium by arc length, so a fold is an
ordinary point for it. Special points are located, not only noticed.

```python
from uncertis.dynamics import continue_equilibria

def brusselator(x, b, a=1.5):
    rate = x[0] ** 2 * x[1]
    return (a - (b + 1) * x[0] + rate, b * x[0] - rate)

branch = continue_equilibria(
    brusselator, [1.5, 1 / 1.5], 1.0, parameter_range=(0.5, 5.0)
)
for point in branch.bifurcations:
    print(point.kind, round(point.equilibrium.parameter, 10), round(point.frequency, 10))
    print("coefficient", round(point.coefficient, 6))
```

```text
hopf 3.25 1.5
coefficient -0.257576
```

At a Hopf point an equilibrium loses its stability to an oscillation. The
coefficient is negative, so the bifurcation is supercritical: small stable
orbits exist beyond `b = 3.25`. `orbit_from_hopf` finds one, and
`continue_periodic_orbits` follows the family from there.

```python
from uncertis.dynamics import continue_periodic_orbits, orbit_from_hopf

cycle_flow = TaylorFlow(
    lambda t, x, p: brusselator(x, p[0]), 2, parameters=1
)
orbit = orbit_from_hopf(cycle_flow, branch.bifurcations[0], 0.05)
print(round(orbit.parameters[0], 5), round(orbit.period, 5), orbit.stable)
family = continue_periodic_orbits(cycle_flow, orbit, parameter_range=(3.0, 4.0))
last = family.orbits[-1]
print(last.stable, last.period > 1.05 * orbit.period, family.bifurcations)
```

```text
3.25054 4.18913 True
True True ()
```

A pair of folds, period doublings or the birth of a torus would appear in
`family.bifurcations`; `OrbitBifurcation.doubled_guess` starts the orbit of twice
the period.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/dynamics-hopf-family-dark.png"><img alt="Equilibrium of the Brusselator and the smallest and largest values of its periodic orbits against the parameter b" src="../images/guides/dynamics-hopf-family.png"></picture>

*Rest and oscillation of the reaction. The equilibrium loses its stability at b = 3.25,
where the family of orbits begins with the amplitude zero. At b = 4 the concentration
already swings between 0.6 and 4.1. Both curves come from continuation and not from long
simulations, so the unstable equilibrium is found as well.*

## 4. Invariant manifolds

The solutions that run into a saddle form its stable manifold. Near the saddle it
is computed as a polynomial on which the flow is linear; the defect of that
statement is the error. For the pendulum the exact manifold has the energy one:

```python
import math
from uncertis.dynamics import parameterize_manifold
from uncertis.numerics import admath

chart = parameterize_manifold(
    lambda x: (x[1], -admath.sin(x[0])), [math.pi, 0.0], stable=True, order=15
)
x, v = chart.point([1.0])
print(round(abs(x - math.pi), 3), abs(0.5 * v * v - math.cos(x) - 1.0) < 1e-12)
print(chart.defect([1.0]) < 1e-11)
```

```text
0.629 True
True
```

The chart reaches 0.57 rad from the saddle with twelve digits. A start from the
eigenvector alone would have to stay within `1e-6` for that.

## 5. Transport

The finite-time Lyapunov exponent measures how much the neighbourhood of a point
is stretched. Its ridges separate regions with a different future. For the
pendulum that is the separatrix `v = 2 cos(x/2)` between swinging and turning.

```python
from uncertis.dynamics import ftle_field

pendulum = TaylorFlow(lambda t, x: (x[1], -admath.sin(x[0])), 2)
grid_x = [-1.0 + 0.1 * k for k in range(21)]
grid_y = [1.4 + 0.05 * k for k in range(17)]
field = ftle_field(pendulum, grid_x, grid_y, 8.0)
ridge = field.ridges(level=0.55)
worst = max(abs(y - 2 * math.cos(x / 2)) for x, y, _ in ridge)
print(len(ridge) > 12, worst < 0.05)
```

```text
True True
```

With NumPy installed, `batch=True` integrates all grid points together, about
twenty times faster. A ridge is a candidate for a barrier, not a proof:
[REF-HALLER-2015] shows where the criterion fails.

## 6. The restricted three-body problem

`ThreeBodyProblem` holds the equations of a small body in the turning frame of two
large ones. Its families of periodic orbits need no starting values from the
literature: planar orbits grow out of the linear motion at a Lagrange point, and
the halo orbits branch off where the planar family loses its stability out of the
plane.

```python
from uncertis.engineering.aerospace import ThreeBodyProblem

earth_moon = ThreeBodyProblem(0.012150585609624)
for point in earth_moon.lagrange_points()[:4]:
    x, y, _ = point.position
    print(point.name, round(x, 8), round(y, 8), point.linearly_stable)

halos = earth_moon.halo_family(2, max_points=6)
first, last = halos.orbits[0], halos.orbits[-1]
print(round(earth_moon.jacobi_constant(first.state), 3), round(first.period, 2))
print(last.state[2] > 0.02, last.closure < 1e-9)
print("unstable:", round(max(abs(m) for m in last.multipliers)) > 1000)
```

```text
L1 0.83691513 0.0 False
L2 1.15568217 0.0 False
L3 -1.00506265 0.0 False
L4 0.48784941 0.8660254 True
3.152 3.42
True True
unstable: True
```

The largest multiplier says that an error grows by a factor of more than a
thousand in one revolution of fifteen days. `manifold_seeds` starts the tubes of
solutions that leave or approach such an orbit. Whether an orbit found here
*exists* can be proved with
[`uncertis.numerics.verified`](verified-numerics.md).

## Common pitfalls

- A run that looks chaotic for a while may settle later. Compare exponents of a
  run and of one twice as long.
- Orbits, equilibria and manifolds are found in any units, such as metres and seconds,
  because every state is measured by its own size. Only the step of a continuation
  has a unit. Give `scale` there when states, period and parameter differ by orders
  of magnitude.
- Two events of the same kind within one step are found only if the test function is
  visibly small beside them. Reduce `max_step` where the family has more structure
  than that.
- A periodic orbit found with a guess of twice the period may be the simple orbit
  run through twice. Check the state after half of the period.
- Multipliers below about `1e-14` times the largest one are rounding errors.
  Integrate backward for the strongly stable directions.
