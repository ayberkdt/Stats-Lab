# What a system keeps

An orbit keeps its energy, a rigid body its angular momentum, an epidemic the number of people. Such facts say more about a system than
any single solution: they test a simulation, reduce the number of unknowns and show what a controller cannot change. This
guide shows how to

- find the conserved quantities of a differential equation, and know that none is missing,
- find its symmetries and the Lie algebra that they form,
- find out whether a nonlinear system is a linear one in disguise, and
- use this for means and covariances that are exact.

The tools are in `dynamics.symmetry`. They work with fractions, so their answers are facts about the equations and not fits
to data. The decision is recorded in [ADR-0661](../adr/ADR-0661-exact-algebra-of-systems.md), the derivations in section 34 of the
[derivations](../research/groups-and-operators/derivations.md).

## 1. Conserved quantities

Write the equations as a function, with `admath` for roots, sines and exponentials:

```python
from uncertis.dynamics.symmetry import conserved_quantities, polynomial_system
from uncertis.numerics import admath


def orbit(state):
    x, y, u, v = state
    r = admath.sqrt(x * x + y * y)
    return [u, v, -x / r**3, -y / r**3]


system = polynomial_system(orbit, ["x", "y", "u", "v"])
print(system.definitions[0].text)
print("u' =", system.written(system.rates[2]))
found = conserved_quantities(system, degree=3)
for text in found.written():
    print("conserved:", text)
print("independent:", found.independent)
```

```text
w = (x^2 + y^2)^(-1/2)
u' = -x*w^3
conserved: x*v - y*u
conserved: u^2 + v^2 - 2*w
conserved: x*u*v - y*u^2 + y*w
conserved: x*v^2 - y*u*v - x*w
independent: 3
```

The root became a new variable `w`, and with it the equations are polynomials without any approximation. The first two
quantities are angular momentum and twice the energy. The last two are the components of a vector that points along the
long axis of the ellipse: the orbit does not turn. Four numbers describe a state, and three are conserved, so the shape of
the orbit is fixed and only the position on it changes.

The search is linear algebra for the coefficients of all polynomials of the degree. It finds every conserved quantity of
this form, and it can say that there is no other one:

| System | Degree | Independent quantities found |
|---|---|---|
| One center, in space | 3 | 5: angular momentum, energy and the axis of the orbit |
| Restricted problem of three bodies | 5 | 1: the integral of Jacobi, and no other one |
| Heavy top, general | 4 | 3 |
| Heavy top of Kovalevskaya | 4 | 4: one of them has degree 4 |
| Lattice of Toda, three particles | 3 | 4 |
| Double pendulum | 5 | 1: the energy |
| Predators and prey | 2 | 1, with logarithms |
| Epidemic (S, I, R) | 2 | 2: `S + I + R` and `log S` plus a multiple of `R` |

## 2. A test that energy does not make

Simulations of orbits are often judged by their energy. Compute 40 revolutions with a method that is known for keeping it:

```python
import math

from uncertis.dynamics.geometric import HamiltonianSystem, integrate_symplectic

hamiltonian = HamiltonianSystem(
    lambda q, p: (p[0] ** 2 + p[1] ** 2) / 2 - 1 / admath.sqrt(q[0] ** 2 + q[1] ** 2), 2
)
path = integrate_symplectic(
    hamiltonian, (0.5, 0.0), (0.0, math.sqrt(3.0)), step=math.tau / 100, count=4000,
    method="verlet", every=100,
)
states = [(*q, *p) for q, p in zip(path.coordinates, path.momenta)]
momentum, energy, across, along = found.quantities
start, end = states[0], states[-1]
print(f"energy: {energy(end) / energy(start) - 1:.1%}")
print(f"angular momentum: {momentum(end) / momentum(start) - 1:.1%}")
turn = math.atan2(across(end), along(end)) - math.atan2(across(start), along(start))
print(f"the orbit has turned by {abs(math.degrees(turn)):.0f} degrees")
```

```text
energy: -1.1%
angular momentum: 0.0%
the orbit has turned by 35 degrees
```

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/energy-is-not-enough-dark.png"><img alt="Two ellipses with the same size and shape around one center; the computed one is turned against the true one" src="../images/guides/energy-is-not-enough.png"></picture>

*True orbit and revolution number 40 of a simulation with 100 steps for each revolution. The energy at the end is wrong by 1.1 percent
and the angular momentum not at all, but the ellipse has turned by 35 degrees.*

Energy and angular momentum fix size and shape of the ellipse, not its direction. The other two quantities show the error at
once, without a reference solution.

## 3. Symmetries

A symmetry maps solutions to solutions, possibly with another speed. Those of first degree and all changes of signs are
found in the same way:

```python
from uncertis.dynamics.symmetry import sign_symmetries, symmetries

known = symmetries(system)
for text, scale in zip(known.written(), known.time_scales):
    print(text, "| time scale:", scale)
for item in sign_symmetries(system):
    print(item.signs, "backwards" if item.reverses_time else "")
```

```text
x*d/dx + y*d/dy - 1/2*u*d/du - 1/2*v*d/dv | time scale: 3/2
y*d/dx - x*d/dy + v*d/du - u*d/dv | time scale: 0
(-1, 1, 1, -1) backwards
(1, -1, 1, -1) 
(1, 1, -1, -1) backwards
```

The first line is the third law of Kepler: lengths times `a` and speeds divided by `a^(1/2)` give a solution with times
multiplied by `a^(3/2)`. The second is the rotation. The changes of signs are mirror images. Two of them must be
run through backwards: with every orbit the reflected one is a solution too, and so is the orbit itself in the other
direction.

## 4. The hidden symmetry

For Hamiltonian systems the bracket of two conserved quantities is conserved. With the energy fixed they form a Lie
algebra, and its name says which symmetry the problem really has:

```python
from uncertis.dynamics.symmetry import canonical_bracket, conserved_algebra
from uncertis.numerics.lie import familiar_name


def energy_in_space(state):
    x, y, z, u, v, w = state
    return (u * u + v * v + w * w) / 2 - 1 / admath.sqrt(x * x + y * y + z * z)


bracket = canonical_bracket("xyz", "uvw")
space = conserved_quantities(bracket.system(energy_in_space), 3)
for value, orbit_type in ((-1, "ellipse"), (0, "parabola"), (1, "hyperbola")):
    algebra = conserved_algebra(bracket, space, {energy_in_space: value})
    print(f"{orbit_type}: {familiar_name(algebra)}")
```

```text
ellipse: so(4)
parabola: se(3)
hyperbola: so(3,1)
```

The problem looks as if its only symmetry were the rotations of space, `so(3)`. The larger algebra is the reason why
ellipses close. A small disturbance that breaks it, such as the flattening of a planet, makes orbits turn.

## 5. Nonlinear equations that are linear in disguise

A vehicle runs with constant speed and turns slowly. Its heading comes from a gyro with noise. The position depends
on sine and cosine of a random angle, so a linearized covariance is only good for a short time. But is the system really
nonlinear? Ask for the largest set of functions that obeys a linear equation:

```python
from fractions import Fraction

from uncertis.dynamics.symmetry import closed_observables

vehicle = polynomial_system(
    lambda s: [admath.cos(s[2]), admath.sin(s[2]), Fraction(1, 10)],
    ["x", "y", "h"],
    noise=lambda s: [[0], [0], [Fraction(3, 10)]],
)
closed = closed_observables(vehicle, 2)
print(len(closed), "functions, among them the states:", closed.linearizes)

x, y = (lambda s: s[0]), (lambda s: s[1])
mean = closed.solution([x, y], (0, 0, 0), 10)
spread = closed.covariance([x, y], (0, 0, 0), 10)
print("mean position:", *(round(v.value, 6) for v in mean))
print("standard deviations:", *(round(math.sqrt(spread[k][k].value), 6) for k in (0, 1)))
print("proved to", f"{max(v.error for v in mean):.0e}")
```

```text
20 functions, among them the states: True
mean position: 6.914887 3.443181
standard deviations: 2.771081 3.606554
proved to 2e-15
```

Twenty functions, from `1` and `cos h` to `x^2` and `x sin h`, obey a linear equation without any error. One exponential of a matrix
of fractions gives mean and covariance after any time. No sample was drawn, and nothing was linearized. A
linearization at the planned path would put the mean at 8.4 instead of 6.9, because it ignores that a wandering heading
shortens the way.

Most systems have no such set, and then the answer is that only the constants are closed. For the equations of Lorenz
with the usual numbers this is so up to degree 6. For others one function is left, and it is an exact eigenfunction of the
operator of Koopman:

```python
special = polynomial_system(
    lambda s: [10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 20 * s[2]],
    ["x", "y", "z"],
)
for item in closed_observables(special, 2).eigenfunctions():
    print(f"{special.written(item.polynomial)} grows with the rate {item.rate}")
```

```text
x^2 - 20*z grows with the rate -20
1 grows with the rate 0
```

So all solutions approach the surface `z = x^2/20`, however chaotic they are elsewhere.

## Speed

All examples on this page take a few hundredths of a second in pure Python. The number of monomials decides: the double pendulum with
nine variables and degree 5 has 2,002 of them and takes one second.

## Common pitfalls

- **Rounded parameters.** `0.1` is read as one tenth, but `1 / 3` in Python is not one third. A quantity that needs an exact
  relation between parameters disappears. Pass `Fraction(1, 3)`.
- **No quantity found.** The answer is complete for polynomials of the degree in the variables of the system. Try a higher degree, and
  give factors whose logarithm may occur.
- **A level that matters.** Some quantities exist only for one value of another one. Fix it with
  `system.restricted({quantity: value})`.
- **Noise.** With noise nothing is conserved in the strict sense. `closed_observables` finds functions whose mean value obeys a linear
  equation; the rate zero means that the mean value does not change.
- **Many roots.** Every distance to a center adds a variable and a relation. With more than about six of them the algebra of
  the relations becomes slow, and the call stops with an error.
