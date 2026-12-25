# Tensor Calculus

The strain of a shell, the inertia of a body, the metric of a curved surface and the
electromagnetic field are tensors. In curvilinear coordinates their components change
from place to place even if nothing physical does, and ordinary derivatives of these
components have no meaning of their own. This guide covers `uncertis.numerics.geometry`:
tensors that know their coordinates, derivatives that do not depend on them, curvature,
differential forms, and geodesics.

A word on names: these tensors are geometric objects. Tables with many indices, which are
also called tensors, are the subject of [Tensor trains](tensor-trains.md) and
[Computing with tensor trains](tensor-computing.md).

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-GEO-TENSOR-001] to [EQ-GEO-GEODESIC-003] in the
[equation registry](../equation-registry.md), decisions in
[ADR-0635](../adr/ADR-0635-geometric-tensors-from-power-series.md). The textbooks are
[REF-LEE-2012] and [REF-LEE-2018], and [REF-WALD-1984] for space and time.

## 1. Vector analysis in any coordinates

A `CoordinateMap` gives the old coordinates as functions of the new ones. The metric of
the new coordinates follows from it, and with the metric the gradient, the divergence and
the Laplacian.

```python
from uncertis.numerics import admath
from uncertis.numerics.geometry import Metric, scalar_field, spherical_map

space = Metric.induced(spherical_map())
r, theta, phi = space.chart.coordinates
potential = scalar_field(space.chart, lambda x: 1 / x[0])
point = (2.0, 0.8, 0.1)
print(space.chart.name, space.chart.coordinates)
print([round(v, 6) for v in space.gradient(potential).at(point).components])
print(abs(space.laplacian(potential)(point)) < 1e-15)
```

```text
spherical ('r', 'theta', 'phi')
[-0.25, 0.0, 0.0]
True
```

No derivative was written down. The functions are evaluated with power series around the
point, and all derivatives are read from the coefficients. There is no step size to choose.

Components in curvilinear coordinates are not the physical ones. `Metric.size` gives the
length of a vector, whatever the coordinates are.

## 2. Tensors that know where they belong

Every index is an upper one (`u`) or a lower one (`d`). The rule for a change of
coordinates follows from this. Operations without a meaning raise an error.

```python
from uncertis.numerics.geometry import tensor

change = spherical_map()
velocity = tensor(change.source, point, "u", [0.0, 0.5, 0.0])
flat = velocity.transformed(change)
print(flat.chart.name, [round(v, 4) for v in flat.components])
print(round(space.size(velocity), 12))
covector = space.lowered(velocity, 0)
print(covector.indices, [round(v, 12) for v in covector.components])
try:
    velocity + covector
except ValueError as error:
    print(error)
```

```text
Cartesian [0.6932, 0.0696, -0.7174]
1.0
d [0.0, 2.0, 0.0]
a sum of tensors of the kinds 'u' and 'd' has no meaning
```

The covariant derivative of a field is `Metric.covariant_derivative`. It has one more
lower index, at the end. The Christoffel symbols are available too, but as an object of
their own: they are no tensor, and `ConnectionCoefficients.transformed` uses their own rule.

## 3. Curvature without rounding

If the metric is a rational function and the point is given with fractions, all results
are exact. The example is the space around a rotating black hole with the coordinate
`u = cos(theta)`. In empty space the Ricci tensor must be zero.

```python
from fractions import Fraction
from uncertis.numerics.geometry import Chart

mass, spin = Fraction(1), Fraction(3, 5)

def kerr(x):
    t, r, u, phi = x
    side, sigma = 1 - u * u, r * r + spin**2 * u * u
    turn = -2 * mass * spin * r * side / sigma
    around = r * r + spin**2 + 2 * mass * spin**2 * r * side / sigma
    return [
        [2 * mass * r / sigma - 1, 0, 0, turn],
        [0, sigma / (r * r - 2 * mass * r + spin**2), 0, 0],
        [0, 0, sigma / side, 0],
        [turn, 0, 0, around * side],
    ]

hole = Metric(Chart("black hole", ("t", "r", "u", "phi")), kerr)
place = (Fraction(0), Fraction(5), Fraction(1, 3), Fraction(0))
curvature = hole.riemann.at(place)
print(hole.signature(place), set(hole.ricci.at(place).components))
print(round(float(hole.inner(curvature, curvature)), 12))
```

```text
(3, 1) {Fraction(0, 1)}
0.002969765917
```

The last number is the square of the curvature. It agrees with the closed form of
[REF-HENRY-2000] in every digit, because it is computed as a fraction.

The sign conventions of the curvature tensor differ between books. The ones used here are
stated at the top of `uncertis.numerics.geometry.metrics`; a sphere has a positive scalar
curvature.

```python
torus = Metric(
    Chart("torus", ("u", "v")),
    lambda x: [[(2 + admath.cos(x[1])) ** 2, 0], [0, 1]],
)
print([round(torus.scalar_curvature((0.0, v)) / 2, 4) for v in (0.0, 1.5, 3.0)])
```

```text
[0.3333, 0.0342, -0.9802]
```

## 4. Differential forms

Forms are the objects under an integral sign. A form of the degree one is integrated along
curves, one of the degree two over surfaces. The exterior derivative connects both by the
theorem of Stokes, and no metric is needed.

```python
from uncertis.numerics.geometry import CoordinateMap, DifferentialForm, cartesian

room = cartesian(3)
work = DifferentialForm(room, 1, lambda x: [-x[1], x[0], x[2] ** 2])
print(work.derivative().components((0.3, 0.1, 0.0)))

# A dome over the unit disk, and its edge.
dome = CoordinateMap(
    Chart("dome", ("s", "a")),
    room,
    lambda x: [x[0] * admath.cos(x[1]), x[0] * admath.sin(x[1]), 1 - x[0] ** 2],
)
edge = CoordinateMap(
    Chart("edge", ("a",)), room, lambda x: [admath.cos(x[0]), admath.sin(x[0]), 0]
)
turn = 2 * 3.141592653589793
flux = work.derivative().integral(dome, [(0.0, 1.0), (0.0, turn)])
circulation = work.integral(edge, [(0.0, turn)])
print(round(flux.value, 10), round(circulation.value, 10), flux.error < 1e-12)
```

```text
{(0, 1): 2.0, (0, 2): 0.0, (1, 2): 0.0}
6.2831853072 6.2831853072 True
```

`flux.error` is the difference to a rule with fewer points. It is an estimate, not a
bound.

With a metric there is also the Hodge dual, `Metric.hodge`, and the adjoint of the
derivative, `Metric.codifferential`. The equations of Maxwell in any coordinates are
`F.derivative()` equal to zero and `metric.codifferential(F)` equal to the current.

## 5. Geodesics

A `GeodesicFlow` records the equation of the geodesics of a metric. The surface of the
earth is close to an ellipsoid; the metric follows from the map into space.

```python
import math
from uncertis.numerics.geometry import GeodesicFlow

axis, flattening = 6378137.0, 1 / 298.257223563
square = flattening * (2 - flattening)

def place_on_earth(x):
    n = 1 / admath.sqrt(1 - square * admath.sin(x[0]) ** 2)
    return [
        n * admath.cos(x[0]) * admath.cos(x[1]),
        n * admath.cos(x[0]) * admath.sin(x[1]),
        n * (1 - square) * admath.sin(x[0]),
    ]

earth = Metric.induced(
    CoordinateMap(Chart("geodetic", ("latitude", "longitude")), room, place_on_earth)
)
routes = GeodesicFlow(earth)
new_york, london = (tuple(map(math.radians, p)) for p in ((40.6, -73.8), (51.6, -0.5)))
route = routes.logarithm(new_york, london)
print(route.converged, route.iterations, round(route.length * axis, 3))
print([round(math.degrees(v), 3) for v in route.geodesic.at(0.5)])
```

```text
True 6 5551759.4
[52.274, -41.395]
```

The program GeographicLib gives the same length, 5551759.400 m. Half-way the route is
already north of both cities.

`logarithm` solves a problem with two given ends. It finds a geodesic, which need not be
the shortest one: on a sphere the way around the other side is one as well. `converged` and
`residual` say how well the end was reached.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/geodesics-on-a-torus-dark.png"><img alt="Geodesics that leave one point of the outer equator of a torus in seventeen directions, in the angle around the tube against the way along the equator" src="../images/guides/geodesics-on-a-torus.png"></picture>

*Geodesics of a torus from one point of its outer equator. The curvature is positive on the
outer side and brings neighbours together: they meet after 5.44 tube radii, which is
`pi 3^(1/2)`. Beyond this point the equator is no longer the shortest way. On the inner side
the curvature is negative and neighbours part.*

## 6. Parallel transport

A vector that is carried along a closed curve without turning does not come back as it was.
On the unit sphere the angle is the area that the curve encloses. A pendulum of Foucault
shows it: in Paris its plane turns against the ground by 271 degrees in a day, 89 degrees
less than a full turn.

```python
sphere = Metric(
    Chart("sphere", ("theta", "phi")),
    lambda x: [[1.0, 0.0], [0.0, admath.sin(x[0]) ** 2]],
)
colatitude = math.radians(90 - 48.8)  # Paris
south = tensor(sphere.chart, (colatitude, 0.0), "u", [1.0, 0.0])
later = GeodesicFlow(sphere).transport_along(
    south, lambda t: [colatitude + 0.0 * t, t], 2 * math.pi
)
angle = math.degrees(
    math.atan2(later.components[1] * math.sin(colatitude), later.components[0])
)
print(round(angle, 3), round(360 - 360 * math.cos(colatitude), 3))
```

```text
89.131 89.131
```

## Common pitfalls

- **Partial derivatives.** The partial derivatives of the components of a vector are not a
  tensor. Use a covariant derivative, a Lie derivative or an exterior derivative.
- **Axes and poles.** At the axis of spherical coordinates the metric is singular. Choose
  another chart there.
- **Angles.** To cross the line where an angle jumps, give the end of a geodesic with the
  angle beyond the jump, for example `190` degrees and not `-170`.
- **Exact arithmetic.** With fractions, functions such as `sin` raise an error. Choose
  coordinates in which the metric is rational, such as `u = cos(theta)`.
- **Order of the indices.** The derivative index of a covariant derivative is the last one.
  Some books put it first.
