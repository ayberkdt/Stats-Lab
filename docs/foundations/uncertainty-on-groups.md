# Uncertain Directions, Attitudes and Poses

An error of 3 degrees in a heading does not make the position of a vehicle uncertain at
first. After a kilometre it does, and the possible positions form a crescent, not an
ellipse. A star sensor gives a direction, which has two degrees of freedom and three
coordinates. An attitude from two such directions has a probability density on a space
where the average of 350 degrees and 10 degrees is 0 degrees.

This guide covers `uncertis.stats.directional`: laws of directions, rotations and poses, the
covariance of a product of uncertain poses, and the combination of several estimates. It goes
on with filters whose state is an attitude or a pose (`uncertis.inverse.filtering`) and with
networks of relative poses (`uncertis.inverse.pose_graphs`).

Every snippet below was executed; the block after it is its exact output, and
`tests/test_documentation_examples.py` runs all of them again. Snippets share one
namespace and run from top to bottom.

Background: [EQ-DIR-VMF-001] to [EQ-DIR-NORMAL-004], [EQ-FILT-GROUP-001] to
[EQ-FILT-INS-003] and [EQ-POSE-SYNC-001] to [EQ-POSE-ADJ-002] in the
[equation registry](../equation-registry.md); decisions in
[ADR-0639](../adr/ADR-0639-laws-on-spheres-and-groups.md),
[ADR-0640](../adr/ADR-0640-filters-on-groups.md) and
[ADR-0641](../adr/ADR-0641-networks-of-poses.md). The groups themselves are the subject of the
[guide on Lie groups](lie-groups.md). The textbooks are [REF-MARDIA-JUPP-1999] for directions
and [REF-BARFOOT-2024] for poses.

## 1. Directions

A von Mises-Fisher law says "near this direction, equally in all directions around it". A
Bingham law gives a direction and its opposite the same density. It describes axes, and
quaternions, whose two signs mean the same attitude.

```python
import math

from uncertis.stats.directional import Bingham, VonMisesFisher

wind = VonMisesFisher((1.0, 0.0, 0.0), 25.0)
print(round(wind.mean_length, 6))
samples = wind.sample(400, seed=1)
again = VonMisesFisher.fit(samples)
print([round(c, 3) for c in again.mean], round(again.concentration, 1))
print(round(wind.log_density((1.0, 0.0, 0.0)), 4))
```

```text
0.96
[1.0, -0.001, 0.023] 24.4
3.912
```

The last number is large although it is a probability density. It says that the density at
the mean is 50 times that of the uniform law. **Every density needs a measure**, and papers
use different ones. Here the measure of a sphere is one, so the uniform law has the density
one. With the area of the sphere as measure, all densities are smaller by the factor
`4 pi`.

```python
crystal = Bingham(((-40.0, 0.0, 0.0), (0.0, -3.0, 0.0), (0.0, 0.0, 0.0)))
print([abs(round(c, 6)) for c in crystal.mode])
print([round(crystal.second_moment()[i][i], 6) for i in range(3)])
rebuilt = Bingham.from_second_moment(crystal.second_moment())
print(f"{crystal.divergence(rebuilt):.0e}")
```

```text
[0.0, 0.0, 1.0]
[0.012699, 0.201684, 0.785617]
4e-15
```

The constant of this law is an integral without a closed form. Common programs replace it
by an approximation with errors of some percent. Here it is computed with 13 digits, for
all concentrations up to `1e8`, and so are the moments and the fit.

## 2. An attitude from measured directions

A star sensor on a satellite sees known directions. Every measured direction changes the
density of the attitude, and the matrix Fisher law keeps its form. Nothing is linearized.

```python
from uncertis.numerics.lie import SO3
from uncertis.stats.directional import MatrixFisher

truth = SO3.exp((0.4, -1.1, 2.0))
stars = [(1.0, 0.0, 0.0), (0.0, 0.6, 0.8)]
law = MatrixFisher.uniform()
total = 0.0
for k, star in enumerate(stars):
    seen = VonMisesFisher(truth.inverse().act(star), 1.0e6).sample(1, seed=k)[0]
    law, evidence = law.with_direction(seen, star, 1.0e6)
    total += evidence
print(f"error {math.degrees(SO3.angle(law.mode, truth)):.3f} degrees")
spread = law.small_angle_covariance()
print([round(math.degrees(math.sqrt(spread[i][i])), 3) for i in range(3)])
```

```text
error 0.087 degrees
[0.057, 0.057, 0.041]
```

With one direction the turn about it stays unknown. The law knows this, and a covariance
matrix could not say it.

```python
one, _ = MatrixFisher.uniform().with_direction((0.0, 0.0, 1.0), (0.0, 0.0, 1.0), 100.0)
try:
    one.small_angle_covariance()
except ValueError as reason:
    print(reason)
quarter = SO3.exp((0.0, 0.0, 0.5 * math.pi))
print(math.isclose(one.log_density(SO3.identity()), one.log_density(quarter)))
```

```text
the law leaves a rotation free
True
```

## 3. Uncertain poses

A `GroupNormal` law is a mean and a covariance of a **small motion in the frame of the
body**: `X = m exp(v)`. This is the right description of an odometer or a gyroscope, whose
errors are motions relative to the vehicle.

```python
from uncertis.numerics.lie import SE2
from uncertis.stats.directional import GroupNormal


def diagonal(*values):
    return tuple(
        tuple(v if i == j else 0.0 for j in range(len(values)))
        for i, v in enumerate(values)
    )


# Vectors are (heading, forward, sideways).
step = GroupNormal(SE2.exp((0.0, 1.0, 0.0)), diagonal(0.03**2, 0.12**2, 0.12**2))
drive = step
for _ in range(99):
    drive = drive.product(step)
place, scatter = drive.image((0.0, 0.0))
print([round(c, 2) for c in place])
print([round(math.sqrt(scatter[i][i]), 2) for i in range(2)])
```

```text
[97.78, 0.0]
[3.84, 17.2]
```

After 100 steps of one metre the vehicle is on average **not** 100 metres away: turning
shortens the way. The standard deviation sideways is about 17 metres. The picture shows why
these two numbers are not a good description.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/bent-cloud-dark.png"><img alt="Crescent-shaped cloud of 1,200 positions after 100 uncertain steps, with an upright ellipse that reaches beyond its outer edge and a bent region that follows it" src="../images/guides/bent-cloud.png"></picture>

*Positions after 100 steps of one metre with errors of 1.7 degrees and 12 centimetres in
each. The ellipse has the right mean and the right covariance. It holds 91 percent of the
simulated positions, but it covers places behind the crescent that are never reached and
misses its horns. The region of the law on the poses follows the crescent. It is an
approximation as well: it was drawn for 90 percent and holds 95 percent.*

`product` has two orders. The second order is the formula of most textbooks. The fourth
order adds the terms that come from the brackets of the group, and a shift of the mean. On
the rotations the truth can be computed with Fourier series, so the errors are known:

```python
from uncertis.numerics.lie import RotationFunction

turns = GroupNormal(SO3.exp((0.3, 0.0, 0.0)), diagonal(0.04, 0.04, 0.09))
other = GroupNormal(SO3.exp((0.0, 0.5, 0.0)), diagonal(0.09, 0.04, 0.04))
scale = 8.0 * math.pi**2  # From the volume to the measure one.
exact = RotationFunction.from_function(
    lambda x: scale * math.exp(turns.log_density(x)), 20
).convolve(
    RotationFunction.from_function(
        lambda x: scale * math.exp(other.log_density(x)), 20
    )
)
for order in (2, 4):
    guess = turns.product(other, order=order)
    moments = exact.expectation(
        lambda x, m=guess.mean: [c * c for c in x.minus(m)], points=26
    )
    errors = [guess.covariance[i][i] / moments[i] - 1.0 for i in range(3)]
    print(order, [f"{100.0 * e:+.1f} %" for e in errors])
```

```text
2 ['+0.9 %', '-0.7 %', '+0.8 %']
4 ['+0.0 %', '-0.0 %', '+0.0 %']
```

The covariances of both orders are estimates for small angles. The fourth order is worth its
price as soon as the standard deviation of an angle exceeds some degrees.

## 4. Several estimates of one pose

`fuse` finds the most likely pose. It also tests whether the estimates can be right
together. This question should come first, because the combined covariance is always small,
even when the estimates contradict each other.

```python
from uncertis.numerics.lie import SE3
from uncertis.stats.directional import fuse

pose = SE3.exp((0.2, -0.4, 1.0, 3.0, 1.0, -2.0))
quality = diagonal(1e-4, 1e-4, 1e-4, 0.01, 0.01, 0.01)
camera = GroupNormal(GroupNormal(pose, quality).sample(1, seed=3)[0], quality)
radar = GroupNormal(GroupNormal(pose, quality).sample(1, seed=4)[0], quality)
together = fuse([camera, radar])
print(round(together.statistic, 2), together.degrees_of_freedom)
print(f"p = {together.p_value:.2f}")
biased = GroupNormal(radar.mean.plus((0.0, 0.0, 0.08, 0.0, 0.0, 0.0)), quality)
print(f"p = {fuse([camera, biased]).p_value:.1e}")
```

```text
1.56 6
p = 0.96
p = 1.5e-06
```

## 5. Filters for attitudes and poses

A filter follows a state over time. Here the state is an element of a group, the transition
is written with the operations of the group, and each sensor is a function of the state. All
derivatives are computed by the program.

A satellite has a gyroscope and a star sensor that sees two stars:

```python
from uncertis.inverse.filtering import GroupModel, GroupSensor, group_kalman_filter

STARS = ((1.0, 0.0, 0.0), (0.0, 0.6, 0.8))


def star_sensor(attitude):
    inside = attitude.inverse()
    return [c for star in STARS for c in inside.act(star)]


noise = diagonal(*(1e-6,) * 6)
model = GroupModel(
    initial=GroupNormal(SO3.identity(), diagonal(0.3, 0.3, 0.3)),
    transition=lambda attitude, turn: attitude.plus(turn),
    process_covariance=diagonal(1e-8, 1e-8, 1e-8),
    sensors={"stars": GroupSensor(star_sensor, noise, frame="base")},
)
truth = SO3.exp((0.5, -0.4, 0.3))
turn = (0.01, 0.0, 0.02)
readings = []
for k in range(20):
    truth = truth.plus(turn)
    # The sensor works in every fifth step.
    readings.append({"stars": star_sensor(truth)} if k % 5 == 4 else {})
run = group_kalman_filter(model, readings, [turn] * 20)
print(f"{math.degrees(SO3.angle(run.filtered[4].mean, truth)):.1f} degrees before")
last = run.filtered[-1]
print(f"{math.degrees(SO3.angle(last.mean, truth)):.4f} degrees at the end")
print(f"{math.degrees(math.sqrt(last.covariance[0][0])):.4f} degrees claimed")
```

```text
56.6 degrees before
0.0000 degrees at the end
0.0309 degrees claimed
```

**The frame of a sensor is the only new decision.** Ask which motions the sensor cannot see.
A star sensor does not notice a turn of the base frame about the direction of a star, so its
frame is `"base"`. A satellite receiver that gives a position does not notice a turn of the
vehicle about its antenna, so its frame is `"body"`. The filter keeps the covariance of the
unseen directions constant in this frame.

What happens with the wrong choice can be measured. For three readings of one direction and a
wide law before, the distance from the exact law (divergence of Kullback and Leibler) was
0.006 with the right frame and 0.057 with the wrong one
([ADR-0640](../adr/ADR-0640-filters-on-groups.md)).

The same effect makes a well-known failure of navigation. A vehicle drives in a circle and
measures landmarks whose positions are unknown. Nothing in these measurements says where
north is. The usual filter, with a pose and a list of points as its state, nevertheless
becomes more and more certain about its heading.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/invented-heading-dark.png"><img alt="Uncertainty of a heading against the number of steps: the usual filter claims a falling value, the filter on the group a constant one, and the real error stays near the constant one" src="../images/guides/invented-heading.png"></picture>

*Heading of a vehicle that starts with an error of 5 degrees and measures four unknown
landmarks from the inside of a circle. After 60 steps the usual filter claims 3.0 degrees,
but its real error is 5.7 degrees. The filter on the group claims 5.1 degrees, the value at
the start: nothing has measured the heading.*

The remedy is the state: `PlanarMotions(k)` and `SpatialMotions(k)` hold one rotation with
several positions, here those of the vehicle and of the landmarks. In this group a common turn
of everything is one direction, and the filter leaves it alone.

`group_unscented_filter` needs no derivatives, `group_particle_filter` follows laws with
several modes, and `group_smoother` returns the laws of all states given all readings.

## 6. Navigation with gyroscopes and accelerometers

The step of attitude, velocity and position under a constant rate and a constant force has a
closed form, so long steps lose no accuracy. Hundreds of readings are combined into one
increment, which does not depend on the state.

```python
from uncertis.inverse.filtering import InertialIncrement, inertial_model
from uncertis.numerics.lie import SE23

gravity = (0.0, 0.0, -9.81)
rate_noise, force_noise = diagonal(*(1e-6,) * 3), diagonal(*(1e-4,) * 3)
increment = InertialIncrement.start()
for _ in range(200):
    increment = increment.with_reading(
        (0.0, 0.0, 0.1), (1.0, 0.0, 9.81), 0.005, rate_noise, force_noise
    )
start = SE23.identity()
after = increment.applied(start, gravity)
print([round(c, 4) for c in after.data[4:7]], [round(c, 4) for c in after.data[7:]])
print([f"{math.sqrt(increment.covariance[i][i]):.1e}" for i in (0, 3, 6)])
```

```text
[0.9983, 0.05, -0.0] [0.4996, 0.0167, -0.0]
['7.1e-05', '8.1e-04', '4.4e-04']
```

`inertial_model` makes a model for the filter from such increments, with the biases of the
sensors as part of the state if wanted. The other sensors are added as above:

```python
receiver = GroupSensor(lambda x: x.data[7:10], diagonal(0.25, 0.25, 0.25), "body")
flight = inertial_model(
    GroupNormal(start, diagonal(*(0.01,) * 3, *(0.1,) * 3, *(1.0,) * 3)),
    {"position": receiver},
    gravity,
)
path = group_kalman_filter(flight, [{"position": after.data[7:]}], [increment])
sizes = [path.filtered[k].covariance[6][6] ** 0.5 for k in (0, 1)]
print([round(v, 2) for v in sizes])
```

```text
[1.0, 0.46]
```

## 7. Networks of relative poses

Cameras that see each other, a robot that returns to a known place, satellites that measure
their relative attitudes: all links are relative, and the absolute poses are wanted. The
function to be minimized has many local minima. `synchronize` returns the minimum with a
**proof**: a number below which the cost cannot fall for any poses.

```python
import random

from uncertis.inverse.pose_graphs import GroupLink, RelativePose, adjust_poses, synchronize

rng = random.Random(4)
places = [SE3.identity()] + [SE3.random(k, 3.0) for k in range(9)]
pairs = [(k, k + 1) for k in range(9)] + [(0, 5), (2, 7), (3, 9), (1, 8)]
links = []
for a, b in pairs:
    seen = places[a].between(places[b])
    error = [rng.gauss(0.0, s) for s in (*(0.2,) * 3, *(0.1,) * 3)]
    links.append(RelativePose(a, b, seen.plus(error), 0.2, 0.1))
best = synchronize(links)
print(f"cost {best.cost:.4f}, no poses are below {best.lower_bound:.4f}")
print(best.is_optimal(), f"{math.degrees(best.radius):.2f} degrees")
print(best.degrees_of_freedom, f"p = {best.p_value:.2f}")
```

```text
cost 13.6709, no poses are below 13.6708
True 0.16 degrees
24 p = 0.95
```

The radius says that every other solution with this cost has the same attitudes up to that
angle. With very large errors the proof can fail. Then `gap` says how much could still be
won.

The proof needs errors of the same size in all directions. For full covariances, prior laws
or wrong links there is `adjust_poses`, which works for every group and gives the laws of the
results:

```python
quality = diagonal(*(0.04,) * 3, *(0.01,) * 3)
network = [GroupLink(m.first, m.second, GroupNormal(m.measured, quality)) for m in links]
result = adjust_poses(network)
print(round(result.statistic, 1), result.degrees_of_freedom, result.converged)
near, far = result.relative(8, 9), result.law(9)
print([round(math.degrees(math.sqrt(x.covariance[0][0])), 1) for x in (near, far)])
network[10] = GroupLink(2, 7, GroupNormal(SE3.random(77, 3.0), quality))
print(adjust_poses(network).p_value < 1e-6)
again = adjust_poses(network, outliers=3.0)
print(min(range(13), key=lambda k: again.weights[k]), f"{min(again.weights):.4f}")
```

```text
13.8 24 True
[9.1, 11.1]
True
10 0.0097
```

The last lines replace one link by nonsense. The test notices it, and with `outliers` the
wrong link is found and loses its weight.

## Common pitfalls

- **The frame of the error.** Some papers write `X = exp(v) m`. `base_covariance` returns
  the covariance of that vector. For poses far from the origin the two matrices look very
  different although they describe the same law.
- **The order of the coordinates.** Rotations come first here. Other programs put
  positions first.
- **Densities of different measures.** See section 1. Ratios of densities on the same space
  do not depend on the measure, so Bayes' rule is safe.
- **Large angles.** A normal law of a small motion loses its meaning when the angles are
  near half a turn. For rotations use the matrix Fisher law or a Fourier series.
- **The wrong frame of a sensor.** The filter still runs, but its covariances are too small.
  Check with `normalized_errors` and `nees_test` on simulated runs.
- **Missing readings.** A reading that is `nan` is refused. Leave its name out of the step
  instead: the filter then only predicts.
- **Wide laws.** The filters describe every law by a mean and a covariance. With an initial
  error of 20 degrees in each axis and positions as the only aid, the normalized errors of
  the inertial filter grow to twice their expected value.
- **Averages of quaternion components.** The two signs of a quaternion cancel each other.
  `MatrixFisher.fit` and `GroupNormal.fit` have no such problem.
