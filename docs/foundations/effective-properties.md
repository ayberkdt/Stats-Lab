# What a Mixture Conducts

A resin with metal fibres, a porous filter, a wall of layers: from far away each behaves like one homogeneous material. Its
conductivity is not the mean value of the parts, and handbooks give several mixing rules that differ by a factor of two and more.
This guide shows how to

- get the effective conductivity, stiffness or diffusion between two bounds that hold for every grid,
- see how good a mixing rule is,
- treat random mixtures, and find how large a piece has to be until it stands for the material, and
- get the diffusion of a particle in a periodic potential from the same calculation.

The function is `effective_property` in `numerics.pde`. The decision is recorded in
[ADR-0664](../adr/ADR-0664-effective-properties-between-two-bounds.md), the derivations in section 37 of the
[derivations](../research/groups-and-operators/derivations.md).

## 1. Fibres in a resin

Give one period of the medium as a picture. Here a fibre conducts twenty times as well as the resin, and heat flows across
the fibres:

```python
import math

from uncertis.numerics.pde import effective_property


def fibre(share, pixels=48, fibre=20.0):
    radius = math.sqrt(share / math.pi)
    centers = [(k + 0.5) / pixels - 0.5 for k in range(pixels)]
    return [[fibre if math.hypot(x, y) < radius else 1.0 for y in centers]
            for x in centers]


print("share  harmonic   lower   upper   mean")
for share in (0.1, 0.3, 0.5, 0.7):
    found = effective_property(fibre(share))
    low, high = found.along([1.0, 0.0])
    print(f"{share:5.1f} {found.harmonic[0]:9.2f} {low:7.2f} {high:7.2f} {found.mean[1]:6.2f}")
```

```text
share  harmonic   lower   upper   mean
  0.1      1.11    1.20    1.21   2.91
  0.3      1.40    1.75    1.77   6.67
  0.5      1.92    2.73    2.77  10.57
  0.7      3.03    5.54    5.67  14.39
```

The harmonic and the arithmetic mean are bounds as well, but useless ones: at 50 % they differ by a factor of five. The calculated
bounds differ by one or two percent. They are not estimates of an error; the true value of this picture is between them.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/mixing-rules-dark.png"><img alt="Conductivity across fibres against their share: the band of the mean values is wide, the calculated bounds form one narrow curve, and Maxwell's rule follows it only for small shares" src="../images/guides/mixing-rules.png"></picture>

*Effective conductivity across fibres that conduct 20 times as well as the resin. The calculated bounds are at most 2 % apart.
Maxwell's rule is 1 % too low for 30 % fibres and 16 % too low for 70 %.*

Why two bounds are possible: the material distributes the heat so that the dissipation is as small as possible. Any guess of the
temperature has a dissipation that is too large, which gives an upper bound. A guess of the heat flux that loses nothing
gives a lower bound in the same way ([EQ-PDE-PERIOD-001]). The guesses come from two small systems of equations on the grid, and
their energies are integrated exactly. If the equations are solved badly, the bounds move apart, but they stay bounds.

## 2. Refine until the bounds are good enough

Each pixel can be divided into cells. Where materials meet in a corner, the flux is infinite there, and many cells are needed:

```python
board = [[1.0, 10.0], [10.0, 1.0]]
for cells in (4, 16, 64):
    low, high = effective_property(board, cells).along([1.0, 0.0])
    print(f"{2 * cells:4d} cells: {low:.3f} to {high:.3f}")
print(f"exact: {math.sqrt(10.0):.3f}")
```

```text
   8 cells: 2.675 to 3.738
  32 cells: 2.989 to 3.345
 128 cells: 3.102 to 3.223
exact: 3.162
```

For a checkerboard the exact value is known, the root of the product. A smooth medium is given as a function. The function is then
enclosed on every cell, so that its values between the points are inside of the bounds too:

```python
from uncertis.numerics import admath


def wood(x):
    rings = admath.sin(2.0 * math.pi * (x[0] + 2.0 * x[1]))
    return admath.exp(0.8 * rings)


found = effective_property(wood, 48)
low, high = found.along([1.0, 2.0])
print(f"across the rings: {low:.3f} to {high:.3f}")
low, high = found.along([2.0, -1.0])
print(f"along the rings:  {low:.3f} to {high:.3f}")
```

```text
across the rings: 0.831 to 0.873
along the rings:  1.126 to 1.185
```

The result is a matrix, because the rings give the material a direction of its own.

## 3. How large a piece stands for the material?

In a random mixture each piece is different. The value of one piece says little; the scatter between pieces says how large a piece
must be:

```python
import random

rng = random.Random(1)
for pixels in (4, 8, 16):
    centers = []
    for _ in range(24):
        piece = [[rng.choice((1.0, 10.0)) for _ in range(pixels)]
                 for _ in range(pixels)]
        low, high = effective_property(piece, 4).along([1.0, 0.0])
        centers.append(0.5 * (low + high))
    mean = math.fsum(centers) / len(centers)
    spread = math.sqrt(math.fsum((c - mean) ** 2 for c in centers) / (len(centers) - 1))
    print(f"{pixels:3d} pixels: mean {mean:.2f}, scatter {100 * spread / mean:.0f} %")
```

```text
  4 pixels: mean 3.16, scatter 29 %
  8 pixels: mean 3.26, scatter 15 %
 16 pixels: mean 3.14, scatter 8 %
```

The scatter falls in proportion to the length of the piece. Two different errors remain and must not be mixed: the gap between the bounds
belongs to the grid, the scatter to the sample. For the mean value over many pieces, `multilevel_monte_carlo` with one, two, four and
eight cells per pixel as levels needs less work than a fine grid for every piece: ten times less in a
[comparison](../research/groups-and-operators/COMPARISONS.md) with pictures of 6 x 6 pixels.

## 4. Diffusion in a potential

A particle that diffuses over a periodic potential is held back in every valley. Over long times it still diffuses, but slower. The
same equation gives the factor, with `exp(-V)` as the coefficient and the potential `V` in units of the temperature:

```python
def valleys(x):
    height = 1.5
    waves = admath.cos(2.0 * math.pi * x[0]) + admath.cos(2.0 * math.pi * x[1])
    return admath.exp(-height * waves)


low, high = effective_property(valleys, 48).per_mean().along([1.0, 0.0])
print(f"diffusion relative to a flat potential: {low:.3f} to {high:.3f}")
```

```text
diffusion relative to a flat potential: 0.354 to 0.377
```

For this potential the variables are separate, and the exact factor `0.369` follows from the formula of Lifson and Jackson for one
variable, `1 / (<exp(V)> <exp(-V)>)`. For potentials that couple the variables no formula exists, and the bounds are the answer.

## Common pitfalls

- **The picture is the medium.** A fibre with 48 pixels across is a polygon with steps. The bounds are for this polygon; compare two
  resolutions of the picture if the shape is round.
- **One period is one sample.** The bounds of one random piece say nothing about the next one.
- **High contrast in corners.** For a checkerboard with contrast 100 and 64 cells the bounds are still a factor of three
  apart. The gap shows it; a single number from a solver does not.
- **Functions with jumps are refused.** Give them as a picture. Kinks are allowed.
- **Perfect conductors and empty holes** are limits. Use a large or a small value and look at the bound that matters: the upper one for
  holes, the lower one for conductors.

## What it costs

| Medium | Cells | Time | Gap |
|---|---|---|---|
| Fibre, 50 % | 64 x 64 | 0.6 s | 1.1 % |
| Smooth function, contrast 10 | 64 x 64 | 1.4 s | 0.7 % |
| Smooth function, contrast 10 | 128 x 128 | 6 s | 0.2 % |
| Ball in a cube, contrast 10 | 32 x 32 x 32 | 17 s | 1.2 % |

All times are for pure Python.

## Reference

- Equations: [EQ-PDE-PERIOD-001] to [EQ-PDE-PERIOD-004] in the [equation registry](../equation-registry.md).
- Sources: [REF-PAVLIOTIS-STUART-2008] for the effective equation, [REF-LIFSON-JACKSON-1962] for one variable.
- Not covered: materials whose parts have directions of their own, elasticity, flow through pores, and media that are not periodic.
- Related guides: [approximation and differential equations](approximation-and-pde.md), [fields with noise](fields-with-noise.md),
  [Monte Carlo methods](advanced-monte-carlo.md).
