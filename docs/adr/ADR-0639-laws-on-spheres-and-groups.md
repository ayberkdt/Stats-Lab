# ADR-0639: Laws of directions, rotations and poses

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0637, ADR-0638

## Context

The library had many laws for numbers and vectors, and none for a direction, an attitude or a
pose. Users had to describe an uncertain attitude by normal errors of angles, which depends on
the choice of the angles and fails near their singular points. The covariance of a chain of
poses was not available, and there was no way to say how good such a covariance is.

Two things make this field error-prone. Densities on curved spaces need a reference measure, and
papers use different ones without saying so. And the normalizing constants are special functions
that leave the range of floats already for moderate concentrations.

## Decision

1. A new package `stats.directional` with `VonMisesFisher` and `Bingham` for directions,
   `MatrixFisher` and `DiffusedRotation` for rotations, and `GroupNormal` for every group of
   `numerics.lie`.
2. Every class names its reference measure. For spheres and rotations it is the uniform
   probability measure, so the uniform law has the density one and densities can be used directly
   with the Fourier series of ADR-0638. For poses no probability measure is uniform; there the
   volume of small vectors is used.
3. Constants are returned as logarithms. Bessel functions come from their series and from Debye's
   expansion. The constant of the Bingham law is an integral along a parabola in the complex plane,
   whose accuracy does not depend on the concentrations. Moments are integrals of the same form.
   Approximations by saddle points, which are common, have errors of some percent.
4. The matrix Fisher law is the Bingham law of the quaternion. There is one implementation of
   constants, moments, fits and samples.
5. Measured directions update the matrix Fisher law exactly. The evidence is returned as well.
6. The product of two normal laws on a group is offered with the second and the fourth order. The
   formula of the fourth order is derived for every Lie algebra from the series of ADR-0637 and
   contains a shift of the mean.
7. `fuse` returns the most likely element with a test whether the estimates agree.
8. A covariance that rests on small angles is documented as an estimate.

Left out: laws with several modes, the Kent law, and mixtures; mixtures can be built from the
densities.

## Measurements

- Constants of von Mises-Fisher laws with 2 to 303 dimensions and concentrations from `1e-6` to `1e6`:
  errors of the logarithm below `4e-15` relative to its size against 50 digits; `1 - A` within
  `6e-14`.
- Constants of Bingham laws with two to four dimensions: `3e-14` relative for gaps up to `1e8`. A fit
  takes 0.3 ms.
- Matrix Fisher law: constant, mean, evidence and posterior density agree with Fourier series within
  `1e-13`.
- Diffused rotation: the two forms of the density agree within `1e-15` of the largest value.
- Products of normal laws on the rotations against exact convolutions: with standard deviations of
  about 0.2 radian the covariance of the second order is wrong by `1.3e-3` in the largest entry, that
  of the fourth order by `3.3e-5`.
- The formula of the fourth order agrees with the moments of the Taylor polynomial of the logarithm
  for rotations and for motions of the plane.

## Consequences

- Densities of `GroupNormal` near a full turn from the mean are not bounded. For wide laws the class
  gives warnings only through its documentation.
- The Bingham constant needs about `2.5 d + 12` points; the method is meant for some dozens of
  dimensions, not for hundreds.
- Parameters of a Bingham law are determined up to a multiple of the unit matrix. Comparisons should
  use moments or divergences.
