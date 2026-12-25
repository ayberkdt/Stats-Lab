# ADR-0638: Rotations and poses, curves, means and Fourier series

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0637, ADR-0560

## Context

Rotations appear in several packages: quaternions with uncertainty in `measurement`, an
exponential map in `dynamics.geometric`, a manifold for optimizers in `numerics.optimize`.
There were no poses, no adjoint matrix, no Jacobian of the exponential map, no curve with a
continuous angular acceleration, no intrinsic mean, and no exact solution of any problem with a
density on the rotations. The existing functions accept floats only.

Known traps of such code are small angles, the sign of quaternions, half turns, and results
that depend on the choice of a frame without saying so.

## Decision

1. The groups live in `numerics.lie`, on the lowest layer, so that dynamics, statistics and
   filters can use them. The existing functions stay; they are not replaced.
2. One class gives rotations with any number of vectors that turn with them: `SO3`, `SE3` and the
   extended poses `SE23` of inertial navigation. The same holds in the plane. Products of groups
   put them side by side.
3. An element stores few numbers: a unit quaternion or a cosine and a sine, and the vectors. After
   each product the length is corrected by one step of Newton's method.
4. All coefficients are functions of the squared angle without a singular point, so nothing is
   divided by a small angle and derivatives exist at zero. The functions accept dual numbers and
   power series.
5. Rotations come first in every vector. Errors in the documentation of other libraries come from
   this point more than from any other, so it is stated in the module, in the guide and in the
   table of the groups.
6. At a half turn `log` raises `CutLocusError`, which carries both values. The sign of a quaternion
   never matters.
7. `GroupSpline` is the cumulative B-spline with given control elements. `interpolating_spline`
   passes through given elements. A first version looked for control elements with Newton's method
   and failed for steps of about 50 degrees, because the control elements of an uneven path lie far
   apart. The version that is kept uses cubic polynomials in the logarithm between neighbours; its
   unknowns are the velocities, and the equations are linear except for one square.
8. The mean solves an equation that is symmetric in both frames. The result says whether it is
   unique: by the theorem on balls below 90 degrees, or by a search through all rotations with
   bounds. Without an answer the attribute is `None`.
9. Fourier series on the rotations use real orthogonal matrices, so all numbers are real. They are
   the reference for the approximations of the following decisions, not a replacement.

## Measurements

- Exponential, logarithm, adjoint, Jacobians and their inverses of six groups agree with 50-digit
  matrices within eight units of `2^-53` relative to the largest entry, for angles from `1e-300` to
  `pi - 1e-9`.
- The length of a quaternion after 20,000 products differs from one by at most `4e-16`.
- Curves through 300 elements with random steps of 80 degrees on average: found in every case, 0.2 s
  for rotations and 0.7 s for poses. The error falls with the fourth power of the step.
- The search for the best mean of 40 widely spread rotations takes 0.2 to 1 s. In 12 random sets with
  seven rotations the plain iteration missed the best mean several times.
- Representations up to degree 32: products and lengths within `4e-14`. A series up to degree 24 and
  back: `1e-13`. The kernel of the diffusion agrees with the sum of normal laws within `1e-10`.

## Consequences

- There is no distance between poses in the interface, because none is natural.
- The search is made for `SO3` only. For the plane and for motions the theorem on balls has to be
  enough.
- The Fourier series need about `7/s` degrees for a standard deviation of `s` radian; the largest
  degree is 96. In plain Python a product with a likelihood at degree 16 takes about 1 s.
- Other matrix groups have no closed forms here.
