# ADR-0667: Models for all parameters

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0425, ADR-0652

## Context

`balanced_truncation` gives a small model with a bound for one system. An uncertainty study needs it for thousands of parameters. Models
for a few parameters cannot be averaged entry by entry, because their states have no fixed meaning. The library had manifolds of
matrices with orthonormal columns, but none for the spaces themselves.

## Decision

1. `Grassmann` is the manifold of subspaces with the exact shortest ways, their inverse, angles, transport and mean values. It follows the
   protocol of the other manifolds, so all Riemannian optimizers accept it.
2. `SpaceFamily` interpolates the spaces of balanced models between given parameters, one for the states and one for the tests. Its
   documentation says that nothing is proved. A model that is unstable, or whose spaces hardly overlap, is refused.
3. `reduce_family` collects one space for all parameters and is the recommended way. The bound of the error guides the choice of the
   systems, and `ModelFamily.at` computes a new bound for every set of parameters.
4. The families are not trusted between candidates. The bound at new parameters costs one factorization of the large system. ADR-0669
   removes this price for systems that are sums of fixed parts.

## Measurements

- Exponential, logarithm and distance on the manifold agree with a reference of 50 digits within `7e-16` for angles from `1e-10` to 1.5.
- The target was that an interpolated model beats the nearest given one for 90 % of 50 random parameters. Rods with 36 states and models
  with four states:

  | what changes | given models | better | refused | median error | nearest given model |
  | --- | --- | --- | --- | --- | --- |
  | conductivity of a layer, 1:100 | 5 | 50 | 0 | `4.5e-5` | `4.5e-4` |
  | position of a weak spot | 5 | 23 | 0 | `4.8e-4` | `4.3e-4` |
  | position of a weak spot | 9 | 49 | 0 | `7.6e-5` | `1.9e-4` |
  | layer and losses along the side | 3 x 3 | 34 | 13 | `1.1e-4` | `1.2e-3` |
  | layer and losses along the side | 5 x 5 | 50 | 0 | `4.3e-5` | `6.0e-4` |

  So the target is met with enough given models and missed with too few. In the second line the spot moves by more than its own width
  between two given positions.
- With one space for states and tests the same families won only 11 to 41 times. That variant is kept, because it cannot become unstable
  when the energy of the system falls.
- A woven plate with 900 temperatures and a ratio of conductivities from 1 to 6: three systems were enough for a bound of `5e-6` at six
  candidates, 48 functions, 18 seconds. New parameters took 1.5 seconds each and gave three or four states with bounds between
  `1e-5` and `5e-5`; the errors at five frequencies were 1.2 to 2 times smaller.

## Consequences

- **Interpolated models have no bound.** A model costs a few products with the large matrix, in the example 0.02 seconds in place of 0.4. Whether
  there are enough given models must be checked with samples, for example by leaving out some of them. A refused model says that there are too few;
  the opposite is not true.
- With many parameters the candidates do not cover the range. The bound at new parameters then tells which of them need another system.
- The energy of the system must fall for all parameters. Otherwise there is no bound, and `reduce_family` refuses.
