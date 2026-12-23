# ADR-0632: Densities as squares of trains, and Bayesian inversion with them

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0624, ADR-0630

## Context

A train that approximates a density can be negative, and its integral is not one. Nothing
in the small error of a table says how wrong a probability is. The library had densities
from copulas, normal laws and transport maps, but none that is built from the values of a
function of many variables.

## Decision

1. The root of the density is approximated and squared. The result is a density whatever
   the errors are. A constant part keeps the weights of importance sampling bounded.
2. Every variable has a few parts with Gauss points. Margins, conditional laws, the
   covariance, distribution functions and quantiles are then exact for the approximation.
   No further quadrature is involved.
3. `TensorDensity.marginal` works for every subset of the variables, not only for the
   first ones. The price is an index that is summed after squaring.
4. The error is measured with samples and importance weights. `distance` bounds the error
   of every probability. It is called estimated, because it rests on samples.
5. Points that must not be missed can be given. The interpolation starts there, and an
   approximation that misses one is not called converged.
6. `joint_input_from_density` turns a density into a `JointInput`, with exact margins and
   an exact copula. All methods for uncertain inputs accept it.
7. `tensor_posterior` uses the prior as the first layer and raises the likelihood in
   steps. Estimates come from weighted samples or from a chain with the approximation as
   proposal, so that they converge to those of the exact posterior.

## Measurements

- Normal laws with 1 to 10 variables and correlations of 0.5 and 0.9, tolerance `1e-3`:
  evidence within `6.2e-5`, quantiles of the margins within `1.6e-5` standard deviations,
  covariances within `4e-6`. The largest case took 52 s and 2.6 million evaluations.
- All exact operations agree with quadrature within `3e-14`.
- A second peak that was not given as a start was missed in a test with four variables.
  The result was called converged, and the evidence was wrong by a factor of two. No
  method that sees only values of the function can exclude this.

## Consequences

- The number of evaluations of the target is large. For expensive models a surrogate has
  to come first.
- Discontinuities between the parts of a first layer limit the accuracy of the next one.
  More points per part help.
- `LayeredDensity` has margins in closed form only if its first layer is a product law.
