# ADR-0660: Diffusion equations with noise in space and time

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0625, ADR-0633

## Context

The library covers partial differential equations whose coefficients are random but constant in time, with
polynomials in the random numbers and tensor trains. Noise that acts at all times is another problem. Every path is
rough, the calculus is that of Ito, and the size of the solution depends on the correlation of the noise in space. A
simulation with finite differences hides all of this, and for white noise in the plane it converges to nothing.

## Decision

1. `StochasticField` describes diffusion with additive noise on boxes with one to three sides. The functions of the
   Laplace operator split it into scalar processes with known laws. Covariances and paths have no error in time.
2. Every sum over functions comes with a bound of what is left out.
3. Before any question about points the field is asked whether it has values there. If not, there is an error and no
   number.
4. `log_likelihood` follows all functions with a Kalman filter. The omitted ones enter the variance of the readings, and
   the result says how large this part is.
5. `simulate_reaction` adds a reaction and a noise that may depend on the field. The linear part is exact. Every path is
   computed twice, with half of the steps and the same noise: this measures the error, and it is the pair that a
   multilevel Monte Carlo method needs.
6. Equations with random coefficients stay in `numerics.pde` and `numerics.tensor`. The guide shows both side by side.

## Measurements

- Rod with zero at both ends: the covariance agrees with the closed form within the bound for 4 to 512 functions.
- 100 random fields in one to three dimensions against sums over up to 700,000 functions: the bound of the omitted part
  always held. It was 1.2 to 29 times as large as this part, six times in the median, and close to it for white noise.
- Likelihood of 45 readings against the joint normal law of all readings, white noise: differences of 0.21, 0.08, 0.04 and
  0.011 for 8, 16, 32 and 64 functions, in 0.02 s. For 50 random fields with smoother noise and 61 functions the largest
  difference was 0.0016.
- Reaction `u - u^3` with white noise in space and time: observed orders in time 0.95, 0.90, 0.97 and 1.00. With a noise that
  depends on the field: 0.28, 0.25, 0.23 and 0.25. Ten random reactions with additive noise: 0.89 to 1.10.

## Consequences

- Only boxes, constant conductivity and noise whose covariance is a function of the Laplace operator. Other domains need
  finite elements.
- The error of the omitted functions in `simulate_reaction` is not reported; compare two numbers of functions.
- For white noise the error in space falls with the square root of the number of functions only. No scheme can do better
  with these functions.
