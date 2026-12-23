# ADR-0627: Certified propagation of uncertainty

- Status: Accepted
- Date: 2026-12-23
- Builds on: ADR-0619 (verified numerics), `uq.propagation`, `engineering.reliability`

## Context

The library propagates uncertainty by sampling, by surrogates and by linearization.
Each has an error that is itself an estimate. For a small failure probability this is
a serious gap: sampling needs a number of runs that grows like the inverse of the
probability, and the methods of first and second order have an error that no one can
state. ADR-0619 added enclosures of functions and of differential equations. They
answer a different question, the range of a result for bounded inputs.

Both can be joined. An enclosed model tells for every box of inputs whether an event
happens there; the probability of a box is known. The result is a statement about a
probability that is true, not likely.

## Decision

1. `certify_probability`, `certify_quantile` and `certify_mean` in `uq.propagation`
   return a pair of bounds, and the true value lies between them with all errors
   included: rounding, truncated series, the time steps of an integrator, the tails.
2. The model is an ordinary function that runs with Taylor models. Therefore a
   differential equation needs no special interface: `verified_flow_map` accepts
   Taylor models as initial states now, and its result can be used in the function.
3. On a box the linear part of the model is treated exactly, and only the rest is
   bounded. The first version only sorted boxes into yes, no and unknown. Its width
   fell like the size of the boxes, now it falls like the square.
4. The volume of a cut cube is computed with integers. The formula has terms of both
   signs that cancel; with floating numbers it is useless for more than two inputs.
5. An enclosure is expensive when the model has a differential equation. It is made on
   large boxes and shared by all small boxes inside. A new one is made only where its
   interval would dominate. For an orbit this reduced the number of integrations from
   297 to 11.
6. Interval inputs have no distribution. The bounds hold for all of their values. The
   part of the width that comes from them is reported apart, because more boxes cannot
   reduce it.
7. Four laws are supported. Others, and dependence, are functions of these four. A
   general interface would need a proved distribution function for every law.

## Consequences

- A failure probability of `1.9e-5` is known within half a per cent in a tenth of a
  second. The method of first order gives `3.2e-5` for the same case, and the bounds
  prove that this is wrong.
- The probability that an orbit with two uncertain burn errors arrives within a given
  distance is known to `0.001` after eleven verified integrations.
- The number of boxes grows like the power `(n - 1)/2` of the inverse width for `n`
  inputs that matter. More than four are not practical.
- The proof covers the calculation. Whether the equations and the laws describe the
  world remains a question for validation.
