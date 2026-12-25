# ADR-0652: Models with few states and a bound at every frequency

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0650, ADR-0645

## Context

`uq.surrogates` builds small models from data. They have no statement about frequencies or inputs that are not in
the data. For linear systems with known matrices balanced truncation has a bound, but it assumes exact
Gramians. With factors of low rank, as they are needed for large systems, the bound is only an estimate,
and this is what programs usually report.

## Decision

1. A new package `dynamics.reduction` in layer 2 with `LinearSystem`, `balanced_truncation` and `project`.
2. Large systems are reduced in two steps. The first one projects on the space of the factors of both
   Gramians. Its error is bounded at every frequency by a product of two residuals in the energy norm. The
   second one is balanced truncation of the small system, computed with full accuracy, where the theorem
   applies. The sum is the bound.
3. A first version bounded the error of the balanced space directly. For a plate with 256 temperatures that
   bound was four million times larger than the error, because the balanced space reproduces outputs and not
   states. The two steps avoid this.
4. `noise_error` bounds the standard deviation of the difference of both models under the same noise. Models that
   feed an uncertainty analysis need this number.
5. `steady=True` keeps the response to constant inputs.
6. `project` gives the same kind of bound for any space, for example for patterns from measurements.
7. If the energy of a sparse system can grow, `proved` is false and the error is called an estimate.

## Measurements

- 24 random systems in the tests and 200 in `python -m tools.groups_campaign --part reduction`: the largest error over a
  fine grid of frequencies was never above the bound.
- Symmetric system with one input that is also the output: the error at rest equals the bound within
  `1e-13`, as the theorem says.
- Plate of the guide with 900 temperatures, five states: bound `4.1e-7`. The space of the first step has 32
  functions, and its bound is `2.3e-11`.
- Plate with 10,000 temperatures: 5 states, bound `1.9e-8` for a gain of `3.9e-4`, measured error `1.6e-8`, 27 s. With
  transport: 6 states, bound `9.4e-7`, measured `7.6e-7`, 72 s.

## Consequences

- The bound compares two models. The distance of the large model from the real system is a different
  question.
- Nonlinear systems, systems with parameters and discrete time are not covered.
- Models from `project` with a rough input have a pessimistic bound: 54 sine waves on the plate have a bound
  of `4e-4` and a measured error of `1e-6`.
