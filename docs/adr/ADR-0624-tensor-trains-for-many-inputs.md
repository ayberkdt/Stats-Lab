# ADR-0624: Tensor trains for models with many inputs

- Status: Accepted
- Date: 2026-12-23
- Builds on: the surrogate models of `uq.surrogates`

## Context

The surrogates of the library are polynomial chaos, Gaussian processes and neural
ensembles. With twenty inputs a full chaos expansion of degree four has more than
ten thousand terms, and a Gaussian process needs a very large design. Sparse
methods help when few inputs matter. When all of them matter a little, the
structure to use is a different one: weak interaction between the first inputs and
the last ones.

## Decision

1. A new area `numerics.tensor` at layer 0 for tables and functions, and
   `fit_tensor_train` in `uq.surrogates` for probabilistic models.
2. The train is found from single runs by interpolation on crosses with rook
   pivots. The ranks adapt themselves; the user gives a tolerance.
3. Every run is stored and never repeated, and the number of runs is reported.
4. Convergence is tested at random entries that took no part in the construction,
   drawn anew each time. Entries with a large error start new pivot searches. The
   first version only added them to the index sets, where the next sweep dropped
   them again: a function with a kink stayed wrong while the pivots looked perfect.
5. Sobol indices are computed from the cores. Any group of inputs has a closed and a
   total index at the cost of two contractions.
6. Gauss rules for mean values became public functions of `numerics`. Several
   modules hold private copies of such rules; they are left as they are for now.
7. Tucker and canonical forms are provided for complete tables, for the analysis of
   data. A solver for linear systems in train format was not added: no part of the
   library needs it yet.

## Consequences

- The indices of the function of Ishigami and Homma come out with nine correct digits
  from 625 runs. A smooth function of twenty inputs needs about a thousand runs.
- A function with a kink or a jump has large ranks. `converged` is false then, or the
  number of runs grows into the ten thousands.
- Plain Python limits the ranks to a few dozen.
