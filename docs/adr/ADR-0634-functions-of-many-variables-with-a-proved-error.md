# ADR-0634: Functions of many variables as trains with a proved error

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0619, ADR-0623, ADR-0624, ADR-0627, ADR-0629, ADR-0633

## Context

The library could prove statements about uncertain responses with up to about four inputs
that matter (`certify_probability`): it divides the space of the inputs into boxes. For ten
inputs it had function trains, whose error is measured at random points and is therefore
an estimate. Polynomials with a proved remainder (Taylor models) have too many
coefficients for ten variables. The question was whether a train can carry a proved error
through a whole formula.

Three things stood in the way. A truncation controls a Euclidean norm, but a statement about
a probability needs the largest error; the usual factor between both grows exponentially
with the number of variables. A factorization in floating-point numbers has errors for
which only pessimistic bounds are known. And functions such as `1 / f` need long series,
whose recurrence passes through trains with large ranks.

## Decision

1. `TrainModel`: the Chebyshev coefficients of a function form a train, and one number
   bounds the largest difference to the function. Sums, products, quotients, powers and the
   functions of `admath` are defined for models.
2. The largest value is bounded with a weighted Euclidean norm. The weights are found by
   minimizing a convex function, one variable after the other. Every choice of weights gives
   a valid bound.
3. Rounding errors are not estimated for the factorizations. After every step the difference
   that it has made is computed, with a bound of the error of this computation alone.
4. Series are checked afterwards on small pieces of the interval against Taylor polynomials
   in interval arithmetic. Quotients, roots and logarithms with long series are guessed by
   interpolation, improved with Newton's method, and proved with the residual of the inverse
   function.
5. No model is worse than the interval of its last operation. If its error is larger, it is
   replaced by a constant.
6. `certify_response` gives proved bounds of mean value, standard deviation, central moments
   and sensitivity indices for ten inputs and more. For probabilities it uses the moments of
   the values and a polynomial above an indicator. Its form is known: it touches the
   indicator at the nodes of a discrete law with the same moments. What it proves is
   computed afterwards, so that rounding errors in it are harmless. A second method uses
   random points and is called statistical.
7. An error that is known in the mean square only, as for equations with uncertain
   coefficients, moves the threshold and adds a term. It is never used as if it held at every
   point.
8. Errors are lists of parts with names and kinds. The weakest kind decides what the sum is
   called.
9. Before the moments of the values are computed a train is shortened in the mean square.
   The bounds of a probability count this error as decision 7 says. The ranks of the
   polynomials have a limit of their own. If it is reached, fewer moments are used, and
   the budget names the degree. The third and the fourth central moment come from the same
   recurrence: the square of a train with 96 ranks would have 9,216.
10. A train of coefficients that the caller supplies is not cut. The limit of the ranks is
    raised to its ranks; the first version cut trains with more than 32 ranks, and its
    bounds were right and useless.
11. The limit of the ranks is 32 in plain Python and 96 with NumPy, if the caller gives none.
    The series of a function can pass through larger ranks than the function has. If the limit
    is reached, smaller tolerances of the single steps are not tried, because they need more
    ranks. Larger ones are tried, and the train with the smallest error is kept.
12. A function that hardly varies is scaled with at least `2^-22` of the size of its values. The
    first version refused functions of an argument whose relative change is below `1e-8`.
13. The plain Python kernels do a QR factorization with exchanges of columns before the
    Jacobi method. The general singular value decomposition sets a column to zero in late
    sweeps if it is not longer than its rounding error.

## Alternatives

- Taylor models with small boxes and trains for the coefficients: the remainder of a product
  contains all products of remainders, and the bounds were useless after a few operations.
- The bound of the largest entry of a table on a grid. It says nothing about the places
  between the points.
- The known extremal statement with a semidefinite program, `bound_probability`. It needs
  exact moments. It is used to check the new bound.
- A linear program for the polynomial. The first version had one. In plain Python it takes
  one to four seconds for sixteen moments, the known form takes 0.05 to 0.15 s and gives the
  same bound within 2 %, if the errors of the moments are below `1e-3`. The program is now
  the independent check in the tests.

## Measurements

One computer with two cores, NumPy kernels unless stated otherwise.

- Weight of a wing with ten uniform inputs: 1.0 s, error `7.3e-6`. Mean value in
  `[268.075230, 268.075244]`, standard deviation in `[48.0824871, 48.0825018]`, indices of
  Sobol within `1.3e-6`. The exact values from integrals over single inputs lie inside.
- Circuit with six inputs: 0.4 s, error `9.6e-7`; with a smaller tolerance `9.7e-9`.
- Flow through a borehole with eight inputs, written with the logarithm of the radius:
  error `5.0e-3` in 0.5 s and `7.4e-5` in 0.9 s, for values between 8 and 260.
- `cos(2 (a + b c + d))` for four inputs from -1 to 1: error `9.0e-6` in 0.9 s with the limit
  of 96 ranks, `2.4e-2` with 32. For six functions of this kind the larger limit made the
  error 70 to 400,000 times smaller.
- Heat flow through ten layers with twenty inputs: mean value within `1.2e-4` standard
  deviations in 6 s and within `6.5e-6` in 73 s.
- An event with a probability near 0.1 has the bounds 0.0276 and 0.2155 for the wing with
  twelve moments (0.7 s), and 0.068 and 0.139 with 48 moments (25 s). One near 0.001 has the
  upper bounds 0.0046 and 0.0021. With 20,000 points: 0.0953 and 0.1095, with a confidence of
  0.999.
- A rod with eight uncertain parameters: 5 s for the equation, 18 s for the first probability
  and 0.4 s for each further one. A probability near 0.1 is between 0.056 and 0.155.
- 23,000 random expressions with one to five variables, tolerances from `1e-13` to `1e-3` and
  limits of ranks down to two: no value was farther from the polynomial than the error, and
  none was outside of the bound of the values, in arithmetic with 40 digits. The largest
  error at twelve points was 0.3 to 0.4 times the bound in the median.
- 693 random models with uniform, normal, lognormal and exponential inputs: mean value,
  standard deviation, moments and indices from quadrature were inside of all intervals.
- Singular values of 96 x 96 matrices of smooth functions in plain Python: 0.01 to 0.05 s
  instead of 3 to 5 s. A matrix with 121 columns for which the Jacobi method gave up after 60
  sweeps is decomposed.

- Three steps are proved in Lean, for exact arithmetic: the error of a recurrence with
  disturbances, the bound of an event with an error in the mean square, and the bound of a
  probability from a polynomial above an indicator (`formal/StatsLabFormal/TensorErrors.lean`).

## Consequences

- The polynomials of a function need more ranks than the function. For a sum of two waves in
  twelve variables the recurrence ends with fourteen moments after 10 s; for four waves the
  limit of 64 ranks leaves six moments, for eight waves four. The bounds of a probability
  near 0.01 are then 0.03, 0.07 and 0.09. A model with many ranks has a proved mean value, but
  no useful proved probability.
- Bounds of probabilities from moments are far from sharp for rare events. That is a
  property of moments, not of the train: many laws have the same first sixteen moments. More
  moments help slowly, and their computation takes longer.
- The normal and lognormal inputs of the borehole function reach a pole at a well with a
  radius of zero. With one in a thousand of the probability outside of the box the error is
  0.33 for values around 74, and `converged` is false. With one in a million no train has a
  bound, and the call raises an error.
- The cycle time of a piston, a root of a sum with large terms of both signs, has no useful
  enclosure on the full ranges of its seven inputs.
- A number that Python computes before it meets a model has a rounding error that no
  enclosure can see. The guide says how to avoid it.

## What was known

Polynomials in the Chebyshev basis with a bound of the rest are described in
[REF-RAJYAGURU-ETAL-2017], with all coefficients. Checking an interpolation afterwards is the
method of [REF-BRISEBARRE-JOLDES-2010] for one variable. Trains of polynomial coefficients
are widely used without proofs. Two searches of the literature did not find an arithmetic of
trains with a proved bound of the largest error. That is no proof that there is none, and
the documents of this branch do not call the method new.
