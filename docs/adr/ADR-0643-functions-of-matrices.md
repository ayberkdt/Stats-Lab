# ADR-0643: Functions of matrices with blocks chosen by their errors

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0560 (power series)

## Context

The library had `matrix_exponential` for real matrices and private copies of it in three places. There
was no logarithm, no square root, no sign and no general function, and nothing said how sensitive such
a function is. The programme asks for conditioning, matrices that are not normal, choice of branches
and behaviour at singular points.

## Decision

1. A new package `numerics.spectral` on layer 0. It works with complex numbers and a Schur form of its
   own. `eigen_nonsymmetric` stays for eigenvalues and eigenvectors.
2. `matrix_function` takes a program written with operators and `admath`. The derivatives that are
   needed at close eigenvalues come from complex power series, a new class `ComplexSeries` in
   `numerics.differential_algebra`. The user never writes a derivative.
3. The blocks are chosen by an estimate of the rounding errors, not by a fixed distance. The estimate
   is available with `matrix_function_with_error`.
4. Logarithm, root, sign and powers have methods of their own. Eigenvalues on a branch cut raise
   `BranchCutError`; no limit from one side is taken in silence.
5. `function_condition` gives the condition in the norm of Frobenius as a lower bound from the power
   method, with the direction of the worst change.
6. `spectral_projector` covers the splitting into decaying and growing motions, which the sign function
   is often used for.

Not done: functions of two matrices, structured matrices, and functions that are not analytic.

## Measurements

Reference: eigenvectors of slightly changed matrices with 70 digits, and the condition from the full
matrix of the derivative. 400 random matrices with 2 to 8 rows: random, symmetric, normal, far from
normal, defective and nearly defective; nine functions.

| | error divided by (n x condition x 2^-53) |
|---|---|
| median | 0.6 |
| 99 percent | 2.7 |
| largest | 2.8 |

The target was 50. With a fixed distance of 0.1, limited to the scale one, the largest value was
7,800 in the same matrices, for `1/(x - 7)` and a matrix with eight rows. The estimate of the condition
was at least 0.99 of the exact one in 15 cases.

## Consequences

- Four choices of blocks and the estimate make the function about eight times slower than one choice: 6
  ms for eight rows, 50 ms for 16 rows.
- The estimate of the error is an estimate to first order. It is not called a bound.
