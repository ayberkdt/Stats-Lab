# ADR-0512: Circulant and Toeplitz operators and a circulant covariance

- Status: Accepted
- Date: 2026-12-08

## Context

A covariance of a stationary process on a regular grid is a Toeplitz
matrix, and on a ring a circulant one. The library stored such a matrix in
`measurement.inference.structured_covariance.SymmetricToeplitz`, whose
product is the defining double sum, `n^2` operations, and whose solve is
the Levinson recursion, `O(n^2)`. The matrix-free operators and Krylov
solvers of `numerics.linalg` take any operator with a product; nothing
below them offered a product that costs less than the dense one for these
two structures.

Two statements about them are easy to get wrong, and the interface has to
keep them apart.

1. A transform diagonalizes circulant matrices and only those. The
   transform of the first column of a Toeplitz matrix is not its spectrum.
2. A product in `O(n log n)` says nothing about the cost of a solve. A
   Krylov solve costs as many products as it needs iterations, and that
   number depends on the matrix and on the preconditioner. It is a
   measurement, read from the solver's report, and not a property of the
   operator.

The boundary with the hierarchical and state-space representations of the
library: a covariance on a regular grid by its generating sequence is
here; a covariance by a state-space model, and Toeplitz solves by
hierarchical or semiseparable representations, are not.

## Decision

1. **`CirculantOperator(first_column, *, method, backend)`** in
   `uncertis.numerics.transforms`, an operator of `numerics.linalg` with
   `O(n)` storage [EQ-NUM-CIRC-001]. `C_ij = c_((i-j) mod n)`: the argument
   is the first column, and `matvec` is the circular convolution of that
   column with the vector. `rmatvec` applies the transpose. `eigenvalues()`
   returns the transform of the first column, with zero imaginary parts for
   a symmetric matrix. `solve(b, regularization=alpha)` divides in the
   transform domain, or applies the Tikhonov filter
   `conj(lambda) / (|lambda|^2 + alpha^2)` for `alpha > 0`; `inverse()`
   returns the circulant operator of the inverse.
2. **A singular circulant matrix is refused, not regularized.** The exact
   solve raises `ValueError` when the smallest `|lambda_k|` is at most
   `4 eps (floor(log2 n) + 2) sum_j |c_j|`. The margin is above the
   rounding of the computed eigenvalues; it is a threshold and not a proved
   bound. Regularization is the caller's explicit `alpha`.
3. **The inverse of a symmetric circulant matrix is returned symmetric.**
   The two halves of its computed first column are averaged, so the
   operator handed to conjugate gradients as a preconditioner is symmetric
   exactly and not to rounding.
4. **`ToeplitzOperator(first_column, first_row=None, *, method, backend)`**
   [EQ-NUM-TOEP-001], rectangular or square, `m + n - 1` stored numbers.
   `T_ij = t_(i-j)`; without a row the matrix is the symmetric
   `t_|i-j|`. A product embeds the generating sequence in a circular
   convolution of a length of at least `m + n - 1`, keeps the transform of
   that sequence, and reads the rows in which sequence and vector overlap
   completely; the transpose reads the wrapped tail of the circular
   correlation. `"auto"` chooses between the defining sum and this route by
   the work model of [EQ-NUM-CONV-005]. The operator has no `eigenvalues`,
   no `solve`, no `inverse` and no `log_det`.
5. **Two circulant approximations of a square Toeplitz operator**
   [EQ-NUM-TOEP-002]: `strang_circulant` (the central diagonals, wrapped)
   and `chan_circulant` (the circulant matrix nearest in the Frobenius
   norm). Each returns a `CirculantOperator`, whose `inverse()` is the
   preconditioner. Neither is the matrix; the names of the functions say
   which approximation was taken.
6. **`CirculantCovariance(first_column, *, backend)`**
   [EQ-NUM-CIRC-002], a covariance factor in the sense of
   `numerics.linalg`: `whiten`, `whiten_transpose`, `unwhiten`,
   `unwhiten_transpose`, `apply`, `solve`, `quadratic_form`, `log_det`,
   `eigenvalues`. The factor is the symmetric square root. A column that is
   not symmetric, or a matrix with an eigenvalue not above the margin of
   item 2, is refused; nothing is added to the diagonal. Scales far from
   one are handled by a binary exponent removed from the column, which
   enters the log-determinant `n` times and the factor as half its value.
7. **What is not built here, and why.** No Toeplitz solve: the direct one
   exists (`SymmetricToeplitz.solve`), and an iterative one is
   `numerics.linalg.conjugate_gradient` on the operator, with or without a
   circulant preconditioner. No approximate Toeplitz likelihood by a
   circulant matrix under the name of the exact one. No block-circulant or
   block-Toeplitz operator: a two-level one needs a multidimensional
   transform.

## Consequences

- Products with circulant and Toeplitz matrices cost two transforms above
  the crossover of the work model, and the operators plug into every
  solver, estimator and check of `numerics.linalg` that takes an operator.
- A Gaussian log-density on a ring is `quadratic_form` and `log_det` of
  `CirculantCovariance`, each two transforms, with no iteration and no
  estimator. On an interval the exact log-determinant remains the Levinson
  recursion; a stochastic estimate on `ToeplitzOperator` is available from
  `numerics.linalg` with its own standard error.
- Limitations, by decision or for lack of evidence:
  - Whether a preconditioner helps is not known before the iteration.
    Strang's circulant of a positive definite Toeplitz matrix can be
    singular: for `tridiag(-1, 2, -1)` it is the periodic second difference,
    with the eigenvalue zero, and its `inverse()` is refused. T. Chan's is
    positive definite when the matrix is symmetric positive definite; the
    smallest eigenvalue for that matrix is `2 / n`.
  - The iteration counts measured are for three generating sequences and
    orders up to 1024. No theorem on the clustering of the preconditioned
    spectrum is restated or relied on.
  - The transform route of a product has the normwise accuracy of
    [EQ-NUM-CONV-004]; an entry of `T x` far below
    `u ||t||_2 ||x||_2` is not resolved by it. `method="direct"` keeps the
    per-entry bound.
  - No whitening and no sampling for a Toeplitz covariance (circulant
    embedding is not implemented); `CirculantCovariance` is for a ring.
  - No batch of right-hand sides; a product takes one vector.
  - Real matrices only.
- Nothing here is claimed to be new. The two approximations are those of
  [REF-STRANG-1986] and [REF-CHAN-1988], whose texts were not read; their
  definitions are taken from the survey [REF-CHAN-NG-1996], read in its
  preprint form and in part.

## Verification

Products are compared with the dense matrix multiplied in rational
arithmetic, eigenvalues with the exact Fourier sum of
`tests/fourier_reference.py`, solves with Gaussian elimination in rational
arithmetic and with the Levinson recursion of `SymmetricToeplitz`, which
shares no code with the operators. `tests/test_numerics_structured_operators.py`
has 52 tests.

- Circulant: products and transposes for the orders 1, 2, 3, 4, 5, 7, 8,
  16, 31, 32, 63, 64, 100, 127 and 128, both methods, and at chosen rows
  for 997, 1000, 1024 and 4096; an asymmetric column, for which the
  transpose is not the matrix; the adjoint identity; eigenvalues against
  the exact sum, and `(4, 1, 0, 1)` giving `6, 4, 2, 4`; each eigenvalue
  with its Fourier vector; solves against rational elimination; the
  Tikhonov solve against the normal equations; a singular matrix refused;
  the inverse; columns scaled by large powers of two.
- Toeplitz: products and transposes of rectangular and square matrices
  against the dense matrix, both methods; a lower triangular matrix by
  hand; the transform length holding the whole overlap; repeated products
  leaving the operator unchanged; long orders at chosen rows; the absence
  of `eigenvalues`, `solve`, `inverse` and `log_det`.
- Approximations: Strang's matrix differs from the Toeplitz matrix in the
  two corners only; T. Chan's is the mean along each wrapped diagonal and
  is nearer in the Frobenius norm than Strang's and than perturbations of
  itself, in rational arithmetic; Strang's circulant of
  `tridiag(-1, 2, -1)` is singular and refused, T. Chan's has the smallest
  eigenvalue `2 / n`.
- Preconditioned conjugate gradients, tolerance `1e-10` on the true
  residual, right-hand sides seeded. Iterations without a preconditioner,
  with Strang's and with T. Chan's, measured by one script:

  | Generating sequence | `n = 64` | `n = 256` | `n = 1024` |
  |---|---|---|---|
  | `t_0 = 2`, `t_j = (1 + j)^-1.5` | 16 / 7 / 7 | 18 / 7 / 7 | 19 / 7 / 7 |
  | `t_j = 0.9^j` | 60 / 5 / 10 | 130 / 4 / 8 | 200 / 3 / 7 |
  | `t_j = exp(-(j / 4)^2) + 0.05 delta_j` | 48 / 10 / 15 | 111 / 10 / 12 | 140 / 10 / 11 |

  The tests assert that each preconditioner converges in fewer iterations
  and fewer products than the plain solve and in at most 20, that the
  plain count of the geometric sequence grows by more than 20 from 64 to
  256 while the preconditioned one grows by at most 2, that the solutions
  agree with the Levinson recursion, and that the residual reported is the
  true one computed in rational arithmetic.
- Log-determinant by stochastic Lanczos quadrature on `ToeplitzOperator`
  (first sequence, `n = 128`, 30 probes): the estimate lies within four of
  its reported standard errors of the Levinson value, and halving the
  quadrature steps moves it by less than `1e-6` of that error.
- `CirculantCovariance`: every operation against the dense Cholesky factor
  of `numerics.linalg.DenseCovariance`; the log-determinant of
  `(4, 1, 0, 1)` is `log 192`; the Gaussian log-density from its two parts
  against the dense one; second moments of 3000 seeded draws within five
  standard errors; asymmetric, indefinite, semidefinite and rank-one
  columns refused; even and odd binary exponents at `2^-700`, `2^-701`,
  `2^600` and `2^601`.
- Mutants: 19 registered in `tools/mutation_check.py` (`adr0512_*`).
  They cover the transpose of both operators by both routes, the
  conjugation of the mirrored eigenvalues, a singular matrix solved, the
  square of the Tikhonov parameter, a vanishing regularization accepted,
  the symmetry of the inverse, a semidefinite and an asymmetric covariance
  accepted, the log-determinant (paired eigenvalues counted once, the
  scale not multiplied by the order), the square root of an odd binary
  exponent, the row offset and the length of the Toeplitz embedding, the
  head read for the tail and the missing conjugate in its transpose, and
  the two approximations (Strang's keeping the Toeplitz column, T. Chan's
  weights exchanged). All 19 are killed on the first run.
- Formal verification: none for this record.

## References

- [EQ-NUM-CIRC-001], [EQ-NUM-CIRC-002], [EQ-NUM-TOEP-001],
  [EQ-NUM-TOEP-002]; [EQ-NUM-CONV-002], [EQ-NUM-CONV-004] and
  [EQ-NUM-CONV-005] for the embedding, the accuracy and the work model.
- [REF-STRANG-1986], [REF-CHAN-1988] (metadata only);
  [REF-CHAN-NG-1996] (preprint, read in part); [REF-GOLUB-VANLOAN-2013]
  for circulant systems (section not opened in this work);
  [REF-HANSEN-2008] for the filter factors of Tikhonov regularization.
- ADR-0510 and ADR-0511 for the transform and the convolution; ADR-0513
  for `SymmetricToeplitz.apply`.
- `docs/research/fourier-stage-b-report.md` for the measurements.
