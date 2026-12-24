# Verification report

How the results of the branch on tensor mathematics (ADR-0629 to ADR-0636) were checked, what
the checks found, and what they do not cover. Measured accuracies and times are in the
[benchmark report](HIGH_DIMENSIONAL_BENCHMARK_REPORT.md).

## 1. What a check has to be

A check compares a result with something that was computed in another way. Used were, from
strong to weak:

1. exact arithmetic with fractions, or arithmetic with forty digits;
2. closed forms;
3. complete tables and dense linear algebra, for problems that are small enough;
4. another library: NumPy, SciPy, a cone solver, GeographicLib;
5. another method of this library that shares no code with the first one;
6. relations that must hold: orders of convergence, units, symmetries, other coordinates.

The reported error is checked too. A result that is wrong and says so passes; one that is
wrong and claims success fails.

The test suite needs the standard library only. Comparisons with other libraries were run in
separate campaigns; their problems and numbers are stored with the tests where they fix a
value.

## 2. Campaigns with random problems

| Subject | Problems | Compared with | Claims that were broken |
|---|---|---|---|
| Truncation of tables, sizes from `1e-300` to `1e300` | 2,000 | complete tables | 0 |
| Algebra of matrices in train form | 1,000 | dense matrices | 0 |
| Linear systems: definite, not symmetric, bad condition, small rank limits | 1,000 | residual of the dense matrix | 0 |
| Inverses of Kronecker sums | 400 | dense inverses | 0 |
| Completion, enough and too few entries | 100 and 200 | the complete tables | 0 after a correction, see section 5 |
| Derivatives of tables, solutions and truncations | 200 | dense adjoints, differences | 0 |
| Linear systems with parameters, sizes from `1e-40` to `1e40` | 300 | dense solutions at Gauss points | 0 |
| Expressions as trains with a proved error | 3,000 | the exact expression in 40 digits | 0 |
| Statistics of random models with uniform, normal, lognormal and exponential inputs | 1,200 | quadrature | 0 |
| Moments of the values of random models | 900 | quadrature | 0 |
| Coverage of intervals from weighted samples and from chains | 1,000 repetitions | exact posterior | 95.8 % and 95.2 % at the nominal 95 % |
| Identities of random differential forms and of random metrics | 92 and all components | equality of fractions | 0 |

`tools/tensor_campaign.py` repeats the campaigns for systems, expressions, statistics and moments
with any seed; the table shows the runs with the final code. While the code was written, another
23,000 expressions, 990 models of uncertain inputs and 460 systems were used. The first six rows
and the coverage belong to `benchmarks/tensor_targets.py`.

A bound that is never broken can be useless because it is too large. For this reason the
campaigns also record how much of a bound the true error uses: 0.94 at most for inverses of
Kronecker sums, 0.65 in the median for systems with parameters, 0.3 to 0.4 in the median for
expressions.

## 3. Difficult numbers

| Case | Where it is tested | What happens |
|---|---|---|
| Entries from `1e-300` to `1e300` | `TruncationTests`, `TruncatedProductTests`, `test_numbers_of_every_size` | same digits as at size one |
| Other units | the same problems with scaled data | results scale exactly or within rounding errors |
| Nearly singular matrices | condition numbers up to `1e10` | solution, or no claim of convergence |
| Repeated eigenvalues | Laplace operators, equal singular values | solved; the derivative of a truncation is refused |
| Clustered singular values and noise columns | `KernelTests`, `test_linalg_svd` | the sweeps end, small values are zero or have an absolute error |
| Matrices that are not symmetric, not normal | coercive and general systems | direct solution or normal equations |
| Ranks that are not minimal | `TangentTests` | the tangent space is refused |
| Tails of probabilities | events near 0.1, 0.01 and 0.001 | bounds contain them |
| Cancellation | differences of large terms in enclosures | the bound grows, `converged` is false |
| Functions with kinks | `test_what_has_no_model_is_refused` | refused, unless the sign is fixed |
| Ranks without limit | rank limits in all solvers, limit of memory for moments | the limit is named in the result |
| Iterations that do not end | step limits | `converged` is false, with a reason |
| Data that contradict each other | moments of no law, wrong structure of a matrix | an error is raised |

Degenerate covariance matrices do not occur in the interfaces of this branch: normal laws
enter through independent variables, and noise of a diffusion has to act on every state.

## 4. Negative controls

Every kind of result has a line of code that was made wrong on purpose. The tests must fail.
The branch adds 80 such mutants to `tools/mutation_check.py`: bounds without one of their
parts, a wrong sign, a wrong factor, a missing check of convergence. All 80 were noticed in a
run with the final code.

## 5. What the checks found

Defects that existed before the branch:

- A rank limit broke the tolerance of a truncation without a word.
- Tables with entries below about `1e-154` were cut to rank one: the squares vanished.
- The singular value decomposition gave up on a matrix with 121 columns, most of them
  rounding errors.
- The error of the canonical form lost half of its digits.
- With thirty indices the errors of single steps of the interpolation added up to several
  times the tolerance.

Defects of the new code, found by campaigns and benchmarks and corrected:

- `complete_train` called a table found that was wrong at three percent of its entries. A
  part of the train vanished at all known places. A second fit from disturbed cores now has
  to give the same table.
- `response_from_coefficients` cut trains with more than 32 ranks and reported convergence.
  The bounds were right and useless.
- `certify_response` had a limit of 32 ranks. The series of simple formulas with four inputs pass
  through 60 to 90, and their errors were `1e-2` instead of `1e-6`. The limit now depends on the
  kernels, and the square of a train for the third and fourth moments is formed from a
  shorter one.
- Functions that hardly vary, among them constants, had no moments. Relative to their range
  their rounding errors were too large.
- After the first shortening of a train with twenty variables the bound of its largest value was
  12,000 instead of 21. The weights of the degrees had been lost.
- The bound of the rounding errors of moments grew with the number of variables until it was
  larger than the moments.
- The bound of a mean value from two equations could be smaller than the rounding errors. An
  allowance was added. It is not proved, and the description says so.
- The solver for general matrices needed a minute for systems that are solved in a second as
  a whole.

Two targets that were fixed before the work are discussed in the
[benchmark report](HIGH_DIMENSIONAL_BENCHMARK_REPORT.md), section 1.

## 6. Formal proofs

`formal/StatsLabFormal/TensorErrors.lean` proves ten statements in exact arithmetic with
Lean 4.33.1. It imports nothing. The axioms are the three standard ones. The workflow
`.github/workflows/formal.yml` repeats the check for every change in `formal/`.

| Statement | Used by |
|---|---|
| Products of trains by entries are Kronecker products of their matrices | `TensorTrain.product` |
| Squares of orthogonal errors add up | `TensorTrain.truncated` |
| Error of a disturbed recurrence of Chebyshev polynomials, for every norm with the triangle inequality | `TrainModel.value_moments` |
| Error of an output from two residuals; error from a residual | `solve_parametric_system` |
| Bound of a probability with an error in the mean square | `CertifiedResponse.probability_above` |
| Bound of a probability from a polynomial above an indicator | `bound_exceedance` |

What a formal proof does not say: that the Python program computes these expressions, that its
rounding errors are bounded correctly, and that the hypotheses hold for the numbers at hand.
The [proof-to-code matrix](../formal-verification/proof-to-code-matrix.md) lists hypotheses,
consumers and tests. The two bounds of probabilities are proved for laws on finitely many
points. The other files of `formal/` need Mathlib and were not compiled again for this branch.

## 7. Sources

The branch adds 38 sources. The title, authors, year and DOI of all 38 were confirmed with
Crossref. **None of them was read in full for this branch**, and no locator claims it: every
`@source` declaration of the new modules has `where=None` and the relation `background`. The
formulas do not rest on the sources. They are derived in [derivations.md](derivations.md), 34
sections, and tested as described above. Whether a formula agrees with the numbered equation
of a paper has not been checked.

## 8. What was not checked

- No comparison with another library for tensor trains.
- One computer, one operating system, Python 3.11 and 3.13, one version of NumPy.
- Proofs with rounding errors assume the rounding of IEEE 754 to the nearest number and that
  a matrix product of NumPy is a sum of products in some order. This was not tested against
  the linear algebra library that is installed.
- Statements called estimated are estimates. The campaigns say how good they were for the
  random problems above, not for others.
