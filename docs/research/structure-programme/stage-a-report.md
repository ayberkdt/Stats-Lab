# Stage A report: truncated power series and sparse derivatives

Stage A of the programme delivers two carriers and their independent
verification: `uncertis.numerics.differential_algebra` and
`uncertis.numerics.autodiff.sparse` (ADR-0560). Every statement below names
the file or the command it comes from. "Run" means run for this report on
the stated interpreter; a value not produced by a run is not given.

## 1. What was implemented

| Item | Where | Ledger rows |
|---|---|---|
| Monomial bases of total degree with an optional box, graded order, product rows, size guard | `src/uncertis/numerics/differential_algebra/monomials.py` | SP-01-01, SP-01-05 |
| Truncated series: ring and field operations, 18 unary functions, `atan2`, `hypot`, `fsum`, powers, derivative, antiderivative, derivative tensors, evaluation, substitution, rational and floating kinds | `src/uncertis/numerics/differential_algebra/series.py` | SP-01-01 to SP-01-04 |
| Taylor maps: expansion of a program, Jacobian, derivative tensors, evaluation, checked composition | `src/uncertis/numerics/differential_algebra/maps.py` | SP-01-03 |
| Sparsity pattern with compressed arrays, set operations and three graphs | `src/uncertis/numerics/autodiff/sparse/pattern.py` | SP-02-01 |
| Detection: forward and reverse dependency propagation, second-order coupling, branch flag, refusal of conversions | `src/uncertis/numerics/autodiff/sparse/detection.py` | SP-02-02 |
| Greedy proper, star and acyclic colorings, five vertex orders, column and row partitions, four validators | `src/uncertis/numerics/autodiff/sparse/coloring.py` | SP-02-04 |
| Seed matrices, plans (forward, reverse, split), direct and substitution recovery, `sparse_jacobian`, `sparse_hessian`, checked supplied patterns | `src/uncertis/numerics/autodiff/sparse/compression.py` | SP-02-03, SP-02-05 to SP-02-08 |

The two packages export 11 and 31 names, and `uncertis.numerics` re-exports
fourteen entry points of them, so the generated API reference counts 7044
entries against 6988 before (`docs/api-reference.md`). All 56 new entries
are labelled experimental (`MODULE_STABILITY` in
`src/uncertis/core/stability.py`). No existing name was removed or changed
by this stage: a comparison of `docs/api-signatures.json` with the version
at the base commit gives 0 removed and 56 added entries. Two entries of
`uncertis.measurement` (`GuentherPossoloMonteCarlo`, `QuadraticGainInverse`)
differ because the committed snapshot was already behind the source at the
base commit; the regenerated file brings them up to date.

## 2. What was verified independently

References that do not import the code under test:

- `tests/structure_oracles.py`: exact rational polynomial arithmetic on
  exponent tuples, closed forms, brute-force graph validators and an
  exhaustive chromatic number, exact matrix products, and thirteen problems
  with hand-derived patterns, Jacobians, gradients and Hessians. It is
  tested in `tests/test_structure_oracles.py`.
- `mpmath` at 40 digits for the mixed partial derivatives of the elementary
  functions.
- The dense forward mode of the library (`numerics.autodiff.forward`), a
  separately written route to first and second derivatives.

The three new test files, each run alone (`python -m pytest -q <file>`; the 3.11 and 3.13 interpreters through `uv run --python`):

| Test file | Python 3.11.15 | Python 3.12.1 | Python 3.13.14 |
|---|---|---|---|
| `tests/test_differential_algebra.py` | 98 passed, 1104 subtests | 98 passed, 1104 subtests | 98 passed, 1104 subtests |
| `tests/test_sparse_autodiff.py` | 57 passed, 598 subtests | 57 passed, 598 subtests | 57 passed, 598 subtests |
| `tests/test_structure_oracles.py` | 48 passed, 510 subtests | 48 passed, 510 subtests | 48 passed, 510 subtests |

Lint and types: `ruff check .` (ruff 0.16.10, inside the range pinned in `pyproject.toml`) reports no finding; `ruff format --check` passes on the new source and test files. `mypy src/uncertis` reports no issue in 1067 source files.

Guard tests of the generated and registered artefacts, Python 3.12.1:

| Guard test | Result |
|---|---|
| `tests/test_documentation_contract.py` | 7 passed |
| `tests/test_api_reference.py` | 2 passed |
| `tests/test_math_reference.py` | 8 passed, 7918 subtests passed |
| `tests/test_stability.py` | 5 passed |
| `tests/test_architecture.py` | 2 passed |
| `tests/test_release_evidence.py` | 66 passed, 187 subtests passed |
| `tests/test_verification_helpers.py` | 1 failed, 41 passed, 2 skipped, 592 subtests passed |
| `tests/test_oracle_registry.py` | 61 passed, 21 subtests passed |
| `tests/test_documentation_examples.py` | 89 passed, 5 warnings, 920 subtests passed |
| `tests/test_presentation.py` | 2 failed, 10 passed, 524 subtests passed |
| `tests/test_measurement_protocols.py` | 39 passed, 14 subtests passed |
| `tests/test_sbom.py` | 37 passed, 32 subtests passed |
| `tests/test_guide_figures.py` | 8 passed, 790 subtests passed |

Two guard files fail, and neither failure comes from this stage. `tests/test_verification_helpers.py` fails on the anchor of the registered mutant `adr0494_running_moments_mean_of_extremes_overflows` in `stats/descriptive/streaming.py`; this stage changes neither that file nor that entry (its change to `tools/mutation_check.py` is 523 added lines and no removed line). `tests/test_presentation.py` fails twice because the stored deck data hold `tests_floor: 17600` against a fresh value of 19700; the three new test files add 203 tests, so the fresh value was far above 17600 before them. Both were left as they are, because they are repaired elsewhere. The whole test suite was not run for this stage: `NOT_RUN`.

The three new test files also pass in a Linux container (`python:3.11-slim`, Python 3.11.18, glibc 2.41, `pytest` and `mpmath` installed in the container): 98 passed with 1104 subtests, 57 passed with 598 subtests, 48 passed with 510 subtests. The guard tests and the mutants were not run on Linux.

What the tests establish:

- **Series.** In rational arithmetic the coefficients of sums, products,
  powers, quotients, derivatives, antiderivatives, substitutions and
  compositions are equal (`==`) to the oracle polynomials; the factorial
  normalisation is checked on indices with repeated entries; the Taylor
  coefficients of the elementary functions agree with 40-digit references
  within `1e-10 max(1, |reference|)` (orders 4 and 5 in two variables,
  order 6 in one); kinks,
  domain errors, size limits and the separation of rational and floating
  series raise as documented (`tests/test_differential_algebra.py`).
- **Patterns and detection.** Forward and reverse detection return exactly
  the hand-derived pattern on the nine Jacobian problems, and the
  second-order detection exactly the hand-derived Hessian pattern on the
  four scalar problems; entries whose derivative vanishes at the point stay
  in the pattern; a branch sets the flag; `float()` of an operand is refused
  (`tests/test_sparse_autodiff.py`, class `DetectionTests`).
- **Colorings.** Every coloring returned for every order passes the
  brute-force validator of its kind; proper colorings stay within the
  maximum degree plus one and never fall below the exhaustive chromatic
  number; the library validators agree with the brute-force ones on all
  `3^5` colorings of six seeded graphs (class `ColoringTests`).
- **Recovery.** From products computed exactly by the oracle, every plan
  returns the integer matrix it was given, both triangles for Hessians
  (class `RecoveryTests`). The drivers reproduce the analytic Jacobians and
  Hessians of the thirteen problems for every method and order, and agree
  with the dense forward mode at a general point (classes
  `SparseJacobianTests`, `SparseHessianTests`).
- **Counts** (asserted in the tests, read from the result records):

| Pattern | Sizes tested | Sweeps | Dense cost |
|---|---|---|---|
| Tridiagonal Jacobian | 3, 5, 50, 400 | 3 forward tangents | `n` |
| Band with `l` sub- and `u` superdiagonals (pattern only) | 5, 17, 60 | `l + u + 1` | `n` |
| Block diagonal Jacobian, blocks of 3 | 2, 9, 40 blocks | 3 | `n` |
| Diagonal Jacobian | 2, 30, 300 | 1 | `n` |
| Arrowhead Jacobian | 4, 40, 200 | 3 (1 reverse sweep, 2 tangents) | `n` |
| Chained Rosenbrock Hessian | 4, 30, 200 | 3 direct, 2 by substitution | `n` |
| Arrow function Hessian | 3, 25, 120 | 2 | `n` |

These are numbers of derivative sweeps. They are not times.

## 3. Mutation results

`python tools/mutation_check.py --only structure_` on Python 3.12.1: 32 mutants, 32 killed, 0 survived, 0 invalid or in error; score killed / (killed + survived) = 1.00. The run reports the source and tests tree unchanged and exits with 0. Every mutant is a textual change of the stage A source, run on a temporary copy against the unittest ids registered with it (`tools/mutation_check.py`, origin `ADR-0560`).

| Defect class | Mutants | Killed | Names (prefix `structure_`) |
|---|---|---|---|
| Incorrect factorial normalization | 4 | 4 | `series_factorial_is_dropped`, `series_factorial_is_applied_twice`, `series_tensor_factorial_is_dropped`, `series_directional_factorial_is_dropped` |
| Incorrect multi-index multiplication | 4 | 4 | `series_product_skips_a_pair`, `series_product_row_drops_the_top_degree`, `series_product_lands_on_another_monomial`, `series_quotient_skips_a_term` |
| Wrong polynomial truncation | 3 | 3 | `series_derivative_keeps_the_order`, `series_truncation_keeps_one_degree_more`, `series_common_basis_takes_the_higher_order` |
| Missing mixed derivatives | 1 | 1 | `series_hessian_misses_the_mixed_term` |
| Other derivative defects (not on the programme's list) | 2 | 2 | `series_derivative_factor_is_dropped`, `map_jacobian_is_transposed` |
| Incorrect map composition | 3 | 3 | `map_composition_keeps_the_inner_constant`, `map_composition_reverses_the_arguments`, `map_composition_takes_the_higher_order` |
| Missing structural nonzero | 4 | 4 | `sparse_product_drops_a_dependency`, `sparse_reverse_detection_follows_one_parent`, `sparse_product_is_not_coupled`, `sparse_coupling_is_one_sided` |
| Invalid coloring | 4 | 4 | `sparse_column_coloring_ignores_a_row`, `sparse_star_coloring_misses_end_paths`, `sparse_acyclic_coloring_skips_the_cycle_search`, `sparse_star_validator_accepts_proper_colorings` |
| Incorrect seed matrix | 1 | 1 | `sparse_seed_matrix_is_cumulative` |
| Incorrect compressed derivative recovery | 4 | 4 | `sparse_recovery_reads_the_first_column_color`, `sparse_split_reads_the_wrong_product`, `sparse_direct_recovery_reads_a_sum`, `sparse_substitution_skips_the_subtraction` |
| Missing symmetric Hessian entries | 1 | 1 | `sparse_hessian_lower_triangle_is_dropped` |
| Supplied pattern not checked (not on the programme's list) | 1 | 1 | `sparse_pattern_check_is_reversed` |

The classes "missing interval remainder" and "incorrect subdomain mass" of
the programme's list are not applicable: stage A has no remainder bound and
no domain splitting.

## 4. What was proved

Nothing was proved formally. No Lean file was added; ledger row SP-10-01
stays `proposed`. The equation registry carries short written proofs for the
truncated product being a ring operation ([EQ-DA-PRODUCT-001]), for
composition of truncations ([EQ-DA-COMPOSE-001]), for the second-order
coupling rule ([EQ-AD-SPARSITY-003]) and for direct recovery from a star
coloring ([EQ-AD-COMPRESS-003]). They are arguments on paper, checked by
tests on instances, not machine-checked proofs.

## 5. What was accelerated, and what was only made possible

- **Fewer derivative sweeps** for sparse Jacobians and Hessians, as in the
  table of section 2. This is a count, established by the tests.
- **No time or memory was measured.** The machine was under load from other
  work for the whole stage, and the implementation is pure Python. Whether
  3 tangents of a sparse plan beat `n` tangents of the dense route in wall
  time at a given `n` is not known from this stage. Benchmark B of the
  ledger stays `NOT_RUN`.
- **Made possible, not accelerated:** mixed partial derivatives of any order
  within the truncation from one evaluation, composition of local maps, and
  exact rational expansions. Before this stage the library had first and
  second derivatives only.

## 6. Defects and negative findings

| ID | Severity | Finding | State |
|---|---|---|---|
| SA-01 | P3 | `monomial_basis(2, 2.0)` returned a cached basis after `monomial_basis(2, 2)` (the cache compares keys by equality), where the constructor raises `TypeError` | fixed; the failing test `TestMonomialBasis.test_cached_constructor_still_validates_types` was written first |
| SA-02 | limitation | Recovery by substitution returns the entries of size `1e-8` of a chain with couplings from `1e8` to `1e-8` with a relative error of order one (absolute error near the rounding of the largest entry); direct recovery is exact there | documented in [EQ-AD-COMPRESS-004] and in the docstrings; asserted by `SparseHessianTests.test_substitution_loses_small_entries_next_to_large_ones` |
| SA-03 | limitation | The series arithmetic refuses `admath.lgamma`, `digamma` and `trigamma` | stated in the CHANGELOG; no rule was written |
| SA-04 | limitation | The Hessian pattern is a superset: it includes couplings of intermediate values that do not reach the output | stated in [EQ-AD-SPARSITY-003]; equality holds on the four verification problems |
| SA-05 | limitation | The split is restricted bidirectional compression; star bicoloring is not implemented | stated in [EQ-AD-COMPRESS-002] |
| SA-06 | limitation | A detected pattern holds for the branches taken at the point; the flag cannot say whether another branch has more entries | stated in the module docstring of the detection |
| SA-07 | limitation | An empty Hessian pattern still uses one tangent (`directions = 1`) | observed in the tests; harmless |
| SA-08 | observation | The committed signature snapshot was behind the source for two names of `uncertis.measurement` at the base commit | outside this stage; the regenerated snapshot is correct for them |

No defect of severity P0 or P1 is open in the stage A code.

## 7. Literature: read and not read

Read in part: Gebremedhin, Manne and Pothen (2005), the definitions and the
statements named in `docs/references.md`. Not consulted: Berz (1999),
Neidinger (2013), Griewank and Walther (2008) for this stage, Coleman and
Moré (1983, 1984), Coleman and Verma (1998), Powell and Toint (1979). Their
bibliographic records were checked against Crossref where a record exists;
the Crossref records of Berz (1999) and Neidinger (2013) carry no author
name. The rules of the series arithmetic were derived in the equation
registry and checked against exact arithmetic instead of being taken from a
text. `literature-review.md` has the full table.

Nothing in this stage is claimed to be new. Truncated power series algebra,
dependency propagation, greedy distance-1, star and acyclic colorings and
direct and substitution recovery are established methods; the work here is
an implementation with independent verification inside this library.

## 8. Not run, not done

- Wall-clock and memory benchmarks (ledger benchmarks A and B): `NOT_RUN`.
- Comparison with an established coloring library (SP-02-10): `NOT_RUN`, no
  such library is installed.
- Comparison with an established differential-algebra library: `NOT_RUN`,
  none is installed.
- Lean proofs (SP-10-01): not done.
- `NumericalEvidence` records on the new results (SP-09-01): not done; the
  results carry counts and flags of their own.
- Sparse storage beyond skipping zero coefficients, adaptive order, interval
  remainders, parallel coloring, strategy selection that weighs the cost of
  a sweep: not done.
- No consumer uses the new packages yet (stage B).
- The whole test suite: `NOT_RUN` (the three new test files and the thirteen guard files of section 2 were run).
- Guard tests and mutants on Linux and on Python 3.11 and 3.13: `NOT_RUN` (Python 3.12.1 on Windows only).

## 9. Gate to stage B

The gate of `README.md` asks for three things. Independent references pass: yes, on Python 3.11, 3.12 and 3.13 and in a Linux container (section 2). The listed mutants are killed: yes, 32 of 32 (section 3). Lint and types are clean: yes (section 2). No defect of severity P0 or P1 is open in the stage A code (section 6). Stage B can start on this basis.

Three things stay open and do not block stage B, but should be closed before the two packages lose the experimental label: the benchmarks of section 8, a machine-checked proof of at least the truncated product and the composition rule, and evidence records on the results. The two guard failures of section 2 belong to other work and must be green before this branch is merged.

