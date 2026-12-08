# ADR-0560: Truncated power series algebra and sparse derivatives by coloring

- Status: Accepted
- Date: 2026-12-08

## Context

The library differentiates programs with dual numbers (forward mode) and
with a tape (reverse mode). Both return dense first and second derivatives:
a Jacobian of `n` inputs costs `n` tangents or `m` sweeps whatever its
structure, and derivatives above order two are not available. The audit of
`docs/research/structure-programme/repository-audit.md` records two gaps
that later work depends on.

1. **No arithmetic of truncated power series.** A second-order jet
   recurrence exists inside one surrogate module and nowhere else. Maps of
   higher order (transport of a neighbourhood through a flow, moments of a
   nonlinear map, expansions of implicit functions) have no carrier type.
2. **No use of sparsity in derivatives.** The sparse matrix types of
   `numerics.linalg` store a sparse Jacobian, but no routine produces one in
   fewer derivative sweeps than a dense one. A tridiagonal Jacobian of size
   `n` costs `n` tangents.

This record covers stage A of the programme of
`docs/research/structure-programme/`: the two carriers, with independent
references. It adds no consumer; the existing interfaces are unchanged.

## Decision

1. **Package `numerics.differential_algebra`.** `TruncatedSeries` holds the
   Taylor coefficients `c_alpha = d^alpha f(x0) / alpha!` of a function near
   a point on a `MonomialBasis`, the multi-indices of total degree at most
   `p`, optionally with a largest exponent per variable
   ([EQ-DA-BASIS-001], [EQ-DA-SERIES-001]). Raw partial derivatives
   `alpha! c_alpha` are returned only by methods whose name says
   "derivative". The two normalisations are never mixed in one return value.
2. **Operations.** Sums, products ([EQ-DA-PRODUCT-001]), quotients by forward
   substitution in the degree ([EQ-DA-QUOTIENT-001]), elementary functions by
   a finite Horner sum in the nilpotent part ([EQ-DA-FUNCTION-001]) and the
   inverse trigonometric and error functions from the series of their
   derivative ([EQ-DA-RADIAL-001]); termwise derivative and antiderivative,
   derivative tensors, evaluation and substitution
   ([EQ-DA-DERIVATIVE-001]). Each rule is derived in the equation registry.
3. **One program, three arithmetics.** A series subclasses the tape operand
   of forward mode, so a function written with the arithmetic operators,
   comparisons, `abs` and `admath` runs unchanged on dual numbers, on the
   tape and on series. A comparison reads the constant term, as for dual
   numbers.
4. **Exact and floating coefficients are separate.** A series is either
   rational (`fractions.Fraction`; ring and field operations only) or
   floating; mixing the two raises. A transcendental function of a rational
   series is refused, because its coefficients are not rational.
5. **Size is checked before allocation.** A basis with more than
   `DEFAULT_MAX_COEFFICIENTS = 50000` monomials (or the limit passed) raises
   `SeriesSizeError` with the count `C(d + p, p)` and the cost of one product
   before any table is built.
6. **Points without an expansion raise.** `abs` and `sqrt` at zero, `asin`
   and `acos` at `+-1`, `hypot` at the origin and a quotient by a series
   with zero constant term raise for every order above zero. No derivative
   is invented at a kink.
7. **`TaylorMap` and `taylor_expand`.** A vector function near a point as
   one series per component ([EQ-DA-MAP-001]). `compose` returns the map of
   `G o F` and refuses maps whose centres do not meet: the centre of the
   outer map must equal the image point of the inner map
   ([EQ-DA-COMPOSE-001]). A tolerance can be given; the error it admits is
   not reported.
8. **No remainder bound.** A series is the Taylor polynomial of the program
   and states nothing about the truncation error. Bounded remainders are a
   later stage and a different type.
9. **Package `numerics.autodiff.sparse`.** `SparsityPattern` is a set of
   structurally nonzero positions with its column intersection, row
   intersection and adjacency graphs ([EQ-AD-SPARSITY-001]). Membership is a
   statement about the program or the storage, never about a value.
10. **Detection.** `jacobian_sparsity` evaluates the function once on
    operands that carry the set of inputs a value depends on, forward (sets
    of inputs) or reverse (sets of outputs over the recorded operations)
    ([EQ-AD-SPARSITY-002]); `hessian_sparsity` adds the pairs of inputs that
    each nonlinear operation couples ([EQ-AD-SPARSITY-003]). An entry whose
    derivative vanishes at the point is kept. A comparison or a read of a
    value marks the result `value_dependent`; conversion of an operand to a
    plain number is refused.
11. **Colorings.** Greedy proper colorings with the orders `natural`,
    `largest_first`, `smallest_last`, `incidence_degree` and `saturation`;
    column and row partitions ([EQ-AD-COLOR-001]); star
    ([EQ-AD-COLOR-002]) and acyclic ([EQ-AD-COLOR-003]) colorings of a
    symmetric pattern. No routine claims the fewest colors. Each kind has a
    validator that tests the definition directly.
12. **Compression and recovery.** `sparse_jacobian` detects or takes a
    pattern, plans the sweeps and reads the entries off the compressed
    products: forward by column groups, reverse by row groups
    ([EQ-AD-COMPRESS-001]), or a split in which a few long rows (or columns)
    go to the other mode ([EQ-AD-COMPRESS-002]). `auto` takes the plan with
    the fewest sweeps and states the alternatives and the reason.
    `sparse_hessian` uses one reverse sweep over dual numbers with one
    tangent per color and recovers directly from a star coloring
    ([EQ-AD-COMPRESS-003]) or by substitution from an acyclic coloring
    ([EQ-AD-COMPRESS-004]).
13. **A supplied pattern is checked.** By default it is compared with a
    detection and refused, with a missing position named, if it lacks a
    detected entry. `check="probe"` compares one extra directional
    derivative instead; `check="none"` trusts the pattern and says so in the
    result.
14. **Results carry their counts.** Forward tangents, reverse sweeps,
    function evaluations, detection evaluations, the source of the pattern
    and the `value_dependent` flag are fields of the result. Every structural
    entry is stored, including one whose value is zero at the point.
15. **Placement and status.** Both packages are in `numerics` (layer 0) and
    use the standard library only. Their modules are labelled experimental
    in `MODULE_STABILITY`. `uncertis.numerics` re-exports fourteen entry
    points (the series, basis and map types with their constructors, the
    pattern type, the two detections, three colorings and the two drivers);
    the validators, recovery routines, plans, option tuples and the other
    names are reached through the two subpackages only. A label of a
    module below a package area is carried by the names the area exports
    (ADR-0048), which is why the entry points are exported there.

## Consequences

- A tridiagonal Jacobian needs 3 tangents and a chained Hessian 3 tangents
  (2 by substitution) at every size tested; an arrowhead Jacobian needs 3
  sweeps by the split against `n` in either pure mode.
- One product of two full series multiplies `C(2 d + p, p)` pairs of
  coefficients. The implementation is pure Python: it gives the derivatives
  and their counts, not speed. No wall-clock or memory measurement was made;
  the benchmark rows of the programme ledger stay `NOT_RUN`.
- Substitution recovery subtracts recovered entries from compressed sums. On
  a chain whose couplings fall from `1e8` to `1e-8` it returns the small
  entries with a relative error of order one, while its absolute error stays
  near the rounding of the largest entry; direct recovery returns every
  entry of that chain exactly. The test
  `test_substitution_loses_small_entries_next_to_large_ones` records this.
- The Hessian pattern is a superset: couplings of intermediate values that
  do not reach the output are included.
- The split is a restricted form of bidirectional compression. Star
  bicoloring of the bipartite graph, which can need fewer sweeps, is not
  implemented.
- A pattern detected at one point is valid for the branches taken there. The
  flag says when a branch was taken; it cannot say whether another branch
  has a larger pattern.
- The public surface grows by 42 names (11 and 31), all experimental;
  fourteen of them are also exported from `uncertis.numerics`, so the API
  reference counts 56 more entries. The equation registry grows by 19
  entries and the bibliography by 3.
- One defect of the new code was found by its own tests before this record
  and is fixed in it: `monomial_basis` returned a cached basis for an
  argument of the wrong type that compares equal to a cached key
  (`monomial_basis(2, 2.0)` after `monomial_basis(2, 2)`), where the
  constructor raises `TypeError` (P3).

## Verification

The references do not import the code under test: exact rational
polynomial arithmetic, brute-force graph validators, hand-derived patterns,
Jacobians and Hessians (`tests/structure_oracles.py`, itself tested in
`tests/test_structure_oracles.py`), mixed partial derivatives at 40 digits
(`mpmath`), and the dense forward mode of the library.

| Test file | Python 3.11.15 | Python 3.12.1 | Python 3.13.14 |
|---|---|---|---|
| `tests/test_differential_algebra.py` | 98 passed, 1104 subtests | 98 passed, 1104 subtests | 98 passed, 1104 subtests |
| `tests/test_sparse_autodiff.py` | 57 passed, 598 subtests | 57 passed, 598 subtests | 57 passed, 598 subtests |
| `tests/test_structure_oracles.py` | 48 passed, 510 subtests | 48 passed, 510 subtests | 48 passed, 510 subtests |

- Mutants (`python tools/mutation_check.py --only structure_`): 32 registered, 32 killed, 0 survived.
- `ruff check .` (ruff 0.16.10, inside the range pinned in `pyproject.toml`) reports no finding; `ruff format --check` passes on the new source and test files.
- `mypy src/uncertis` reports no issue in 1067 source files.
- The whole test suite was not run for this record; the guard tests of the generated artefacts were, and `docs/research/structure-programme/stage-a-report.md` lists their results.

## References

- [REF-GEBREMEDHIN-MANNE-POTHEN-2005] (read in part), [REF-BERZ-1999] and
  [REF-NEIDINGER-2013] (not consulted; see `docs/references.md`).
- `docs/research/structure-programme/` (audit, ledger, literature review,
  stage A report).
- ADR-0481 (severity classes), ADR-0048 (stability labels), ADR-0452
  (domain subpackages).
