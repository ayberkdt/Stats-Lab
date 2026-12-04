# ADR-0394: Positive Gaussian cubature from orthogonal arrays and designs

- Status: Accepted (experimental API in `probstat.measurement`)
- Date: 2026-12-04

## Context

The library's Gaussian rules of degree five and seven have negative weights in
the dimensions where they are used most:
- `fifth_degree_rule` from `n = 5`;
- `seventh_degree_rule` for every `n` in the benchmark;
- the Smolyak grid of `uq.sparse_grid_rule` at levels 2 to 4 in every
  dimension of the benchmark.

A negative weight does three things:
- it lets a non-negative integrand get a negative estimate;
- it lets a propagated covariance be indefinite;
- it amplifies noise in the integrand by `sum |w|` (up to 9 919 for the Smolyak
  grid of degree seven at `n = 20`).

The formal work of the positive-cubature programme explains why. All of it is in
`docs/research/positive-gaussian-cubature/README.md` (§1, §2) and
`docs/research/formal-verification/README.md` (§C3c).

- **Support bound.** A positive rule exact for the moments of degree `2m` needs
  a node with `s` non-zero coordinates, where
  `s^(m-1) >= (n + 2)(n + 4)...(n + 2m - 2) / (2m - 1)!!`:
  - `m = 2` is proved in Lean (`PositiveRuleSparsity.dense_node_needed`);
  - `m >= 3` is proved on paper.

  Nodes of the existing rules have at most two or three non-zero coordinates,
  so those rules cannot be positive past `n = 5` (degree five) and `n = 9`
  (degree seven).
- **Cost of full symmetry.** A sign- and permutation-closed positive rule of
  degree four or five needs `2^n + 2n` points. This is proved in Lean
  (`PositiveRuleSymmetric.card_ge`, `PositiveRuleSymmetricOptimal.min_card_eq`)
  and is reached by Stroud 5-3. Positivity in high dimension therefore needs
  dense nodes without the full sign orbit.

Sources:
- **Read through an HTML summary:** Kuperberg, *Numerical cubature using
  error-correcting codes* (2006, Theorem III.1, BCH codes).
- **Not read:** Victoir, *Asymmetric cubature formulae with few points in high
  dimension for symmetric measures* (2004). It is known from secondary
  descriptions as the source of the orthogonal-array idea.
- **Lower bounds, read in full:** Hinrichs and Novak (2007, eq. (1)), which
  quote Möller's bounds.

The Sidon-set codes, the degree-seven equations and search, and the stored
rules are derived here. The literature register is §4 of the note.

## Decision

1. **`positive_gaussian_rule(dimension, degree)`** returns a `PositiveRule`:
   points and weights for `N(0, I_n)`, the degree, a description, the residual
   of the defining equations and the largest radius.
   - **Degree 3.** `2n` axis points.
   - **Degree 5 ([EQ-MEAS-FUS-152]).** Stroud's axis orbit plus a cube orbit
     thinned to the rows of a binary code. The code's generator columns
     `(1, v_i)` have the `v_i` a Sidon set of `F_2^r`, so the rows form an
     orthogonal array of strength 4 closed under negation. This covers
     `n <= 31`.
   - **Degree 7 ([EQ-MEAS-FUS-153]).** A union of equal-magnitude orbits on
     3-designs: all triples, Paley Hadamard 3-designs, and Steiner quadruple
     systems on 8, 10, 16 and 20 points. The signs come from a strength-6 array.
     Every node lies within radius 6. This covers `n <= 20`.
     - The orbit kinds, weights and magnitudes come from an offline search
       (`formal/scripts/build_positive_gaussian_rules.py`) and are stored to 17
       digits.
     - Dimensions 9, 11, 13–15 and 17–19 use the stored rule of a larger
       dimension with the extra coordinates dropped, because that has fewer
       points.
   - **Dimensions 1 and 2.** Tensor Gauss–Hermite at both degrees.
2. **`positive_cubature_expectation` and `positive_cubature_transform`
   ([EQ-MEAS-FUS-155])** place the rule on `N(m, P)` through a lower Cholesky
   factor. They return the expectation, or the mean, covariance and
   cross-covariance of a map. These follow the conventions of the existing
   cubature transforms.
3. **`positive_rule_min_support(dimension, degree)` ([EQ-MEAS-FUS-154])**
   evaluates the support bound.
4. **Degree nine is refused.** No positive rule was found in the orbit
   families tried; `formal/scripts/check_degree9_orbit_families.py` gives an
   LP residual of 0.025, 0.268 and 0.460 at `n = 6, 9, 12`.
5. **Benchmark.** `benchmarks/positive_cubature.py` compares the rules at
   `n = 6, 9, 12, 20` and degrees 5, 7 and 9. It writes
   `benchmarks/results/positive_cubature.json`, and the figures and tables of
   the note are built from that file. The script is not part of
   `benchmarks/run.py`.

## Consequences

Measured on 2026-12-04, one machine (§3 of the note).

- **Gains.**
  - The weights are positive and the noise gain is bounded. `sqrt(sum w^2)` is
    0.22 to 0.056 at degree 5 and 0.15 to 0.0099 at degree 7. The Smolyak grid
    has 17 to 194 at degree 5 and 39 to 1 360 at degree 7.
  - The Smolyak grid's degree-5 covariance was indefinite for 84 to 100 of 200
    random maps; the positive rules had none.
  - The positive rules have fewer points than Smolyak at degree 5 for
    `n = 6, 9, 12` (44, 146, 280 against 85, 181, 313), and at degree 7 for
    `n = 6, 9` (137, 915 against 389, 1 177).
- **Losses.**
  - The positive rules have more points than Smolyak and than the fully
    symmetric rules at `n = 20`: 1 064 against 841 at degree 5, and 12 752
    against 11 561 at degree 7.
  - At degree 7 the fully symmetric rule's worst error (`quadexp`) is smaller.
  - Scrambled Sobol points at the same `N` are more accurate on most of the
    test integrands at `n = 20`.
  - The degree-7 build at `n = 20` takes 1.4 s and 11 MB peak in pure Python.
- **Not provided.** Degree nine; dimensions above 31 (degree 5) and 20
  (degree 7); filters and smoothers built on these rules. The existing
  fifth-, seventh- and ninth-degree rules and the sparse grid are unchanged.
- **Optimality.** The stored degree-7 rules are not claimed to have the fewest
  points. The projections that beat the search's own rules at `n = 9, 11, 13`
  show that the search is not optimal even within its families.
- **Novelty.** Novelty claims are labelled in the note's register (R1–R9).
  None is asserted beyond "potentially novel — literature verification
  incomplete".

## Verification evidence

- `python -m pytest tests/test_measurement_positive_cubature.py`: 19 passed.
  The tests cover:
  - every monomial up to the degree for `n <= 6`;
  - seeded monomials at `n = 9, 12, 20, 31`;
  - exactness of the degree: `x_1^(degree+1)` is not integrated exactly;
  - positivity for every `n`;
  - point counts at both degrees;
  - the radius cap;
  - the strength of the sign codes and the balance of the rows;
  - the 3-design property;
  - the seven equations and the projections;
  - the support bound against the sign change of the existing degree-5 rule
    for `n = 2..11`;
  - linear and quadratic propagation to 1e-12, and a PSD covariance.
- A scratch monomial check of every degree-7 rule for `n = 3..20`: the smallest
  weight is at least 3.3e-5, the weights sum to one to 1e-15, and the largest
  monomial error is 1.8e-14.
- `python formal/scripts/build_positive_gaussian_rules.py --degree 7 --dims
  n-n` reproduces the stored degree-7 rows for `n = 3..20`. Each run takes
  up to about six minutes, nine in parallel. The degree-5 table is reproduced
  by `--degree 5`.
- Full suite after merging `origin/main`, with unittest discovery one file at
  a time:
  - Windows, Python 3.12: 588 files, 13 545 tests. Two files failed on the
    first run: a stale `docs/math-reference` page, and the benchmark record's
    environment stored under `platform` instead of `environment`. Both were
    fixed and both files then passed.
  - Docker `python:3.12-slim` with matplotlib: 588 files, 13 629 tests, no
    failure.
- The new test module passes under Python 3.11.15 on Windows (19 tests).
