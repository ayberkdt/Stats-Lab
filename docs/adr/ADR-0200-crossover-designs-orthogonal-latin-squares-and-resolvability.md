# ADR-0200: Crossover designs, orthogonal Latin squares and resolvability

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 07 of the measurement roadmap lists crossover designs,
Graeco-Latin squares of further orders and resolvable block designs as open.
`measurement.design.blocking.incomplete_blocks` builds Graeco-Latin squares only for odd primes and for
order 4 (ADR-0177) and has no test for resolvability.

## Decision

1. **New module `measurement.design.blocking.crossover` (layer 5)**, standard library only, with
   `measurement.design.blocking.incomplete_blocks` imported and not edited:
   - `williams_design`, `carryover_balance`, `CrossoverDesign`,
     `CarryoverBalance`: the cyclic construction for `t` treatments in `t`
     periods, one square for even `t`, two (the second reversed) for odd `t`,
     counted for successive-pair balance before it is returned
     [EQ-MEAS-DOE-030];
   - `analyze_crossover`, `CrossoverFit`: least squares for the additive model
     with subject, period, direct and first-order carryover effects under
     sum-to-zero coding; the normal equations are integer matrices inverted in
     rational arithmetic, so singularity is exact and the variance factors are
     exact fractions [EQ-MEAS-DOE-031];
   - `finite_field`, `FiniteField`, `mols`, `graeco_latin_pair`, `check_mols`,
     `MolsCheck`: GF(q) tables for primes and for 4, 8, 9 with the stated
     polynomials, `L_c(i, j) = c i + j` [EQ-MEAS-DOE-032];
   - `affine_plane_from_mols` [EQ-MEAS-DOE-033];
   - `resolvability`, `Resolvability`, `check_resolution`: exact enumeration of
     parallel classes and exact cover of the blocks by classes, with a limit
     that raises instead of guessing [EQ-MEAS-DOE-034].
2. **Refusals state the reason.** Order 6 names Tarry's result as the task
   gives it (not re-derived or searched here), orders 1 and 2 have no pair,
   order 10 and other non-prime-power orders are "not constructed".
3. **Conventions are explicit.** Treatment and carryover effects are
   reported centred (sum zero); no carryover is assumed in the first period;
   subjects are fixed effects.

## Consequences

- Graeco-Latin squares exist in the library for orders 3, 4, 5, 7, 8 and 9
  (`measurement.design.blocking.incomplete_blocks.orthogonal_latin_squares` is unchanged and still stops
  at primes and 4).
- Not started: crossover designs balanced for second-order carryover, designs
  with fewer periods than treatments (extra-period and Balaam designs),
  random subject effects, interactions of carryover with treatment, order 6
  non-existence by exhaustive search, orders 10 and 12 and other
  non-prime-power orders, partially balanced block designs and inter-block
  information, and randomization plans for crossover designs.
- The resolution search is exponential in the worst case; it is meant for the
  small designs of a laboratory (a few hundred blocks).

## Verification evidence

`tests/test_design_crossover.py` (27 tests). The roadmap has no stored fixture
for these tools, so every expected value is recomputed by an independent route:

- Williams designs, `t = 2 .. 9`: every ordered pair of different treatments
  occurs once (even `t`) or twice (odd `t`) by enumeration; one square of
  `t = 5` is shown unbalanced.
- Estimation, `t = 3, 4, 5, 7`: noise-free effects recovered within 1e-9;
  exact variance factors `5/12` and `3/4` (`t = 3`), `11/20` and `4/5`
  (`t = 4`), equal to a reference-coded Cholesky fit within 1e-10; a seeded
  simulation (500 replications) within four standard errors for the variance
  and the residual mean square; the 3 x 3 cyclic square is saturated (no
  residual degrees of freedom).
- Fields and MOLS: no root of the three polynomials in the base field; the
  `n - 1` squares of orders 3, 4, 5, 7, 8, 9 are Latin and every pair has `n^2`
  distinct symbol pairs; for `n = 3, 4, 5, 7` the squares equal those of
  `orthogonal_latin_squares`; orders 6, 10, 12, 1, 2, 0 are refused; no
  orthogonal pair of order 2 by enumeration.
- Affine planes from MOLS: parameters `(n^2, n^2 + n, n + 1, n, 1)` and
  `n + 1` parallel classes for `n = 3, 4, 5, 7, 8, 9`; one line through any
  two points for `n = 4, 8, 9`; a design with duplicated blocks has parallel
  classes but no resolution; the 2-(6, 3, 2) designs from complementary pairs
  have no parallel class (brute-force matching agrees); the Fano plane fails
  `k | v`; the search limit raises.
