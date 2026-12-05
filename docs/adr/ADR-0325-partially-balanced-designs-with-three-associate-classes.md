# ADR-0325: Partially balanced designs with three associate classes

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.blocking.partially_balanced_blocks` handles group divisible designs, whose
association scheme has two classes, and the intrablock and combined analyses
of any incomplete block design. Designs that are partially balanced on a
scheme with three classes (the rectangular scheme, in which treatments lie on
an `m x n` grid and a pair is "same row", "same column" or "neither", and the
cubic scheme of `s^3` treatments) had no check, no efficiency factors and no
constructor.

No source was read for this change. The intersection numbers of the
rectangular scheme, the eigenvalues of its association matrices, the
efficiency factors, the variances of elementary contrasts of each class and
the concurrences of a product design are derived here and each is checked by
an independent route in the tests. The Bose-Mesner algebra of a commutative
association scheme, the Krawtchouk form of the eigenvalues of the Hamming
scheme (the cubic scheme) and the notion of a partially balanced incomplete
block design are classical and were not read; the cubic eigenvalues are
checked against Jacobi eigenvalues of the dense matrices and against
idempotents built from them.

## Decision

1. **New module `measurement.design.blocking.three_class_blocks` (layer 5)**, standard library only,
   reusing `ibd_concurrence_matrix`, `ibd_information_matrix` and
   `analyze_ibd_intrablock` from `measurement.design.blocking.partially_balanced_blocks` without
   changing that module. The public names are exported from `uncertis.measurement.design`:
   - `AssociationScheme`, `SchemeEigenspace`, `rectangular_scheme`,
     `cubic_scheme`: a scheme stored as its class matrix, valencies and the
     eigenvalue table on the three nontrivial common eigenspaces
     [EQ-MEAS-DOE-140], [EQ-MEAS-DOE-141];
   - `scheme_axioms` and `SchemeCheck`: the axioms decided from integer
     products of the association matrices, returning the intersection numbers
     `p^k_ij`; `check_scheme_eigenstructure`: the residual of the idempotent
     identities built from a stored table [EQ-MEAS-DOE-140],
     [EQ-MEAS-DOE-141];
   - `check_three_class`, `ThreeClassCheck`, `ThreeClassParameters`: the
     counting check of partial balance. For each class the reference is the
     most common concurrence (ties to the smallest value), and the first pair
     of the class that differs from it is named with a reference pair
     [EQ-MEAS-DOE-142];
   - `ThreeClassDesign`: validation at construction, the information matrix,
     the three eigenvalues and efficiency factors (`ThreeClassEfficiency`),
     the variance of an elementary contrast of each class, and
     `analyze_intrablock`, a call of the existing `analyze_ibd_intrablock`
     [EQ-MEAS-DOE-143], [EQ-MEAS-DOE-144];
   - `product_blocks`, `rectangular_product_design`, `cubic_product_design`:
     product constructions, accepted only when the counting check passes
     [EQ-MEAS-DOE-145].
2. **Exact arithmetic for the spectrum.** The eigenvalues of the information
   matrix, the efficiency factors and the contrast variances are computed with
   `fractions.Fraction`; a vanishing factor (a disconnected design) and a
   vanishing weight are therefore decided exactly, and no tolerance appears in
   the module. A class whose contrast loads an eigenspace with a zero
   eigenvalue has variance infinity; a class that does not load it keeps its
   finite variance.
3. **Equal block size and replication are required.** Blocks of unequal size
   are refused by the check; the efficiency formulas use `C = r I - N N' / k`.
4. **The eigenvalue table is validated in two steps.** `AssociationScheme`
   checks necessary identities (valencies and multiplicities at least 1,
   multiplicities add up to `v - 1`, the trace of each `A_i` is zero).
   `ThreeClassDesign` then verifies in exact integer arithmetic that the
   axioms hold, that each eigenspace gives a character of the algebra
   (`P_e(i) P_e(j) = sum_k p^k_ij P_e(k) + delta_ij n_i`) and that the three
   tuples differ from each other and from the valencies; since the Bose-Mesner algebra (commutative and semisimple) has exactly four
   characters (classical, not read), these conditions with the traces fix the
   table and the multiplicities. Only integer tables can be represented, the
   checks being exact integer arithmetic. `check_scheme_eigenstructure` remains as a
   residual check on the idempotents.

## Consequences

- Only the rectangular and cubic schemes are provided; another three-class
  scheme needs its own eigenvalue table, which `AssociationScheme` accepts
  (and `check_scheme_eigenstructure` can confirm) but which is not generated
  here.
- The only constructors are products of two block designs on the rows and
  columns, and of one design used on three coordinates; both need factor
  designs in which every pair concurs equally (a balanced incomplete block
  design, or one block holding all treatments). No search for a design with
  prescribed `lambda_1, lambda_2, lambda_3` is made, and no optimality claim
  is made for the products.
- The combined (inter-block) analysis of the existing module is not
  specialised for these designs and was not run on them in the tests.
- The variances are those of the intrablock estimate with the error variance
  factored out; they do not account for an estimated error variance.

## Verification evidence

Test file `tests/test_design_three_class_blocks.py` (31 tests, no roadmap
fixture; no test name carries an `FX-` identifier). Python 3.12 under pytest
and Python 3.11.15 and 3.13.14 under unittest all pass.

- Intersection numbers: the matrix products of `scheme_axioms` equal a count
  over all triples of treatments on the rectangular schemes 2x2, 2x3, 3x4 and
  4x5 and on the cubic schemes with `s = 2` and `s = 3`; the closed forms
  (`A_1^2 = (n - 2) A_1 + (n - 1) A_0` and the five other products, in
  [EQ-MEAS-DOE-140]) equal the counted numbers on the grids 2x2, 2x5, 3x3, 3x4,
  4x5 and 5x3; the cubic scheme with `s = 4` (64 treatments) satisfies the
  axioms; a decomposition of the complete graph on 7 vertices into three
  2-regular graphs whose matrices do not commute is refused.
- Eigenstructure: the Jacobi eigenvalues of each dense `A_i` of the schemes
  3x4, 2x5, cubic 2 and cubic 3 equal the stored table to 1e-12; the idempotent
  residual of `check_scheme_eigenstructure` is 0.0 on 2x2, 3x4 and the cubic
  scheme with `s = 2`, and 1.1e-16 on 2x6 and the cubic scheme with `s = 3`
  (a run of the function); a table changed on purpose with unchanged traces
  gives a residual above 0.1.
- Efficiency factors (1): on the designs 4x5 (`v = 20`, `b = 60`, `r = 18`,
  `k = 6`, `lambda = (9, 6, 3)`, theta (12, 15, 17), factors 0.666667,
  0.833333, 0.944444, harmonic mean 0.863406), 3x4 (`(2, 3, 1)`, theta (4.5, 4,
  5.5)), 3x3 (`(1, 2, 1)`, theta (2, 1.5, 2), factors (1, 0.75, 1) by hand), the
  rows-as-blocks 2x3 design (`(1, 0, 0)`, row factor exactly 0, not connected)
  and the cubic design from pairs of 3 treatments (`(4, 2, 1)`, factors 0.75,
  0.9375, 0.984375), the Jacobi eigenvalues of the dense `ibd_information_matrix`
  equal the three `theta_e` with multiplicities and a zero, to 1e-12 (largest
  differences 6.0e-14, 2.2e-14, 2.2e-15, 2.2e-16, 5.8e-14 in a run); two
  further designs that are not products (the 30 pairs of cells in one row or
  column of the 3x4 grid, `lambda = (1, 1, 0)`, factors 0.3, 0.4, 0.7; the 27
  lines of the 3^3 cube, `lambda = (1, 0, 0)`, factors 1/3, 2/3, 1; hand
  values) agree too, with differences 1.1e-14 and 2.3e-14; with all
  three concurrences equal (all 3-subsets of 6 treatments on 2x3, all 3-subsets
  of 8 on the cube of 2 levels) every factor equals `lambda v / (r k)` to 1e-15.
- Contrast variances (2): for every pair of treatments of the seven designs the
  variance factor equals `d' C^+ d` with a Moore-Penrose inverse built from the
  Jacobi decomposition of the dense matrix (largest relative differences 2.0e-15,
  1.1e-15, 8.9e-16, 0, 5.1e-15, 6.7e-15, 2.4e-15 in a run), and the pairs of the 2x3 rows-as-blocks
  design that load the null space are infinite; the three values of the 4x5
  design are 0.121569, 0.127451 and 0.131373 and equal the hand formulas at
  relative 1e-13.
- Intrablock analysis (3): through `ThreeClassDesign.analyze_intrablock` the
  fit of a noise-free response on the 3x4 design recovers the effects to 1e-10,
  its variance factor equals the one of the module for every pair at relative
  1e-12, with error degrees of freedom 4 x 18 - 18 - 12 + 1; for treatment
  effects in the row or column eigenspace of the 4x5 design, the adjusted
  treatment sum of squares equals `theta_e |tau|^2` at relative 1e-12.
- Refusals (4): an oracle that knows the original design, and so which
  pairs changed their concurrence, shows that the named pair is a changed pair
  and the reference pair is not, after replacing one treatment of one block of
  the 3x4 design (cell 5 by cell 11, which breaks the first pair of class 3),
  of the 4x5 design (cell 0 by cell 19 in block 0, the named pair is (0, 1)),
  after a change that leaves the first pair of every class alone, and after
  exchanging two labels (cells (0, 1) and (1, 0)); exchanging two rows of the
  3x4 grid is accepted with the same parameters and variances, and the
  transposition of the 3x3 grid is accepted with the concurrences of classes
  1 and 2 exchanged. A class with no pair, an eigenspace of dimension 0 and a
  table with correct traces but wrong eigenvalues (refused when a design is
  built) raise `ValueError`; non-integer treatments or counts in
  `product_blocks` and a boolean treatment in `variance_factor` are refused;
  unequal
  block size, a repeated treatment, a treatment outside the range, unequal
  replication and an empty design are refused with their own messages; a
  factor design with unequal pair counts gives no product design.
- Products: the parameters of the four product designs equal `r_1 r_2`,
  `r_1 mu_2`, `mu_1 r_2`, `mu_1 mu_2` and `r^(3 - d) mu^d`.
- Not checked: the combined analysis on these designs, schemes other than the
  two built in, and any statement about optimality.
