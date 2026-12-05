# ADR-0246: Partially balanced incomplete blocks and inter-block recovery

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.blocking.incomplete_blocks` builds and analyses balanced incomplete block designs
only. Work package 07 of the measurement roadmap left two items open: designs
that are balanced in two classes of treatment pairs instead of one (partially
balanced incomplete blocks), and the recovery of inter-block information for
an incomplete block design that is not balanced, with the block variance
estimated from the data.

No source was read for this change. The group divisible class and the two
constructions are classical and are labelled so in the equation records; the
formulas are derived here and each is checked by an independent route in the
tests (counting, dense least squares, a dense generalized least-squares solve
with its own elimination, exact rational arithmetic and a seeded simulation).

## Decision

1. **A new module `measurement.design.blocking.partially_balanced_blocks` (layer 5)**, standard
   library only, that imports `measurement.design.blocking.incomplete_blocks` (a private primality test)
   without changing it:
   - `check_group_divisible`, `GroupDivisibleDesign`, `ibd_concurrence_matrix`
     and `ibd_information_matrix`: the counting check of a group divisible
     design with two associate classes and the information matrix
     [EQ-MEAS-DOE-070];
   - `GroupDivisibleDesign.efficiency`: the two efficiency factors, their
     multiplicities and the harmonic mean [EQ-MEAS-DOE-071];
   - `transversal_group_divisible` (lines of a plane of prime order) and
     `cyclic_group_divisible` (base blocks developed modulo `m n`), both
     accepted only if the counting check passes [EQ-MEAS-DOE-072];
   - `analyze_ibd_intrablock`: reduced normal equations for any connected
     incomplete block design, blocks of unequal size allowed
     [EQ-MEAS-DOE-073];
   - `analyze_ibd_combined`: the combined intra- and inter-block estimate in
     a within/between form, with a known or an estimated block variance ratio
     [EQ-MEAS-DOE-074], and `ibd_reml_objective`, the REML criterion with a
     grid search refined by golden section [EQ-MEAS-DOE-075];
   - `ibd_recovery_study`: a seeded comparison of the variances of the two
     estimators against their exact values [EQ-MEAS-DOE-076].
2. **Constructions are verified, not trusted.** The group divisible class
   requires every pair of one class to concur equally often, so a developed
   base block that does not produce the structure is refused with the counts
   that fail.
3. **The ratio is estimated only where the data identify it.** With
   `b - rank(block means) < 1` there is no inter-block residual and
   `analyze_ibd_combined` refuses to estimate it and asks for the ratio. A
   refined ratio below `1e-8` is reported as the zero boundary.
4. **The REML estimate is not the classical moment estimate.** Even in a
   balanced design the two differ, because the treatment contrasts occur in
   both strata; the tests show the difference rather than assume equality.

## Consequences

- The standard errors of the combined estimate are conditional on the
  estimated ratio and ignore its uncertainty; a Kenward-Roger style
  correction is not provided. With a ratio on the zero boundary the combined
  estimate is the pooled analysis, which is wrong if blocks do differ.
- The REML search is a half-decade grid with golden-section refinement of the
  best cell; an objective with a second local minimum inside a cell is not
  detected. The cost is a few tens of milliseconds for a design of a few
  dozen runs; the dense matrices are `v x v`, so very large designs are fine
  in memory but not tuned.
- Only two associate classes with equal group sizes are provided. Rectangular,
  triangular and cyclic partially balanced designs with more classes, and
  constructions of group divisible designs beyond the two given, are not.
- The combined estimate allows treatments that are not connected through the
  blocks (the block means link them); the intra-block analysis refuses them.

## Verification evidence

`tests/test_design_partially_balanced_blocks.py` (no roadmap fixture; oracles
recomputed in the tests):

- Transversal designs `(n, m)` = (3,2), (3,3), (5,3), (5,4), (7,3), (7,7):
  concurrences counted with `Counter` are `0` within a group and `1` between,
  `b = n^2`, `r = n`, `k = m`. Cyclic: base block (0,1,3) mod 6 gives
  `(lambda_1, lambda_2) = (2, 1)` as its differences do (the difference 3
  twice, the others once), mod 8 with groups mod 4 gives `(0, 1)`, two base
  blocks give `(4, 2)` with `b = 12`; base block (0,1,2) mod 6, a non-prime
  order, `m > n`, a repeated residue and a design with a block removed are
  refused.
- Information matrix: equals the dense block-elimination `T' (I - P_B) T` and
  the closed form `r I - (r I + lambda_1 A_1 + lambda_2 A_2) / k` on five
  designs to `1e-12` (asserted); eigenvalue relations on explicit vectors to
  `1e-12`; efficiency factors `(8/9, 2/3)` (average `0.784314`) and
  `(2/3, 1)` (average `0.7`) equal the hand values to `1e-15`; the average
  equals `(v - 1) / (r tr C^+)` from an exact rational inverse to `1e-12`. A
  balanced design of all 3-subsets of 6 treatments with groups of two gives
  `lambda_1 = lambda_2 = 4`, both factors `0.8` and `C = (lambda v / k) (I - J / v)`.
  The variance factor of `tau_0 - tau_1` is `3/16 + 1/4 = 7/16`.
- Intra-block analysis: effects equal a Householder QR fit of block and
  treatment dummies to `8.9e-16`, `1.0e-15` and `3.3e-16` on the cyclic design
  (`v = 6, b = 12`), the transversal design (`v = 15, b = 25`) and an
  unbalanced layout (`v = 5`, ten blocks of sizes 2 to 4); for the balanced
  design the effects equal `measurement.design.analyze_bibd` to `1.9e-16` and the error
  mean square, treatment sum of squares, p value and the standard error of a
  difference to `1e-12` (asserted). Disconnected treatments, shape errors and
  no error degrees of freedom are refused.
- Combined estimate: against a dense generalized least-squares solve with the
  full `n x n` matrix and its own elimination, at the REML ratio, the centred
  effects differ by at most `1.7e-16`, `1.3e-14` and `4.4e-16`, the covariance
  factors by `8.3e-17`, `1.2e-15` and `2.2e-16`, the error variance by
  `2.2e-16`, `1.4e-15` and `0.0` (three designs, asserted `1e-10`); at fixed
  ratios 0, 0.37 and 4 the effects differ by at most `1.8e-14`; a disconnected
  design is refused by the intra-block analysis and the combined effects equal
  the dense solve to `2.7e-15`; at ratios `1e4, 1e6, 1e8` the difference from
  the intra-block effects is `2.0e-5, 2.0e-7, 2.0e-9` (falls like `1 / rho`);
  at ratio zero the effects equal the centred treatment means.
- REML: the objective equals the dense one (`log |V0|`, `log |X' V0^-1 X|`,
  weighted residual by elimination) with a worst relative difference `2.7e-15`;
  no point of a dense scan of 41 ratios lies below the estimate for the seeds
  3 and 12 (`1.0719` and `5.9444`) and the neighbours of the estimate are
  higher; the interior estimates of the three designs are `1.267`, `2.475`,
  `1.682`; of 24 seeded fits of the cyclic design seven are on the zero
  boundary and seventeen interior. In a balanced design (seed 3) the REML ratio
  `1.1169` differs from the two-strata moment ratio `1.4351`. A design with
  `b = v` and full-rank block means is refused.
- Seeded comparison (cyclic design, contrast `tau_0 - tau_1`, exact intra-block
  variance `7/16`, 160 replications): with block standard deviation 0.7 the
  intra-block mean square error is `0.4384` (MCSE `0.0490`, within 3 MCSE of
  `0.4375`, asserted), the combined `0.3727` (`0.0417`, known-ratio theory
  `0.3864`) and the paired difference `0.0657` (`0.0231`); with block standard
  deviation 0 the intra-block value `0.3243` (MCSE `0.0363`) is 3.1 MCSE below
  `0.4375` (not asserted; a separate 700-replication run gives `0.4373` with
  MCSE `0.0234`), the combined `0.2735` (known-ratio theory `1/3`) and the
  paired difference `0.0508` (`0.0196`) with 75 zero ratios.
