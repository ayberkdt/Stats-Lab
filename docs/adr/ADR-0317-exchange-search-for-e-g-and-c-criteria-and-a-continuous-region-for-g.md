# ADR-0317: Exchange search for the E, G and c criteria of a split-plot design and a continuous region for the G criterion

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.split_plot.egc_criteria` evaluates the E criterion (the smallest
eigenvalue of the information), the G criterion (the largest prediction
variance over a finite candidate set) and the c criterion (the variance of a
stated linear combination) of a split-plot design at a known variance ratio,
but only evaluates them; the coordinate exchange of `measurement.design.split_plot.d_optimal`
improves the D criterion and `measurement.design.split_plot.ai_criteria` improves A, I and D.
No routine searched for E-, G- or c-optimal designs, and the G value was a
maximum over the points supplied, never over a continuous region. Both were
listed as not started in work package 07.

No source was read for this change. The three criteria, coordinate exchange
as a heuristic and compass search for smooth functions are classical and were
not read. The acceptance rule of the exchange (value comparison with a
ranking of singular designs), the projection onto the region and the
statements about what the reported values are, are derived here and checked
by independent routes in the tests. The Kiefer-Wolfowitz equivalence of the D
and G criteria of approximate designs is classical, was not read and is only
context: nothing here uses or asserts it, and it does not apply to the exact
split-plot designs searched.

## Decision

1. **New module `measurement.design.split_plot.egc_exchange`**, standard library
   only, built on `measurement.design.split_plot.d_optimal.split_plot_information` and the
   criteria of `measurement.design.split_plot.egc_criteria`, which it does not change.
   The public names are exported from `uncertis.measurement.design`:
   - `split_plot_egc_exchange` and `SplitPlotEGCResult`: random restarts
     from a seed, then a coordinate exchange over the hard-to-change settings
     of a whole plot and the easy-to-change settings of a run, for
     `criterion` equal to `"e"`, `"g"` or `"c"` [EQ-MEAS-DOE-130];
   - `split_plot_egc_improve`: the same sweeps from a given design;
   - `split_plot_g_maximum` and `SplitPlotGMaximum`: the largest
     prediction variance over a box or a ball by a multistart compass search
     [EQ-MEAS-DOE-131].
   The names carry `egc` because `split_plot_criterion_exchange` already
   exists in `measurement.design.split_plot.ai_criteria` for the A, I and D criteria.
2. **The exchange compares criterion values only.** No gradient, no
   derivative of an eigenvalue and no subgradient of a maximum is used, so a
   tie of eigenvalues (E) or a maximum that moves between region points (G)
   needs no case distinction. A move is accepted when the score improves by
   more than an absolute `1e-12`, so a design is never worse than its start.
3. **Singular designs.** An information with `lambda_min <= 1e-10
   lambda_max` has no finite G or c value. It is ranked below every
   nonsingular design and, among singular ones, by the number of eigenvalues
   above the threshold and then by the sum of their logarithms, so that a
   singular start (for example all runs equal) can gain rank. Ranking
   singular designs by `lambda_min` alone does not suffice (it is `0` for
   every rank-deficient design, so such a start cannot move), and calling a
   design singular only when the Cholesky factorization fails does not suffice
   either: a rank-deficient design with smallest eigenvalue `5.7e-16` (12 runs,
   3 factors, `eta = 0`, seed 2) was factorized by the Cholesky solve of `uncertis.numerics.linalg`
   and gave a finite, rounding-dependent value. The eigenvalue
   threshold is used for all three criteria. As a consequence a design whose
   information is singular is never returned as c-optimal even when `c'
   beta` is estimable from it.
4. **Continuous region.** The maximum of `f(x)' M^-1 f(x)` over a box (default
   `[-1, 1]^q`) or a ball is searched from random starts and, for a box with
   at most 8 factors, from its centre and vertices, by a compass search with
   projection onto the region. Every iterate is feasible, so the reported value
   is attained at the reported point: a lower bound of the supremum, never an
   upper bound. Whether it reaches the supremum is checked against dense
   grids, which are also lower bounds, so the checks cannot prove it.
5. **Not provided:** a point exchange over a candidate set of whole-plot and
   run settings, gradient-based or interior-point maximization, a certificate
   of the global maximum of the prediction variance, the search of designs
   with singular information for which `c' beta` is estimable, and the
   exchange for the three-stratum (split-split-plot) layouts with these
   criteria.

## Consequences

- The exchange is a heuristic of a discrete problem. It does not prove
  optimality and, for G, a single run can miss the optimum: on the small case
  below the G search reached the enumerated optimum from 4, 1, 3 and 0 of 60
  starts for seeds 2, 20261203, 1 and 3, so the search needs many starts or
  several seeds for G. E and c reached their optima from 6 to 9 of 12 and 10
  to 12 of 12 starts.
- Every evaluation takes one eigen-decomposition of the information; the
  small case below used 660 to 732 evaluations for 12 starts (E, c) and 3036 to 3300
  for 60 starts (G).
- The continuous maximum can end at a lower local maximum from some starts
  (five different local maxima were reached on one quadratic design), so the
  multistart and a dense-grid comparison are part of its use.
- The E criterion depends on the scale of the factors; the candidate levels
  must be coded first.

## Verification evidence

`tests/test_design_split_plot_exchange_criteria.py` (no roadmap fixture; the
oracles are named without the `FX-` prefix; measured by the scripts of this
change):

- Completely randomized limit: at `eta = 0` the value of the design returned
  by the search equals E, G and c computed from the plain `X'X` with a Jacobi
  eigenvalue routine and Gauss-Jordan inversion written in the test, relative
  gap at most `2.1e-16` over 9 cases (12 runs with 1 hard-to-change and 1
  easy-to-change factor, seeds 1 and 2; 9 runs with 1 and 2; the three
  criteria), required below `1e-12`.
- Dense covariance: at `eta = 0.5` and `3` (7 runs, 2 factors) the value
  equals the criterion computed from `X' V^-1 X` with the dense `n x n`
  covariance `I + eta Z Z'` inverted by elimination, relative gap at most
  `9.3e-16`, required below `1e-10`; against the evaluation functions of
  `measurement.design.split_plot.egc_criteria` at `eta = 0` and `1.5` the gap is at
  most `2.2e-16`.
- Never worse: on 8 starts of each criterion (seed 3, `eta = 1`) every start
  ends no worse than it began (E start values 0 to 1.3333 end at 1.0572 to
  2.6667, G 2 to inf end at 1.25 to 1.5625, c 0.6406 to inf end at 0.4821 to
  0.5710); improving a given design gives E `0.666667` to `1.057191`, G `6` to
  `1.5625`, c `1.071429` to `0.482143` (the values before and after equal the
  dense route to `1e-10`), and repeating on the result changes nothing; a start
  with all runs equal ends at G `1.75` and c `0.84375`.
- Enumeration: 2 factors (1 hard-to-change, 1 easy-to-change), 8 runs in 4
  whole plots of 2 runs, the `3 x 3` candidate grid, the interactions model,
  `eta = 1`, `c = (0, 1, 1, 1/2)`. The 5985 designs up to the order of the runs
  within a whole plot and of the whole plots, with the information summed from
  the dense `V_j` of each whole plot (equal to the full dense information of a
  sample design to `1e-12`), have 3897 nonsingular information matrices and
  optima E `2.666667`, G `1` and c `0.482143`. With seed 2 the best of 12 starts
  (E, c) or 150 starts (G) equals the optimum to relative `1e-9` and 9, 5 and 11
  starts reach it (4 of the first 60 for G, a per-start hit rate of about 4.75 percent), no start passes it, and the returned design recomputed
  densely has the optimal value. Other seeds (hits of the optimum): E 9, 7, 6
  and c 11, 12, 10 for seeds 20261203, 1 and 3 (12 starts), G 1, 3 and 0 (60
  starts, seed 3 returned `1.25`).
- Continuous region: against dense grids the maximum of the grid does not
  exceed the reported value by more than the relative `1e-8` (measured at most
  `1e-15`) on a G-optimal 8-run design (`61 x 61`, reported `1`), a 12-run
  three-factor design (`21^3`, `2.545238`), a 12-run quadratic design
  (`61 x 61`, `1.922529`), an asymmetric box and a ball of radius `1.2`
  (polar grid, `0.915`), and on a one-factor quadratic design with an interior
  maximum (`0.881098` at `0.0123` against `0.881093` on a grid of step `0.01`
  and `0.880952` on the grid `{-1, 0, 1}`); the value at the reported point
  recomputed densely equals the reported value to `1e-10`, and it is not below
  its value `1e-3` away on either side.
- Refusals: unknown criterion, a missing, wrong-length or zero contrast, a
  contrast with another criterion, an empty or wrong-size region, equal
  candidate levels, zero starts, an unknown model, a negative ratio, empty or
  zero-run whole plots, zero factors, a hard-to-change factor that varies in a
  whole plot, and for the continuous maximum a wrong number of bounds,
  `lo >= hi`, a negative radius, both a box and a ball, zero starts and a zero
  tolerance.

## Revision after review

- The continuous maximum decided singularity by a failed Cholesky inverse and
  returned `2^53` for a rank-deficient design (`x1 = x2` in every run,
  `eta = 0.3`, smallest eigenvalue `3.6e-16`). It now uses the rule of the
  exchange (`lambda_min <= 1e-10 lambda_max` is singular) and returns `inf`.
  Tests: that design for the continuous maximum and the exchange, and the
  threshold helper at `1e-10`.
- Results report `truncated_starts` (starts stopped by `max_passes` or
  `max_evaluations`), and a `region` is refused for the E and c criteria.
- The G enumeration test uses 150 starts (seed 2, 5 hits) instead of 60.
- EQ-MEAS-DOE-131 attributed the asymmetric box and ball values to the wrong
  design: they belong to the 8-run G-optimal design. The module docstring now
  says the continuous maximum is guaranteed to be at least the grid value only
  at the centre and vertices of a box with at most 8 factors.
