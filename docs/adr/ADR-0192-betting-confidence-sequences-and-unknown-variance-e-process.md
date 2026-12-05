# ADR-0192: Betting and empirical-Bernstein confidence sequences and the unknown-variance e-process

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 08 of the measurement roadmap names confidence sequences for a
bounded mean (empirical-Bernstein and betting constructions) and an
e-process for a Gaussian mean with unknown variance, but gives no
construction for them. Two papers define them: Waudby-Smith and Ramdas
(arXiv:2010.09686v7, JRSS-B 2024) for observations in `[0, 1]`, and Wang and
Ramdas (arXiv:2310.03722v5) for the t-test. Both were read from text
extractions of the PDFs; several displayed formulas (square roots,
fractions) are garbled in those extractions, so each betting-paper formula was
read together with its proof or a second display. For the t-test paper,
pages 14 and 15 (equations (35) to (39) and the range sentence) were also read
from page images, which settled the garbled display of (36) and made (38) and
(39) legible.

## Decision

1. **New module `measurement.design.sequential.betting` (layer 5)**, standard library only,
   importing `_open_alpha` from `measurement.design.sequential.confidence_sequences` and `_count`
   from `measurement.design.power.spending_cost` without editing either module:
   - `hoeffding_bets`, `empirical_bernstein_bets`: the predictable plug-ins
     of equations (12), (15), (16) [EQ-MEAS-PLAN-030];
   - `hoeffding_confidence_sequence` (Proposition 1),
     `empirical_bernstein_confidence_sequence` (Theorem 2, and with a
     `horizon` the fixed-time interval of Remark 1) and
     `empirical_bernstein_log_supermartingale` (equation (13))
     [EQ-MEAS-PLAN-031];
   - `hedged_capital_confidence_sequence` (Theorem 3, Remark 3) and
     `hedged_capital_log_process` (equations (23) to (27))
     [EQ-MEAS-PLAN-032];
   - `gaussian_t_log_e_process` (Theorem 4.9, equation (35))
     [EQ-MEAS-PLAN-033] and `gaussian_t_confidence_sequence` (equations (36)
     and (37)) [EQ-MEAS-PLAN-034]; `gaussian_t_tuning_scale` and
     `gaussian_t_tuned_radius_factor` (equations (38) and (39))
     [EQ-MEAS-PLAN-035];
   - `BettingSequence`, the path of intervals with `interval`, `covers`,
     `widths`.
2. **The betting set has no closed form and is found on a grid.** The
   candidate means are `j / g`, `j = 0, ..., g`, with `g = 1000` by default
   (at most 100000; cost `O(n g)`). The reported interval is the hull of the
   grid points with capital below `1/alpha`, widened by one cell at each end,
   so it contains the exact set (Theorem 3 and its Lemma 2 show the exact set
   is an interval) at the price of at most `2/g` of width. If no grid point
   passes, the cell around the grid point of smallest capital is reported.
3. **Choice of the t e-process.** The closed-form test martingale of
   Theorem 4.9 (a Gaussian mixture over the standardised mean) is
   implemented, not the universal-inference e-process of Theorem 3.2. It is
   a test martingale on the scale-invariant filtration of the readings
   (readings divided by the first), hence an e-process for that reduced
   filtration and not for the filtration of the readings; the docstring says
   so. Its confidence sequence is the set where the martingale stays below
   `1/alpha`, in closed form.
4. **Bounded means are clipped, running intersections are the default.**
   The mean lies in `[0, 1]`, so the intervals are intersected with it;
   the running intersection of simultaneous confidence sequences is again
   one.

## Consequences

- Not implemented: sampling without replacement (Theorem 4), the grid-Kelly
  and GRAPA bets of the appendix, derandomisation by permutation, the
  universal-inference and one-sided t e-processes (Theorems 3.2 and 3.4), the
  exact minimiser of the radius over `c` (equation (38) is the paper's
  approximation; a numerical search gives a squared radius 0.65 to 0.82 times
  that of (38) for `n` = 5 to 200), and data-driven choice of `theta` and `c`.
- The paper's default `theta = 1/2` is stated for the grid-Kelly variant; it
  is used here as the default of the hedged process and is a choice of this
  library.
- The fixed-time intervals are valid at the planned `horizon` only; the
  function refuses a horizon below the number of observations.
- Page 15 of the t-test paper prints "c = 0.01 and alpha = 0.05, the range of
  (37) is n >= 3". With equation (36) as printed on page 14, the first
  informative `n` is 3 for `c^2 = 0.01` and 2 for `c = 0.01`; the statement
  holds for `c^2 = 0.01`, so the printed text is loose about `c` versus `c^2`.

## Verification evidence

`tests/test_design_betting_sequences.py` (no fixture of the roadmap covers
these constructions; the expected values are formulas recomputed in the test,
exact enumeration, and one number printed in the paper):

- Bets: equations (12), (15) and (16) recomputed to `1e-12` relative; the
  first bet is the same for `X_1 = 0` and `X_1 = 1` (predictability).
- Closed forms: Proposition 1 and Theorem 2 intervals for
  `(0.2, 0.9, 0.4, 0.4, 0.7)` recomputed to `1e-12` absolute; running
  intersections nested and inside `[0, 1]`; the fixed-time interval narrower
  than the time-uniform one at the horizon.
- Supermartingale property by enumeration of all `2^t` Bernoulli paths
  (`mu` = 0.3, 0.5, 0.8; `t` up to 9): `E[M_t^{PrPl-EB}(mu)] <= 1`; the
  hedged mixture `theta K^+ + (1 - theta) K^-` has expectation 1 to `1e-12`
  (`t` up to 8); the maximum form is below the mixture pathwise.
- Grid: for Beta(10, 30) data (seed 11, `n = 60`, `alpha = 0.05`, `g = 200`)
  the interval contains the set found on a 4001-point grid of the public log
  process and exceeds it by at most `2/g` on each side.
- Betting versus Hoeffding: Beta(10, 30), seed 1, `n = 400`, `alpha = 0.05`:
  final widths 0.0275 (hedged, `g = 400`), 0.0397 (empirical Bernstein) and
  0.1748 (Hoeffding); the hedged width is not above the Hoeffding width at
  any `t` from 21 to 400; the convex-combination set is not wider than the
  maximum set (Beta(2, 5), seed 2).
- Anytime coverage (seeded; share of paths that ever leave the sequence,
  `alpha = 0.1`): Hoeffding and empirical Bernstein on Beta(2, 5) 0.0 and 0.0,
  on Bernoulli(0.5) 0.0525 and 0.0125 (400 paths of 120); hedged on
  Bernoulli(0.2) 0.05 (100 paths of 80, `g = 100`); fixed-time empirical
  Bernstein at `n = 100` within `alpha` plus three MCSE.
- t e-process: `G_1 = 1`; equation (35) recomputed to `1e-12` relative;
  invariance to rescaling; the confidence-sequence end points are exactly the
  points where `log G_n = log(1/alpha)` (to `1e-9`); mean of `G_5(1)` over
  40000 normal samples (`sigma = 3`, seed 99) is 0.99776 with MCSE 0.00796;
  anytime miss share 0.0453 for `sigma = 0.1` and `5.0` (1500 paths of 40,
  `alpha = 0.1`), with the same seed so the two are identical, as scale
  invariance requires.
- Page images: equation (36) as printed equals the radius derived from (35)
  (recomputed in the test to `1e-12` relative, including the infinite radius
  where the denominator is not positive). Equations (38) and (39) as printed:
  `c^2 / (n + c^2) = alpha^(2/(n-1)) 2^(-n/(n-1))` and
  `radius^2 = (alpha^(-2/(n-1)) 2^(n/(n-1)) - 2)(mean(X^2) - Xbar^2)`; the
  radius of equation (36) at the tuned `c` equals (39) to `1e-10` relative for
  `n` = 2, 5, 8, 50 (checked against the sequence for `n` up to 8), and
  numerically the formula is an approximate, not exact, minimiser.
- Printed range: the sequence is the whole line at `n` = 1 and 2 and finite
  from `n` = 3 for `alpha` = 0.05 and `c^2 = 0.01` (`c` = 0.1); that is the
  reading asserted, because it is the one that matches the printed `n >= 3`.
