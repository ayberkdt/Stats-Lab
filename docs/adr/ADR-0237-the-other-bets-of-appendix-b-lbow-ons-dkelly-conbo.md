# ADR-0237: The other bets of Appendix B: LBOW, ONS-m, dKelly, gKelly and ConBo

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.sequential.betting` (ADR-0192) and `measurement.design.sequential.betting_without_replacement` (ADR-0221)
implement the hedged capital confidence sequences of Waudby-Smith and
Ramdas, the capital process without replacement, and the GRAPA and
approximate GRAPA bets. ADR-0221 left the other bets of Appendix B open:
the lower bound on the wealth (LBOW), the online Newton step (ONS-m),
diversified and grid Kelly betting and the confidence-boundary bets (ConBo).
They differ in what they cost and in whether the set they give is an
interval, and a user who sees the paper's comparison should be able to
reproduce each of them with the same inputs.

## Decision

1. **New module `measurement.design.sequential.betting_variants` (layer 5)**, standard library
   only, importing `measurement.design.sequential.betting` and `measurement.design.sequential.betting_without_replacement` and
   editing neither:
   - `lbow_bet`, `lbow_hindsight_bet` and `lbow_log_lower_bound`: Lemma 3,
     equations (45) to (47) and the hindsight bet [EQ-MEAS-PLAN-060];
   - `BetSpec`, `appendix_b_bets` and `appendix_b_log_capital`: one bet
     strategy (LBOW, ONS-m of Algorithm 1, aGRAPA or GRAPA) as a capital
     process, with or without replacement [EQ-MEAS-PLAN-061],
     [EQ-MEAS-PLAN-064];
   - `dkelly_log_capital`, `gkelly_log_capital` and `hgkelly_log_capital`
     (Appendix B.6, Proposition 5) [EQ-MEAS-PLAN-062];
   - `conbo_log_capital`, `conbo_confidence_sequence` and `ConBoRun`
     (Algorithm 2, Corollaries 1 and 2) [EQ-MEAS-PLAN-063];
   - `appendix_b_confidence_sequence`: grid inversion of the single, dKelly,
     gKelly and hgKelly capitals [EQ-MEAS-PLAN-064].
2. **Choices where the paper is silent or loose.**
   - ONS-m is implemented as printed (`lambda_1 = 1`, unclipped; clipping
     from `t = 2`). The printed update has the sign of a descent step on
     `-log(1 - y lambda)`, so the bet moves against the data; the form with
     `z = y / (1 + y lambda)` and a plus sign (derived here) is offered as
     `convention="ascent"`. Both are valid martingales; the printed one is
     the default because the task is to reproduce the paper, and the module
     says so.
   - The gKelly grid includes both end points of `[-1/(1 - m), 1/m]`; the
     hedged grid is `m lambda^{g+} = g/G`, `(1 - m) lambda^{g-} = -g/G`,
     `g = 1, ..., G`.
   - The estimates in LBOW are those of equation (26) as in aGRAPA, or the
     empirical moments with `regularised=False`. Truncation `c` is in the
     open interval `(0, 1)`.
   - ConBo bets against the widened grid hull of the previous set, clamped
     to `[1e-6, 1 - 1e-6]`; without replacement the boundary bet uses the
     conditional means of the boundary, also clamped (Corollary 2 says only
     that `m` is replaced by `m_t`). Any predictable choice keeps the
     capital a martingale, so these choices affect power, not validity.
   - Without replacement every grid and bound is laid over the range at
     `m_t` of equation (33) (Remark 4).
3. **Sets are reported as grid hulls**, widened by one cell, as in ADR-0221.

## Consequences

- The printed ONS-m is statistically poor: on Beta(5, 3) samples its
  confidence sequence is almost the whole unit interval (mean final width
  0.995 against 0.235 for the ascent form). Users who want ONS-m for power
  should choose `convention="ascent"`; the guarantee is the same.
- gKelly and the single bets are not guaranteed to give intervals; only
  hgKelly (Proposition 5) and ConBo (Corollary 1) are, and the tests check
  contiguity on fine grids rather than prove it.
- ConBo costs `O(n^2)` per run for the boundary bets plus `O(g n)` for the
  grid; ONS-m and GRAPA boundary bets are recomputed from the start at every
  step.
- Not started: the sequentially rebalanced portfolio (Appendix B.8), growth
  of `D` or `G` with `t`, and the cited works behind LBOW and ONS-m (Fan et
  al.; Cutkosky and Orabona), which were not read.

## Verification evidence

`tests/test_design_betting_appendix_b.py` (no roadmap fixture; the oracles
are the printed formulas recomputed independently, exact enumeration and one
seeded simulation):

- Lemma 3 on a grid; the hindsight bet zeroes the derivative of (45)/(46)
  to 1e-10 and beats 399 competing bets on 30 random cases; the bound is below
  the exact log capital on 40 random cases.
- The LBOW bet equals exact rational arithmetic and the hindsight bet of the
  previous draws, and equals the aGRAPA bet shrunk by `1 + omega |g| / (sigma2
  + g^2)`, at relative 1e-12; all bets stay in `[-c/(1 - m), c/m]`.
- ONS-m: one step by hand; both conventions equal a step-by-step
  transcription at relative 1e-12; the first bet is in `(-1/(1 - m), 1/m)`
  and later ones in `[-c/(1 - m), c/m]`; with every draw at 0.8 and `m = 0.5`
  the printed bets end at -1.5 and the ascent bets at +1.5.
- Martingale property by exact enumeration of all 4^5 sequences of a
  four-point law (mean 0.39) for LBOW, ONS-m (both conventions), aGRAPA,
  dKelly, gKelly and hgKelly: the largest deviation of `E[K_t]` from one is
  4.7e-15; for ConBo's two products over 4^4 sequences 1.1e-15, with the
  maximum at most 0.809; over all 120 orders of a five-point population
  2.0e-15.
- Relations of B.6: gKelly and hgKelly equal direct products at 1e-11; a
  mixture of one strategy equals the strategy; Jensen's inequality holds at
  every time on three candidate means; hgKelly is convex in `m` and its
  sublevel sets are contiguous on 151 candidate means for six samples.
- ConBo: the capital equals Algorithm 2 recomputed from the stored boundary
  bets at 1e-12; the boundary bets equal the LBOW bet against the previous
  boundary at 1e-12; contiguity of the set on a 201-point grid for six samples.
- Coverage over all 720 orders of a six-point population at alpha 0.2
  (limit 144 misses): 0 for LBOW, ONS-m ascent, dKelly and ConBo, 5 for
  gKelly, 2 for hgKelly; at alpha 0.5 (limit 360) 24, 86, 0, 77, 58 and 0. A
  seeded simulation (80 samples of 25 draws, Beta(5, 3), alpha 0.1, MCSE
  0.0335) shows no miss for any method. A population of 10^9 reproduces the
  independent-draw capital within 1e-6.

References: [REF-WAUDBY-SMITH-RAMDAS-2024].
