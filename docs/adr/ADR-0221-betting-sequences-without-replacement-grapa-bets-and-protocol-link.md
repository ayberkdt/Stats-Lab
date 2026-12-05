# ADR-0221: Betting sequences without replacement, GRAPA bets and the protocol link

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.sequential.betting` (ADR-0192) implements the betting and
empirical-Bernstein confidence sequences of Waudby-Smith and Ramdas for
independent draws and leaves out sampling without replacement (their
Section 5), the GRAPA family of bets (Appendix B) and the two sequential
plans the roadmap asks to see in the protocol: a one-sided plan with a
futility rule (`measurement.design.sequential.wald`, ADR-0207) and a betting sequence,
both recorded in the experiment protocol fingerprint. An audit of a finite
lot is the motivating case: the population is fixed, only the order is
random, and the sequence must be valid at every sample size.

## Decision

1. **New module `measurement.design.sequential.betting_without_replacement` (layer 5)**, standard library only,
   importing `measurement.design.sequential.betting` and not editing it:
   - `wor_conditional_mean`, `wor_log_capital`, `wor_log_capital_from_bets`
     and `wor_confidence_sequence`: the capital process
     `K_t(m) = prod (1 + lambda_i (X_i - m_i))` with
     `m_t = (N m - sum_{i<t} X_i) / (N - t + 1)` (equations (32) to (34),
     Proposition 4) [EQ-MEAS-PLAN-050];
   - `grapa_bet`, `agrapa_bet` and `wor_bets`: GRAPA (equation (42), solved
     by bisection) and approximate GRAPA (Appendix B.3) against `m_t`, as
     Remark 4 prescribes [EQ-MEAS-PLAN-051];
   - `wor_hedged_log_capital` and `wor_hedged_confidence_sequence`:
     Theorem 4 and Remark 4 with the plug-in bets of page 21
     [EQ-MEAS-PLAN-052].
2. **New module `measurement.design.sequential.betting_protocol` (layer 5)**: `BettingPlan`,
   `betting_plan`, `attach_betting_plan`, `betting_plan_of` and
   `run_betting_plan` write the inputs, the efficacy and conditional-power
   futility boundaries of a `FutilityPlan` and the seed of the random order
   into the protocol analysis text as canonical JSON, before an existing
   sequential-plan line, so the fingerprint depends on every setting
   [EQ-MEAS-PLAN-053].
3. **Choices where the paper is silent or loose.** The paper does not print
   the without-replacement forms of GRAPA and aGRAPA; they are formed by
   replacing `m` with `m_t` in the bet and its truncation. Truncation `c` is
   taken in the open interval `(0, 1)` (the paper allows `c <= 1`) so the
   capital stays positive. The estimates in aGRAPA are those of equation
   (26) by default (B.3 says "as before"); `regularised=False` uses the
   empirical mean and variance and is exactly one Newton step of the GRAPA
   equation. A candidate whose `m_t` leaves `[0, 1]`, or whose pinned `m_t`
   (0 or 1) contradicts a draw, is given infinite capital (derived here).
4. **Sets are reported as grid hulls**, widened by one cell, because the
   GRAPA and aGRAPA sublevel sets need not be intervals (Appendix E.4).

## Consequences

- The printed process does not shrink the confidence set to the single
  population mean when the population is exhausted: at `t = N` the identity
  `m_N = X_N + N (m - mu)` confines it to an interval of width at most
  `1 / N`. The tests assert that statement, not collapse to a point.
- The boundaries recorded in the protocol are declarations; they do not stop
  the betting sequence, which is valid at every sample size without them.
- Still not started: the grid-Kelly bet and the other bets of Appendix B
  (LBOW, ONS-m, dKelly, ConBo, SRP), the Kaplan martingale, the Hoeffding and
  empirical-Bernstein supermartingales of equations (29) and (30), the
  universal-inference t e-process, the exact optimal mixing scale of the t
  confidence sequence, informative dropout and unbalanced or non-Gaussian
  mixed-model simulation. A GRAPA grid sequence costs `O(n^2 g)`.

## Verification evidence

`tests/test_design_betting_wor.py` (no roadmap fixture; the oracles are the
paper's formulas recomputed in the tests, exact enumeration, rational
arithmetic and one seeded simulation):

- Equation (33) and the capital of equation (34) against `Fraction`
  arithmetic on a four-element population (relative 1e-12).
- Proposition 4 by enumeration of all 120 orders of the five-point
  population (0, 0.15, 0.4, 0.7, 1): the average of the next capital over
  the unseen elements equals the parent capital, largest relative gap
  6.7e-16 for aGRAPA and 1.9e-15 for GRAPA (limit 1e-12); expectation of the
  capital equal to 1 at every time over the 720 orders of a six-point
  population; both one-sided hedged products are martingales and the
  expectation of the hedged maximum is at most 1.
- Coverage over every order: aGRAPA 0 of 720 misses at alpha 0.1 and 102 of
  720 at alpha 0.5; hedged 0 of 720 and 15 of 720; GRAPA 0 of 120 at alpha
  0.2 (five-point population); no order has `max K >= 1/alpha` at alpha 0.1
  and 130 of 720 do at alpha 0.5, against the allowed alpha. The final
  interval has width at most `1/N + 2/g` (0.2 and 0.2333 observed for
  `N = 6` and `N = 5`).
- GRAPA bet zeroes its estimating equation to 1e-12; the unregularised
  aGRAPA bet equals `g(0) / (-g'(0))` to 1e-12; the relative gap between
  the two on symmetric data is 0.06744, 0.016668 and 0.004155 at offsets
  0.03, 0.015 and 0.0075 of the sample mean from `m`; both are zero at the
  sample mean; bets are predictable and use `m_t`.
- Large population: with `N = 10^8` the hedged log capital is within 1e-5 of
  `hedged_capital_log_process`; the bets equal those of
  `measurement.design.sequential.betting`; a seeded simulation of 300 random orders of a
  population of 30 gives 299 covers at alpha 0.1 (bound 0.9 minus three
  MCSE).
- Protocol: equal text and fingerprint on rebuild, ten changes of a setting
  give ten distinct fingerprints, a fixed plan reproduces a stored JSON text
  and two stored SHA-256 digests, the futility boundary matches the closed
  form, tampered boundaries and non-canonical text are refused, and the
  record coexists with a two-sided sequential plan in either attachment
  order.
