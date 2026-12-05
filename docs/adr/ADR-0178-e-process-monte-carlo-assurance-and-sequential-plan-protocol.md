# ADR-0178: E-process for a normal mean, Monte Carlo assurance and sequential plans in the protocol

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 08 of the measurement roadmap names confidence sequences and
e-values as the third sequential regime next to fixed samples and
group-sequential boundaries, asks for Bayesian assurance averaged over a
design prior that may differ from the analysis prior, and asks for a
connection of the planning layer to `ExperimentProtocol` before
registration. ADR-0166 already provides the normal-mixture confidence
sequence for a mean with known variance. The roadmap states no construction
for the empirical-Bernstein or betting confidence sequences of a bounded
mean, nor for an unknown-variance e-process.

## Decision

1. **New module `measurement.design.sequential.confidence_sequences` (layer 5)**, standard library
   only:
   - the closed form of the normal-mixture e-value, `normal_mean_e_process`
     with Ville's stopping index and an anytime-valid p-value, and a seeded
     null simulation compared with the exact horizon crossing probability
     [EQ-MEAS-PLAN-015];
   - `monte_carlo_assurance` for `MixtureDesignPrior` and
     `StudentTDesignPrior`, with a Monte Carlo standard error, and
     `mixture_assurance` as the exact weighted sum of the normal closed form
     [EQ-MEAS-PLAN-016];
   - `SequentialPlan`, `sequential_plan`, `attach_sequential_plan` and
     `sequential_plan_of`: the looks, the rule and the six-decimal
     boundaries are written into the analysis text of the protocol, so the
     fingerprint of EQ-MEAS-DOE-014 changes with the plan
     [EQ-MEAS-PLAN-017].
2. **No change to `ExperimentProtocol`.** Its schema and the fingerprints of
   existing protocols are untouched; the plan travels in the analysis text,
   is read back and checked to be canonical, and must reproduce from its
   rule before it can be attached.
3. **Refusals instead of fallbacks.** A callable spending function, an
   unknown rule, a second plan on one protocol, a boundary list that does
   not reproduce, an unsupported prior type and levels outside `(0, 1)`
   raise `ValueError`.

## Consequences

- Not started, because the roadmap gives no construction: confidence
  sequences for a bounded mean (empirical-Bernstein and betting, the
  construction of Waudby-Smith and Ramdas), the unknown-variance e-process,
  and e-processes beyond the normal-mixture martingale. No reference entry
  for the betting papers is cited by this module.
- Assurance supports the frequentist z-test success criterion only;
  posterior-probability, width and decision-loss criteria, prior
  sensitivity reports and inner-approximation diagnostics remain open.
- Plans are two-sided; futility boundaries and one-sided plans are not part
  of the declared plan.
- The boundaries of the declared plan are solved with 4 quadrature panels
  per look; they agree with 12 panels to all printed digits for the five-look
  fixture.

## Verification evidence

`tests/test_design_confidence_sequences.py`, with fixture IDs in the test
names:

- FX-08-GROUP-SEQ: the plan with the Pocock constant rule gives 2.41318 at
  five looks and the O'Brien-Fleming constant rule gives 4.56174, 3.22564,
  2.63372, 2.28087 and 2.04007 (stored values within half a unit of the last
  digit plus the six-decimal rounding); 1.96 at every look has crossing
  probability 0.1417 while the declared plans have 0.05 within 1e-5.
- E-process: the closed form equals the numerical mixture integral to a
  relative 1e-9; at the radius of EQ-MEAS-PLAN-013 the log e-value equals
  `ln 20` to 1e-12; the stopping index is the first exclusion of the null by
  the confidence sequence; a seeded null simulation of 4000 sequences with
  the horizon-30 tuning is within four standard errors of the exact crossing
  probability.
- Assurance: a single-component mixture equals the normal closed form at
  relative 1e-12; the mixture closed form equals the weighted sum at 1e-12;
  the Monte Carlo result is within four MCSE of the exact mixture value, of
  Simpson quadrature of the Student t prior and, with 1e6 degrees of
  freedom, of the normal closed form.
- Protocol: the fingerprint differs from the protocol without a plan, is
  stable for an identical plan and differs for another rule, level or look
  set; the plan is recovered unchanged; forged boundaries, a second plan,
  callables and malformed text are refused.
