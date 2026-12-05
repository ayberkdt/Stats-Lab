# ADR-0189: Bayesian and design-search stages of the experiment campaign

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`workflow.ExperimentCampaign` (ADR-0161, ADR-0174) carries a measurement
objective through feasibility, protocol, plan, data, quality review,
calibration, inference, validation, a conformity decision and a proposal for
the next measurement, as an append-only, hash-chained record that resumes
only if every hash and replayed state agrees. Work package 16 of the
measurement roadmap shows `campaign.infer(method="bayesian")` and a design
step that ranks what to measure next, and the campaign had neither: its
inference inverts the fitted line for a new indication, and its proposal ranks
options of repeats and calibrations by value of information, but the
calibration line itself had no Bayesian reading and no stage chose the next
calibration level.

## Decision

1. **`ExperimentCampaign.infer_bayesian` (event kind `bayes`).** For the
   calibration-role records of the campaign it computes the
   normal-inverse-gamma posterior of `(intercept, slope)` and `sigma^2` with
   `stats.inference.condition_linear_normal_inverse_gamma`, which the library
   already had, so no new conjugate code is written [EQ-WF-CAMPAIGN-001].
   - The prior (mean, 2 by 2 scale matrix, shape, rate) is an argument and is
     stored in the event with the run identifiers used; there is no default
     prior. Held-out validation runs are refused as in `calibrate`.
   - The payload carries the posterior parameters, the covariance
     `b_n / (a_n - 1) V_n`, the Student-t marginal scale, credible intervals,
     the prior weight `tr(V_0^-1) / tr(X'X)` and the comparison with the
     least-squares line on the same records (differences and the elementwise
     ratio of covariances). As the prior goes flat the mean tends to the
     least-squares line and the covariance to its residual-scale covariance;
     that identity is derived here (it is not a literature citation).
   - An informative prior that disagrees with the data is a result, flagged by
     its weight and the differences, not a refusal. Invalid inputs (a prior
     that is not positive definite, a mean of the wrong length, a
     non-positive shape or rate, a bad interval level, too few levels) are
     recorded `blocked` events.
2. **`ExperimentCampaign.search_design` (event kind `design_search`).** It
   ranks a finite set of candidate next calibration levels on top of a stored
   posterior [EQ-WF-CAMPAIGN-002]:
   - `d_optimal` by `1/2 log(1 + phi' V_n phi)` through
     `measurement.design.linear_gaussian_information_gain`;
   - `goal_variance` by the posterior variance of a stated contrast of
     `(intercept, slope)` after the run, through
     `measurement.design.goal_oriented_variance` with the earlier runs and the prior.
   - Both use one plug-in noise variance, recorded (posterior mean of
     `sigma^2` unless given). The ranking, the information gain and goal
     variance of every candidate, the baseline goal variance and the chosen
     level are stored.
   - Candidates outside the approved reference range, repeated, not finite,
     a negative or infinite cost, a missing goal and an unknown criterion are
     recorded refusals. A candidate set that the remaining budget cannot pay
     for gives `chosen = None` (stop) and is recorded; so is a small gain.
3. **Replay.** Both stages are pure functions of their stored inputs and of
   earlier events. On resume `ExperimentCampaign._replay` recomputes them
   with the code that wrote them and compares every stored number to a
   relative `1e-9` ([EQ-WF-CAMPAIGN-003]), in addition to the hash chain, so a
   posterior mean or a chosen level edited after the fact fails the resume
   even when the event hashes are repaired. On one platform the replayed head
   hash equals the original; the tolerance only protects a record moved to a
   platform whose math library differs in the last place.
4. **State and ledger.** Both stages are ledger-style events: they do not
   change the state (`infer_bayesian` in inference complete and validation
   evaluated; `search_design` also in decision recorded) and add no
   transition. They are not evidence (the evidence hash is unchanged).
   `reclassify` drops both from the current view, like inferences, and keeps
   the events. The report gains a section for each.
5. **Not decided here:** a Bayesian replacement for the inverse prediction of a
   new indication (`infer`), a prior elicited from the traceability graph,
   several-run joint design search (the score is a greedy one-run step),
   model discrepancy in the calibration, and the integration of laboratories
   2 to 5 with the campaign.

## Consequences

- The campaign can state a posterior with its prior in the record and show
  how far it is from the frequentist line, and can recommend the next
  calibration level or stop for lack of budget.
- The design score is conditional on one plug-in `sigma^2`; with few data it
  ignores the heavier tails of the t marginal. It is a ranking device, not a
  predictive probability.
- Resume recomputes one posterior or one ranking per such event, and a
  record from a future version with a different payload layout is refused by
  the recomputation.

## Verification evidence

`tests/test_workflow_campaign_bayesian.py` (analytic closed forms recomputed
in the test; no roadmap fixture states a number for these stages) and the
existing `tests/test_workflow_campaign.py`, `tests/test_workflow_studies.py`,
`tests/test_measurement_reference_calibration_lab.py` and
`tests/test_lab_contract.py`:

- posterior mean, covariance, shape and rate equal plain 2 by 2 algebra at
  relative `1e-12` (covariance `1e-11`);
- flat-limit gaps (largest of the mean differences and of the covariance
  ratios minus 1) decrease monotonically for `v = 1e2, 1e4, 1e6, 1e8` and are
  below `1e-6` at `v = 1e8`; the covariance at `v = 1e10` is within `1e-6` of
  the least-squares covariance;
- information gain `1/2 log(1 + phi' V_n phi)` and the goal variance after
  one run equal their closed forms at `1e-12` and `1e-11`;
- the ranking is ordered, an unaffordable set stops without a refusal, a
  candidate outside the range is refused;
- resume reproduces the head hash and the JSON, resume-then-continue equals
  an uninterrupted run, and an edited slope, prior rate or chosen level fails
  the recomputation although the hashes were repaired.
