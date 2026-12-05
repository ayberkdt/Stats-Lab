# 14 — Conformity assessment, decision risk, guard bands and value of information [P1]

## Objective and references

Use measured quantities with uncertainty to decide under explicit requirements and losses. Read:

- JCGM 106 (R07);
- ILAC G8:09/2019 (R21);
- the Eurachem/CITAC guide on compliance assessment, second edition 2021 (R146);
- ISO 14253-1 for geometrical product specifications (R147);
- the NASA measurement decision-risk handbook, NASA-HDBK-8739.19-4 (R10);
- Pendrill's review of measurement uncertainty in decision-making (R144).

Verify the definitions and the conditional or global conventions in each source; they differ.

For the decision-theoretic part, read Howard (R143) on information value, Ades, Lu and Claxton (R145) on EVSI, and Strong, Oakley and Brennan (R177) on regression-based estimation of partial EVPI.

Reuse `engineering.risk`, `uq.propagation`, reliability and the existing value-of-information methods after audit. This is a decision aid, not certification. Risk targets and costs are supplied by an authorized user.

## A. Conformity semantics

**Types.**

- `Specification`: the acceptable set S in physical quantity space, unit, one-sided, two-sided or vector constraints, target population and version.
- `DecisionRule`: an acceptance set in observation or estimate space (different from the specification), an optional reject or inconclusive region, a risk metric and threshold, and a rationale.
- `ConformityResult`:
  - estimate and uncertainty;
  - `P(q in S | data)` under the declared probability model;
  - action and risk convention;
  - model validity, cost or loss, and warnings.

A frequentist confidence interval is not directly a posterior probability. Use the distribution of the quantity from a stated GUM or Bayesian model, and label the interpretation.

### A1. Specific risks

For specific observed data z:

- the risk of accepting a nonconforming item is `P(q notin S | z)` if the action is accept;
- the risk of rejecting a conforming item is `P(q in S | z)` if the action is reject.

Fixture FX-14-SPECIFIC-RISK: posterior mean 505, standard deviation 5, lower limit 500, probability of nonconformity 0.158655.

The worked examples of JCGM 106 (R07, read) are reproduced in FX-14-JCGM106:

- conformance probability 0.91924 for the Zener diode against an upper limit;
- 0.98901 for the container against a lower limit;
- 0.66263 for the motor oil against two limits, printed as 0.66. The text rounds the standardized lower limit to -0.6 in its working, which does not change the printed value.

### A2. Global risks

Global risks integrate over the population and the measurement process. There are two kinds:

- **Joint risks:** `P(A and q notin S)` and `P(R and q in S)`.
- **Conditional risks:** `P(q notin S | A)` and `P(R | q in S)`. These have different denominators.

Store the numerator, the denominator and the naming used by each source, and handle a zero denominator. Population distribution and measurement uncertainty are distinct inputs.

Fixture FX-14-GLOBAL-RISK: process N(10, 1), tolerance from 8 to 12, measurement standard uncertainty 0.25.

- Simple acceptance gives joint consumer risk 0.00800608 and producer risk 0.0148509. The conditional consumer risk, given acceptance, is 0.00844831.
- A guard band of 2u (acceptance from 8.5 to 11.5) lowers the consumer risk to 0.000194615 and raises the producer risk to 0.100304.

This trade-off is the point of a guard band. Both risks must be shown.

JCGM 106 gives two official global-risk examples, reproduced in FX-14-JCGM106 and confirmed by Monte Carlo:

- **Precision resistors.** Process N(1500, 0.12²) Ω, tolerance from 1499.8 to 1500.2 Ω, measurement standard uncertainty 0.04 Ω, guarded acceptance from 1499.82 to 1500.18 Ω. The results are probability of conformity 0.90442, consumer risk 0.0098783 and producer risk 0.069027.
- **Ball bearings.** Gamma(4, 4) prior for a positive radial error, tolerance 2 µm, measurement standard uncertainty 0.25 µm. The non-conformance probability without inspection is 0.04238. The guard-band multiplier that brings the consumer risk to 0.1 % is 0.6563, giving acceptance limit 1.672 µm and producer risk 0.07549. The text reads r ≈ 0.65 and A = 1.7 µm off its Figure 15.

The bearing case is the test for a non-normal prior and for solving an acceptance limit from a risk target. It also shows why joint and conditional risks must not be confused. The producer risk 0.07549 is the joint probability of rejecting a conforming bearing. Among the bearings that fail inspection (about 117 per 1000), roughly 75 conform, a conditional proportion near 0.64 (FX-14-JCGM106: 0.07549).

GUM-5 Example 10 (R09b, read) adds a field case: total suspended particulate matter near a quarry. It uses a lognormal population prior fitted to 220 measurements, a relative standard uncertainty of 7 % and an upper regulatory limit of 0.2 mg/m³. The fixture FX-14-GUM5-EX10 reproduces three results:

- Shared-risk acceptance (A_U = T_U): global consumer risk 0.004993 and producer risk 0.009108, the first confirmed by nested quadrature.
- Other acceptance limits: at 0.17 mg/m³ the consumer risk is 1.982e-05 and the producer risk 0.05793; at 0.22 mg/m³ the consumer risk is 0.0169.
- Specific producer risk for a reading of 0.225 mg/m³: 0.1133.

The text states that A_U must be at least 0.22 for a producer risk below 0.1 %. Computation gives 0.221 for exactly 0.1 %, so 0.22 is a necessary bound, not a sufficient one.

The example's likelihood scales the measurement standard deviation with the measured value. The library must support that form, and must say that it is not a generative model in the measured value.

### A3. Guard bands and ratios

**Guard bands** shift the acceptance bounds inward or outward by a chosen rule. Support:

- a fixed `k u` rule;
- a probability-target rule;
- an expected-loss rule;

each with heteroscedastic uncertainty and two-sided or vector limits. There is no universal k = 2 or TUR = 4 acceptance criterion. ILAC G8 (R21), ISO 14253-1 (R147) and the Eurachem guide (R146) each describe guard-banded rules. Cite the rule the user selects, and do not merge them.

**TUR and TAR** definitions differ by standard. Require an explicit numerator, denominator, half or full width, and coverage factor.

**Rare events.** Monte Carlo estimates of rare-event risk include their uncertainty. Zero hits is not zero risk.

## B. Decision theory and the next measurement

**Actions and losses.** Use a loss matrix over actions (accept, reject, defer or retest, redesign) and continuous cost.

- Choose `argmin_a E[L(a, q) | z]`, including uncertainty, the cost of retest and user-defined safety constraints.
- Distinguish asymmetric false-acceptance and false-rejection costs.

**Value of information** (Howard, R143):

- EVPI is the current minimum expected loss minus the expected minimum loss with exact information.
- EVSI(d) is the current minimum expected loss minus the expected minimum posterior loss after the proposed observation (R145).
- Net value is EVSI minus the measurement or calibration cost, in the same units, under a specified horizon and set of decisions.

For exact models, `0 <= EVSI <= EVPI` if the observation is free and may be ignored. A negative estimated EVSI flags numerical error; never clip it silently.

Fixture FX-14-EVPI-EVSI: accept with value q or reject with value 0, prior mean 0.3 and variance 1, one observation with noise variance 0.5.

- EVPI = 0.266761 and EVSI = 0.197478.
- The preposterior standard deviation of the posterior mean is 0.816497.
- Both values are confirmed by Monte Carlo.

**Estimation.**

- Nested Monte Carlo is biased by the posterior minimization (R178). Use independent replication and decision-policy evaluation.
- Baselines: finite exact enumeration and conjugate quadrature.
- For many uncertain inputs, the regression-based partial EVPI of R177 avoids the inner loop. Report its smoothing choice and its error.
- Report net value, its uncertainty and ranking stability.
- Recommend stopping, when no proposed action justifies its cost, only under the stated model and horizon. That is not a global proof.

**Calibration versus repeats.** A shared offset cannot be reduced by repetition. Buying an independent calibration can be worth more than many repeats.

Fixture FX-14-CAL-VS-REPEATS: prior mean 0.3, prior variance 1.0, repeat noise variance 1.0, shared offset variance 0.5, calibration noise variance 0.05.

- Ten repeats leave an effective noise variance of 0.6 and give EVSI 0.187831.
- Two repeats plus one calibration leave 0.545455 and give EVSI 0.192972.
- With costs 0.002 per repeat and 0.010 per calibration, the net values are 0.167831 and 0.178972.

This is the decision-theoretic form of the precision floor of 08 (FX-08-SHARED-FLOOR), and the recommendation the workflow of 16 must be able to produce.

## C. Tests

- **Specific and correlated requirements.**
  - Normal posterior against a lower limit (FX-14-SPECIFIC-RISK): compare analytic and quadrature.
  - Two-sided normal and correlated bivariate requirements against exact or Monte Carlo results. Use the independent product only when the components are independent.
  - Zero variance is deterministic, with a stated boundary convention. Invalid units are rejected.
- **Global risks and rules.**
  - Binary latent conformity with a discrete observation: exact confusion matrix, global joint versus conditional rates, and the Bayes decision rule with asymmetric losses.
  - Compare a grid of acceptance bands with the exhaustive optimum.
  - Global risk with and without a guard band (FX-14-GLOBAL-RISK).
  - Do not assume risk is monotone under heteroscedastic models.
  - A guard band with an infeasible target reports it.
  - A TUR full-width versus half-width test prevents factor-of-two mistakes.
- **Value of information.**
  - EVPI and EVSI by enumeration for a perfect and a useless observation (FX-14-EVPI-EVSI).
  - Posterior loss with free information cannot increase the expected minimum. Cost may make the net value negative.
  - Compare nested Monte Carlo with an exact small example across seeds, reporting MCSE and selection bias.
  - Shared calibration trade-off (FX-14-CAL-VS-REPEATS).

## D. Existing code

Build on these names, read at `d651331`:

- `uq.propagation.compliance_probability`, `uq.propagation.quantify_margin`, `uq.propagation.contingency_for_confidence`, `uq.propagation.normal_tolerance_interval`;
- `engineering.risk.DecisionProblem` with `expected_value_of_perfect_information` and `preposterior` (`engineering/risk/decision/analysis.py`).

The existing decision problem is discrete; continuous-state EVSI is new work. Extend these names rather than adding parallel conformity probabilities.

Deliver:

- `ConformityAssessment`, `DecisionRule`, `MeasurementDecisionRisk` and `ExperimentValue`, or adapters;
- risk curves;
- a requirement report with the input evidence and an explicit inconclusive state.

Requirements are never accepted automatically when calibration status is unknown, the model is invalid, or inference failed.

**Sources:** R07, R09b, R10, R21, R143, R144, R145, R146, R147, R177, R178.
