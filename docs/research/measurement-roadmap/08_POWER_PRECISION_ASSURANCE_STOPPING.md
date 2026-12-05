# 08 — Prospective sample size, precision, assurance and sequential stopping [P0]

## Scientific objective

Choose independent units, replicates and measurement effort before collecting outcomes. The input is one of: a minimum physically relevant effect, a precision goal, or a decision target.

The existing `stats/inference/testing/power.py` covers z and t mean tests. Extend it, or add reusable planning under `measurement.design`. Reuse:

- `stats/inference/testing/anytime_valid.py` and the tolerance intervals;
- MethodLab simulation studies (ADEMP, R26);
- mixed models and Bayesian inference.

Sources: Montgomery (R24a) and the NIST DOE handbook (R15) for classical power; Lenth (R110) for practical guidance; R111 to R115 for assurance and sequential methods.

## A. Planning inputs and outputs

**Types:** `PrecisionTarget`, `EffectTarget`, `PowerDesign`, `AssuranceDesign`, `SampleSizeResult`.

**Inputs:**

- target effect or margin in physical units, and expected baseline;
- variance and covariance, and the unit of analysis;
- alpha, sidedness, and the test or estimator;
- desired power, coverage or width;
- multiplicity, dropout model, cost and feasible range.

**Outputs:**

- proposed number of independent units and repeats per unit;
- achievable power or precision, with MCSE when simulated;
- assumptions, sensitivity to input uncertainty, and the stop reason.

**Prospective versus post hoc power.** Distinguish prospective power from observed (post hoc) power. Post hoc power is a monotone function of the observed p-value and adds no evidence to it (Hoenig and Heisey, R109). The library computes power only for planning. An API call on observed data must say so and point to confidence intervals instead.

## B. Methods

### B1. Exact and approximate power

**Linear models.** Extend exact power to contrasts in linear regression and ANOVA, using the noncentral t and F distributions under a valid Gaussian design.

The fixture FX-08-ANOVA-POWER (3 groups of 10 with means 0, 0.5 and 1 and sigma 1: noncentrality 5, critical F 3.35413, power 0.457992) is confirmed by simulation. Power below one half for a full standard deviation of spread is the kind of result a planning report must make visible.

**Published sample-size examples.** The NIST handbook examples (pages 7.2.2.2 and 7.2.4.2, read) are reproduced in FX-08-NIST-SAMPLESIZE:

- a one-sided test for a one-standard-deviation shift needs 8.5638 observations, printed as 8.567 with rounded quantiles and rounded up to 9;
- with the t distribution, one iteration gives 10.6 and the iteration stays at 11;
- the exact noncentral-t power at 11 observations is 0.9245;
- detecting a rise in proportion defective from 0.10 to 0.20 needs 101.22, rounded up to 102, or 112 with the continuity correction. The exact binomial power at 102 is 0.8901, below the 0.90 target. The shortfall is not only discreteness: a randomized test of exact size 0.05 still has power 0.8941. Exact power is not monotone in n (0.9085 at 110, 0.8785 at the continuity-corrected 112), and the smallest n with exact power 0.90 is 109 (FX-08-NIST-SAMPLESIZE: 0.8941, 0.9085, 0.8785, 109). Report the exact power at the chosen n rather than trusting the formula's direction.

The library reports the exact power next to every approximate sample size (FX-08-NIST-SAMPLESIZE: 8.5638, 10.6, 0.9245, 101.22, 0.8901).

**Other models.** For GLMs and heteroscedastic regression, use an asymptotic or simulation method, clearly labelled.

**Equivalence and noninferiority.**

- Equivalence by TOST (R27a) uses the joint rejection probability, not two independent tests (FX-08-TOST-POWER: margin 0.5, standard error 0.15, true difference 0.1 give power 0.837308).
- Noninferiority uses a predeclared engineering margin.

**Variance components.** For mixed models and variance components, use simulation with the actual randomization and analysis, including boundary and convergence failures. For reliability studies, Walter, Eliasziw and Donner (R94) give an approximate sample-size formula for ICC studies (06 F).

### B2. Precision planning

- Target the expected or high-probability width of a confidence interval.
- Separate the uncertainty of the mean, of a future observation, and of tolerance content.

**Shared calibration bias.** For independent white noise plus a shared calibration bias, `var(mean) = sigma²/n + u_b²`. No n reaches a target variance at or below `u_b²` when sigma > 0 (FX-08-SHARED-FLOOR: sigma = 1 and u_b = 0.2 need 45 readings for u = 0.25, and u = 0.20 is infeasible for every n). Provide the cost-optimal trade between repeat runs and calibration (14 B and 12).

**Clustered samples.** For equicorrelated samples with m replicates per cluster and intra-cluster correlation rho, the design effect is `1 + (m - 1) rho` under equal cluster sizes (FX-08-DESIGN-EFFECT: m = 5 and rho = 0.1 give 1.4, so 100 observations carry the information of 71.4286 independent ones). Never apply this formula universally.

**Serial data.** For serially correlated data, the variance of the mean is `n^-2 1^T Sigma 1`. An effective sample size from autocorrelation requires stationarity and finite correlation.

### B3. Simulation-based power

Predeclare:

- the data-generating mechanism(s) and candidate n;
- the analysis algorithm, and the rejection or precision event;
- the number of replications and independent seeds.

Estimate the probability with binomial MCSE or an interval.

- Count fit failures as a distinct outcome, and show unconditional and conditional rates.
- Use an adaptive search for n with uncertainty bands, followed by independent confirmation at the chosen n. Do not assume noisy Monte Carlo estimates are monotone in n.
- Account for dropout, missingness and informative-missingness scenarios.
- Do not set n using an arbitrarily favourable parameter.

### B4. Bayesian assurance

Assurance (O'Hagan, Stevens and Campbell, R111) is the prior expectation of the power, averaged over the prior for the unknown effect. The design prior may differ from the prior used in the analysis; state both.

- Define the success criterion: posterior probability, width or decision loss.
- Report prior sensitivity.
- Use nested Monte Carlo with a budget and inner-approximation diagnostics.
- Make no generic claim that Bayesian assurance equals power.

### B5. Sequential inference

Three regimes must not be confused:

- **Fixed sample.**
- **Group-sequential boundaries.** These control the overall type I error over planned looks: Pocock's constant boundary (R114), O'Brien and Fleming's decreasing boundary (R113), and the alpha-spending functions of Lan and DeMets (R112), which allow unplanned look times.
- **Confidence sequences and e-values.** These are valid at arbitrary stopping times under their assumptions (Howard et al., R28; Ramdas et al., R115).

Looking repeatedly at a fixed-sample test inflates the error rate. The fixture FX-08-GROUP-SEQ covers five equally spaced looks at two-sided level 0.05:

- naive testing at 1.96 at every look has overall type I error 0.1417 by exact recursive integration (FX-08-GROUP-SEQ: 0.1417), confirmed by simulation;
- the Pocock constant is 2.41318 (FX-08-GROUP-SEQ: 2.41318);
- the O'Brien-Fleming boundaries are 4.56174, 3.22564, 2.63372, 2.28087 and 2.04007 (FX-08-GROUP-SEQ: 4.56174, 3.22564, 2.63372, 2.28087, 2.04007).

The two constants agree to three decimals with the commonly tabulated 2.413 and 2.040.

Further rules:

- Optional stopping on a Bayesian posterior does not automatically imply frequentist coverage.
- Distinguish a stop for precision, futility, budget, hardware failure or safety.
- Keep all attempted runs and their reasons. No real apparatus control.

## C. Verification

- **Analytic baselines.**
  - Normal mean power and confidence-interval width.
  - Parity with the legacy t-test.
  - Noncentral F against simulation (FX-08-ANOVA-POWER) and against a pinned external fixture.
- **Structural cases.**
  - Shared-error floor, including an infeasible target (FX-08-SHARED-FLOOR).
  - Design effect at cluster size 5 and rho = 0.1 (FX-08-DESIGN-EFFECT), plus the limits rho = 0 (deff = 1) and rho → 1 (deff = m) checked in the test.
  - TOST simulation against the joint normal analytic probability (FX-08-TOST-POWER).
  - Zero true effect gives a false-positive rate near alpha within MCSE.
- **Sequential behaviour.**
  - Show that peeking at fixed-n p-values inflates type I error (FX-08-GROUP-SEQ).
  - Compare valid predeclared sequential rules on fresh seeds.
  - Group-sequential constants by numerical integration of the crossing probability, confirmed by simulation (FX-08-GROUP-SEQ).
- **Assurance and cost.**
  - Simulated assurance with a conjugate normal prior compared with quadrature.
  - Cost search validated on an exhaustive tiny grid.
- **Diagnostics.** Include missing-data, fit-failure and nonmonotone estimated-power diagnostics. Report the number of replications and the uncertainty, never unsupported percentage precision.

Deliver:

- a planning report;
- power and precision versus cost curves, including the uncertainty floor;
- a connection to `ExperimentProtocol` before registration.

Every threshold is user-configurable, with units and rationale.

**Sources:** R15, R24a, R26, R27a, R28, R94, R109, R110, R111, R112, R113, R114, R115.
