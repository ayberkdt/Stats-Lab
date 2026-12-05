# ADR-0180: Multi-parameter value of information, regression EVSI and recalibration intervals from a fitted drift

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 14 (conformity risk and value of information) and work package
15 (traceability and recalibration) each had an estimator or a fit that
stopped one step short of the decision it is meant to support.

- `engineering.risk.decision.partial_evpi.regression_partial_evpi` estimates a
  partial EVPI for one parameter. A decision usually depends on several
  uncertain inputs that are learned together, and the net benefit may hold
  an interaction. Nothing estimated the EVSI from simulated draws without
  the nested inner loop, and the conformity decision of
  `engineering.risk.decision.partial_evpi.three_action_decision` was not expressed as
  the finite `engineering.risk.DecisionProblem` that the roadmap names as the decision
  class to extend.
- `measurement.traceability.multi_parent_chains.fit_linear_drift` returns the maximum
  likelihood drift of a history with interval-censored entries and its
  covariance, but `measurement.recalibration_interval` accepts only a
  `LinearDriftModel` whose bias and rate are independent, so the fit did not
  feed the interval rule, and there was no check of a fit against later
  inspections.

## Decision

1. **New module `engineering.risk.decision.multi_parameter` (layer 6)**, standard
   library only, importing `engineering.risk`, `engineering.reliability` (the bivariate normal
   distribution function) and lower layers:
   - `multi_parameter_partial_evpi` regresses the net benefit of every
     decision on the orthonormalized monomials of several standardized
     parameters up to a total degree (`degree=2` is the full quadratic
     basis); the degree is chosen by the leave-one-out residual sum, a
     redundant column is dropped, the standard error is a bootstrap with the
     basis fixed, and `interactions=False` gives the additive basis
     [EQ-MEAS-VOI-010];
   - `regression_evsi` is the same engine on summary statistics of data
     simulated from the prior and the likelihood; the fitted values estimate
     `E[NB | T]` and the estimate is the EVSI of the summary
     [EQ-MEAS-VOI-011];
   - `linear_gaussian_partial_evpi` and `linear_gaussian_evsi` are the
     closed forms for a linear accept value with independent normal
     parameters, used as the exact reference of both estimators
     [EQ-MEAS-VOI-012];
   - `conformity_decision_problem` builds a `engineering.risk.DecisionProblem` with the
     states conforming and nonconforming and the loss matrix of the
     accept-or-reject decision, and `conformity_retest_value` values a retest
     whose reading is recorded in classes through
     `DecisionProblem.preposterior`, with exact class likelihoods from the
     bivariate normal distribution function [EQ-MEAS-VOI-013].
2. **New module `measurement.traceability.drift_models` (layer 5)**, standard library
   only:
   - `fitted_drift_risks` and `recalibration_interval_from_fit` evaluate the
     out-of-tolerance probability from the fitted line and its covariance,
     `N(a + b t, sigma^2 + C_aa + 2 t C_ab + t^2 C_bb)`, and apply the
     longest-interval rule of `recalibration_interval` (stop at the first
     violation, never beyond the policy maximum), returning the plug-in
     risks beside them [EQ-MEAS-TRC-006];
   - `holdout_drift_check` fits the inspections up to a cutoff and reports
     the standardized residual of each later exact entry and the predictive
     probability of each later interval entry [EQ-MEAS-TRC-007].
3. A fit that did not converge, a missing covariance when the covariance is
   requested, a perfect or useless retest for the classified record and a
   posterior that is already certain are refused with `ValueError`; there is
   no plug-in or unclassified fallback.

## Not started

The roadmap names these items without a formula, so none was invented:

- non-linear drift (quadratic, exponential or Brownian) with maximum
  likelihood: section C lists "Brownian or linear drift, survival, or
  hierarchical models" without equations, and quadratic and exponential
  forms are not named at all;
- a hierarchical drift model across several instruments of one type;
- a cost-based recalibration plan (calibration cost against out-of-tolerance
  exposure per unit time, downtime and failure consequences), and the
  comparison of fixed-calendar, usage-based and risk-based plans, and the
  check-standard control-chart triggers;
- digital calibration certificate I/O (section B, a separate package);
- smoothers other than a polynomial basis (splines, additive models,
  Gaussian processes) for the regressions: only a polynomial basis is
  implemented, and its degree is the reported smoothing choice.

## Consequences

- The regression estimators have two error sources: the bootstrap error
  (sampling of the draws, basis fixed) and the regression bias of a basis
  that is too poor. Only the first is reported; a basis chosen by the
  leave-one-out sum protects against, but does not remove, the second. The
  number of terms grows as `C(k + p, p)`, so a full cubic basis in six or
  more parameters needs several thousand draws.
- The regression EVSI is the value of the summary, not of the data: it is a
  lower bound in expectation unless the summary is sufficient for the
  decision.
- The classified retest needs a positive finite retest variance; a perfect
  retest has a continuous outcome and stays with `three_action_decision`.
  Only one limit and a normal posterior are supported; two-sided and vector
  specifications are not.
- `DecisionProblem.preposterior` clips a tiny negative EVSI at zero as it
  did before; the class likelihoods are renormalized after a rounding-level
  negative joint probability, and a clearly negative one raises
  `ArithmeticError`.
- The fitted-drift risk uses the asymptotic covariance of the fit, which is
  unreliable for short histories, and includes the error scale `sigma` of
  the inspections in the predictive deviation. The held-out check is a
  summary to be read: it applies no pass or fail threshold, and its
  residuals are correlated through the shared fit.

## Verification evidence

`tests/test_risk_value_of_information_multi.py` (23 tests):

- FX-14-EVPI-EVSI: closed forms EVPI 0.2667612421, EVSI 0.1974780654 and
  preposterior standard deviation 0.8164965809, each within half a unit of
  the stored digit, and equal to `normal_value_of_information` to relative
  1e-12; the regression EVSI of 1500 draws lies within four bootstrap
  standard errors (0.0109 at degree 1) of 0.1974781, both for the sufficient
  statistic and for two raw readings as two summaries (noise variance
  0.25).
- FX-14-CAL-VS-REPEATS: EVSI 0.1878311337 (effective noise 0.6) and
  0.1929716729 (0.5 + 1/22) within half a unit of the stored digit, net
  values 0.1678311337 and 0.1789716729.
- Three-parameter linear Gaussian case: the closed forms 0.302707, 0.348876
  and 0.427896 (one, two and three parameters) are ordered, and the
  quadratic-basis estimate for two parameters lies within four bootstrap
  standard errors of 0.348876; for `NB = phi_1 phi_2 - c` the full quadratic
  basis matches a Simpson reference of the outer integral while the linear
  and the additive bases miss it by more than 0.05; `k = 1` equals
  `regression_partial_evpi` to relative 1e-12.
- FX-14-SPECIFIC-RISK: the nonconformity probability 0.1586552539 (mean 505,
  sd 5, lower limit 500) is the second state probability of the decision
  problem; accept and reject losses and the EVPI equal
  `three_action_decision` to relative 1e-12; the class likelihoods and the
  EVSI of a retest recorded in four classes equal a Simpson quadrature of
  the joint density to 1e-8 for both sides; `0 <= EVSI <= continuous retest
  <= EVPI`, and 400 classes reach the continuous value within 1e-4.

`tests/test_measurement_drift_models.py` (13 tests):

- FX-15-DRIFT-OOT: a fit with `a = 0`, `b = 0.02`, `sigma = 0.05`,
  `Var(b) = 0.01^2` gives 1.92784e-05, 0.0105927, 0.121901, 0.322223 and
  0.626166 at 3, 6, 9, 12 and 18 months, each within half a unit of the last
  stored digit; the risks and the interval 7 equal `recalibration_interval`
  of `LinearDriftModel(0.05, 0.02, 0.01, 0.3)` to relative 1e-12; a policy
  maximum of 5 caps the interval at 5, a limit of 1e-12 gives no interval,
  and a later low-risk candidate is not chosen across a violation.
- The cross term `2 t C_ab` of the covariance enters the predictive spread
  (relative 1e-12 against `erfc`); a seeded censored history is fitted and
  the recommendation equals an exhaustive scan.
- Held-out check: the residuals and interval probabilities equal the
  predictive formula to 1e-12; for a linear truth the mean `z` lies within
  four standard errors and the root mean square within 0.5 to 1.6; an
  upward bend after the cutoff gives a mean `z` above 2; a non-converged fit,
  a missing covariance, invalid limits and an empty held-out part are
  refused.
- FX-15-SHARED-STANDARD does not apply to these modules; the multi-parent
  graph is covered by ADR-0168.
