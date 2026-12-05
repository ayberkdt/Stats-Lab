# ATHENS 2026 VV-UQ Curriculum Coverage

This matrix is the canonical scope ledger for the supplied ATHENS 2026
verification, validation, and uncertainty-quantification curriculum. Coverage
means that every topic is tracked; it does **not** mean every topic is already
implemented.

Status semantics:

- `Implemented`: a documented, cited, tested implementation exists at the
  evidence path.
- `Partial`: a prerequisite or first usable slice exists, but the complete
  curriculum outcome does not.
- `Planned`: the topic has an assigned phase and package owner but no qualifying
  implementation yet.

The curriculum is complete only when all 110 rows are `Implemented`, each with
repository evidence. `tests/test_athens_coverage.py` guards identity, count,
status, ownership, target, and evidence-path integrity.

| ID | Topic | Status | Target | Planned owner | Evidence |
|---|---|---|---|---|---|
| ATHENS-1.1 | Numerical simulation as a model-based computational experiment | Implemented | UQ-0 | `uncertis.uq` | `src/uncertis/uq/experiment.py`; `src/uncertis/uq/taxonomy.py`; `tests/test_uq0_solution_verification.py`; `docs/foundations/vv-uq-foundations.md` |
| ATHENS-1.2 | Solution verification: solving the equations right | Implemented | UQ-0 | `uncertis.uq.verification` | `src/uncertis/uq/verification.py`; `src/uncertis/uq/experiment.py`; `tests/test_uq0_solution_verification.py`; `docs/foundations/vv-uq-foundations.md`; `examples/parachute_vvuq_lab.py` |
| ATHENS-1.3 | Model validation: solving the right equations for intended use | Implemented | UQ-0 | `uncertis.validation` | `src/uncertis/validation/assessment.py`; `src/uncertis/validation/metrics.py`; `src/uncertis/validation/records.py`; `tests/test_model_validation.py`; `docs/foundations/model-validation.md` |
| ATHENS-1.4 | Uncertainty quantification workflow | Implemented | UQ-0 | `uncertis.uq` | `src/uncertis/uq/workflow_record.py`; `src/uncertis/workflow/study`; `tests/test_uq0_prediction_workflow.py`; `examples/uq_workflow_lab.py`; `docs/foundations/vv-uq-foundations.md` |
| ATHENS-1.5 | Numerical uncertainty | Implemented | UQ-0 | `uncertis.uq.verification` | `src/uncertis/uq/verification.py`; `src/uncertis/validation/prediction.py`; `tests/test_uq0_solution_verification.py`; `tests/test_uq0_prediction_workflow.py`; `docs/foundations/vv-uq-foundations.md`; `examples/parachute_vvuq_lab.py` |
| ATHENS-1.6 | Parametric uncertainty | Implemented | UQ-0 | `uncertis.uq` | `src/uncertis/modeling/inputs.py`; `src/uncertis/propagation/study.py`; `src/uncertis/inverse/nonlinear.py`; `src/uncertis/validation/prediction.py`; `tests/test_uq0_prediction_workflow.py`; `docs/foundations/vv-uq-foundations.md` |
| ATHENS-1.7 | Model-form uncertainty | Implemented | UQ-0 | `uncertis.validation` | `src/uncertis/validation/discrepancy.py`; `src/uncertis/validation/prediction.py`; `src/uncertis/validation/metrics.py`; `tests/test_uq0_prediction_workflow.py`; `docs/foundations/vv-uq-foundations.md`; `examples/parachute_vvuq_lab.py` |
| ATHENS-1.8 | Aleatory versus epistemic uncertainty | Implemented | UQ-0 | `uncertis.uq` | `src/uncertis/uq/taxonomy.py` |
| ATHENS-1.9 | Forward versus inverse problems | Implemented | UQ-0 | `uncertis.uq` | `src/uncertis/propagation/study.py`; `src/uncertis/inverse/nonlinear.py`; `src/uncertis/uq/workflow_record.py`; `tests/test_uq0_prediction_workflow.py`; `examples/uq_workflow_lab.py`; `docs/foundations/vv-uq-foundations.md` |
| ATHENS-1.10 | Quantity-of-interest definition and selection | Implemented | UQ-0 | `uncertis.uq` | `src/uncertis/uq/taxonomy.py` |
| ATHENS-2.1 | Random variables | Implemented | UQ-1 | `uncertis.probability` | `src/uncertis/probability/random_variables.py` |
| ATHENS-2.2 | Probability mass and density functions | Implemented | UQ-1 | `uncertis.distributions` | `src/uncertis/foundations/protocols.py`; `src/uncertis/distributions` |
| ATHENS-2.3 | Cumulative distribution functions | Implemented | UQ-1 | `uncertis.distributions` | `src/uncertis/foundations/protocols.py` |
| ATHENS-2.4 | Normal, Uniform, Lognormal, and Weibull families | Implemented | UQ-1 | `uncertis.distributions` | `src/uncertis/distributions/normal.py`; `src/uncertis/distributions/uniform.py`; `src/uncertis/distributions/lognormal.py`; `src/uncertis/distributions/weibull.py` |
| ATHENS-2.5 | Expectation and variance | Implemented | UQ-1 | `uncertis.probability` | `src/uncertis/probability/random_variables.py` |
| ATHENS-2.6 | Covariance and correlation | Implemented | UQ-1 | `uncertis.statistics` | `src/uncertis/statistics/descriptive.py` |
| ATHENS-2.7 | Multivariate random variables | Implemented | UQ-1 | `uncertis.multivariate` | `src/uncertis/multivariate/normal.py`; `src/uncertis/modeling/inputs.py`; `src/uncertis/modeling/fitting.py`; `tests/test_core_modeling.py`; `tests/test_generic_fitting_model_selection.py`; `docs/foundations/uncertainty-modeling-and-fitting.md` |
| ATHENS-2.8 | Multivariate normal distribution | Implemented | UQ-1 | `uncertis.multivariate` | `src/uncertis/multivariate/normal.py` |
| ATHENS-2.9 | Parameter estimation | Implemented | UQ-1 | `uncertis.inference` | `src/uncertis/inference/estimation.py`; `src/uncertis/inference/fitting.py`; `tests/test_generic_fitting_model_selection.py`; `docs/foundations/uncertainty-modeling-and-fitting.md` |
| ATHENS-2.10 | Maximum-likelihood estimation | Implemented | UQ-1 | `uncertis.inference` | `src/uncertis/inference/estimation.py`; `src/uncertis/inference/fitting.py`; `tests/test_generic_fitting_model_selection.py`; `docs/foundations/uncertainty-modeling-and-fitting.md` |
| ATHENS-2.11 | Kolmogorov-Smirnov and Anderson-Darling goodness-of-fit | Implemented | UQ-1 | `uncertis.inference.gof` | `src/uncertis/inference/goodness_of_fit.py`; `src/uncertis/inference/fitting.py`; `tests/test_generic_fitting_model_selection.py`; `docs/foundations/uncertainty-modeling-and-fitting.md` |
| ATHENS-2.12 | Confidence intervals and sampling concepts | Implemented | UQ-1 | `uncertis.inference` | `src/uncertis/inference/confidence.py`; `src/uncertis/inference/resampling.py`; `src/uncertis/inference/sampling_distributions.py`; `tests/test_classical_resampling_inference.py`; `docs/foundations/hypothesis-testing-and-bootstrap.md` |
| ATHENS-3.1 | Deterministic propagation map Y = g(X) | Implemented | UQ-2 | `uncertis.uq` | `src/uncertis/uq/taxonomy.py` |
| ATHENS-3.2 | Output mean under input uncertainty | Implemented | UQ-2 | `uncertis.propagation` | `src/uncertis/propagation/forward.py` |
| ATHENS-3.3 | Output variance under input uncertainty | Implemented | UQ-2 | `uncertis.propagation` | `src/uncertis/propagation/forward.py` |
| ATHENS-3.4 | Expectation integrals | Implemented | UQ-2 | `uncertis.propagation` | `src/uncertis/propagation/forward.py` |
| ATHENS-3.5 | Numerical quadrature for uncertainty propagation | Implemented | UQ-2 | `uncertis.numerics.quadrature` | `src/uncertis/numerics/quadrature.py` |
| ATHENS-3.6 | Basic Monte Carlo propagation | Implemented | UQ-2 | `uncertis.monte_carlo` | `src/uncertis/monte_carlo/estimation.py`; `src/uncertis/propagation/forward.py` |
| ATHENS-3.7 | Monte Carlo estimators | Implemented | UQ-2 | `uncertis.monte_carlo` | `src/uncertis/monte_carlo/estimation.py` |
| ATHENS-3.8 | Monte Carlo convergence | Implemented | UQ-2 | `uncertis.monte_carlo` | `src/uncertis/monte_carlo/estimation.py`; `src/uncertis/visualization/foundation_plots.py` |
| ATHENS-3.9 | Estimation error and estimator confidence intervals | Implemented | UQ-2 | `uncertis.monte_carlo` | `src/uncertis/monte_carlo/estimation.py`; `src/uncertis/inference/confidence.py` |
| ATHENS-3.10 | Computational cost and sample-budget tradeoffs | Implemented | UQ-2 | `uncertis.monte_carlo` | `src/uncertis/monte_carlo/estimation.py`; `src/uncertis/propagation/forward.py` |
| ATHENS-3.11 | Threshold and exceedance probabilities | Implemented | UQ-2 | `uncertis.propagation` | `src/uncertis/propagation/forward.py`; `src/uncertis/propagation/wilks.py`; `tests/test_wilks_and_certification.py` |
| ATHENS-4.1 | Standard Monte Carlo simulation | Implemented | UQ-3 | `uncertis.monte_carlo` | `src/uncertis/monte_carlo/estimation.py`; `examples/basic_monte_carlo_lab.py` |
| ATHENS-4.2 | Monte Carlo estimation of pi | Implemented | UQ-3 | `examples.monte_carlo` | `examples/basic_monte_carlo_lab.py` |
| ATHENS-4.3 | Variance-reduction principles | Implemented | UQ-3 | `uncertis.monte_carlo.variance_reduction` | `src/uncertis/monte_carlo/variance_reduction.py`; `docs/foundations/advanced-monte-carlo.md` |
| ATHENS-4.4 | Estimator efficiency | Implemented | UQ-3 | `uncertis.monte_carlo.diagnostics` | `src/uncertis/monte_carlo/variance_reduction.py`; `src/uncertis/visualization/foundation_plots.py` |
| ATHENS-4.5 | Root-N Monte Carlo convergence rate | Implemented | UQ-3 | `uncertis.monte_carlo.diagnostics` | `src/uncertis/monte_carlo/estimation.py`; `src/uncertis/visualization/foundation_plots.py` |
| ATHENS-4.6 | Strategy comparison and diagnostics | Implemented | UQ-3 | `uncertis.monte_carlo.diagnostics` | `src/uncertis/monte_carlo/variance_reduction.py`; `examples/advanced_monte_carlo_lab.py` |
| ATHENS-4.7 | Simulation-budget allocation | Implemented | UQ-3 | `uncertis.monte_carlo` | `src/uncertis/monte_carlo/variance_reduction.py` |
| ATHENS-4.8 | Antithetic variates | Implemented | UQ-3 | `uncertis.monte_carlo.variance_reduction` | `src/uncertis/monte_carlo/variance_reduction.py` |
| ATHENS-4.9 | Control variates | Implemented | UQ-3 | `uncertis.monte_carlo.variance_reduction` | `src/uncertis/monte_carlo/variance_reduction.py` |
| ATHENS-4.10 | Conditional Monte Carlo | Implemented | UQ-3 | `uncertis.monte_carlo.variance_reduction` | `src/uncertis/monte_carlo/variance_reduction.py` |
| ATHENS-4.11 | Stratified sampling | Implemented | UQ-3 | `uncertis.monte_carlo.variance_reduction` | `src/uncertis/monte_carlo/variance_reduction.py` |
| ATHENS-4.12 | Importance sampling | Implemented | UQ-3 | `uncertis.monte_carlo.importance_sampling` | `src/uncertis/monte_carlo/variance_reduction.py` |
| ATHENS-5.1 | Reliability as probability of satisfactory performance | Implemented | UQ-4 | `uncertis.reliability` | `src/uncertis/reliability/analysis.py`; `docs/foundations/reliability-analysis.md` |
| ATHENS-5.2 | Limit-state functions | Implemented | UQ-4 | `uncertis.reliability` | `src/uncertis/reliability/analysis.py` |
| ATHENS-5.3 | Failure probability | Implemented | UQ-4 | `uncertis.reliability` | `src/uncertis/reliability/analysis.py`; `src/uncertis/reliability/certification.py`; `examples/risk_analysis_lab.py` |
| ATHENS-5.4 | Rare-event probability estimation | Implemented | UQ-4 | `uncertis.reliability.rare_events` | `src/uncertis/reliability/analysis.py`; `examples/reliability_lab.py`; `src/uncertis/reliability/simulation.py`; `src/uncertis/reliability/particles.py`; `src/uncertis/reliability/splitting.py`; `src/uncertis/modeling/benchmarks.py`; `tests/test_rare_event_methods.py`; `examples/risk_analysis_lab.py` |
| ATHENS-5.5 | Direct Monte Carlo reliability estimation | Implemented | UQ-4 | `uncertis.reliability` | `src/uncertis/reliability/analysis.py`; `examples/risk_analysis_lab.py` |
| ATHENS-5.6 | Binomial confidence intervals for failure probability | Implemented | UQ-4 | `uncertis.reliability` | `src/uncertis/reliability/analysis.py`; `src/uncertis/inference/confidence.py`; `src/uncertis/reliability/certification.py`; `tests/test_wilks_and_certification.py` |
| ATHENS-5.7 | First-order reliability method (FORM) | Implemented | UQ-4 | `uncertis.reliability.form` | `src/uncertis/reliability/analysis.py`; `src/uncertis/reliability/model_based.py`; `docs/foundations/advanced-reliability.md`; `examples/risk_analysis_lab.py` |
| ATHENS-5.8 | Reliability index beta | Implemented | UQ-4 | `uncertis.reliability.form` | `src/uncertis/reliability/analysis.py`; `src/uncertis/reliability/model_based.py` |
| ATHENS-5.9 | Constrained optimization for reliability analysis | Implemented | UQ-4 | `uncertis.optimization` | `src/uncertis/reliability/analysis.py`; `docs/foundations/reliability-analysis.md`; `src/uncertis/reliability/model_based.py` |
| ATHENS-5.10 | Most-probable failure point and design point | Implemented | UQ-4 | `uncertis.reliability.form` | `src/uncertis/reliability/analysis.py`; `src/uncertis/reliability/model_based.py`; `src/uncertis/reliability/design_points.py`; `examples/risk_analysis_lab.py` |
| ATHENS-5.11 | Directional sampling and reliability-method comparison | Implemented | UQ-4 | `uncertis.reliability.directional` | `src/uncertis/reliability/analysis.py`; `examples/reliability_lab.py`; `src/uncertis/reliability/simulation.py`; `src/uncertis/reliability/directional.py`; `tests/test_rare_event_methods.py`; `examples/risk_analysis_lab.py` |
| ATHENS-6.1 | Local sensitivity analysis | Implemented | UQ-5 | `uncertis.sensitivity.local` | `src/uncertis/sensitivity/analysis.py`; `src/uncertis/sensitivity/taylor.py`; `tests/test_sobol_estimators_and_taylor.py`; `examples/flood_sensitivity_lab.py` |
| ATHENS-6.2 | Global sensitivity analysis | Implemented | UQ-5 | `uncertis.sensitivity.global_` | `src/uncertis/sensitivity/analysis.py`; `docs/foundations/sensitivity-analysis.md`; `src/uncertis/sensitivity/regression_based.py`; `src/uncertis/sensitivity/hsic.py`; `tests/test_regression_and_hsic_sensitivity.py`; `examples/flood_sensitivity_lab.py` |
| ATHENS-6.3 | Variance-based sensitivity decomposition | Implemented | UQ-5 | `uncertis.sensitivity.sobol` | `src/uncertis/sensitivity/analysis.py`; `src/uncertis/sensitivity/model_based.py`; `examples/flood_sensitivity_lab.py` |
| ATHENS-6.4 | Functional ANOVA decomposition | Implemented | UQ-5 | `uncertis.sensitivity.sobol` | `docs/foundations/sensitivity-analysis.md`; `docs/equation-registry.md`; `src/uncertis/sensitivity/model_based.py` |
| ATHENS-6.5 | First-order Sobol indices | Implemented | UQ-5 | `uncertis.sensitivity.sobol` | `src/uncertis/sensitivity/analysis.py`; `src/uncertis/sensitivity/_sobol_estimators.py`; `tests/test_sobol_estimators_and_taylor.py`; `examples/flood_sensitivity_lab.py` |
| ATHENS-6.6 | Second-order Sobol indices | Implemented | UQ-5 | `uncertis.sensitivity.sobol` | `src/uncertis/sensitivity/analysis.py` |
| ATHENS-6.7 | Total-effect Sobol indices | Implemented | UQ-5 | `uncertis.sensitivity.sobol` | `src/uncertis/sensitivity/analysis.py`; `src/uncertis/sensitivity/_sobol_estimators.py`; `examples/flood_sensitivity_lab.py` |
| ATHENS-6.8 | Monte Carlo estimation of sensitivity indices | Implemented | UQ-5 | `uncertis.sensitivity.estimation` | `src/uncertis/sensitivity/analysis.py`; `tests/test_uq5_sensitivity.py`; `src/uncertis/sensitivity/_sobol_estimators.py`; `tests/test_sobol_estimators_and_taylor.py` |
| ATHENS-6.9 | Input-importance ranking | Implemented | UQ-5 | `uncertis.sensitivity` | `src/uncertis/sensitivity/analysis.py`; `examples/sensitivity_lab.py`; `src/uncertis/sensitivity/model_based.py`; `examples/flood_sensitivity_lab.py` |
| ATHENS-6.10 | Dimension reduction using sensitivity results | Implemented | UQ-5 | `uncertis.sensitivity` | `src/uncertis/sensitivity/analysis.py`; `examples/flood_sensitivity_lab.py` |
| ATHENS-6.11 | Uncertainty-reduction strategy | Implemented | UQ-5 | `uncertis.sensitivity` | `src/uncertis/sensitivity/analysis.py`; `docs/foundations/sensitivity-analysis.md`; `examples/flood_sensitivity_lab.py` |
| ATHENS-7.1 | Forward versus inverse formulation | Implemented | UQ-6 | `uncertis.inverse` | `docs/foundations/inverse-problems-and-calibration.md` |
| ATHENS-7.2 | Observation models | Implemented | UQ-6 | `uncertis.inverse.observation` | `src/uncertis/inverse/observation.py` |
| ATHENS-7.3 | Measurement-noise models | Implemented | UQ-6 | `uncertis.inverse.observation` | `src/uncertis/inverse/observation.py` |
| ATHENS-7.4 | Parameter identification | Implemented | UQ-6 | `uncertis.inverse` | `src/uncertis/inverse/calibration.py`; `src/uncertis/inverse/nonlinear.py` |
| ATHENS-7.5 | Least-squares estimation | Implemented | UQ-6 | `uncertis.inference.regression` | `src/uncertis/inference/regression.py` |
| ATHENS-7.6 | Linear regression for calibration | Implemented | UQ-6 | `uncertis.inference.regression` | `src/uncertis/inference/regression.py`; `src/uncertis/inverse/calibration.py` |
| ATHENS-7.7 | Bayesian inference | Implemented | UQ-6 | `uncertis.inference.bayesian` | `src/uncertis/inference/bayesian.py`; `docs/foundations/inverse-problems-and-calibration.md` |
| ATHENS-7.8 | Prior distributions | Implemented | UQ-6 | `uncertis.inference.bayesian` | `src/uncertis/multivariate/normal.py`; `src/uncertis/inference/bayesian.py` |
| ATHENS-7.9 | Likelihood functions | Implemented | UQ-6 | `uncertis.inference.likelihood` | `src/uncertis/inference/bayesian.py`; `src/uncertis/inverse/observation.py` |
| ATHENS-7.10 | Posterior distributions | Implemented | UQ-6 | `uncertis.inference.bayesian` | `src/uncertis/inference/bayesian.py` |
| ATHENS-7.11 | Gaussian conditioning | Implemented | UQ-6 | `uncertis.multivariate.gaussian` | `src/uncertis/inference/bayesian.py`; `tests/test_uq6_inverse_calibration.py` |
| ATHENS-7.12 | Posterior sampling | Implemented | UQ-6 | `uncertis.inference.sampling` | `src/uncertis/inference/bayesian.py`; `src/uncertis/inference/mcmc.py` |
| ATHENS-7.13 | Posterior-predictive distributions and checks | Implemented | UQ-6 | `uncertis.inference.predictive` | `src/uncertis/inference/bayesian.py`; `examples/bayesian_calibration_lab.py` |
| ATHENS-7.14 | Model discrepancy in calibration | Implemented | UQ-6 | `uncertis.validation.discrepancy` | `src/uncertis/validation/discrepancy.py`; `docs/foundations/inverse-problems-and-calibration.md` |
| ATHENS-7.15 | Calibration versus prediction | Implemented | UQ-6 | `uncertis.inverse` | `src/uncertis/inverse/calibration.py`; `examples/bayesian_calibration_lab.py` |
| ATHENS-8.1 | Dynamic state-space models | Implemented | UQ-7 | `uncertis.filtering.state_space` | `src/uncertis/filtering/state_space.py`; `docs/foundations/filtering-and-data-assimilation.md` |
| ATHENS-8.2 | Discrete-time dynamical systems | Implemented | UQ-7 | `uncertis.filtering.state_space` | `src/uncertis/filtering/state_space.py`; `tests/test_uq7_filtering.py` |
| ATHENS-8.3 | State estimation | Implemented | UQ-7 | `uncertis.filtering` | `src/uncertis/filtering/kalman.py`; `tests/test_uq7_filtering.py` |
| ATHENS-8.4 | Prediction step | Implemented | UQ-7 | `uncertis.filtering.kalman` | `src/uncertis/filtering/kalman.py`; `tests/test_uq7_filtering.py` |
| ATHENS-8.5 | Observation model for filtering | Implemented | UQ-7 | `uncertis.filtering.state_space` | `src/uncertis/filtering/state_space.py`; `src/uncertis/filtering/kalman.py` |
| ATHENS-8.6 | Measurement-update step | Implemented | UQ-7 | `uncertis.filtering.kalman` | `src/uncertis/filtering/kalman.py`; `tests/test_uq7_filtering.py` |
| ATHENS-8.7 | Process noise and measurement noise | Implemented | UQ-7 | `uncertis.filtering.state_space` | `src/uncertis/filtering/state_space.py`; `docs/foundations/filtering-and-data-assimilation.md`; `tests/test_uq7_filtering.py` |
| ATHENS-8.8 | Covariance propagation | Implemented | UQ-7 | `uncertis.filtering.kalman` | `src/uncertis/filtering/kalman.py`; `tests/test_uq7_filtering.py` |
| ATHENS-8.9 | Sequential Bayesian updating | Implemented | UQ-7 | `uncertis.filtering.kalman` | `src/uncertis/filtering/kalman.py`; `src/uncertis/filtering/particle.py`; `docs/foundations/filtering-and-data-assimilation.md` |
| ATHENS-8.10 | Data assimilation | Implemented | UQ-7 | `uncertis.data_assimilation` | `src/uncertis/data_assimilation/enkf.py`; `src/uncertis/data_assimilation/variational.py`; `tests/test_uq7_filtering.py` |
| ATHENS-8.11 | Filtering versus smoothing | Implemented | UQ-7 | `uncertis.filtering.kalman` | `src/uncertis/filtering/kalman.py`; `docs/foundations/filtering-and-data-assimilation.md`; `tests/test_uq7_filtering.py` |
| ATHENS-8.12 | Kalman filter | Implemented | UQ-7 | `uncertis.filtering.kalman` | `src/uncertis/filtering/kalman.py`; `tests/test_uq7_filtering.py` |
| ATHENS-8.13 | Extended Kalman filter | Implemented | UQ-7 | `uncertis.filtering.extended` | `src/uncertis/filtering/extended.py`; `tests/test_uq7_filtering.py` |
| ATHENS-8.14 | Ensemble Kalman filter | Implemented | UQ-7 | `uncertis.data_assimilation.enkf` | `src/uncertis/data_assimilation/enkf.py`; `tests/test_uq7_filtering.py` |
| ATHENS-8.15 | Particle filtering | Implemented | UQ-7 | `uncertis.filtering.particle` | `src/uncertis/filtering/particle.py`; `tests/test_uq7_filtering.py` |
| ATHENS-9.1 | Statistical fitting laboratory | Implemented | LAB-1 | `examples.labs.statistical_fitting` | `examples/statistical_fitting_lab.py`; `examples/model_selection_lab.py`; `src/uncertis/visualization/foundation_plots.py`; `docs/foundations/uncertainty-modeling-and-fitting.md` |
| ATHENS-9.2 | Basic Monte Carlo laboratory | Implemented | LAB-2 | `examples.labs.basic_monte_carlo` | `examples/basic_monte_carlo_lab.py`; `src/uncertis/visualization/foundation_plots.py` |
| ATHENS-9.3 | Advanced Monte Carlo variance-reduction laboratory | Implemented | LAB-3 | `examples.labs.advanced_monte_carlo` | `examples/advanced_monte_carlo_lab.py`; `docs/foundations/advanced-monte-carlo.md` |
| ATHENS-9.4 | Reliability laboratory with FORM and directional sampling | Implemented | LAB-4 | `examples.labs.reliability` | `examples/reliability_lab.py`; `docs/foundations/reliability-analysis.md` |
| ATHENS-9.5 | Bayesian calibration laboratory | Implemented | LAB-5 | `examples.labs.bayesian_calibration` | `examples/bayesian_calibration_lab.py`; `docs/foundations/inverse-problems-and-calibration.md` |
| ATHENS-9.6 | Uncertainty-visualization laboratory | Implemented | LAB-6 | `uncertis.visualization` | `examples/uncertainty_visualization_lab.py`; `src/uncertis/visualization/uncertainty.py`; `src/uncertis/visualization/uq.py`; `tests/test_visualization_theme.py`; `docs/foundations/visual-language.md` |
| ATHENS-10.1 | Probability prerequisite | Implemented | PRE-1 | `uncertis.probability` | `docs/foundations/probability.md`; `docs/foundations/random-variables.md`; `docs/prerequisites/probability-and-statistics-refresher.md`; `tests/test_finite_probability.py`; `tests/test_random_variables.py`; `tests/test_prerequisite_guides.py` |
| ATHENS-10.2 | Statistics prerequisite | Implemented | PRE-1 | `uncertis.statistics` | `docs/foundations/descriptive-statistics.md`; `docs/prerequisites/probability-and-statistics-refresher.md`; `src/uncertis/statistics/descriptive.py`; `src/uncertis/statistics/order.py`; `tests/test_descriptive.py`; `tests/test_prerequisite_guides.py` |
| ATHENS-10.3 | Linear-algebra prerequisite | Implemented | PRE-1 | `uncertis.linalg` | `src/uncertis/linalg/dense.py`; `docs/prerequisites/linear-algebra.md`; `tests/test_core_modeling.py`; `tests/test_prerequisite_bridges.py`; `tests/test_prerequisite_guides.py` |
| ATHENS-10.4 | Numerical integration, convergence, and error prerequisite | Implemented | PRE-1 | `uncertis.numerics` | `src/uncertis/numerics/quadrature.py`; `src/uncertis/uq/verification.py` |
| ATHENS-10.5 | Optimization prerequisite | Implemented | PRE-1 | `uncertis.optimization` | `src/uncertis/optimization`; `docs/prerequisites/optimization.md`; `tests/test_core_modeling.py`; `tests/test_prerequisite_guides.py` |
| ATHENS-10.6 | Multivariable calculus, Jacobians, and conditional distributions | Implemented | PRE-1 | `docs.prerequisites` | `src/uncertis/multivariate/normal.py`; `src/uncertis/multivariate/transforms.py`; `src/uncertis/linalg/dense.py`; `tests/test_prerequisite_bridges.py`; `docs/prerequisites/multivariable-calculus-and-conditioning.md`; `tests/test_prerequisite_guides.py` |
| ATHENS-10.7 | R programming bridge | Implemented | PRE-1 | `docs.prerequisites.r-bridge` | `docs/prerequisites/r-bridge.md`; `tests/test_r_bridge_examples.py`; `tests/test_prerequisite_guides.py` |
