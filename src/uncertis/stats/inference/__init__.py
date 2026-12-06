"""Statistical estimation, testing, resampling, Bayesian updating, and diagnostics.

Classical tests and intervals, the bootstrap, regression and generalized
linear models, EM and mixtures, hierarchical and conjugate Bayesian models,
missing data, and MCMC live here. Survival analysis is in
:mod:`.survival` and the probabilistic-programming interface in :mod:`.ppl`.

Main entry points:
    ``two_sample_t_test``: Welch (default) or pooled t test for two
        independent samples.
    ``paired_t_test``: t test on the differences of paired measurements.
    ``delayed_acceptance_metropolis`` (experimental, 0.28): two-stage
        Metropolis-Hastings that screens proposals with a cheap surrogate
        and keeps the exact target as invariant law.
    ``bootstrap_confidence_interval``: nonparametric bootstrap interval
        (BCa by default).
    ``adjust_p_values``: Bonferroni, Holm, BH, and BY adjustment.
    ``fit_linear_model``: OLS and WLS through Householder QR.
    ``linear_model_anova`` / ``factorial_design``: type I, II, and III ANOVA
        tables; ``nested_f_test``, ``breusch_pagan_test``, ``durbin_watson``.
    ``marginal_means``: estimated marginal means with Tukey-Kramer contrasts.
    ``anderson_darling_test``: Anderson-Darling statistic with its
        fully specified-null p-value (``anderson_darling_cdf``,
        ``anderson_darling_asymptotic_cdf``).
    ``cramer_von_mises_test``: Cramer-von Mises statistic with its fully
        specified-null p-value (``cramer_von_mises_sf``,
        ``cramer_von_mises_cdf``, ``cramer_von_mises_asymptotic_cdf``).
    ``fit_distribution_moments``: method-of-moments fits (fitdistrplus
        ``mme`` conventions) with delta-method standard errors.
    ``parameter_uncertainty_band``: pointwise CDF and quantile bands from
        the asymptotic normal law of fitted parameters.
    ``fit_glm``: generalized linear models fitted by IRLS.
    ``fit_linear_mixed_model``: linear mixed models by profiled ML or REML
        with Satterthwaite t tests.
    ``fit_generalized_linear_mixed_model``: binomial and Poisson mixed
        models by Laplace or adaptive Gauss-Hermite quadrature.
    ``fit_negative_binomial_regression``: NB2 count regression with exposures
        and the size estimated by maximum likelihood.
    ``fit_zero_inflated`` and ``fit_hurdle``: zero-inflated and hurdle
        Poisson or NB2 regressions.
    ``fit_ordinal_logistic`` and ``fit_multinomial_logit``: proportional-odds
        and baseline-category logit models with average marginal effects.
    ``hierarchical_normal_posterior``: exact grid posterior of the normal
        hierarchical model.
    ``pool_estimates``: Rubin's rules for multiply imputed data.
    ``fit_pspline``, ``fit_smoothing_spline``: penalized regression
        splines and cubic smoothing splines with the smoothing parameter
        chosen by REML or GCV, with pointwise bands.
    ``loess``, ``isotonic_regression``, ``kernel_regression``: local,
        monotone, and kernel smoothers.
    ``fit_additive_model``: Gaussian additive models with one smoothing
        parameter per term.
    ``principal_components``, ``factor_analysis``: PCA and
        maximum-likelihood factor analysis with varimax rotation.
    ``fit_linear_discriminant``, ``fit_quadratic_discriminant``, ``kmeans``:
        Gaussian classifiers and k-means clustering with the silhouette.
    ``fit_robust_linear_model``, ``robust_location``: Huber and biweight
        M-estimators by IRLS with a MAD scale and sandwich standard errors;
        ``theil_sen_slope`` for the median of pairwise slopes.
    ``fit_quantile_regression``: exact linear quantile regression with
        pairs-bootstrap intervals.
    ``kruskal_wallis_test``, ``friedman_test``, ``shapiro_wilk_test``,
        ``levene_test``, ``fligner_killeen_test``, ``welch_anova``,
        ``tukey_hsd_test``, ``dunn_test``: k-sample, blocked, normality,
        variance, and post hoc tests.
    ``fisher_exact_rxc_test``: Fisher-Freeman-Halton exact test of
        independence for r x c tables.
    ``preconditioned_crank_nicolson``: dimension-robust MCMC for a
        likelihood times an ``N(0, I)`` prior.
    ``sequential_monte_carlo``: adaptive likelihood tempering with the
        evidence ``log Z`` and its Lee-Whiteley error estimate.
    ``abc_rejection``, ``abc_smc``: likelihood-free rejection and
        population Monte Carlo approximate Bayesian computation.
    ``fit_from_quantiles``, ``compare_elicited_fits``: laws fitted to an
        expert's stated quantiles (normal, Student-t, lognormal, gamma,
        Weibull, beta, triangular, PERT, uniform) with residuals and
        feedback quantiles; ``pert_from_quantiles`` and
        ``triangular_from_quantiles`` solve the absolute bounds of a
        three-point judgement stated as quantiles.
    ``linear_opinion_pool``, ``logarithmic_opinion_pool``,
        ``quantile_average``: pool several experts' laws (mixture, geometric
        pool, Vincentization).
    ``cooke_classical_model``: performance-based expert weights (Cooke):
        calibration, information, cut-off optimisation and the global
        weights decision maker.

Assumptions:
    Every test states its sampling model: t tests assume independent normal
    observations (normal differences when paired), rank and permutation
    tests assume exchangeability under the null, and chi-square references
    are large-sample approximations. Mixed-model variance components are
    estimated on the boundary of their parameter space when the data favour
    zero, and GLMM likelihoods are Laplace or quadrature approximations.
    The bootstrap assumes independent, identically distributed
    observations. GLM standard errors are
    large-sample Wald values. EM for incomplete data and multiple
    imputation assume data missing at random.

Common pitfalls:
    - ``two_sample_t_test`` treats the samples as independent; paired
      measurements need ``paired_t_test``.
    - A one-sided ``alternative`` changes the p-value only; the reported
      ``confidence_interval`` is always two-sided.
    - ``fit_glm`` defaults to ``family="gaussian"``; binomial responses are
      proportions with the trials passed as ``weights``.
    - ``adjust_p_values`` defaults to Holm (FWER control); BH and BY
      control the FDR.
    - ``bootstrap`` and ``bootstrap_confidence_interval`` with
      ``seed=None`` draw fresh entropy and are not reproducible.
    - Spline fits do not extrapolate: ``PSplineFit.predict`` and additive
      terms raise outside the knot domain, and a natural smoothing spline
      is only linear beyond its end knots.
    - ``principal_components`` and ``kmeans`` depend on the units of the
      columns; pass ``standardize=True`` or scale the data first.
    - The zero coefficients of ``fit_zero_inflated`` model the odds of a
      structural zero, those of ``fit_hurdle`` the odds of a positive count;
      ``vuong_test`` is not a test for zero inflation (see
      docs/foundations/count-and-categorical-regression.md).
    - ``fit_robust_linear_model`` resists outlying responses, not outlying
      design points; one bad leverage point can still break it.

Guide: docs/foundations/hypothesis-testing-and-bootstrap.md
(robust and quantile regression: docs/foundations/robust-and-quantile-regression.md)

References:
    [REF-CASELLA-BERGER-2002], [REF-EFRON-TIBSHIRANI-1993],
    [REF-MCCULLAGH-NELDER-1989], [REF-HOLM-1979],
    [REF-BENJAMINI-HOCHBERG-1995], [REF-GELMAN-ETAL-2013],
    [REF-LITTLE-RUBIN-2019], [REF-CHRISTEN-FOX-2005].

"""

from uncertis.stats.inference.approximate.abc import (
    ABCResult,
    abc_rejection,
    abc_smc,
    euclidean_distance,
)
from uncertis.stats.inference.approximate.amortized import (
    AmortizedGaussianPosterior,
    fit_amortized_gaussian_posterior,
)
from uncertis.stats.inference.approximate.gaussian_vi import VariationalResult, advi
from uncertis.stats.inference.approximate.svgd import (
    SVGDResult,
    median_bandwidth,
    stein_variational_gradient_descent,
    svgd_direction,
)
from uncertis.stats.inference.bayesian.conjugate import (
    GaussianLinearPosterior,
    NormalInverseGamma,
    PosteriorPredictive,
    PosteriorPredictiveCheck,
    StudentTPredictive,
    condition_linear_gaussian,
    condition_linear_normal_inverse_gamma,
    gaussian_log_likelihood,
    posterior_predictive,
    posterior_predictive_check,
    student_t_cdf,
    student_t_quantile,
)
from uncertis.stats.inference.bayesian.elicitation import (
    CalibrationScore,
    CookeResult,
    CutoffCandidate,
    DecisionMakerScore,
    ElicitedFitComparison,
    ExpertAssessment,
    InformationScore,
    LogarithmicPool,
    QuantileFit,
    ThreePointFit,
    VincentizedLaw,
    compare_elicited_fits,
    cooke_bin_probabilities,
    cooke_calibration,
    cooke_classical_model,
    cooke_decision_maker_law,
    cooke_information,
    cooke_intrinsic_ranges,
    cooke_weights,
    fit_from_quantiles,
    linear_opinion_pool,
    logarithmic_opinion_pool,
    pert_from_quantiles,
    pert_from_three_points,
    quantile_average,
    triangular_from_quantiles,
    triangular_from_three_points,
)
from uncertis.stats.inference.bayesian.psis import (
    GeneralizedParetoFit,
    ImportanceEstimate,
    PSISLOOResult,
    PSISResult,
    fit_generalized_pareto,
    pareto_k_threshold,
    pareto_smooth,
    psis_expectation,
    psis_loo,
    psis_tail_size,
)
from uncertis.stats.inference.bayesian.sbc import (
    SBCResult,
    rank_statistic,
    simulation_based_calibration,
)
from uncertis.stats.inference.estimation.continuous_mle import (
    fit_gamma_mle,
    fit_lognormal_mle,
    fit_multivariate_normal_mle,
    fit_normal_mle,
    fit_weibull_mle,
)
from uncertis.stats.inference.estimation.count_distributions import (
    CountFit,
    CountGoodnessOfFit,
    count_goodness_of_fit,
    fit_negative_binomial_counts,
    fit_poisson_counts,
    poisson_mean_interval,
)
from uncertis.stats.inference.estimation.estimator_properties import (
    ConsistencyRow,
    EstimatorEvaluation,
    EstimatorRisk,
    MLEEfficiency,
    RaoBlackwellComparison,
    SufficiencyCheck,
    check_sufficiency,
    consistency_profile,
    cramer_rao_bound,
    evaluate_estimator,
    minimum_mse_variance_divisor,
    mle_efficiency,
    normal_variance_estimator_risk,
    poisson_zero_indicator,
    poisson_zero_probability_risks,
    poisson_zero_rao_blackwell,
    uniform_maximum_risks,
)
from uncertis.stats.inference.estimation.fitting import (
    BETA_FAMILY,
    EXPONENTIAL_FAMILY,
    GAMMA_FAMILY,
    GEV_FAMILY,
    GUMBEL_FAMILY,
    LOGISTIC_FAMILY,
    LOGNORMAL_FAMILY,
    NORMAL_FAMILY,
    STANDARD_FAMILIES,
    STUDENT_T_FAMILY,
    UNIFORM_FAMILY,
    WEIBULL_FAMILY,
    BootstrapGoodnessOfFit,
    CandidateAssessment,
    DistributionFamily,
    FitResult,
    FittableDistribution,
    ModelSelectionResult,
    ModelSelectionWarning,
    akaike_weights,
    bootstrap_goodness_of_fit,
    family_by_name,
    fit_distribution,
    information_criteria,
    pp_points,
    qq_points,
    select_distribution,
)
from uncertis.stats.inference.estimation.moments import (
    MOMENT_FAMILIES,
    MomentFitResult,
    fit_distribution_moments,
)
from uncertis.stats.inference.estimation.parameter_bands import (
    ParameterUncertaintyBand,
    parameter_uncertainty_band,
)
from uncertis.stats.inference.mcmc.core import (
    ConvergenceWarning,
    LaplaceApproximation,
    LogDensity,
    MarkovChain,
    MCMCResult,
    ParameterSummary,
    adaptive_metropolis,
    bulk_effective_sample_size,
    convergence_warnings,
    effective_sample_size,
    laplace_approximation,
    mcse_quantile,
    monte_carlo_standard_error,
    quantile_effective_sample_size,
    random_walk_metropolis,
    rank_normalized_rhat,
    split_rhat,
    summarize_draws,
    tail_effective_sample_size,
)
from uncertis.stats.inference.mcmc.delayed_acceptance import (
    DelayedAcceptanceResult,
    delayed_acceptance_metropolis,
)
from uncertis.stats.inference.mcmc.ensemble import (
    EnsembleResult,
    LocalKernel,
    ParallelTemperingResult,
    parallel_tempering,
    stretch_move_sampler,
)
from uncertis.stats.inference.mcmc.hamiltonian import (
    GradientFunction,
    HamiltonianChainStatistics,
    HamiltonianResult,
    adaptation_windows,
    hamiltonian_energy,
    hamiltonian_monte_carlo,
    hamiltonian_warnings,
    leapfrog,
    no_u_turn_sampler,
)
from uncertis.stats.inference.mcmc.hierarchical import (
    BetaBinomialEmpiricalBayes,
    HierarchicalNormalPosterior,
    HierarchicalNormalSamples,
    beta_binomial_log_likelihood,
    fit_beta_binomial,
    half_cauchy_log_prior,
    hierarchical_normal_posterior,
    non_centered_log_density,
    sample_hierarchical_normal,
    shrinkage_factors,
)
from uncertis.stats.inference.mcmc.langevin import (
    mala_log_acceptance_ratio,
    metropolis_adjusted_langevin,
)
from uncertis.stats.inference.mcmc.nested_rhat import NestedRhat, nested_rhat
from uncertis.stats.inference.mcmc.pcn import preconditioned_crank_nicolson
from uncertis.stats.inference.mcmc.predictive_checks import (
    PosteriorPredictivePValues,
    PredictiveStatisticCheck,
    pit_uniformity,
    pit_values,
    posterior_predictive_pvalues,
)
from uncertis.stats.inference.mcmc.slice import elliptical_slice_sampler, slice_sampler
from uncertis.stats.inference.mcmc.smc import SMCResult, sequential_monte_carlo
from uncertis.stats.inference.mcmc.transitional import (
    EvidenceDecomposition,
    HierarchicalCalibrationResult,
    ModelAveragedPredictive,
    ModelSelection,
    TMCMCResult,
    decompose_log_evidence,
    hierarchical_calibration,
    model_averaged_predictive,
    model_class_selection,
    transitional_mcmc,
)
from uncertis.stats.inference.multivariate.clustering import (
    KMeansResult,
    kmeans,
    silhouette_samples,
    silhouette_score,
)
from uncertis.stats.inference.multivariate.components import (
    FactorAnalysisResult,
    PrincipalComponents,
    VarimaxResult,
    factor_analysis,
    principal_components,
    varimax,
)
from uncertis.stats.inference.multivariate.discriminant import (
    LinearDiscriminant,
    QuadraticDiscriminant,
    fit_linear_discriminant,
    fit_quadratic_discriminant,
)
from uncertis.stats.inference.multivariate.em import (
    CensoredNormalFit,
    EMMonotonicityWarning,
    EMResult,
    censored_normal_log_likelihood,
    expectation_maximization,
    fit_censored_normal,
)
from uncertis.stats.inference.multivariate.missing import (
    IncompleteNormalFit,
    LittleMCARResult,
    MissingPattern,
    MultipleImputation,
    NormalInverseWishartPrior,
    PooledEstimate,
    complete_cases,
    fit_incomplete_multivariate_normal,
    impute_multivariate_normal,
    incomplete_normal_log_likelihood,
    little_mcar_test,
    mean_impute,
    missing_pattern,
    pool_estimates,
    sample_inverse_wishart,
)
from uncertis.stats.inference.multivariate.mixtures import (
    GaussianMixture,
    GaussianMixtureFit,
    MixtureSelection,
    fit_gaussian_mixture,
    kmeans_plus_plus,
    select_gaussian_mixture,
)
from uncertis.stats.inference.regression._ml_tools import MarginalEffects
from uncertis.stats.inference.regression.categorical import (
    BrantTest,
    MultinomialLogitResult,
    OrdinalRegressionResult,
    brant_test,
    fit_multinomial_logit,
    fit_ordinal_logistic,
)
from uncertis.stats.inference.regression.count import (
    CountRegressionResult,
    OverdispersionTest,
    fit_negative_binomial_regression,
    fit_poisson_regression,
    poisson_overdispersion_test,
)
from uncertis.stats.inference.regression.glm import (
    GLMConvergenceWarning,
    GLMFamily,
    GLMResult,
    SeparationError,
    SeparationWarning,
    fit_glm,
    glm_family,
)
from uncertis.stats.inference.regression.least_squares import (
    LinearRegressionResult,
    fit_simple_linear_regression,
)
from uncertis.stats.inference.regression.linear_models import (
    ColumnEncoding,
    DesignMatrix,
    LinearModelResult,
    LinearPrediction,
    RankDeficientDesignError,
    design_matrix,
    fit_linear_model,
    variance_inflation_factors,
)
from uncertis.stats.inference.regression.marginal_means import (
    MarginalContrast,
    MarginalMean,
    MarginalMeans,
    marginal_means,
)
from uncertis.stats.inference.regression.mixed_models import (
    ContrastTest,
    GeneralizedLinearMixedModelResult,
    KenwardRogerTest,
    LinearMixedModelResult,
    MixedModelConvergenceWarning,
    MixedModelLikelihoodRatioTest,
    RandomEffectEstimates,
    RandomEffectTerm,
    VarianceComponent,
    fit_generalized_linear_mixed_model,
    fit_linear_mixed_model,
    glmm_deviance,
    kenward_roger_covariance,
    kenward_roger_test,
    mixed_model_likelihood_ratio_test,
    random_effect,
)
from uncertis.stats.inference.regression.model_comparison import (
    AnovaRow,
    AnovaTable,
    BreuschPaganTest,
    NestedFTest,
    breusch_pagan_test,
    durbin_watson,
    factorial_design,
    linear_model_anova,
    nested_f_test,
)
from uncertis.stats.inference.regression.quantile import (
    QuantileRegressionResult,
    check_loss,
    fit_quantile_regression,
)
from uncertis.stats.inference.regression.regularization import (
    CrossValidationResult,
    ElasticNetResult,
    RidgeResult,
    cross_validate_elastic_net,
    elastic_net_path,
    fit_elastic_net,
    fit_ridge,
    kfold_assignment,
)
from uncertis.stats.inference.regression.robust import (
    BISQUARE_TUNING,
    HUBER_TUNING,
    RobustLocationResult,
    RobustRegressionResult,
    TheilSenResult,
    fit_robust_linear_model,
    psi_function,
    robust_location,
    theil_sen_slope,
)
from uncertis.stats.inference.regression.zero_count import (
    VuongTest,
    ZeroCountResult,
    fit_hurdle,
    fit_zero_inflated,
    vuong_test,
)
from uncertis.stats.inference.smoothing.additive_models import (
    AdditiveModelFit,
    AdditiveTerm,
    PartialDependence,
    backfit_additive_model,
    fit_additive_model,
    partial_dependence,
)
from uncertis.stats.inference.smoothing.smoothing import (
    IsotonicBlock,
    IsotonicFit,
    KernelRegressionFit,
    LoessFit,
    isotonic_regression,
    kernel_regression,
    loess,
)
from uncertis.stats.inference.smoothing.splines import (
    PSplineFit,
    SmoothBand,
    SmoothingSplineFit,
    bspline_basis,
    bspline_design_matrix,
    difference_penalty,
    fit_pspline,
    fit_smoothing_spline,
    uniform_knots,
)
from uncertis.stats.inference.testing.anderson_darling import (
    anderson_darling_asymptotic_cdf,
    anderson_darling_cdf,
)
from uncertis.stats.inference.testing.anytime_valid import (
    BettingTestResult,
    ConfidenceSequence,
    EBenjaminiHochbergResult,
    SplitLikelihoodRatioResult,
    betting_confidence_sequence,
    betting_mean_test,
    calibrate_p_value,
    e_benjamini_hochberg,
    e_to_p_value,
    merge_e_values,
    paired_betting_test,
    split_likelihood_ratio_test,
)
from uncertis.stats.inference.testing.confidence import (
    ConfidenceInterval,
    clopper_pearson_bound,
    clopper_pearson_interval,
    normal_mean_confidence_interval,
    student_t_mean_confidence_interval,
    wilson_score_interval,
    zero_failure_sample_size,
)
from uncertis.stats.inference.testing.contingency import (
    ContingencyResiduals,
    McNemarResult,
    TwoByTwoMeasures,
    contingency_residuals,
    mcnemar_test,
    two_by_two_measures,
)
from uncertis.stats.inference.testing.cramer_von_mises import (
    cramer_von_mises_asymptotic_cdf,
    cramer_von_mises_asymptotic_sf,
    cramer_von_mises_cdf,
    cramer_von_mises_sf,
)
from uncertis.stats.inference.testing.edf import (
    AndersonDarlingResult,
    CramerVonMisesResult,
    KolmogorovSmirnovResult,
    TwoSampleKolmogorovSmirnovResult,
    anderson_darling_test,
    cramer_von_mises_test,
    kolmogorov_smirnov_test,
    kolmogorov_smirnov_two_sample_test,
)
from uncertis.stats.inference.testing.fisher_exact import (
    FisherExactRxCResult,
    fisher_exact_rxc_test,
)
from uncertis.stats.inference.testing.ksample import (
    ClassicalTestResult,
    PairwiseComparison,
    PairwiseComparisonResult,
    bartlett_test,
    brown_forsythe_test,
    cochran_q_test,
    dunn_test,
    fligner_killeen_test,
    friedman_test,
    kruskal_wallis_test,
    levene_test,
    shapiro_wilk_coefficients,
    shapiro_wilk_test,
    sign_test,
    tukey_hsd_test,
    welch_anova,
)
from uncertis.stats.inference.testing.multiple_testing import (
    MultipleTestingResult,
    adjust_p_values,
)
from uncertis.stats.inference.testing.normality import (
    EDFNormalityTest,
    NormalityTests,
    cramer_von_mises_statistic,
    lilliefors_p_value,
    normality_tests,
)
from uncertis.stats.inference.testing.parametric import (
    AnovaResult,
    BinomialTestResult,
    ChiSquareTestResult,
    EquivalenceTestResult,
    FisherExactResult,
    InputRoundingWarning,
    SmallExpectedCountWarning,
    TTestResult,
    binomial_test,
    chi_square_goodness_of_fit,
    chi_square_independence_test,
    fisher_exact_test,
    one_sample_t_test,
    one_way_anova,
    paired_t_test,
    tost_equivalence_test,
    two_sample_t_test,
    welch_satterthwaite_df,
)
from uncertis.stats.inference.testing.power import (
    SampleSizeResult,
    cohens_d,
    hedges_correction,
    hedges_g,
    pooled_standard_deviation,
    required_sample_size,
    t_test_power,
    z_test_power,
)
from uncertis.stats.inference.testing.prediction_powered import (
    PredictionPoweredMean,
    prediction_powered_mean,
    prediction_powered_variance,
    prediction_powered_weight,
)
from uncertis.stats.inference.testing.rank_tests import (
    RankTestResult,
    mann_whitney_u_distribution,
    mann_whitney_u_test,
    signed_rank_distribution,
    wilcoxon_signed_rank_test,
)
from uncertis.stats.inference.testing.resampling import (
    BootstrapInterval,
    BootstrapResult,
    JackknifeResult,
    PermutationTestResult,
    bootstrap,
    bootstrap_confidence_interval,
    jackknife,
    permutation_test,
)
from uncertis.stats.inference.testing.sampling_distributions import (
    chi_square_sf,
    f_sf,
    noncentral_t_cdf,
    standard_normal_cdf,
    standard_normal_sf,
    student_t_sf,
    student_t_two_sided_p,
)
from uncertis.stats.inference.testing.studentized_range import (
    studentized_range_cdf,
    studentized_range_quantile,
    studentized_range_sf,
)

__all__ = [
    "transitional_mcmc",
    "TMCMCResult",
    "decompose_log_evidence",
    "EvidenceDecomposition",
    "model_class_selection",
    "ModelSelection",
    "model_averaged_predictive",
    "ModelAveragedPredictive",
    "hierarchical_calibration",
    "HierarchicalCalibrationResult",
    "DelayedAcceptanceResult",
    "delayed_acceptance_metropolis",
    "GeneralizedParetoFit",
    "ImportanceEstimate",
    "PSISLOOResult",
    "PSISResult",
    "fit_generalized_pareto",
    "pareto_k_threshold",
    "pareto_smooth",
    "psis_expectation",
    "psis_loo",
    "psis_tail_size",
    "NestedRhat",
    "nested_rhat",
    "SVGDResult",
    "median_bandwidth",
    "stein_variational_gradient_descent",
    "svgd_direction",
    "elliptical_slice_sampler",
    "slice_sampler",
    "EnsembleResult",
    "LocalKernel",
    "ParallelTemperingResult",
    "parallel_tempering",
    "stretch_move_sampler",
    "mala_log_acceptance_ratio",
    "metropolis_adjusted_langevin",
    "MarginalContrast",
    "MarginalMean",
    "MarginalMeans",
    "marginal_means",
    "AnovaRow",
    "AnovaTable",
    "BreuschPaganTest",
    "NestedFTest",
    "breusch_pagan_test",
    "durbin_watson",
    "factorial_design",
    "linear_model_anova",
    "nested_f_test",
    "MarginalEffects",
    "BrantTest",
    "MultinomialLogitResult",
    "OrdinalRegressionResult",
    "brant_test",
    "fit_multinomial_logit",
    "fit_ordinal_logistic",
    "CountRegressionResult",
    "OverdispersionTest",
    "fit_negative_binomial_regression",
    "fit_poisson_regression",
    "poisson_overdispersion_test",
    "VuongTest",
    "ZeroCountResult",
    "fit_hurdle",
    "fit_zero_inflated",
    "vuong_test",
    "CountFit",
    "CountGoodnessOfFit",
    "count_goodness_of_fit",
    "fit_negative_binomial_counts",
    "fit_poisson_counts",
    "poisson_mean_interval",
    "AmortizedGaussianPosterior",
    "fit_amortized_gaussian_posterior",
    "EDFNormalityTest",
    "NormalityTests",
    "cramer_von_mises_statistic",
    "lilliefors_p_value",
    "normality_tests",
    "AndersonDarlingResult",
    "AnovaResult",
    "BETA_FAMILY",
    "BinomialTestResult",
    "BootstrapGoodnessOfFit",
    "BootstrapInterval",
    "BootstrapResult",
    "CandidateAssessment",
    "ChiSquareTestResult",
    "ColumnEncoding",
    "ConfidenceInterval",
    "CrossValidationResult",
    "DesignMatrix",
    "DistributionFamily",
    "EXPONENTIAL_FAMILY",
    "ElasticNetResult",
    "EquivalenceTestResult",
    "FisherExactResult",
    "FisherExactRxCResult",
    "FitResult",
    "FittableDistribution",
    "GAMMA_FAMILY",
    "GEV_FAMILY",
    "GLMConvergenceWarning",
    "GLMFamily",
    "GLMResult",
    "GUMBEL_FAMILY",
    "GaussianLinearPosterior",
    "GradientFunction",
    "HamiltonianChainStatistics",
    "HamiltonianResult",
    "JackknifeResult",
    "KolmogorovSmirnovResult",
    "LOGISTIC_FAMILY",
    "LOGNORMAL_FAMILY",
    "LaplaceApproximation",
    "LinearModelResult",
    "LinearPrediction",
    "LinearRegressionResult",
    "LogDensity",
    "MCMCResult",
    "MarkovChain",
    "ModelSelectionResult",
    "ModelSelectionWarning",
    "MultipleTestingResult",
    "NORMAL_FAMILY",
    "NormalInverseGamma",
    "ParameterSummary",
    "PermutationTestResult",
    "PosteriorPredictive",
    "PosteriorPredictiveCheck",
    "RankDeficientDesignError",
    "RankTestResult",
    "RidgeResult",
    "STANDARD_FAMILIES",
    "STUDENT_T_FAMILY",
    "SampleSizeResult",
    "SeparationError",
    "SeparationWarning",
    "InputRoundingWarning",
    "SmallExpectedCountWarning",
    "StudentTPredictive",
    "TTestResult",
    "TwoSampleKolmogorovSmirnovResult",
    "UNIFORM_FAMILY",
    "VariationalResult",
    "WEIBULL_FAMILY",
    "adaptation_windows",
    "adaptive_metropolis",
    "adjust_p_values",
    "advi",
    "akaike_weights",
    "anderson_darling_test",
    "anderson_darling_asymptotic_cdf",
    "anderson_darling_cdf",
    "CramerVonMisesResult",
    "cramer_von_mises_test",
    "cramer_von_mises_asymptotic_cdf",
    "cramer_von_mises_asymptotic_sf",
    "cramer_von_mises_cdf",
    "cramer_von_mises_sf",
    "binomial_test",
    "bootstrap",
    "bootstrap_confidence_interval",
    "bootstrap_goodness_of_fit",
    "chi_square_goodness_of_fit",
    "chi_square_independence_test",
    "contingency_residuals",
    "ContingencyResiduals",
    "mcnemar_test",
    "McNemarResult",
    "two_by_two_measures",
    "TwoByTwoMeasures",
    "chi_square_sf",
    "clopper_pearson_bound",
    "clopper_pearson_interval",
    "cohens_d",
    "condition_linear_gaussian",
    "condition_linear_normal_inverse_gamma",
    "cross_validate_elastic_net",
    "design_matrix",
    "effective_sample_size",
    "elastic_net_path",
    "f_sf",
    "family_by_name",
    "fisher_exact_rxc_test",
    "fisher_exact_test",
    "fit_distribution",
    "fit_elastic_net",
    "fit_gamma_mle",
    "fit_glm",
    "fit_linear_model",
    "fit_lognormal_mle",
    "fit_multivariate_normal_mle",
    "fit_normal_mle",
    "fit_ridge",
    "fit_simple_linear_regression",
    "fit_weibull_mle",
    "gaussian_log_likelihood",
    "hamiltonian_energy",
    "hamiltonian_monte_carlo",
    "glm_family",
    "hedges_correction",
    "hedges_g",
    "information_criteria",
    "jackknife",
    "kfold_assignment",
    "kolmogorov_smirnov_test",
    "kolmogorov_smirnov_two_sample_test",
    "laplace_approximation",
    "leapfrog",
    "mann_whitney_u_distribution",
    "mann_whitney_u_test",
    "monte_carlo_standard_error",
    "no_u_turn_sampler",
    "noncentral_t_cdf",
    "normal_mean_confidence_interval",
    "one_sample_t_test",
    "one_way_anova",
    "paired_t_test",
    "permutation_test",
    "pooled_standard_deviation",
    "posterior_predictive",
    "posterior_predictive_check",
    "pp_points",
    "qq_points",
    "random_walk_metropolis",
    "rank_normalized_rhat",
    "required_sample_size",
    "select_distribution",
    "signed_rank_distribution",
    "split_rhat",
    "standard_normal_cdf",
    "standard_normal_sf",
    "student_t_cdf",
    "student_t_mean_confidence_interval",
    "student_t_quantile",
    "student_t_sf",
    "student_t_two_sided_p",
    "summarize_draws",
    "t_test_power",
    "tost_equivalence_test",
    "two_sample_t_test",
    "variance_inflation_factors",
    "welch_satterthwaite_df",
    "wilcoxon_signed_rank_test",
    "wilson_score_interval",
    "z_test_power",
    "zero_failure_sample_size",
    "CensoredNormalFit",
    "EMMonotonicityWarning",
    "EMResult",
    "censored_normal_log_likelihood",
    "expectation_maximization",
    "fit_censored_normal",
    "BetaBinomialEmpiricalBayes",
    "HierarchicalNormalPosterior",
    "HierarchicalNormalSamples",
    "beta_binomial_log_likelihood",
    "fit_beta_binomial",
    "half_cauchy_log_prior",
    "hierarchical_normal_posterior",
    "non_centered_log_density",
    "sample_hierarchical_normal",
    "shrinkage_factors",
    "GaussianMixture",
    "GaussianMixtureFit",
    "MixtureSelection",
    "fit_gaussian_mixture",
    "kmeans_plus_plus",
    "select_gaussian_mixture",
    "PosteriorPredictivePValues",
    "PredictiveStatisticCheck",
    "pit_uniformity",
    "pit_values",
    "posterior_predictive_pvalues",
    "IncompleteNormalFit",
    "LittleMCARResult",
    "MissingPattern",
    "MultipleImputation",
    "NormalInverseWishartPrior",
    "PooledEstimate",
    "complete_cases",
    "fit_incomplete_multivariate_normal",
    "impute_multivariate_normal",
    "incomplete_normal_log_likelihood",
    "little_mcar_test",
    "mean_impute",
    "missing_pattern",
    "pool_estimates",
    "sample_inverse_wishart",
    "ConsistencyRow",
    "EstimatorEvaluation",
    "EstimatorRisk",
    "MLEEfficiency",
    "RaoBlackwellComparison",
    "SufficiencyCheck",
    "check_sufficiency",
    "consistency_profile",
    "cramer_rao_bound",
    "evaluate_estimator",
    "minimum_mse_variance_divisor",
    "mle_efficiency",
    "normal_variance_estimator_risk",
    "poisson_zero_indicator",
    "poisson_zero_probability_risks",
    "poisson_zero_rao_blackwell",
    "uniform_maximum_risks",
    "ConvergenceWarning",
    "SBCResult",
    "bulk_effective_sample_size",
    "convergence_warnings",
    "hamiltonian_warnings",
    "mcse_quantile",
    "quantile_effective_sample_size",
    "rank_statistic",
    "simulation_based_calibration",
    "tail_effective_sample_size",
    "AdditiveModelFit",
    "AdditiveTerm",
    "PartialDependence",
    "backfit_additive_model",
    "fit_additive_model",
    "partial_dependence",
    "KMeansResult",
    "kmeans",
    "silhouette_samples",
    "silhouette_score",
    "LinearDiscriminant",
    "QuadraticDiscriminant",
    "fit_linear_discriminant",
    "fit_quadratic_discriminant",
    "FactorAnalysisResult",
    "PrincipalComponents",
    "VarimaxResult",
    "factor_analysis",
    "principal_components",
    "varimax",
    "IsotonicBlock",
    "IsotonicFit",
    "KernelRegressionFit",
    "LoessFit",
    "isotonic_regression",
    "kernel_regression",
    "loess",
    "PSplineFit",
    "SmoothBand",
    "SmoothingSplineFit",
    "bspline_basis",
    "bspline_design_matrix",
    "difference_penalty",
    "fit_pspline",
    "fit_smoothing_spline",
    "uniform_knots",
    "ContrastTest",
    "GeneralizedLinearMixedModelResult",
    "KenwardRogerTest",
    "LinearMixedModelResult",
    "MixedModelConvergenceWarning",
    "MixedModelLikelihoodRatioTest",
    "RandomEffectEstimates",
    "RandomEffectTerm",
    "VarianceComponent",
    "fit_generalized_linear_mixed_model",
    "fit_linear_mixed_model",
    "glmm_deviance",
    "kenward_roger_covariance",
    "kenward_roger_test",
    "mixed_model_likelihood_ratio_test",
    "random_effect",
    "ClassicalTestResult",
    "PairwiseComparison",
    "PairwiseComparisonResult",
    "bartlett_test",
    "brown_forsythe_test",
    "cochran_q_test",
    "dunn_test",
    "fligner_killeen_test",
    "friedman_test",
    "kruskal_wallis_test",
    "levene_test",
    "shapiro_wilk_coefficients",
    "shapiro_wilk_test",
    "sign_test",
    "tukey_hsd_test",
    "welch_anova",
    "QuantileRegressionResult",
    "check_loss",
    "fit_quantile_regression",
    "BISQUARE_TUNING",
    "HUBER_TUNING",
    "RobustLocationResult",
    "RobustRegressionResult",
    "TheilSenResult",
    "fit_robust_linear_model",
    "psi_function",
    "robust_location",
    "theil_sen_slope",
    "studentized_range_cdf",
    "studentized_range_quantile",
    "studentized_range_sf",
    "MOMENT_FAMILIES",
    "MomentFitResult",
    "fit_distribution_moments",
    "ParameterUncertaintyBand",
    "parameter_uncertainty_band",
    "preconditioned_crank_nicolson",
    "SMCResult",
    "sequential_monte_carlo",
    "ABCResult",
    "abc_rejection",
    "abc_smc",
    "euclidean_distance",
    "BettingTestResult",
    "ConfidenceSequence",
    "EBenjaminiHochbergResult",
    "SplitLikelihoodRatioResult",
    "betting_confidence_sequence",
    "betting_mean_test",
    "calibrate_p_value",
    "e_benjamini_hochberg",
    "e_to_p_value",
    "merge_e_values",
    "paired_betting_test",
    "split_likelihood_ratio_test",
    "PredictionPoweredMean",
    "prediction_powered_mean",
    "prediction_powered_variance",
    "prediction_powered_weight",
    "CalibrationScore",
    "CookeResult",
    "CutoffCandidate",
    "DecisionMakerScore",
    "ElicitedFitComparison",
    "ExpertAssessment",
    "InformationScore",
    "LogarithmicPool",
    "QuantileFit",
    "ThreePointFit",
    "VincentizedLaw",
    "compare_elicited_fits",
    "cooke_bin_probabilities",
    "cooke_calibration",
    "cooke_classical_model",
    "cooke_decision_maker_law",
    "cooke_information",
    "cooke_intrinsic_ranges",
    "cooke_weights",
    "fit_from_quantiles",
    "linear_opinion_pool",
    "logarithmic_opinion_pool",
    "pert_from_quantiles",
    "pert_from_three_points",
    "quantile_average",
    "triangular_from_quantiles",
    "triangular_from_three_points",
]
