"""Verification and uncertainty-quantification foundations.

The package holds the UQ vocabulary (QoIs, uncertainty sources, forward-model
contract, simulator-run failure policy, evaluation cache, budget errors),
solution verification (error budgets, observed order, Richardson extrapolation,
Grid Convergence Index, least-squares order, and the
:class:`SolutionVerification` numerical-uncertainty statement), simulations
recorded as computational experiments, and the auditable
:class:`UQWorkflowRecord` of a complete study.

Main entry points:
    ``UncertaintyBudget``: table of ``BudgetEntry`` contributions with the law
        of propagation (correlation included), Welch-Satterthwaite degrees of
        freedom, expanded uncertainty, and named combination rules
        (``root_sum_square``, ``worst_case_sum``, ``mixed_rule``) whose
        ``CombinedUncertainty`` records say standard uncertainty or bound.
    ``budget_from_model``: sensitivity coefficients by numerical
        differentiation, with a second-order linearisation check.
    ``monte_carlo_budget``: JCGM 101 propagation of distributions with
        symmetric and shortest coverage intervals;
        ``compare_with_law_of_propagation`` validates the GUM framework
        against it.
    ``adaptive_monte_carlo_budget``: the adaptive procedure of JCGM 101
        clause 7.9.4 (batches of trials until the estimate, ``u(y)`` and the
        interval endpoints have stabilised to a numerical tolerance); its
        record says whether it stabilised, and
        ``adaptive_monte_carlo_budget_procedure`` is the batch-contract form
        for simulators evaluated elsewhere.
    ``QuantityOfInterest``: named, unit-carrying output that a decision
        depends on.
    ``verify_solution``: grid-refinement study to a ``SolutionVerification``
        statement ``phi_1 +/- U``.
    ``grid_convergence_index``: three-grid GCI of Celik et al. with
        non-uniform refinement ratios.
    ``least_squares_convergence``: observed order from four or more grids.
    ``observed_order_of_accuracy``: order from three uniformly refined
        solutions.
    ``refinement_study``: run a computational experiment over one varying
        numerical setting.
    ``EvaluationCache``: reuse of identical forward-model runs.
    ``UQWorkflowRecord``: auditable step-by-step record of a study.

Assumptions:
    Solution verification assumes a single leading error term, grids in the
    asymptotic range, and negligible iterative and round-off error relative to
    discretization error. ``NumericalErrorBudget`` entries are absolute bounds
    combined by the triangle inequality, not standard deviations. A
    verification statement applies to the QoI and settings of its own
    refinement study.

Common pitfalls:
    - ``observed_order_of_accuracy(coarse, medium, fine)`` takes the coarsest
      value first; reversing the order silently returns the negative order
      (``-2.0`` instead of ``2.0`` for ``1 + h^2`` on ``h = 1, 1/2, 1/4``).
      It uses absolute differences and does not classify the sequence, so an
      oscillatory sequence still returns a number. ``grid_convergence_index``
      and ``verify_solution`` sort the grids by spacing and classify
      convergence.
    - ``verify_solution`` defaults to ``theoretical_order=2.0``; for a
      first-order scheme pass the true order, because the asymptotic-range
      check compares against it. Its cautions are stored in the statement's
      ``warnings`` tuple, not emitted as Python warnings.
    - The three-grid GCI uses ``DEFAULT_SAFETY_FACTOR = 1.25``; an
      oscillatory three-grid sequence gets the bound
      ``UNRELIABLE_SAFETY_FACTOR * (phi_max - phi_min) / 2`` (factor 3.0) and
      no observed order.
    - ``U`` is an expanded uncertainty. ``standard_uncertainty()`` converts
      it as a uniform error (``U / sqrt(3)``) by default; ``"normal95"``
      gives ``U / 1.96``. State which one enters an uncertainty budget.

Guide: docs/foundations/vv-uq-foundations.md

References:
    [REF-ROACHE-1998, Chapters 4-5], [REF-CELIK-ETAL-2008], [REF-ROY-2005],
    [REF-ECA-HOEKSTRA-2014], [REF-OBERKAMPF-ROY-2010],
    [REF-SMITH-UQ-2024, Chapter 1].

"""

from .budget import (
    AdaptiveMonteCarloResult,
    BudgetEntry,
    CombinedUncertainty,
    Contribution,
    ExpandedUncertainty,
    GumValidation,
    LinearizationCheck,
    ModelBudget,
    MonteCarloResult,
    QuantityKind,
    UncertaintyBudget,
    adaptive_monte_carlo_budget,
    adaptive_monte_carlo_budget_procedure,
    adaptive_stopping_rule,
    average_standard_deviation,
    budget_from_model,
    compare_with_law_of_propagation,
    monte_carlo_budget,
    numerical_tolerance,
    sample_coverage_intervals,
)
from .evaluation import (
    FAILURE_POLICIES,
    EvaluationBudgetExceeded,
    EvaluationCache,
    FailedEvaluation,
    FailureLog,
    FailurePolicy,
    FrozenMapping,
    ModelEvaluationError,
    json_safe,
)
from .experiment import (
    ComputationalExperiment,
    RefinementStudy,
    refinement_study,
    run_computational_experiment,
)
from .gum import (
    GaussianQuadraticMoments,
    GumPropagation,
    ImplicitPropagation,
    LinearizationRow,
    LinearizationTable,
    MatrixDefiniteness,
    TypeAEvaluation,
    VectorTypeAEvaluation,
    WelchSatterthwaite,
    chi_square_radius,
    complex_product,
    complex_quotient,
    flag_repeated_inputs,
    gaussian_quadratic_moments,
    implicit_propagation,
    joint_box_coverage,
    joint_box_halfwidth,
    linearization_table,
    matrix_definiteness,
    polar_to_rectangular,
    propagate_gum,
    type_a_evaluation,
    type_a_vector_evaluation,
    type_b_standard_uncertainty,
    welch_satterthwaite,
    welch_satterthwaite_correlated,
)
from .gum_bayes import (
    BayesianTypeA,
    MeanPosterior,
    NormalInverseGamma,
    TypeAComparisonRow,
    bayesian_standard_uncertainty,
    bayesian_type_a,
    credible_interval,
    mean_posterior,
    normal_inverse_gamma_prior,
    normal_inverse_gamma_update,
    reference_prior,
    type_a_comparison_table,
)
from .gum_bayes_nonlinear import (
    CoverageStudy,
    OutputPosterior,
    PiecewiseLinearCdf,
    SampledOutput,
    coverage_study,
    propagate_quadrature,
    propagate_sampling,
    shortest_interval,
)
from .gum_bayes_output import (
    DrawSummary,
    IndependentTCombination,
    JointNormalInverseGamma,
    common_variance_inputs,
    linear_output_independent,
    linear_output_posterior,
    sample_common_variance_output,
    sample_independent_output,
    summarize_draws,
)
from .gum_bayes_scale_priors import (
    ScaleMixturePosterior,
    ScalePrior,
    gauss_legendre_rule,
    half_cauchy_prior,
    half_normal_prior,
    log_uniform_prior,
    power_prior_posterior,
    scale_prior_posterior,
    uniform_prior,
)
from .gum_curve_functionals import (
    CurveFunctionalCoverage,
    IntegratedQuantity,
    PeakEstimate,
    PeakMonteCarlo,
    functional_cross_covariance,
    functional_sample_covariance,
    integral_coverage_study,
    integral_of_curve,
    peak_coverage_study,
    peak_functional_covariance,
    peak_monte_carlo,
    peak_of_curve,
    simpson_weights,
    trapezoid_weights,
)
from .gum_functional import (
    CurveBand,
    CurveBandCoverage,
    FunctionalComparison,
    FunctionalPropagation,
    band_coverage,
    compare_functional,
    gaussian_band,
    propagate_functional_gum,
    propagate_functional_mc,
    simultaneous_band,
)
from .gum_monte_carlo import (
    ArcsineLaw,
    CurvilinearTrapezoid,
    DensityRegion,
    GaussianSummaryCheck,
    IntervalComparison,
    JointCoverageFactors,
    OutputSummary,
    SampleSummary,
    SignedRankInterval,
    batch_standard_deviations,
    bivariate_normal_box_factor,
    bivariate_normal_box_probability,
    bonferroni_box_factor,
    compare_intervals,
    draw_independent,
    draw_multivariate_normal,
    draw_multivariate_t,
    gaussian_summary_check,
    highest_density_region,
    joint_coverage_factors,
    moments_exist,
    monte_carlo_vector,
    propagate_samples,
    rice_moments,
    scaled_student_t,
    signed_rank_interval,
    smallest_degrees_of_freedom,
    uniform_sum_cdf,
    uniform_sum_quantile,
)
from .interval_pbox import (
    CdfBounds,
    Interval,
    IntervalEnclosure,
    LinearCurveMoments,
    MomentComparison,
    PBox,
    check_against_moments,
    frechet_cdf_bounds,
    interval_abs,
    interval_cos,
    interval_exp,
    interval_log,
    interval_sin,
    interval_sqrt,
    law_moments,
    linear_curve_moments,
    monotone_range,
    monotonicity_violations,
    natural_extension,
    pbox_condense,
    pbox_envelope,
    pbox_from_interval,
    pbox_from_law,
    pbox_from_quantile_bounds,
    pbox_negate,
    pbox_product,
    pbox_sum,
    propagate_functional_laws,
    rectangular_law,
    refine_range,
    student_t_law,
    triangular_law,
)
from .measurement_sources import (
    EvaluationType,
    MeasurementSource,
    SourceGraph,
    SourceLaw,
    SourceObservation,
    SourceScope,
)
from .pbox_operations import (
    dependency_bounds,
    minmax_cdf_bounds,
    pbox_maximum,
    pbox_minimum,
    pbox_monotone,
    pbox_quotient,
    product_dependency_bounds,
    quotient_dependency_bounds,
)
from .source_covariance import SourceGraphCovariance, source_graph_covariance
from .source_likelihood import SourceLikelihood
from .source_records import SourceGraphRecord
from .taxonomy import (
    ForwardModel,
    QuantityOfInterest,
    UncertaintyNature,
    UncertaintySource,
    UncertaintySourceKind,
    evaluate_model,
    select_outputs,
)
from .transformation_registry import (
    Transformation,
    TransformationRegistry,
    default_transformations,
)
from .verification import (
    DEFAULT_SAFETY_FACTOR,
    UNRELIABLE_SAFETY_FACTOR,
    ConvergenceType,
    GridConvergenceResult,
    LeastSquaresConvergence,
    NumericalErrorBudget,
    NumericalErrorDistribution,
    SolutionVerification,
    classify_convergence,
    grid_convergence_index,
    least_squares_convergence,
    observed_order_of_accuracy,
    representative_spacing,
    richardson_extrapolation,
    verify_solution,
)
from .workflow_record import (
    WORKFLOW_GUIDE,
    ProblemDirection,
    StageLike,
    StepGuide,
    StepStatus,
    UQWorkflowRecord,
    WorkflowEntry,
    WorkflowStep,
)

__all__ = [
    "DEFAULT_SAFETY_FACTOR",
    "FAILURE_POLICIES",
    "UNRELIABLE_SAFETY_FACTOR",
    "WORKFLOW_GUIDE",
    "AdaptiveMonteCarloResult",
    "ArcsineLaw",
    "BudgetEntry",
    "CombinedUncertainty",
    "ComputationalExperiment",
    "Contribution",
    "ConvergenceType",
    "CurvilinearTrapezoid",
    "DensityRegion",
    "EvaluationBudgetExceeded",
    "EvaluationCache",
    "ExpandedUncertainty",
    "FailedEvaluation",
    "FailureLog",
    "FailurePolicy",
    "ForwardModel",
    "FrozenMapping",
    "GaussianSummaryCheck",
    "GridConvergenceResult",
    "GumValidation",
    "IntervalComparison",
    "JointCoverageFactors",
    "LeastSquaresConvergence",
    "LinearizationCheck",
    "LinearizationRow",
    "LinearizationTable",
    "MatrixDefiniteness",
    "ModelBudget",
    "ModelEvaluationError",
    "MonteCarloResult",
    "NumericalErrorBudget",
    "NumericalErrorDistribution",
    "OutputSummary",
    "ProblemDirection",
    "QuantityKind",
    "QuantityOfInterest",
    "RefinementStudy",
    "SampleSummary",
    "SignedRankInterval",
    "SolutionVerification",
    "StageLike",
    "StepGuide",
    "StepStatus",
    "UQWorkflowRecord",
    "UncertaintyBudget",
    "UncertaintyNature",
    "UncertaintySource",
    "UncertaintySourceKind",
    "VectorTypeAEvaluation",
    "WorkflowEntry",
    "WorkflowStep",
    "adaptive_monte_carlo_budget",
    "adaptive_monte_carlo_budget_procedure",
    "adaptive_stopping_rule",
    "average_standard_deviation",
    "batch_standard_deviations",
    "bivariate_normal_box_factor",
    "bivariate_normal_box_probability",
    "bonferroni_box_factor",
    "budget_from_model",
    "classify_convergence",
    "compare_intervals",
    "compare_with_law_of_propagation",
    "complex_product",
    "complex_quotient",
    "dependency_bounds",
    "draw_independent",
    "draw_multivariate_normal",
    "draw_multivariate_t",
    "evaluate_model",
    "flag_repeated_inputs",
    "gaussian_summary_check",
    "grid_convergence_index",
    "highest_density_region",
    "joint_coverage_factors",
    "json_safe",
    "least_squares_convergence",
    "linearization_table",
    "matrix_definiteness",
    "minmax_cdf_bounds",
    "moments_exist",
    "monte_carlo_budget",
    "monte_carlo_vector",
    "numerical_tolerance",
    "observed_order_of_accuracy",
    "pbox_maximum",
    "pbox_minimum",
    "pbox_monotone",
    "pbox_quotient",
    "polar_to_rectangular",
    "product_dependency_bounds",
    "propagate_samples",
    "quotient_dependency_bounds",
    "refinement_study",
    "representative_spacing",
    "rice_moments",
    "richardson_extrapolation",
    "run_computational_experiment",
    "sample_coverage_intervals",
    "scaled_student_t",
    "signed_rank_interval",
    "select_outputs",
    "smallest_degrees_of_freedom",
    "source_graph_covariance",
    "type_a_vector_evaluation",
    "uniform_sum_cdf",
    "uniform_sum_quantile",
    "verify_solution",
    "EvaluationType",
    "MeasurementSource",
    "SourceGraph",
    "SourceGraphCovariance",
    "SourceGraphRecord",
    "SourceLikelihood",
    "SourceLaw",
    "SourceObservation",
    "SourceScope",
    "Transformation",
    "TransformationRegistry",
    "default_transformations",
    "GaussianQuadraticMoments",
    "GumPropagation",
    "ImplicitPropagation",
    "TypeAEvaluation",
    "WelchSatterthwaite",
    "chi_square_radius",
    "gaussian_quadratic_moments",
    "implicit_propagation",
    "joint_box_coverage",
    "joint_box_halfwidth",
    "propagate_gum",
    "type_a_evaluation",
    "type_b_standard_uncertainty",
    "welch_satterthwaite",
    "welch_satterthwaite_correlated",
    "BayesianTypeA",
    "MeanPosterior",
    "NormalInverseGamma",
    "TypeAComparisonRow",
    "bayesian_standard_uncertainty",
    "bayesian_type_a",
    "credible_interval",
    "mean_posterior",
    "normal_inverse_gamma_prior",
    "normal_inverse_gamma_update",
    "reference_prior",
    "type_a_comparison_table",
    "DrawSummary",
    "IndependentTCombination",
    "JointNormalInverseGamma",
    "common_variance_inputs",
    "linear_output_independent",
    "linear_output_posterior",
    "sample_common_variance_output",
    "sample_independent_output",
    "summarize_draws",
    "CurveBandCoverage",
    "FunctionalComparison",
    "FunctionalPropagation",
    "CurveBand",
    "CurveFunctionalCoverage",
    "IntegratedQuantity",
    "PeakEstimate",
    "PeakMonteCarlo",
    "functional_cross_covariance",
    "functional_sample_covariance",
    "integral_coverage_study",
    "integral_of_curve",
    "peak_coverage_study",
    "peak_functional_covariance",
    "peak_monte_carlo",
    "peak_of_curve",
    "simpson_weights",
    "trapezoid_weights",
    "band_coverage",
    "compare_functional",
    "gaussian_band",
    "propagate_functional_gum",
    "propagate_functional_mc",
    "simultaneous_band",
    "CdfBounds",
    "Interval",
    "IntervalEnclosure",
    "LinearCurveMoments",
    "MomentComparison",
    "PBox",
    "check_against_moments",
    "frechet_cdf_bounds",
    "interval_abs",
    "interval_cos",
    "interval_exp",
    "interval_log",
    "interval_sin",
    "interval_sqrt",
    "law_moments",
    "linear_curve_moments",
    "monotone_range",
    "monotonicity_violations",
    "natural_extension",
    "pbox_condense",
    "pbox_envelope",
    "pbox_from_interval",
    "pbox_from_law",
    "pbox_from_quantile_bounds",
    "pbox_negate",
    "pbox_product",
    "pbox_sum",
    "propagate_functional_laws",
    "rectangular_law",
    "refine_range",
    "student_t_law",
    "triangular_law",
    "CoverageStudy",
    "OutputPosterior",
    "PiecewiseLinearCdf",
    "SampledOutput",
    "ScaleMixturePosterior",
    "ScalePrior",
    "coverage_study",
    "gauss_legendre_rule",
    "half_cauchy_prior",
    "half_normal_prior",
    "log_uniform_prior",
    "power_prior_posterior",
    "propagate_quadrature",
    "propagate_sampling",
    "scale_prior_posterior",
    "shortest_interval",
    "uniform_prior",
]
