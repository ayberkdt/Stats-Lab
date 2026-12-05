"""Optimal and Bayesian experimental design.

``classical`` covers approximate and exact optimal designs for linear and
locally linearized regression models: information matrices, D/A/E/I
criteria, the multiplicative and Fedorov-Wynn algorithms, the Kiefer-Wolfowitz
equivalence check, efficient rounding, and Fedorov exchange. ``bayesian``
scores experimental conditions of a calibration-style problem by expected
information gain (closed form, Laplace, nested Monte Carlo) and selects them
greedily. ``bayesian_optimization`` optimizes an expensive function over a
box with a Gaussian-process surrogate and an acquisition function (expected
improvement and its stable logarithm, confidence bounds, constrained expected
improvement, knowledge gradient, Thompson sampling).

Main entry points:
    ``d_optimal_design``: approximate D-optimal weights on a finite candidate
        set (multiplicative or Fedorov-Wynn).
    ``equivalence_check``: Kiefer-Wolfowitz certificate and D-efficiency
        bound of a design.
    ``efficient_rounding``: approximate weights to an exact ``n``-run design.
    ``exchange_exact_design``: Fedorov exchange improvement of an exact
        design.
    ``BayesianDesignProblem``: prior, forward model, and known Gaussian noise
        of a calibration-style design problem.
    ``expected_information_gain``: EIG of a set of conditions by the
        linearized, Laplace, or nested Monte Carlo estimator.
    ``greedy_design``: sequential selection of conditions by EIG.
    ``bayesian_optimization``: sequential minimization or maximization over
        a box (initial Latin hypercube, GP refit, acquisition maximized from
        a candidate set with local refinement).
    ``expected_improvement``, ``log_expected_improvement``,
        ``confidence_bound``, ``constrained_expected_improvement``,
        ``knowledge_gradient``, ``thompson_sample``: the acquisition
        functions on their own.
    ``linear_design_criteria``, ``greedy_linear_design`` and
        ``exhaustive_linear_design`` (experimental, 0.28): A-, D-, E- and
        goal-oriented sensor selection for linear Gaussian inverse problems.

Assumptions:
    Classical designs assume a regression model linear in its parameters (or
    linearized at a nominal value), homoscedastic uncorrelated errors, and a
    finite candidate set. Bayesian design needs known Gaussian noise scales;
    the Laplace estimator assumes a nearly Gaussian posterior. Bayesian
    optimization assumes a deterministic (or mildly noisy) objective that a
    stationary GP can represent, and a box-shaped search domain.

Common pitfalls:
    - ``information_matrix`` and the criteria are per run: weights sum to
      one, so the information of ``n`` runs is ``n M``. ``polynomial_basis(2)``
      has three terms ``(1, x, x^2)``.
    - A singular information matrix is not an error: ``design_criterion``
      returns ``-inf`` for D and ``inf`` for A and I (two support points for
      a quadratic, for example).
    - ``d_optimal_design`` returns when ``max_iterations`` (10000) is reached
      instead of raising; check ``converged``. Fedorov-Wynn with the default
      ``tolerance=1e-6`` on a 21-point quadratic grid stops unconverged.
    - Nested Monte Carlo defaults differ: ``nested_monte_carlo_information_gain``
      uses fresh inner samples (``reuse_samples=False``, biased upward),
      while ``expected_information_gain(method="nested")`` reuses the outer
      draws (``reuse_samples=True``, biased downward and never above
      ``log outer``). ``expected_information_gain`` itself defaults to
      ``method="laplace"``.
    - Bayesian optimization minimizes by default (``maximize=False``); the
      acquisition functions take the same flag. Its result is the best
      evaluated point, not a certified optimum, and ``seed=None`` is not
      reproducible. ``knowledge_gradient`` alone defaults to
      ``maximize=True``, the convention of ranking-and-selection.
    - A local design (``LocalLinearization``) is optimal only at its nominal
      parameter value. The EIG reported along a ``greedy_design`` path comes
      from the same common stream that chose the conditions; re-estimate the
      final design on an independent stream, as ``workflow.UQStudy.design``
      does.

``factorial`` (experimental) builds two-level full and fractional factorials
with their alias structure, Plackett-Burman and definitive screening designs,
central composite and Box-Behnken designs, and analyses unreplicated
factorials (coefficients versus effects, Lenth's method).

``split_plot`` (experimental) generates restricted-randomization split-plot
plans and analyses them with the whole-plot and sub-plot error strata (ANOVA
estimators and REML); ``mixtures`` builds simplex-lattice and simplex-centroid
designs with Scheffe models; ``factorial`` also searches for minimum
aberration fractions, augments fractions with foldovers and gives
randomization tests of factorial effects.

``split_plot_kr`` (experimental) analyses unbalanced split-plot layouts with
the REML cell-means model and Kenward-Roger tests of the whole-plot factor,
the split-plot factor and their interaction (equal to the classical analysis
of variance when the layout is balanced), and fits crossover models with
direct, first- and second-order carryover effects in exact arithmetic, with
extra-period and complete designs and pair counts at lag 1 and 2.

``bounded_mixture_crossover`` (experimental) fits Scheffe polynomials on
mixture regions with lower and upper bounds through lower pseudo-components
(equal to the fit in the original components by an exact linear map of the
coefficients, with the extreme vertices checked by a brute-force enumeration),
builds a Graeco-Latin square of order 12 as the direct product of orthogonal
pairs of orders 3 and 4 (order 10 is refused by the direct product and
found by the search of ``orthogonal_mate_search``), and fits
crossover trials with random subject effects by REML, equal to the
fixed-subject least squares when every subject has the same mean of every
coded effect column.

``orthogonal_mate_search`` (experimental) finds an orthogonal mate of a given Latin
square by listing its transversals and an exact-cover search with a node budget
(a result of ``"not_found_within_budget"`` is never read as non-existence), and
returns a Graeco-Latin square of order 10 from a seeded sequence of starting
squares; the search over squares of order 6 is exhaustive for every square it
tries and reports no mate (no proof that none exists, which is Tarry's result,
quoted).

``partially_balanced_blocks`` (experimental) builds group divisible partially
balanced incomplete block designs with two associate classes (transversal and
cyclic constructions verified by counting concurrences), gives their two
efficiency factors, and analyses any incomplete block design by the intra-block
method and by the combined estimator that recovers inter-block information with
the block variance estimated by REML.

``three_class_blocks`` (experimental) adds association schemes with three
classes (the rectangular scheme of an ``m x n`` grid and the cubic scheme of
``s^3`` treatments, with the scheme axioms decided from the association
matrices), the check that blocks are partially balanced on a scheme (a pair
that deviates from the most common concurrence of its class is named), the
three eigenvalues and efficiency factors of the
information matrix and the variance of an elementary contrast of each class in
exact arithmetic, and product constructions from two block designs (or one
design used on three coordinates); the intrablock analysis is the one of
``partially_balanced_blocks``.

``split_plot_optimal`` (experimental) gives the generalized-least-squares
information of a split-plot design with a known whole-plot variance ratio, its
D criterion (equal to the completely randomized one at ratio zero) and a
coordinate exchange over hard-to-change and easy-to-change factors;
``nonregular_aberration`` computes the J-characteristics, the generalized
word-length pattern, the generalized resolution and the minimum aberration
ranking of two-level designs, regular or not, and of their projections.

``mixed_aberration`` (experimental) gives the generalized word-length pattern of
designs whose factors have two or more levels, from orthonormal contrasts and
in exact form, and a search that chooses columns of a Hadamard matrix
(Sylvester or Paley) for minimum aberration by enumeration or a swap search.

``split_plot_criteria`` (experimental) adds the A criterion and the I criterion
(the exact average prediction variance over a box region) of a split-plot
design with a coordinate exchange for A, I or D, and split-split-plot layouts
with three variance strata: the generalized-least-squares information, D
criterion and fit in closed form and the expected mean squares of the balanced
three-way layout.

``split_plot_further_criteria`` (experimental) adds the E criterion (smallest
eigenvalue of the information), the G criterion (largest prediction variance
over a candidate region) and the c criterion (variance of a stated linear
combination) of a split-plot design, and a coordinate exchange for the D
criterion over split-split-plot layouts with whole-plot, sub-plot and run
factors.

``split_plot_exchange_criteria`` (experimental) searches exact split-plot
designs for the E, G and c criteria by a coordinate exchange that compares
criterion values only (random restarts, never worse than the start), and
maximizes the prediction variance over a box or a ball by a multistart
compass search.

``planning`` (experimental) sizes a study before the data: exact ANOVA
power, the precision floor of a shared bias, design effects, TOST power,
Pocock and O'Brien-Fleming boundaries, and approximate sample sizes
reported next to their exact power. ``assurance_criteria`` adds assurance
under posterior-probability, interval-width and decision-loss success
criteria for a normal mean, with a sample-size search.

``measurement_design`` (experimental) scores experiments with the
observation chain: information saturation from a shared offset, Fisher
information with parameter-dependent variance, D- and c-optimal approximate
designs with condition-dependent noise and their equivalence-theorem
certificates, rounding with the efficiency loss stated, and the split of a
budget between calibration and repeated readings.

``covariance_design`` (experimental) gives the Fisher information of a Gaussian
model whose covariance depends on the parameters as a function of ``theta`` (with
the score and the log-likelihood), the model of a ``uq.SourceLikelihood`` with a
fixed covariance, and the D and A ranking of candidate designs.

``fisher_trace`` (experimental) estimates the trace term of the Gaussian Fisher
information, ``tr(R^-1 R_i R^-1 R_j)``, from operators of the covariance and its
derivatives by Rademacher probes and conjugate-gradient solves, with standard
errors and exact solve counts, and returns the matrix-free information in the type
of ``gaussian_fisher_information``.

``frequency_information`` (experimental) gives the exact finite-horizon Fisher
information of the coefficients of an ARX or output-error transfer function
with coloured ARMA noise and a zero-mean stationary random input, the
Whittle-type frequency-domain information per sample and the gap between the
two, the score and log-likelihood of one record, and the D and A ranking of
candidate input spectra (random-phase multisines and filtered noise).

``measurement_design_ext`` (experimental) extends it with the Fisher
information of a quantized Gaussian reading and its ratio to the analog
information, the Schur complement for nuisance parameters with the joint
against physics-only information gain, an exact design under a cost budget
by constrained exchange, and one-step-ahead sequential design.

``measurement_design_eig`` (experimental) scores a measurement-aware design
with the nested Monte Carlo, contrastive and Laplace gain estimators (joint
and offset-marginalized gain, with MCSE, the declared bias direction and the
closed form), studies the nested bias against the inner sample size, chooses
runs that minimize the posterior variance of a declared quantity of interest
(goal-oriented design), and finds exact designs with setup and changeover
costs with the run order and total cost reported.

``measurement_research`` (experimental, research directions R-A and R-B, linear-Gaussian
case only, no novelty claim) splits a budget between repeated readings and
calibration of a shared offset or gain: effective variance, information gain and
posterior variance, the saturation of repeats, the crossover at which a
calibration beats one more repeat, the optimal split under a linear cost and the
net value of a design; and for a linear Gaussian state-space model with a shared
offset and a first-order sensor lag it gives the exact stacked Fisher
information, an exact time-domain sampling design and the infinite-horizon
modal information in the time and the frequency domain. Its research direction
R-C part (``eig_budget_study``, ``log_log_slope``, ``design_ranking_probability``)
measures the bias, variance and cost-normalized error of the nested and Laplace
gain estimators against the closed form of a linear-Gaussian design, and the
probability that they rank two designs correctly; the numbers are measurements,
not rate theorems.

``measurement_research_reduction`` (experimental, research direction R-C, no
novelty claim) adds randomized quasi-Monte Carlo, control-variate and
importance-sampling estimators over a standard normal vector, each with its own
standard error, the outer-loop integrand of a linear-Gaussian design's gain whose
inner expectation is exact, and an error study over seeds. Measured error ratios
hold for the integrand, dimension and budget measured.

``nested_gain_control`` (experimental, research direction R-C, no novelty claim)
reduces the variance of the nested Monte Carlo gain estimator with randomized
quasi-Monte Carlo rules in the outer and the inner loop and with a control
variate from the exact gain of the linearized model (an unbiased outer control
and a bias-cancelling matched control), returns the estimate with its standard
error from replicates, and measures the variance ratio to the plain estimator
over seeded repetitions with its standard error. Ratios hold for the model,
budget and rule measured.

``nested_importance`` (experimental, research direction R-C, no novelty claim)
replaces the prior draws of the inner loop of the nested gain estimator by
draws from a Laplace (Gaussian) proposal fitted to the posterior of each outer
reading, with the self-normalised weights' effective sample size as a
diagnostic: the inner estimate of the evidence is exact in a linear-Gaussian
model, unbiased for a nonlinear one, and equals the plain estimator for the
prior proposal. Ratios of bias and variance hold for the model and budget
measured.

``heteroscedastic_information`` (experimental, research direction R-A, no
novelty claim) gives the Fisher information of a Gaussian measurement model
whose standard deviation depends on the parameters or on the mean, split into
its mean and variance parts, with the score and an exhaustive D or A design.

``quantized_information`` (experimental, research direction R-A, no novelty
claim) gives the Fisher information of Gaussian readings seen through a uniform
quantizer with no dither, a non-subtractive or a subtractive dither, tending to the
unquantized information as the step shrinks, with the score and exhaustive D or A
designs of points and of the dither width. ``ar1_information`` gives the
information of a linear Gaussian model with AR(1)-correlated readings through the
exact tridiagonal inverse, with exhaustive D or A orderings and spacings.

``model_discrimination`` (experimental, research direction R-D) scores a design
by how well it separates two linear-Gaussian models through their predictive
laws: the expected KL divergence, the T-optimality criterion in closed form,
the best design on a candidate grid, the probability of correct selection
(closed form for equal covariances, seeded simulation otherwise), and how a
shared offset or a quantizer reduces the divergence.

``blocks_ext`` (experimental) adds balanced incomplete block designs (all
``k``-subsets, cyclic difference sets, affine planes of prime order) with the
BIBD check, a seeded randomization and the intrablock analysis, Graeco-Latin
squares of prime order and order 4, extreme vertices and centroids of mixtures
with lower and upper bounds, and run sheets of a protocol as CSV and Markdown.

Guide: docs/foundations/experimental-design.md

References:
    [REF-ATKINSON-DONEV-TOBIAS-2007], [REF-KIEFER-WOLFOWITZ-1960],
    [REF-PUKELSHEIM-RIEDER-1992], [REF-FEDOROV-1972],
    [REF-CHALONER-VERDINELLI-1995], [REF-RYAN-2003], [REF-HUAN-MARZOUK-2013],
    [REF-JONES-SCHONLAU-WELCH-1998], [REF-AMENT-ETAL-2023],
    [REF-SRINIVAS-ETAL-2010], [REF-GARDNER-ETAL-2014],
    [REF-FRAZIER-POWELL-DAYANIK-2008], [REF-ALEXANDERIAN-2021] (linear
    optimal design), [REF-BOX-HUNTER-1961], [REF-NIST-SEMATECH-DOE]
    (factorial designs), [REF-POCOCK-1977], [REF-OBRIEN-FLEMING-1979]
    (group-sequential boundaries), [REF-LINDLEY-1956], [REF-PUKELSHEIM-2006]
    (information gain and optimal approximate designs with measurement
    noise).

"""

from uncertis.measurement.design.bayesian.expected_gain import (
    BayesianDesignProblem,
    Condition,
    GreedyDesignResult,
    InformationGainEstimate,
    expected_information_gain,
    greedy_design,
    laplace_information_gain,
    linear_gaussian_information_gain,
    linearized_information_gain,
    nested_monte_carlo_information_gain,
)
from uncertis.measurement.design.bayesian.nested_control import (
    LinearizedExperiment,
    ReducedEigEstimate,
    VarianceReductionRow,
    VarianceReductionStudy,
    linearize_experiment,
    nested_eig_with_control,
    variance_reduction_study,
)
from uncertis.measurement.design.bayesian.nested_importance import (
    ImportanceEigEstimate,
    ImportanceReductionRow,
    ImportanceReductionStudy,
    InnerEvidence,
    LaplaceProposal,
    importance_evidence,
    importance_reduction_study,
    laplace_proposal,
    nested_eig_importance,
    prior_proposal,
)
from uncertis.measurement.design.bayesian.nonlinear import (
    EIGEstimate,
    NonlinearDesignResult,
    NonlinearExperimentModel,
    contrastive_lower_bound_eig,
    estimate_eig,
    exhaustive_nonlinear_design,
    exponential_decay_model,
    greedy_nonlinear_design,
    laplace_eig,
    nested_monte_carlo_eig,
    source_location_model,
)
from uncertis.measurement.design.bayesian.optimization import (
    ACQUISITIONS,
    INITIAL_DESIGNS,
    BayesianOptimizationResult,
    ThompsonDraw,
    bayesian_optimization,
    confidence_bound,
    constrained_expected_improvement,
    expected_improvement,
    gaussian_process_joint_posterior,
    gp_ucb_beta,
    improvement_function,
    knowledge_gradient,
    log_expected_improvement,
    log_improvement_function,
    probability_of_feasibility,
    thompson_sample,
)
from uncertis.measurement.design.blocking.alias_tables import (
    AliasedEffect,
    AliasEffectTable,
    FoldoverAliasing,
    InterblockFit,
    alias_effect_table,
    combined_contrast_variance,
    empirical_alias_sets,
    foldover_aliasing,
    interblock_analysis,
    interblock_weights,
    nist_label,
    word_from_nist_label,
)
from uncertis.measurement.design.blocking.crossover import (
    CarryoverBalance,
    CrossoverDesign,
    CrossoverFit,
    FiniteField,
    MolsCheck,
    Resolvability,
    affine_plane_from_mols,
    analyze_crossover,
    carryover_balance,
    check_mols,
    check_resolution,
    finite_field,
    graeco_latin_pair,
    mols,
    resolvability,
    williams_design,
)
from uncertis.measurement.design.blocking.incomplete_blocks import (
    DIFFERENCE_SETS,
    METHOD_BIBD,
    METHOD_GRAECO_LATIN,
    BalancedIncompleteBlockDesign,
    BibdAnova,
    BibdCheck,
    BibdParameters,
    BibdPlan,
    BibdRun,
    ConstrainedMixtureDesign,
    FaceCentroid,
    GraecoLatinAnova,
    GraecoLatinPlan,
    MixtureFeasibility,
    affine_plane_bibd,
    all_subsets_bibd,
    analyze_bibd,
    analyze_bibd_plan,
    analyze_graeco_latin_square,
    audit_blocks_ext_randomization,
    bibd_parameters,
    check_bibd,
    constrained_mixture_design,
    constrained_mixture_feasibility,
    cyclic_bibd,
    difference_set_bibd,
    extreme_vertices,
    is_graeco_latin_square,
    orthogonal_latin_squares,
    randomized_bibd,
    randomized_graeco_latin,
    reproduce_blocks_ext_randomization,
    run_sheet_csv,
    run_sheet_markdown,
    run_sheet_rows,
)
from uncertis.measurement.design.blocking.kenward_roger import (
    ClassicalSplitPlotTest,
    CrossoverCarryoverFit,
    LagBalance,
    SplitPlotEffectTest,
    SplitPlotKRFit,
    analyze_crossover_carryover,
    analyze_split_plot_kr,
    classical_split_plot_anova,
    complete_permutation_design,
    extra_period_design,
    lag_balance,
)
from uncertis.measurement.design.blocking.mixture_crossover import (
    BoundedMixtureCandidates,
    BoundedScheffeFit,
    FixedSubjectComparison,
    GraecoLatinCount,
    PseudoCoefficientMap,
    RandomSubjectCrossoverFit,
    analyze_crossover_random_subjects,
    bounded_mixture_candidates,
    compare_with_fixed_subject_ls,
    count_graeco_latin_pairs,
    enumerate_vertices_bruteforce,
    fit_scheffe_bounded,
    from_pseudo_components,
    graeco_latin_direct_product,
    graeco_latin_square,
    prime_power_factors,
    pseudo_coefficient_map,
    subject_mean_spread,
    to_pseudo_components,
)
from uncertis.measurement.design.blocking.orthogonal_mate_search import (
    GraecoLatinSearch,
    MateSearch,
    OrthogonalMateNotFound,
    TransversalEnumeration,
    enumerate_transversals,
    find_orthogonal_mate,
    graeco_latin_square_search,
    latin_cycle_switch,
    random_latin_square,
    search_graeco_latin_square,
)
from uncertis.measurement.design.blocking.partially_balanced_blocks import (
    CombinedIncompleteBlockFit,
    GroupDivisibleCheck,
    GroupDivisibleDesign,
    GroupDivisibleEfficiency,
    GroupDivisibleParameters,
    IncompleteBlockStudy,
    IntrablockFit,
    analyze_ibd_combined,
    analyze_ibd_intrablock,
    check_group_divisible,
    cyclic_group_divisible,
    ibd_concurrence_matrix,
    ibd_information_matrix,
    ibd_recovery_study,
    ibd_reml_objective,
    transversal_group_divisible,
)
from uncertis.measurement.design.blocking.protocols import (
    METHOD_LATIN_SQUARE,
    METHOD_RANDOMIZED_BLOCKS,
    BlockRun,
    ExperimentProtocol,
    LatinSquareAnova,
    LatinSquarePlan,
    ProtocolFactor,
    RandomizationRecord,
    RandomizedBlockPlan,
    analyze_latin_square,
    audit_randomization,
    cyclic_latin_square,
    is_complete_block,
    is_latin_square,
    randomized_complete_block,
    randomized_latin_square,
    reproduce_randomization,
)
from uncertis.measurement.design.blocking.run_order import (
    PlannedRun,
    RunPlan,
    order_level_correlation,
    randomized_run_order,
    standard_run_order,
)
from uncertis.measurement.design.blocking.three_class_blocks import (
    AssociationScheme,
    SchemeCheck,
    SchemeEigenspace,
    ThreeClassCheck,
    ThreeClassDesign,
    ThreeClassEfficiency,
    ThreeClassParameters,
    check_scheme_eigenstructure,
    check_three_class,
    cubic_product_design,
    cubic_scheme,
    product_blocks,
    rectangular_product_design,
    rectangular_scheme,
    scheme_axioms,
)
from uncertis.measurement.design.factorial.mixed_aberration import (
    HadamardSearch,
    MixedWordLength,
    column_subset_pattern,
    hadamard_columns,
    hadamard_matrix,
    is_hadamard,
    minimum_aberration_hadamard,
    mixed_exact_pattern,
    mixed_word_length_pattern,
    orthonormal_contrasts,
)
from uncertis.measurement.design.factorial.mixtures import (
    ScheffeFit,
    check_mixture,
    fit_scheffe,
    pseudo_components,
    scheffe_matrix,
    scheffe_terms,
    simplex_centroid,
    simplex_lattice,
)
from uncertis.measurement.design.factorial.two_level import (
    PB12_GENERATOR,
    AugmentedDesign,
    Estimability,
    Factor,
    FractionalFactorial,
    LenthResult,
    MinimumAberration,
    RandomizationTest,
    TwoLevelEffects,
    aberration_vector,
    box_behnken,
    central_composite,
    check_estimability,
    column_randomization_test,
    decode_rows,
    definitive_screening,
    effect_column,
    foldover,
    foldover_design,
    fractional_factorial,
    full_factorial,
    lenth_test,
    minimum_aberration,
    multiply_words,
    paley_conference_matrix,
    plackett_burman_12,
    randomization_test,
    randomize_rows,
    two_level_effects,
)
from uncertis.measurement.design.factorial.word_length_pattern import (
    GeneralizedWordLength,
    ProjectionAberration,
    compare_aberration,
    generalized_word_length_pattern,
    j_characteristic,
    minimum_aberration_index,
    projection_aberration_ranking,
)
from uncertis.measurement.design.information.ar1 import (
    Ar1Design,
    ar1_covariance,
    ar1_information,
    ar1_precision,
    best_ar1_ordering,
    best_ar1_spacing,
)
from uncertis.measurement.design.information.covariance import (
    DesignScore,
    ParameterGaussianModel,
    fixed_covariance_model,
    rank_designs,
)
from uncertis.measurement.design.information.fisher_trace import (
    FisherTraceEstimate,
    MatrixFreeGaussianFisher,
    gaussian_fisher_trace_term,
    matrix_free_gaussian_fisher_information,
)
from uncertis.measurement.design.information.frequency import (
    ArmaNoise,
    InformationGap,
    InputSpectrum,
    TransferFunctionModel,
    arma_input,
    convergence_gaps,
    multisine_frequency_sets,
    multisine_input,
    rank_input_spectra,
)
from uncertis.measurement.design.information.heteroscedastic import (
    HeteroscedasticDesign,
    HeteroscedasticInformation,
    HeteroscedasticModel,
    best_heteroscedastic_design,
    heteroscedastic_information,
    heteroscedastic_log_density,
    heteroscedastic_score,
    noise_of_mean,
    point_information,
    simulate_readings,
)
from uncertis.measurement.design.information.quantized import (
    BinLaw,
    QuantizedDesign,
    QuantizedInformation,
    Quantizer,
    best_dither_width,
    best_quantized_design,
    bin_probabilities,
    quantized_information,
    quantized_point_information,
    quantized_score,
    relative_information_loss,
    simulate_quantized_readings,
    subtractive_density,
)
from uncertis.measurement.design.information.quantized_tails import (
    IntervalLikelihood,
    LogBinMass,
    censored_log_likelihood,
    code_log_bin_mass,
    log_bin_mass,
    quantizer_log_bin_mass,
    truncated_log_likelihood,
)
from uncertis.measurement.design.metrology.budgeted_sequential import (
    BudgetedExchangeResult,
    CostLine,
    NuisanceElimination,
    NuisanceInformationGain,
    QuantizedFisherInformation,
    SequentialChoice,
    SequentialRun,
    SequentialStep,
    budgeted_exchange_design,
    linear_gaussian_posterior_update,
    next_measurement_choice,
    nuisance_information_gain,
    quantized_gaussian_fisher_information,
    schur_complement_information,
    shared_offset_joint_information_gain,
    simulate_sequential_design,
)
from uncertis.measurement.design.metrology.gain import (
    AllocationScore,
    AllocationSearch,
    COptimalResult,
    GaussianFisherInformation,
    MeasurementAwareDesignProblem,
    RoundingReport,
    c_optimal_design,
    calibration_information_gain,
    gaussian_fisher_information,
    line_c_optimal_masses,
    line_prediction_variance,
    readings_for_information_fraction,
    round_design_with_report,
    search_calibration_allocation,
    shared_offset_covariance,
    shared_offset_information_gain,
    shared_offset_information_limit,
)
from uncertis.measurement.design.metrology.gain_estimators import (
    ChangeoverCostReport,
    ChangeoverCosts,
    ChangeoverDesignResult,
    DesignGainEstimate,
    GoalOrientedDesign,
    InnerBudgetRow,
    InnerBudgetStudy,
    best_run_order,
    changeover_exchange_design,
    enumerate_changeover_design,
    estimate_design_information_gain,
    exact_design_information_gain,
    goal_oriented_exchange_design,
    goal_oriented_variance,
    inner_budget_study,
    run_order_cost,
)
from uncertis.measurement.design.metrology.goal_gain import (
    GoalDesignResult,
    GoalGain,
    GoalGainEstimate,
    RankedGoalDesign,
    best_goal_design,
    linear_target_information_gain,
    linearized_goal_gain,
    nested_goal_gain,
    numerical_target_jacobian,
    rank_goal_designs,
)
from uncertis.measurement.design.metrology.joint_calibration import (
    BudgetSplit,
    DesignInformation,
    DesignValue,
    EigBudgetRow,
    EigBudgetStudy,
    LinearStateSpaceModel,
    LogLogSlope,
    MarginalPurchase,
    NetValueSearch,
    RankingStudy,
    SamplingDesign,
    SaturationPoint,
    SharedNuisanceModel,
    StateSpaceFisher,
    best_sampling_times,
    calibrated_offset_variance,
    compare_marginal_purchase,
    design_effective_variance,
    design_information,
    design_ranking_probability,
    eig_budget_study,
    evaluate_design_value,
    lagged_modal_information,
    lagged_modal_information_spectral,
    log_log_slope,
    normal_preposterior_evsi,
    observation_covariance,
    optimal_budget_split,
    optimal_net_value_design,
    repeats_for_information_fraction,
    response_matrix,
    sampling_loss,
    sensor_gain,
    state_space_fisher_information,
    state_space_negative_log_likelihood,
    with_first_order_sensor,
)
from uncertis.measurement.design.metrology.model_discrimination import (
    DiscriminationDesign,
    DiscriminationModel,
    DiscriminationScore,
    PredictiveLaw,
    QuantizedDiscrimination,
    SelectionEstimate,
    TCriterion,
    best_discriminating_design,
    constant_shift_divergence,
    discrimination_score,
    gaussian_selection_probability,
    predictive_law,
    quantized_discrimination,
    simulate_correct_selection,
    t_criterion,
)
from uncertis.measurement.design.metrology.nonlinear_gain import (
    LevelChangeoverCosts,
    NonlinearGainEstimate,
    RampCost,
    best_level_run_order,
    correlated_noise_covariance,
    exact_correlated_design_gain,
    gaussian_information_gain_general_noise,
    laplace_correlated_gain,
    level_run_order_cost,
    linearized_correlated_gain,
    nested_correlated_gain,
)
from uncertis.measurement.design.metrology.tail_gain import (
    NonlinearExchangeResult,
    NonlinearForwardProblem,
    TailDesignResult,
    TailEventGain,
    TailGainEstimate,
    best_tail_event_design,
    enumerate_nonlinear_design,
    local_design_criterion,
    nested_tail_event_gain,
    nonlinear_exchange_design,
    pseudo_bayesian_design_criterion,
    tail_event_information_gain,
)
from uncertis.measurement.design.metrology.unknown_covariance import (
    WishartGainEstimate,
    WishartNoiseGain,
    independent_prior_noise_gain,
    matrix_t_log_density,
    nested_wishart_noise_gain,
    wishart_excess_leading_term,
    wishart_noise_information_gain,
)
from uncertis.measurement.design.metrology.unknown_scale import (
    RankedScaleDesign,
    UnknownScaleGain,
    UnknownScaleGainEstimate,
    WholePlotCostReport,
    WholePlotCosts,
    WholePlotDesignResult,
    best_whole_plot_order,
    enumerate_whole_plot_design,
    multivariate_t_entropy,
    nested_unknown_scale_gain,
    rank_unknown_scale_designs,
    unknown_scale_gain_quadrature,
    unknown_scale_information_gain,
    whole_plot_exchange_design,
    whole_plot_order_cost,
)
from uncertis.measurement.design.metrology.variance_reduction import (
    ControlVariateMean,
    GainIntegrand,
    ImportanceSamplingMean,
    NormalMeanEstimate,
    OptimalControlVariate,
    ReductionErrorRow,
    ReductionErrorStudy,
    control_variate_normal_mean,
    gain_integrand,
    importance_sampling_normal_mean,
    optimal_control_variate,
    plain_normal_mean,
    randomized_qmc_normal_mean,
    reduction_error_study,
)
from uncertis.measurement.design.optimal.classical import (
    ApproximateDesign,
    Basis,
    EquivalenceCheck,
    ExactDesign,
    ExchangeResult,
    LocalLinearization,
    OptimalDesignResult,
    d_efficiency,
    d_optimal_design,
    design_criterion,
    efficient_rounding,
    equivalence_check,
    exchange_exact_design,
    information_matrix,
    polynomial_basis,
    standardized_variances,
)
from uncertis.measurement.design.optimal.goal_sensors import (
    GoalSensorDesignResult,
    greedy_goal_sensor_design,
)
from uncertis.measurement.design.optimal.heat_flux_sensors import (
    IHCPDepthStudyRow,
    IHCPDesignEvaluation,
    IHCPDesignProblem,
    IHCPFrequencyProfile,
    IHCPGreedyGap,
    IHCPMonteCarloCheck,
    IHCPSecondSensorValue,
    IHCPSensorCandidate,
    IHCPSensorSelection,
    build_ihcp_design_problem,
    ihcp_design_criteria,
    ihcp_problem_with,
)
from uncertis.measurement.design.optimal.linear import (
    LinearDesignCriteria,
    LinearExhaustiveResult,
    LinearGreedyResult,
    exhaustive_linear_design,
    greedy_linear_design,
    linear_design_criteria,
)
from uncertis.measurement.design.optimal.linear_robust import (
    DesignScenario,
    OperatorACriterion,
    OperatorDCriterion,
    OperatorGreedyResult,
    RobustDesignResult,
    SequentialDesignResult,
    greedy_operator_a_design,
    jacobian_scenarios,
    operator_a_criterion,
    operator_d_criterion,
    robust_linear_design,
    sequential_linear_design,
)
from uncertis.measurement.design.power.assurance import (
    AssuranceSampleSize,
    CriterionMonteCarlo,
    NormalMeanPriors,
    assurance_sample_size,
    decision_loss_assurance,
    decision_loss_sample_size,
    monte_carlo_decision_loss_assurance,
    monte_carlo_posterior_probability_assurance,
    monte_carlo_unknown_variance_width_assurance,
    posterior_probability_assurance,
    posterior_probability_sample_size,
    unknown_variance_width_assurance,
    unknown_variance_width_sample_size,
    width_assurance,
    width_sample_size,
)
from uncertis.measurement.design.power.mixed_cluster_response import (
    ClusterResponsePowerRun,
    ClusterSummaryMoments,
    cluster_summary_distribution,
    cluster_summary_moments,
    cluster_summary_power,
    gaussian_limit_power,
    simulate_cluster_response_power,
)
from uncertis.measurement.design.power.mixed_informative_dropout import (
    InformativeDropout,
    InformativeDropoutRun,
    RetainedSize,
    expected_retained_size,
    observation_probabilities,
    simulate_informative_dropout_power,
)
from uncertis.measurement.design.power.mixed_random_slope import (
    ArmVariance,
    random_slope_contrast_variance,
    random_slope_information,
    random_slope_known_variance_power,
    simulate_random_slope_power,
)
from uncertis.measurement.design.power.mixed_unbalanced import (
    MarDropout,
    UnbalancedPowerRun,
    simulate_unbalanced_mixed_power,
    unbalanced_contrast_variance,
    unbalanced_known_variance_power,
)
from uncertis.measurement.design.power.report import (
    PlanningAssumption,
    PlanningReport,
    PlanningResult,
    build_planning_report,
    result_from_simulation,
)
from uncertis.measurement.design.power.sample_size import (
    AnovaPower,
    GroupSequentialDesign,
    PrecisionPlan,
    ProportionSampleSize,
    ShiftSampleSize,
    anova_power,
    design_effect,
    effective_sample_size,
    exact_binomial_power,
    group_sequential_boundaries,
    noncentral_f_sf,
    normal_assurance,
    proportion_sample_size,
    sequential_crossing_probability,
    shared_bias_sample_size,
    shift_sample_size,
    tost_power,
)
from uncertis.measurement.design.power.spending_cost import (
    AlphaSpendingDesign,
    CostFrontierPoint,
    CostOptimum,
    CostPoint,
    SimulatedPower,
    alpha_spending_boundaries,
    cluster_mean_variance,
    cluster_treatment_power,
    cost_by_replicates,
    cost_precision_frontier,
    obrien_fleming_spending,
    optimal_cost_allocation,
    optimal_replicates,
    pocock_spending,
    simulate_cluster_treatment_power,
    simulate_variance_component_power,
    variance_component_power,
)
from uncertis.measurement.design.sequential.betting import (
    BettingSequence,
    empirical_bernstein_bets,
    empirical_bernstein_confidence_sequence,
    empirical_bernstein_log_supermartingale,
    gaussian_t_confidence_sequence,
    gaussian_t_log_e_process,
    gaussian_t_tuned_radius_factor,
    gaussian_t_tuning_scale,
    hedged_capital_confidence_sequence,
    hedged_capital_log_process,
    hoeffding_bets,
    hoeffding_confidence_sequence,
)
from uncertis.measurement.design.sequential.betting_protocol import (
    BettingPlan,
    attach_betting_plan,
    betting_plan,
    betting_plan_of,
    run_betting_plan,
)
from uncertis.measurement.design.sequential.betting_rebalanced import (
    srp_confidence_sequence,
    srp_grid_log_capital,
    srp_log_capital,
    srp_log_capital_from_rule,
    srp_weights,
)
from uncertis.measurement.design.sequential.betting_variants import (
    BetSpec,
    ConBoRun,
    appendix_b_bets,
    appendix_b_confidence_sequence,
    appendix_b_log_capital,
    conbo_confidence_sequence,
    conbo_log_capital,
    dkelly_log_capital,
    gkelly_log_capital,
    hgkelly_log_capital,
    lbow_bet,
    lbow_hindsight_bet,
    lbow_log_lower_bound,
)
from uncertis.measurement.design.sequential.betting_without_replacement import (
    agrapa_bet,
    grapa_bet,
    wor_bets,
    wor_conditional_mean,
    wor_confidence_sequence,
    wor_hedged_confidence_sequence,
    wor_hedged_log_capital,
    wor_log_capital,
    wor_log_capital_from_bets,
)
from uncertis.measurement.design.sequential.confidence_sequences import (
    EProcess,
    EProcessTypeIError,
    MixtureDesignPrior,
    MonteCarloAssurance,
    SequentialPlan,
    StudentTDesignPrior,
    attach_sequential_plan,
    mixture_assurance,
    monte_carlo_assurance,
    normal_mean_e_process,
    normal_mixture_log_e_value,
    sequential_plan,
    sequential_plan_of,
    simulate_e_process_type_i_error,
)
from uncertis.measurement.design.sequential.futility import (
    ConfidenceSequence,
    ConfidenceSequenceCoverage,
    DropoutPower,
    FutilityDesign,
    OperatingCharacteristics,
    anova_power_with_dropout,
    cluster_power_with_dropout,
    confidence_sequence_horizon_miscoverage,
    futility_boundaries,
    group_sequential_operating_characteristics,
    normal_mixture_confidence_sequence,
    normal_mixture_radius,
    simulate_confidence_sequence_coverage,
    tune_prior_count,
)
from uncertis.measurement.design.sequential.stopping import (
    SequentialStoppingResult,
    sequential_bounded_mean,
)
from uncertis.measurement.design.sequential.wald import (
    BinomialSequentialPlan,
    FutilityPlan,
    NormalSequentialPlan,
    PlanRow,
    SequentialDecision,
    SequentialOutcome,
    WaldApproximation,
    binomial_sequential_decide,
    binomial_sequential_exact,
    binomial_sequential_plan,
    binomial_wald_approximation,
    conditional_power,
    conditional_power_futility_boundaries,
    normal_sequential_decide,
    normal_sequential_exact,
    normal_sequential_plan,
    normal_wald_approximation,
    one_sided_futility_plan,
    sequential_plan_table,
)
from uncertis.measurement.design.split_plot.ai_criteria import (
    SplitPlotCriterionResult,
    SplitSplitPlotFit,
    ThreeStratumMeanSquares,
    balanced_three_stratum_mean_squares,
    model_term_exponents,
    region_moment_matrix,
    split_plot_a_criterion,
    split_plot_criterion_exchange,
    split_plot_i_criterion,
    split_split_plot_d_criterion,
    split_split_plot_gls,
    split_split_plot_information,
)
from uncertis.measurement.design.split_plot.d_optimal import (
    SplitPlotExchangeResult,
    split_plot_coordinate_exchange,
    split_plot_d_criterion,
    split_plot_information,
    split_plot_model_matrix,
)
from uncertis.measurement.design.split_plot.egc_criteria import (
    SplitPlotGResult,
    SplitSplitPlotExchangeResult,
    region_grid,
    split_plot_c_criterion,
    split_plot_e_criterion,
    split_plot_g_criterion,
    split_split_plot_exchange,
)
from uncertis.measurement.design.split_plot.egc_exchange import (
    SplitPlotEGCResult,
    SplitPlotGMaximum,
    split_plot_egc_exchange,
    split_plot_egc_improve,
    split_plot_g_maximum,
)
from uncertis.measurement.design.split_plot.layout import (
    SplitPlotAnalysis,
    SplitPlotEffect,
    SplitPlotPlan,
    analyze_split_plot,
    randomized_split_plot,
    split_plot_randomization_test,
    split_plot_reml,
)
from uncertis.measurement.design.universal_inference.gamma_negative_binomial import (
    GammaNbStudy,
    gamma_rate_e_process,
    gamma_rate_log_e_process,
    gamma_rate_log_numerator,
    negative_binomial_e_process,
    negative_binomial_log_e_process,
    negative_binomial_log_numerator,
    simulate_gamma_nb_study,
)
from uncertis.measurement.design.universal_inference.normal_mean import (
    UniversalTProcess,
    UniversalTStudy,
    predictable_normal_estimates,
    simulate_universal_t_study,
    universal_t_confidence_sequence,
    universal_t_e_process,
    universal_t_log_e_process,
    universal_t_log_numerator,
)
from uncertis.measurement.design.universal_inference.one_sided import (
    BernoulliExactCrossing,
    OneSidedStudy,
    UniversalProcess,
    bernoulli_e_process,
    bernoulli_exact_crossing,
    bernoulli_log_e_process,
    bernoulli_log_numerator,
    one_sided_t_e_process,
    one_sided_t_log_e_process,
    simulate_bernoulli_study,
    simulate_one_sided_t_study,
)
from uncertis.measurement.design.universal_inference.rates import (
    PoissonExactCrossing,
    RateConfidenceSequence,
    RateCoverageStudy,
    RateStudy,
    exponential_e_process,
    exponential_log_e_process,
    exponential_log_numerator,
    poisson_e_process,
    poisson_exact_crossing,
    poisson_log_e_process,
    poisson_log_numerator,
    rate_confidence_sequence,
    rate_log_grid,
    simulate_rate_coverage,
    simulate_rate_study,
)

__all__ = [
    "AllocationScore",
    "AllocationSearch",
    "COptimalResult",
    "GaussianFisherInformation",
    "MeasurementAwareDesignProblem",
    "RoundingReport",
    "c_optimal_design",
    "calibration_information_gain",
    "gaussian_fisher_information",
    "line_c_optimal_masses",
    "line_prediction_variance",
    "readings_for_information_fraction",
    "round_design_with_report",
    "search_calibration_allocation",
    "shared_offset_covariance",
    "shared_offset_information_gain",
    "shared_offset_information_limit",
    "BudgetedExchangeResult",
    "CostLine",
    "NuisanceElimination",
    "NuisanceInformationGain",
    "QuantizedFisherInformation",
    "SequentialChoice",
    "SequentialRun",
    "SequentialStep",
    "budgeted_exchange_design",
    "linear_gaussian_posterior_update",
    "next_measurement_choice",
    "nuisance_information_gain",
    "quantized_gaussian_fisher_information",
    "schur_complement_information",
    "shared_offset_joint_information_gain",
    "simulate_sequential_design",
    "ChangeoverCostReport",
    "ChangeoverCosts",
    "ChangeoverDesignResult",
    "DesignGainEstimate",
    "GoalOrientedDesign",
    "InnerBudgetRow",
    "InnerBudgetStudy",
    "best_run_order",
    "changeover_exchange_design",
    "enumerate_changeover_design",
    "estimate_design_information_gain",
    "exact_design_information_gain",
    "goal_oriented_exchange_design",
    "goal_oriented_variance",
    "inner_budget_study",
    "run_order_cost",
    "NonlinearExchangeResult",
    "NonlinearForwardProblem",
    "TailDesignResult",
    "TailEventGain",
    "TailGainEstimate",
    "best_tail_event_design",
    "enumerate_nonlinear_design",
    "local_design_criterion",
    "nested_tail_event_gain",
    "nonlinear_exchange_design",
    "pseudo_bayesian_design_criterion",
    "tail_event_information_gain",
    "GoalDesignResult",
    "GoalGain",
    "GoalGainEstimate",
    "RankedGoalDesign",
    "best_goal_design",
    "linear_target_information_gain",
    "linearized_goal_gain",
    "nested_goal_gain",
    "numerical_target_jacobian",
    "rank_goal_designs",
    "LevelChangeoverCosts",
    "NonlinearGainEstimate",
    "RampCost",
    "best_level_run_order",
    "correlated_noise_covariance",
    "exact_correlated_design_gain",
    "gaussian_information_gain_general_noise",
    "laplace_correlated_gain",
    "level_run_order_cost",
    "linearized_correlated_gain",
    "nested_correlated_gain",
    "RankedScaleDesign",
    "UnknownScaleGain",
    "UnknownScaleGainEstimate",
    "WholePlotCostReport",
    "WholePlotCosts",
    "WholePlotDesignResult",
    "best_whole_plot_order",
    "enumerate_whole_plot_design",
    "multivariate_t_entropy",
    "nested_unknown_scale_gain",
    "rank_unknown_scale_designs",
    "unknown_scale_gain_quadrature",
    "unknown_scale_information_gain",
    "whole_plot_exchange_design",
    "whole_plot_order_cost",
    "WishartGainEstimate",
    "WishartNoiseGain",
    "independent_prior_noise_gain",
    "matrix_t_log_density",
    "nested_wishart_noise_gain",
    "wishart_excess_leading_term",
    "wishart_noise_information_gain",
    "BudgetSplit",
    "DesignInformation",
    "DesignValue",
    "EigBudgetRow",
    "EigBudgetStudy",
    "LinearStateSpaceModel",
    "LogLogSlope",
    "MarginalPurchase",
    "NetValueSearch",
    "RankingStudy",
    "SamplingDesign",
    "SaturationPoint",
    "SharedNuisanceModel",
    "StateSpaceFisher",
    "best_sampling_times",
    "calibrated_offset_variance",
    "compare_marginal_purchase",
    "design_effective_variance",
    "design_information",
    "design_ranking_probability",
    "eig_budget_study",
    "evaluate_design_value",
    "lagged_modal_information",
    "lagged_modal_information_spectral",
    "log_log_slope",
    "normal_preposterior_evsi",
    "observation_covariance",
    "optimal_budget_split",
    "optimal_net_value_design",
    "repeats_for_information_fraction",
    "response_matrix",
    "sampling_loss",
    "sensor_gain",
    "state_space_fisher_information",
    "state_space_negative_log_likelihood",
    "with_first_order_sensor",
    "ControlVariateMean",
    "GainIntegrand",
    "ImportanceSamplingMean",
    "NormalMeanEstimate",
    "OptimalControlVariate",
    "ReductionErrorRow",
    "ReductionErrorStudy",
    "control_variate_normal_mean",
    "gain_integrand",
    "importance_sampling_normal_mean",
    "optimal_control_variate",
    "plain_normal_mean",
    "randomized_qmc_normal_mean",
    "reduction_error_study",
    "IHCPSensorCandidate",
    "IHCPDesignProblem",
    "IHCPDesignEvaluation",
    "IHCPSensorSelection",
    "IHCPGreedyGap",
    "IHCPDepthStudyRow",
    "IHCPSecondSensorValue",
    "IHCPFrequencyProfile",
    "IHCPMonteCarloCheck",
    "build_ihcp_design_problem",
    "ihcp_problem_with",
    "ihcp_design_criteria",
    "NonlinearExperimentModel",
    "EIGEstimate",
    "nested_monte_carlo_eig",
    "contrastive_lower_bound_eig",
    "laplace_eig",
    "estimate_eig",
    "NonlinearDesignResult",
    "exhaustive_nonlinear_design",
    "greedy_nonlinear_design",
    "exponential_decay_model",
    "source_location_model",
    "operator_a_criterion",
    "operator_d_criterion",
    "greedy_operator_a_design",
    "sequential_linear_design",
    "jacobian_scenarios",
    "robust_linear_design",
    "OperatorACriterion",
    "OperatorDCriterion",
    "OperatorGreedyResult",
    "SequentialDesignResult",
    "DesignScenario",
    "RobustDesignResult",
    "LinearDesignCriteria",
    "LinearExhaustiveResult",
    "LinearGreedyResult",
    "exhaustive_linear_design",
    "greedy_linear_design",
    "linear_design_criteria",
    "GoalSensorDesignResult",
    "greedy_goal_sensor_design",
    "ApproximateDesign",
    "Basis",
    "BayesianDesignProblem",
    "Condition",
    "EquivalenceCheck",
    "ExactDesign",
    "ExchangeResult",
    "GreedyDesignResult",
    "InformationGainEstimate",
    "LocalLinearization",
    "OptimalDesignResult",
    "d_efficiency",
    "d_optimal_design",
    "design_criterion",
    "efficient_rounding",
    "equivalence_check",
    "exchange_exact_design",
    "expected_information_gain",
    "greedy_design",
    "information_matrix",
    "laplace_information_gain",
    "linear_gaussian_information_gain",
    "linearized_information_gain",
    "nested_monte_carlo_information_gain",
    "polynomial_basis",
    "standardized_variances",
    "ACQUISITIONS",
    "INITIAL_DESIGNS",
    "BayesianOptimizationResult",
    "ThompsonDraw",
    "bayesian_optimization",
    "confidence_bound",
    "constrained_expected_improvement",
    "expected_improvement",
    "gaussian_process_joint_posterior",
    "gp_ucb_beta",
    "improvement_function",
    "knowledge_gradient",
    "log_expected_improvement",
    "log_improvement_function",
    "probability_of_feasibility",
    "thompson_sample",
    "DIFFERENCE_SETS",
    "METHOD_BIBD",
    "METHOD_GRAECO_LATIN",
    "BalancedIncompleteBlockDesign",
    "BibdAnova",
    "BibdCheck",
    "BibdParameters",
    "BibdPlan",
    "BibdRun",
    "ConstrainedMixtureDesign",
    "FaceCentroid",
    "GraecoLatinAnova",
    "GraecoLatinPlan",
    "MixtureFeasibility",
    "affine_plane_bibd",
    "all_subsets_bibd",
    "analyze_bibd",
    "analyze_bibd_plan",
    "analyze_graeco_latin_square",
    "audit_blocks_ext_randomization",
    "bibd_parameters",
    "check_bibd",
    "constrained_mixture_design",
    "constrained_mixture_feasibility",
    "cyclic_bibd",
    "difference_set_bibd",
    "extreme_vertices",
    "is_graeco_latin_square",
    "orthogonal_latin_squares",
    "randomized_bibd",
    "randomized_graeco_latin",
    "reproduce_blocks_ext_randomization",
    "run_sheet_csv",
    "run_sheet_markdown",
    "run_sheet_rows",
    "PlannedRun",
    "RunPlan",
    "order_level_correlation",
    "randomized_run_order",
    "standard_run_order",
    "AugmentedDesign",
    "Estimability",
    "Factor",
    "FractionalFactorial",
    "LenthResult",
    "MinimumAberration",
    "PB12_GENERATOR",
    "RandomizationTest",
    "ScheffeFit",
    "SplitPlotAnalysis",
    "SplitPlotEffect",
    "SplitPlotPlan",
    "TwoLevelEffects",
    "aberration_vector",
    "analyze_split_plot",
    "box_behnken",
    "central_composite",
    "check_estimability",
    "check_mixture",
    "column_randomization_test",
    "decode_rows",
    "definitive_screening",
    "effect_column",
    "fit_scheffe",
    "foldover",
    "foldover_design",
    "fractional_factorial",
    "full_factorial",
    "lenth_test",
    "minimum_aberration",
    "multiply_words",
    "paley_conference_matrix",
    "plackett_burman_12",
    "pseudo_components",
    "randomization_test",
    "randomize_rows",
    "randomized_split_plot",
    "scheffe_matrix",
    "scheffe_terms",
    "simplex_centroid",
    "simplex_lattice",
    "split_plot_randomization_test",
    "split_plot_reml",
    "two_level_effects",
    "AnovaPower",
    "GroupSequentialDesign",
    "PrecisionPlan",
    "ProportionSampleSize",
    "ShiftSampleSize",
    "anova_power",
    "design_effect",
    "effective_sample_size",
    "exact_binomial_power",
    "group_sequential_boundaries",
    "noncentral_f_sf",
    "normal_assurance",
    "proportion_sample_size",
    "sequential_crossing_probability",
    "shared_bias_sample_size",
    "shift_sample_size",
    "tost_power",
    "AssuranceSampleSize",
    "CriterionMonteCarlo",
    "NormalMeanPriors",
    "assurance_sample_size",
    "decision_loss_assurance",
    "decision_loss_sample_size",
    "monte_carlo_decision_loss_assurance",
    "monte_carlo_posterior_probability_assurance",
    "monte_carlo_unknown_variance_width_assurance",
    "posterior_probability_assurance",
    "posterior_probability_sample_size",
    "unknown_variance_width_assurance",
    "unknown_variance_width_sample_size",
    "width_assurance",
    "width_sample_size",
    "PlanningAssumption",
    "PlanningReport",
    "PlanningResult",
    "build_planning_report",
    "result_from_simulation",
    "AlphaSpendingDesign",
    "CostFrontierPoint",
    "CostOptimum",
    "CostPoint",
    "SimulatedPower",
    "alpha_spending_boundaries",
    "cluster_mean_variance",
    "cluster_treatment_power",
    "cost_by_replicates",
    "cost_precision_frontier",
    "obrien_fleming_spending",
    "optimal_cost_allocation",
    "optimal_replicates",
    "pocock_spending",
    "simulate_cluster_treatment_power",
    "simulate_variance_component_power",
    "variance_component_power",
    "ConfidenceSequence",
    "ConfidenceSequenceCoverage",
    "DropoutPower",
    "FutilityDesign",
    "OperatingCharacteristics",
    "anova_power_with_dropout",
    "cluster_power_with_dropout",
    "confidence_sequence_horizon_miscoverage",
    "futility_boundaries",
    "group_sequential_operating_characteristics",
    "normal_mixture_confidence_sequence",
    "normal_mixture_radius",
    "simulate_confidence_sequence_coverage",
    "tune_prior_count",
    "DiscriminationDesign",
    "DiscriminationModel",
    "DiscriminationScore",
    "PredictiveLaw",
    "QuantizedDiscrimination",
    "SelectionEstimate",
    "TCriterion",
    "best_discriminating_design",
    "constant_shift_divergence",
    "discrimination_score",
    "gaussian_selection_probability",
    "predictive_law",
    "quantized_discrimination",
    "simulate_correct_selection",
    "t_criterion",
    "METHOD_LATIN_SQUARE",
    "METHOD_RANDOMIZED_BLOCKS",
    "BlockRun",
    "ExperimentProtocol",
    "LatinSquareAnova",
    "LatinSquarePlan",
    "ProtocolFactor",
    "RandomizationRecord",
    "RandomizedBlockPlan",
    "analyze_latin_square",
    "audit_randomization",
    "cyclic_latin_square",
    "is_complete_block",
    "is_latin_square",
    "randomized_complete_block",
    "randomized_latin_square",
    "reproduce_randomization",
    "EProcess",
    "EProcessTypeIError",
    "MixtureDesignPrior",
    "MonteCarloAssurance",
    "SequentialPlan",
    "StudentTDesignPrior",
    "attach_sequential_plan",
    "mixture_assurance",
    "monte_carlo_assurance",
    "normal_mean_e_process",
    "normal_mixture_log_e_value",
    "sequential_plan",
    "sequential_plan_of",
    "simulate_e_process_type_i_error",
    "BettingSequence",
    "empirical_bernstein_bets",
    "empirical_bernstein_confidence_sequence",
    "empirical_bernstein_log_supermartingale",
    "gaussian_t_confidence_sequence",
    "gaussian_t_log_e_process",
    "gaussian_t_tuned_radius_factor",
    "gaussian_t_tuning_scale",
    "hedged_capital_confidence_sequence",
    "hedged_capital_log_process",
    "hoeffding_bets",
    "hoeffding_confidence_sequence",
    "BettingPlan",
    "attach_betting_plan",
    "betting_plan",
    "betting_plan_of",
    "run_betting_plan",
    "agrapa_bet",
    "grapa_bet",
    "wor_bets",
    "wor_conditional_mean",
    "wor_confidence_sequence",
    "wor_hedged_confidence_sequence",
    "wor_hedged_log_capital",
    "wor_log_capital",
    "wor_log_capital_from_bets",
    "BetSpec",
    "ConBoRun",
    "appendix_b_bets",
    "appendix_b_confidence_sequence",
    "appendix_b_log_capital",
    "conbo_confidence_sequence",
    "conbo_log_capital",
    "dkelly_log_capital",
    "gkelly_log_capital",
    "hgkelly_log_capital",
    "lbow_bet",
    "lbow_hindsight_bet",
    "lbow_log_lower_bound",
    "CarryoverBalance",
    "CrossoverDesign",
    "DesignScore",
    "FisherTraceEstimate",
    "MatrixFreeGaussianFisher",
    "ParameterGaussianModel",
    "gaussian_fisher_trace_term",
    "matrix_free_gaussian_fisher_information",
    "fixed_covariance_model",
    "rank_designs",
    "ArmaNoise",
    "InformationGap",
    "InputSpectrum",
    "TransferFunctionModel",
    "arma_input",
    "convergence_gaps",
    "multisine_frequency_sets",
    "multisine_input",
    "rank_input_spectra",
    "CrossoverFit",
    "FiniteField",
    "MolsCheck",
    "Resolvability",
    "affine_plane_from_mols",
    "analyze_crossover",
    "carryover_balance",
    "check_mols",
    "check_resolution",
    "finite_field",
    "graeco_latin_pair",
    "mols",
    "resolvability",
    "williams_design",
    "AliasedEffect",
    "AliasEffectTable",
    "FoldoverAliasing",
    "InterblockFit",
    "alias_effect_table",
    "combined_contrast_variance",
    "empirical_alias_sets",
    "foldover_aliasing",
    "interblock_analysis",
    "interblock_weights",
    "nist_label",
    "word_from_nist_label",
    "BinomialSequentialPlan",
    "FutilityPlan",
    "NormalSequentialPlan",
    "PlanRow",
    "SequentialDecision",
    "SequentialOutcome",
    "WaldApproximation",
    "binomial_sequential_decide",
    "binomial_sequential_exact",
    "binomial_sequential_plan",
    "binomial_wald_approximation",
    "conditional_power",
    "conditional_power_futility_boundaries",
    "normal_sequential_decide",
    "normal_sequential_exact",
    "normal_sequential_plan",
    "normal_wald_approximation",
    "one_sided_futility_plan",
    "sequential_plan_table",
    "ClassicalSplitPlotTest",
    "CrossoverCarryoverFit",
    "LagBalance",
    "SplitPlotEffectTest",
    "SplitPlotKRFit",
    "analyze_crossover_carryover",
    "analyze_split_plot_kr",
    "classical_split_plot_anova",
    "complete_permutation_design",
    "extra_period_design",
    "lag_balance",
    "BoundedMixtureCandidates",
    "BoundedScheffeFit",
    "FixedSubjectComparison",
    "GraecoLatinCount",
    "PseudoCoefficientMap",
    "RandomSubjectCrossoverFit",
    "analyze_crossover_random_subjects",
    "bounded_mixture_candidates",
    "compare_with_fixed_subject_ls",
    "count_graeco_latin_pairs",
    "enumerate_vertices_bruteforce",
    "fit_scheffe_bounded",
    "from_pseudo_components",
    "graeco_latin_direct_product",
    "graeco_latin_square",
    "prime_power_factors",
    "pseudo_coefficient_map",
    "subject_mean_spread",
    "to_pseudo_components",
    "CombinedIncompleteBlockFit",
    "GroupDivisibleCheck",
    "GroupDivisibleDesign",
    "GroupDivisibleEfficiency",
    "GroupDivisibleParameters",
    "IncompleteBlockStudy",
    "IntrablockFit",
    "analyze_ibd_combined",
    "analyze_ibd_intrablock",
    "check_group_divisible",
    "cyclic_group_divisible",
    "ibd_concurrence_matrix",
    "ibd_information_matrix",
    "ibd_recovery_study",
    "ibd_reml_objective",
    "transversal_group_divisible",
    "AssociationScheme",
    "SchemeCheck",
    "SchemeEigenspace",
    "ThreeClassCheck",
    "ThreeClassDesign",
    "ThreeClassEfficiency",
    "ThreeClassParameters",
    "check_scheme_eigenstructure",
    "check_three_class",
    "cubic_product_design",
    "cubic_scheme",
    "product_blocks",
    "rectangular_product_design",
    "rectangular_scheme",
    "scheme_axioms",
    "SplitPlotExchangeResult",
    "SplitPlotCriterionResult",
    "SplitSplitPlotFit",
    "ThreeStratumMeanSquares",
    "balanced_three_stratum_mean_squares",
    "model_term_exponents",
    "region_moment_matrix",
    "split_plot_a_criterion",
    "split_plot_criterion_exchange",
    "split_plot_i_criterion",
    "split_split_plot_d_criterion",
    "split_split_plot_gls",
    "split_split_plot_information",
    "SplitPlotEGCResult",
    "SplitPlotGMaximum",
    "SplitPlotGResult",
    "SplitSplitPlotExchangeResult",
    "region_grid",
    "split_plot_c_criterion",
    "split_plot_e_criterion",
    "split_plot_g_criterion",
    "split_split_plot_exchange",
    "split_plot_egc_exchange",
    "split_plot_egc_improve",
    "split_plot_g_maximum",
    "split_plot_coordinate_exchange",
    "split_plot_d_criterion",
    "split_plot_information",
    "split_plot_model_matrix",
    "GeneralizedWordLength",
    "ProjectionAberration",
    "HadamardSearch",
    "MixedWordLength",
    "column_subset_pattern",
    "hadamard_columns",
    "hadamard_matrix",
    "is_hadamard",
    "minimum_aberration_hadamard",
    "mixed_exact_pattern",
    "mixed_word_length_pattern",
    "orthonormal_contrasts",
    "compare_aberration",
    "generalized_word_length_pattern",
    "j_characteristic",
    "minimum_aberration_index",
    "projection_aberration_ranking",
    "GraecoLatinSearch",
    "MateSearch",
    "OrthogonalMateNotFound",
    "TransversalEnumeration",
    "enumerate_transversals",
    "find_orthogonal_mate",
    "graeco_latin_square_search",
    "latin_cycle_switch",
    "random_latin_square",
    "search_graeco_latin_square",
    "srp_confidence_sequence",
    "srp_grid_log_capital",
    "srp_log_capital",
    "srp_log_capital_from_rule",
    "srp_weights",
    "ClusterResponsePowerRun",
    "ClusterSummaryMoments",
    "cluster_summary_distribution",
    "cluster_summary_moments",
    "cluster_summary_power",
    "gaussian_limit_power",
    "simulate_cluster_response_power",
    "InformativeDropout",
    "InformativeDropoutRun",
    "RetainedSize",
    "expected_retained_size",
    "observation_probabilities",
    "simulate_informative_dropout_power",
    "MarDropout",
    "UnbalancedPowerRun",
    "simulate_unbalanced_mixed_power",
    "unbalanced_contrast_variance",
    "unbalanced_known_variance_power",
    "ArmVariance",
    "random_slope_contrast_variance",
    "random_slope_information",
    "random_slope_known_variance_power",
    "simulate_random_slope_power",
    "BernoulliExactCrossing",
    "OneSidedStudy",
    "UniversalProcess",
    "bernoulli_e_process",
    "bernoulli_exact_crossing",
    "bernoulli_log_e_process",
    "bernoulli_log_numerator",
    "one_sided_t_e_process",
    "one_sided_t_log_e_process",
    "simulate_bernoulli_study",
    "simulate_one_sided_t_study",
    "PoissonExactCrossing",
    "RateConfidenceSequence",
    "RateCoverageStudy",
    "RateStudy",
    "exponential_e_process",
    "exponential_log_e_process",
    "exponential_log_numerator",
    "poisson_e_process",
    "poisson_exact_crossing",
    "poisson_log_e_process",
    "poisson_log_numerator",
    "rate_confidence_sequence",
    "rate_log_grid",
    "simulate_rate_coverage",
    "simulate_rate_study",
    "UniversalTProcess",
    "UniversalTStudy",
    "predictable_normal_estimates",
    "simulate_universal_t_study",
    "universal_t_confidence_sequence",
    "universal_t_e_process",
    "universal_t_log_e_process",
    "universal_t_log_numerator",
    "LinearizedExperiment",
    "ReducedEigEstimate",
    "VarianceReductionRow",
    "VarianceReductionStudy",
    "linearize_experiment",
    "nested_eig_with_control",
    "variance_reduction_study",
    "HeteroscedasticDesign",
    "HeteroscedasticInformation",
    "HeteroscedasticModel",
    "best_heteroscedastic_design",
    "heteroscedastic_information",
    "heteroscedastic_log_density",
    "heteroscedastic_score",
    "noise_of_mean",
    "point_information",
    "simulate_readings",
    "Ar1Design",
    "ar1_covariance",
    "ar1_information",
    "ar1_precision",
    "best_ar1_ordering",
    "best_ar1_spacing",
    "BinLaw",
    "QuantizedDesign",
    "QuantizedInformation",
    "Quantizer",
    "best_dither_width",
    "best_quantized_design",
    "bin_probabilities",
    "quantized_information",
    "quantized_point_information",
    "quantized_score",
    "relative_information_loss",
    "simulate_quantized_readings",
    "subtractive_density",
    "IntervalLikelihood",
    "LogBinMass",
    "censored_log_likelihood",
    "code_log_bin_mass",
    "log_bin_mass",
    "quantizer_log_bin_mass",
    "truncated_log_likelihood",
    "ImportanceEigEstimate",
    "ImportanceReductionRow",
    "ImportanceReductionStudy",
    "InnerEvidence",
    "LaplaceProposal",
    "importance_evidence",
    "importance_reduction_study",
    "laplace_proposal",
    "nested_eig_importance",
    "prior_proposal",
    "GammaNbStudy",
    "gamma_rate_e_process",
    "gamma_rate_log_e_process",
    "gamma_rate_log_numerator",
    "negative_binomial_e_process",
    "negative_binomial_log_e_process",
    "negative_binomial_log_numerator",
    "simulate_gamma_nb_study",
    "SequentialStoppingResult",
    "sequential_bounded_mean",
]
