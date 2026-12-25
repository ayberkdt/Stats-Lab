"""Hand-written rows of the proof-to-code matrix.

Every record names one Lean theorem (or a small group of theorems of one file
that share a consumer) and states, in plain words, what the statement says,
which hypotheses it carries, which library function relates to it, which test
checks that function against a value the function did not produce, and what the
statement does not cover. ``tools/build_proof_matrix.py`` reads this table,
checks every name against the sources and writes
``docs/research/formal-verification/proof-to-code-matrix.json`` and ``.md``.

Fields of a record:

``theorem``
    Fully qualified Lean name, namespace included, as ``formal/AxiomAudit.lean``
    prints it (for example ``StatsLab.Wishart.thetaExcess_eq``).
``also``
    Further theorems of the same file covered by the same row.
``lean_file``
    Path of the Lean source.
``claim``
    One sentence in plain words.
``hypotheses``
    The hypotheses of the Lean statement, in words.
``adr``
    Decision records that mention the statement.
``equation``
    Key of the equation registry for the consumer, or ``None``.
``consumer``
    ``{"file": ..., "name": ...}`` of the library function or class (a dotted
    ``Class.method`` is allowed), or ``None`` when no library code consumes the
    statement.
``relation``
    How the library relates to the statement (``RELATIONS`` in the builder).
``tests``
    Tests that check the consumer against a value the consumer did not
    produce (closed form, exact rational, stored external reference, another
    implementation). Empty when there is none.
``gap``
    Known gaps, from the fixed vocabulary of the builder.
``note``
    Optional single sentence.

References:
    [REF-PYTHON-AST]. No mathematical equation is evaluated.

"""

from __future__ import annotations

from typing import Any

LEAN = "formal/StatsLabFormal/"
REAL = "real arithmetic, not floating point"
APPROX = "approximation or truncation not covered"
CONV = "algorithm convergence not covered"
MODEL = "model validity not covered"
HYP = "hypothesis not checked at run time"
NARROW = "statement narrower than the documented claim"
NONE = "none identified"

SAME = "same formula evaluated in floating point"
ALGEBRA = "algebraic identity behind the implementation"
CONSTANTS = "property of the stored constants"
DOCS = "bound used in documentation only"
NO_CONSUMER = "no consumer"


def _c(file: str, name: str) -> dict[str, str]:
    """Return a consumer or test locator.

    Args:
        file: Repository-relative path.
        name: Function, class or ``Class.method`` name.

    Returns:
        The locator dictionary.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    return {"file": file, "name": name}


def _r(
    theorem: str,
    lean: str,
    claim: str,
    hypotheses: list[str],
    adr: list[int],
    consumer: dict[str, str] | None,
    relation: str,
    gap: list[str],
    *,
    equation: str | None = None,
    tests: list[dict[str, str]] | None = None,
    also: list[str] | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Build one record.

    Args:
        theorem: Fully qualified Lean name.
        lean: File name below ``formal/StatsLabFormal/``.
        claim: One sentence.
        hypotheses: Hypotheses of the Lean statement in words.
        adr: Decision record numbers.
        consumer: Locator of the consuming code, or ``None``.
        relation: One of the relations of the builder.
        gap: Known gaps.
        equation: Equation registry key of the consumer.
        tests: Independent tests of the consumer.
        also: Further theorems of the same file in the same row.
        note: Optional sentence.

    Returns:
        The record dictionary.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    record: dict[str, Any] = {
        "theorem": theorem,
        "lean_file": LEAN + lean,
        "claim": claim,
        "hypotheses": hypotheses,
        "adr": adr,
        "equation": equation,
        "consumer": consumer,
        "relation": relation,
        "tests": tests or [],
        "gap": gap,
    }
    if also:
        record["also"] = also
    if note:
        record["note"] = note
    return record


# Library locations -----------------------------------------------------------
SRC = "src/uncertis/"
NINTH = _c(SRC + "measurement/estimation/cubature_ninth_degree.py", "ninth_degree_rule")
NINTH_MOMENT = _c(
    SRC + "measurement/estimation/cubature_ninth_degree.py", "_gaussian_moment"
)
POS_FILE = SRC + "measurement/estimation/positive_cubature.py"
POS_MIN = _c(POS_FILE, "positive_rule_min_support")
POS_RULE = _c(POS_FILE, "positive_gaussian_rule")
WISHART = _c(
    SRC + "measurement/design/metrology/unknown_covariance.py",
    "wishart_noise_information_gain",
)
DISC = _c(SRC + "stats/multivariate/ball_probability.py", "maximum_disc_probability")
TEST_DIR = SRC + "stats/inference/testing/"
BETTING = _c(TEST_DIR + "anytime_valid.py", "betting_confidence_sequence")
EBH = _c(TEST_DIR + "anytime_valid.py", "e_benjamini_hochberg")
PPI_MEAN = _c(TEST_DIR + "prediction_powered.py", "prediction_powered_mean")
PPI_WEIGHT = _c(TEST_DIR + "prediction_powered.py", "prediction_powered_weight")
QUANTILE = _c(
    SRC + "measurement/inference/posterior_quantile_sensitivity.py",
    "quantile_sensitivity",
)
KALMAN = _c(SRC + "inverse/filtering/kalman.py", "kalman_update")
FUSION = SRC + "measurement/estimation/fusion.py"
RW_STEADY = _c(FUSION, "random_walk_steady_state")
RW_RICCATI = _c(FUSION, "random_walk_riccati")
SUCCESS_RUN = _c(SRC + "engineering/reliability/data.py", "success_run_sample_size")
ZERO_FAILURE = _c(
    SRC + "stats/inference/testing/confidence.py", "zero_failure_sample_size"
)
GUM = _c(SRC + "uq/gum/propagation.py", "propagate_gum")
BUDGET = SRC + "uq/gum/budget.py"
BUDGET_COMBINED = _c(BUDGET, "UncertaintyBudget.combined_standard_uncertainty")
BUDGET_RSS = _c(BUDGET, "UncertaintyBudget.root_sum_square")
BUDGET_WORST = _c(BUDGET, "UncertaintyBudget.worst_case_sum")
FORM = _c(SRC + "engineering/reliability/model_based.py", "form_hlrf")
CHANCE_FILE = SRC + "engineering/reliability/chance_constraints.py"
CHANCE_NORMAL = _c(CHANCE_FILE, "normal_linear_chance_margin")
CHANCE_FREE = _c(CHANCE_FILE, "distribution_free_chance_margin")
ROBUST_FILE = SRC + "engineering/reliability/robust.py"
ROBUST_SUPPORT = _c(ROBUST_FILE, "robust_affine_support")
IMPORTANCE = _c(
    SRC + "measurement/design/metrology/variance_reduction.py",
    "importance_sampling_normal_mean",
)
ASCENT = SRC + "engineering/aerospace/ascent.py"
DELTA_V = _c(ASCENT, "rocket_equation_delta_v")
BURN = _c(ASCENT, "vertical_burn_closed_form")
ELEMENTS = _c(ASCENT, "orbital_elements")
COAST = _c(ASCENT, "coast_arc")
SMA_GRADIENT = _c(
    SRC + "engineering/aerospace/orbit_uncertainty.py", "semi_major_axis_gradient"
)
REMAINDER = SRC + "inverse/filtering/remainder_robust.py"
ROBUST_GAIN = _c(REMAINDER, "remainder_robust_gain")
ROBUST_UPDATE = _c(REMAINDER, "remainder_robust_update")
AVOID = SRC + "engineering/aerospace/avoidance_timing.py"
AVOID_CORRECTION = _c(AVOID, "avoidance_correction")
AVOID_TIME = _c(AVOID, "avoidance_decision_time")
HOVER = SRC + "engineering/aerospace/hover_gain.py"
HOVER_BUDGET = _c(HOVER, "hover_gain_budget")
HOVER_FEEDBACK = _c(HOVER, "hover_feedback")
SKBOUND = SRC + "engineering/aerospace/station_keeping_bounds.py"
SKBOUND_ORBIT = _c(SKBOUND, "orbit_correction_bounds")
SKBOUND_ACCURACY = _c(SKBOUND, "accurate_correction_rate")
SKBOUND_SPIRAL = _c(SKBOUND, "spiral_correction_rate")
SKCERT = SRC + "engineering/aerospace/station_keeping_certificate.py"
SKCERT_FLOOR = _c(SKCERT, "certified_fuel_floor")
SKCERT_FINITE = _c(SKCERT, "finite_time_fuel_floor")
SKIMP_RULE = _c(
    SRC + "engineering/aerospace/station_keeping_impulses.py",
    "limited_correction_rate",
)
SKFLOOR = SRC + "engineering/aerospace/station_keeping_floor.py"
SKFLOOR_ERROR = _c(SKFLOOR, "unstable_deviation_error")
SKFLOOR_RATE = _c(SKFLOOR, "least_correction_rate")
VTARGET = SRC + "engineering/aerospace/velocity_targeting.py"
VTARGET_RULE = _c(VTARGET, "velocity_only_correction")
VTARGET_ERROR = _c(VTARGET, "velocity_only_hold_error")
VHOLD = SRC + "engineering/aerospace/velocity_hold.py"
VHOLD_LIMIT = _c(VHOLD, "velocity_hold_limit")
VHOLD_FEEDBACK = _c(VHOLD, "velocity_hold_feedback")
VHOLD_POSITION = _c(VHOLD, "one_axis_position_gain")
RELEQ = SRC + "engineering/aerospace/relative_equilibria.py"
EQUILIBRIUM_MODES = _c(RELEQ, "rotating_equilibrium_modes")
FREQUENCY_SUM = _c(RELEQ, "frequency_square_sum")
CORR = SRC + "engineering/aerospace/correction_timing.py"
CORRECTION_RATE = _c(CORR, "correction_rate")
OPTIMAL_INTERVAL = _c(CORR, "optimal_correction_interval")
FILTERED_RATE = _c(CORR, "filtered_correction_rate")
INERTIA = SRC + "inverse/identification/inertia.py"
SIMULATE_RATES = _c(INERTIA, "simulate_rates")
ENTRY = SRC + "engineering/aerospace/entry.py"
AE_SPEED = _c(ENTRY, "AllenEggersEntry.speed")
AE_PEAK = _c(ENTRY, "AllenEggersEntry.peak_deceleration")
AE_PEAK_ALT = _c(ENTRY, "AllenEggersEntry.peak_deceleration_altitude")
AE_PEAK_HEAT = _c(ENTRY, "AllenEggersEntry.peak_heat_flux")

# Tests whose expected values do not come from the consumer -----------------------
T = "tests/"
T_CUB9_MONO = _c(
    T + "test_measurement_cubature9.py",
    "Wp11pDegreeNineRule.test_wp11p_every_monomial_up_to_degree_nine_n1_to_6",
)
T_CUB9_DEG10 = _c(
    T + "test_measurement_cubature9.py",
    "Wp11pDegreeNineRule.test_wp11p_not_exact_at_degree_ten",
)
T_CUB9_GH = _c(
    T + "test_measurement_cubature9.py",
    "Wp11pDegreeNineRule.test_wp11p_one_dimension_is_five_point_gauss_hermite",
)
T_POS_MONO = _c(
    T + "test_measurement_positive_cubature.py",
    "TestRules.test_all_monomials_small_dimensions",
)
T_POS_COUNT = _c(
    T + "test_measurement_positive_cubature.py",
    "TestRules.test_point_counts_degree_five",
)
T_POS_WEIGHTS = _c(
    T + "test_measurement_positive_cubature.py",
    "TestRules.test_weights_positive_and_normalized",
)
T_POS_SUPPORT = _c(
    T + "test_measurement_positive_cubature.py", "TestSupportBound.test_values"
)
T_WISH_RATE = _c(
    T + "test_design_wishart_goal.py",
    "WishartGainTests.test_excess_over_known_noise_has_the_stated_rate",
)
T_WISH_MC = _c(
    T + "test_design_wishart_goal.py",
    "WishartSimulationTests.test_gains_about_sigma_and_b_sigma_by_simulation",
)
T_DISC_CLOSED = _c(
    T + "test_ball_probability.py",
    "SmallDiscAndDilutionTests.test_maximum_over_scale_matches_the_closed_form_for_a_small_disc",
)
T_EBH_ENUM = _c(
    T + "test_anytime_valid_inference.py",
    "EBenjaminiHochbergTests.test_fdr_bound_by_enumeration",
)
T_EBH_ATTAINED = _c(
    T + "test_anytime_valid_inference.py",
    "EBenjaminiHochbergTests.test_fdr_bound_is_attained_under_perfect_dependence",
)
T_PPI_TUNED = _c(
    T + "test_prediction_powered_inference.py",
    "PredictionPoweredMeanTests.test_tuned_weight_minimizes_the_estimated_variance",
)
T_PPI_WEIGHT = _c(
    T + "test_prediction_powered_inference.py",
    "VarianceFormulaTests.test_optimal_weight_minimizes_the_variance",
)
T_QS_TILT = _c(
    T + "test_measurement_quantile_sensitivity.py",
    "NormalModelTests.test_exponential_tilt_shifts_every_quantile_by_the_variance",
)
T_QS_GAMMA = _c(
    T + "test_measurement_quantile_sensitivity.py",
    "GammaPosteriorTests.test_quantile_derivatives_match_exact_central_differences",
)
T_KF_BATCH = _c(
    T + "test_uq7_filtering.py",
    "KalmanFilterTests.test_filter_and_smoother_equal_batch_gaussian_conditioning",
)
T_KF_GAIN = _c(
    T + "test_uq7_filtering.py", "KalmanFilterTests.test_controls_shift_the_prediction"
)
T_RW_CLOSED = _c(
    T + "test_measurement_fusion.py",
    "KalmanBaselineTests.test_fx_11_kf_steady_closed_form",
)
T_RW_RICCATI = _c(
    T + "test_measurement_fusion.py",
    "KalmanBaselineTests.test_fx_11_kf_steady_riccati_agrees",
)
T_SUCCESS = _c(
    T + "test_reliability_data_allocation.py", "DemonstrationTests.test_success_run"
)
T_ZERO_EXACT = _c(
    T + "test_robust_counterparts.py",
    "ZeroFailureTests.test_mi58_threshold_exact_integer_arithmetic",
)
T_ZERO_CP = _c(
    T + "test_robust_counterparts.py",
    "ZeroFailureTests.test_mi58_clopper_pearson_bound_at_the_threshold",
)
T_ZERO_KNOWN = _c(
    T + "test_robust_counterparts.py",
    "ZeroFailureTests.test_known_success_run_values_and_agreement_with_the_reliability_count",
)
T_GUM_H2 = _c(
    T + "test_uq_gum.py",
    "FirstOrderPropagationTests.test_fx_03_gum_h2_correlated_inputs",
)
T_BUD_LINEAR = _c(
    T + "test_uncertainty_budget.py",
    "LawOfPropagationTests.test_linear_model_independent",
)
T_BUD_TWO = _c(
    T + "test_uncertainty_budget.py",
    "LawOfPropagationTests.test_two_term_correlation_closed_form",
)
T_BUD_LINK = _c(
    T + "test_uncertainty_budget.py",
    "CombinationRuleTests.test_link_budget_hand_values",
)
T_FORM_LINEAR = _c(
    T + "test_model_reliability.py",
    "FORMTests.test_linear_correlated_gaussian_is_exact",
)
T_FORM_LOGNORMAL = _c(
    T + "test_model_reliability.py",
    "FORMTests.test_lognormal_correlated_margin_is_exact",
)
T_CHANCE_NORMAL = _c(
    T + "test_robust_counterparts.py", "GaussianChanceMarginTests.test_mi54_values"
)
T_CANTELLI_TWO_POINT = _c(
    T + "test_chance_constraints_and_rbdo.py",
    "DeterministicEquivalentTests.test_cantelli_is_attained_by_a_two_point_law",
)
T_CANTELLI_UNIFORM = _c(
    T + "test_chance_constraints_and_rbdo.py",
    "DeterministicEquivalentTests.test_distribution_free_guarantee_holds_for_other_laws",
)
T_ROBUST_ELLIPSOID = _c(
    T + "test_robust_counterparts.py",
    "EllipsoidTests.test_mi53_ellipsoid_worst_case_exact",
)
T_ROBUST_ANGLE = _c(
    T + "test_robust_counterparts.py",
    "EllipsoidTests.test_general_ellipsoid_matches_an_angle_scan",
)
T_ROBUST_BOX = _c(
    T + "test_robust_counterparts.py",
    "BoxTests.test_random_boxes_match_vertex_enumeration_exactly",
)
T_IS_WEIGHT = _c(
    T + "test_measurement_research_reduction.py",
    "ImportanceSamplingTests.test_weight_is_the_density_ratio",
)
T_IS_UNBIASED = _c(
    T + "test_measurement_research_reduction.py",
    "ImportanceSamplingTests.test_plain_form_unbiased_and_weights_average_one",
)
T_IS_SECOND = _c(
    T + "test_measurement_research_reduction.py",
    "ImportanceSamplingTests.test_effective_sample_size_two_routes_and_second_moment",
)
T_DELTA_V = _c(
    T + "test_aerospace_ascent.py", "VacuumBurnTests.test_rocket_equation_helpers"
)
T_BURN = _c(
    T + "test_aerospace_ascent.py",
    "VacuumBurnTests.test_matches_closed_form_in_uniform_gravity",
)
T_COAST = _c(
    T + "test_aerospace_ascent.py",
    "OrbitTests.test_energy_and_momentum_conserved_in_coast",
)
T_ECC_NEAR_CIRCULAR = _c(
    T + "test_aerospace_ascent.py",
    "OrbitTests.test_eccentricity_accurate_near_circular",
)
T_ELEMENTS_ELLIPTIC = _c(
    T + "test_aerospace_ascent.py", "OrbitTests.test_elliptic_perigee_state"
)
T_ELEMENTS_CIRCULAR = _c(
    T + "test_aerospace_ascent.py", "OrbitTests.test_circular_state"
)
T_ELEMENTS_UNBOUND = _c(
    T + "test_aerospace_ascent.py", "OrbitTests.test_unbound_and_degenerate_states"
)
T_ROBUST_GRID = _c(
    T + "test_filtering_remainder_robust.py",
    "GainTests.test_no_gain_on_a_grid_is_better",
)
T_ROBUST_ADVERSARY = _c(
    T + "test_filtering_remainder_robust.py",
    "UpdateTests.test_bound_holds_in_every_direction_for_adversarial_remainders",
)
T_AVOID_MC = _c(
    T + "test_aerospace_avoidance_timing.py",
    "ExpectedCorrectionTests.test_monte_carlo_of_a_uniform_miss_distance",
)
T_AVOID_GRID = _c(
    T + "test_aerospace_avoidance_timing.py",
    "DecisionTimeTests.test_no_time_on_a_grid_costs_less",
)
T_AVOID_WRONG = _c(
    T + "test_aerospace_avoidance_timing.py",
    "DecisionTimeTests.test_wrong_time_costs_the_stated_factor",
)
T_HOVER_RANDOM = _c(
    T + "test_aerospace_hover_gain.py",
    "BudgetTests.test_no_random_dissipative_feedback_beats_the_budget",
)
T_HOVER_TRACE = _c(
    T + "test_aerospace_hover_gain.py",
    "FeedbackTests.test_trace_equals_the_budget_for_every_field",
)
T_HOVER_DAMPING = _c(
    T + "test_aerospace_hover_gain.py",
    "BudgetTests.test_damping_alone_never_holds_a_vacuum_point",
)
T_SKBOUND_SCALE = _c(
    T + "test_aerospace_station_keeping_bounds.py",
    "OrbitBoundsTests.test_a_scaled_deviation_changes_nothing",
)
T_SKBOUND_LEAST = _c(
    T + "test_aerospace_station_keeping_bounds.py",
    "OrbitBoundsTests.test_bounds_hold_the_least_cost_of_an_obstacle_problem",
)
T_SKBOUND_SHORT = _c(
    T + "test_aerospace_station_keeping_bounds.py",
    "OrbitBoundsTests.test_short_period_needs_the_largest_response_only",
)
T_SKBOUND_ACCURACY = _c(
    T + "test_aerospace_station_keeping_bounds.py",
    "AccuracyTests.test_no_other_rule_is_better",
)
T_SKBOUND_SPIRAL = _c(
    T + "test_aerospace_station_keeping_bounds.py",
    "SpiralTests.test_certificate",
)
SKFIX_CHECKED = _c("benchmarks/station_keeping_periodic_impulses.py", "checked")
SKFIX_CHECK = _c("benchmarks/station_keeping_verified_orbit.py", "check")
SKFIX_FLOOR = _c("benchmarks/station_keeping_frontier.py", "Floor.step")
SKFIX_ACROSS = _c("benchmarks/station_keeping_fair.py", "rule")
T_SKFIX = T + "test_station_keeping_fixes.py"
T_SKFIX_FLIGHT = _c(T_SKFIX, "test_floor_recursion_and_flight_agree")
T_SKFIX_TWO = _c(T_SKFIX, "test_two_recursions_agree")
T_SKFIX_DUAL = _c(T_SKFIX, "test_dual_price_bounds_a_known_rule")
T_SKFIX_ACROSS = _c(T_SKFIX, "test_part_across_keeps_neutral_coordinates_bounded")
T_SKCERT_KNOWN = _c(
    T + "test_aerospace_station_keeping_certificate.py",
    "CertificateTests.test_bounds_enclose_the_known_least_fuel",
)
T_SKCERT_PEAK = _c(
    T + "test_aerospace_station_keeping_certificate.py",
    "CertificateTests.test_a_peak_between_two_times_is_seen",
)
T_SKCERT_FINITE = _c(
    T + "test_aerospace_station_keeping_certificate.py",
    "FiniteTimeTests.test_simulated_missions_stay_above",
)
T_SKIMP_WINDOW = _c(
    T + "test_aerospace_station_keeping_impulses.py",
    "LimitedCorrectionTests.test_other_windows_cost_more",
)
T_SKIMP_PROGRAMME = _c(
    T + "test_aerospace_station_keeping_impulses.py",
    "LimitedCorrectionTests.test_dynamic_programme_over_all_rules",
)
T_SKFLOOR_BEST = _c(
    T + "test_aerospace_station_keeping_floor.py",
    "CorrectionRateTests.test_no_band_beats_the_best_one",
)
T_SKFLOOR_RULES = _c(
    T + "test_aerospace_station_keeping_floor.py",
    "CorrectionRateTests.test_other_rules_need_more",
)
T_SKFLOOR_ERROR = _c(
    T + "test_aerospace_station_keeping_floor.py",
    "DeviationErrorTests.test_all_noises_satisfy_the_variance_equation",
)
T_SKFLOOR_SENSOR = _c(
    T + "test_aerospace_station_keeping_floor.py",
    "DeviationErrorTests.test_velocity_counts_as_position_over_the_growth_rate",
)
T_VTARGET_RULE = _c(
    T + "test_aerospace_velocity_targeting.py",
    "CorrectionTests.test_random_fields_with_and_without_a_constant_gain",
)
T_VTARGET_UNSEEN = _c(
    T + "test_aerospace_velocity_targeting.py",
    "CorrectionTests.test_unseen_deviation_is_refused",
)
T_VTARGET_BEST = _c(
    T + "test_aerospace_velocity_targeting.py",
    "HoldErrorTests.test_no_coast_time_beats_the_best_one",
)
T_VHOLD_LIMIT = _c(
    T + "test_aerospace_velocity_hold.py",
    "LimitTests.test_no_random_velocity_gain_beats_the_limit",
)
T_VHOLD_RATE = _c(
    T + "test_aerospace_velocity_hold.py",
    "FeedbackTests.test_slowest_mode_has_the_requested_rate",
)
T_VHOLD_POSITION = _c(
    T + "test_aerospace_velocity_hold.py",
    "PositionGainTests.test_smaller_gains_leave_a_growing_mode",
)
T_VHOLD_SPHERE = _c(
    T + "test_aerospace_velocity_hold.py",
    "LimitTests.test_rotating_sphere",
)
T_MODES_DET = _c(
    T + "test_aerospace_relative_equilibria.py",
    "ModeTests.test_random_fields_solve_the_characteristic_equation",
)
T_BENNU = _c(
    T + "test_aerospace_relative_equilibria.py",
    "SumRuleTests.test_bennu_published_periods_obey_the_sum_rule",
)
T_CORR_MC = _c(
    T + "test_aerospace_correction_timing.py",
    "CorrectionRateTests.test_matches_simulation",
)
T_CORR_GRID = _c(
    T + "test_aerospace_correction_timing.py",
    "OptimalIntervalTests.test_matches_grid_search",
)
T_CORR_WINDOW = _c(
    T + "test_aerospace_correction_timing.py",
    "OptimalIntervalTests.test_window_and_two_percent_rule",
)
T_CORR_FILTER = _c(
    T + "test_aerospace_correction_timing.py",
    "FilteredRateTests.test_matches_iterated_filter_variance",
)
T_SMA_FD = _c(
    T + "test_aerospace_orbit_uncertainty.py",
    "SemiMajorAxisGradientTests.test_matches_central_differences",
)
T_SMA_CIRCULAR = _c(
    T + "test_aerospace_orbit_uncertainty.py",
    "SemiMajorAxisGradientTests.test_circular_orbit_gradient_is_along_velocity_and_radius",
)
T_EULER_CLOSED = _c(
    T + "test_inertia_identification.py",
    "EulerIntegratorTests.test_axisymmetric_closed_form",
)
T_EULER_INVARIANTS = _c(
    T + "test_inertia_identification.py",
    "EulerIntegratorTests.test_torque_free_invariants_and_order",
)
T_AE_PEAK_IDENTITIES = _c(
    T + "test_aerospace_entry.py", "AllenEggersTests.test_peak_identities"
)
T_AE_SCAN = _c(
    T + "test_aerospace_entry.py", "AllenEggersTests.test_peaks_are_maxima_on_a_scan"
)
T_AE_CLOSED = _c(
    T + "test_aerospace_entry.py",
    "IntegratorAgainstClosedFormTests.test_idealised_run_reproduces_the_closed_form",
)
T_AE_BETA = _c(
    T + "test_aerospace_entry.py",
    "ModelIdentityTests.test_peak_load_is_independent_of_the_ballistic_coefficient",
)

RECORDS: list[dict[str, Any]] = [
    # BettingConfidenceSequence ---------------------------------------------------
    _r(
        "StatsLab.Betting.upCapital_antitoneOn",
        "BettingConfidenceSequence.lean",
        "The betting capital against a candidate mean is non-increasing in the up "
        "direction and non-decreasing in the down direction.",
        [
            "bet sizes are non-negative and do not depend on the candidate mean",
            "the cap constant c satisfies 0 <= c < 1",
            "observations are non-negative (up capital) or at most 1 (down capital)",
        ],
        [119],
        BETTING,
        ALGEBRA,
        [REAL, APPROX],
        equation="EQ-INF-CS-002",
        also=["StatsLab.Betting.downCapital_monotoneOn"],
        note="The module accumulates log1p terms in floating point; a capital "
        "within rounding of the rejection boundary can be classified "
        "differently.",
    ),
    _r(
        "StatsLab.Betting.confidenceSet_ordConnected",
        "BettingConfidenceSequence.lean",
        "The set of means not rejected by the hedged capital is an interval, and a "
        "grid interval built from rejected endpoints contains it.",
        [
            "the hedged weight theta lies in [0, 1]",
            "the two capitals are monotone on [0, 1] as in the previous row",
            "the grid endpoints are 0 or 1, or grid points rejected by the "
            "matching capital",
        ],
        [119],
        BETTING,
        ALGEBRA,
        [REAL, MODEL, NARROW],
        equation="EQ-INF-CS-002",
        also=["StatsLab.Betting.hedged_sequence_valid"],
        note="Despite the name, 'valid' means interval plus containment; coverage "
        "under the null (Ville's inequality) is not formalised. The tests "
        "compare the sequence with the pointwise test of the same module, so "
        "no independent value is listed.",
    ),
    _r(
        "StatsLab.Betting.confidenceSet_subset_Icc",
        "BettingConfidenceSequence.lean",
        "A mean rejected by the up capital bounds the confidence set from the "
        "left, and a mean rejected by the down capital bounds it from the right.",
        [
            "the capitals are monotone on [0, 1]",
            "the rejected point lies in [0, 1] and satisfies 1/alpha <= theta * "
            "capital",
        ],
        [119],
        BETTING,
        ALGEBRA,
        [REAL, MODEL],
        equation="EQ-INF-CS-002",
        also=[
            "StatsLab.Betting.lt_of_rejected_up",
            "StatsLab.Betting.gt_of_rejected_down",
        ],
    ),
    # e-values and PPI --------------------------------------------------------------
    _r(
        "StatsLab.EValues.fdp_le_of_selfConsistent",
        "EValuesAndPPI.lean",
        "For any rejection set whose members satisfy the self-consistency "
        "threshold, the false discovery proportion is at most alpha/K times the "
        "sum of the null e-values.",
        [
            "e-values are non-negative",
            "alpha > 0",
            "every rejected index i has e_i >= K/(alpha |R|)",
        ],
        [119],
        EBH,
        ALGEBRA,
        [REAL],
        equation="EQ-INF-EVAL-004",
        tests=[T_EBH_ENUM],
    ),
    _r(
        "StatsLab.EValues.fdr_le_of_selfConsistent",
        "EValuesAndPPI.lean",
        "With null e-values of expectation at most 1, a self-consistent rejection "
        "set has false discovery rate at most alpha |H0| / K under any dependence.",
        [
            "probability space with integrable, non-negative e-values",
            "each null e-value has expectation at most 1",
            "the rejection set is self-consistent at every outcome",
        ],
        [119],
        EBH,
        ALGEBRA,
        [REAL, HYP],
        equation="EQ-INF-EVAL-004",
        tests=[T_EBH_ENUM, T_EBH_ATTAINED],
        note="Measurability of the rejection set is not assumed, so for a "
        "non-measurable set the Lean integral is zero and the statement says "
        "nothing about a true expectation.",
    ),
    _r(
        "StatsLab.PredictionPowered.tuned_weight_minimizes",
        "EValuesAndPPI.lean",
        "The tuned weight minimises the reported variance estimate of the "
        "prediction-powered mean, and the clip at zero never acts.",
        [
            "n > 0 and N > 0",
            "sample variances vy, vf, vb are non-negative",
            "the covariance satisfies cv^2 <= vy * vf",
        ],
        [119],
        PPI_MEAN,
        SAME,
        [REAL, MODEL],
        equation="EQ-INF-PPI-003",
        tests=[T_PPI_TUNED],
        note="The statement is about the estimated variance the module reports, "
        "not the true sampling variance of the estimator.",
    ),
    _r(
        "StatsLab.PredictionPowered.population_variance_ratio",
        "EValuesAndPPI.lean",
        "At the population-optimal weight the variance equals sy/n times one minus "
        "the squared correlation divided by one plus n/N.",
        [
            "population variances sy and sf are positive",
            "n > 0 and N > 0",
        ],
        [119],
        PPI_WEIGHT,
        ALGEBRA,
        [REAL],
        equation="EQ-INF-PPI-003",
        tests=[T_PPI_WEIGHT],
    ),
    # QuantileSensitivity -----------------------------------------------------------
    _r(
        "StatsLab.Quantile.quantile_deriv",
        "QuantileSensitivity.lean",
        "If F_eps(q_eps) = p near eps = 0, the quantile derivative equals minus "
        "the eps-partial of F over its x-partial.",
        [
            "F is Frechet differentiable at (0, q0) with partials a (in eps) and b "
            "(in x)",
            "the quantile path q is differentiable at 0",
            "F(eps, q(eps)) = p for eps near 0",
            "b is not zero",
        ],
        [334],
        QUANTILE,
        ALGEBRA,
        [REAL, APPROX, HYP],
        equation="EQ-MEAS-FUS-150",
        tests=[T_QS_TILT, T_QS_GAMMA],
        note="The library estimates the two partials from weighted draws and a "
        "kernel density estimate; that estimate is not covered.",
    ),
    _r(
        "StatsLab.Quantile.normal_tilt_quantile_deriv",
        "QuantileSensitivity.lean",
        "The map eps -> m + eps v + sqrt(v) z has derivative v at 0.",
        ["m, v and z are real numbers"],
        [334],
        QUANTILE,
        ALGEBRA,
        [REAL],
        equation="EQ-MEAS-FUS-150",
        tests=[T_QS_TILT],
        note="This is the derivative of an affine map; it records the closed form "
        "that a test uses as reference and says nothing about a posterior.",
    ),
    # DiscMaximum -------------------------------------------------------------------
    _r(
        "StatsLab.Disc.dilate_combination",
        "DiscMaximum.lean",
        "For a convex set K and non-negative scales, a convex combination of two "
        "dilations of K is the dilation by the combined scale.",
        [
            "K is convex",
            "both scales are non-negative",
            "the combination weight lies in [0, 1]",
        ],
        [140],
        DISC,
        DOCS,
        [REAL, NARROW],
        equation="EQ-MVN-DILUTION-001",
        note="One step of a paper argument for log-concavity of the probability in "
        "the scale; the Prekopa-Leindler step is not formalised.",
    ),
    _r(
        "StatsLab.Disc.unique_maximizer_of_logConcave",
        "DiscMaximum.lean",
        "A positive function with concave logarithm that is constant on no "
        "interval has at most one maximiser on the positive half line.",
        [
            "the function is positive on (0, inf)",
            "its logarithm is concave there",
            "it is not constant on any interval [a, b]",
        ],
        [140],
        DISC,
        DOCS,
        [REAL, NARROW, CONV, HYP],
        equation="EQ-MVN-DILUTION-001",
        tests=[T_DISC_CLOSED],
        also=["StatsLab.Disc.unique_maximizer_scaled"],
        note="Log-concavity and non-constancy of the disc probability are "
        "hypotheses here and are proved only on paper, so uniqueness of the "
        "library's maximiser is not a Lean theorem; the listed test checks "
        "the maximum value for an isotropic covariance, not uniqueness.",
    ),
    # CubaturePlane -----------------------------------------------------------------
    _r(
        "StatsLab.Cubature.plane21_exact",
        "CubaturePlane.lean",
        "A planar 21-point rule built from five symmetric orbits is exact to "
        "degree 9 for the standard normal if nine reduced moment equations hold.",
        [
            "nine reduced equations E(k, l) = gm(2k) gm(2l) for l <= k and k + l <= 4",
            "no sign condition on the weights",
        ],
        [319],
        NINTH,
        ALGEBRA,
        [REAL],
        equation="EQ-MEAS-FUS-130",
        tests=[T_CUB9_MONO],
        note="The library's two-dimensional rule has the same nine moment classes; "
        "the Lean rule has orbit structure fixed in advance and the library "
        "solves its own equations.",
    ),
    _r(
        "StatsLab.Cubature.T6.exact",
        "CubaturePlane.lean",
        "A 21-point rule with weights and radii in Q(sqrt 33, sqrt 3) is exact to "
        "degree 9, has positive weights and is not exact in degree 10.",
        ["closed-form real numbers; no further hypotheses"],
        [319],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Cubature.T6.weights_pos",
            "StatsLab.Cubature.T6.not_exact_deg10",
        ],
        note="This rule is a result of the formal note; the library stores no "
        "21-point rule.",
    ),
    _r(
        "StatsLab.Cubature.S20.exact",
        "CubaturePlane.lean",
        "The closed form of the stored 20-point rule is exact to degree 9, has "
        "positive weights and is not exact in degree 10.",
        ["closed-form real numbers; no further hypotheses"],
        [319],
        NINTH,
        CONSTANTS,
        [REAL, APPROX],
        equation="EQ-MEAS-FUS-130",
        tests=[T_CUB9_MONO, T_CUB9_DEG10],
        also=[
            "StatsLab.Cubature.S20.weights_pos",
            "StatsLab.Cubature.S20.not_exact_deg10",
            "StatsLab.Cubature.S20.rule_eq_twenty",
        ],
        note="Lean proves the closed form; that the stored floats equal it to 12 "
        "digits is checked by a script outside the test suite, not by Lean.",
    ),
    _r(
        "StatsLab.Cubature.GH5.exact",
        "CubaturePlane.lean",
        "The five-point Gauss-Hermite rule is exact to degree 9 and not in degree 10.",
        ["closed-form real numbers; no further hypotheses"],
        [319],
        NINTH,
        CONSTANTS,
        [REAL, APPROX],
        equation="EQ-MEAS-FUS-130",
        tests=[T_CUB9_GH],
        also=[
            "StatsLab.Cubature.GH5.weights_pos",
            "StatsLab.Cubature.GH5.not_exact_deg10",
        ],
        note="The library's one-dimensional rule is this rule; the test compares "
        "its floats with a numerical Gauss-Hermite routine.",
    ),
    # GaussianMoments ---------------------------------------------------------------
    _r(
        "StatsLab.Cubature.integral_gaussian_pow",
        "GaussianMoments.lean",
        "The n-th moment of the standard normal is the double factorial (n-1)!! "
        "for even n and zero for odd n.",
        ["none beyond n being a natural number"],
        [319],
        NINTH_MOMENT,
        SAME,
        [REAL],
        equation="EQ-MEAS-FUS-130",
        tests=[T_CUB9_MONO],
        also=[
            "StatsLab.Cubature.integral_gaussian_odd",
            "StatsLab.Cubature.integral_gaussian_even",
            "StatsLab.Cubature.integral_gaussian2",
        ],
        note="The listed test uses moments written from factorials, so it checks "
        "the solved rule rather than the private moment function directly.",
    ),
    _r(
        "StatsLab.Cubature.S20.integrates_exactly",
        "GaussianMoments.lean",
        "The monomial sums of the 20-point closed form equal the Gaussian integral "
        "of the monomial for total degree at most 9.",
        ["i + j <= 9 for the monomial x^i y^j"],
        [319],
        NINTH,
        CONSTANTS,
        [REAL, APPROX, NARROW],
        equation="EQ-MEAS-FUS-130",
        tests=[T_CUB9_MONO],
        note="Stated for monomials only; extension to all polynomials of degree <= "
        "9 by linearity is not written in Lean.",
    ),
    _r(
        "StatsLab.Cubature.GH5.integrates_exactly",
        "GaussianMoments.lean",
        "The five-point Gauss-Hermite sums equal the standard normal integral of "
        "x^i for i <= 9.",
        ["i <= 9"],
        [319],
        NINTH,
        CONSTANTS,
        [REAL, APPROX, NARROW],
        equation="EQ-MEAS-FUS-130",
        tests=[T_CUB9_GH],
        note="Monomials only; the passage to all polynomials is not written in Lean.",
    ),
    _r(
        "StatsLab.Cubature.T6.integrates_exactly",
        "GaussianMoments.lean",
        "The monomial sums of the 21-point closed form equal the Gaussian integral "
        "for total degree at most 9.",
        ["i + j <= 9"],
        [319],
        None,
        NO_CONSUMER,
        [REAL, NARROW],
        note="Monomials only; the passage to all polynomials is not written in "
        "Lean, and no library function evaluates this rule.",
    ),
    # CubatureStructure -------------------------------------------------------------
    _r(
        "StatsLab.Cubature.no_degree_eight_of_equal_moduli",
        "CubatureStructure.lean",
        "If every node has equal moduli in its non-zero coordinates i and j, no "
        "weighted rule can reproduce the degree-8 Gaussian moments 15 and 9.",
        [
            "finite node set with arbitrary real weights",
            "at every node, non-zero coordinates i and j have the same absolute value",
        ],
        [319],
        NINTH,
        DOCS,
        [REAL],
        equation="EQ-MEAS-FUS-130",
        also=["StatsLab.Cubature.sum_x6y2_eq_sum_x4y4"],
        note="Justifies in prose why the orbit structures of the library contain a "
        "mixed orbit; no function evaluates it.",
    ),
    _r(
        "StatsLab.Cubature.no_degree_eight_of_small_support",
        "CubatureStructure.lean",
        "If every node has a zero among four fixed coordinates, no weighted rule "
        "reproduces the degree-8 moment of x_i^2 x_j^2 x_k^2 x_l^2.",
        [
            "finite node set with arbitrary real weights",
            "at every node one of four fixed coordinates is zero",
        ],
        [319],
        NINTH,
        DOCS,
        [REAL],
        equation="EQ-MEAS-FUS-130",
        also=[
            "StatsLab.Cubature.sum_four_squares_eq_zero",
            "StatsLab.Cubature.zero_among_four",
        ],
    ),
    _r(
        "StatsLab.Cubature.sum_odd_eq_zero",
        "CubatureStructure.lean",
        "A node set invariant under reflection of one coordinate, with matching "
        "weights, integrates every monomial of odd degree in that coordinate to "
        "zero.",
        [
            "an involution of the node set that flips the sign of coordinate k and "
            "fixes the others",
            "weights are invariant under the involution",
        ],
        [319],
        NINTH,
        ALGEBRA,
        [REAL],
        equation="EQ-MEAS-FUS-130",
        tests=[T_CUB9_MONO],
    ),
    # PositiveRuleD2 / D3 -----------------------------------------------------------
    _r(
        "StatsLab.Cubature.LP2.exact",
        "PositiveRuleD2.lean",
        "A 37-node rational rule in the plane has positive weights, nodes in a "
        "ball and is exact for all monomials of degree at most 9.",
        ["kernel evaluation over exact rationals; no further hypotheses"],
        [319],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Cubature.LP2.card",
            "StatsLab.Cubature.LP2.weights_pos",
            "StatsLab.Cubature.LP2.nodes_in_ball",
        ],
        note="Generated certificate for a rule built by a script; the library does "
        "not provide degree nine positive rules.",
    ),
    _r(
        "StatsLab.Cubature.LP3.exact",
        "PositiveRuleD3.lean",
        "A 115-node rational rule in three dimensions has positive weights, nodes "
        "in a ball and is exact for all monomials of degree at most 9.",
        ["kernel evaluation over exact rationals; no further hypotheses"],
        [319],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Cubature.LP3.card",
            "StatsLab.Cubature.LP3.weights_pos",
            "StatsLab.Cubature.LP3.nodes_in_ball",
        ],
    ),
    # PositiveRuleSparsity ----------------------------------------------------------
    _r(
        "StatsLab.Cubature.dense_node_needed",
        "PositiveRuleSparsity.lean",
        "A non-negative weighted rule that reproduces the fourth moments of N(0, "
        "I_d) has a node with at least (d+2)/3 non-zero coordinates.",
        [
            "finite node set in R^d with non-negative weights",
            "weighted sums of x_i^2 x_j^2 equal 3 for i = j and 1 otherwise",
            "d > 0",
        ],
        [319, 394],
        POS_MIN,
        ALGEBRA,
        [NARROW, HYP],
        equation="EQ-MEAS-FUS-154",
        tests=[T_POS_SUPPORT],
        also=["StatsLab.Cubature.sparse_node_bound"],
        note="The function documents the bound for all degrees; Lean proves the "
        "fourth-moment case only (degree six and above is a paper argument), "
        "and the integer arithmetic of the function is exact.",
    ),
    # PositiveRuleSymmetric ---------------------------------------------------------
    _r(
        "StatsLab.Cubature.card_ge",
        "PositiveRuleSymmetric.lean",
        "A sign- and permutation-closed node set with non-negative weights "
        "reproducing the fourth Gaussian moments has at least 2^d + 2d nodes for d "
        ">= 3.",
        [
            "d >= 3",
            "weights are non-negative and need not be symmetric",
            "the node set is closed under sign changes and permutations of coordinates",
            "weighted sums of x_i^2 x_j^2 equal 3 for i = j and 1 otherwise",
        ],
        [319, 394],
        POS_RULE,
        DOCS,
        [NONE],
        equation="EQ-MEAS-FUS-152",
        note="Cited in the module text of the positive-cubature code to explain "
        "why the library thins sign orbits; no function evaluates the bound "
        "and no test checks it.",
    ),
    # PositiveRuleSymmetricOptimal --------------------------------------------------
    _r(
        "StatsLab.Cubature.Stroud53.exact_mono",
        "PositiveRuleSymmetricOptimal.lean",
        "The 2d axis points plus 2^d cube points of Stroud's rule 5-3 reproduce "
        "every monomial moment of degree at most 5 for d >= 3.",
        ["d >= 3", "closed-form radii and weights over the reals"],
        [319, 394],
        POS_RULE,
        SAME,
        [REAL, APPROX],
        equation="EQ-MEAS-FUS-152",
        tests=[T_POS_MONO],
        also=["StatsLab.Cubature.Stroud53.sum_nodes"],
        note="The library builds this rule for d = 3, 4, 5 and uses a thinned sign "
        "array for larger d, which this row does not cover.",
    ),
    _r(
        "StatsLab.Cubature.Stroud53.card_nodes",
        "PositiveRuleSymmetricOptimal.lean",
        "The rule has exactly 2^d + 2d nodes, positive weights summing to one, and "
        "its node set is sign- and permutation-closed.",
        ["d >= 3"],
        [319, 394],
        POS_RULE,
        SAME,
        [REAL],
        equation="EQ-MEAS-FUS-152",
        tests=[T_POS_COUNT, T_POS_WEIGHTS],
        also=[
            "StatsLab.Cubature.Stroud53.weight_pos",
            "StatsLab.Cubature.Stroud53.sum_weight",
            "StatsLab.Cubature.Stroud53.signPermClosed",
        ],
        note="The tests cover d = 3, 4, 5 (14, 24 and 42 nodes), where the library "
        "uses the whole cube.",
    ),
    _r(
        "StatsLab.Cubature.min_card_eq",
        "PositiveRuleSymmetricOptimal.lean",
        "For d >= 3 the minimum node count of a sign- and permutation-closed "
        "positive rule exact for degree 4 (and attained at degree 5) is 2^d + 2d.",
        [
            "d >= 3",
            "attaining rule: positive weights, closed set, exact for degree <= 5",
            "lower bound: non-negative weights, closed set, exact for degree <= 4",
        ],
        [319, 394],
        POS_RULE,
        DOCS,
        [NONE],
        equation="EQ-MEAS-FUS-152",
        note="Cited in the documentation of the positive-cubature code; no "
        "function evaluates it.",
    ),
    # WishartExcess -----------------------------------------------------------------
    _r(
        "StatsLab.Wishart.thetaExcess_eq",
        "WishartExcess.lean",
        "The gain about the coefficients minus the known-noise gain equals the "
        "covariance gain at nu minus the covariance gain at nu + p.",
        [
            "the digamma and log-gamma functions are arbitrary real functions",
            "the formulas of the code are transcribed as definitions",
        ],
        [291],
        WISHART,
        ALGEBRA,
        [REAL, MODEL],
        equation="EQ-MEAS-DES-111",
        tests=[T_WISH_RATE, T_WISH_MC],
        also=["StatsLab.Wishart.covGain_eq_sum"],
        note="An identity of the transcribed formulas; positivity and symmetry of "
        "the excess are paper results (Theorem W1), and the Lean docstring "
        "refers to a theorem named thetaExcess_eq_sum that the file does not "
        "declare.",
    ),
    # KalmanUpdate ------------------------------------------------------------------
    _r(
        "StatsLab.Kalman.joseph_posSemidef",
        "KalmanUpdate.lean",
        "The Joseph-form covariance is positive semidefinite for every gain.",
        [
            "prior covariance P and measurement noise R are positive semidefinite",
            "any real gain matrix",
        ],
        [396],
        KALMAN,
        ALGEBRA,
        [REAL],
        equation="EQ-FILT-KF-002",
        tests=[T_KF_BATCH],
        also=["StatsLab.Kalman.innovation_posDef"],
        note="The test compares filtered covariances with batch Gaussian "
        "conditioning; no test checks positive semidefiniteness after a "
        "rounded gain.",
    ),
    _r(
        "StatsLab.Kalman.joseph_gain",
        "KalmanUpdate.lean",
        "At the Kalman gain the Joseph form equals P minus P H^T S^-1 H P, with S "
        "the innovation covariance.",
        [
            "P and R symmetric",
            "the innovation covariance H P H^T + R is invertible",
        ],
        [396],
        KALMAN,
        ALGEBRA,
        [REAL],
        equation="EQ-FILT-KF-002",
        tests=[T_KF_BATCH, T_KF_GAIN],
        also=["StatsLab.Kalman.joseph_eq_completed_square"],
    ),
    _r(
        "StatsLab.Kalman.gain_optimal",
        "KalmanUpdate.lean",
        "The Kalman gain minimises the Joseph covariance in the semidefinite order "
        "and in the trace, and the update never increases the covariance.",
        [
            "P positive semidefinite",
            "R positive definite",
            "any competing gain K",
        ],
        [396],
        KALMAN,
        ALGEBRA,
        [REAL, MODEL],
        equation="EQ-FILT-KF-002",
        tests=[T_KF_GAIN],
        also=[
            "StatsLab.Kalman.trace_gain_le",
            "StatsLab.Kalman.update_decreases",
        ],
        note="Second moments of linear estimators only; no Gaussian assumption.",
    ),
    # KalmanScalarRiccati -----------------------------------------------------------
    _r(
        "StatsLab.KalmanScalar.posterior_inv",
        "KalmanScalarRiccati.lean",
        "The scalar posterior variance has reciprocal 1/P + 1/R and is at most "
        "min(P, R).",
        ["P > 0 (or >= 0 for the bound) and R > 0"],
        [396],
        RW_RICCATI,
        SAME,
        [REAL],
        equation="EQ-MEAS-FUS-004",
        tests=[T_RW_RICCATI],
        also=["StatsLab.KalmanScalar.posterior_le_min"],
    ),
    _r(
        "StatsLab.KalmanScalar.riccati_steady",
        "KalmanScalarRiccati.lean",
        "The positive root (Q + sqrt(Q^2 + 4QR))/2 is the unique non-negative "
        "fixed point of the scalar random-walk Riccati map.",
        ["Q >= 0 and R > 0", "measurement scale 1 (a scale h reduces to R/h^2)"],
        [396],
        RW_STEADY,
        SAME,
        [REAL],
        equation="EQ-MEAS-FUS-004",
        tests=[T_RW_CLOSED],
        also=[
            "StatsLab.KalmanScalar.steady_unique",
            "StatsLab.KalmanScalar.le_steady",
        ],
    ),
    _r(
        "StatsLab.KalmanScalar.tendsto_steady",
        "KalmanScalarRiccati.lean",
        "The Riccati iteration converges to the steady value from any non-negative "
        "start, with a geometric error bound per step.",
        [
            "Q > 0 for convergence, Q >= 0 for the contraction bound",
            "R > 0",
            "non-negative starting variance",
        ],
        [396],
        RW_RICCATI,
        ALGEBRA,
        [REAL, APPROX],
        equation="EQ-MEAS-FUS-004",
        tests=[T_RW_RICCATI],
        also=[
            "StatsLab.KalmanScalar.riccati_contract",
            "StatsLab.KalmanScalar.riccati_iterate_dist",
            "StatsLab.KalmanScalar.riccati_monotoneOn",
        ],
        note="The module stops on a relative change tolerance; the stopping rule "
        "and rounding are not covered. Q = 0 is sub-geometric and not "
        "covered.",
    ),
    # SamplingTrig ------------------------------------------------------------------
    _r(
        "StatsLab.Sampling.trigPoly_eq_zero",
        "SamplingTrig.lean",
        "A trigonometric polynomial of degree d vanishing at 2d+1 distinct points "
        "on the circle is zero, and uniform sampling with fewer than 2d+1 points "
        "can miss a non-zero one.",
        [
            "finite harmonic content up to degree d",
            "sample angles with distinct points on the unit circle",
            "at least 2d + 1 samples (uniqueness) or 2d samples (sharpness)",
        ],
        [396],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Sampling.trigPoly_eq_of_uniform",
            "StatsLab.Sampling.trigPoly_uniform_sharp",
        ],
        note="No library function found by name search; band-limited functions on "
        "the real line (Whittaker-Shannon) are not covered.",
    ),
    _r(
        "StatsLab.Sampling.cos_alias",
        "SamplingTrig.lean",
        "A cosine sampled at rate fs is indistinguishable from the cosines at f + "
        "k fs and, folded, at fs - f.",
        ["fs is not zero", "integer sample index and integer shift"],
        [396],
        None,
        NO_CONSUMER,
        [REAL],
        also=["StatsLab.Sampling.cos_fold"],
    ),
    # SparseRecovery ----------------------------------------------------------------
    _r(
        "StatsLab.Sparse.uncertainty",
        "SparseRecovery.lean",
        "For a norm-preserving matrix with entries bounded by mu, a non-zero "
        "vector and its image cannot both be sparse (product bound, then sum "
        "bound).",
        [
            "U preserves the Euclidean norm",
            "entries of U have modulus at most mu",
            "the vector is not zero",
        ],
        [396],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Sparse.uncertainty_sum",
            "StatsLab.Sparse.dft_isometry",
            "StatsLab.Sparse.donoho_stark",
        ],
        note="Donoho-Stark for the unitary DFT is the special case mu = 1/sqrt(N).",
    ),
    _r(
        "StatsLab.Sparse.sparse_unique",
        "SparseRecovery.lean",
        "If the kernel of A has no non-zero vector of at most 2k entries, two "
        "k-sparse vectors with the same image are equal; mutual coherence gives "
        "such a kernel condition.",
        [
            "unit-norm columns for the coherence form",
            "off-diagonal inner products of columns bounded by mu",
            "(2k - 1) mu < 1",
        ],
        [396],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Sparse.kernel_eq_zero_of_coherence",
            "StatsLab.Sparse.sparse_unique_of_coherence",
        ],
    ),
    # ChebotarevUncertainty ---------------------------------------------------------
    _r(
        "StatsLab.Chebotarev.det_ne_zero_of_residue",
        "ChebotarevUncertainty.lean",
        "Abstract descent: a minor of exponent powers of a root of unity is "
        "non-zero when a residue map to a field separates the exponents.",
        [
            "a domain with well-founded divisibility and a ring map to a field",
            "a non-unit element whose ideal contains the kernel",
            "exponents distinct in the ring and in the field",
        ],
        [397],
        None,
        NO_CONSUMER,
        [REAL],
        also=["StatsLab.Chebotarev.lacunary_eq_zero"],
    ),
    _r(
        "StatsLab.Chebotarev.chebotarev",
        "ChebotarevUncertainty.lean",
        "Every square submatrix of the prime-order Fourier matrix has non-zero "
        "determinant.",
        [
            "p prime",
            "omega is a primitive p-th root of unity",
            "injective row and column index maps",
        ],
        [397],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Chebotarev.det_pow_mul_ne_zero",
            "StatsLab.Chebotarev.chebotarev_finset",
        ],
    ),
    _r(
        "StatsLab.Chebotarev.tao_uncertainty",
        "ChebotarevUncertainty.lean",
        "For prime p, a non-zero vector and its Fourier transform have supports "
        "whose sizes sum to at least p + 1, and every such split is attained.",
        ["p prime", "the vector is not zero"],
        [397],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Chebotarev.tao_uncertainty_sharp",
            "StatsLab.Chebotarev.tao_uncertainty_dft",
            "StatsLab.Chebotarev.fourierMatrix_minorsNonzero",
            "StatsLab.Chebotarev.dft_minorsNonzero",
        ],
        note="Prime length only; composite lengths are not covered.",
    ),
    _r(
        "StatsLab.Chebotarev.card_add_card_supp_le",
        "ChebotarevUncertainty.lean",
        "For any square matrix over a field whose square minors are all non-zero, "
        "the support sizes of a non-zero vector and its image sum to at least n + "
        "1, and the split is attained.",
        ["every square minor of U is non-zero"],
        [397],
        None,
        NO_CONSUMER,
        [REAL],
        also=["StatsLab.Chebotarev.exists_supp_eq"],
    ),
    # MaterialsBounds ---------------------------------------------------------------
    _r(
        "StatsLab.Materials.reuss_le_voigt",
        "MaterialsBounds.lean",
        "The Reuss average (harmonic) of positive phase moduli is at most the "
        "Voigt average (arithmetic), and interval moduli give interval bounds.",
        [
            "volume fractions are non-negative and sum to 1",
            "moduli are positive",
        ],
        [396],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Materials.two_phase_gap",
            "StatsLab.Materials.bounds_of_interval",
        ],
        note="Hill's theorem (the effective modulus lies between the two) is "
        "cited, not proved; no library function found by name search.",
    ),
    _r(
        "StatsLab.Materials.survival_series",
        "MaterialsBounds.lean",
        "Under a Weibull survival law per volume, n volumes in series multiply "
        "survival, the strength scales with (V0/V)^(1/m), and the quantile ratio "
        "is (V2/V1)^(1/m).",
        [
            "survival of one volume is exp(-(V/V0)(sigma/sigma0)^m)",
            "V0, sigma0, m and the volumes are positive",
        ],
        [396],
        None,
        NO_CONSUMER,
        [REAL, MODEL],
        also=[
            "StatsLab.Materials.survival_scale",
            "StatsLab.Materials.survival_strengthQuantile",
            "StatsLab.Materials.strengthQuantile_ratio",
        ],
        note="The weakest-link law itself is the hypothesis, not a result.",
    ),
    # ReliabilityCantelli -----------------------------------------------------------
    _r(
        "StatsLab.Reliability.cantelli",
        "ReliabilityCantelli.lean",
        "For any square-integrable variable the probability of falling t below the "
        "mean is at most variance over variance plus t squared.",
        ["X is square integrable on a probability space", "t > 0"],
        [396],
        CHANCE_FREE,
        ALGEBRA,
        [REAL, HYP],
        equation="EQ-REL-CHANCE-FREE-001",
        tests=[T_CANTELLI_TWO_POINT, T_CANTELLI_UNIFORM],
        note="The function takes the mean and covariance from the caller; that "
        "they are the true moments is not checked.",
    ),
    _r(
        "StatsLab.Reliability.failure_le_of_reliability_index",
        "ReliabilityCantelli.lean",
        "A safety margin with positive mean and variance fails with probability at "
        "most 1/(1 + beta^2), beta the Cornell index.",
        [
            "the margin is square integrable",
            "positive mean and positive variance",
        ],
        [396],
        CHANCE_FREE,
        ALGEBRA,
        [REAL, HYP],
        equation="EQ-REL-CHANCE-FREE-001",
        tests=[T_CANTELLI_TWO_POINT],
    ),
    # OrbitMeanMotion ---------------------------------------------------------------
    _r(
        "StatsLab.Orbit.meanMotion_jensen",
        "OrbitMeanMotion.lean",
        "The two-body mean motion is convex in the semi-major axis, so the mean "
        "motion at the mean axis is at most the weighted mean of the mean motions.",
        [
            "mu >= 0",
            "weights are non-negative and sum to 1",
            "all semi-major axes are positive",
        ],
        [396],
        None,
        NO_CONSUMER,
        [REAL, MODEL],
        also=[
            "StatsLab.Orbit.hasDerivAt_meanMotion",
            "StatsLab.Orbit.meanMotion_convexOn",
            "StatsLab.Orbit.meanMotion_tangent_le",
        ],
        note="The orbit-uncertainty module quotes n(a) = sqrt(mu / a^3) in its "
        "docstring, but no function evaluates it.",
    ),
    _r(
        "StatsLab.Orbit.hasDerivAt_sma_radius",
        "OrbitMeanMotion.lean",
        "The vis-viva semi-major axis has derivative 2 a^2 / r^2 with respect to "
        "the radius and 2 a^2 v / mu with respect to the speed.",
        [
            "mu is not zero",
            "r is not zero",
            "2/r - v^2/mu is not zero (not a parabolic state)",
        ],
        [396, 475],
        SMA_GRADIENT,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-ORBUQ-001",
        tests=[T_SMA_FD],
        also=["StatsLab.Orbit.hasDerivAt_sma_speed"],
        note="Partial derivatives in |r| and |v|; the Cartesian gradient of the "
        "library needs the chain rule of the next row.",
    ),
    _r(
        "StatsLab.Orbit.kepler_existsUnique",
        "OrbitMeanMotion.lean",
        "For eccentricity in [0, 1) Kepler's equation has exactly one solution for "
        "every mean anomaly, within e of the mean anomaly, and the inverse is "
        "Lipschitz.",
        ["0 <= e < 1"],
        [396],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Orbit.kepler_strictMono",
            "StatsLab.Orbit.kepler_abs_sub_le",
            "StatsLab.Orbit.kepler_inverse_lipschitz",
        ],
        note="The library has no Kepler solver of its own.",
    ),
    # SmaGradient -------------------------------------------------------------------
    _r(
        "StatsLab.Orbit.hasDerivAt_sma_position",
        "SmaGradient.lean",
        "The semi-major axis has partial derivative 2 a^2 s / r^3 in a position "
        "coordinate s and 2 a^2 s / mu in a velocity coordinate s.",
        [
            "mu is not zero",
            "the squared radius (speed) stays positive",
            "the orbital energy is not zero",
        ],
        [475],
        SMA_GRADIENT,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-ORBUQ-001",
        tests=[T_SMA_FD, T_SMA_CIRCULAR],
        also=["StatsLab.Orbit.hasDerivAt_sma_velocity"],
    ),
    # EquilibriumFrequencySum --------------------------------------------------------
    _r(
        "StatsLab.EquilibriumFrequency.det_pencil",
        "EquilibriumFrequencySum.lean",
        "The characteristic determinant at a rotating equilibrium is a cubic in "
        "lambda^2 with the coefficients the code evaluates.",
        ["H is symmetric", "the spin vector is constant"],
        [600],
        EQUILIBRIUM_MODES,
        SAME,
        [REAL],
        equation="EQ-AERO-RELEQ-001",
        tests=[T_MODES_DET],
        also=[
            "StatsLab.EquilibriumFrequency.trace_effective",
            "StatsLab.EquilibriumFrequency.trace_cross_sq",
        ],
    ),
    _r(
        "StatsLab.EquilibriumFrequency.freq_sq_sum",
        "EquilibriumFrequencySum.lean",
        "The three squared frequencies, real or complex, add up to 2 |w|^2 minus "
        "the trace of the force Jacobian.",
        ["the characteristic cubic factors into the three roots"],
        [600],
        FREQUENCY_SUM,
        SAME,
        [REAL, MODEL],
        equation="EQ-AERO-RELEQ-002",
        tests=[T_BENNU],
        also=[
            "StatsLab.EquilibriumFrequency.freq_sq_sum_vacuum",
            "StatsLab.EquilibriumFrequency.trace_companion_sq",
        ],
        note="Poisson's equation, which turns the trace into the density, is not "
        "part of the Lean statement.",
    ),
    _r(
        "StatsLab.EquilibriumFrequency.det_bound",
        "EquilibriumFrequencySum.lean",
        "At a stable equilibrium each squared frequency is below the sum S, their "
        "product is at most (S/3)^3 and their pair sum at most S^2/3.",
        ["the three squared frequencies are positive"],
        [600],
        None,
        NO_CONSUMER,
        [REAL],
        equation="EQ-AERO-RELEQ-002",
        also=[
            "StatsLab.EquilibriumFrequency.freq_sq_lt",
            "StatsLab.EquilibriumFrequency.middle_bound",
        ],
    ),
    # StationKeeping -----------------------------------------------------------------
    _r(
        "StatsLab.StationKeeping.exec_fixed_point",
        "StationKeeping.lean",
        "The steady mean-square correction with a proportional execution error is "
        "s (1 + E) / (1 - h^2 E), and it diverges when h^2 E is at least one.",
        ["navigation noise only", "h^2 E < 1 for the steady state"],
        [601],
        CORRECTION_RATE,
        SAME,
        [REAL, MODEL, NARROW],
        equation="EQ-AERO-CORR-001",
        tests=[T_CORR_MC],
        also=[
            "StatsLab.StationKeeping.exec_diverges",
            "StatsLab.StationKeeping.mix_ratio",
        ],
    ),
    _r(
        "StatsLab.StationKeeping.cost_min",
        "StationKeeping.lean",
        "The root v >= 1/2 of (v - 1) e^(2v) = beta exists and minimises the cost "
        "per unit time over all positive intervals.",
        ["-1 <= beta <= 1", "no proportional execution error"],
        [601],
        OPTIMAL_INTERVAL,
        SAME,
        [REAL, MODEL],
        equation="EQ-AERO-CORR-002",
        tests=[T_CORR_GRID],
        also=[
            "StatsLab.StationKeeping.root_exists",
            "StatsLab.StationKeeping.schedule_floor",
            "StatsLab.StationKeeping.schedule_floor_attained",
        ],
    ),
    _r(
        "StatsLab.StationKeeping.window",
        "StationKeeping.lean",
        "The best interval lies in [0.79, 1.11] e-folding times for every noise "
        "mixture, and one e-folding time costs at most 4 % more in the square.",
        ["-1 <= beta <= 1", "no proportional execution error"],
        [601],
        OPTIMAL_INTERVAL,
        ALGEBRA,
        [REAL, MODEL],
        equation="EQ-AERO-CORR-002",
        tests=[T_CORR_WINDOW],
        also=[
            "StatsLab.StationKeeping.one_efold_regret",
            "StatsLab.StationKeeping.exec_shortens",
        ],
    ),
    _r(
        "StatsLab.StationKeeping.filtered_correction",
        "StationKeeping.lean",
        "With an optimal steady-state filter the mean-square correction is "
        "(2 s sinh u)^2, and the rate never falls below 2 s per e-folding time.",
        ["p > 0 is a fixed point of the filter variance", "no forcing"],
        [601],
        FILTERED_RATE,
        SAME,
        [REAL, MODEL],
        equation="EQ-AERO-CORR-003",
        tests=[T_CORR_FILTER],
        also=["StatsLab.StationKeeping.filtered_rate_floor"],
    ),
    # NonlinearMeasurement -----------------------------------------------------------
    _r(
        "StatsLab.NonlinearMeasurement.gain_optimal",
        "NonlinearMeasurement.lean",
        "For a remainder of mean square below the prior variance the closed-form "
        "gain, limited to one, has the smallest worst-case error of all gains.",
        ["0 <= b < p", "R > 0"],
        [602],
        ROBUST_GAIN,
        SAME,
        [REAL],
        equation="EQ-FILT-REM-002",
        tests=[T_ROBUST_GRID],
        also=[
            "StatsLab.NonlinearMeasurement.worst_ge",
            "StatsLab.NonlinearMeasurement.worst_gain",
            "StatsLab.NonlinearMeasurement.gain_clipped",
            "StatsLab.NonlinearMeasurement.inflated_noise",
        ],
    ),
    _r(
        "StatsLab.NonlinearMeasurement.no_gain_helps",
        "NonlinearMeasurement.lean",
        "If the remainder may be as large as the prior error, no gain guarantees an "
        "improvement; if it is smaller, some gain does, for every noise variance.",
        ["R >= 0", "finite ensembles for the attained worst case"],
        [602],
        ROBUST_GAIN,
        ALGEBRA,
        [REAL],
        equation="EQ-FILT-REM-001",
        tests=[T_ROBUST_GRID],
        also=[
            "StatsLab.NonlinearMeasurement.improves",
            "StatsLab.NonlinearMeasurement.second_moment_le",
            "StatsLab.NonlinearMeasurement.second_moment_attained",
        ],
    ),
    _r(
        "StatsLab.NonlinearMeasurement.split_bound",
        "NonlinearMeasurement.lean",
        "(a - c)^2 is at most (1 + s) a^2 + (1 + 1/s) c^2 for every s > 0.",
        ["s > 0"],
        [602],
        ROBUST_UPDATE,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-FILT-REM-003",
        tests=[T_ROBUST_ADVERSARY],
        note="The average over the error and the matrix form are not in Lean.",
    ),
    # AvoidanceTiming ----------------------------------------------------------------
    _r(
        "StatsLab.AvoidanceTiming.shortfall",
        "AvoidanceTiming.lean",
        "The missing distance D - |x|, integrated over |x| < D, is D^2.",
        ["D >= 0"],
        [603],
        AVOID_CORRECTION,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-AVOID-001",
        tests=[T_AVOID_MC],
        note="The code divides it by the displacement rate and the time left.",
    ),
    _r(
        "StatsLab.AvoidanceTiming.best_time",
        "AvoidanceTiming.lean",
        "If the required distance lies above its tangent at t and the slope there "
        "is D / (2 t), no other time has a smaller expected cost D^2 / t.",
        ["t > 0", "D(t) >= 0", "D lies above its tangent at t"],
        [603],
        AVOID_TIME,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-AVOID-002",
        tests=[T_AVOID_GRID],
        also=[
            "StatsLab.AvoidanceTiming.std_tangent",
            "StatsLab.AvoidanceTiming.best_time_margin",
            "StatsLab.AvoidanceTiming.best_time_no_margin",
            "StatsLab.AvoidanceTiming.best_time_tracking",
        ],
        note="best_time_margin is the condition the code solves. The root search "
        "is not in Lean.",
    ),
    _r(
        "StatsLab.AvoidanceTiming.mistiming",
        "AvoidanceTiming.lean",
        "Acting at y times the best time costs (y + 1/y) / 2 times the minimum "
        "when the error grows in proportion to the time left.",
        ["no margin", "no forcing"],
        [603],
        AVOID_CORRECTION,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-AVOID-002",
        tests=[T_AVOID_WRONG],
    ),
    # HoverGain ----------------------------------------------------------------------
    _r(
        "StatsLab.HoverGain.gain_budget",
        "HoverGain.lean",
        "If K - H is positive semidefinite and the six modes, whose product is its "
        "determinant, decay at least at the rate s, then tr K >= tr H + 3 s^2.",
        ["K - H is positive semidefinite", "s >= 0"],
        [604],
        HOVER_BUDGET,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-HOVER-002",
        tests=[T_HOVER_RANDOM],
        also=[
            "StatsLab.HoverGain.trace_ge",
            "StatsLab.HoverGain.three_mean",
            "StatsLab.HoverGain.det_companion",
        ],
        note="tr H = 2 w^2 - 4 pi G rho is Poisson's equation, used by the code. "
        "That the determinant is the product of the modes is a hypothesis.",
    ),
    _r(
        "StatsLab.HoverGain.budget_attained",
        "HoverGain.lean",
        "K = H + s^2 I has the trace tr H + 3 s^2.",
        ["none"],
        [604],
        HOVER_FEEDBACK,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-HOVER-001",
        tests=[T_HOVER_TRACE],
    ),
    _r(
        "StatsLab.HoverGain.stiffness_nonneg",
        "HoverGain.lean",
        "With a dissipative velocity gain, a motion released from rest at x that "
        "dies out forces x . (K - H) x >= 0.",
        ["K - H is symmetric", "v . C v >= 0 for every v"],
        [604],
        HOVER_BUDGET,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-HOVER-002",
        tests=[T_HOVER_DAMPING],
        also=[
            "StatsLab.HoverGain.energy_antitone",
            "StatsLab.HoverGain.no_passive_capture",
        ],
    ),
    # StationKeepingFloor ------------------------------------------------------------
    _r(
        "StatsLab.StationKeepingFloor.slope_generator",
        "StationKeepingFloor.lean",
        "The gain of the cost function equals the constant inside the best band and "
        "exceeds it outside; its slope is at most one in size.",
        ["beta > 0", "2 beta D(beta) = 1", "growth rate and intensity scaled to one"],
        [608],
        SKFLOOR_RATE,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKFLOOR-002",
        tests=[T_SKFLOOR_RULES],
        also=[
            "StatsLab.StationKeepingFloor.exists_edge",
            "StatsLab.StationKeepingFloor.slope_abs_le",
            "StatsLab.StationKeepingFloor.rate_ge",
        ],
        note="The step from a random process to the balance in rate_ge uses Ito's "
        "formula, which is not in the file.",
    ),
    _r(
        "StatsLab.StationKeepingFloor.band_ge",
        "StationKeepingFloor.lean",
        "Every other band has a larger value of 1 / (2 D(b)).",
        ["b > 0", "b is not the best edge"],
        [608],
        SKFLOOR_RATE,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-SKFLOOR-002",
        tests=[T_SKFLOOR_BEST],
        also=[
            "StatsLab.StationKeepingFloor.band_eq",
            "StatsLab.StationKeepingFloor.dawson_lt",
        ],
    ),
    _r(
        "StatsLab.StationKeepingFloor.error_fixed",
        "StationKeepingFloor.lean",
        "The variance equation of the best filter has no positive steady solution but "
        "the stated one.",
        ["growth rate and information positive", "disturbance not negative"],
        [608],
        SKFLOOR_ERROR,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-SKFLOOR-001",
        tests=[T_SKFLOOR_ERROR],
        also=["StatsLab.StationKeepingFloor.measured_fixed"],
    ),
    _r(
        "StatsLab.StationKeepingFloor.velocity_of_mode",
        "StationKeepingFloor.lean",
        "In a mode with a real growth rate the velocity is that rate times position.",
        ["the state matrix has the blocks 0, I, H, G"],
        [608],
        SKFLOOR_ERROR,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-SKFLOOR-001",
        tests=[T_SKFLOOR_SENSOR],
    ),
    # StationKeepingOrbit, StationKeepingPareto, StationKeepingSpiral ----------------
    _r(
        "StatsLab.StationKeepingOrbit.scaled_mode",
        "StationKeepingOrbit.lean",
        "In the scaled deviation the growth rate is the noise power, and the scaled "
        "period is the growth over one revolution.",
        ["continuous coefficients", "positive noise", "positive mean growth"],
        [609],
        SKBOUND_ORBIT,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKBOUND-001",
        tests=[T_SKBOUND_SCALE],
        also=[
            "StatsLab.StationKeepingOrbit.hasDerivAt_size",
            "StatsLab.StationKeepingOrbit.size_period",
            "StatsLab.StationKeepingOrbit.size_pos",
            "StatsLab.StationKeepingOrbit.clock_total",
        ],
    ),
    _r(
        "StatsLab.StationKeepingOrbit.dual_ge",
        "StationKeepingOrbit.lean",
        "The cost function times a price that falls no faster than exp gains at least"
        " a constant times the price less a multiple of its fall.",
        ["2 beta D(beta) = 1", "w' + w >= 0", "unit growth and noise"],
        [609],
        SKBOUND_ORBIT,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKBOUND-001",
        tests=[T_SKBOUND_LEAST],
        also=[
            "StatsLab.StationKeepingOrbit.hasDerivAt_slope_edge",
            "StatsLab.StationKeepingOrbit.universal",
        ],
        note="Ito's formula, which turns the inequality into a bound of the fuel, is "
        "not in the file.",
    ),
    _r(
        "StatsLab.StationKeepingOrbit.envelope_bounds",
        "StationKeepingOrbit.lean",
        "The best response within reach lies between the largest response and that "
        "times exp(-P), and its price falls no faster than exp.",
        ["bounded response", "the largest value returns within P"],
        [609],
        SKBOUND_ORBIT,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKBOUND-001",
        tests=[T_SKBOUND_SHORT],
        also=[
            "StatsLab.StationKeepingOrbit.envelope_ge",
            "StatsLab.StationKeepingOrbit.envelope_least",
            "StatsLab.StationKeepingOrbit.envelope_lag",
            "StatsLab.StationKeepingOrbit.defer",
        ],
    ),
    _r(
        "StatsLab.StationKeepingPareto.front",
        "StationKeepingPareto.lean",
        "A rule whose fuel plus weighted mean square is at least that of a band, and "
        "whose mean square is not larger, needs no less fuel.",
        [
            "the band is not wider than the one of least fuel",
            "the weight solves the edge condition",
        ],
        [610],
        SKBOUND_ACCURACY,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKBOUND-002",
        tests=[T_SKBOUND_ACCURACY],
        also=[
            "StatsLab.StationKeepingPareto.cost_slope",
            "StatsLab.StationKeepingPareto.slope_mem",
            "StatsLab.StationKeepingPareto.outside",
            "StatsLab.StationKeepingPareto.band_cost",
        ],
        note="Ito's formula, which turns the inequality into a bound of the fuel, is "
        "not in the file.",
    ),
    _r(
        "StatsLab.StationKeepingSpiral.slope_le",
        "StationKeepingSpiral.lean",
        "The radial cost function has a slope of at most one inside the disc and a "
        "gain of at least the constant everywhere.",
        ["exp(R^2) = 1 + 2 R^2", "equal noise and effect in all directions"],
        [610],
        SKBOUND_SPIRAL,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKBOUND-003",
        tests=[T_SKBOUND_SPIRAL],
        also=[
            "StatsLab.StationKeepingSpiral.exists_root",
            "StatsLab.StationKeepingSpiral.radial_generator",
            "StatsLab.StationKeepingSpiral.slope_edge",
            "StatsLab.StationKeepingSpiral.outside_ge",
        ],
        note="Ito's formula, which turns the inequality into a bound of the fuel, is "
        "not in the file.",
    ),
    # StationKeepingFixes -------------------------------------------------------------
    _r(
        "StatsLab.StationKeepingFixes.floor_with_cost",
        "StationKeepingFixes.lean",
        "The mean charge of every rule that sees only the past is at least "
        "the sum of the gains of a trial function less its mean at the end.",
        [
            "the innovation is independent of the state after the correction",
            "a correction lowers the trial function by at most its charge",
            "the trial function gains at least the rate between two fixes",
        ],
        [612],
        SKFIX_CHECKED,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKFIX-001",
        tests=[T_SKFIX_FLIGHT],
        also=[
            "StatsLab.StationKeepingFixes.mean_after_fix",
            "StatsLab.StationKeepingFixes.floor",
            "StatsLab.StationKeepingFixes.accuracy_floor",
        ],
        note="The program checks the two inequalities in double precision on "
        "whole cells, and by ball arithmetic for one orbit without limits.",
    ),
    _r(
        "StatsLab.StationKeepingFixes.ceiling",
        "StationKeepingFixes.lean",
        "A rule that keeps the state in a set where the trial function "
        "gains at most the rate, and pays at most what it lowers it by, "
        "needs at most the sum.",
        [
            "the innovation is independent of the state after the correction",
            "the rule lowers the trial function by at least its fuel",
        ],
        [612],
        SKFIX_CHECK,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKFIX-001",
        tests=[T_SKFIX_TWO],
        also=[
            "StatsLab.StationKeepingFixes.beyond",
            "StatsLab.StationKeepingFixes.rise_right",
            "StatsLab.StationKeepingFixes.rise_left",
            "StatsLab.StationKeepingFixes.size_is_not_enough",
        ],
    ),
    _r(
        "StatsLab.StationKeepingFixes.dual_floor",
        "StationKeepingFixes.lean",
        "A price process with a velocity part of size at most one bounds "
        "the fuel plus a price of the squared position error of every rule "
        "from below.",
        [
            "the price process knows only the past",
            "its velocity part has a size of at most one",
            "the difference to the conditional mean is a price of the position",
        ],
        [612],
        SKFIX_FLOOR,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKFIX-001",
        tests=[T_SKFIX_DUAL],
        also=[
            "StatsLab.StationKeepingFixes.dual_step",
        ],
        note="The property of the conditional mean is a hypothesis. The mean of "
        "the bound is estimated by simulation.",
    ),
    _r(
        "StatsLab.StationKeepingFixes.centre_step",
        "StationKeepingFixes.lean",
        "If the corrections across point inwards and the fuel to come has a "
        "positive mean whatever the state is, the mean size of the neutral "
        "coordinates stays bounded in the mean over time.",
        [
            "the free motion keeps the norm",
            "the correction across points inwards with a given effect",
            "the conditional mean of the fuel is at least m",
        ],
        [612],
        SKFIX_ACROSS,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKFIX-001",
        tests=[T_SKFIX_ACROSS],
        also=[
            "StatsLab.StationKeepingFixes.mean_size",
        ],
        note="It does not cover the shift along the orbit and the energy, which "
        "form a Jordan block.",
    ),
    # StationKeepingCertificate, StationKeepingImpulse --------------------------------
    _r(
        "StatsLab.StationKeepingCertificate.long_run",
        "StationKeepingCertificate.lean",
        "If fuel and final cost together are at least a rate times the "
        "duration, and the final cost grows slower than time, the fuel per "
        "time is at least the rate in the limit.",
        [
            "the final cost over time tends to zero",
        ],
        [611],
        SKCERT_FLOOR,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKCERT-001",
        tests=[T_SKCERT_KNOWN],
        also=[
            "StatsLab.StationKeepingCertificate.push_le",
            "StatsLab.StationKeepingCertificate.floor_of_balance",
            "StatsLab.StationKeepingCertificate.ceiling_of_balance",
        ],
        note="Ito's formula, which turns the inequality into a bound of the fuel, is "
        "not in the file.",
    ),
    _r(
        "StatsLab.StationKeepingCertificate.bernstein_three",
        "StationKeepingCertificate.lean",
        "A cubic in Bernstein form is at least its smallest coefficient on "
        "the unit interval.",
        [
            "the place lies between zero and one",
        ],
        [611],
        SKCERT_FLOOR,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKCERT-001",
        tests=[T_SKCERT_PEAK],
        also=[
            "StatsLab.StationKeepingCertificate.bernstein_two",
            "StatsLab.StationKeepingCertificate.interval_gain",
        ],
    ),
    _r(
        "StatsLab.StationKeepingCertificate.final_price",
        "StationKeepingCertificate.lean",
        "A cost function whose slope is at most the price is at most the "
        "price times the size of the deviation.",
        [
            "the slope is bounded by the price",
        ],
        [611],
        SKCERT_FINITE,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKCERT-002",
        tests=[T_SKCERT_FINITE],
        also=[
            "StatsLab.StationKeepingCertificate.wait_same",
            "StatsLab.StationKeepingCertificate.wait_error",
            "StatsLab.StationKeepingCertificate.noise_convex",
            "StatsLab.StationKeepingCertificate.two_modes",
            "StatsLab.StationKeepingCertificate.two_modes_across",
        ],
        note="Ito's formula, which turns the inequality into a bound of the fuel, is "
        "not in the file.",
    ),
    _r(
        "StatsLab.StationKeepingImpulse.window_least",
        "StationKeepingImpulse.lean",
        "Among windows at least as wide as the smallest impulse the one with "
        "equal Dawson values at both ends has the most gain.",
        [
            "2 beta D(beta) = 1",
            "D(a) = D(a + m)",
            "the correction is at least m",
        ],
        [611],
        SKIMP_RULE,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKIMP-001",
        tests=[T_SKIMP_WINDOW],
        also=[
            "StatsLab.StationKeepingImpulse.continuous_dawson",
            "StatsLab.StationKeepingImpulse.dawson_mono",
            "StatsLab.StationKeepingImpulse.dawson_anti",
            "StatsLab.StationKeepingImpulse.integral_nonpos_of",
            "StatsLab.StationKeepingImpulse.level",
            "StatsLab.StationKeepingImpulse.most_above",
            "StatsLab.StationKeepingImpulse.trial_gain",
            "StatsLab.StationKeepingImpulse.outer_gain",
        ],
        note="Ito's formula, which turns the inequality into a bound of the fuel, is "
        "not in the file.",
    ),
    _r(
        "StatsLab.StationKeepingImpulse.fixed_least",
        "StationKeepingImpulse.lean",
        "With a fixed cost no jump lowers the cost function by more than it "
        "costs if the window has equal Dawson values at both ends.",
        [
            "2 beta D(beta) = 1",
            "the area above the level pays the fixed cost",
        ],
        [611],
        SKIMP_RULE,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-SKIMP-001",
        tests=[T_SKIMP_PROGRAMME],
        also=[
            "StatsLab.StationKeepingImpulse.share",
        ],
        note="Ito's formula, which turns the inequality into a bound of the fuel, is "
        "not in the file.",
    ),
    # VelocityTargeting --------------------------------------------------------------
    _r(
        "StatsLab.VelocityTargeting.two_coasts",
        "VelocityTargeting.lean",
        "After a coast from rest the impulse matrix makes the next coast end at zero "
        "position deviation.",
        ["det C_1 != 0", "det B_2 != 0", "zero velocity deviation at the start"],
        [607],
        VTARGET_RULE,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-VTARGET-001",
        tests=[T_VTARGET_RULE],
    ),
    _r(
        "StatsLab.VelocityTargeting.holdable_iff",
        "VelocityTargeting.lean",
        "The rule exists after all short coasts exactly when det H is not zero.",
        [
            "B and C are zero at time zero with derivatives I and H",
            "H x = 0 implies C(t) x = 0",
        ],
        [607],
        VTARGET_RULE,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-VTARGET-001",
        tests=[T_VTARGET_UNSEEN],
        also=[
            "StatsLab.VelocityTargeting.coast_invertible",
            "StatsLab.VelocityTargeting.constant_deviation",
        ],
        note="The second hypothesis follows from constant_deviation and the "
        "uniqueness of solutions, which is not in the file.",
    ),
    _r(
        "StatsLab.VelocityTargeting.error_ge",
        "VelocityTargeting.lean",
        "The mean square position error of the rule with equal coasts along one "
        "unstable axis is at least (5 + 4 sqrt 2) / k^2 times that of the velocity.",
        ["k > 0", "s = sinh(k t) > 0"],
        [607],
        VTARGET_ERROR,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-VTARGET-002",
        tests=[T_VTARGET_BEST],
        also=[
            "StatsLab.VelocityTargeting.error_eq",
            "StatsLab.VelocityTargeting.axis_errors",
        ],
    ),
    # VelocityHold -------------------------------------------------------------------
    _r(
        "StatsLab.VelocityHold.rate_le",
        "VelocityHold.lean",
        "If the modes are the zeros of det(z^2 + z C + S) and all decay at least at "
        "the rate s, then det S is at least s to the number of modes.",
        ["S and C are real", "s >= 0"],
        [605],
        VHOLD_LIMIT,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-VHOLD-001",
        tests=[T_VHOLD_LIMIT],
        also=[
            "StatsLab.VelocityHold.growing_mode",
            "StatsLab.VelocityHold.pencil_zero",
        ],
    ),
    _r(
        "StatsLab.VelocityHold.assign",
        "VelocityHold.lean",
        "For a symmetric 3 x 3 matrix S that is regular and not a multiple of the "
        "identity, some real C gives every monic real sextic with constant term "
        "det S as det(z^2 + z C + S).",
        ["S is symmetric", "det S != 0", "S is not a multiple of the identity"],
        [605],
        VHOLD_FEEDBACK,
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-AERO-VHOLD-001",
        tests=[T_VHOLD_RATE],
        also=[
            "StatsLab.VelocityHold.assign_diagonal",
            "StatsLab.VelocityHold.fastest",
        ],
        note="The code uses the same construction with a free diagonal entry and "
        "rescaled axes; that choice is not in Lean.",
    ),
    _r(
        "StatsLab.VelocityHold.gain_gt",
        "VelocityHold.lean",
        "If det(-H) < 0 < det(K - H), some direction is stretched more by K than "
        "by H.",
        ["H and K are real and square"],
        [605],
        VHOLD_POSITION,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-VHOLD-002",
        tests=[T_VHOLD_POSITION],
        also=["StatsLab.VelocityHold.gain_attained"],
        note="gain_attained gives the determinant for a gain along one "
        "eigenvector of H.",
    ),
    _r(
        "StatsLab.VelocityHold.sphere_det",
        "VelocityHold.lean",
        "Determinant of the effective force Jacobian for a point carried round "
        "by a rotating sphere.",
        ["s^2 + c^2 = 1"],
        [605],
        VHOLD_LIMIT,
        ALGEBRA,
        [REAL],
        equation="EQ-AERO-VHOLD-001",
        tests=[T_VHOLD_SPHERE],
        also=["StatsLab.VelocityHold.trace_sq"],
    ),
    # KeplerIteration ---------------------------------------------------------------
    _r(
        "StatsLab.Kepler.iterate_error",
        "KeplerIteration.lean",
        "Fixed-point iteration for Kepler's equation contracts with factor e, so "
        "the error after k steps from the mean anomaly is at most e^(k+1).",
        ["e >= 0", "a solution exists"],
        [475],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Kepler.keplerMap_lipschitz",
            "StatsLab.Kepler.kepler_eq_iff_fixed",
            "StatsLab.Kepler.iterate_error_from_M",
            "StatsLab.Kepler.kepler_lipschitz",
            "StatsLab.Kepler.kepler_mean_value",
        ],
        note="The library has no Kepler solver of its own.",
    ),
    _r(
        "StatsLab.Kepler.newton_error",
        "KeplerIteration.lean",
        "One Newton step for Kepler's equation obeys |N(E) - E*| <= e/(2(1-e)) |E "
        "- E*|^2, and k steps square the scaled error k times.",
        ["0 <= e < 1", "E* solves Kepler's equation for M"],
        [475],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Kepler.abs_sin_taylor_le",
            "StatsLab.Kepler.newton_error_sharp",
            "StatsLab.Kepler.quadratic_iterate",
            "StatsLab.Kepler.newton_iterate_error",
        ],
    ),
    _r(
        "StatsLab.Kepler.newton_tendsto_from_M",
        "KeplerIteration.lean",
        "Newton's method started at the mean anomaly converges for every M when e "
        "< sqrt 3 - 1, with an explicit doubly exponential error bound.",
        ["0 < e < sqrt 3 - 1"],
        [475],
        None,
        NO_CONSUMER,
        [REAL, NARROW],
        also=[
            "StatsLab.Kepler.newton_error_from_M",
            "StatsLab.Kepler.newton_ratio_lt_one",
        ],
        note="Eccentricity above sqrt 3 - 1 is not covered, although the method "
        "may still converge there.",
    ),
    # EntryBallistic ----------------------------------------------------------------
    _r(
        "StatsLab.Entry.hasDerivAt_velocity",
        "EntryBallistic.lean",
        "The Allen-Eggers speed V_E exp(-rho H / (2 beta s)) solves dv/dh = rho v "
        "/ (2 beta s) in an exponential atmosphere.",
        [
            "H is not zero",
            "straight-line flight, no gravity, no lift, constant ballistic coefficient",
        ],
        [396],
        AE_SPEED,
        SAME,
        [REAL, MODEL],
        equation="EQ-AERO-ENTRY-003",
        tests=[T_AE_CLOSED],
    ),
    _r(
        "StatsLab.Entry.decel_peak",
        "EntryBallistic.lean",
        "The deceleration never exceeds V_E^2 s/(2 e H), is attained at one "
        "altitude only, and the speed there is V_E e^(-1/2).",
        [
            "H, beta, s positive (rho0 positive for attainment)",
            "V_E not zero for the 'only there' statement",
        ],
        [396],
        AE_PEAK,
        SAME,
        [REAL, MODEL],
        equation="EQ-AERO-ENTRY-004",
        tests=[T_AE_PEAK_IDENTITIES, T_AE_SCAN, T_AE_BETA],
        also=[
            "StatsLab.Entry.decel_eq",
            "StatsLab.Entry.decel_le",
            "StatsLab.Entry.velocity_peak",
            "StatsLab.Entry.decel_eq_peak_iff",
            "StatsLab.Entry.mul_exp_neg_le",
            "StatsLab.Entry.mul_exp_neg_eq_iff",
        ],
        note="The peak lies above ground only when rho0 H >= beta s; the formulas "
        "hold for every real altitude.",
    ),
    _r(
        "StatsLab.Entry.peakAltitude_sub",
        "EntryBallistic.lean",
        "Changing the ballistic coefficient from beta1 to beta2 moves the "
        "peak-deceleration altitude by H log(beta1/beta2).",
        ["H, s, rho0, beta1, beta2 positive"],
        [396],
        AE_PEAK_ALT,
        SAME,
        [REAL, MODEL],
        equation="EQ-AERO-ENTRY-004",
        tests=[T_AE_BETA],
        note="The listed test checks that the peak load does not depend on beta; "
        "no test found checks the altitude shift directly.",
    ),
    _r(
        "StatsLab.Entry.heatFlux_peak",
        "EntryBallistic.lean",
        "The Sutton-Graves heat flux is at most k V_E^3 e^(-1/2) sqrt(beta s/(3 H "
        "Rn)), attained H log 3 above the deceleration peak.",
        [
            "k >= 0, Rn > 0, V_E >= 0 for the bound; rho0 > 0 for attainment",
            "H, beta, s positive",
        ],
        [396],
        AE_PEAK_HEAT,
        SAME,
        [REAL, MODEL],
        equation="EQ-AERO-ENTRY-005",
        tests=[T_AE_PEAK_IDENTITIES, T_AE_SCAN],
        also=["StatsLab.Entry.heatFlux_le", "StatsLab.Entry.sqrt_mul_exp_le"],
    ),
    # GaussianLimitState ------------------------------------------------------------
    _r(
        "StatsLab.FORM.failure_prob_linear",
        "GaussianLimitState.lean",
        "For a Gaussian vector and a linear limit state the failure probability is "
        "Phi of minus the reliability index (a + b.m) / sqrt(b^T S b).",
        [
            "covariance S positive semidefinite",
            "b^T S b > 0",
            "the vector is multivariate Gaussian",
        ],
        [474],
        FORM,
        SAME,
        [REAL, MODEL, CONV],
        equation="EQ-REL-FORM-002",
        tests=[T_FORM_LINEAR, T_FORM_LOGNORMAL],
        also=[
            "StatsLab.FORM.Phi_strictMono",
            "StatsLab.FORM.Phi_neg",
            "StatsLab.FORM.gaussianReal_real_Iic",
            "StatsLab.FORM.map_inner_multivariateGaussian",
        ],
        note="FORM is exact only for a linear limit state with Gaussian inputs; "
        "the HL-RF iteration and the Nataf transform for non-normal inputs "
        "are not covered.",
    ),
    _r(
        "StatsLab.FORM.chance_constraint_iff",
        "GaussianLimitState.lean",
        "For a Gaussian vector, P(a + b.x <= 0) >= Phi(t) holds exactly when a + "
        "b.m + t sqrt(b^T S b) <= 0.",
        ["covariance positive semidefinite", "b^T S b > 0"],
        [474],
        CHANCE_NORMAL,
        SAME,
        [REAL, MODEL],
        equation="EQ-REL-CHANCE-NORMAL-001",
        tests=[T_CHANCE_NORMAL],
        note="Holds for each affine constraint on its own, not for several "
        "constraints jointly.",
    ),
    _r(
        "StatsLab.FORM.hasoferLind_isLeast",
        "GaussianLimitState.lean",
        "In standard normal space the distance to the linear failure surface a + "
        "b.u = 0 is least at -(a/|b|^2) b and equals |a|/|b|, and failure "
        "probability is Phi(-a/|b|).",
        ["b is not zero", "u is standard Gaussian"],
        [474],
        FORM,
        ALGEBRA,
        [REAL, MODEL, CONV],
        equation="EQ-REL-FORM-002",
        tests=[T_FORM_LINEAR],
        also=[
            "StatsLab.FORM.failure_prob_standard",
            "StatsLab.FORM.beta_smul",
            "StatsLab.FORM.map_inner_stdGaussian",
        ],
    ),
    _r(
        "StatsLab.FORM.failure_prob_affine",
        "GaussianLimitState.lean",
        "For x = c + L u with u standard Gaussian, the index is (a + b.c) / |L^T "
        "b| and depends on L only through L L^T.",
        ["L^T b is not zero", "u is standard Gaussian"],
        [474],
        FORM,
        ALGEBRA,
        [REAL, MODEL, NARROW],
        equation="EQ-REL-FORM-002",
        tests=[T_FORM_LINEAR],
        also=["StatsLab.FORM.adjoint_norm_eq_of_cov_eq"],
        note="The law of c + L u is not shown to equal multivariateGaussian c (L "
        "L^T); the invariance is stated through the norm of L^T b.",
    ),
    _r(
        "StatsLab.FORM.stdGaussian_ball_le",
        "GaussianLimitState.lean",
        "A standard Gaussian vector lies in the ball of radius rho with "
        "probability at most 2 Phi(rho) - 1, so the Phi^-1(1 - eps) ellipsoid is "
        "not a 1 - eps set.",
        ["dimension at least 1", "rho >= 0"],
        [474],
        ROBUST_SUPPORT,
        DOCS,
        [REAL, NARROW],
        equation="EQ-REL-ROBUST-001",
        also=["StatsLab.FORM.stdGaussian_ball_lt"],
        note="The module text of the robust code states the equality 1 - 2 eps for "
        "dimension 1; Lean proves the inequality only.",
    ),
    # GumPropagation ----------------------------------------------------------------
    _r(
        "StatsLab.Gum.covariance_matrix_form",
        "GumPropagation.lean",
        "For Y = A X the covariance of outputs k and l is the (k, l) entry of A "
        "Sigma A^T.",
        ["inputs are square integrable on a finite measure space"],
        [474],
        GUM,
        SAME,
        [REAL, MODEL],
        equation="EQ-MEAS-GUM-003",
        tests=[T_GUM_H2],
        also=[
            "StatsLab.Gum.covariance_linear",
            "StatsLab.Gum.variance_linear",
            "StatsLab.Gum.variance_affine",
        ],
        note="Exact for a linear model; for a nonlinear model the library applies "
        "it to the Jacobian, which is a first-order approximation.",
    ),
    _r(
        "StatsLab.Gum.variance_linear_contributions",
        "GumPropagation.lean",
        "The combined variance equals the sum of squared contributions plus twice "
        "the sum over pairs of c_i c_j cov(X_i, X_j).",
        ["inputs square integrable", "a linear order on the index set"],
        [474],
        BUDGET_COMBINED,
        SAME,
        [REAL],
        equation="EQ-UQ-BUDGET-001",
        tests=[T_BUD_TWO],
    ),
    _r(
        "StatsLab.Gum.variance_linear_uncorrelated",
        "GumPropagation.lean",
        "For uncorrelated (or independent) inputs the combined variance is the sum "
        "of c_i^2 u_i^2.",
        [
            "inputs square integrable",
            "pairwise zero covariance (or pairwise independence)",
        ],
        [474],
        BUDGET_RSS,
        SAME,
        [REAL, HYP],
        equation="EQ-UQ-BUDGET-004",
        tests=[T_BUD_LINEAR],
        also=["StatsLab.Gum.variance_linear_indep"],
        note="The module trusts the caller that the inputs are uncorrelated and "
        "says so in its documentation.",
    ),
    _r(
        "StatsLab.Gum.sqrt_variance_linear_le",
        "GumPropagation.lean",
        "The combined standard uncertainty is at most the linear sum of |c_i| u_i, "
        "with equality when all correlations are one.",
        ["inputs square integrable", "equality: cov(X_i, X_j) = u_i u_j for all pairs"],
        [474],
        BUDGET_WORST,
        SAME,
        [REAL],
        equation="EQ-UQ-BUDGET-004",
        tests=[T_BUD_LINK],
        also=[
            "StatsLab.Gum.covariance_sq_le",
            "StatsLab.Gum.sqrt_variance_linear_full",
        ],
    ),
    _r(
        "StatsLab.Gum.variance_mean_uncorrelated",
        "GumPropagation.lean",
        "The mean of n uncorrelated variables with common variance sigma^2 has "
        "variance sigma^2/n.",
        ["n > 0", "pairwise zero covariance", "common variance"],
        [474],
        None,
        NO_CONSUMER,
        [REAL],
        note="The decision record names Monte Carlo standard errors; which "
        "function relies on it was not identified.",
    ),
    # SuccessRun --------------------------------------------------------------------
    _r(
        "StatsLab.SuccessRun.sampleSize_isLeast",
        "SuccessRun.lean",
        "The ceiling of log(1 - C)/log R is the least number of zero-failure "
        "trials n with R^n <= 1 - C.",
        ["0 < R < 1", "C < 1"],
        [474],
        SUCCESS_RUN,
        SAME,
        [REAL, APPROX],
        equation="EQ-REL-DATA-004",
        tests=[T_SUCCESS],
        also=[
            "StatsLab.SuccessRun.pow_le_iff_mul_log_le",
            "StatsLab.SuccessRun.pow_le_iff_ceil_le",
        ],
        note="Floating-point logarithms may misround at an exact tie; the module "
        "guards by stepping n and re-testing, which is not covered here.",
    ),
    _r(
        "StatsLab.SuccessRun.sampleSize_mono_confidence",
        "SuccessRun.lean",
        "The zero-failure sample size does not decrease when the confidence or the "
        "reliability target increases.",
        ["0 < R < 1", "confidences below 1"],
        [474],
        SUCCESS_RUN,
        ALGEBRA,
        [REAL],
        equation="EQ-REL-DATA-004",
        tests=[T_SUCCESS],
        also=["StatsLab.SuccessRun.sampleSize_mono_reliability"],
        note="The listed test checks four values, not monotonicity.",
    ),
    _r(
        "StatsLab.SuccessRun.clopperPearson_le_iff",
        "SuccessRun.lean",
        "The zero-failure upper bound 1 - (1 - c)^(1/n) is at most eps exactly "
        "when (1 - eps)^n <= 1 - c, and it decreases in n.",
        ["c < 1", "eps <= 1", "n > 0"],
        [474],
        ZERO_FAILURE,
        SAME,
        [REAL, APPROX],
        equation="EQ-INF-CI-ZERO-001",
        tests=[T_ZERO_EXACT, T_ZERO_CP, T_ZERO_KNOWN],
        also=["StatsLab.SuccessRun.clopperPearson_antitone"],
    ),
    _r(
        "StatsLab.SuccessRun.binomCdf_antitone",
        "SuccessRun.lean",
        "With r allowed failures the binomial cdf is non-increasing in the number "
        "of trials, so the set of passing sizes is closed upward and bisection "
        "finds the least one.",
        ["0 <= p <= 1"],
        [474],
        SUCCESS_RUN,
        ALGEBRA,
        [REAL, APPROX],
        equation="EQ-REL-DATA-004",
        tests=[T_SUCCESS],
        also=[
            "StatsLab.SuccessRun.binomCdf_zero",
            "StatsLab.SuccessRun.binomCdf_succ",
            "StatsLab.SuccessRun.passes_of_le",
        ],
        note="The module evaluates the cdf in floating point and a rounding error "
        "near the threshold is not covered; the listed test fixes four "
        "published sizes.",
    ),
    # RobustAffineSupport -----------------------------------------------------------
    _r(
        "StatsLab.Robust.ellipsoid_support",
        "RobustAffineSupport.lean",
        "The maximum of a + b.(mu + L z) over |z| <= rho is a + b.mu + rho |L^T "
        "b|, and it is attained.",
        ["rho >= 0"],
        [474],
        ROBUST_SUPPORT,
        SAME,
        [REAL, MODEL],
        equation="EQ-REL-ROBUST-001",
        tests=[T_ROBUST_ELLIPSOID, T_ROBUST_ANGLE],
        note="The worst case is over the set U, not a probability statement about it.",
    ),
    _r(
        "StatsLab.Robust.box_support",
        "RobustAffineSupport.lean",
        "The maximum of a + sum b_i (mu_i + r_i z_i) over |z_i| <= 1 is a + b.mu + "
        "sum r_i |b_i|, and it is attained.",
        ["radii r_i >= 0"],
        [474],
        ROBUST_SUPPORT,
        SAME,
        [REAL, MODEL],
        equation="EQ-REL-ROBUST-002",
        tests=[T_ROBUST_BOX],
    ),
    # ImportanceSampling ------------------------------------------------------------
    _r(
        "StatsLab.ImportanceSampling.gaussian_weight",
        "ImportanceSampling.lean",
        "For x = m + s e the density ratio phi(x)/q(x) equals exp(-x^2/2 + ln s + "
        "e^2/2), and the product form holds over coordinates.",
        ["s > 0", "proposal normal with mean m and standard deviation s"],
        [474],
        IMPORTANCE,
        SAME,
        [REAL],
        equation="EQ-MEAS-DES-038",
        tests=[T_IS_WEIGHT],
        also=["StatsLab.ImportanceSampling.gaussian_weight_prod"],
    ),
    _r(
        "StatsLab.ImportanceSampling.integral_weight",
        "ImportanceSampling.lean",
        "Under the proposal, the mean of f w equals the integral of f p, and the "
        "second moment equals the integral of (f p)^2 / q, giving the variance of "
        "the estimator.",
        [
            "q is measurable",
            "f p vanishes where q vanishes",
            "square integrability for the variance formula",
        ],
        [474],
        IMPORTANCE,
        ALGEBRA,
        [REAL, HYP],
        equation="EQ-MEAS-DES-038",
        tests=[T_IS_UNBIASED, T_IS_SECOND],
        also=[
            "StatsLab.ImportanceSampling.integral_sq_weight",
            "StatsLab.ImportanceSampling.variance_estimator",
        ],
    ),
    _r(
        "StatsLab.ImportanceSampling.second_moment_ge",
        "ImportanceSampling.lean",
        "Every proposal has second moment at least the squared integral of |f p|, "
        "and the proposal proportional to |f p| attains it with zero variance when "
        "f p >= 0.",
        [
            "q integrates to 1",
            "f p vanishes where q vanishes",
            "integrability of |f p| and (f p)^2/q",
            "f p >= 0 and positive integral of |f p| for zero variance",
        ],
        [474],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.ImportanceSampling.optProposal_integral",
            "StatsLab.ImportanceSampling.optProposal_support",
            "StatsLab.ImportanceSampling.optProposal_second_moment",
            "StatsLab.ImportanceSampling.optProposal_zero_variance",
        ],
        note="A target for adaptive and cross-entropy samplers; the library does "
        "not construct the optimal proposal.",
    ),
    # RocketEquation ----------------------------------------------------------------
    _r(
        "StatsLab.Rocket.tsiolkovsky",
        "RocketEquation.lean",
        "If m v' = -ve m' on [0, T], the speed gain is ve ln(m0/mf), increments "
        "add, and the mass ratio for a target gain is exp(delta v / ve).",
        [
            "mass positive and differentiable on [0, T]",
            "velocity differentiable",
            "thrust relation m v' = -ve m' at every time",
        ],
        [475],
        DELTA_V,
        SAME,
        [REAL, MODEL],
        equation="EQ-AERO-ASC-006",
        tests=[T_DELTA_V],
        also=[
            "StatsLab.Rocket.deltaV_add",
            "StatsLab.Rocket.massRatio_eq",
        ],
        note="No gravity and no drag; the library function is the same expression "
        "with ve = Isp g0.",
    ),
    _r(
        "StatsLab.Rocket.burnSpeed_unique",
        "RocketEquation.lean",
        "The closed-form vertical burn speed and altitude are the only solutions "
        "of v' = ve mdot/(m0 - mdot t) - g and h' = v from rest, and the speed at "
        "burnout is delta v minus g tb.",
        [
            "m0 > 0 and 0 <= mdot with mdot T < m0",
            "uniform gravity g",
            "positive mdot for the altitude statement",
        ],
        [475],
        BURN,
        SAME,
        [REAL, MODEL],
        equation="EQ-AERO-ASC-006",
        tests=[T_BURN],
        also=[
            "StatsLab.Rocket.burnSpeed_thrust",
            "StatsLab.Rocket.burnAltitude_unique",
            "StatsLab.Rocket.burnSpeed_burnout",
            "StatsLab.Rocket.hasDerivAt_burnSpeed",
            "StatsLab.Rocket.hasDerivAt_burnAltitude",
        ],
        note="Uniform gravity and no drag; the test compares with a Runge-Kutta "
        "run of the ascent simulator.",
    ),
    _r(
        "StatsLab.Rocket.equal_split_optimal",
        "RocketEquation.lean",
        "With structural fraction eps, a stage gives at most -(1 - eps) ve ln p, "
        "and for a fixed overall ratio the equal split maximises total delta v, "
        "which grows with the stage count to its limit.",
        [
            "0 < eps <= 1",
            "ve >= 0",
            "stage mass ratios positive",
            "overall ratio P in (0, 1) for monotonicity and limit",
        ],
        [475],
        None,
        NO_CONSUMER,
        [REAL, MODEL],
        also=[
            "StatsLab.Rocket.stageDeltaV_le",
            "StatsLab.Rocket.sum_stageDeltaV_le",
            "StatsLab.Rocket.stageLog_convexOn",
            "StatsLab.Rocket.equalStaging_mono",
            "StatsLab.Rocket.tendsto_equalStaging",
            "StatsLab.Rocket.deltaV_eq_stageDeltaV",
        ],
        note="The ascent simulator takes stages as given; no function evaluates a "
        "staging optimum.",
    ),
    _r(
        "StatsLab.Rocket.oberth",
        "RocketEquation.lean",
        "An impulse along the velocity raises the specific orbital energy by v dv "
        "+ dv^2/2, more at higher speed.",
        ["dv > 0", "v1 < v2"],
        [475],
        None,
        NO_CONSUMER,
        [REAL],
        also=["StatsLab.Rocket.energy_gain"],
    ),
    # TwoBodyConservation -----------------------------------------------------------
    _r(
        "StatsLab.TwoBody.energy_conserved",
        "TwoBodyConservation.lean",
        "Along a solution of the inverse-square law the angular momentum, energy "
        "and Laplace-Runge-Lenz vector have zero derivative.",
        [
            "positions and velocities differentiable with acceleration -mu r / |r|^3",
            "the radius is non-zero and matches the position norm",
        ],
        [475],
        COAST,
        ALGEBRA,
        [REAL, APPROX, MODEL],
        equation="EQ-AERO-ASC-002",
        tests=[T_COAST],
        also=[
            "StatsLab.TwoBody.angMom_conserved",
            "StatsLab.TwoBody.lrl_conserved",
            "StatsLab.TwoBody.angMom_component",
            "StatsLab.TwoBody.lrl_component",
            "StatsLab.TwoBody.hasDerivAt_radius",
        ],
        note="Exact solutions only; the library integrates numerically, so drift "
        "is a property of the integrator.",
    ),
    _r(
        "StatsLab.TwoBody.lrl_sq",
        "TwoBodyConservation.lean",
        "The squared Laplace-Runge-Lenz norm is mu^2 + 2 E |h|^2, which bounds the "
        "radius between |h|^2/(mu + |A|) and |h|^2/(mu - |A|).",
        [
            "mu > 0 for the radius bounds",
            "radius equals the position norm",
            "|A| < mu for the upper bound",
        ],
        [475],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.TwoBody.dot_lrl",
            "StatsLab.TwoBody.periapsis_le_radius",
            "StatsLab.TwoBody.radius_le_apoapsis",
            "StatsLab.TwoBody.lrl_lt_iff",
            "StatsLab.TwoBody.radius_le_of_energy_neg",
        ],
    ),
    _r(
        "StatsLab.TwoBody.radicand_eq",
        "TwoBodyConservation.lean",
        "The radicand 1 + 2 E H^2/mu^2 equals (1 - k cos^2 g)^2 + (k cos g sin "
        "g)^2, so it is non-negative and its root is the eccentricity.",
        ["mu and r are not zero"],
        [475, 476],
        ELEMENTS,
        ALGEBRA,
        [REAL, APPROX],
        equation="EQ-AERO-ASC-005",
        tests=[T_ECC_NEAR_CIRCULAR],
        also=[
            "StatsLab.TwoBody.radicand_nonneg",
            "StatsLab.TwoBody.ecc_sq",
        ],
        note="The code evaluates the hypot form; its rounding error is measured by "
        "the test against exact rational arithmetic, not proved.",
    ),
    _r(
        "StatsLab.TwoBody.periapsis_add_apoapsis",
        "TwoBodyConservation.lean",
        "The periapsis and apoapsis radii p/(1 + e) and p/(1 - e) solve the radial "
        "energy equation, bound the radius, and sum to -mu/E = 2a.",
        [
            "mu > 0",
            "the radius is not zero",
            "non-zero energy and angular momentum for the sum",
            "e < 1 for the apoapsis bound",
        ],
        [475],
        ELEMENTS,
        SAME,
        [REAL, APPROX],
        equation="EQ-AERO-ASC-005",
        tests=[T_ELEMENTS_ELLIPTIC, T_ELEMENTS_CIRCULAR],
        also=[
            "StatsLab.TwoBody.energy_radial",
            "StatsLab.TwoBody.periapsis_root",
            "StatsLab.TwoBody.apoapsis_root",
            "StatsLab.TwoBody.periapsis_le",
            "StatsLab.TwoBody.le_apoapsis",
        ],
        note="Near the escape speed the code decides bound or unbound by the sign "
        "of the energy, not by the rounded eccentricity.",
    ),
    _r(
        "StatsLab.TwoBody.ecc_lt_one_iff",
        "TwoBodyConservation.lean",
        "The semi-major axis is -mu/(2E), the eccentricity is below 1 exactly when "
        "the energy is negative, and the escape condition is v^2 >= 2 mu/r.",
        [
            "mu is not zero",
            "non-zero energy for the axis",
            "non-zero angular momentum for the eccentricity test",
        ],
        [475],
        ELEMENTS,
        SAME,
        [REAL, APPROX],
        equation="EQ-AERO-ASC-005",
        tests=[T_ELEMENTS_UNBOUND, T_ELEMENTS_CIRCULAR],
        also=["StatsLab.TwoBody.sma_eq", "StatsLab.TwoBody.escape_iff"],
    ),
    # RigidBodyEuler ----------------------------------------------------------------
    _r(
        "StatsLab.RigidBody.energy_conserved",
        "RigidBodyEuler.lean",
        "Along torque-free Euler solutions the kinetic energy, the squared angular "
        "momentum and a transverse quadratic invariant are constant.",
        [
            "principal-axis inertias I1, I2, I3 (diagonal tensor)",
            "rates differentiable with torque-free Euler equations",
        ],
        [475],
        SIMULATE_RATES,
        ALGEBRA,
        [REAL, APPROX, NARROW],
        equation="EQ-INV-INERTIA-001",
        tests=[T_EULER_CLOSED, T_EULER_INVARIANTS],
        also=[
            "StatsLab.RigidBody.momentum_conserved",
            "StatsLab.RigidBody.transverse_conserved",
        ],
        note="Stated for a diagonal inertia tensor; the library accepts a full "
        "tensor with products of inertia, and the integrator drift is "
        "measured, not proved.",
    ),
    _r(
        "StatsLab.RigidBody.extreme_axis_bound",
        "RigidBodyEuler.lean",
        "About the major or minor axis the transverse rates stay below a bound set "
        "by their initial size.",
        [
            "positive inertias",
            "(I1 - I2)(I1 - I3) > 0, i.e. axis 1 is the largest or smallest",
        ],
        [475],
        None,
        NO_CONSUMER,
        [REAL],
        also=["StatsLab.RigidBody.linear_rate_pos_iff"],
    ),
    _r(
        "StatsLab.RigidBody.intermediate_axis_unstable",
        "RigidBodyEuler.lean",
        "For I1 > I2 > I3 > 0 an exact separatrix solution passes arbitrarily "
        "close to the intermediate-axis spin and leaves it, so that spin is not "
        "Lyapunov stable.",
        ["I3 < I2 < I1", "I3 > 0", "spin rate Omega > 0"],
        [475],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.RigidBody.separatrix_solution",
            "StatsLab.RigidBody.separatrix_constants",
            "StatsLab.RigidBody.separatrix_near_spin",
        ],
    ),
    # VirialKepler ------------------------------------------------------------------
    _r(
        "StatsLab.Virial.virial_integral",
        "VirialKepler.lean",
        "On a Kepler solution the time integral of |v|^2 - mu/rho equals the "
        "change of r.v, its mean is at most 2B/tau for a bound B, and it vanishes "
        "over a period.",
        [
            "a Kepler solution with non-zero radius for all time",
            "|r.v| <= B (average bound)",
            "r.v at tau equals its start value (period statement)",
        ],
        [475],
        None,
        NO_CONSUMER,
        [REAL],
        also=[
            "StatsLab.Virial.virial_deriv",
            "StatsLab.Virial.virial_deriv_kepler",
            "StatsLab.Virial.virial_average_le",
            "StatsLab.Virial.virial_periodic",
        ],
    ),
    # TensorErrors ------------------------------------------------------------------
    _r(
        "StatsLab.TensorErrors.product_of_trains",
        "TensorErrors.lean",
        "One step of the row vectors of two trains, multiplied entry by entry, is one "
        "step of the train whose matrices are Kronecker products.",
        ["finite sums in a commutative ring"],
        [629],
        _c(SRC + "numerics/tensor/train.py", "TensorTrain.product"),
        ALGEBRA,
        [REAL],
        equation="EQ-TEN-TT-001",
        tests=[
            _c(
                T + "test_tensor_operators.py",
                "TruncatedProductTests.test_both_ways_to_the_product",
            )
        ],
    ),
    _r(
        "StatsLab.TensorErrors.truncation_errors_add",
        "TensorErrors.lean",
        "The square of a sum of errors that are orthogonal to each other is the sum of "
        "their squares.",
        [
            "a form that is additive in both arguments",
            "different errors are orthogonal to each other",
        ],
        [629],
        _c(SRC + "numerics/tensor/train.py", "TensorTrain.truncated"),
        ALGEBRA,
        [REAL, HYP],
        equation="EQ-TEN-TT-002",
        tests=[
            _c(
                T + "test_tensor_operators.py",
                "TruncationTests.test_the_reported_error_is_the_true_one",
            )
        ],
        note="That the parts dropped at the bonds of a train are orthogonal is a paper "
        "proof.",
    ),
    _r(
        "StatsLab.TensorErrors.recurrence_error_size",
        "TensorErrors.lean",
        "A recurrence of Chebyshev polynomials with a disturbance d_i in every step "
        "misses the polynomial of degree k by at most the sum of (k - i + 1) |d_i|.",
        [
            "values between -1 and 1",
            "a size with the triangle inequality in which a factor between -c and c "
            "counts c at most, as the mean square and the largest value",
        ],
        [634],
        _c(SRC + "numerics/tensor/enclosures.py", "TrainModel.value_moments"),
        SAME,
        [REAL],
        equation="EQ-TEN-ENC-007",
        tests=[
            _c(
                T + "test_train_models.py",
                "MeanTests.test_moments_of_the_values",
            ),
            _c(
                T + "test_train_models.py",
                "MeanTests.test_a_limit_of_the_ranks_ends_the_recurrence",
            ),
        ],
        also=[
            "StatsLab.TensorErrors.recurrence_error",
            "StatsLab.TensorErrors.second_kind_between",
        ],
        note="The bounds of the disturbances come from the code and are not in Lean.",
    ),
    _r(
        "StatsLab.TensorErrors.goal_error",
        "TensorErrors.lean",
        "An output plus the residual at an approximate adjoint solution misses the "
        "exact output by the form of both errors, which is at most the product of two "
        "residuals over the lower bound of the matrix.",
        [
            "a bilinear form",
            "both equations have solutions",
            "the inequality of Cauchy and Schwarz for the last step",
        ],
        [636],
        _c(SRC + "numerics/tensor/parametric.py", "ParametricSolution.quantity"),
        ALGEBRA,
        [REAL],
        equation="EQ-TEN-PAR-003",
        tests=[
            _c(
                T + "test_parametric_systems.py",
                "SolutionTests.test_random_systems",
            )
        ],
        also=["StatsLab.TensorErrors.goal_error_size"],
    ),
    _r(
        "StatsLab.TensorErrors.error_from_residual",
        "TensorErrors.lean",
        "If a form is at least a times the square of the error and at most the product "
        "of error and residual, then a times the error is at most the residual.",
        ["lengths that are not negative"],
        [636],
        _c(SRC + "numerics/tensor/parametric.py", "solve_parametric_system"),
        ALGEBRA,
        [REAL],
        equation="EQ-TEN-PAR-002",
        tests=[
            _c(
                T + "test_parametric_systems.py",
                "SolutionTests.test_random_systems",
            )
        ],
        note="The lower bound itself is computed with directed rounding, not in Lean.",
    ),
    _r(
        "StatsLab.TensorErrors.event_with_square_error",
        "TensorErrors.lean",
        "P(Q > t) is at most P(H >= t - s) plus the mean square of Q - H over s^2.",
        ["a law on finitely many points", "s > 0"],
        [634],
        _c(
            SRC + "uq/propagation/tensor_certified.py",
            "CertifiedResponse.probability_above",
        ),
        SAME,
        [REAL, NARROW],
        equation="EQ-CERT-TEN-003",
        tests=[
            _c(
                T + "test_tensor_certified.py",
                "ProbabilityTests.test_an_error_in_the_mean_square",
            )
        ],
        note="For laws that are not discrete the same inequality is integrated on "
        "paper.",
    ),
    _r(
        "StatsLab.TensorErrors.event_from_polynomial",
        "TensorErrors.lean",
        "If q is at least -m on [-1, 1] and at least 1 - m from the level on, the "
        "probability to reach the level is at most the mean of q plus m.",
        ["a law on finitely many points of [-1, 1]"],
        [634],
        _c(
            SRC + "numerics/optimize/polynomial/probability_bounds.py",
            "bound_exceedance",
        ),
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-OPT-MOM-004",
        tests=[
            _c(
                T + "test_polynomial_optimization.py",
                "ExceedanceTests.test_the_other_method_gives_the_same_bound",
            )
        ],
        note="The bound m of the polynomial is proved in interval arithmetic.",
    ),
    # SetsAndGroups -----------------------------------------------------------------
    _r(
        "StatsLab.SetsAndGroups.multipliers_bound",
        "SetsAndGroups.lean",
        "For A z = b in the box |z_j| <= w_j and any y the value r'z is at most "
        "b'y plus the sum of w_j |r_j - (A'y)_j|.",
        ["finite sums in an ordered field"],
        [656],
        _c(SRC + "numerics/sets/constrained.py", "ConstrainedZonotope.support"),
        SAME,
        [REAL],
        equation="EQ-SETS-LP-001",
        tests=[
            _c(
                T + "test_convex_sets.py",
                "ProgramTests.test_any_multipliers_give_a_bound",
            ),
            _c(
                T + "test_convex_sets.py",
                "ConstrainedZonotopeTests.test_support_of_polygons",
            ),
        ],
        note="The code adds bounds of all rounding errors to the sum.",
    ),
    _r(
        "StatsLab.SetsAndGroups.no_solution",
        "SetsAndGroups.lean",
        "If multipliers give a negative bound for the goal zero, nothing solves the "
        "equations in the box.",
        ["finite sums in an ordered field"],
        [656],
        _c(SRC + "numerics/sets/constrained.py", "_refuted"),
        SAME,
        [REAL],
        equation="EQ-SETS-LP-001",
        tests=[
            _c(
                T + "test_convex_sets.py",
                "ConstrainedZonotopeTests.test_emptiness_is_proved",
            )
        ],
    ),
    _r(
        "StatsLab.SetsAndGroups.stays_in_ball",
        "SetsAndGroups.lean",
        "If a step shrinks sizes by q and adds at most m, a ball with the radius r is "
        "never left when m + q r <= r, and all later effects together stay below r.",
        ["a measure of size for which one step has this bound", "q is not negative"],
        [658],
        _c(SRC + "dynamics/reachability/invariant.py", "smallest_invariant_set"),
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-REACH-INV-001",
        tests=[
            _c(
                T + "test_reachability.py",
                "InvariantTests.test_smallest_set_against_the_series",
            )
        ],
        also=["StatsLab.SetsAndGroups.sum_in_ball"],
        note="That the finite sum of images plus this ball is invariant is a paper "
        "proof; the code checks the inequality with all rounding errors.",
    ),
    _r(
        "StatsLab.SetsAndGroups.worst_force",
        "SetsAndGroups.lean",
        "Forces of the sizes s_i with the effects p_i add up to at most the sum of "
        "s_i |p_i|, and forces with the signs of p_i reach it.",
        ["finitely many forces"],
        [657],
        _c(SRC + "dynamics/reachability/worst_case.py", "worst_case_output"),
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-REACH-WORST-001",
        tests=[
            _c(
                T + "test_reachability.py",
                "WorstCaseTests.test_forces_reach_the_bound",
            )
        ],
        also=["StatsLab.SetsAndGroups.worst_force_reached"],
        note="The code uses the same statement for integrals over time.",
    ),
    _r(
        "StatsLab.SetsAndGroups.never_unsafe",
        "SetsAndGroups.lean",
        "If B is not positive at the start, is multiplied by at most a factor that is "
        "not negative in every step, and is positive at unsafe states, a solution is "
        "never at an unsafe state.",
        ["discrete time"],
        [659],
        _c(SRC + "dynamics/barriers.py", "BarrierCertificate.verify"),
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-DYN-BARRIER-001",
        tests=[_c(T + "test_barriers.py", "BarrierTests.test_published_example")],
        also=["StatsLab.SetsAndGroups.barrier_not_crossed"],
        note="In continuous time exp(k t) B takes the place of the product of the "
        "factors; this step is a paper proof.",
    ),
    _r(
        "StatsLab.SetsAndGroups.chance_of_unsafe",
        "SetsAndGroups.lean",
        "A function that is not negative, and at least one at the unsafe outcomes, has "
        "a mean that is at least their probability; a mean that rises by at most c per "
        "step is at most g + n c after n steps.",
        ["a law on finitely many outcomes", "discrete time"],
        [659],
        _c(SRC + "dynamics/barriers.py", "bound_reach_probability"),
        ALGEBRA,
        [REAL, NARROW],
        equation="EQ-DYN-BARRIER-002",
        tests=[
            _c(
                T + "test_barriers.py",
                "ReachProbabilityTests.test_bound_against_the_exact_law",
            )
        ],
        also=["StatsLab.SetsAndGroups.mean_after_steps"],
        note="The formula of Dynkin for processes in continuous time is a paper proof.",
    ),
    _r(
        "StatsLab.SetsAndGroups.energy_of_parts",
        "SetsAndGroups.lean",
        "If every share p_q is at least t s_q and every part has an energy of at least "
        "-d_q, the energy of the sum with the shares p is at least t times that with "
        "the shares s, less the sum of (p_q - t s_q) d_q.",
        ["finitely many parts"],
        [669],
        _c(SRC + "dynamics/reduction/affine.py", "FamilyTables._share"),
        ALGEBRA,
        [REAL],
        equation="EQ-REDUCE-PARAM-003",
        tests=[
            _c(
                T + "test_models_for_all_parameters.py",
                "SystemFamilyTests.test_poor_space",
            )
        ],
        also=["StatsLab.SetsAndGroups.energy_of_positive_parts"],
        note="That inverse matrices have the opposite order, so that the norms of the "
        "residuals follow, is a paper proof.",
    ),
    _r(
        "StatsLab.SetsAndGroups.turn_keeps_products",
        "SetsAndGroups.lean",
        "The matrix of a quaternion keeps scalar products up to the fourth power of "
        "its length, the length of a product is the product of the lengths, and the "
        "matrix of a product is the product of the matrices.",
        ["a commutative ring"],
        [638],
        _c(SRC + "numerics/lie/groups.py", "SpatialMotions.rotation"),
        ALGEBRA,
        [REAL],
        equation="EQ-LIE-GROUP-001",
        tests=[
            _c(T + "test_lie_groups.py", "ClosedFormTests.test_group_laws"),
            _c(
                T + "test_lie_groups.py",
                "ClosedFormTests.test_length_of_the_quaternion_after_many_products",
            ),
        ],
        also=[
            "StatsLab.SetsAndGroups.square_of_product",
            "StatsLab.SetsAndGroups.length_of_product",
            "StatsLab.SetsAndGroups.turn_of_product",
        ],
    ),
    _r(
        "StatsLab.SetsAndGroups.jacobi_motions",
        "SetsAndGroups.lean",
        "The brackets of angular velocities, and of angular velocities with "
        "velocities, satisfy the identity of Jacobi.",
        ["a commutative ring"],
        [637],
        _c(SRC + "numerics/lie/groups.py", "SpatialMotions._algebra"),
        ALGEBRA,
        [REAL],
        equation="EQ-LIE-ALG-001",
        tests=[
            _c(
                T + "test_lie_groups.py",
                "ClosedFormTests.test_brackets_of_the_exact_algebra",
            )
        ],
        also=["StatsLab.SetsAndGroups.jacobi_turns"],
        note="For every algebra the constructor checks the identity in rational "
        "arithmetic.",
    ),
]
