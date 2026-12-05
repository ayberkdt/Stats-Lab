"""Engineering cost analysis: life-cycle cost, cost risk, and maintenance economics.

- :mod:`.discounting`: present value, annuities, Fisher real/nominal rates,
  escalation, equivalent annual cost.
- :mod:`.life_cycle`: a cost breakdown structure of uncertain elements with
  time profiles; converts to a :class:`~uncertis.uq.modeling.ProbabilisticModel`.
- :mod:`.moments` and :mod:`.cost_risk`: total-cost S-curves by the method of
  moments with correlation and by Gaussian-copula Monte Carlo, confidence
  levels, contingency, and joint cost-schedule confidence.
- :mod:`.schedule_risk`: activity networks, critical path method, PERT,
  schedule risk simulation, and joint cost-schedule confidence.
- :mod:`.learning`: Wright and Crawford learning curves and lot costs.
- :mod:`.maintenance`: age, block, and minimal-repair replacement policies.
- :mod:`.spares`: Poisson spare provisioning.
- :mod:`.unreliability`: expected failure cost and design trade-offs.

Main entry points:
    ``LifeCycleCostModel``: cost breakdown structure with time profiles,
    exact moments, and a ``ProbabilisticModel`` view.
    ``cost_risk_analysis``: S-curves by the method of moments and by Monte
    Carlo, with contingency at each confidence level.
    ``simulate_schedule``: schedule risk simulation of an activity network
    (criticality, cruciality, deadline probability); ``cost_schedule_samples``
    and ``cost_schedule_frontier`` load cost and give joint confidence.
    ``net_present_value``: discounted sum of cash flows.
    ``LearningCurve``: unit (Crawford) or cumulative-average (Wright)
    learning curves and lot costs.
    ``optimize_age_replacement``: cost-optimal preventive replacement age.
    ``optimal_spares``: cost-optimal Poisson spare stock.
    ``compare_alternatives``: designs ranked by life-cycle plus risk cost.

Assumptions:
    Cost totals are linear in the element values, so totals at the element
    means are exact expectations. The analytic S-curve assumes a lognormal
    (or normal) total with the exact mean and variance; the Monte Carlo
    S-curve uses a Gaussian copula fitted to Pearson correlations, which
    must be attainable for the marginals. Amounts and the discount rate
    must both be real (constant currency) or both nominal (then-year).
    Maintenance policies assume one component, negligible repair time,
    constant costs, and a known lifetime law; spare demand is Poisson.

Common pitfalls:
    - ``real_rate`` applies the Fisher relation exactly; ``nominal -
      inflation`` is a first-order approximation only.
    - ``cost_risk_analysis`` without ``correlation`` treats the elements as
      independent and understates the spread; it reports this in ``notes``
      and raises no warning.
    - ``LearningCurve`` defaults to ``theory="unit"`` (Crawford); the
      cumulative-average (Wright) theory gives a much smaller total for the
      same slope.
    - ``optimize_age_replacement`` with a non-increasing hazard (for
      example an exponential life) returns ``finite_optimum=False`` and an
      infinite interval: run to failure is optimal.
    - Joint cost-schedule confidence is at most the smaller marginal (equal
      under perfect dependence): a 70 % cost and a 70 % date are jointly
      about 49 % when independent.
    - ``simulate_schedule`` durations are independent unless ``correlation``
      is given; PERT ignores merge events and underestimates the mean.
    - ``cost_risk_analysis`` defaults to ``seed=None``; pass an integer seed
      to reproduce the Monte Carlo S-curve.

Guide: docs/foundations/cost-analysis.md

References:
    [REF-NASA-CEH-2015], [REF-FABRYCKY-BLANCHARD-1991], [REF-FISHER-1930],
    [REF-BARLOW-PROSCHAN-1965], [REF-WRIGHT-1936].

"""

from uncertis.engineering.cost.cost_risk import (
    DEFAULT_LEVELS,
    FAMILIES,
    ConfidenceLevelRow,
    CostRiskResult,
    JointConfidenceLevel,
    cost_for_joint_confidence,
    cost_risk_analysis,
    fit_total_distribution,
    joint_confidence_level,
    life_cycle_cost_risk,
)
from uncertis.engineering.cost.discounting import (
    COMPOUNDING,
    annuity_factor,
    capital_recovery_factor,
    continuous_rate,
    discount_factor,
    equivalent_annual_cost,
    escalate,
    net_present_value,
    nominal_rate,
    present_value,
    real_rate,
)
from uncertis.engineering.cost.learning import (
    THEORIES,
    LearningCurve,
    LotApproximation,
    learning_exponent,
)
from uncertis.engineering.cost.life_cycle import (
    COST_CATEGORIES,
    CostBreakdown,
    CostElement,
    LifeCycleCostModel,
)
from uncertis.engineering.cost.maintenance import (
    CorrectiveCost,
    LifetimeLaw,
    RenewalFunction,
    ReplacementPolicyResult,
    age_replacement_cost_rate,
    expected_corrective_cost,
    minimal_repair_overhaul,
    optimize_age_replacement,
    optimize_block_replacement,
    optimize_periodic_overhaul,
    periodic_overhaul_cost_rate,
    renewal_function,
)
from uncertis.engineering.cost.moments import MomentTotal, method_of_moments_total
from uncertis.engineering.cost.schedule_risk import (
    CORRELATION_KINDS,
    RELATION_KINDS,
    Activity,
    ActivityNetwork,
    ActivityRisk,
    ActivityTiming,
    CriticalPathResult,
    DeadlineProbability,
    FrontierPoint,
    IsoConfidenceFrontier,
    PertEstimate,
    Precedence,
    ScheduleCostSamples,
    ScheduleRiskEvent,
    ScheduleRiskResult,
    cost_schedule_frontier,
    cost_schedule_samples,
    critical_path,
    joint_cost_schedule_confidence,
    pert_estimate,
    pert_three_point,
    simulate_schedule,
)
from uncertis.engineering.cost.spares import (
    SparePlan,
    expected_backorders,
    minimum_spares,
    optimal_spares,
    protection_level,
    spare_demand_mean,
    spare_plan_cost,
)
from uncertis.engineering.cost.unreliability import (
    AlternativeEvaluation,
    DesignAlternative,
    FailureCostItem,
    UnreliabilityCost,
    compare_alternatives,
    cost_effectiveness_ratio,
    cost_of_unreliability,
    discounted_rate_factor,
    expected_failure_cost,
    incremental_cost_effectiveness,
    reliability_decision_problem,
)

__all__ = [
    "COMPOUNDING",
    "CORRELATION_KINDS",
    "COST_CATEGORIES",
    "DEFAULT_LEVELS",
    "FAMILIES",
    "RELATION_KINDS",
    "THEORIES",
    "Activity",
    "ActivityNetwork",
    "ActivityRisk",
    "ActivityTiming",
    "AlternativeEvaluation",
    "ConfidenceLevelRow",
    "CorrectiveCost",
    "CostBreakdown",
    "CostElement",
    "CostRiskResult",
    "CriticalPathResult",
    "DeadlineProbability",
    "DesignAlternative",
    "FailureCostItem",
    "FrontierPoint",
    "IsoConfidenceFrontier",
    "JointConfidenceLevel",
    "LearningCurve",
    "LifeCycleCostModel",
    "LifetimeLaw",
    "LotApproximation",
    "MomentTotal",
    "PertEstimate",
    "Precedence",
    "RenewalFunction",
    "ReplacementPolicyResult",
    "ScheduleCostSamples",
    "ScheduleRiskEvent",
    "ScheduleRiskResult",
    "SparePlan",
    "UnreliabilityCost",
    "age_replacement_cost_rate",
    "annuity_factor",
    "capital_recovery_factor",
    "compare_alternatives",
    "continuous_rate",
    "cost_effectiveness_ratio",
    "cost_for_joint_confidence",
    "cost_of_unreliability",
    "cost_risk_analysis",
    "cost_schedule_frontier",
    "cost_schedule_samples",
    "critical_path",
    "discount_factor",
    "discounted_rate_factor",
    "equivalent_annual_cost",
    "escalate",
    "expected_backorders",
    "expected_corrective_cost",
    "expected_failure_cost",
    "fit_total_distribution",
    "incremental_cost_effectiveness",
    "joint_confidence_level",
    "joint_cost_schedule_confidence",
    "learning_exponent",
    "life_cycle_cost_risk",
    "method_of_moments_total",
    "minimal_repair_overhaul",
    "minimum_spares",
    "net_present_value",
    "nominal_rate",
    "optimal_spares",
    "optimize_age_replacement",
    "optimize_block_replacement",
    "optimize_periodic_overhaul",
    "periodic_overhaul_cost_rate",
    "pert_estimate",
    "pert_three_point",
    "present_value",
    "protection_level",
    "real_rate",
    "reliability_decision_problem",
    "renewal_function",
    "simulate_schedule",
    "spare_demand_mean",
    "spare_plan_cost",
]
