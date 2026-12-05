"""Dependency-free validation and numerical foundation utilities.

Every other package builds on these primitives: argument validators, the
structural protocols that distribution and law objects satisfy, the
SplitMix64 seed tree behind the ``seed=`` arguments that accept a
``RandomStream``, and the stability
labels of the public API.

Main entry points:
    ``RandomStream``: a node of a reproducible seed tree; ``child`` and
        ``spawn`` derive independent named substreams.
    ``derive_seed``: the 64-bit child seed of a root seed and a key path.
    ``resolve_stream``: turns ``None``, an integer, or a stream into a stream.
    ``require_finite_real``: the finite-real validator used by every package.
    ``require_probability``: validates a number in the closed interval [0, 1].
    ``package_stability``: the ``stable``/``provisional``/``experimental``
        label of a top-level package.
    ``deprecated``: decorator that warns before a public name is removed.
    ``run_procedure``: runs a batch procedure (a generator of
        ``EvaluationRequest`` objects) with batch models owned by the caller.
    ``AskTellSession``: the same procedure driven by hand, for simulators
        that run outside the Python process.

Assumptions:
    Seeds and integer stream keys are non-negative Python integers and text
    keys are strings; booleans are rejected. Reproducibility is defined
    within this library: the same seed and key path give the same seed
    value and, through Python's ``random.Random``, the same draws. It does
    not carry over to other languages or libraries. Distinct key paths give
    unrelated 64-bit seeds by SplitMix64 mixing of the path.

Common pitfalls:
    - ``seed=None`` (and ``resolve_stream(None)``) draws fresh
      operating-system entropy and is never reproducible; pass an integer
      or a ``RandomStream``.
    - ``RandomStream.generator()`` returns a new ``random.Random`` seeded
      with the node's seed on every call, so two calls replay the same
      numbers. Keep one generator per stream, or derive a child per use.
    - Key paths are ordered and nesting matters: ``child("a", "b")``,
      ``child("b", "a")`` and ``child("a").child("b")`` are three different
      streams, and the integer key ``0`` differs from the text key ``"0"``.
    - Reusing one integer seed for two inputs makes their draws dependent
      (for example ``Uniform().sample(n, seed=5)`` and
      ``Exponential().sample(n, seed=5)`` are monotone transforms of the
      same uniforms). Give each input its own ``root.child(name)``.
    - The validators reject ``bool`` where a number is expected
      (``require_finite_real(True, name="x")`` raises ``TypeError``) and
      ``require_probability`` accepts the endpoints 0 and 1.

Guide: docs/foundations/probabilistic-modeling.md

References:
    [REF-STEELE-LEA-FLOOD-2014] (SplitMix64 seed derivation),
    [REF-MATSUMOTO-NISHIMURA-1998] (the Mersenne Twister behind
    ``generator``), [REF-UNCERTIS-VALIDATION], [REF-UNCERTIS-API].

"""

from uncertis.core.batch import (
    AskTellSession,
    BatchModel,
    EvaluationRequest,
    batch_from_pointwise,
    request,
    run_procedure,
    scalar_outputs,
    vector_outputs,
)
from uncertis.core.campaign_report import (
    CAMPAIGN_REPORT_KIND,
    CAMPAIGN_REPORT_REQUIRED_SECTIONS,
    CAMPAIGN_REPORT_VERSION,
    SAMPLE_SIZE_RULE_KEY,
    CampaignReport,
    CampaignReportError,
    Preregistration,
    PreregistrationCheck,
    PreregistrationError,
    campaign_report_from_stored,
    check_preregistration,
    evaluate_sample_size_rule,
    load_stored_campaign_report,
    validate_campaign_report,
)
from uncertis.core.evidence_records import (
    RECORD_SCHEMA_VERSION,
    DesignCandidate,
    ObservationBatch,
    ResultEvidence,
    canonical_json,
    sha256_digest,
)
from uncertis.core.observation_protocols import (
    CapabilityDeclaring,
    CovarianceLike,
    CovarianceOperator,
    ObservationIdentifiers,
    ObservationLikelihood,
    ObservationModel,
    ObservationSimulator,
    RestrictableObservation,
    ScoredObservationModel,
    SolvableCovariance,
    SubsettableCovariance,
    covariance_capabilities,
    observation_capabilities,
)
from uncertis.core.parallel_executor import (
    BLOCK_RNG_RULE,
    CHECKPOINT_SCHEMA_VERSION,
    THREAD_CAP_VARIABLES,
    BlockAttempt,
    BlockExecutionError,
    BlockRun,
    BlockRunCancelled,
    BlockTimeout,
    CancelToken,
    CheckpointError,
    CheckpointStatus,
    block_ranges,
    block_seed,
    block_stream,
    checkpoint_status,
    merge_tree,
    run_blocks,
)
from uncertis.core.protocols import (
    ContinuousProbabilityLaw,
    CumulativeDistribution,
    DiscreteProbabilityLaw,
    HasDimension,
    HasMeanAndVariance,
    HazardFunction,
    LogProbabilityDensity,
    LogProbabilityMassFunction,
    MultivariateLogDensity,
    MultivariateLogMass,
    MultivariateMoments,
    MultivariateSampler,
    ProbabilityDensity,
    ProbabilityMassFunction,
    QuantileFunction,
    SurvivalFunction,
)
from uncertis.core.random_streams import (
    RandomStream,
    derive_seed,
    resolve_stream,
    splitmix64,
)
from uncertis.core.resource_records import (
    RESOURCE_RECORD_SCHEMA_VERSION,
    ResourceRecord,
    RssSnapshot,
    measure_resources,
    rss_snapshot,
)
from uncertis.core.scales import (
    WEAKEST_SCALE,
    Meaningfulness,
    ScaleEvidence,
    ScaleType,
    is_admissible,
    meaningfulness,
)
from uncertis.core.seed_lineage import SeedLineage, run_named_tasks
from uncertis.core.solver_status import (
    BREAKDOWN,
    BUDGET_EXHAUSTED,
    CANCELLED,
    CERTIFIED_STATUSES,
    CONVERGED,
    INFEASIBLE_CERTIFIED,
    INVALID_STRUCTURE,
    MAX_ITERATIONS,
    NONDIFFERENTIABLE,
    NONFINITE,
    SINGULAR,
    STAGNATION,
    STATUSES,
    SUCCESS_STATUSES,
    SUSPECTED_INFEASIBLE,
    UNBOUNDED_CERTIFIED,
    UNSUPPORTED,
    StatusAudit,
    StatusOccurrence,
    audit_status_strings,
    is_certified,
    is_status,
    is_success,
    map_external_status,
)
from uncertis.core.stability import (
    MODULE_STABILITY,
    PACKAGE_STABILITY,
    Stability,
    deprecated,
    package_stability,
)
from uncertis.core.timescales import (
    TimeScale,
    TimeStamp,
    convert_timestamp,
    elapsed_seconds,
)
from uncertis.core.units import (
    BASE_DIMENSIONS,
    SI_PREFIXES,
    TEMPERATURE,
    TEMPERATURE_DIFFERENCE,
    UNIT_REGISTRY,
    Dimension,
    QuantityValue,
    Unit,
    amplitude_level_db,
    check_compatible,
    conversion_map,
    convert_covariance,
    convert_value,
    difference_unit,
    parse_unit,
    power_level_db,
    quantity_difference,
    quantity_sum,
    unit,
)
from uncertis.core.validation import (
    coerce_finite_sample,
    require_finite_complex,
    require_finite_real,
    require_non_negative_finite_real,
    require_probability,
)

__all__ = [
    "AskTellSession",
    "BatchModel",
    "EvaluationRequest",
    "batch_from_pointwise",
    "request",
    "run_procedure",
    "scalar_outputs",
    "vector_outputs",
    "HasDimension",
    "MultivariateLogDensity",
    "MultivariateLogMass",
    "MultivariateMoments",
    "MultivariateSampler",
    "CapabilityDeclaring",
    "CovarianceLike",
    "CovarianceOperator",
    "ObservationIdentifiers",
    "ObservationLikelihood",
    "ObservationModel",
    "ObservationSimulator",
    "RestrictableObservation",
    "ScoredObservationModel",
    "SolvableCovariance",
    "SubsettableCovariance",
    "covariance_capabilities",
    "observation_capabilities",
    "ContinuousProbabilityLaw",
    "CumulativeDistribution",
    "DiscreteProbabilityLaw",
    "HazardFunction",
    "HasMeanAndVariance",
    "LogProbabilityDensity",
    "LogProbabilityMassFunction",
    "MODULE_STABILITY",
    "PACKAGE_STABILITY",
    "ProbabilityDensity",
    "ProbabilityMassFunction",
    "QuantileFunction",
    "RandomStream",
    "Stability",
    "SurvivalFunction",
    "coerce_finite_sample",
    "deprecated",
    "derive_seed",
    "package_stability",
    "require_finite_complex",
    "require_finite_real",
    "require_non_negative_finite_real",
    "require_probability",
    "resolve_stream",
    "splitmix64",
    "RECORD_SCHEMA_VERSION",
    "DesignCandidate",
    "ObservationBatch",
    "ResultEvidence",
    "SeedLineage",
    "CAMPAIGN_REPORT_KIND",
    "CAMPAIGN_REPORT_REQUIRED_SECTIONS",
    "CAMPAIGN_REPORT_VERSION",
    "SAMPLE_SIZE_RULE_KEY",
    "CampaignReport",
    "CampaignReportError",
    "Preregistration",
    "PreregistrationCheck",
    "PreregistrationError",
    "campaign_report_from_stored",
    "check_preregistration",
    "evaluate_sample_size_rule",
    "load_stored_campaign_report",
    "validate_campaign_report",
    "RESOURCE_RECORD_SCHEMA_VERSION",
    "ResourceRecord",
    "RssSnapshot",
    "measure_resources",
    "rss_snapshot",
    "BLOCK_RNG_RULE",
    "CHECKPOINT_SCHEMA_VERSION",
    "THREAD_CAP_VARIABLES",
    "BlockAttempt",
    "BlockExecutionError",
    "BlockRun",
    "BlockRunCancelled",
    "BlockTimeout",
    "CancelToken",
    "CheckpointError",
    "CheckpointStatus",
    "block_ranges",
    "block_seed",
    "block_stream",
    "checkpoint_status",
    "merge_tree",
    "run_blocks",
    "canonical_json",
    "run_named_tasks",
    "sha256_digest",
    "WEAKEST_SCALE",
    "Meaningfulness",
    "ScaleEvidence",
    "ScaleType",
    "is_admissible",
    "meaningfulness",
    "BASE_DIMENSIONS",
    "Dimension",
    "QuantityValue",
    "TEMPERATURE",
    "TEMPERATURE_DIFFERENCE",
    "UNIT_REGISTRY",
    "Unit",
    "check_compatible",
    "conversion_map",
    "convert_covariance",
    "convert_value",
    "difference_unit",
    "quantity_difference",
    "quantity_sum",
    "unit",
    "SI_PREFIXES",
    "amplitude_level_db",
    "parse_unit",
    "power_level_db",
    "TimeScale",
    "TimeStamp",
    "convert_timestamp",
    "elapsed_seconds",
    "BREAKDOWN",
    "BUDGET_EXHAUSTED",
    "CANCELLED",
    "CERTIFIED_STATUSES",
    "CONVERGED",
    "INFEASIBLE_CERTIFIED",
    "INVALID_STRUCTURE",
    "MAX_ITERATIONS",
    "NONDIFFERENTIABLE",
    "NONFINITE",
    "SINGULAR",
    "STAGNATION",
    "STATUSES",
    "SUCCESS_STATUSES",
    "SUSPECTED_INFEASIBLE",
    "UNBOUNDED_CERTIFIED",
    "UNSUPPORTED",
    "StatusAudit",
    "StatusOccurrence",
    "audit_status_strings",
    "is_certified",
    "is_status",
    "is_success",
    "map_external_status",
]
