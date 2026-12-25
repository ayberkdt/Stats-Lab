"""Dependency-free deterministic numerical algorithms and diagnostics.

Quadrature (fixed composite rules, adaptive Gauss-Kronrod, and
double-exponential rules), forward- and reverse-mode automatic
differentiation, special functions, reference values, and solver
benchmark profiles. Nothing here is random.

Main entry points:
    ``integrate``: one-dimensional integral on a finite or infinite range,
        choosing the rule from the limits.
    ``gauss_kronrod``: adaptive G7-K15 quadrature, the right call for an
        interior kink or peak.
    ``tanh_sinh``: double-exponential rule for ``g(u, 1 - u)`` on a
        sub-interval of ``[0, 1]``, for quantile-scale integrands.
    ``composite_simpson``: fixed-grid Simpson rule with an exact
        evaluation count and no error estimate.
    ``derivative``: exact forward-mode derivative of a scalar function.
    ``reverse_gradient``: reverse-mode gradient whose cost does not grow
        with the dimension.
    ``jacobian_vector_product``: ``J v`` from one forward pass, with
        ``value_and_vjp`` and ``value_and_hvp`` for the reverse products and
        ``strict_kinks`` to make ``abs`` at 0 raise instead of returning 0
        (experimental; ADR-0343).
    ``GradientEvaluator``: value-and-gradient oracle that chooses between
        the differentiation modes.
    ``GradientProvider``: one typed protocol for a value and gradient with
        the method that ran, its exactness and counts, with adapters for the
        evaluator, the derivative products and the RK4 adjoint sweeps, an
        ``exact_only`` policy and ``compare_gradients`` (experimental;
        ADR-0373).
    ``integrate_to_event``: fixed-step explicit Euler, Heun, or RK4
        integration of an ODE until an event function reaches zero, with
        the crossing located on the last step (first grid point, linear,
        or cubic Hermite interpolation).
    ``integrate_fixed_step``: the same fixed-step methods over a fixed
        horizon, returning the grid trajectory; written as plain
        arithmetic so automatic differentiation passes through it.
    ``linear_implicit_adjoint``, ``residual_implicit_adjoint``: gradient of
        a scalar goal through ``A u = b`` or ``F(u, theta) = 0`` by one
        transpose solve (experimental); ``linear_implicit_tangent`` and
        ``residual_implicit_tangent`` give the tangent for one direction.
        Every result carries a certificate, and a singular system or an
        unconverged primal point is refused.
    ``kkt_solution_map``: derivatives of a KKT point of a parametric
        constrained problem with respect to the parameters, from a record the
        caller supplies (experimental; ADR-0422). ``KKTSolutionMap.jvp`` and
        ``vjp`` give the tangent and the adjoint gradient of an outer goal,
        a weakly active constraint is refused as ``nondifferentiable`` and a
        singular KKT matrix as ``singular``; ``finite_difference_study``
        compares with re-solves on a step grid and ``BilevelObjective``
        differentiates only converged inner solves.
    ``nlp_solution_map``: builds the solution derivative of a nonlinear
        program from a ``ParametricNLP`` (the problem at ``theta`` and the
        parameter derivatives) and the ``NLPResult`` of a solver, and
        refuses an unconverged, mis-signed, weakly active or non-finite
        result with a named reason (experimental; ADR-0429). ``jvp_many``
        and ``vjp_many`` reuse one factorization and ``resolve_check``
        compares with cold-start re-solves.
    ``rk4_state_sensitivity``: the same fixed-step RK4 with the exact
        derivative of the discrete step map (state sensitivity to the
        parameters) carried along.
    ``rk4_adjoint_gradient``: the gradient of a scalar objective of the
        discrete RK4 flow by one forward and one backward sweep with
        optional checkpointing, whatever the number of parameters
        (experimental); it agrees with the forward tangent of
        ``rk4_state_sensitivity``.
    ``rk4_event_sensitivity``: event time, event state and their
        derivatives with respect to the parameters for that RK4 flow; a
        grazing, unresolved or non-transversal event is refused, never
        reported as 0.
    ``rk4_event_adjoint_gradient``: the gradient of a cost evaluated at the
        terminal event of that RK4 flow by a reverse sweep, with the jump
        term of the located event time (experimental); it agrees with the
        forward ``rk4_event_sensitivity`` and refuses the same crossings.
    ``rk4_event_reset_sensitivity``, ``rk4_event_reset_adjoint_gradient``:
        one state reset ``y+ = R(t*, x-, theta)`` at the located event of that
        RK4 flow and a smooth run to a final time, differentiated forward
        and in reverse (experimental); a second event before the final
        time, an event at it and an immediate re-crossing are refused.
    ``VariableScaling``, ``ConstraintScaling``: the exact chain-rule maps of a
        positive diagonal change of variables ``x = S z`` (gradient, Hessian,
        Jacobian, Hessian-vector action) and of constraint-row and objective
        scaling (multipliers and the stationarity residual) (experimental;
        ADR-0393).

    ``TruncatedSeries``, ``taylor_expand``: Taylor coefficients of a
        program to a chosen order in several variables, and ``TaylorMap``
        for a vector function with checked composition; no bound on the
        truncation error (experimental; ADR-0560). ``complex_expansion``
        gives the coefficients of an analytic function at a complex
        number (experimental; ADR-0643). The whole vocabulary is in
        ``uncertis.numerics.differential_algebra``.
    ``flow_expansion``, ``gaussian_moments_of_map``: the Taylor map of
        the discrete flow of an explicit one-step integrator in the
        initial state and in parameters (``FlowExpansion``), and the
        mean and covariance of a Gaussian under a polynomial map without
        sampling; the discretization error of the integrator and the
        truncation error of the polynomial are not bounded
        (experimental; ADR-0561).
    ``sparse_jacobian``, ``sparse_hessian``: a sparse Jacobian or Hessian
        from a detected or supplied ``SparsityPattern`` in as many
        derivative sweeps as a coloring needs, with the counts in the
        result (experimental; ADR-0560). The colorings, validators and
        recovery routines are in ``uncertis.numerics.autodiff.sparse``.
    ``TaylorFlow``: integration of an ordinary differential equation by its
        Taylor series, near the rounding level, with dense output,
        derivatives in the initial state and crossings of a section
        (experimental; ADR-0619). ``integrate_ensemble`` runs it for many
        trajectories at once with NumPy. ``trace_program`` records a function once
        for every arithmetic of the library; results with a *proved* error
        are in ``uncertis.numerics.verified``.

Assumptions:
    Integrands return finite real numbers wherever the rule places weight,
    and the reported error estimates assume a smooth (double-exponential:
    analytic) integrand between the points the caller knows about; they
    are estimates, not guaranteed bounds. Automatic differentiation sees
    only code written with arithmetic operators, comparisons, ``abs``, and
    ``admath`` functions.

Common pitfalls:
    - ``integrate`` neither raises nor warns when it misses its error
      target; read ``result.converged`` and ``result.error_estimate``.
    - The default target is relative (``abs_tol=0.0``,
      ``rel_tol=1e-10``), so an integral whose value is zero cannot be
      certified: ``integrate(math.sin, 0.0, 2 * math.pi)`` returns
      ``converged=False``; pass ``abs_tol`` for such integrals. The related
      ``tanh_sinh`` names its targets differently (``tolerance=1e-11``,
      ``absolute_tolerance=0.0``).
    - Limits must satisfy ``lower < upper``; reversed limits raise
      ``ValueError`` instead of flipping the sign.
    - ``composite_simpson`` requires an even ``intervals`` and, like
      ``composite_trapezoid``, reports no error estimate.
    - ``math.exp(x)``, ``float(x)``, and other float-only code raise
      ``AutodiffUnsupportedError`` (a ``TypeError``) on a dual number; use
      ``admath.exp`` and friends. At a kink such as ``abs`` at zero the
      derivative is defined as 0.

Guide: docs/prerequisites/numerical-integration.md

References:
    [REF-PIESSENS-QUADPACK-1983] (Gauss-Kronrod and its error estimate),
    [REF-TAKAHASI-MORI-1974] and [REF-MORI-SUGIHARA-2001]
    (double-exponential rules), [REF-DAVIS-RABINOWITZ-1984] (composite
    rules), [REF-GRIEWANK-WALTHER-2008] (automatic differentiation),
    [REF-HAIRER-NORSETT-WANNER-1993] (explicit ODE integration and event
    location).

"""

from uncertis.numerics.autodiff.cache import (
    CacheStatistics,
    EvaluationContext,
    EvaluationKey,
    EvaluationRecord,
    StaleEvaluationError,
    ThreadOwnershipError,
    point_bytes,
)
from uncertis.numerics.autodiff.capabilities import (
    CAPABILITIES,
    SECOND_APPROXIMATED,
    SECOND_EXACT,
    SECOND_UNAVAILABLE,
    CapabilityCheck,
    CapabilityError,
    ProductEvaluation,
    ProductPairCheck,
    ProductProvider,
    autodiff_provider,
    dot_test,
    finite_difference_provider,
    symmetry_test,
)
from uncertis.numerics.autodiff.forward import (
    AutodiffUnsupportedError,
    Dual,
    admath,
    derivative,
    gradient,
    hessian,
    jacobian,
    value_and_gradient,
    value_gradient_and_hessian,
)
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.autodiff.networks import ACTIVATIONS, MLP
from uncertis.numerics.autodiff.oracle import GRADIENT_OPTIONS, GradientEvaluator
from uncertis.numerics.autodiff.products import (
    DerivativeProduct,
    jacobian_vector_product,
    strict_kinks,
    value_and_hvp,
    value_and_vjp,
)
from uncertis.numerics.autodiff.reverse import (
    NonDifferentiableError,
    ReverseVariable,
    hessian_vector_product,
    reverse_gradient,
    reverse_hessian,
    reverse_jacobian,
    reverse_value_and_gradient,
    reverse_value_gradient_and_hessian,
    vector_jacobian_product,
)
from uncertis.numerics.autodiff.sparse import (
    SparsityPattern,
    acyclic_coloring,
    column_coloring,
    hessian_sparsity,
    jacobian_sparsity,
    sparse_hessian,
    sparse_jacobian,
    star_coloring,
)
from uncertis.numerics.benchmark.profiles import (
    DataProfile,
    PerformanceProfile,
    data_profile,
    first_converged_evaluation,
    performance_profile,
    performance_ratios,
)
from uncertis.numerics.benchmark.reference import (
    ReferenceComparison,
    compare_to_reference,
    exact_regularized_beta,
    reference_erf,
    reference_erfc,
    reference_exp,
    reference_log,
    reference_log_gamma,
    reference_normal_cdf,
    reference_normal_quantile,
    reference_pi,
    reference_regularized_beta,
    reference_regularized_gamma_p,
    reference_regularized_gamma_q,
    ulp_error,
)
from uncertis.numerics.checked import (
    CheckedLinearSolve,
    solve_linear_checked,
)
from uncertis.numerics.differential_algebra import (
    ComplexSeries,
    FlowExpansion,
    MonomialBasis,
    TaylorMap,
    TruncatedSeries,
    complex_expansion,
    flow_expansion,
    gaussian_moments_of_map,
    monomial_basis,
    series_variables,
    taylor_expand,
)
from uncertis.numerics.evidence import (
    ERROR_KINDS,
    EVIDENCE_SCHEMA_VERSION,
    EVIDENCE_STATUSES,
    NumericalEvidence,
    PrecisionStep,
)
from uncertis.numerics.gradient_provider import (
    GRADIENT_METHODS,
    ApproximateGradientError,
    EvaluatorGradientProvider,
    ExactOnlyProvider,
    GradientComparison,
    GradientProvider,
    GradientResult,
    ProductGradientProvider,
    Rk4AdjointProvider,
    Rk4EventAdjointProvider,
    Rk4EventResetAdjointProvider,
    compare_gradients,
)
from uncertis.numerics.implicit.kkt import (
    ACTIVE_SET_TOLERANCE,
    CONDITION_METHOD,
    FINITE_DIFFERENCE_STEPS,
    KKT_RECORD_TOLERANCE,
    KKT_SOLUTION_FLOOR,
    OPERATOR_CONDITION_METHOD,
    OPERATOR_NOT_ESTABLISHED,
    OPERATOR_SINGULAR_WITNESS,
    OPERATOR_SOLUTION_TOLERANCE,
    REGULARIZED_LABEL,
    SOLUTION_DERIVATIVE_TOLERANCE,
    ActiveSetClassification,
    ApproximateBilevelResult,
    BilevelObjective,
    BilevelResult,
    DotTestResult,
    FiniteDifferenceRow,
    FiniteDifferenceStudy,
    ImplicitSolutionMap,
    InnerSolution,
    KKTPoint,
    KKTSolutionMap,
    OperatorDerivativeCertificate,
    OperatorKKTProblem,
    OperatorSolutionMap,
    ParametricKKTProblem,
    RegularizedAdjoint,
    RegularizedDerivativeCertificate,
    RegularizedKKTMap,
    RegularizedTangent,
    SolutionAdjoint,
    SolutionDerivativeCertificate,
    SolutionDerivativeInputError,
    SolutionTangent,
    classify_active_set,
    finite_difference_study,
    kkt_solution_map,
    operator_kkt_solution_map,
    operator_problem_from_dense,
    regularized_kkt_solution_map,
)
from uncertis.numerics.implicit.nlp_adapter import (
    NLP_KKT_THRESHOLD,
    NLP_MARGIN_TOLERANCE,
    NLP_SIGN_TOLERANCE,
    AdapterCounts,
    BatchedAdjoints,
    BatchedTangents,
    NLPBlockLike,
    NLPGateReport,
    NLPGoal,
    NLPProblemLike,
    NLPResultLike,
    NLPSolutionAdjoint,
    NLPSolutionMap,
    NLPSolutionTangent,
    ParameterDerivativeCheck,
    ParametricNLP,
    PrimalJacobian,
    ResolveCheck,
    ScaledKKTRecord,
    check_parameter_derivatives,
    nlp_solution_map,
    resolve_check,
)
from uncertis.numerics.implicit.scaling import ConstraintScaling, VariableScaling
from uncertis.numerics.implicit.tangent_adjoint import (
    IMPLICIT_RESIDUAL_TOLERANCE,
    IMPLICIT_TOLERANCE,
    IMPLICIT_U_FLOOR,
    ImplicitAdjoint,
    ImplicitCertificate,
    ImplicitDerivativeError,
    ImplicitTangent,
    PrimalNotConvergedError,
    SingularSystemError,
    linear_implicit_adjoint,
    linear_implicit_tangent,
    residual_implicit_adjoint,
    residual_implicit_tangent,
)
from uncertis.numerics.ode.adjoint import AdjointGradient, rk4_adjoint_gradient
from uncertis.numerics.ode.ensemble import EnsembleSolution, integrate_ensemble
from uncertis.numerics.ode.event_adjoint import (
    EventAdjointGradient,
    rk4_event_adjoint_gradient,
)
from uncertis.numerics.ode.event_reset import (
    EventResetAdjointGradient,
    EventResetError,
    EventResetSensitivity,
    rk4_event_reset_adjoint_gradient,
    rk4_event_reset_sensitivity,
)
from uncertis.numerics.ode.event_sensitivity import (
    EventNotFoundError,
    EventSensitivity,
    FixedTimeSensitivity,
    NonTransversalEventError,
    UnresolvedEventError,
    rk4_event_sensitivity,
    rk4_state_sensitivity,
)
from uncertis.numerics.ode.fixed_step import (
    EVENT_LOCATIONS,
    METHOD_ORDERS,
    ODE_METHODS,
    EventSolution,
    FixedStepTrajectory,
    integrate_fixed_step,
    integrate_to_event,
)
from uncertis.numerics.ode.taylor_series import (
    SectionCrossing,
    TaylorFlow,
    TaylorSolution,
    TaylorStep,
    polynomial_roots_on_unit,
)
from uncertis.numerics.quadrature.composite import (
    QuadratureResult,
    composite_simpson,
    composite_trapezoid,
)
from uncertis.numerics.quadrature.double_exponential import DEQuadrature, tanh_sinh
from uncertis.numerics.quadrature.gauss import normal_gauss_rule, uniform_gauss_rule
from uncertis.numerics.quadrature.gauss_kronrod import gauss_kronrod
from uncertis.numerics.quadrature.integration import integrate
from uncertis.numerics.quadrature.result import IntegrationResult
from uncertis.numerics.quadrature.transforms import (
    exp_sinh,
    sinh_sinh,
    tanh_sinh_interval,
)
from uncertis.numerics.special.polygamma import (
    EULER_GAMMA,
    digamma,
    log_minus_digamma,
    trigamma,
)

__all__ = [
    "EnsembleSolution",
    "Program",
    "SectionCrossing",
    "TaylorFlow",
    "TaylorSolution",
    "TaylorStep",
    "integrate_ensemble",
    "polynomial_roots_on_unit",
    "trace_program",
    "IMPLICIT_RESIDUAL_TOLERANCE",
    "IMPLICIT_U_FLOOR",
    "IMPLICIT_TOLERANCE",
    "ImplicitAdjoint",
    "ImplicitCertificate",
    "ImplicitDerivativeError",
    "ImplicitTangent",
    "PrimalNotConvergedError",
    "SingularSystemError",
    "linear_implicit_adjoint",
    "linear_implicit_tangent",
    "residual_implicit_adjoint",
    "residual_implicit_tangent",
    "AutodiffUnsupportedError",
    "DEQuadrature",
    "DerivativeProduct",
    "EULER_GAMMA",
    "Dual",
    "GRADIENT_OPTIONS",
    "GradientEvaluator",
    "GRADIENT_METHODS",
    "ApproximateGradientError",
    "EvaluatorGradientProvider",
    "ExactOnlyProvider",
    "GradientComparison",
    "GradientProvider",
    "GradientResult",
    "ProductGradientProvider",
    "Rk4AdjointProvider",
    "Rk4EventAdjointProvider",
    "Rk4EventResetAdjointProvider",
    "compare_gradients",
    "IntegrationResult",
    "NonDifferentiableError",
    "QuadratureResult",
    "ReverseVariable",
    "admath",
    "ACTIVATIONS",
    "MLP",
    "composite_simpson",
    "composite_trapezoid",
    "derivative",
    "digamma",
    "exp_sinh",
    "gauss_kronrod",
    "gradient",
    "hessian",
    "hessian_vector_product",
    "integrate",
    "jacobian",
    "jacobian_vector_product",
    "log_minus_digamma",
    "reverse_gradient",
    "reverse_hessian",
    "reverse_jacobian",
    "reverse_value_and_gradient",
    "reverse_value_gradient_and_hessian",
    "sinh_sinh",
    "strict_kinks",
    "tanh_sinh",
    "tanh_sinh_interval",
    "trigamma",
    "value_and_gradient",
    "value_and_hvp",
    "value_and_vjp",
    "value_gradient_and_hessian",
    "vector_jacobian_product",
    "ComplexSeries",
    "FlowExpansion",
    "MonomialBasis",
    "SparsityPattern",
    "TaylorMap",
    "TruncatedSeries",
    "acyclic_coloring",
    "column_coloring",
    "complex_expansion",
    "flow_expansion",
    "gaussian_moments_of_map",
    "hessian_sparsity",
    "jacobian_sparsity",
    "monomial_basis",
    "series_variables",
    "sparse_hessian",
    "sparse_jacobian",
    "star_coloring",
    "taylor_expand",
    "DataProfile",
    "PerformanceProfile",
    "ReferenceComparison",
    "compare_to_reference",
    "data_profile",
    "exact_regularized_beta",
    "first_converged_evaluation",
    "performance_profile",
    "performance_ratios",
    "reference_erf",
    "reference_erfc",
    "reference_exp",
    "reference_log",
    "reference_log_gamma",
    "reference_normal_cdf",
    "reference_normal_quantile",
    "reference_pi",
    "reference_regularized_beta",
    "reference_regularized_gamma_p",
    "reference_regularized_gamma_q",
    "ulp_error",
    "EVENT_LOCATIONS",
    "METHOD_ORDERS",
    "ODE_METHODS",
    "EventSolution",
    "FixedStepTrajectory",
    "integrate_fixed_step",
    "integrate_to_event",
    "EventSensitivity",
    "FixedTimeSensitivity",
    "EventNotFoundError",
    "NonTransversalEventError",
    "UnresolvedEventError",
    "rk4_event_sensitivity",
    "rk4_state_sensitivity",
    "AdjointGradient",
    "rk4_adjoint_gradient",
    "EventAdjointGradient",
    "rk4_event_adjoint_gradient",
    "EventResetSensitivity",
    "EventResetAdjointGradient",
    "EventResetError",
    "rk4_event_reset_sensitivity",
    "rk4_event_reset_adjoint_gradient",
    "ConstraintScaling",
    "VariableScaling",
    "ACTIVE_SET_TOLERANCE",
    "CONDITION_METHOD",
    "FINITE_DIFFERENCE_STEPS",
    "KKT_RECORD_TOLERANCE",
    "KKT_SOLUTION_FLOOR",
    "OPERATOR_CONDITION_METHOD",
    "OPERATOR_NOT_ESTABLISHED",
    "OPERATOR_SINGULAR_WITNESS",
    "OPERATOR_SOLUTION_TOLERANCE",
    "REGULARIZED_LABEL",
    "SOLUTION_DERIVATIVE_TOLERANCE",
    "ActiveSetClassification",
    "ApproximateBilevelResult",
    "BilevelObjective",
    "BilevelResult",
    "DotTestResult",
    "FiniteDifferenceRow",
    "FiniteDifferenceStudy",
    "ImplicitSolutionMap",
    "InnerSolution",
    "KKTPoint",
    "KKTSolutionMap",
    "OperatorDerivativeCertificate",
    "OperatorKKTProblem",
    "OperatorSolutionMap",
    "ParametricKKTProblem",
    "RegularizedAdjoint",
    "RegularizedDerivativeCertificate",
    "RegularizedKKTMap",
    "RegularizedTangent",
    "SolutionAdjoint",
    "SolutionDerivativeCertificate",
    "SolutionDerivativeInputError",
    "SolutionTangent",
    "classify_active_set",
    "finite_difference_study",
    "kkt_solution_map",
    "operator_kkt_solution_map",
    "operator_problem_from_dense",
    "regularized_kkt_solution_map",
    "NLP_KKT_THRESHOLD",
    "NLP_MARGIN_TOLERANCE",
    "NLP_SIGN_TOLERANCE",
    "AdapterCounts",
    "BatchedAdjoints",
    "BatchedTangents",
    "NLPBlockLike",
    "NLPGateReport",
    "NLPGoal",
    "NLPProblemLike",
    "NLPResultLike",
    "NLPSolutionAdjoint",
    "NLPSolutionMap",
    "NLPSolutionTangent",
    "ParameterDerivativeCheck",
    "ParametricNLP",
    "PrimalJacobian",
    "ResolveCheck",
    "ScaledKKTRecord",
    "check_parameter_derivatives",
    "nlp_solution_map",
    "resolve_check",
    "CAPABILITIES",
    "SECOND_APPROXIMATED",
    "SECOND_EXACT",
    "SECOND_UNAVAILABLE",
    "CapabilityCheck",
    "CapabilityError",
    "ProductEvaluation",
    "ProductPairCheck",
    "ProductProvider",
    "autodiff_provider",
    "dot_test",
    "finite_difference_provider",
    "symmetry_test",
    "CacheStatistics",
    "EvaluationContext",
    "EvaluationKey",
    "EvaluationRecord",
    "StaleEvaluationError",
    "ThreadOwnershipError",
    "point_bytes",
    "ERROR_KINDS",
    "EVIDENCE_SCHEMA_VERSION",
    "EVIDENCE_STATUSES",
    "CheckedLinearSolve",
    "NumericalEvidence",
    "PrecisionStep",
    "solve_linear_checked",
    "normal_gauss_rule",
    "uniform_gauss_rule",
]
