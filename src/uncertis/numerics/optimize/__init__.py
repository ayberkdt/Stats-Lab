"""Dependency-free optimization, root finding, and numerical differentiation.

Local minimizers (BFGS with a strong-Wolfe line search, Nelder-Mead,
Levenberg-Marquardt), seeded multi-start, Adam for stochastic objectives,
Brent's bracketing root finder, and central finite differences. The
deterministic solvers return their evaluation count and a convergence flag;
Adam runs a fixed number of iterations and returns its loss trace.

Main entry points:
    ``minimize_bfgs``: smooth unconstrained or box-constrained minimization.
    ``minimize_nelder_mead``: derivative-free minimization for noisy or
        non-smooth objectives.
    ``least_squares``: Levenberg-Marquardt for a vector of residuals.
    ``gauss_newton_covariance``: asymptotic parameter covariance
        ``s^2 (J'J)^-1`` of a least-squares fit.
    ``brent_root``: scalar root inside a sign-changing bracket.
    ``multi_start``: seeded random restarts of a local minimizer in a box.
    ``central_gradient``: central-difference gradient with its call count.
    ``ista``, ``fista``, ``primal_dual_hybrid_gradient``, ``admm`` and the
        proximal maps (experimental, 0.28): non-smooth convex optimization
        on matrix-free operators; ``trust_region_newton_cg`` with
        ``steihaug_cg`` for Hessian-action Newton steps.
    ``sparse_least_squares``, ``sparse_derivative_problem`` and the
        sparse derivative providers (experimental): compressed sparse
        Jacobians and Hessians for the matrix-free least-squares solver
        and the sparse interior-point method.
    ``solve_conic``, ``solve_linear_program``, ``solve_semidefinite_program``
        (experimental): linear, second-order cone and semidefinite programs
        with certificates of infeasibility. Global polynomial optimization
        with exact proofs is in ``uncertis.numerics.optimize.polynomial``.

Assumptions:
    The minimizers find a local minimum near the start; nothing certifies a
    global one. BFGS and the finite differences assume a smooth objective,
    ``least_squares`` a residual vector of fixed length, and
    ``gauss_newton_covariance`` a model that is locally linear in the
    parameters with independent residuals of equal variance.

Common pitfalls:
    - Hitting an iteration limit returns a result with
      ``converged=False`` (a message starting ``"iteration limit
      reached"``) instead of raising; check ``result.converged`` before
      using ``result.x``.
    - ``LeastSquaresResult.cost`` is ``0.5 ||r||^2``, half the residual sum
      of squares; ``gauss_newton_covariance`` estimates the noise variance
      as ``2 cost / (m - n)`` unless ``noise_variance`` is given, and
      raises when ``m <= n``.
    - Seeds default differently: ``multi_start(seed=None)`` draws fresh
      entropy, whereas ``adam_minimize`` defaults to ``seed=0``.
      ``multi_start`` also needs finite bounds to draw its starts.
    - ``central_gradient``, ``central_hessian``, and ``central_jacobian``
      return a ``(value, calls)`` pair, not the derivative alone.
    - ``minimize_nelder_mead`` reports ``gradient_norm`` as ``nan``, and
      ``minimize_bfgs`` tests the gradient norm against an absolute
      ``gradient_tolerance`` (``1e-8``), so rescaling the objective changes
      when it stops.

These solvers are deliberately small and transparent: each returns its
evaluation count and a convergence flag instead of silently returning the last
iterate. They serve reliability (design points), inverse problems (least
squares and MAP estimates), and surrogate hyperparameter fitting.

One module per solver family (ADR-0096), grouped by problem class in
subpackages (ADR-0452); the names below are relative to this package:

- ``finite_differences``: ``central_gradient``, ``forward_gradient``,
  ``central_jacobian``, ``central_hessian``, and
  ``checked_central_jacobian`` (a Jacobian with a per-entry error estimate
  and status, returned as ``CheckedJacobian``);
- ``unconstrained.bfgs``: ``minimize_bfgs`` and its strong-Wolfe line search;
- ``unconstrained.nelder_mead``: ``minimize_nelder_mead``;
- ``unconstrained.multistart``: ``multi_start``;
- ``unconstrained.bounds``: ``BoxTransform``;
- ``least_squares.nonlinear_least_squares``: ``least_squares``
  (Levenberg-Marquardt) and ``gauss_newton_covariance``;
- ``root_finding``: ``brent_root``;
- ``stochastic.adam``: ``adam_minimize``;
- ``stochastic.sgd``: ``sgd_minimize`` (projected SGD, momentum,
  Polyak-Ruppert averaging; experimental);
- ``stochastic.variance_reduced``: ``svrg_minimize`` and ``saga_minimize``
  (finite-sum variance reduction with an optional box; experimental) and the
  checked hypotheses of their convergence theorems (``svrg_theorem_check``,
  ``saga_theorem_check``);
- ``stochastic.sample_average``: scenario provider with seed lineage,
  fixed-batch and replicated sample-average approximation (experimental);
- ``results``: ``OptimizationResult``, ``LeastSquaresResult``, ``RootResult``,
  ``MultiStartResult``;
- ``constrained``, ``convex`` and ``manifold``: SQP and interior-point
  methods, quadratic programs and proximal methods, and Riemannian solvers.

The private ``_common`` holds the callable aliases, machine epsilon, and value
validation that several families share.

Guide: docs/prerequisites/optimization.md

References:
    [REF-NOCEDAL-WRIGHT-2006] (BFGS, line searches, least squares),
    [REF-MORE-1978] (Levenberg-Marquardt), [REF-BRENT-1973] (root
    finding), [REF-SEBER-WILD-2003] (Gauss-Newton covariance),
    [REF-KINGMA-BA-2015] (Adam), [REF-BECK-TEBOULLE-2009],
    [REF-CHAMBOLLE-POCK-2011], [REF-BOYD-ETAL-2011] (proximal methods),
    [REF-STEIHAUG-1983] (trust region), [REF-VANDENBERGHE-BOYD-1996] (conic
    programs).

"""

from uncertis.numerics.optimize.constrained.filter_line_search import (
    FeasibilityFilter,
    FilterNLPResult,
    FilterOptions,
    FilterStatistics,
    RestorationOutcome,
    restore_feasibility,
)
from uncertis.numerics.optimize.constrained.interior_point import (
    InteriorPointResult,
    SecondOrderStatistics,
    VariableScalingReport,
    minimize_interior_point,
)
from uncertis.numerics.optimize.constrained.interior_point_sparse import (
    SparseConstraintBlock,
    SparseInteriorPointResult,
    SparseNonlinearProblem,
    StepSolveRecord,
    minimize_interior_point_sparse,
)
from uncertis.numerics.optimize.constrained.nlp import (
    BarrierRecord,
    ConstraintBlock,
    DerivativeCheck,
    EvaluationCounts,
    InfeasibilityCertificate,
    NLPDiagnostics,
    NLPEvaluationError,
    NLPKKTResidual,
    NLPResult,
    NonlinearProblem,
    check_problem_derivatives,
    nlp_kkt_residual,
)
from uncertis.numerics.optimize.constrained.sqp import (
    SQPRecord,
    SQPResult,
    minimize_sqp,
)
from uncertis.numerics.optimize.convex.cones import (
    Cone,
    matrix_to_vector,
    vector_to_matrix,
)
from uncertis.numerics.optimize.convex.conic import (
    ConicResult,
    solve_conic,
    solve_linear_program,
    solve_semidefinite_program,
)
from uncertis.numerics.optimize.convex.equality_qp import (
    EqualityQPResult,
    KKTResidual,
    kkt_residual,
    solve_equality_qp,
)
from uncertis.numerics.optimize.convex.inequality_qp import (
    ConvexQPResult,
    InequalityKKTResidual,
    QPInfeasibilityCertificate,
    RecessionCertificate,
    box_constraint_rows,
    solve_convex_qp,
    verify_infeasibility_certificate,
    verify_recession_direction,
)
from uncertis.numerics.optimize.convex.proximal import (
    ADMMResult,
    PDHGResult,
    ProximalGradientResult,
    ProxMap,
    admm,
    fista,
    ista,
    primal_dual_hybrid_gradient,
    project_box,
    project_l2_ball,
    project_linf_ball,
    project_pointwise_l2_ball,
    prox_elastic_net,
    prox_group_l2,
    prox_l1,
    prox_nonnegative_l1,
    prox_pointwise_l2,
    soft_threshold,
)
from uncertis.numerics.optimize.finite_differences import (
    JACOBIAN_CHECK_STATUSES,
    CheckedJacobian,
    central_gradient,
    central_hessian,
    central_jacobian,
    checked_central_jacobian,
    forward_gradient,
)
from uncertis.numerics.optimize.least_squares.checked import (
    CheckedLeastSquares,
    least_squares_checked,
)
from uncertis.numerics.optimize.least_squares.nonlinear_least_squares import (
    gauss_newton_covariance,
    least_squares,
)
from uncertis.numerics.optimize.least_squares.operator_least_squares import (
    OperatorLeastSquaresResult,
    OperatorLMIteration,
    derivative_product_callbacks,
    jacobian_operator,
    operator_least_squares,
)
from uncertis.numerics.optimize.manifold.embedded import (
    EuclideanSpace,
    HessianManifold,
    Manifold,
    PolarStiefel,
    ProductManifold,
    RetractionCheck,
    SpecialOrthogonal3,
    Sphere,
    Stiefel,
    TransportManifold,
    check_retraction,
    require_manifold,
)
from uncertis.numerics.optimize.manifold.first_order import (
    GradientCheck,
    RiemannianResult,
    check_gradient,
    riemannian_conjugate_gradient,
    riemannian_hessian_eigenvalues,
    riemannian_steepest_descent,
)
from uncertis.numerics.optimize.manifold.fixed_rank import FixedRankMatrices
from uncertis.numerics.optimize.manifold.grassmann import Grassmann
from uncertis.numerics.optimize.manifold.lbfgs import (
    RiemannianLBFGSResult,
    VectorTransportCheck,
    check_vector_transport,
    riemannian_lbfgs,
)
from uncertis.numerics.optimize.manifold.spd import SymmetricPositiveDefinite
from uncertis.numerics.optimize.manifold.trust_region import (
    RiemannianTrustRegionIteration,
    RiemannianTrustRegionResult,
    SecondOrderCheck,
    check_second_order,
    riemannian_trust_region,
)
from uncertis.numerics.optimize.results import (
    LeastSquaresResult,
    MultiStartResult,
    OptimizationResult,
    RootResult,
)
from uncertis.numerics.optimize.root_finding import brent_root
from uncertis.numerics.optimize.sparse_derivatives import (
    SparseDerivativeProblem,
    SparseHessianProvider,
    SparseJacobianProvider,
    SparseLeastSquaresResult,
    SparseWeightedHessianProvider,
    sparse_derivative_problem,
    sparse_least_squares,
)
from uncertis.numerics.optimize.stochastic.adam import AdamResult, adam_minimize
from uncertis.numerics.optimize.stochastic.sample_average import (
    SAAResult,
    SAAValidationReport,
    SampleAverageObjective,
    SampleFailureError,
    Scenario,
    ScenarioProvider,
    ScenarioSet,
    finite_sum_objective,
    replicated_saa,
    solve_saa,
    streaming_objective,
)
from uncertis.numerics.optimize.stochastic.sgd import (
    PowerDecayStep,
    SGDResult,
    box_gradient_mapping,
    sgd_minimize,
)
from uncertis.numerics.optimize.stochastic.variance_reduced import (
    ConvergenceTheoremCheck,
    TheoremHypothesis,
    VarianceReducedResult,
    saga_initial_quantity,
    saga_minimize,
    saga_theorem_check,
    sample_ids,
    svrg_minimize,
    svrg_theorem_check,
    uniform_component_objective,
)
from uncertis.numerics.optimize.unconstrained.bfgs import minimize_bfgs
from uncertis.numerics.optimize.unconstrained.bounds import BoxTransform
from uncertis.numerics.optimize.unconstrained.box_projected import (
    BoxKKTReport,
    BoxResult,
    box_kkt_report,
    minimize_box_projected,
    projected_gradient_residual,
)
from uncertis.numerics.optimize.unconstrained.lbfgs import (
    LBFGSResult,
    minimize_lbfgs,
    two_loop_direction,
)
from uncertis.numerics.optimize.unconstrained.multistart import multi_start
from uncertis.numerics.optimize.unconstrained.nelder_mead import minimize_nelder_mead
from uncertis.numerics.optimize.unconstrained.trust_region import (
    SteihaugResult,
    TrustRegionIteration,
    TrustRegionResult,
    steihaug_cg,
    trust_region_newton_cg,
)

__all__ = [
    "SparseDerivativeProblem",
    "SparseHessianProvider",
    "SparseJacobianProvider",
    "SparseLeastSquaresResult",
    "SparseWeightedHessianProvider",
    "sparse_derivative_problem",
    "sparse_least_squares",
    "OperatorLMIteration",
    "OperatorLeastSquaresResult",
    "derivative_product_callbacks",
    "jacobian_operator",
    "operator_least_squares",
    "EuclideanSpace",
    "FixedRankMatrices",
    "Grassmann",
    "GradientCheck",
    "HessianManifold",
    "Manifold",
    "PolarStiefel",
    "ProductManifold",
    "RetractionCheck",
    "RiemannianLBFGSResult",
    "RiemannianResult",
    "RiemannianTrustRegionIteration",
    "RiemannianTrustRegionResult",
    "SecondOrderCheck",
    "SpecialOrthogonal3",
    "Sphere",
    "Stiefel",
    "SymmetricPositiveDefinite",
    "TransportManifold",
    "VectorTransportCheck",
    "check_gradient",
    "check_retraction",
    "check_vector_transport",
    "check_second_order",
    "require_manifold",
    "riemannian_conjugate_gradient",
    "riemannian_lbfgs",
    "riemannian_hessian_eigenvalues",
    "riemannian_steepest_descent",
    "riemannian_trust_region",
    "SteihaugResult",
    "TrustRegionIteration",
    "TrustRegionResult",
    "steihaug_cg",
    "trust_region_newton_cg",
    "ADMMResult",
    "PDHGResult",
    "ProxMap",
    "ProximalGradientResult",
    "admm",
    "fista",
    "ista",
    "primal_dual_hybrid_gradient",
    "project_box",
    "project_l2_ball",
    "project_linf_ball",
    "project_pointwise_l2_ball",
    "prox_elastic_net",
    "prox_group_l2",
    "prox_l1",
    "prox_nonnegative_l1",
    "prox_pointwise_l2",
    "soft_threshold",
    "AdamResult",
    "BoxKKTReport",
    "BoxResult",
    "BoxTransform",
    "LBFGSResult",
    "MultiStartResult",
    "LeastSquaresResult",
    "OptimizationResult",
    "RootResult",
    "adam_minimize",
    "box_kkt_report",
    "brent_root",
    "central_gradient",
    "central_hessian",
    "central_jacobian",
    "checked_central_jacobian",
    "CheckedJacobian",
    "CheckedLeastSquares",
    "JACOBIAN_CHECK_STATUSES",
    "forward_gradient",
    "gauss_newton_covariance",
    "least_squares",
    "least_squares_checked",
    "minimize_bfgs",
    "minimize_box_projected",
    "minimize_lbfgs",
    "minimize_nelder_mead",
    "multi_start",
    "BarrierRecord",
    "ConstraintBlock",
    "DerivativeCheck",
    "EvaluationCounts",
    "InfeasibilityCertificate",
    "NLPDiagnostics",
    "NLPEvaluationError",
    "NLPKKTResidual",
    "NLPResult",
    "NonlinearProblem",
    "check_problem_derivatives",
    "InteriorPointResult",
    "SecondOrderStatistics",
    "VariableScalingReport",
    "minimize_interior_point",
    "SQPRecord",
    "SQPResult",
    "minimize_sqp",
    "minimize_interior_point_sparse",
    "FeasibilityFilter",
    "FilterNLPResult",
    "FilterOptions",
    "FilterStatistics",
    "RestorationOutcome",
    "restore_feasibility",
    "SparseConstraintBlock",
    "SparseInteriorPointResult",
    "SparseNonlinearProblem",
    "StepSolveRecord",
    "nlp_kkt_residual",
    "EqualityQPResult",
    "KKTResidual",
    "kkt_residual",
    "solve_equality_qp",
    "ConvexQPResult",
    "InequalityKKTResidual",
    "QPInfeasibilityCertificate",
    "RecessionCertificate",
    "box_constraint_rows",
    "solve_convex_qp",
    "verify_infeasibility_certificate",
    "verify_recession_direction",
    "projected_gradient_residual",
    "two_loop_direction",
    "PowerDecayStep",
    "SAAResult",
    "SAAValidationReport",
    "SGDResult",
    "SampleAverageObjective",
    "SampleFailureError",
    "Scenario",
    "ScenarioProvider",
    "ScenarioSet",
    "box_gradient_mapping",
    "finite_sum_objective",
    "replicated_saa",
    "sgd_minimize",
    "solve_saa",
    "streaming_objective",
    "ConvergenceTheoremCheck",
    "TheoremHypothesis",
    "VarianceReducedResult",
    "saga_initial_quantity",
    "saga_minimize",
    "saga_theorem_check",
    "sample_ids",
    "svrg_minimize",
    "svrg_theorem_check",
    "uniform_component_objective",
    "Cone",
    "matrix_to_vector",
    "vector_to_matrix",
    "ConicResult",
    "solve_conic",
    "solve_linear_program",
    "solve_semidefinite_program",
]
