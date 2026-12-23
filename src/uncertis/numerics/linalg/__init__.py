"""Dependency-free dense linear algebra shared by every higher layer.

The dense kernels of the ``n^3`` consumers are reached through a selectable
:class:`DenseBackend` (ADR-0081): the default ``"python"`` backend wraps the
routines below unchanged, and an optional ``"numpy"`` backend is loaded only
on explicit selection with :func:`set_backend` or :func:`use_backend`.

Main entry points:
    ``cholesky``: lower factor ``L`` of a positive-definite matrix,
        ``A = L L'``.
    ``solve_spd``: solve ``A x = b`` for a symmetric positive-definite ``A``.
    ``log_det_spd``: ``log det A`` from the Cholesky factor.
    ``lu_solve``: solve a general square system by pivoted LU.
    ``symmetric_eigen``: eigenvalues and eigenvectors of a symmetric matrix
        by Jacobi rotations.
    ``householder_qr``: thin QR of a tall matrix that flags numerically
        dependent columns.
    ``eigen_nonsymmetric``: eigenvalues and eigenvectors of a general real
        matrix. ``balance``: the scaling that makes it independent of units.
    ``singular_value_decomposition``: thin SVD by one-sided Jacobi
        rotations, with ``pseudo_inverse`` and ``numerical_rank``.
    ``use_backend``: select a dense backend for the duration of a ``with``
        block.
    ``WhiteningCholeskyFactorization`` (experimental, ADR-0358):
        ``whitened_squared_norms`` of ``k`` centred columns against one
        retained factor, the block step of the batch Gaussian log density.
    ``ReusableCholeskyFactorization``, ``SymmetryGuardedBackend``,
    ``scaled_residual`` and ``check_symmetric`` (experimental, ADR-0348):
        ``solve_many`` for ``k`` right-hand sides against one retained
        factor, the normwise backward error of a computed solution, and the
        opt-in symmetry refusal of ``cholesky``/``solve_spd``
        (``symmetry_tolerance``).
    ``LinearOperator`` and the operator classes (experimental, 0.28):
        matrix-free maps with ``matvec`` and the Euclidean transpose
        ``rmatvec``, composition, stacking, counting, ``adjoint_test`` and
        ``weighted_adjoint``.
    ``DiagonalCovariance``, ``DenseCovariance``, ``BlockDiagonalCovariance``:
        covariance factors with whitening, solves and log-determinants.
    ``cgls``, ``lsqr``, ``lsmr``, ``conjugate_gradient``, ``minres``:
        matrix-free Krylov solvers (``conjugate_gradient`` takes an optional
        preconditioner; ``jacobi_preconditioner`` and
        ``block_jacobi_preconditioner`` build one); ``power_iteration``,
        ``lanczos_eigenpairs``, ``hutchinson_trace``, ``deflated_hutchinson_trace``
        (a subspace plus probes at the same budget), ``stochastic_lanczos_logdet``
        and ``randomized_svd`` for spectra, traces and log-determinants.
    ``CSRMatrix``, ``CSCMatrix``, ``COOBuilder``, ``from_triplets``
    (experimental, ADR-0383): immutable sparse matrices that are
        ``LinearOperator`` objects (``matvec``, ``rmatvec``, ``O(nnz + m + n)``
        transpose, ``sparse_symmetry_report``, a size-limited ``to_dense``),
        with the assemblies ``sparse_poisson_1d``, ``sparse_poisson_2d``
        and ``assemble_bar_stiffness``.
    ``sparse_cholesky``, ``sparse_ldl_quasidefinite`` (experimental, ADR-0427):
        sparse direct factorizations of a symmetric positive definite and of
        a quasi-definite matrix with a fill-reducing ordering
        (``reverse_cuthill_mckee``, ``minimum_degree_ordering``), the
        elimination tree and the fill pattern computed before the values
        (``symbolic_cholesky``), and a refusal, never a shift, for a pivot
        that is not positive.
    ``sparse_lu_factor`` (experimental, ADR-0431): a left-looking sparse LU of a
        nonsymmetric matrix, ``P A Q = L U``, with threshold partial pivoting,
        a column ordering from ``sparse_factorization`` on the pattern of
        ``A'A`` or ``A + A'``, ``solve``, ``solve_transpose`` and
        ``solve_many``, fill and operation counts, the pivot growth, and a
        refusal (structural or numerical, with the failing column) for a
        singular matrix; ``structural_rank``; and the optional SciPy
        interoperability ``to_scipy_csr``, ``from_scipy_sparse`` and
        ``scipy_splu_solve`` (lazy import, a comparator only).
    ``SymmetricSemiseparable`` (experimental): semiseparable-plus-diagonal
        matrices in generator form with ``O(n r^2)`` product, ``L D L'``
        factorization, solve and log-determinant.
    ``matrix_exponential``, ``discretize_linear_sde``,
        ``stationary_covariance`` (experimental): linear time-invariant
        stochastic systems of small state dimension.

Assumptions:
    Matrices are finite, dense, and small enough for ``O(n^3)`` pure-Python
    work; they are passed as row sequences and returned as tuples of row
    tuples. Functions documented for symmetric input do not check symmetry.
    Results are floating-point and lose roughly ``log10(cond(A))`` digits.

Common pitfalls:
    - ``cholesky`` reads only the lower triangle and by default does not
      check symmetry: ``cholesky(((4.0, 100.0), (1.0, 4.0)))`` returns the
      factor of ``((4.0, 1.0), (1.0, 4.0))``. Pass a doubtful matrix through
      ``symmetrize``, which raises if it is not symmetric to tolerance, or
      give ``cholesky``/``solve_spd`` a ``symmetry_tolerance``, which refuses
      an asymmetric matrix before factorizing.
    - No jitter is added: a singular covariance raises ``ValueError`` in
      ``cholesky`` and ``solve_spd``. ``cholesky_semidefinite`` accepts
      positive-semidefinite input; adding a nugget is the caller's choice.
    - ``determinant`` returns ``0.0`` for a singular matrix while
      ``log_abs_determinant`` and ``lu_solve`` raise ``ValueError``;
      ``lu_solve`` calls a pivot singular when it is at most
      ``1e-14 max|A|``, a threshold relative to the matrix scale. Systems
      built from probabilities (``I - Q``, ``I - gamma P``) keep the older
      absolute floor ``1e-14 max(1, max|A|)`` through
      ``uncertis.numerics.linalg.dense.lu_solve_probability_scale``, which is not
      exported here.
    - ``symmetric_eigen`` returns eigenvalues in ascending order and the
      eigenvectors as the COLUMNS of the second result, not its rows.
      ``singular_value_decomposition`` returns singular values in DESCENDING
      order, singular vectors as columns, and signs fixed only up to a
      simultaneous flip of ``u_i`` and ``v_i``.
    - ``numerical_rank`` and ``pseudo_inverse`` take a tolerance RELATIVE to
      the largest singular value (default ``max(m, n) * 2^-52``).
    - ``set_backend`` changes the backend for the whole process and
      returns the previous one; prefer ``use_backend``, which restores it.
      ``available_backends`` lists registered names, not whether NumPy
      imports.

Guide: docs/prerequisites/linear-algebra.md

References:
    [REF-GOLUB-VANLOAN-2013] (Cholesky, LU, QR, and Jacobi algorithms),
    [REF-HESTENES-1958] (one-sided Jacobi SVD), [REF-PENROSE-1955]
    (pseudo-inverse),
    [REF-STRANG-2016] (concepts), [REF-HARRIS-ETAL-2020] (the optional
    NumPy backend), [REF-PAIGE-SAUNDERS-1982], [REF-FONG-SAUNDERS-2011],
    [REF-HALKO-MARTINSSON-TROPP-2011], [REF-HUTCHINSON-1989] (matrix-free
    solvers and estimators).

"""

from uncertis.numerics.linalg.amg import (
    AMGLevel,
    AMGPreconditioner,
    AMGSetupCost,
    amg_aggregate,
    amg_strength_of_connection,
    smoothed_aggregation_amg,
)
from uncertis.numerics.linalg.backend import (
    CholeskyFactorization,
    DenseBackend,
    NumPyBackend,
    PythonBackend,
    ReusableCholeskyFactorization,
    SymmetryGuardedBackend,
    WhiteningCholeskyFactorization,
    available_backends,
    get_backend,
    set_backend,
    use_backend,
)
from uncertis.numerics.linalg.banded import DominantFactor
from uncertis.numerics.linalg.covariance_like import (
    CovarianceFactorView,
    DenseMatrixCovariance,
    LowRankPlusDiagonalCovariance,
    as_covariance_like,
)
from uncertis.numerics.linalg.covariance_operators import (
    BlockDiagonalCovariance,
    DenseCovariance,
    DiagonalCovariance,
    ScaledIdentityCovariance,
    is_covariance_factor,
)
from uncertis.numerics.linalg.covariance_preconditioner import (
    KrylovResultWithBackwardError,
    PriorPreconditionedMisfit,
    PriorPreconditionedSolve,
    PriorPreconditioner,
    SplitPriorPreconditioning,
    attach_backward_error,
    prior_preconditioned_misfit,
    prior_preconditioner,
    solve_prior_preconditioned,
    split_prior_preconditioning,
)
from uncertis.numerics.linalg.deflated_trace import (
    DeflatedTraceEstimate,
    deflated_hutchinson_trace,
)
from uncertis.numerics.linalg.dense import (
    Matrix,
    ScaledResidual,
    Vector,
    add,
    as_matrix,
    as_vector,
    check_symmetric,
    cholesky,
    cholesky_semidefinite,
    cholesky_solve,
    determinant,
    dot,
    identity,
    inverse_spd,
    log_abs_determinant,
    log_det_spd,
    lu_solve,
    matmul,
    matvec,
    norm,
    outer,
    quadratic_form,
    sandwich,
    scale_matrix,
    scaled_residual,
    solve_lower,
    solve_spd,
    solve_upper,
    symmetric_eigen,
    symmetrize,
    transpose,
)
from uncertis.numerics.linalg.gmres import GMRESResult, gmres
from uncertis.numerics.linalg.incomplete_factorization import (
    IC0Preconditioner,
    ILU0Preconditioner,
    IncompleteFactorizationError,
    IncompleteSetupCost,
    PreconditionerStudyRow,
    ShiftAttempt,
    SSORPreconditioner,
    declared_property,
    ic0,
    ilu0,
    preconditioned_cg,
    preconditioned_gmres,
    preconditioned_minres,
    preconditioner_study,
    sparse_convection_diffusion_2d,
    ssor,
)
from uncertis.numerics.linalg.kkt import (
    ConstraintAnalysis,
    IndefiniteSolve,
    SaddlePointOperator,
    SaddleSolveResult,
    SchurComplementOperator,
    SymmetricIndefiniteFactorization,
    analyze_equality_constraints,
    assemble_kkt_matrix,
    dense_schur_complement,
    solve_saddle_point_minres,
    solve_symmetric_indefinite,
    symmetric_indefinite_factorization,
)
from uncertis.numerics.linalg.krylov import (
    BackwardErrorEstimate,
    KrylovResult,
    LanczosResult,
    PreconditionedKrylovResult,
    RandomizedSVD,
    SpectralNormEstimate,
    TraceEstimate,
    cgls,
    conjugate_gradient,
    hutchinson_trace,
    lanczos_eigenpairs,
    lsmr,
    lsqr,
    normwise_backward_error,
    power_iteration,
    randomized_svd,
)
from uncertis.numerics.linalg.lyapunov import (
    discretize_linear_sde,
    lyapunov_residual,
    matrix_exponential,
    solve_continuous_lyapunov,
    stationary_covariance,
)
from uncertis.numerics.linalg.minres import check_operator_symmetry, minres
from uncertis.numerics.linalg.minres_qlp import MinresQlpResult, minres_qlp
from uncertis.numerics.linalg.nonsymmetric import balance, eigen_nonsymmetric
from uncertis.numerics.linalg.operators import (
    AdjointTestResult,
    BlockDiagonalOperator,
    CallbackOperator,
    ComposedOperator,
    Convolution1DOperator,
    CountingOperator,
    DenseOperator,
    DiagonalOperator,
    FirstDifferenceOperator,
    GridGradientOperator,
    HStackOperator,
    IdentityOperator,
    LinearOperator,
    OperatorBase,
    OperatorCounts,
    PermutationOperator,
    ScaledOperator,
    SelectionOperator,
    SumOperator,
    SymmetricPositiveDefinite,
    TransposedOperator,
    VStackOperator,
    ZeroOperator,
    adjoint_test,
    apply,
    apply_transpose,
    materialize,
    require_operator,
    weighted_adjoint,
)
from uncertis.numerics.linalg.preconditioners import (
    BlockJacobiPreconditioner,
    IdentityPreconditioner,
    JacobiPreconditioner,
    PreconditionerSetupCost,
    block_jacobi_preconditioner,
    identity_preconditioner,
    jacobi_preconditioner,
)
from uncertis.numerics.linalg.qr import (
    DEFAULT_RANK_TOLERANCE,
    HouseholderQR,
    householder_qr,
)
from uncertis.numerics.linalg.semiseparable import (
    SemiseparableLDL,
    SymmetricSemiseparable,
)
from uncertis.numerics.linalg.sparse import (
    BarStiffness,
    COOBuilder,
    CSCMatrix,
    CSRMatrix,
    SparseSymmetryReport,
    assemble_bar_stiffness,
    from_dense,
    from_triplets,
    sparse_add,
    sparse_diagonal,
    sparse_from_diagonal,
    sparse_identity,
    sparse_kron,
    sparse_poisson_1d,
    sparse_poisson_2d,
    sparse_symmetry_report,
    to_csc,
    to_csr,
)
from uncertis.numerics.linalg.sparse_factorization import (
    SparseCholeskyFactorization,
    SparseFactorizationError,
    SparseLDLFactorization,
    SymbolicFactorization,
    elimination_tree,
    matrix_bandwidth,
    minimum_degree_ordering,
    reverse_cuthill_mckee,
    sparse_cholesky,
    sparse_ldl_quasidefinite,
    symbolic_cholesky,
)
from uncertis.numerics.linalg.sparse_lu import (
    ScipySolve,
    SparseLUFactorization,
    from_scipy_sparse,
    scipy_available,
    scipy_splu_solve,
    sparse_lu_factor,
    structural_rank,
    to_scipy_csr,
)
from uncertis.numerics.linalg.stochastic_quadrature import (
    LogDetEstimate,
    stochastic_lanczos_logdet,
)
from uncertis.numerics.linalg.svd import (
    DEFAULT_JACOBI_TOLERANCE,
    SingularValueDecomposition,
    numerical_rank,
    pseudo_inverse,
    singular_value_decomposition,
)

__all__ = [
    "SemiseparableLDL",
    "SymmetricSemiseparable",
    "discretize_linear_sde",
    "lyapunov_residual",
    "matrix_exponential",
    "solve_continuous_lyapunov",
    "stationary_covariance",
    "AdjointTestResult",
    "BackwardErrorEstimate",
    "BlockDiagonalCovariance",
    "BlockDiagonalOperator",
    "CallbackOperator",
    "ComposedOperator",
    "Convolution1DOperator",
    "CountingOperator",
    "CovarianceFactorView",
    "DenseCovariance",
    "DenseMatrixCovariance",
    "DenseOperator",
    "DiagonalCovariance",
    "DiagonalOperator",
    "FirstDifferenceOperator",
    "GridGradientOperator",
    "HStackOperator",
    "IdentityOperator",
    "KrylovResult",
    "PreconditionedKrylovResult",
    "LanczosResult",
    "LowRankPlusDiagonalCovariance",
    "LinearOperator",
    "OperatorBase",
    "OperatorCounts",
    "PermutationOperator",
    "RandomizedSVD",
    "ScaledIdentityCovariance",
    "ScaledOperator",
    "SelectionOperator",
    "SpectralNormEstimate",
    "SumOperator",
    "SymmetricPositiveDefinite",
    "ConstraintAnalysis",
    "IndefiniteSolve",
    "SaddlePointOperator",
    "SaddleSolveResult",
    "SchurComplementOperator",
    "SymmetricIndefiniteFactorization",
    "analyze_equality_constraints",
    "assemble_kkt_matrix",
    "dense_schur_complement",
    "solve_saddle_point_minres",
    "solve_symmetric_indefinite",
    "symmetric_indefinite_factorization",
    "LogDetEstimate",
    "BlockJacobiPreconditioner",
    "IdentityPreconditioner",
    "JacobiPreconditioner",
    "PreconditionerSetupCost",
    "TraceEstimate",
    "TransposedOperator",
    "VStackOperator",
    "ZeroOperator",
    "adjoint_test",
    "apply",
    "apply_transpose",
    "cgls",
    "conjugate_gradient",
    "minres",
    "minres_qlp",
    "MinresQlpResult",
    "GMRESResult",
    "gmres",
    "normwise_backward_error",
    "DeflatedTraceEstimate",
    "deflated_hutchinson_trace",
    "check_operator_symmetry",
    "block_jacobi_preconditioner",
    "identity_preconditioner",
    "jacobi_preconditioner",
    "hutchinson_trace",
    "stochastic_lanczos_logdet",
    "is_covariance_factor",
    "lanczos_eigenpairs",
    "lsmr",
    "lsqr",
    "materialize",
    "power_iteration",
    "randomized_svd",
    "require_operator",
    "weighted_adjoint",
    "BarStiffness",
    "COOBuilder",
    "CSCMatrix",
    "CSRMatrix",
    "SparseSymmetryReport",
    "assemble_bar_stiffness",
    "from_dense",
    "from_triplets",
    "sparse_add",
    "sparse_diagonal",
    "sparse_from_diagonal",
    "sparse_identity",
    "sparse_kron",
    "sparse_poisson_1d",
    "sparse_poisson_2d",
    "sparse_symmetry_report",
    "to_csc",
    "to_csr",
    "IC0Preconditioner",
    "ILU0Preconditioner",
    "IncompleteFactorizationError",
    "IncompleteSetupCost",
    "PreconditionerStudyRow",
    "SSORPreconditioner",
    "ShiftAttempt",
    "declared_property",
    "ic0",
    "ilu0",
    "preconditioned_cg",
    "preconditioned_gmres",
    "preconditioned_minres",
    "preconditioner_study",
    "sparse_convection_diffusion_2d",
    "ssor",
    "AMGLevel",
    "AMGPreconditioner",
    "AMGSetupCost",
    "amg_aggregate",
    "amg_strength_of_connection",
    "smoothed_aggregation_amg",
    "SparseCholeskyFactorization",
    "SparseFactorizationError",
    "SparseLDLFactorization",
    "SymbolicFactorization",
    "elimination_tree",
    "matrix_bandwidth",
    "minimum_degree_ordering",
    "reverse_cuthill_mckee",
    "sparse_cholesky",
    "sparse_ldl_quasidefinite",
    "symbolic_cholesky",
    "ScipySolve",
    "SparseLUFactorization",
    "from_scipy_sparse",
    "scipy_available",
    "scipy_splu_solve",
    "sparse_lu_factor",
    "structural_rank",
    "to_scipy_csr",
    "DEFAULT_JACOBI_TOLERANCE",
    "DEFAULT_RANK_TOLERANCE",
    "CholeskyFactorization",
    "DenseBackend",
    "HouseholderQR",
    "Matrix",
    "NumPyBackend",
    "PythonBackend",
    "ReusableCholeskyFactorization",
    "ScaledResidual",
    "SingularValueDecomposition",
    "SymmetryGuardedBackend",
    "Vector",
    "WhiteningCholeskyFactorization",
    "add",
    "as_covariance_like",
    "as_matrix",
    "as_vector",
    "available_backends",
    "check_symmetric",
    "cholesky",
    "cholesky_semidefinite",
    "cholesky_solve",
    "determinant",
    "dot",
    "get_backend",
    "householder_qr",
    "identity",
    "inverse_spd",
    "log_abs_determinant",
    "log_det_spd",
    "lu_solve",
    "matmul",
    "matvec",
    "norm",
    "numerical_rank",
    "outer",
    "pseudo_inverse",
    "quadratic_form",
    "sandwich",
    "scale_matrix",
    "scaled_residual",
    "set_backend",
    "balance",
    "eigen_nonsymmetric",
    "singular_value_decomposition",
    "solve_lower",
    "solve_spd",
    "solve_upper",
    "symmetric_eigen",
    "symmetrize",
    "transpose",
    "use_backend",
    "KrylovResultWithBackwardError",
    "PriorPreconditionedMisfit",
    "PriorPreconditionedSolve",
    "PriorPreconditioner",
    "SplitPriorPreconditioning",
    "attach_backward_error",
    "prior_preconditioned_misfit",
    "prior_preconditioner",
    "solve_prior_preconditioned",
    "split_prior_preconditioning",
    "DominantFactor",
]
