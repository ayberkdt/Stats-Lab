"""Jacobi and block-Jacobi preconditioners as operators.

A preconditioner for :func:`uncertis.numerics.linalg.conjugate_gradient` is a symmetric
positive-definite operator ``P ~ M^-1`` applied to a residual
[EQ-LINALG-KRY-011]. Two classical choices and the identity are built here,
each as an operator with an explicit, counted setup cost:

- :func:`jacobi_preconditioner`: ``P = diag(d)^-1`` from the diagonal ``d`` of
  ``M``, given by the caller or read from an operator that exposes it (for
  example :class:`~uncertis.numerics.linalg.DiagonalOperator`);
- :func:`block_jacobi_preconditioner`: ``P = blockdiag(B_1, ..., B_k)^-1`` from
  dense symmetric positive-definite diagonal blocks ``B_i`` of ``M`` given by
  the caller, each factorized once by a dense Cholesky factorization;
- :func:`identity_preconditioner`: ``P = I``, the unpreconditioned reference
  with the same record as the others.

All three follow the conventions of
:mod:`uncertis.numerics.linalg.incomplete_factorization` and
:mod:`uncertis.numerics.linalg.amg`: ``declared_property`` is ``"spd"``,
``applications`` counts the forward applications ``matvec`` and
``transpose_applications`` the transposed ones ``rmatvec`` made so far (also
those made by a Krylov solver that takes the operator as ``preconditioner``;
the solvers call the operator through ``matvec``, so a run of
``conjugate_gradient``, ``gmres`` or ``preconditioned_cg`` /
``preconditioned_gmres`` adds exactly its own ``preconditioner_applications``.
``minres``, ``minres_qlp`` and ``preconditioned_minres`` add two more when
``symmetry_tolerance`` is not ``None`` and ``n > 1``, the applications of the
symmetry probe, which the solver does not put in its own count), and
``setup_cost`` is the
:class:`PreconditionerSetupCost`. The counters start at zero, are never reset
by the library, and do not change any value an application returns.

A non-positive or non-finite diagonal entry, and a block that is not symmetric
positive definite, are refused when the preconditioner is built. The setup
cost is stored in :class:`PreconditionerSetupCost` as operation counts of the
declared model (entries inspected, Cholesky inner-product terms, and the
terms of one application); it is a count, not a timing.

Common pitfalls:
    - The caller supplies the diagonal or the blocks of ``M``, not of
      ``M^-1``; the operator applies the inverse.
    - Block-Jacobi blocks are contiguous and in coordinate order; they must
      cover every coordinate once. Reorder the unknowns first if the blocks
      are not contiguous.
    - Jacobi helps when the spread of the diagonal causes the ill-conditioning
      (badly scaled unknowns); it does nothing for a constant diagonal such as
      a plain Laplacian.

Experimental: the module is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-LINALG-KRY-011], [REF-GOLUB-VANLOAN-2013],
    [REF-HESTENES-STIEFEL-1952].

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.linalg.dense import (
    Matrix,
    Vector,
    as_matrix,
    check_symmetric,
    cholesky,
    cholesky_solve,
)
from uncertis.numerics.linalg.operators import LinearOperator, OperatorBase, _vector

__all__ = [
    "BlockJacobiPreconditioner",
    "IdentityPreconditioner",
    "JacobiPreconditioner",
    "PreconditionerSetupCost",
    "block_jacobi_preconditioner",
    "identity_preconditioner",
    "jacobi_preconditioner",
]


@dataclass(frozen=True, slots=True)
class PreconditionerSetupCost:
    """Operation counts of building and applying a preconditioner.

    Attributes:
        entries_checked: Diagonal entries inspected for positivity.
        blocks_factored: Dense blocks factorized (``0`` for Jacobi).
        factor_terms: Inner-product terms of the Cholesky recurrence of
            :func:`uncertis.numerics.linalg.cholesky`, ``(b - 1) b (b + 1) / 6`` for a
            block of size ``b``, summed over the blocks.
        apply_terms: Multiply-add terms of one application: ``n`` divisions
            for Jacobi, ``b (b + 1)`` per block (two triangular solves).

    References:
        Project work-accounting policy [REF-UNCERTIS-API]. No mathematical
        equation is evaluated.

    """

    entries_checked: int
    blocks_factored: int
    factor_terms: int
    apply_terms: int


class JacobiPreconditioner(OperatorBase):
    """Operator ``P = diag(d)^-1`` for a positive diagonal ``d``.

    Attributes:
        diagonal: The positive diagonal ``d`` of ``M``.
        declared_property: ``"spd"``.
        setup_cost: :class:`PreconditionerSetupCost` of the construction.
        applications: Number of ``matvec`` applications made so far.
        transpose_applications: Number of ``rmatvec`` applications made so far.

    References:
        [EQ-LINALG-KRY-011].

    """

    __slots__ = (
        "applications",
        "declared_property",
        "diagonal",
        "setup_cost",
        "transpose_applications",
    )

    @_equation("EQ-LINALG-KRY-011")
    def __init__(self, diagonal: Sequence[float]) -> None:
        """Validate and store the diagonal.

        Args:
            diagonal: Non-empty finite strictly positive entries ``d_i``.

        Raises:
            ValueError: If the diagonal is empty, non-finite, or has a
                non-positive entry (the message names the first one).
            TypeError: If an entry is not real.

        References:
            [EQ-LINALG-KRY-011]. No equation is evaluated here beyond the
            positivity test of the diagonal.

        """
        values = tuple(diagonal)
        if not values:
            raise ValueError("diagonal must be non-empty")
        checked = _vector(values, len(values), "diagonal")
        for index, value in enumerate(checked):
            if not value > 0.0:
                raise ValueError(
                    f"Jacobi preconditioner needs a positive diagonal; "
                    f"entry {index} is {value!r}"
                )
        super().__init__(len(checked), len(checked), name="jacobi preconditioner")
        self.diagonal: Vector = checked
        self.setup_cost = PreconditionerSetupCost(
            entries_checked=len(checked),
            blocks_factored=0,
            factor_terms=0,
            apply_terms=len(checked),
        )
        self.declared_property = "spd"
        self.applications = 0
        self.transpose_applications = 0

    @_equation("EQ-LINALG-KRY-011")
    def _solve(self, vector: Vector) -> Sequence[float]:
        """Return ``r_i / d_i`` without counting.

        References:
            [EQ-LINALG-KRY-011].

        """
        return tuple(r / d for r, d in zip(vector, self.diagonal, strict=True))

    @_equation("EQ-LINALG-KRY-011")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Count the application and return ``r_i / d_i``.

        References:
            [EQ-LINALG-KRY-011].

        """
        self.applications += 1
        return self._solve(vector)

    @_equation("EQ-LINALG-KRY-011")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Count the application and return the same map (symmetric).

        References:
            [EQ-LINALG-KRY-011].

        """
        self.transpose_applications += 1
        return self._solve(vector)


class BlockJacobiPreconditioner(OperatorBase):
    """Operator ``P = blockdiag(B_1, ..., B_k)^-1`` from Cholesky factors.

    Attributes:
        block_sizes: Sizes of the contiguous blocks.
        declared_property: ``"spd"``.
        setup_cost: :class:`PreconditionerSetupCost` of the construction.
        applications: Number of ``matvec`` applications made so far.
        transpose_applications: Number of ``rmatvec`` applications made so far.

    References:
        [EQ-LINALG-KRY-011].

    """

    __slots__ = (
        "_factors",
        "applications",
        "block_sizes",
        "declared_property",
        "setup_cost",
        "transpose_applications",
    )

    @_equation("EQ-LINALG-KRY-011")
    @_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
    def __init__(
        self,
        blocks: Sequence[Sequence[Sequence[float]]],
        *,
        symmetry_tolerance: float = 1e-12,
    ) -> None:
        """Factorize every block.

        Args:
            blocks: Non-empty sequence of square dense blocks ``B_i``.
            symmetry_tolerance: Finite ``tol >= 0``; a block with some
                ``|b_ij - b_ji| > tol max|b|`` is refused.

        Raises:
            ValueError: If there is no block, a block is empty, not square,
                not finite, not symmetric within the tolerance, or not
                positive definite (the message names the block).
            TypeError: If an entry is not real.

        References:
            [EQ-LINALG-KRY-011], [REF-GOLUB-VANLOAN-2013, Section 4.2].

        """
        listed = tuple(blocks)
        if not listed:
            raise ValueError("blocks must be non-empty")
        factors: list[Matrix] = []
        sizes: list[int] = []
        for index, block in enumerate(listed):
            matrix = as_matrix(block, name=f"block {index}", square=True)
            try:
                check_symmetric(matrix, symmetry_tolerance)
                factors.append(cholesky(matrix))
            except ValueError as error:
                raise ValueError(
                    f"block {index} is not symmetric positive definite: {error}"
                ) from error
            sizes.append(len(matrix))
        total = sum(sizes)
        super().__init__(total, total, name="block-Jacobi preconditioner")
        self._factors: tuple[Matrix, ...] = tuple(factors)
        self.block_sizes: tuple[int, ...] = tuple(sizes)
        self.setup_cost = PreconditionerSetupCost(
            entries_checked=0,
            blocks_factored=len(sizes),
            factor_terms=sum((s - 1) * s * (s + 1) // 6 for s in sizes),
            apply_terms=sum(s * (s + 1) for s in sizes),
        )
        self.declared_property = "spd"
        self.applications = 0
        self.transpose_applications = 0

    @_equation("EQ-LINALG-KRY-011")
    def _solve(self, vector: Vector) -> Sequence[float]:
        """Solve ``B_i y_i = r_i`` on every block without counting.

        References:
            [EQ-LINALG-KRY-011].

        """
        out: list[float] = []
        start = 0
        for factor, size in zip(self._factors, self.block_sizes, strict=True):
            out.extend(cholesky_solve(factor, tuple(vector[start : start + size])))
            start += size
        return tuple(out)

    @_equation("EQ-LINALG-KRY-011")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Count the application and solve on every block.

        References:
            [EQ-LINALG-KRY-011].

        """
        self.applications += 1
        return self._solve(vector)

    @_equation("EQ-LINALG-KRY-011")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Count the application and return the same map (symmetric blocks).

        References:
            [EQ-LINALG-KRY-011].

        """
        self.transpose_applications += 1
        return self._solve(vector)


class IdentityPreconditioner(OperatorBase):
    """Operator ``P = I``: the unpreconditioned reference with counters.

    Unlike :class:`~uncertis.numerics.linalg.IdentityOperator` it carries
    ``declared_property``, the application counters and a ``setup_cost``, so
    a preconditioned solve with it is comparable with the other
    preconditioners.

    Attributes:
        declared_property: ``"spd"``.
        setup_cost: :class:`PreconditionerSetupCost` with every count zero
            (nothing is inspected, factorized or multiplied).
        applications: Number of ``matvec`` applications made so far.
        transpose_applications: Number of ``rmatvec`` applications made so far.

    References:
        [EQ-LINALG-KRY-011].

    """

    __slots__ = (
        "applications",
        "declared_property",
        "setup_cost",
        "transpose_applications",
    )

    @_equation("EQ-LINALG-KRY-011")
    def __init__(self, size: int) -> None:
        """Store the size.

        Args:
            size: Positive integer dimension ``n``.

        Raises:
            TypeError: If ``size`` is not an integer.
            ValueError: If ``size`` is below 1.

        References:
            [EQ-LINALG-KRY-011]. No equation is evaluated here.

        """
        integer_at_least(size, "size", 1)
        super().__init__(size, size, name="identity preconditioner")
        self.declared_property = "spd"
        self.setup_cost = PreconditionerSetupCost(
            entries_checked=0, blocks_factored=0, factor_terms=0, apply_terms=0
        )
        self.applications = 0
        self.transpose_applications = 0

    @_equation("EQ-LINALG-KRY-011")
    def _forward(self, vector: Vector) -> Sequence[float]:
        """Count the application and return ``r``.

        References:
            [EQ-LINALG-KRY-011].

        """
        self.applications += 1
        return vector

    @_equation("EQ-LINALG-KRY-011")
    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Count the application and return ``r``.

        References:
            [EQ-LINALG-KRY-011].

        """
        self.transpose_applications += 1
        return vector


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _exposed_diagonal(operator: LinearOperator) -> Sequence[float]:
    """Read the diagonal that an operator exposes.

    Args:
        operator: Operator with a ``diagonal`` attribute (a sequence) or a
            ``diagonal()`` method.

    Returns:
        The diagonal entries.

    Raises:
        TypeError: If the operator exposes no diagonal.
        ValueError: If the length differs from the operator size.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No mathematical
        equation is evaluated.

    """
    exposed = getattr(operator, "diagonal", None)
    if exposed is None:
        raise TypeError("operator exposes no diagonal; pass the diagonal explicitly")
    values: Sequence[float] = exposed() if callable(exposed) else exposed
    rows, columns = operator.shape
    if rows != columns or len(values) != rows:
        raise ValueError("exposed diagonal does not match the operator size")
    return values


@_equation("EQ-LINALG-KRY-011")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 11.5.3, p. 653",
    review="equation_read",
    relation="background",
    note=(
        "Gives the diagonal matrix as the Jacobi preconditioner, applied "
        "through inverse diagonal entries."
    ),
)
@_scientific_method(
    "uncertis.jacobi_preconditioner", operation="numerics.linalg.build_preconditioner"
)
def jacobi_preconditioner(
    diagonal: Sequence[float] | None = None,
    *,
    operator: LinearOperator | None = None,
) -> JacobiPreconditioner:
    """Build ``P = diag(d)^-1`` from a diagonal or from an operator.

    Exactly one of ``diagonal`` and ``operator`` is given. An ``operator`` must
    expose its diagonal as a ``diagonal`` attribute or method (as
    :class:`~uncertis.numerics.linalg.DiagonalOperator` does); an operator that does
    not is refused, because no matrix-free way to read a diagonal is assumed.

    Args:
        diagonal: Positive diagonal entries of ``M``.
        operator: Square operator exposing its diagonal.

    Returns:
        A :class:`JacobiPreconditioner` (an operator with ``setup_cost``).

    Raises:
        ValueError: If both or neither source is given, or the diagonal is
            empty, non-finite or has a non-positive entry.
        TypeError: If the operator exposes no diagonal.

    Equation:
        [EQ-LINALG-KRY-011].

    References:
        [REF-GOLUB-VANLOAN-2013].

    """
    if (diagonal is None) == (operator is None):
        raise ValueError("give exactly one of diagonal and operator")
    values = _exposed_diagonal(operator) if operator is not None else diagonal
    return JacobiPreconditioner(values if values is not None else ())


@_equation("EQ-LINALG-KRY-011")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 11.5.3, p. 653",
    review="equation_read",
    relation="background",
    note=(
        "Gives the block-diagonal of the matrix as the block Jacobi "
        "preconditioner, applied here by separate block solves."
    ),
)
@_scientific_method(
    "uncertis.block_jacobi_preconditioner",
    operation="numerics.linalg.build_preconditioner",
)
def block_jacobi_preconditioner(
    blocks: Sequence[Sequence[Sequence[float]]],
    *,
    symmetry_tolerance: float = 1e-12,
) -> BlockJacobiPreconditioner:
    """Build ``P = blockdiag(B_1, ..., B_k)^-1`` from dense blocks.

    Args:
        blocks: Dense symmetric positive-definite diagonal blocks of ``M`` in
            coordinate order.
        symmetry_tolerance: Allowed relative asymmetry of a block.

    Returns:
        A :class:`BlockJacobiPreconditioner` (an operator with
        ``setup_cost``).

    Raises:
        ValueError: If a block is empty, not square, not finite, not symmetric
            or not positive definite.

    Equation:
        [EQ-LINALG-KRY-011].

    References:
        [REF-GOLUB-VANLOAN-2013].

    """
    return BlockJacobiPreconditioner(blocks, symmetry_tolerance=symmetry_tolerance)


@_equation("EQ-LINALG-KRY-011")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 11.5, pp. 650-653",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the action of inverse preconditioning; using the identity gives "
        "the unpreconditioned operation. The wrapper is local."
    ),
)
@_scientific_method(
    "uncertis.identity_preconditioner", operation="numerics.linalg.build_preconditioner"
)
def identity_preconditioner(size: int) -> IdentityPreconditioner:
    """Build ``P = I`` of order ``size`` with the preconditioner record.

    Args:
        size: Positive dimension.

    Returns:
        An :class:`IdentityPreconditioner` (an operator with
        ``declared_property``, counters and ``setup_cost``).

    Raises:
        TypeError: If ``size`` is not an integer.
        ValueError: If ``size`` is below 1.

    Equation:
        [EQ-LINALG-KRY-011].

    References:
        [REF-GOLUB-VANLOAN-2013].

    """
    return IdentityPreconditioner(size)
