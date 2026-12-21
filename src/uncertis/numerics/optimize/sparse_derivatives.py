"""Sparse Jacobians and Hessians as derivative providers of the solvers.

The solvers of this package take derivatives from the caller: a dense
Jacobian callback (:func:`~uncertis.numerics.optimize.least_squares`), the
two Jacobian products
(:func:`~uncertis.numerics.optimize.operator_least_squares`), or sparse
matrices (:func:`~uncertis.numerics.optimize.minimize_interior_point_sparse`).
The providers here produce those objects from one function written with
arithmetic operators and :class:`~uncertis.numerics.admath`, by the
compressed differentiation of :mod:`uncertis.numerics.autodiff.sparse`:

- the sparsity pattern is detected once, at the first point, and reused at
  every later point, unless the detection saw a comparison or a value read;
  in that case the pattern is a property of the point and is detected again
  at each new point ([EQ-OPT-SPD-001]);
- at each point the matrix is recovered from as many derivative sweeps as
  the coloring has colors, whatever the number of variables;
- the Jacobian products ``J v`` and ``J' w`` are then products with the
  stored sparse matrix, so an inner Krylov iteration costs no further
  evaluation of the function ([EQ-OPT-SPD-002]).

Every provider counts what it did. Nothing is differenced, and no dense
matrix is formed unless :meth:`SparseJacobianProvider.dense` is called.

Main entry points:
    ``SparseJacobianProvider``: ``matrix``, ``jvp``, ``vjp``, ``dense`` and
        ``value`` of a vector function, with counts.
    ``SparseHessianProvider``: ``matrix`` and ``gradient`` of a scalar
        function, with counts.
    ``sparse_least_squares``: Levenberg-Marquardt on ``1/2 ||r(x)||^2`` with
        the products of the compressed sparse Jacobian.
    ``SparseWeightedHessianProvider``: ``sum_i w_i grad^2 c_i(x)`` of a
        vector function, the constraint part of a Lagrangian Hessian.
    ``sparse_derivative_problem``: a
        :class:`~uncertis.numerics.optimize.SparseNonlinearProblem` whose
        gradient, Jacobians and Hessians all come from the functions.

Assumptions:
    The function is smooth along the branch it takes and accepts plain
    floats, forward dual numbers, reverse variables and dependency tracers.
    A supplied pattern contains every entry that can be nonzero.

Common pitfalls:
    - A pattern detected at one point is structural only when the function
      has no data-dependent branch. ``value_dependent`` says whether the
      provider had to assume otherwise.
    - Assembling the matrix pays when the solver needs more Jacobian
      products at a point than the coloring has colors. For a dense
      Jacobian the number of colors is the number of variables and the
      matrix-free products of
      :func:`~uncertis.numerics.optimize.derivative_product_callbacks` are
      the better choice.
    - ``dense`` forms all ``m n`` entries; it exists to feed the dense
      solver on small problems and to compare routes.

Experimental (unreleased; ADR-0563).

References:
    [EQ-OPT-SPD-001], [EQ-OPT-SPD-002], [EQ-AD-COMPRESS-001],
    [EQ-AD-COMPRESS-003], [REF-GEBREMEDHIN-MANNE-POTHEN-2005],
    [REF-NOCEDAL-WRIGHT-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.autodiff.reverse import reverse_value_and_gradient
from uncertis.numerics.autodiff.sparse import (
    SparseHessian,
    SparseJacobian,
    SparsityPattern,
    hessian_sparsity,
    jacobian_sparsity,
    sparse_hessian,
    sparse_jacobian,
)
from uncertis.numerics.linalg.sparse import CSRMatrix
from uncertis.numerics.optimize.constrained.interior_point_sparse import (
    SparseConstraintBlock,
    SparseNonlinearProblem,
)
from uncertis.numerics.optimize.least_squares.operator_least_squares import (
    OperatorLeastSquaresResult,
    operator_least_squares,
)

__all__ = [
    "SparseDerivativeProblem",
    "SparseHessianProvider",
    "SparseJacobianProvider",
    "SparseLeastSquaresResult",
    "SparseWeightedHessianProvider",
    "sparse_derivative_problem",
    "sparse_least_squares",
]


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _point(x: Sequence[float], name: str = "x") -> tuple[float, ...]:
    """Return a finite point as a tuple of floats.

    Raises:
        TypeError: If ``x`` is not a sequence of real numbers.
        ValueError: If it is empty or an entry is not finite.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(x, str | bytes) or not isinstance(x, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    values: list[float] = []
    for index, value in enumerate(x):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name}[{index}] must be a real number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be finite, got {number}")
        values.append(number)
    if not values:
        raise ValueError(f"{name} must not be empty")
    return tuple(values)


class SparseJacobianProvider:
    """The sparse Jacobian of a vector function at successive points.

    Args:
        function: Function of a tuple of operands returning a sequence,
            written with arithmetic operators and
            :class:`~uncertis.numerics.admath`.
        pattern: A pattern known to contain every entry that can be
            nonzero; detected at the first point when omitted. A supplied
            pattern is checked by detection at the first point.
        method: Compression method of
            :func:`~uncertis.numerics.autodiff.sparse.sparse_jacobian`.
        order: Vertex order of the greedy coloring.

    Attributes:
        jacobian_evaluations: Points at which a Jacobian was assembled.
        function_evaluations: Evaluations of the function for derivatives.
        detection_evaluations: Evaluations spent on detecting the pattern.
        derivative_sweeps: Forward tangents plus reverse sweeps, summed over
            the assembled Jacobians.
        value_evaluations: Plain evaluations of the function by ``value``.
        products: Products with the stored matrix by ``jvp`` and ``vjp``.

    Equation:
        [EQ-OPT-SPD-001], [EQ-OPT-SPD-002].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """

    @_equation("EQ-OPT-SPD-001")
    def __init__(
        self,
        function: Callable[[tuple[Any, ...]], Sequence[Any]],
        *,
        pattern: SparsityPattern | None = None,
        method: str = "auto",
        order: str = "largest_first",
    ) -> None:
        """Store the function and the options; nothing is evaluated yet.

        References:
            [EQ-OPT-SPD-001].

        """
        if not callable(function):
            raise TypeError("function must be callable")
        if pattern is not None and not isinstance(pattern, SparsityPattern):
            raise TypeError("pattern must be a SparsityPattern")
        self._function = function
        self._supplied = pattern
        self._pattern: SparsityPattern | None = None
        self._value_dependent: bool | None = None
        self._method = method
        self._order = order
        self._key: tuple[float, ...] | None = None
        self._last: SparseJacobian | None = None
        self.jacobian_evaluations = 0
        self.function_evaluations = 0
        self.detection_evaluations = 0
        self.derivative_sweeps = 0
        self.value_evaluations = 0
        self.products = 0

    @property
    @_equation("EQ-AD-SPARSITY-002")
    def pattern(self) -> SparsityPattern | None:
        """Return the pattern in use, or ``None`` before the first Jacobian.

        References:
            [EQ-AD-SPARSITY-002].

        """
        return self._pattern

    @property
    @_equation("EQ-OPT-SPD-001")
    def value_dependent(self) -> bool | None:
        """Return whether the last detection saw a data-dependent branch.

        ``None`` before the first Jacobian. When ``True`` the pattern is
        detected again at every new point.

        References:
            [EQ-OPT-SPD-001].

        """
        return self._value_dependent

    @property
    @_equation("EQ-AD-COMPRESS-001")
    def last(self) -> SparseJacobian | None:
        """Return the record of the last assembled Jacobian.

        References:
            [EQ-AD-COMPRESS-001].

        """
        return self._last

    @_equation("EQ-OPT-SPD-001")
    @_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
    def evaluate(self, x: Sequence[float]) -> SparseJacobian:
        """Return the Jacobian at ``x`` with its plan and counts.

        The result of the last point is kept: a second call at the same
        point costs nothing.

        Args:
            x: Finite evaluation point.

        Returns:
            The record of
            :func:`~uncertis.numerics.autodiff.sparse.sparse_jacobian`.

        Raises:
            TypeError: If ``x`` is not a sequence of real numbers.
            ValueError: If ``x`` is not finite, or a supplied pattern lacks
                a detected entry.

        Equation:
            [EQ-OPT-SPD-001].

        References:
            [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

        """
        point = _point(x)
        if self._key == point and self._last is not None:
            return self._last
        if self._pattern is None or self._value_dependent:
            if self._supplied is not None:
                # The supplied pattern is checked, then used.
                result = sparse_jacobian(
                    self._function,
                    point,
                    pattern=self._supplied,
                    method=self._method,
                    order=self._order,
                    check="detect",
                )
                self.detection_evaluations += result.detection_evaluations
                self._pattern = self._supplied
                self._value_dependent = result.value_dependent
                return self._store(point, result)
            detected = jacobian_sparsity(self._function, point)
            self.detection_evaluations += 1
            self._pattern = detected.pattern
            self._value_dependent = detected.value_dependent
        result = sparse_jacobian(
            self._function,
            point,
            pattern=self._pattern,
            method=self._method,
            order=self._order,
            check="none",
        )
        return self._store(point, result)

    @_equation("EQ-OPT-SPD-001")
    def _store(
        self, point: tuple[float, ...], result: SparseJacobian
    ) -> SparseJacobian:
        """Record one assembled Jacobian and its counts.

        References:
            [EQ-OPT-SPD-001].

        """
        self._key = point
        self._last = result
        self.jacobian_evaluations += 1
        self.function_evaluations += result.function_evaluations
        self.derivative_sweeps += result.forward_directions + result.reverse_sweeps
        return result

    @_equation("EQ-AD-COMPRESS-001")
    @_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
    def matrix(self, x: Sequence[float]) -> CSRMatrix:
        """Return the Jacobian at ``x`` in compressed row storage.

        Equation:
            [EQ-AD-COMPRESS-001].

        References:
            [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

        """
        return self.evaluate(x).matrix

    @_equation("EQ-AD-COMPRESS-001")
    @_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
    def dense(self, x: Sequence[float]) -> tuple[tuple[float, ...], ...]:
        """Return the Jacobian at ``x`` as dense rows.

        All ``m n`` entries are formed. The method exists for the dense
        solver on small problems and for comparisons.

        Equation:
            [EQ-AD-COMPRESS-001].

        References:
            [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

        """
        matrix = self.evaluate(x).matrix
        rows, columns = matrix.shape
        dense = matrix.to_dense(max_entries=rows * columns)
        return tuple(tuple(float(value) for value in row) for row in dense)

    @_equation("EQ-OPT-SPD-002")
    def value(self, x: Sequence[float]) -> tuple[float, ...]:
        """Return ``f(x)`` by a plain evaluation.

        Args:
            x: Finite evaluation point.

        Returns:
            The function value as floats.

        Raises:
            TypeError: If the function does not return a sequence of real
                numbers.

        References:
            [EQ-OPT-SPD-002]. No derivative is evaluated.

        """
        point = _point(x)
        output = self._function(point)
        self.value_evaluations += 1
        if isinstance(output, str | bytes) or not isinstance(output, Sequence):
            raise TypeError("function must return a sequence")
        return tuple(float(value) for value in output)

    @_equation("EQ-OPT-SPD-002")
    @_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
    def jvp(self, x: Sequence[float], vector: Sequence[float]) -> tuple[float, ...]:
        """Return ``J(x) v`` as a product with the stored sparse matrix.

        Equation:
            [EQ-OPT-SPD-002].

        References:
            [REF-NOCEDAL-WRIGHT-2006].

        """
        matrix = self.evaluate(x).matrix
        self.products += 1
        return tuple(matrix.matvec(vector))

    @_equation("EQ-OPT-SPD-002")
    @_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
    def vjp(self, x: Sequence[float], vector: Sequence[float]) -> tuple[float, ...]:
        """Return ``J(x)' w`` as a product with the stored sparse matrix.

        Equation:
            [EQ-OPT-SPD-002].

        References:
            [REF-NOCEDAL-WRIGHT-2006].

        """
        matrix = self.evaluate(x).matrix
        self.products += 1
        return tuple(matrix.rmatvec(vector))


class SparseHessianProvider:
    """The sparse Hessian of a scalar function at successive points.

    Args:
        function: Scalar function of a tuple of operands, written with
            arithmetic operators and :class:`~uncertis.numerics.admath`.
        pattern: A symmetric pattern known to contain every entry that can
            be nonzero; detected at the first point when omitted. A supplied
            pattern is checked by detection at the first point.
        method: ``"direct"`` or ``"substitution"``.
        order: Vertex order of the greedy coloring.

    Attributes:
        hessian_evaluations: Points at which a Hessian was assembled.
        function_evaluations: Recordings of the function.
        detection_evaluations: Evaluations spent on detecting the pattern.
        directions: Forward tangents, summed over the assembled Hessians.

    Equation:
        [EQ-OPT-SPD-001].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """

    @_equation("EQ-OPT-SPD-001")
    def __init__(
        self,
        function: Callable[[tuple[Any, ...]], Any],
        *,
        pattern: SparsityPattern | None = None,
        method: str = "direct",
        order: str = "largest_first",
    ) -> None:
        """Store the function and the options; nothing is evaluated yet.

        References:
            [EQ-OPT-SPD-001].

        """
        if not callable(function):
            raise TypeError("function must be callable")
        if pattern is not None and not isinstance(pattern, SparsityPattern):
            raise TypeError("pattern must be a SparsityPattern")
        self._function = function
        self._supplied = pattern
        self._pattern: SparsityPattern | None = None
        self._value_dependent: bool | None = None
        self._method = method
        self._order = order
        self._key: tuple[float, ...] | None = None
        self._last: SparseHessian | None = None
        self.hessian_evaluations = 0
        self.function_evaluations = 0
        self.detection_evaluations = 0
        self.directions = 0

    @property
    @_equation("EQ-AD-SPARSITY-003")
    def pattern(self) -> SparsityPattern | None:
        """Return the pattern in use, or ``None`` before the first Hessian.

        References:
            [EQ-AD-SPARSITY-003].

        """
        return self._pattern

    @property
    @_equation("EQ-OPT-SPD-001")
    def value_dependent(self) -> bool | None:
        """Return whether the last detection saw a data-dependent branch.

        References:
            [EQ-OPT-SPD-001].

        """
        return self._value_dependent

    @property
    @_equation("EQ-AD-COMPRESS-003")
    def last(self) -> SparseHessian | None:
        """Return the record of the last assembled Hessian.

        References:
            [EQ-AD-COMPRESS-003].

        """
        return self._last

    @_equation("EQ-OPT-SPD-001")
    @_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
    def evaluate(self, x: Sequence[float]) -> SparseHessian:
        """Return the Hessian at ``x`` with its coloring and counts.

        Args:
            x: Finite evaluation point.

        Returns:
            The record of
            :func:`~uncertis.numerics.autodiff.sparse.sparse_hessian`.

        Raises:
            TypeError: If ``x`` is not a sequence of real numbers.
            ValueError: If ``x`` is not finite, or a supplied pattern lacks
                a detected entry.

        Equation:
            [EQ-OPT-SPD-001].

        References:
            [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

        """
        point = _point(x)
        if self._key == point and self._last is not None:
            return self._last
        if self._pattern is None or self._value_dependent:
            if self._supplied is not None:
                result = sparse_hessian(
                    self._function,
                    point,
                    pattern=self._supplied,
                    method=self._method,
                    order=self._order,
                    check="detect",
                )
                self.detection_evaluations += result.detection_evaluations
                self._pattern = self._supplied
                self._value_dependent = result.value_dependent
                return self._store(point, result)
            detected = hessian_sparsity(self._function, point)
            self.detection_evaluations += 1
            self._pattern = detected.pattern
            self._value_dependent = detected.value_dependent
        result = sparse_hessian(
            self._function,
            point,
            pattern=self._pattern,
            method=self._method,
            order=self._order,
            check="none",
        )
        return self._store(point, result)

    @_equation("EQ-OPT-SPD-001")
    def _store(self, point: tuple[float, ...], result: SparseHessian) -> SparseHessian:
        """Record one assembled Hessian and its counts.

        References:
            [EQ-OPT-SPD-001].

        """
        self._key = point
        self._last = result
        self.hessian_evaluations += 1
        self.function_evaluations += result.function_evaluations
        self.directions += result.directions
        return result

    @_equation("EQ-AD-COMPRESS-003")
    @_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
    def matrix(self, x: Sequence[float]) -> CSRMatrix:
        """Return the Hessian at ``x`` in compressed row storage.

        Equation:
            [EQ-AD-COMPRESS-003].

        References:
            [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

        """
        return self.evaluate(x).matrix

    @_equation("EQ-AD-COMPRESS-003")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 7.3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived copy saved by hand.",
    )
    def gradient(self, x: Sequence[float]) -> tuple[float, ...]:
        """Return the gradient at ``x``, a by-product of the Hessian sweep.

        Equation:
            [EQ-AD-COMPRESS-003].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 7.3].

        """
        return self.evaluate(x).gradient


@dataclass(frozen=True)
class SparseLeastSquaresResult:
    """The result of :func:`sparse_least_squares` with the derivative counts.

    Attributes:
        solver: The result of the matrix-free Levenberg-Marquardt solver.
        jacobian: The sparse Jacobian at ``solver.x``.
        colors: Derivative sweeps per assembled Jacobian at the last point.
        jacobian_evaluations: Points at which a Jacobian was assembled.
        derivative_sweeps: Forward tangents plus reverse sweeps in total.
        detection_evaluations: Evaluations spent on detecting the pattern.
        products: Products with a stored sparse Jacobian.
        value_dependent: Whether the pattern had to be treated as local.

    Equation:
        [EQ-OPT-SPD-002].

    References:
        [REF-NOCEDAL-WRIGHT-2006].

    """

    solver: OperatorLeastSquaresResult
    jacobian: CSRMatrix
    colors: int
    jacobian_evaluations: int
    derivative_sweeps: int
    detection_evaluations: int
    products: int
    value_dependent: bool | None

    @property
    @_equation("EQ-OPT-OLM-001")
    def x(self) -> tuple[float, ...]:
        """Return the final iterate.

        References:
            [EQ-OPT-OLM-001].

        """
        return tuple(self.solver.x)

    @property
    @_equation("EQ-OPT-OLM-002")
    def converged(self) -> bool:
        """Return the convergence flag of the solver.

        References:
            [EQ-OPT-OLM-002].

        """
        return bool(self.solver.converged)


@_equation("EQ-OPT-SPD-002")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Section 3.1, Problem 3.1 and Definition 3.2",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the compressed Jacobian construction usable in residual "
        "differentiation. The least-squares solver is separate."
    ),
)
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 8.1, pp. 197-200; Section 10.3, Eq. (10.31)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives sparse Jacobian compression via compatible column groups and the "
        "nonlinear least-squares subproblem."
    ),
)
@_scientific_method(
    "uncertis.sparse_least_squares", operation="numerics.optimize.least_squares_solve"
)
def sparse_least_squares(
    residual: Callable[[tuple[Any, ...]], Sequence[Any]],
    x0: Sequence[float],
    *,
    pattern: SparsityPattern | None = None,
    method: str = "auto",
    order: str = "largest_first",
    **options: Any,
) -> SparseLeastSquaresResult:
    """Minimize ``1/2 ||r(x)||^2`` with a compressed sparse Jacobian.

    The solver is
    :func:`~uncertis.numerics.optimize.operator_least_squares`; its products
    ``J v`` and ``J' w`` are products with the sparse Jacobian assembled
    once per iterate from as many derivative sweeps as the coloring has
    colors. Neither ``J'J`` nor a dense ``J`` is formed.

    Args:
        residual: ``x -> r(x)`` for a tuple of operands, written with
            arithmetic operators and :class:`~uncertis.numerics.admath`.
        x0: Starting point.
        pattern: Optional pattern of the Jacobian.
        method: Compression method.
        order: Vertex order of the greedy coloring.
        **options: Keyword options of
            :func:`~uncertis.numerics.optimize.operator_least_squares`.

    Returns:
        The solver result, the sparse Jacobian at the final iterate and the
        derivative counts.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If an option is not admissible or a supplied pattern
            lacks a detected entry.

    Equation:
        [EQ-OPT-SPD-002].

    References:
        [REF-NOCEDAL-WRIGHT-2006], [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    if not callable(residual):
        raise TypeError("residual must be callable")
    provider = SparseJacobianProvider(
        residual, pattern=pattern, method=method, order=order
    )
    solution = operator_least_squares(
        provider.value, provider.jvp, provider.vjp, x0, **options
    )
    final = provider.evaluate(solution.x)
    return SparseLeastSquaresResult(
        solver=solution,
        jacobian=final.matrix,
        colors=final.forward_directions + final.reverse_sweeps,
        jacobian_evaluations=provider.jacobian_evaluations,
        derivative_sweeps=provider.derivative_sweeps,
        detection_evaluations=provider.detection_evaluations,
        products=provider.products,
        value_dependent=provider.value_dependent,
    )


class SparseWeightedHessianProvider:
    """The sparse matrix ``sum_i w_i grad^2 c_i(x)`` of a vector function.

    The pattern is the union over the rows: it is detected once, from the
    sum of the rows with unit weights, and reused for every weight vector
    and every later point, unless the detection saw a comparison or a
    value read.

    Args:
        function: Function of a tuple of operands returning a sequence,
            written with arithmetic operators and
            :class:`~uncertis.numerics.admath`.
        method: ``"direct"`` or ``"substitution"``.
        order: Vertex order of the greedy coloring.

    Attributes:
        hessian_evaluations: Assembled weighted Hessians.
        function_evaluations: Recordings of the function.
        detection_evaluations: Evaluations spent on detecting the pattern.
        directions: Forward tangents, summed over the assembled Hessians.

    Equation:
        [EQ-OPT-SPD-003].

    References:
        [REF-GEBREMEDHIN-MANNE-POTHEN-2005], [REF-NOCEDAL-WRIGHT-2006].

    """

    @_equation("EQ-OPT-SPD-003")
    def __init__(
        self,
        function: Callable[[tuple[Any, ...]], Sequence[Any]],
        *,
        method: str = "direct",
        order: str = "largest_first",
    ) -> None:
        """Store the function and the options; nothing is evaluated yet.

        References:
            [EQ-OPT-SPD-003].

        """
        if not callable(function):
            raise TypeError("function must be callable")
        self._function = function
        self._pattern: SparsityPattern | None = None
        self._value_dependent: bool | None = None
        self._method = method
        self._order = order
        self.hessian_evaluations = 0
        self.function_evaluations = 0
        self.detection_evaluations = 0
        self.directions = 0

    @property
    @_equation("EQ-AD-SPARSITY-003")
    def pattern(self) -> SparsityPattern | None:
        """Return the union pattern in use, or ``None`` before the first call.

        References:
            [EQ-AD-SPARSITY-003].

        """
        return self._pattern

    @property
    @_equation("EQ-OPT-SPD-001")
    def value_dependent(self) -> bool | None:
        """Return whether the last detection saw a data-dependent branch.

        References:
            [EQ-OPT-SPD-001].

        """
        return self._value_dependent

    @_equation("EQ-OPT-SPD-003")
    def _weighted(self, weights: tuple[float, ...]) -> Callable[[tuple[Any, ...]], Any]:
        """Return ``x -> sum_i w_i c_i(x)`` for fixed weights.

        Raises:
            ValueError: If the function returns another number of rows.

        References:
            [EQ-OPT-SPD-003].

        """

        def scalar(x: tuple[Any, ...]) -> Any:
            """Return the weighted sum of the rows.

            References:
                [EQ-OPT-SPD-003].

            """
            rows = self._function(x)
            if len(rows) != len(weights):
                raise ValueError(
                    f"the function returned {len(rows)} rows for {len(weights)} weights"
                )
            total: Any = 0.0
            for weight, row in zip(weights, rows, strict=True):
                total = total + weight * row
            return total

        return scalar

    @_equation("EQ-OPT-SPD-003")
    @_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
    def evaluate(self, x: Sequence[float], weights: Sequence[float]) -> SparseHessian:
        """Return ``sum_i w_i grad^2 c_i(x)`` with its coloring and counts.

        Args:
            x: Finite evaluation point.
            weights: One finite weight per row of the function.

        Returns:
            The record of
            :func:`~uncertis.numerics.autodiff.sparse.sparse_hessian` for the
            weighted sum.

        Raises:
            TypeError: If an argument is not a sequence of real numbers.
            ValueError: If an entry is not finite or the number of weights
                differs from the number of rows.

        Equation:
            [EQ-OPT-SPD-003].

        References:
            [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

        """
        point = _point(x)
        multipliers = _point(weights, "weights")
        if self._pattern is None or self._value_dependent:
            ones = (1.0,) * len(multipliers)
            detected = hessian_sparsity(self._weighted(ones), point)
            self.detection_evaluations += 1
            self._pattern = detected.pattern
            self._value_dependent = detected.value_dependent
        result = sparse_hessian(
            self._weighted(multipliers),
            point,
            pattern=self._pattern,
            method=self._method,
            order=self._order,
            check="none",
        )
        self.hessian_evaluations += 1
        self.function_evaluations += result.function_evaluations
        self.directions += result.directions
        return result

    @_equation("EQ-OPT-SPD-003")
    @_source("REF-GEBREMEDHIN-MANNE-POTHEN-2005", where=None, relation="background")
    def matrix(self, x: Sequence[float], weights: Sequence[float]) -> CSRMatrix:
        """Return ``sum_i w_i grad^2 c_i(x)`` in compressed row storage.

        Equation:
            [EQ-OPT-SPD-003].

        References:
            [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

        """
        return self.evaluate(x, weights).matrix


@dataclass(frozen=True)
class SparseDerivativeProblem:
    """A sparse nonlinear program with the providers of its derivatives.

    Attributes:
        problem: The declaration accepted by
            :func:`~uncertis.numerics.optimize.minimize_interior_point_sparse`.
        hessian: Provider of the objective Hessian.
        equality_jacobian: Provider of the equality Jacobian, or ``None``.
        inequality_jacobian: Provider of the inequality Jacobian, or
            ``None``.
        equality_hessian: Provider of the weighted equality Hessian, or
            ``None`` for affine or absent rows.
        inequality_hessian: Provider of the weighted inequality Hessian, or
            ``None`` for affine or absent rows.

    Equation:
        [EQ-OPT-SPD-003].

    References:
        [REF-NOCEDAL-WRIGHT-2006].

    """

    problem: SparseNonlinearProblem
    hessian: SparseHessianProvider
    equality_jacobian: SparseJacobianProvider | None
    inequality_jacobian: SparseJacobianProvider | None
    equality_hessian: SparseWeightedHessianProvider | None
    inequality_hessian: SparseWeightedHessianProvider | None

    @_equation("EQ-OPT-SPD-001")
    def derivative_sweeps(self) -> int:
        """Return the derivative sweeps spent by all providers so far.

        Forward tangents and reverse sweeps of the Jacobians plus the
        forward tangents of the Hessians. The reverse sweeps of the
        objective gradient are not included.

        References:
            [EQ-OPT-SPD-001].

        """
        total = self.hessian.directions
        for jacobian in (self.equality_jacobian, self.inequality_jacobian):
            if jacobian is not None:
                total += jacobian.derivative_sweeps
        for weighted in (self.equality_hessian, self.inequality_hessian):
            if weighted is not None:
                total += weighted.directions
        return total

    @_equation("EQ-OPT-SPD-001")
    def detection_evaluations(self) -> int:
        """Return the evaluations spent on detecting patterns so far.

        References:
            [EQ-OPT-SPD-001].

        """
        total = self.hessian.detection_evaluations
        for provider in (
            self.equality_jacobian,
            self.inequality_jacobian,
            self.equality_hessian,
            self.inequality_hessian,
        ):
            if provider is not None:
                total += provider.detection_evaluations
        return total


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _rows(
    function: Callable[[tuple[Any, ...]], Sequence[Any]],
    start: tuple[float, ...],
    name: str,
) -> int:
    """Return the number of rows a constraint function has at the start.

    Raises:
        TypeError: If the function does not return a sequence.
        ValueError: If it returns no row.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if not callable(function):
        raise TypeError(f"{name} must be callable")
    output = function(start)
    if isinstance(output, str | bytes) or not isinstance(output, Sequence):
        raise TypeError(f"{name} must return a sequence")
    if not output:
        raise ValueError(f"{name} must return at least one row")
    return len(output)


@_equation("EQ-OPT-NLP-001")
@_equation("EQ-OPT-SPD-003")
def _block(
    kind: str,
    function: Callable[[tuple[Any, ...]], Sequence[Any]],
    start: tuple[float, ...],
    linear: bool,
    method: str,
    order: str,
) -> tuple[
    SparseConstraintBlock,
    SparseJacobianProvider,
    SparseWeightedHessianProvider | None,
]:
    """Return one constraint block with the providers behind it.

    References:
        [EQ-OPT-SPD-003], [EQ-OPT-NLP-001].

    """
    size = _rows(function, start, kind)
    jacobian = SparseJacobianProvider(function, order=order)
    weighted = (
        None
        if linear
        else SparseWeightedHessianProvider(function, method=method, order=order)
    )
    block = SparseConstraintBlock(
        kind="equality" if kind == "equality" else "inequality",
        size=size,
        value=jacobian.value,
        jacobian=jacobian.matrix,
        hessian=None if weighted is None else weighted.matrix,
        linear=linear,
        name=kind,
    )
    return block, jacobian, weighted


@_equation("EQ-OPT-SPD-003")
@_source(
    "REF-GEBREMEDHIN-MANNE-POTHEN-2005",
    where="Sections 3.1-3.3, Definition 3.2",
    review="locator_checked",
    relation="background",
    note=(
        "Supports the compressed Jacobian primitive used when structure is "
        "provided. The nonlinear problem declaration is local."
    ),
)
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 12.1, Eq. (12.1); Section 8.1, pp. 197-200",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the nonlinear program formulation and sparse derivative setup. "
        "The callable declaration interface is local."
    ),
)
@_scientific_method(
    "uncertis.sparse_derivative_problem",
    operation="numerics.derivative.sparse_problem_setup",
)
def sparse_derivative_problem(
    objective: Callable[[tuple[Any, ...]], Any],
    start: Sequence[float],
    *,
    equality: Callable[[tuple[Any, ...]], Sequence[Any]] | None = None,
    inequality: Callable[[tuple[Any, ...]], Sequence[Any]] | None = None,
    lower: Sequence[float] | None = None,
    upper: Sequence[float] | None = None,
    linear_equality: bool = False,
    linear_inequality: bool = False,
    convex: bool = False,
    method: str = "direct",
    order: str = "largest_first",
    max_evaluations: int | None = None,
    name: str = "",
) -> SparseDerivativeProblem:
    """Declare ``min f`` s.t. ``c = 0``, ``g <= 0``, ``l <= x <= u`` by functions.

    The gradient of the objective comes from one reverse sweep; its Hessian,
    the constraint Jacobians and the weighted constraint Hessians come from
    compressed sparse differentiation. The caller writes no derivative and
    no sparse matrix.

    Args:
        objective: ``x -> f(x)``, written with arithmetic operators and
            :class:`~uncertis.numerics.admath`.
        start: A point of the domain. It fixes the number of variables, and
            the constraint functions are evaluated there once to count
            their rows.
        equality: ``x -> c(x)`` or ``None``.
        inequality: ``x -> g(x)`` or ``None``.
        lower: Lower bounds or ``None``.
        upper: Upper bounds or ``None``.
        linear_equality: Declares the equality rows affine; their weighted
            Hessian is then not computed. The declaration is not checked.
        linear_inequality: The same for the inequality rows.
        convex: Declares the problem convex. The declaration is not
            checked.
        method: Hessian recovery, ``"direct"`` or ``"substitution"``.
        order: Vertex order of the greedy colorings.
        max_evaluations: Budget on the callback evaluations of the solver.
        name: Label.

    Returns:
        The problem and the providers, whose counters say what the solver
        spent.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If ``start`` is not finite, a constraint function
            returns no row, or the declaration is inconsistent.

    Equation:
        [EQ-OPT-SPD-003].

    References:
        [REF-NOCEDAL-WRIGHT-2006], [REF-GEBREMEDHIN-MANNE-POTHEN-2005].

    """
    point = _point(start, "start")
    if not callable(objective):
        raise TypeError("objective must be callable")
    hessian = SparseHessianProvider(objective, method=method, order=order)

    def value(x: Sequence[float]) -> float:
        """Return ``f(x)`` by a plain evaluation.

        References:
            [EQ-OPT-NLP-001]. No derivative is evaluated.

        """
        return float(objective(_point(x)))

    def gradient(x: Sequence[float]) -> tuple[float, ...]:
        """Return ``grad f(x)`` from one reverse sweep.

        References:
            [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008].

        """
        return reverse_value_and_gradient(objective, _point(x))[1]

    equality_block = equality_jacobian = equality_hessian = None
    if equality is not None:
        equality_block, equality_jacobian, equality_hessian = _block(
            "equality", equality, point, linear_equality, method, order
        )
    inequality_block = inequality_jacobian = inequality_hessian = None
    if inequality is not None:
        inequality_block, inequality_jacobian, inequality_hessian = _block(
            "inequality", inequality, point, linear_inequality, method, order
        )
    problem = SparseNonlinearProblem(
        dimension=len(point),
        objective=value,
        gradient=gradient,
        hessian=hessian.matrix,
        equality=equality_block,
        inequality=inequality_block,
        lower=lower,
        upper=upper,
        convex=convex,
        max_evaluations=max_evaluations,
        name=name,
    )
    return SparseDerivativeProblem(
        problem=problem,
        hessian=hessian,
        equality_jacobian=equality_jacobian,
        inequality_jacobian=inequality_jacobian,
        equality_hessian=equality_hessian,
        inequality_hessian=inequality_hessian,
    )
