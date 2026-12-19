"""Variable and constraint scaling: the chain rule of a diagonal change of units.

An optimization problem in physical variables ``x`` is often solved in scaled
variables ``z`` with ``x = S z``, where ``S = diag(s)`` has positive entries
(a typical size of each variable). This module holds the exact maps between
the two descriptions; it solves nothing and changes no objective.

:class:`VariableScaling`
    For ``f_z(z) = f(S z)`` the chain rule gives the gradient ``g_z = S g_x``,
    the Hessian ``H_z = S H_x S`` and, for a vector function ``F``, the
    Jacobian ``J_z = J_x S``; the inverse maps divide by ``S``. The same maps
    transform a Hessian-vector action (``H_z v = S H_x (S v)``) and a scalar
    function with its gradient callback [EQ-NUM-SCALE-001].
:class:`ConstraintScaling`
    For constraints ``c_hat = T c`` with a positive diagonal ``T`` (one scale
    per row) and an objective scaled by a positive ``omega``, the multipliers
    of the original problem are ``lambda = T' lambda_hat / omega``, and the
    Lagrangian stationarity residual of the scaled problem is ``omega S r``
    with ``r`` the original one [EQ-NUM-SCALE-002]. The same map serves
    inequality multipliers (positive scales keep their sign).

What this module does not do: it does not choose the scales, it does not
rescale tolerances (a stopping test in scaled variables has the units of
``z``, so state which space a tolerance is in), and it does not change a
solver's default behavior. A scale that is not a positive finite number is
refused, never replaced by one.

Common pitfalls:
    - ``H_z = S H_x S`` multiplies both the rows and the columns: scaling only
      one side gives a nonsymmetric matrix.
    - ``J_z = J_x S`` scales the *columns* of a constraint Jacobian; the
      *rows* are scaled by ``T`` (``J_hat = T J_x S``), and the multiplier
      scales the other way (``lambda_hat = lambda / t`` for ``omega = 1``).
    - A solution that is scaled and mapped back by ``S`` is the same point;
      the scaled gradient norm is not the original one.

Experimental (unreleased; ADR-0393).

References:
    [EQ-NUM-SCALE-001], [EQ-NUM-SCALE-002].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.validation import require_finite_real

__all__ = ["ConstraintScaling", "VariableScaling"]

Matrix = tuple[tuple[float, ...], ...]


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _positive_scales(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Validate a non-empty sequence of positive finite scales.

    Raises:
        TypeError: If ``values`` is not a sequence of real numbers.
        ValueError: If it is empty or an entry is not positive and finite.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    checked = tuple(
        require_finite_real(v, name=f"{name}[{i}]") for i, v in enumerate(values)
    )
    if not checked:
        raise ValueError(f"{name} must not be empty")
    for i, v in enumerate(checked):
        if v <= 0.0:
            raise ValueError(f"{name}[{i}] must be positive, got {v!r}")
    return checked


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _vector(values: Sequence[float], length: int, name: str) -> tuple[float, ...]:
    """Validate a finite real vector of a given length.

    Raises:
        TypeError: If ``values`` is not a sequence of real numbers.
        ValueError: If the length is wrong or an entry is not finite.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    checked = tuple(
        require_finite_real(v, name=f"{name}[{i}]") for i, v in enumerate(values)
    )
    if len(checked) != length:
        raise ValueError(f"{name} must have length {length}, got {len(checked)}")
    return checked


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _matrix(
    rows: Sequence[Sequence[float]], height: int, width: int, name: str
) -> Matrix:
    """Validate a finite real matrix given by rows with a given shape.

    Raises:
        TypeError: If ``rows`` is not a sequence of sequences of real numbers.
        ValueError: If the shape is wrong or an entry is not finite.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(rows, str | bytes) or not isinstance(rows, Sequence):
        raise TypeError(f"{name} must be a sequence of rows")
    if len(rows) != height:
        raise ValueError(f"{name} must have {height} rows, got {len(rows)}")
    return tuple(_vector(row, width, f"{name}[{i}]") for i, row in enumerate(rows))


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _product3(v: float, a: float, b: float) -> float:
    """Return ``v * a * b``, trying another order if an intermediate overflows.

    The first order is ``(v * a) * b``; the others are used only when it is not
    finite, so a result that is finite is not refused for an intermediate
    product.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    result = (v * a) * b
    if math.isfinite(result):
        return result
    for other in ((v * b) * a, v * (a * b)):
        if math.isfinite(other):
            return other
    return result


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _mul_div(v: float, a: float, b: float) -> float:
    """Return ``v * a / b``, trying another order if an intermediate overflows.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    result = (v * a) / b
    if math.isfinite(result):
        return result
    for other in (v * (a / b), (v / b) * a):
        if math.isfinite(other):
            return other
    return result


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _scaled_entry(h: float, si: float, sj: float) -> float:
    """Return ``s_i h s_j`` as ``(s_i s_j) h``, symmetric in ``i`` and ``j``.

    The product of the scales is commutative, so a symmetric matrix stays
    exactly symmetric. When ``s_i s_j`` over- or underflows the entry is formed
    with the scales in increasing order, which is again symmetric.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    product = si * sj
    if 0.0 < product < math.inf:
        result = product * h
        if math.isfinite(result):
            return result
    low, high = (si, sj) if si <= sj else (sj, si)
    return _product3(h, low, high)


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _unscaled_entry(h: float, si: float, sj: float) -> float:
    """Return ``h / (s_i s_j)``, the same bits for ``(i, j)`` and ``(j, i)``.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    product = si * sj
    if 0.0 < product < math.inf:
        return h / product
    low, high = (si, sj) if si <= sj else (sj, si)
    return (h / high) / low


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _finite_result(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Return ``values`` as a tuple, refusing an overflow to a non-finite number.

    Raises:
        ValueError: If a computed entry is not finite.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    out = tuple(values)
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} is not finite after scaling (overflow)")
    return out


@dataclass(frozen=True, slots=True)
class VariableScaling:
    """A positive diagonal scaling ``x = S z`` of the variables.

    Attributes:
        scales: The diagonal of ``S`` (one positive finite number per
            variable): a typical size of ``x_i`` in physical units, so that
            ``z_i = x_i / s_i`` is of order one.

    References:
        [EQ-NUM-SCALE-001].

    """

    scales: tuple[float, ...]

    @_equation("EQ-NUM-SCALE-001")
    def __post_init__(self) -> None:
        """Validate and freeze the scales.

        Raises:
            TypeError: If ``scales`` is not a sequence of real numbers.
            ValueError: If it is empty or an entry is not positive and finite.

        References:
            [EQ-NUM-SCALE-001].

        """
        object.__setattr__(self, "scales", _positive_scales(self.scales, "scales"))

    @property
    @_equation("EQ-NUM-SCALE-001")
    def dimension(self) -> int:
        """Return the number of variables.

        References:
            [EQ-NUM-SCALE-001]. No equation is evaluated.

        """
        return len(self.scales)

    @_equation("EQ-NUM-SCALE-001")
    def to_physical(self, z: Sequence[float]) -> tuple[float, ...]:
        """Return ``x = S z``.

        Args:
            z: Scaled variables.

        Returns:
            The physical variables.

        Raises:
            ValueError: If ``z`` has the wrong length or is not finite, or the
                product overflows.

        References:
            [EQ-NUM-SCALE-001].

        """
        zv = _vector(z, self.dimension, "z")
        return _finite_result(
            [s * v for s, v in zip(self.scales, zv, strict=True)], "x"
        )

    @_equation("EQ-NUM-SCALE-001")
    def to_scaled(self, x: Sequence[float]) -> tuple[float, ...]:
        """Return ``z = S^-1 x``.

        Args:
            x: Physical variables.

        Returns:
            The scaled variables.

        Raises:
            ValueError: If ``x`` has the wrong length or is not finite, or the
                quotient overflows.

        References:
            [EQ-NUM-SCALE-001].

        """
        xv = _vector(x, self.dimension, "x")
        return _finite_result(
            [v / s for s, v in zip(self.scales, xv, strict=True)], "z"
        )

    @_equation("EQ-NUM-SCALE-001")
    def gradient_to_scaled(self, gradient: Sequence[float]) -> tuple[float, ...]:
        """Return ``g_z = S g_x`` (the gradient of ``z -> f(S z)``).

        Args:
            gradient: Physical gradient ``g_x`` at ``x = S z``.

        Returns:
            The scaled gradient.

        Raises:
            ValueError: If the length is wrong, an entry is not finite, or the
                product overflows.

        References:
            [EQ-NUM-SCALE-001].

        """
        gv = _vector(gradient, self.dimension, "gradient")
        return _finite_result(
            [s * v for s, v in zip(self.scales, gv, strict=True)], "gradient"
        )

    @_equation("EQ-NUM-SCALE-001")
    def gradient_to_physical(self, gradient: Sequence[float]) -> tuple[float, ...]:
        """Return ``g_x = S^-1 g_z`` (recover the unscaled gradient).

        Args:
            gradient: Scaled gradient ``g_z`` at ``z = S^-1 x``.

        Returns:
            The physical gradient.

        Raises:
            ValueError: If the length is wrong, an entry is not finite, or the
                quotient overflows.

        References:
            [EQ-NUM-SCALE-001].

        """
        gv = _vector(gradient, self.dimension, "gradient")
        return _finite_result(
            [v / s for s, v in zip(self.scales, gv, strict=True)], "gradient"
        )

    @_equation("EQ-NUM-SCALE-001")
    def hessian_to_scaled(self, hessian: Sequence[Sequence[float]]) -> Matrix:
        """Return ``H_z = S H_x S`` (entries ``(s_i s_j) H_ij``).

        Args:
            hessian: Physical ``n x n`` matrix ``H_x``.

        Returns:
            The scaled matrix; each entry is ``(s_i s_j) H_ij``, so a matrix that
            is bit-for-bit symmetric stays bit-for-bit symmetric.

        Raises:
            ValueError: If the shape is wrong, an entry is not finite, or a
                product overflows.

        References:
            [EQ-NUM-SCALE-001].

        """
        n = self.dimension
        h = _matrix(hessian, n, n, "hessian")
        s = self.scales
        return tuple(
            _finite_result(
                [_scaled_entry(h[i][j], s[i], s[j]) for j in range(n)], "hessian"
            )
            for i in range(n)
        )

    @_equation("EQ-NUM-SCALE-001")
    def hessian_to_physical(self, hessian: Sequence[Sequence[float]]) -> Matrix:
        """Return ``H_x = S^-1 H_z S^-1`` (entries ``H_ij / (s_i s_j)``).

        Args:
            hessian: Scaled ``n x n`` matrix ``H_z``.

        Returns:
            The physical matrix.

        Raises:
            ValueError: If the shape is wrong, an entry is not finite, or a
                quotient overflows.

        References:
            [EQ-NUM-SCALE-001].

        """
        n = self.dimension
        h = _matrix(hessian, n, n, "hessian")
        s = self.scales
        return tuple(
            _finite_result(
                [_unscaled_entry(h[i][j], s[i], s[j]) for j in range(n)], "hessian"
            )
            for i in range(n)
        )

    @_equation("EQ-NUM-SCALE-001")
    def jacobian_to_scaled(self, jacobian: Sequence[Sequence[float]]) -> Matrix:
        """Return ``J_z = J_x S`` (column ``j`` times ``s_j``).

        Args:
            jacobian: Physical ``m x n`` Jacobian ``J_x`` (at least one row).

        Returns:
            The scaled Jacobian.

        Raises:
            ValueError: If it has no rows, a row has the wrong length, an entry
                is not finite, or a product overflows.

        References:
            [EQ-NUM-SCALE-001].

        """
        rows = _rows(jacobian, self.dimension, "jacobian")
        s = self.scales
        return tuple(
            _finite_result([v * s[j] for j, v in enumerate(row)], "jacobian")
            for row in rows
        )

    @_equation("EQ-NUM-SCALE-001")
    def jacobian_to_physical(self, jacobian: Sequence[Sequence[float]]) -> Matrix:
        """Return ``J_x = J_z S^-1`` (column ``j`` divided by ``s_j``).

        Args:
            jacobian: Scaled ``m x n`` Jacobian ``J_z`` (at least one row).

        Returns:
            The physical Jacobian.

        Raises:
            ValueError: If it has no rows, a row has the wrong length, an entry
                is not finite, or a quotient overflows.

        References:
            [EQ-NUM-SCALE-001].

        """
        rows = _rows(jacobian, self.dimension, "jacobian")
        s = self.scales
        return tuple(
            _finite_result([v / s[j] for j, v in enumerate(row)], "jacobian")
            for row in rows
        )

    @_equation("EQ-NUM-SCALE-001")
    def function_to_scaled(
        self, function: Callable[[tuple[float, ...]], float]
    ) -> Callable[[Sequence[float]], float]:
        """Return ``z -> f(S z)``, the objective seen from the scaled variables.

        The objective value is unchanged: only the variable is relabeled.

        Args:
            function: Physical objective of a tuple of ``n`` numbers.

        Returns:
            The scaled objective, a function of a sequence of ``n`` numbers.

        References:
            [EQ-NUM-SCALE-001].

        """

        def scaled(z: Sequence[float]) -> float:
            """Evaluate ``f(S z)``.

            References:
                [EQ-NUM-SCALE-001].

            """
            return function(self.to_physical(z))

        return scaled

    @_equation("EQ-NUM-SCALE-001")
    def gradient_function_to_scaled(
        self, gradient: Callable[[tuple[float, ...]], Sequence[float]]
    ) -> Callable[[Sequence[float]], tuple[float, ...]]:
        """Return ``z -> S grad f(S z)``, the gradient of the scaled objective.

        Args:
            gradient: Physical gradient callback of a tuple of ``n`` numbers.

        Returns:
            The scaled gradient callback.

        References:
            [EQ-NUM-SCALE-001].

        """

        def scaled(z: Sequence[float]) -> tuple[float, ...]:
            """Evaluate ``S g(S z)``.

            References:
                [EQ-NUM-SCALE-001].

            """
            return self.gradient_to_scaled(gradient(self.to_physical(z)))

        return scaled

    @_equation("EQ-NUM-SCALE-001")
    def hessian_action_to_scaled(
        self,
        action: Callable[[tuple[float, ...], tuple[float, ...]], Sequence[float]],
    ) -> Callable[[Sequence[float], Sequence[float]], tuple[float, ...]]:
        """Return ``(z, v) -> S H(S z) (S v)``, the scaled Hessian-vector action.

        Args:
            action: Physical action ``(x, v) -> H(x) v``.

        Returns:
            The action of ``H_z(z) = S H(S z) S``.

        References:
            [EQ-NUM-SCALE-001].

        """

        def scaled(z: Sequence[float], v: Sequence[float]) -> tuple[float, ...]:
            """Evaluate ``S H(S z) S v``.

            References:
                [EQ-NUM-SCALE-001].

            """
            physical_v = self.to_physical(v)
            return self.gradient_to_scaled(action(self.to_physical(z), physical_v))

        return scaled

    @_equation("EQ-NUM-SCALE-002")
    def stationarity_to_scaled(
        self, residual: Sequence[float], *, objective_scale: float = 1.0
    ) -> tuple[float, ...]:
        """Return ``omega S r``, the scaled Lagrangian stationarity residual.

        Args:
            residual: Physical residual ``r = g_x + J_x' lambda``.
            objective_scale: The positive factor ``omega`` of the scaled
                objective (1 when the objective is not scaled).

        Returns:
            The residual of the scaled problem for the mapped multipliers.

        Raises:
            ValueError: If ``objective_scale`` is not positive and finite, the
                length is wrong, or the result overflows.

        References:
            [EQ-NUM-SCALE-002].

        """
        omega = require_finite_real(objective_scale, name="objective_scale")
        if omega <= 0.0:
            raise ValueError("objective_scale must be positive")
        values = _vector(residual, self.dimension, "residual")
        return _finite_result(
            [_product3(v, s, omega) for s, v in zip(self.scales, values, strict=True)],
            "residual",
        )


@_source("REF-PYTHON-DATAMODEL", where=None, relation="background")
def _rows(
    rows: Sequence[Sequence[float]], width: int, name: str
) -> tuple[tuple[float, ...], ...]:
    """Validate a matrix with at least one row and a given number of columns.

    Raises:
        TypeError: If ``rows`` is not a sequence of sequences of numbers.
        ValueError: If there is no row, a row has the wrong length or an entry
            is not finite.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    if isinstance(rows, str | bytes) or not isinstance(rows, Sequence):
        raise TypeError(f"{name} must be a sequence of rows")
    if not rows:
        raise ValueError(f"{name} must have at least one row")
    return tuple(_vector(row, width, f"{name}[{i}]") for i, row in enumerate(rows))


@dataclass(frozen=True, slots=True)
class ConstraintScaling:
    """A positive row scaling ``c_hat = T c`` and an objective factor ``omega``.

    The scaled problem minimizes ``omega f`` subject to ``T c = 0`` (and the
    same row scales for inequalities). Multipliers of the scaled problem
    ``lambda_hat`` map to those of the original one by ``lambda = T'
    lambda_hat / omega`` [EQ-NUM-SCALE-002].

    Attributes:
        row_scales: The diagonal of ``T`` (one positive finite number per
            constraint row).
        objective_scale: The positive factor ``omega`` multiplying the
            objective (1 leaves it unchanged).

    References:
        [EQ-NUM-SCALE-002].

    """

    row_scales: tuple[float, ...]
    objective_scale: float = 1.0

    @_equation("EQ-NUM-SCALE-002")
    def __post_init__(self) -> None:
        """Validate and freeze the scales.

        Raises:
            TypeError: If ``row_scales`` is not a sequence of real numbers.
            ValueError: If a scale or the objective factor is not positive
                and finite.

        References:
            [EQ-NUM-SCALE-002].

        """
        object.__setattr__(
            self, "row_scales", _positive_scales(self.row_scales, "row_scales")
        )
        omega = require_finite_real(self.objective_scale, name="objective_scale")
        if omega <= 0.0:
            raise ValueError("objective_scale must be positive")
        object.__setattr__(self, "objective_scale", omega)

    @property
    @_equation("EQ-NUM-SCALE-002")
    def rows(self) -> int:
        """Return the number of constraint rows.

        References:
            [EQ-NUM-SCALE-002]. No equation is evaluated.

        """
        return len(self.row_scales)

    @_equation("EQ-NUM-SCALE-002")
    def values_to_scaled(self, values: Sequence[float]) -> tuple[float, ...]:
        """Return ``c_hat = T c``.

        Args:
            values: Constraint values ``c`` (one per row).

        Returns:
            The scaled constraint values.

        Raises:
            ValueError: If the length is wrong, an entry is not finite or the
                product overflows.

        References:
            [EQ-NUM-SCALE-002].

        """
        cv = _vector(values, self.rows, "values")
        return _finite_result(
            [t * v for t, v in zip(self.row_scales, cv, strict=True)], "values"
        )

    @_equation("EQ-NUM-SCALE-002")
    def values_to_physical(self, values: Sequence[float]) -> tuple[float, ...]:
        """Return ``c = T^-1 c_hat``.

        Args:
            values: Scaled constraint values (one per row).

        Returns:
            The original constraint values.

        Raises:
            ValueError: If the length is wrong, an entry is not finite or the
                quotient overflows.

        References:
            [EQ-NUM-SCALE-002].

        """
        cv = _vector(values, self.rows, "values")
        return _finite_result(
            [v / t for t, v in zip(self.row_scales, cv, strict=True)], "values"
        )

    @_equation("EQ-NUM-SCALE-001")
    @_equation("EQ-NUM-SCALE-002")
    def jacobian_to_scaled(
        self,
        jacobian: Sequence[Sequence[float]],
        variables: VariableScaling | None = None,
    ) -> Matrix:
        """Return ``J_hat = T J_x S`` (``S`` only when ``variables`` is given).

        Args:
            jacobian: Physical ``m x n`` constraint Jacobian ``J_x``.
            variables: Optional variable scaling whose ``S`` multiplies the
                columns.

        Returns:
            The scaled Jacobian.

        Raises:
            ValueError: If the shape is wrong, an entry is not finite or a
                product overflows.

        References:
            [EQ-NUM-SCALE-001], [EQ-NUM-SCALE-002].

        """
        if isinstance(jacobian, str | bytes) or not isinstance(jacobian, Sequence):
            raise TypeError("jacobian must be a sequence of rows")
        if variables is not None:
            width = variables.dimension
        elif jacobian and isinstance(jacobian[0], Sequence):
            width = len(jacobian[0])
        else:
            width = 0
        rows = _rows(jacobian, width, "jacobian")
        if len(rows) != self.rows:
            raise ValueError(f"jacobian must have {self.rows} rows, got {len(rows)}")
        columns = variables.scales if variables is not None else (1.0,) * len(rows[0])
        return tuple(
            _finite_result(
                [_product3(v, t, columns[j]) for j, v in enumerate(row)], "jacobian"
            )
            for t, row in zip(self.row_scales, rows, strict=True)
        )

    @_equation("EQ-NUM-SCALE-002")
    def multipliers_to_physical(
        self, multipliers: Sequence[float]
    ) -> tuple[float, ...]:
        """Return ``lambda = T' lambda_hat / omega``.

        Args:
            multipliers: Multipliers ``lambda_hat`` of the scaled problem.

        Returns:
            The multipliers of the original problem (equalities and
            inequalities alike; the positive scales keep the sign).

        Raises:
            ValueError: If the length is wrong, an entry is not finite or the
                result overflows.

        References:
            [EQ-NUM-SCALE-002].

        """
        lv = _vector(multipliers, self.rows, "multipliers")
        omega = self.objective_scale
        return _finite_result(
            [_mul_div(v, t, omega) for t, v in zip(self.row_scales, lv, strict=True)],
            "multipliers",
        )

    @_equation("EQ-NUM-SCALE-002")
    def multipliers_to_scaled(self, multipliers: Sequence[float]) -> tuple[float, ...]:
        """Return ``lambda_hat = omega T^-1 lambda``.

        Args:
            multipliers: Multipliers ``lambda`` of the original problem.

        Returns:
            The multipliers of the scaled problem.

        Raises:
            ValueError: If the length is wrong, an entry is not finite or the
                result overflows.

        References:
            [EQ-NUM-SCALE-002].

        """
        lv = _vector(multipliers, self.rows, "multipliers")
        omega = self.objective_scale
        return _finite_result(
            [_mul_div(v, omega, t) for t, v in zip(self.row_scales, lv, strict=True)],
            "multipliers",
        )
